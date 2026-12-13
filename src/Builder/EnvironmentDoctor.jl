#!/usr/bin/env julia
# EnvironmentDoctor.jl - Toolchain diagnostics for RepliBuild
#
# Modelled on nvim's `:checkhealth`: sections, one line per probe, and ADVICE
# only under the things that failed.
#
# THE POINT OF THE 2026-09 REWRITE: this file used to probe five tools —
# llvm-config, clang++, mlir-tblgen, cmake, libJLCS — and then print
# "All systems go — Tier 3 (ccall) and Tier 2 (MLIR thunks) ready". It never
# looked at the GNU binutils DWARF dumper (the tool `Compiler._no_dwarf_dumper_error`
# exists for) and never looked at the C bucket's sysroot. Without a GNU dumper
# there is no DWARF extraction, so NO tier produces a wrapper — and the one
# command whose job is to say the toolchain is sound reported green. A doctor
# that certifies a capability it did not test is worse than no doctor, because
# it sends you looking somewhere else.
#
# Rule for anything added here: probe the thing the build ACTUALLY invokes, by
# invoking it. Not "is a binary with this name on PATH" — `objdump` on PATH in
# an MSYS2 CLANG64 shell is llvm-objdump, which answers `--version` happily and
# then parses zero DIEs.

module EnvironmentDoctor

import ..SRC_DIR
import ..Compiler
import ..BuildBridge
import ..Tools
import ..JLCSLibrary
using Libdl

export check_environment, ToolchainStatus, ToolStatus

# =============================================================================
# STATUS TYPES
# =============================================================================

"""Status of a single probe.

`section` and `advice` drive the checkhealth layout. The first seven fields are
load-bearing elsewhere — `PackageRegistry` caches `ToolchainStatus` to JSON by
field name — so they keep their names and order.
"""
struct ToolStatus
    name::String
    required::Bool
    found::Bool
    path::String
    version::String
    meets_requirement::Bool
    message::String
    section::String
    advice::Vector{String}
end

ToolStatus(name, required, found, path, version, meets, message;
           section::String="", advice::Vector{String}=String[]) =
    ToolStatus(name, required, found, path, version, meets, message, section, advice)

"""Aggregate toolchain status.

`tier1_ready` is a MISNOMER kept for compatibility: it means Tier **3** (ccall),
the ccall path. `PackageRegistry` persists it under that key in its env-check
cache, so renaming the field silently invalidates every cached check. Read it as
"the ccall path works". `tier3_ready` is provided as the honest spelling.
"""
struct ToolchainStatus
    tools::Vector{ToolStatus}
    ready::Bool
    tier1_ready::Bool   # ccall tier — this is Tier 3, see the docstring
    tier2_ready::Bool   # MLIR thunks
end

# Iterating the report is the REPL affordance: `for t in status`, `status[3]`,
# `filter(t -> t.status_symbol == :fail, collect(status))`.
Base.length(s::ToolchainStatus)      = length(s.tools)
Base.iterate(s::ToolchainStatus)     = iterate(s.tools)
Base.iterate(s::ToolchainStatus, st) = iterate(s.tools, st)
Base.getindex(s::ToolchainStatus, i) = s.tools[i]
Base.eltype(::Type{ToolchainStatus}) = ToolStatus

"""`:ok`, `:warn` or `:fail` for one probe — the checkhealth verdict."""
function verdict(t::ToolStatus)::Symbol
    (t.found && t.meets_requirement) && return :ok
    t.required && return :fail
    return :warn
end

tier3_ready(s::ToolchainStatus) = s.tier1_ready

function Base.show(io::IO, s::ToolchainStatus)
    n_fail = count(t -> verdict(t) === :fail, s.tools)
    n_warn = count(t -> verdict(t) === :warn, s.tools)
    print(io, "ToolchainStatus($(length(s.tools)) probes, $n_fail failed, $n_warn warned; ",
              "tier3=", s.tier1_ready, " tier2=", s.tier2_ready, ")")
end

# =============================================================================
# ANSI (stdlib only — no UI dependency; `printstyled` would also do)
# =============================================================================

const BOLD   = "\e[1m"
const RED    = "\e[31m"
const GREEN  = "\e[32m"
const YELLOW = "\e[33m"
const BLUE   = "\e[34m"
const CYAN   = "\e[36m"
const RESET  = "\e[0m"
const DIM    = "\e[2m"

# =============================================================================
# PROBE HELPERS
# =============================================================================

function _find_tool(name::String)::Tuple{Bool, String}
    # A tool `Tools` resolves is the copy a build will run, not PATH's.
    if Tools.known(name)
        r = Tools.resolve(name)
        return r.source === :missing ? (false, "") : (true, r.path)
    end
    path = Sys.which(name)
    (path !== nothing && isfile(path)) ? (true, String(path)) : (false, "")
end

function _get_version(tool_path, args::Vector{String}=["--version"])::String
    try
        # `tool_cmd`: a bundled copy `Tools` handed out starts only with its
        # own library path (LLVM_unified_jll's tools load Julia's libLLVM).
        output = read(Tools.tool_cmd(`$tool_path $args`), String)
        m = match(r"(\d+\.\d+\.\d+)", output)
        m !== nothing && return m.captures[1]
        m = match(r"(\d+\.\d+)", output)
        m !== nothing && return m.captures[1]
        return String(strip(first(split(output, '\n'))))
    catch
        return "unknown"
    end
end

_parse_major_version(v::String)::Int =
    (m = match(r"^(\d+)", v)) === nothing ? 0 : parse(Int, m.captures[1])

# Imported, not redeclared. This module used to hold its own `= 21`, which made
# three copies of the same fact across the package (here, LLVMEnvironment's
# search ladder, and build.sh) that drifted independently — the ladder ended up
# probing 20 down to 15, entirely below a minimum it did not share.
import ..LLVMEnvironment: MIN_LLVM_VERSION, MAX_PROBED_LLVM_VERSION

# One source for the probe names, in the order they are tried: the bare name
# first, then Debian's versioned names from the newest down to the minimum.
#
# The bare name is the one `src/mlir/build.sh` builds libJLCS against
# (`llvm-config --version`, `--cmakedir`), so it is the one the doctor's
# "built against X, but llvm-config is Y" has to compare with. The list used to
# be `<base>-<MIN>` and then the bare name: on a host whose distribution ships
# LLVM at exactly the minimum beside a newer one on PATH (GitHub's Ubuntu 26.04
# image has `/usr/bin/llvm-config-21`; apt.llvm.org's 23 was on PATH), the
# doctor read 21, compared it with a libJLCS built against 23 and reported
# Tier 2 unavailable on a working toolchain (2026-11-17, every x86-64 cell of
# tier2-linux). It also named only the minimum, so a host with nothing but
# `llvm-config-23` had "LLVM 21+ not found".
_versioned(base::String) =
    vcat([base], [base * "-" * string(v) for v in MAX_PROBED_LLVM_VERSION:-1:MIN_LLVM_VERSION])

"""
    _pick_llvm_tool(names; find, version) -> Union{Nothing,Tuple{String,String,Bool}}

Of the tools `names` (in order) that are on PATH, the first whose version
meets `MIN_LLVM_VERSION`, as `(path, version, true)`. When none does, the
first one found, as `(path, version, false)`: an install that is too old is
reported as too old, never as missing. `nothing` when none is on PATH.
`find` and `version` are `_find_tool` and `_get_version`; a test passes its own.
"""
function _pick_llvm_tool(names; find = _find_tool, version = _get_version)
    too_old = nothing
    for name in names
        found, path = find(name)
        found || continue
        v = version(path)
        _parse_major_version(v) >= MIN_LLVM_VERSION && return (path, v, true)
        too_old === nothing && (too_old = (path, v, false))
    end
    return too_old
end

const SEC_HOST  = "Host"
const SEC_C     = "C bucket — Tier 3 (ccall)"
const SEC_DWARF = "DWARF extraction — required by every tier"
const SEC_CPP   = "C++ — Tier 2 (MLIR thunks)"
const SEC_RUST  = "Rust — a crate, built by cargo"
const SEC_MSYS  = "MSYS2"

# =============================================================================
# PROBES — Host
# =============================================================================

function _check_platform()::ToolStatus
    detail = string(Sys.MACHINE, "  ·  Julia ", VERSION, "  ·  libLLVM ", Base.libllvm_version)
    ToolStatus("platform", false, true, "", string(VERSION), true, detail; section=SEC_HOST)
end

# =============================================================================
# PROBES — C bucket (Tier 3)
# =============================================================================

# The C bucket does not use system LLVM at all: it compiles through
# Clang_unified_jll, version-locked to Julia's resident libLLVM, and links
# in-process. Reporting on system clang here would describe the wrong compiler.
function _check_c_bucket_clang()::ToolStatus
    try
        Clang_mod = Base.require(Base.PkgId(
            Base.UUID("40e3b903-d033-50b4-a0cc-940c62c95e31"), "Clang"))
        if !isdefined(Clang_mod, :Clang_unified_jll)
            return ToolStatus("clang (JLL)", true, false, "", "", false,
                "Clang.jl has no Clang_unified_jll — the C bucket has no compiler";
                section=SEC_C,
                advice=["Reinstall Clang.jl: `] add Clang`",
                        "The C bucket cannot fall back to system clang without losing the",
                        "version lock to Julia's libLLVM that keeps DWARF intact."])
        end
        # Run the JLL's Cmd, NOT `first(cmd.exec)`. The wrapper carries the
        # LD_LIBRARY_PATH that points at the JLL's own libLLVM.so.18.1jl;
        # invoking the bare path finds no libLLVM, prints a loader error to
        # stderr, and reports the version as "unknown".
        cmd = Clang_mod.Clang_unified_jll.clang()
        ver = try
            out = read(pipeline(`$cmd --version`, stderr=devnull), String)
            m = match(r"(\d+\.\d+\.\d+)", out)
            m === nothing ? "unknown" : m.captures[1]
        catch
            "unknown"
        end
        return ToolStatus("clang (JLL)", true, true, first(cmd.exec), ver, true,
            "clang $ver $(DIM)(version-locked to Julia's libLLVM $(Base.libllvm_version))$(RESET)";
            section=SEC_C)
    catch e
        return ToolStatus("clang (JLL)", true, false, "", "", false,
            "Clang_unified_jll unavailable: $(first(sprint(showerror, e), 60))";
            section=SEC_C,
            advice=["`] add Clang` — the C bucket compiles through this JLL, not system clang."])
    end
end

# A compiler with no headers compiles nothing. On Windows RepliBuild has to be
# TOLD where the sysroot is (Clang_unified_jll ships none, and MSYS2 leaves
# empty ucrt64/mingw64 trees around to confuse the search). On Linux the system
# headers are found through clang's own defaults — so the honest probe is not
# "does a path exist" but "does a TU that includes stdio.h actually compile".
function _check_sysroot()::ToolStatus
    if Sys.iswindows()
        root = try Compiler._c_bucket_sysroot() catch; "" end
        if isempty(root)
            return ToolStatus("sysroot", true, false, "", "", false,
                "no mingw sysroot found — the C bucket cannot compile or link";
                section=SEC_C,
                advice=["In an MSYS2 CLANG64 shell:",
                        "  pacman -S --needed mingw-w64-clang-x86_64-toolchain",
                        "Or point at one:  REPLIBUILD_C_SYSROOT=C:/msys64/clang64"])
        end
        return ToolStatus("sysroot", true, true, root, "", true,
            "$(root) $(DIM)(include/math.h present)$(RESET)"; section=SEC_C)
    end

    mktempdir() do dir
        src = joinpath(dir, "probe.c")
        write(src, "#include <stdio.h>\nint probe(void){return 0;}\n")
        obj = joinpath(dir, "probe.o")
        ok = try
            (_, ec) = Compiler._clang_for_c_bucket("clang", ["-c", src, "-o", obj])
            ec == 0
        catch
            false
        end
        ok && return ToolStatus("sysroot", true, true, "", "", true,
            "system headers reachable $(DIM)(compiled a TU including stdio.h)$(RESET)";
            section=SEC_C)
        return ToolStatus("sysroot", true, false, "", "", false,
            "cannot compile a TU that includes <stdio.h>";
            section=SEC_C,
            advice=["Install the C library headers:",
                    "  Arch:          pacman -S glibc",
                    "  Debian/Ubuntu: apt install libc6-dev",
                    "  Fedora:        dnf install glibc-devel"])
    end
end

# =============================================================================
# PROBES — DWARF extraction (every tier depends on this)
# =============================================================================

function _dumper_advice()::Vector{String}
    if Sys.iswindows()
        # The MINGW64 package on purpose; see Compiler._no_dwarf_dumper_error. In
        # CLANG64, "binutils" resolves to llvm-tools, the llvm-objdump rejected above.
        return ["`objdump` in a CLANG64 shell IS llvm-objdump — a different dump",
                "dialect that parses to zero functions, so it is rejected on purpose.",
                "GNU binutils ship only in MSYS2's GCC-flavoured trees; RepliBuild",
                "finds them there by absolute path from any shell:",
                "  pacman -S mingw-w64-x86_64-binutils",
                "Or point at one:  REPLIBUILD_OBJDUMP=/path/to/objdump.exe"]
    end
    return ["RepliBuild parses GNU binutils' dump format specifically; no other",
            "dumper is substitutable (llvm-readelf/llvm-objdump print a different dialect).",
            "  Arch:          pacman -S binutils",
            "  Debian/Ubuntu: apt install binutils",
            "  Fedora:        dnf install binutils"]
end

function _check_dwarf_dumper()::ToolStatus
    d = try Compiler._dwarf_dumper() catch; nothing end
    if d === nothing
        # Say what each candidate printed: "no GNU binutils" with binutils
        # installed is otherwise undiagnosable from the report (issue #68).
        seen = try Compiler._dumper_candidate_report() catch; String[] end
        advice = isempty(seen) ? _dumper_advice() :
            vcat(["What each candidate's --version said:"], ["  " * l for l in seen], _dumper_advice())
        return ToolStatus("DWARF dumper", true, false, "", "", false,
            "no GNU binutils readelf/objdump — DWARF extraction cannot run";
            section=SEC_DWARF, advice=advice)
    end
    # Version via BuildBridge.execute, the same call `_dwarf_dumper` used to
    # accept this tool. Reading it with a bare `read(`$tool --version`)` can
    # disagree — BuildBridge resolves through the LLVM environment — and a probe
    # that resolves a tool differently from the code under test is reporting on
    # a different tool.
    ver = try
        (out, ec) = BuildBridge.execute(d.tool, ["--version"])
        m = ec == 0 ? match(r"(\d+\.\d+(?:\.\d+)?)", out) : nothing
        m === nothing ? "unknown" : m.captures[1]
    catch
        "unknown"
    end
    path = Tools.known(d.tool) ? Tools.tool_path(d.tool) : something(Sys.which(d.tool), d.tool)
    ToolStatus("DWARF dumper", true, true, String(path), ver, true,
        "GNU $(basename(String(d.tool))) $ver $(DIM)($(d.dwarf)info)$(RESET)";
        section=SEC_DWARF)
end

# Symbol extraction. ELF asks `nm -D`; PE has no dynamic symbol table and `nm -D`
# is a hard error there, so the export directory via `objdump -p` is the
# authority instead. Two containers, two tools, one question.
function _check_symbol_reader()::ToolStatus
    if Sys.iswindows()
        tool = try Compiler._gnu_objdump() catch; "" end
        if isempty(tool)
            return ToolStatus("symbol reader", true, false, "", "", false,
                "no GNU objdump — PE export directory unreadable";
                section=SEC_DWARF, advice=_dumper_advice())
        end
        return ToolStatus("symbol reader", true, true, tool, _get_version(tool), true,
            "GNU objdump $(DIM)(objdump -p, PE export directory)$(RESET)"; section=SEC_DWARF)
    end

    found, path = _find_tool("nm")
    if !found
        return ToolStatus("symbol reader", true, false, "", "", false,
            "nm not found — symbol extraction cannot run";
            section=SEC_DWARF, advice=_dumper_advice())
    end
    out = try read(`$path --version`, String) catch; "" end
    if !Compiler._is_gnu_binutils(out)
        first_line = strip(first(split(out, '\n'; limit=2)))
        said = isempty(first_line) ? "it printed nothing" : "it says `$first_line`"
        return ToolStatus("symbol reader", true, true, path, "", false,
            "`nm` on PATH is not GNU binutils: $said";
            section=SEC_DWARF, advice=_dumper_advice())
    end
    ToolStatus("symbol reader", true, true, path, _get_version(path), true,
        "GNU nm $(_get_version(path)) $(DIM)(nm -D --defined-only)$(RESET)"; section=SEC_DWARF)
end

# =============================================================================
# PROBES — C++ / Tier 2
# =============================================================================

# Unix lines are the ones `src/mlir/build.sh` must stay in step with
# (`test_toolchain_advice.jl`). Windows is a different installer; the
# doctor picks the platform set, but the Unix copy stays named so the
# test can compare it to the shell script on any OS.
const _LLVM_ADVICE_UNIX = [
    "  Arch:          yay -S llvm mlir",
    "  Debian/Ubuntu: wget https://apt.llvm.org/llvm.sh && sudo bash llvm.sh $(MIN_LLVM_VERSION)",
    "                 sudo apt install llvm-$(MIN_LLVM_VERSION)-dev libmlir-$(MIN_LLVM_VERSION)-dev mlir-$(MIN_LLVM_VERSION)-tools",
    "  Fedora:        dnf install llvm-devel mlir-devel clang-devel",
    "Then put LLVM's bin directory on PATH (/usr/lib/llvm-$(MIN_LLVM_VERSION)/bin for apt.llvm.org).",
    "Tier 2 only — the C path needs none of this.",
]
# The second line is the cause as often as the first: a toolchain that is
# installed but whose bin directory is not on the Windows PATH is invisible here.
const _LLVM_ADVICE_WINDOWS = [
    "In an MSYS2 CLANG64 shell:",
    "  pacman -S --needed mingw-w64-clang-x86_64-toolchain mingw-w64-clang-x86_64-mlir",
    "Then put C:\\msys64\\clang64\\bin on the Windows PATH and restart Julia.",
]
const _LLVM_ADVICE = Sys.iswindows() ? _LLVM_ADVICE_WINDOWS : _LLVM_ADVICE_UNIX

function _check_llvm_config()::ToolStatus
    pick = _pick_llvm_tool(_versioned("llvm-config"))
    pick === nothing && return ToolStatus("llvm-config", false, false, "", "", false,
        "LLVM $MIN_LLVM_VERSION+ not found"; section=SEC_CPP, advice=_LLVM_ADVICE)
    (path, version, meets) = pick
    msg = meets ? "LLVM $version" : "LLVM $version — need $MIN_LLVM_VERSION+"
    return ToolStatus("llvm-config", false, true, path, version, meets, msg;
                      section=SEC_CPP, advice=(meets ? String[] : _LLVM_ADVICE))
end

function _check_clang()::ToolStatus
    pick = _pick_llvm_tool(_versioned("clang++"))
    pick === nothing && return ToolStatus("clang++", false, false, "", "", false,
        "Clang $MIN_LLVM_VERSION+ not found"; section=SEC_CPP, advice=_LLVM_ADVICE)
    (path, version, meets) = pick
    msg = meets ? "Clang $version" : "Clang $version — need $MIN_LLVM_VERSION+"
    return ToolStatus("clang++", false, true, path, version, meets, msg;
                      section=SEC_CPP, advice=(meets ? String[] : _LLVM_ADVICE))
end

function _check_mlir_tblgen()::ToolStatus
    for name in _versioned("mlir-tblgen")
        found, path = _find_tool(name)
        found || continue
        return ToolStatus("mlir-tblgen", false, true, path, _get_version(path), true,
            "MLIR TableGen $(_get_version(path))"; section=SEC_CPP)
    end
    ToolStatus("mlir-tblgen", false, false, "", "", false,
        "mlir-tblgen not found — cannot build the JLCS dialect";
        section=SEC_CPP, advice=_LLVM_ADVICE)
end

const _CMAKE_ADVICE = Sys.iswindows() ?
    ["In an MSYS2 CLANG64 shell:  pacman -S --needed mingw-w64-clang-x86_64-cmake"] :
    ["  Arch: pacman -S cmake   Debian: apt install cmake   Fedora: dnf install cmake"]

function _check_cmake()::ToolStatus
    found, path = _find_tool("cmake")
    found || return ToolStatus("cmake", false, false, "", "", false,
        "cmake not found — cannot build the JLCS dialect"; section=SEC_CPP,
        advice=_CMAKE_ADVICE)
    ToolStatus("cmake", false, true, path, _get_version(path), true,
        "CMake $(_get_version(path))"; section=SEC_CPP)
end

# Every JIT C++ wrapper runs `llvm-dwarfdump` when it loads:
# `DWARFParser.parse_vtables`, from the engine's init. A miss fails the
# library's engine, leaving only its ccall functions. The program is the one
# `Tools` resolves (`_find_tool`): PATH's bare name, the dumper of the LLVM
# that compiled the library, else the copy in LLVM_unified_jll where that is
# LLVM 20 or newer, so a machine with no system LLVM still has one. A
# versioned name on PATH (`llvm-dwarfdump-21`) is not looked for.
function _check_llvm_dwarfdump()::ToolStatus
    found, path = _find_tool("llvm-dwarfdump")
    found || return ToolStatus("llvm-dwarfdump", false, false, "", "", false,
        "not on PATH, and no bundled copy at LLVM 20+ for this Julia — C++ wrappers run it when they load"; section=SEC_CPP,
        advice=Sys.iswindows() ?
            ["It is in C:\\msys64\\clang64\\bin: put that directory on the Windows PATH."] :
            ["Put LLVM's bin directory on PATH (/usr/lib/llvm-<N>/bin for apt.llvm.org),",
             "or name the program in REPLIBUILD_TOOL_LLVM_DWARFDUMP."])
    version = _get_version(path)
    bundled = Tools.tool_source("llvm-dwarfdump") === :jll
    ToolStatus("llvm-dwarfdump", false, true, path, version, true,
        "llvm-dwarfdump $version" * (bundled ? " $(DIM)(bundled)$(RESET)" : ""); section=SEC_CPP)
end

# The demangler for a C++ symbol the in-process one refuses
# (`Compiler._demangle`): the libstdc++ Julia loads is older than the
# compiler, and clang's `Tn` (a template constrained by `enable_if` as a
# non-type parameter) is "invalid" to it. Optional: without it such a
# function keeps its mangled symbol as its name, as before.
function _check_llvm_cxxfilt()::ToolStatus
    found, path = _find_tool("llvm-cxxfilt")
    found || return ToolStatus("llvm-cxxfilt", false, false, "", "", false,
        "not on PATH, and no bundled copy — a C++ template constrained by `enable_if` keeps its mangled name"; section=SEC_CPP,
        advice=Sys.iswindows() ?
            ["It is in C:\\msys64\\clang64\\bin: put that directory on the Windows PATH."] :
            ["Put LLVM's bin directory on PATH (/usr/lib/llvm-<N>/bin for apt.llvm.org),",
             "or name the program in REPLIBUILD_TOOL_LLVM_CXXFILT."])
    version = _get_version(path)
    bundled = Tools.tool_source("llvm-cxxfilt") === :jll
    ToolStatus("llvm-cxxfilt", false, true, path, version, true,
        "llvm-cxxfilt $version" * (bundled ? " $(DIM)(bundled)$(RESET)" : ""); section=SEC_CPP)
end

# "dialect compiled" used to mean "the file exists". A package-manager LLVM upgrade
# leaves the file and removes the libLLVM it imports (MSYS2: libLLVM-23.dll for
# libLLVM-24.dll), so the doctor certified Tier 2 on a library that could not load.
# build.sh now stamps the llvm-config it built against; this compares that with
# today's llvm-config and then asks the loader.
function _check_libJLCS(llvm_version::AbstractString="")::ToolStatus
    # A probe never downloads: a prebuilt library that is not on disk yet is
    # reported as available, and Tier 2 fetches it at first use.
    loc = JLCSLibrary.locate(; install = false)
    lib_path = loc.path
    rebuild = jlcs_build_advice()
    if loc.source === :missing
        pending = JLCSLibrary.prebuilt_for_host() && !isempty(loc.note)
        return ToolStatus("libJLCS", false, false, "", "", false,
            isempty(loc.note) ? "dialect not built" : "dialect not built; " * loc.note;
            section=SEC_CPP,
            advice=pending ? vcat(["The prebuilt library is fetched the first time Tier 2 is used."], rebuild) : rebuild)
    end
    if loc.source in (:jll, :artifact)
        # Self-contained: LLVM and MLIR are linked in, so there is no system
        # LLVM for it to be stale against. The line names the source: the two
        # are one build, and on a glibc Linux host one directory on disk.
        from = if loc.source === :jll
            v = JLCSLibrary.jll_version()
            v === nothing ? "JLCS_jll" : "JLCS_jll v$v"
        else
            "JLCS artifact"
        end
        h = Libdl.dlopen(lib_path, Libdl.RTLD_LAZY; throw_error=false)
        h === nothing && return ToolStatus("libJLCS", false, true, lib_path, "prebuilt", false,
            "the prebuilt library ($from) does not load"; section=SEC_CPP, advice=rebuild)
        mismatch = JLCSLibrary.abi_problem(loc)
        mismatch === nothing || return ToolStatus("libJLCS", false, true, lib_path, "prebuilt", false,
            "the prebuilt library ($from) is for another dialect ABI"; section=SEC_CPP, advice=[mismatch])
        return ToolStatus("libJLCS", false, true, lib_path, "prebuilt", true,
            "prebuilt ($from, LLVM and MLIR linked in)"; section=SEC_CPP)
    end
    stamp = joinpath(dirname(lib_path), "jlcs_llvm_version")
    built = isfile(stamp) ? String(strip(read(stamp, String))) : ""
    if _jlcs_stale(built, llvm_version)
        return ToolStatus("libJLCS", false, true, lib_path, built, false,
            "built against LLVM $built, but llvm-config is $llvm_version";
            section=SEC_CPP, advice=rebuild)
    end
    h = Libdl.dlopen(lib_path, Libdl.RTLD_LAZY; throw_error=false)
    if h === nothing
        bin = _clang64_bin_off_path()
        bin === nothing || return ToolStatus("libJLCS", false, true, lib_path, built, false,
            "does not load — $bin is not on PATH"; section=SEC_CPP,
            advice=["libJLCS.dll imports libLLVM and libc++ from there, and Windows finds them only through PATH.",
                    "Add $bin to the Windows PATH, then restart Julia."])
        return ToolStatus("libJLCS", false, true, lib_path, built, false,
            "does not load — the LLVM/MLIR libraries it was linked against are gone";
            section=SEC_CPP, advice=rebuild)
    end
    Libdl.dlclose(h)
    # A build left over from an older checkout loads and is not this
    # RepliBuild's dialect: it must be rebuilt, like one against a gone LLVM.
    mismatch = JLCSLibrary.abi_problem(loc)
    mismatch === nothing || return ToolStatus("libJLCS", false, true, lib_path, built, false,
        "built for another dialect ABI"; section=SEC_CPP, advice=vcat([mismatch], rebuild))
    from = loc.source === :override ? "the file REPLIBUILD_JLCS names" : "local build"
    ToolStatus("libJLCS", false, true, lib_path, built, true,
        isempty(built) ? from : "$from, compiled against LLVM $built"; section=SEC_CPP)
end

# The MSYS2 command, shared with deps/build.jl.
include(joinpath(SRC_DIR, "mlir", "windows_build.jl"))

"""
    jlcs_build_advice() -> Vector{String}

How to build the JLCS dialect on this host, and when to build it again. One copy
for the doctor and `MLIRNative.check_library`. The folder is written with `/`,
because bash strips backslashes and the Windows build runs in MSYS2 bash.
"""
function jlcs_build_advice()::Vector{String}
    dir = replace(joinpath(SRC_DIR, "mlir"), '\\' => '/')
    if Sys.iswindows()
        return ["From Julia (it runs build.sh in MSYS2 CLANG64; output in deps/build.log):",
                "  using Pkg; Pkg.build(\"RepliBuild\")",
                "or from PowerShell:",
                "  " * jlcs_msys2_line(dir),
                "Then restart Julia. To rebuild, close the Julia sessions using it first:",
                "Windows will not overwrite a loaded DLL. Pkg builds it for each new",
                "RepliBuild version; build it again after MSYS2 upgrades LLVM."]
    end
    return ["Pkg.build(\"RepliBuild\") builds it when cmake, llvm-config and mlir-tblgen are on PATH. By hand:",
            "  cd \"$dir\" && ./build.sh",
            "Build it again after a system LLVM/MLIR upgrade that changes the minor version."]
end

"""
    _clang64_bin_off_path(; windows, root, path) -> Union{String,Nothing}

CLANG64's `bin` directory when it holds the libraries `libJLCS.dll` imports but is
missing from `PATH`, else `nothing`. Such a library fails to load exactly like one
whose LLVM was uninstalled, but the fix is a `PATH` entry, not a rebuild. The
keywords exist so the test can drive the Windows answer on any host.
"""
function _clang64_bin_off_path(; windows::Bool=Sys.iswindows(),
                               root::AbstractString=get(ENV, "MSYS2_ROOT", "C:/msys64"),
                               path::AbstractString=get(ENV, "PATH", ""))::Union{String,Nothing}
    windows || return nothing
    bin = joinpath(root, "clang64", "bin")
    isfile(joinpath(bin, "libc++.dll")) || return nothing
    norm(p) = lowercase(rstrip(replace(String(p), '/' => '\\'), '\\'))
    any(p -> norm(p) == norm(bin), split(path, ';')) && return nothing
    return bin
end

"""
Whether libJLCS's build stamp and today's llvm-config disagree on major.minor, the
part of the version its library dependency is pinned to. Either side unknown (an
artifact built before the stamp existed, no llvm-config) is not evidence of
staleness; the load probe still runs.
"""
function _jlcs_stale(built::AbstractString, current::AbstractString)::Bool
    mm(v) = (m = match(r"^(\d+)\.(\d+)", v); m === nothing ? nothing : (m[1], m[2]))
    a, b = mm(built), mm(current)
    (a === nothing || b === nothing) && return false
    return a != b
end

# =============================================================================
# PROBES — MSYS2 (Windows only)
# =============================================================================

# Which MSYS2 environment the C++ toolchain comes from decides the C++ ABI of
# every wrapper DLL. CLANG64 is the supported one because it matches Julia's own
# mingw build. This asks it of the clang++ a build will run, not of MSYSTEM: Julia
# is usually started outside any MSYS2 shell, and Git Bash sets MSYSTEM=MINGW64
# while every tool still comes from clang64. Nothing else reads MSYSTEM.
function _check_msys2(clangxx::AbstractString)::ToolStatus
    isempty(clangxx) && return ToolStatus("MSYS2 env", false, false, "", "", false,
        "no clang++ found — see the C++ section"; section=SEC_MSYS,
        advice=["RepliBuild's Windows target is x86_64-w64-windows-gnu, from MSYS2 CLANG64."])
    env = _msys2_env(clangxx)
    if env != "clang64"
        from = isempty(env) ? "outside MSYS2" : uppercase(env)
        return ToolStatus("MSYS2 env", false, true, clangxx, from, false,
            "clang++ comes from $from — CLANG64 is the supported environment"; section=SEC_MSYS,
            advice=["CLANG64 matches Julia's own mingw build, so a wrapper DLL shares the",
                    "process C++ ABI. Another environment's stdlib/EH model breaks C++",
                    "exceptions crossing a thunk first.",
                    "Put C:\\msys64\\clang64\\bin ahead of other toolchains on PATH."])
    end
    ToolStatus("MSYS2 env", false, true, clangxx, "CLANG64", true,
        "CLANG64 $(DIM)(clang++ in $(dirname(clangxx)))$(RESET)"; section=SEC_MSYS)
end

"""
The MSYS2 environment a tool comes from (`"clang64"`, `"mingw64"`, `"ucrt64"`,
`"msys"`, …), read from its `<env>/bin` directory, or `""` outside that layout.
"""
function _msys2_env(tool::AbstractString)::String
    bin = dirname(replace(String(tool), '\\' => '/'))
    lowercase(basename(bin)) == "bin" || return ""
    env = lowercase(basename(dirname(bin)))
    env == "usr" && return "msys"
    return env in ("clang64", "clangarm64", "clang32", "mingw64", "mingw32", "ucrt64") ? env : ""
end

# =============================================================================
# PROBES — Rust
# =============================================================================

# A `[rust]` project is compiled and linked by the user's own Rust toolchain;
# RepliBuild brings none. These probes are optional: a C or C++ project needs
# none of them, and a machine without Rust is not a broken one.
#
# `RustBuild` is the module that runs these tools and is loaded after this
# one, so it is reached at call time: the probe asks the program the build
# will start (`RustBuild.tool`: REPLIBUILD_TOOL_CARGO / _RUSTC, then PATH)
# what it is, the way the build asks (`RustBuild._capture`).
const _RUST_ADVICE = [
    "Only a [rust] project needs this; C and C++ projects do not.",
    "Install the Rust toolchain:  https://rustup.rs  (or the distribution's `rust` package)",
    "Or name the programs:  REPLIBUILD_TOOL_CARGO, REPLIBUILD_TOOL_RUSTC",
]

_rust_build() = getfield(parentmodule(@__MODULE__), :RustBuild)

"""
    _check_rust_tool(name; tool, capture) -> ToolStatus

`cargo` or `rustc`, as the Rust front end will start it. `tool` and `capture`
are `RustBuild.tool` and `RustBuild._capture`; a test passes its own.
"""
function _check_rust_tool(name::String; tool = _rust_build().tool, capture = _rust_build()._capture)::ToolStatus
    path = tool(name)
    args = name == "rustc" ? ["-vV"] : ["-V"]
    (out, err, code) = capture(`$path $args`)
    if code != 0
        why = code == BuildBridge.SPAWN_FAILED ? "not found" :
              "`$path $(join(args, " "))` exited with $code: $(first(split(strip(err), '\n'; limit = 2)))"
        return ToolStatus(name, false, false, "", "", false, why; section=SEC_RUST, advice=_RUST_ADVICE)
    end
    first_line = String(strip(first(split(strip(out), '\n'; limit = 2))))
    m = match(r"(\d+\.\d+\.\d+)", first_line)
    version = m === nothing ? "" : String(m.captures[1])
    detail = first_line
    if name == "rustc"
        field(k) = (f = match(Regex("^" * k * ":\\s*(.+)\$", "m"), out); f === nothing ? "" : String(strip(f.captures[1])))
        host = field("host")
        llvm = field("LLVM version")
        detail = "rustc $version" * (isempty(host) ? "" : " $(DIM)(host $host" * (isempty(llvm) ? "" : ", its own LLVM $llvm") * ")$(RESET)")
    end
    return ToolStatus(name, false, true, isabspath(path) ? path : "", version, true, detail; section=SEC_RUST)
end

# A Rust symbol is read back as a path (`rb_fix::inner::add`), and every name
# in a Rust wrapper comes from that path. binutils' demangler has read rustc's
# v0 names since 2.36; an older one answers with the name it was given, and a
# wrapper generated from that has no usable names. So: demangle one.
const _RUST_V0_SAMPLE = "_RNvCs1hrDFCe5rCe_4lean3add"

function _check_rust_demangler(; demangle = nothing)::ToolStatus
    out = try
        demangle === nothing ?
            read(pipeline(Tools.tool_cmd(`c++filt`); stdin = IOBuffer(_RUST_V0_SAMPLE * "\n"), stderr = devnull), String) :
            demangle(_RUST_V0_SAMPLE)
    catch e
        return ToolStatus("demangler", false, false, "", "", false,
            "c++filt could not be run: $(first(sprint(showerror, e), 80))"; section=SEC_RUST,
            advice=["A Rust wrapper's names come from demangled symbols; binutils 2.36 or newer reads them.",
                    "Or name one:  REPLIBUILD_TOOL_CXXFILT"])
    end
    read_back = String(strip(out))
    ok = read_back != _RUST_V0_SAMPLE && endswith(read_back, "::add")
    found, path = _find_tool("c++filt")
    ok || return ToolStatus("demangler", false, true, found ? path : "", "", false,
        "c++filt does not read rustc's symbol names (it answered `$read_back`)"; section=SEC_RUST,
        advice=["A Rust wrapper's names come from demangled symbols; binutils 2.36 or newer reads them.",
                "Or name one:  REPLIBUILD_TOOL_CXXFILT"])
    return ToolStatus("demangler", false, true, found ? path : "", "", true,
        "c++filt reads rustc's symbol names"; section=SEC_RUST)
end

"The probes a `[rust]` project's build depends on, by name."
const RUST_PROBES = ("cargo", "rustc", "demangler", "DWARF dumper", "symbol reader")

"""
    rust_ready(status) -> Bool

Whether a `[rust]` project can be built here: cargo, rustc, a demangler that
reads rustc's names, and the DWARF and symbol readers every wrapper needs. It
asks nothing of the C or C++ toolchains. `false` for a status that carries no
probes (one read back from the registry's cache).
"""
rust_ready(status::ToolchainStatus)::Bool = all(n -> _probe_ok(status.tools, n), RUST_PROBES)

"""
    rust_problem(status) -> String

What a `[rust]` project is missing here, with the advice under each probe:
the error `build` raises for one when `rust_ready` is false.
"""
function rust_problem(status::ToolchainStatus)::String
    broken = [t for t in status.tools if t.name in RUST_PROBES && !(t.found && t.meets_requirement)]
    missing_probes = [n for n in RUST_PROBES if !any(t -> t.name == n, status.tools)]
    lines = ["[RepliBuild] A [rust] project cannot be built here — $(length(broken) + length(missing_probes)) probe(s) failed:"]
    for t in broken
        push!(lines, "  ✗ $(t.name): $(_plain(t.message))")
        append!(lines, ("      " * a for a in t.advice))
    end
    foreach(n -> push!(lines, "  ✗ $n: not probed"), missing_probes)
    return join(lines, "\n")
end

# =============================================================================
# PUBLIC API
# =============================================================================

"""
    check_environment(; verbose=true, throw_on_error=false) -> ToolchainStatus

Toolchain checkhealth: probes every tool the build actually invokes, grouped by
the capability it enables, with fix advice under whatever failed.

Probes the C bucket (Clang_unified_jll + sysroot), DWARF extraction (GNU dumper
+ symbol reader), the C++/Tier-2 chain (llvm-config, clang++, mlir-tblgen,
cmake, llvm-dwarfdump, libJLCS), the Rust toolchain a `[rust]` project is built
with (cargo, rustc, a demangler that reads rustc's names; optional, and
`EnvironmentDoctor.rust_ready(status)` is the answer for such a project), and
on Windows which MSYS2 environment the C++ toolchain comes from.

The result is iterable, so the REPL can pick it apart:

```julia
status = RepliBuild.check_environment(verbose=false)
status.tier1_ready                                  # ccall path (Tier 3 — see ToolchainStatus)
status.tier2_ready                                  # MLIR thunks
[t.name for t in status if !t.meets_requirement]    # what is broken
first(t for t in status if t.name == "sysroot")     # one probe
```

# Arguments
- `verbose`: print the report (default `true`)
- `throw_on_error`: raise if a required probe failed (default `false`)
"""
function check_environment(; verbose::Bool=true, throw_on_error::Bool=false)::ToolchainStatus
    llvm_config = _check_llvm_config()
    clangxx = _check_clang()
    tools = ToolStatus[
        _check_platform(),
        _check_c_bucket_clang(),
        _check_sysroot(),
        _check_dwarf_dumper(),
        _check_symbol_reader(),
        llvm_config,
        clangxx,
        _check_mlir_tblgen(),
        _check_cmake(),
        _check_llvm_dwarfdump(),
        _check_llvm_cxxfilt(),
        _check_libJLCS(llvm_config.version),
        _check_rust_tool("cargo"),
        _check_rust_tool("rustc"),
        _check_rust_demangler(),
    ]
    Sys.iswindows() && push!(tools, _check_msys2(clangxx.found ? clangxx.path : ""))

    ok(name) = _probe_ok(tools, name)

    # DWARF extraction gates EVERY tier — a wrapper is generated from the dump.
    # This is the dependency the old report left out, which is how it could
    # print "All systems go" on a box that cannot wrap anything.
    dwarf_ok = ok("DWARF dumper") && ok("symbol reader")
    tier3 = dwarf_ok && ok("clang (JLL)") && ok("sysroot")
    # mlir-tblgen and cmake BUILD the dialect; a prebuilt libJLCS needs neither.
    prebuilt = any(t -> t.name == "libJLCS" && t.found && t.version == "prebuilt", tools)
    tier2 = tier3 && ok("llvm-config") && ok("clang++") &&
            (prebuilt || (ok("mlir-tblgen") && ok("cmake"))) && ok("llvm-dwarfdump") && ok("libJLCS")

    status = ToolchainStatus(tools, tier3, tier3, tier2)
    verbose && _print_report(status)

    if throw_on_error && !status.ready
        broken = [t for t in tools if t.required && !(t.found && t.meets_requirement)]
        lines = ["[RepliBuild] Toolchain incomplete — $(length(broken)) required probe(s) failed:"]
        for t in broken
            push!(lines, "  ✗ $(t.name): $(_plain(t.message))")
            append!(lines, ("      " * a for a in t.advice))
        end
        throw(ErrorException(join(lines, "\n")))
    end
    return status
end

_plain(s::AbstractString) = replace(s, r"\e\[[0-9;]*m" => "")

"""Whether the probe called `name` ran and passed."""
function _probe_ok(tools, name::AbstractString)::Bool
    i = findfirst(t -> t.name == name, tools)
    return i !== nothing && tools[i].found && tools[i].meets_requirement
end

function _icon(v::Symbol)
    v === :ok   && return "$(GREEN)OK$(RESET)  "
    v === :warn && return "$(YELLOW)WARN$(RESET)"
    return "$(RED)FAIL$(RESET)"
end

function _print_report(status::ToolchainStatus)
    println()
    println("$(BOLD)$(BLUE)[RepliBuild] checkhealth$(RESET)")

    last_section = ""
    for t in status.tools
        if t.section != last_section
            println()
            println("$(BOLD)$(t.section) $(DIM)~$(RESET)")
            last_section = t.section
        end
        println("  $(_icon(verdict(t))) $(BOLD)$(rpad(t.name, 14))$(RESET) $(t.message)")
        if verdict(t) !== :ok
            for line in t.advice
                println("       $(DIM)│$(RESET) $(CYAN)$line$(RESET)")
            end
            isempty(t.advice) || println()
        elseif !isempty(t.path) && t.section != SEC_HOST
            println("       $(DIM)$(t.path)$(RESET)")
        end
    end

    println()
    println("$(BOLD)Summary $(DIM)~$(RESET)")
    for line in _summary_lines(status)
        println(line)
    end
    println()
end

# Each line claims only what its probes proved. "C and C++ wrappers will build"
# used to follow from the C bucket alone, on a box with no clang++ at all; and a
# C++ wrapper without Tier 2 keeps only its noexcept, ccall-safe functions, since
# every other C++ function routes to a thunk.
function _summary_lines(status::ToolchainStatus)::Vector{String}
    ok(name) = _probe_ok(status.tools, name)
    lines = String[]
    if status.tier1_ready
        push!(lines, "  $(_icon(:ok)) $(GREEN)Tier 3 (ccall)$(RESET) — C wrappers will build")
    else
        push!(lines, "  $(_icon(:fail)) $(RED)Tier 3 (ccall) unavailable — no wrapper can be generated$(RESET)")
    end
    if ok("DWARF dumper") && ok("symbol reader") && ok("llvm-config") && ok("clang++")
        push!(lines, "  $(_icon(:ok)) $(GREEN)C++ builds$(RESET) — clang++ and LLVM $(MIN_LLVM_VERSION)+ found")
    else
        push!(lines, "  $(_icon(:warn)) $(YELLOW)C++ builds unavailable$(RESET) — they need clang++ and LLVM $(MIN_LLVM_VERSION)+ (C++ section above)")
    end
    if status.tier2_ready
        push!(lines, "  $(_icon(:ok)) $(GREEN)Tier 2 (MLIR thunks)$(RESET) — C++ methods, virtual dispatch, by-value records, exceptions")
    elseif _only_dialect_missing(status)
        # Every tool passed and one build is all that is missing. A plain WARN
        # line here read as green among the OKs, on a box one command from Tier 2.
        push!(lines, "  $(_icon(:warn)) $(YELLOW)Tier 2 (MLIR thunks) not built yet$(RESET) — every tool it needs is here. Build the dialect:")
        push!(lines, "       $(CYAN)using Pkg; Pkg.build(\"RepliBuild\")$(RESET)  $(DIM)(other ways under libJLCS above)$(RESET)")
    else
        push!(lines, "  $(_icon(:warn)) $(YELLOW)Tier 2 (MLIR thunks) unavailable$(RESET) — a C++ wrapper keeps only its noexcept functions that ccall can pass")
    end
    # Only when the Rust probes ran: a status built without them says nothing about Rust.
    if any(t -> t.name == "cargo", status.tools)
        if rust_ready(status)
            push!(lines, "  $(_icon(:ok)) $(GREEN)Rust crates$(RESET) — cargo and rustc found" *
                         (ok("libJLCS") ? "" : "; calls a plain ccall cannot make need the dialect library (libJLCS above)"))
        elseif ok("cargo") && ok("rustc")
            push!(lines, "  $(_icon(:warn)) $(YELLOW)Rust crates unavailable$(RESET) — cargo and rustc are here, and a probe a wrapper needs failed (above)")
        else
            push!(lines, "  $(_icon(:warn)) $(YELLOW)Rust crates unavailable$(RESET) — a [rust] project needs cargo and rustc; nothing else does")
        end
    end
    return lines
end

"""
Whether Tier 2 lacks only the dialect library, with every tool that builds it
passing, so that `Pkg.build` is the whole fix. A library that exists but is stale
or will not load is not this case: its advice is under the libJLCS probe.
"""
function _only_dialect_missing(status::ToolchainStatus)::Bool
    ok(name) = _probe_ok(status.tools, name)
    i = findfirst(t -> t.name == "libJLCS", status.tools)
    i === nothing && return false
    status.tools[i].found && return false
    return status.tier1_ready && all(ok, ("llvm-config", "clang++", "mlir-tblgen", "cmake", "llvm-dwarfdump"))
end

end # module EnvironmentDoctor
