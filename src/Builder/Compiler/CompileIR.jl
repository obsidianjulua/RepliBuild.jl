# Compiler/CompileIR.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Source -> per-file LLVM IR: which clang compiles (the C bucket's sysroot,
# runtime library and JLL clang; the probe compiler), `compile_single_to_ir`,
# `compile_to_ir`.

# =============================================================================
# COMPILATION: C++ → LLVM IR
# =============================================================================

"""
Compile a single C++ file to LLVM IR.
Returns (ir_file_path, success, exitcode).

`compile_fingerprint` is the compile-config hash gating the per-file cache; the
batch path (`compile_to_ir`) computes it once and threads it in. When called
standalone (empty default) it is computed here so the fingerprint check still
applies — `_detect_target_triple` shells out, so the batch avoids paying that
per file by passing it down.
"""
# _c_bucket_sysroot() -> String
#
# The `--sysroot` the C bucket's compiler needs on Windows, or "" when none is
# needed or none can be found.
#
# Clang_unified_jll's clang is built for `x86_64-w64-windows-gnu` — the right
# triple, matching Julia's own mingw-w64 build — but it is a bare compiler
# artifact: it ships no libc headers and no mingw CRT. Its InstalledDir is a
# Julia artifact directory holding tools and nothing else, so the header search
# it derives from that prefix is empty and `#include <math.h>` fails on the
# first C file. A system clang finds those through its own InstalledDir; the JLL
# has no equivalent to find.
#
# Pointing it at the MSYS2 CLANG64 prefix supplies exactly the missing half and
# disturbs nothing else: JLL clang 18 still emits the IR, Julia's resident
# libLLVM still consumes it, so the version lock this bucket exists to enforce
# (see _clang_for_c_bucket) is untouched. The triple does not move either — it
# is already the mingw one.
#
# Discovery, in order:
#   1. REPLIBUILD_C_SYSROOT — an explicit override always wins.
#   2. The prefix of whatever `clang` is on PATH. Under the supported Windows
#      setup that is MSYS2 CLANG64, and following PATH means a non-default MSYS2
#      install needs no configuration at all.
#   3. MSYS2_ROOT (default C:/msys64) x {clang64, ucrt64, mingw64}.
#
# A candidate is accepted only if it actually holds include/math.h. Testing for
# the directory would not do: an MSYS2 install carries empty `ucrt64/` and
# `mingw64/` trees for environments that were never installed, and handing clang
# one of those trades "no sysroot" for "wrong sysroot" — the same failure with a
# worse error message.
const _C_SYSROOT = Ref{Union{Nothing,String}}(nothing)

function _c_bucket_sysroot()::String
    Sys.iswindows() || return ""
    cached = _C_SYSROOT[]
    cached === nothing || return cached

    _usable(p) = !isempty(p) && isfile(joinpath(p, "include", "math.h"))

    found = ""

    override = get(ENV, "REPLIBUILD_C_SYSROOT", "")
    if !isempty(override)
        if _usable(override)
            found = override
        else
            @warn "REPLIBUILD_C_SYSROOT is set but holds no include/math.h — ignoring it" REPLIBUILD_C_SYSROOT=override
        end
    end

    if isempty(found)
        path_clang = Sys.which("clang")
        if path_clang !== nothing
            prefix = dirname(dirname(abspath(path_clang)))
            _usable(prefix) && (found = prefix)
        end
    end

    if isempty(found)
        msys_root = get(ENV, "MSYS2_ROOT", "C:/msys64")
        for env in ("clang64", "ucrt64", "mingw64")
            cand = joinpath(msys_root, env)
            if _usable(cand)
                found = cand
                break
            end
        end
    end

    if isempty(found)
        @warn """
              No mingw sysroot found for the C bucket. Clang_unified_jll's clang ships no
              libc headers of its own, so compiling a .c file will fail on its first system
              #include. Install the MSYS2 CLANG64 environment, or point REPLIBUILD_C_SYSROOT
              at a prefix containing include/math.h."""
    end

    # Cached either way, including the empty result: the search is the same every
    # time within a session, and this keeps the warning above to one line.
    _C_SYSROOT[] = found
    return found
end

# _c_bucket_rtlib() -> String
#
# The `-rtlib` the C bucket's JLL clang must link with, or "" to leave its
# default alone.
#
# Giving the JLL clang a sysroot (above) fixes compiling and only half of
# linking. clang's mingw driver defaults to `-rtlib=libgcc`, so the link ends in
#
#     lld: error: unable to find library -lgcc_s
#     lld: error: unable to find library -lgcc
#
# against MSYS2 CLANG64, which is a compiler-rt/libc++/libunwind environment and
# ships no libgcc at all. MSYS2's own clang is configured with
# CLANG_DEFAULT_RTLIB=compiler-rt; the JLL is not, and cannot be told at build
# time, so it is told here.
#
# This is asked of the SYSROOT, not the platform: UCRT64 and MINGW64 are GCC
# environments where libgcc is present and correct, and forcing compiler-rt on
# them would break a link that works. So the probe looks for a libgcc to link
# against and only overrides when there is none.
const _C_RTLIB = Ref{Union{Nothing,String}}(nothing)

function _c_bucket_rtlib()::String
    Sys.iswindows() || return ""
    cached = _C_RTLIB[]
    cached === nothing || return cached

    rtlib = ""
    sysroot = _c_bucket_sysroot()
    if !isempty(sysroot)
        libdir = joinpath(sysroot, "lib")
        # libgcc.a sits directly in lib/ on some layouts and under
        # lib/gcc/<triple>/<version>/ on others, so this walks rather than
        # guessing a path.
        has_libgcc = false
        if isdir(libdir)
            for (_, _, files) in walkdir(libdir)
                if "libgcc.a" in files || "libgcc_s.a" in files
                    has_libgcc = true
                    break
                end
            end
        end
        has_libgcc || (rtlib = "compiler-rt")
    end

    _C_RTLIB[] = rtlib
    return rtlib
end

# _jll_clang() -> Union{Cmd,Nothing}
#
# Clang_unified_jll's clang, or `nothing` when the Clang package or that JLL
# cannot be loaded. `nothing` is the one case in which the C bucket uses the
# system clang (see _clang_for_c_bucket).
function _jll_clang()
    try
        Clang_mod = Base.require(Base.PkgId(
            Base.UUID("40e3b903-d033-50b4-a0cc-940c62c95e31"), "Clang"))
        isdefined(Clang_mod, :Clang_unified_jll) || return nothing
        return Clang_mod.Clang_unified_jll.clang()
    catch
        return nothing
    end
end

# _clang_for_c_bucket(compiler, cmd_args; jll = _jll_clang) -> (output, exitcode)
#
# Run `compiler` over `cmd_args`, routing the C BUCKET (`compiler == "clang"`)
# through Clang_unified_jll so the tool is version-locked to Julia's resident
# libLLVM. Anything else, and a JLL that cannot be loaded (`jll()` returns
# `nothing`), falls back to BuildBridge.execute, i.e. the system PATH.
#
# A JLL clang that loads but does not START is reported, not replaced:
# `(message, BuildBridge.SPAWN_FAILED)`. Falling back there ran the system clang
# over the C bucket's IR without a word, which is the version mismatch below with
# nothing to explain it. A binary the OS refuses to run would do that (Smart App
# Control refused Clang_unified_jll's pkgimage and libclang.dll on 2026-10-18), and
# so would a command line past Windows' 32,767 characters. `jll` exists for the
# tests, which hand it a clang that is absent or cannot start.
#
# The C bucket's invariant is that every tool touching its IR is version-matched:
# JLL clang emits it, Julia's libLLVM links and optimizes it. `create_library`
# used to shell straight to system `clang` for the final `.ll -> .so`, which
# quietly stepped off that path. JLL clang 18 legally emits `icmp` constant
# expressions; LLVM 19 removed them; a system clang 22 then rejects IR that this
# pipeline itself produced. Any C library containing a weak-symbol NULL check
# (`if (weak_fn != NULL)`) emits that form — zstd's tracing hooks were the first
# in the Hub to hit it (packages/zstd/GENERATOR-icmp-constexpr.md).
#
# LLVMEnvironment.resolve_tool(name, :c) is deliberately NOT used here. It looks
# for a parallel SYSTEM install (/usr/lib/llvm18/bin), and Arch's `llvm18`
# package ships LLVM tools with no clang in it at all — so it finds the
# directory, misses the binary, and silently returns the bare name, landing back
# on the system compiler. It is the right hook for llvm-link/opt, which that
# package does ship.
function _clang_for_c_bucket(compiler::String, cmd_args; jll::Function = _jll_clang)
    compiler == "clang" || return BuildBridge.execute(compiler, cmd_args)
    clang_cmd = jll()
    clang_cmd === nothing && return BuildBridge.execute(compiler, cmd_args)

    cmd = nothing
    try
        # On Windows the JLL compiler brings no libc of its own — see
        # _c_bucket_sysroot. This covers compiling AND linking: without a sysroot
        # the link step cannot find the mingw CRT and startup objects either. A
        # caller that already chose a sysroot keeps it.
        sysroot = any(a -> startswith(string(a), "--sysroot"), cmd_args) ? "" :
                  _c_bucket_sysroot()

        # -rtlib is a LINK option; clang warns it is unused on a compile-only
        # run, and that warning would print once per C file. These flags are
        # what make an invocation compile-only.
        is_link = !any(a -> string(a) in ("-S", "-c", "-emit-llvm", "-fsyntax-only"),
                       cmd_args)
        rtlib = (is_link && !any(a -> startswith(string(a), "-rtlib"), cmd_args)) ?
                _c_bucket_rtlib() : ""

        extra = String[]
        isempty(sysroot) || push!(extra, "--sysroot=$sysroot")
        isempty(rtlib)   || push!(extra, "-rtlib=$rtlib")
        cmd = ignorestatus(`$(clang_cmd) $extra $cmd_args`)

        # `Pipe()` plus a read after `run` deadlocks once the child writes more
        # than the OS pipe buffer (~64 KiB): the child blocks on write, the
        # parent blocks on the child's exit, and nobody drains. `IOBuffer`
        # through `pipeline` is drained while the process runs — the same shape
        # `BuildBridge._run_command_impl` already uses.
        out_buf = IOBuffer()
        err_buf = IOBuffer()
        process = run(pipeline(cmd, stdout = out_buf, stderr = err_buf))

        return (String(take!(out_buf)) * "\n" * String(take!(err_buf)),
                process.exitcode)
    catch e
        if cmd !== nothing && BuildBridge._is_spawn_failure(e)
            return ("The C bucket's clang (Clang_unified_jll) did not start, and the " *
                    "system clang is not used in its place: its IR need not match Julia's " *
                    "libLLVM. " * BuildBridge._spawn_failure_message(cmd, e),
                    BuildBridge.SPAWN_FAILED)
        end
        return BuildBridge.execute(compiler, cmd_args)
    end
end

function compile_single_to_ir(config::RepliBuildConfig, cpp_file::String,
                              compile_fingerprint::String="")
    # Generate IR file path
    build_dir = get_build_path(config)
    mkpath(build_dir)

    ir_file = _ir_output_path(build_dir, cpp_file)

    if isempty(compile_fingerprint) && is_cache_enabled(config)
        compile_fingerprint = compute_compile_fingerprint(config)
    end
    file_fp = _file_compile_fingerprint(compile_fingerprint, cpp_file)

    # Check if recompilation needed
    if !needs_recompile(cpp_file, ir_file, is_cache_enabled(config), file_fp)
        return (ir_file, true, 0)  # Cache hit
    end

    # The IR here is about to be replaced: it and its key go first, and only a
    # compile that exits 0 counts. Success used to be `isfile(ir_file)`. A
    # compiler that never ran (SPAWN_FAILED: a command line past Windows'
    # 32,767 characters, a JLL clang the OS refuses) deletes nothing, so the
    # last build's IR passed for this one's, was stamped with the new
    # fingerprint, and was linked; the build reported success, and every later
    # build with those flags took it from the cache. `GraphBuild._compile_one`
    # does the same.
    rm(ir_file; force=true)
    rm(_compile_key_path(ir_file); force=true)

    # Build compiler command
    # Ensure -g is always present for DWARF metadata extraction
    base_flags = get_compile_flags(config)
    if !("-g" in base_flags)
        base_flags = vcat(base_flags, ["-g"])
    end

    # Strip C++-only flags when compiling C files
    if endswith(cpp_file, ".c")
        base_flags = filter(f -> !startswith(f, "-std=c++") && !startswith(f, "-std=gnu++"), base_flags)
    end

    cmd_args = vcat(
        ["-S", "-emit-llvm"],  # Emit LLVM IR
        base_flags,
        _template_tu_compile_flags(cpp_file),
        include_args(config),
        ["-D$k=$v" for (k, v) in config.compile.defines],
        ["-o", ir_file, cpp_file]
    )

    # The C BUCKET is a property of the package, not of the file extension. A C
    # package compiles with Julia's internal Clang so the IR matches Julia's LLVM,
    # which then links and optimizes it in-process (shared with create_library:
    # both ends must agree on the compiler — see the helper).
    #
    # A C++ package links through the SYSTEM llvm-link/opt, so its `.c` files must
    # come from the system clang too: one LLVM per module. Routing them to the JLL
    # clang 18 handed LLVM 23's llvm-link IR whose debug info it rejects
    # ("Function-local variables are not allowed in a DICompileUnit's global
    # variables list"), and it then drops ALL of that file's debug info with only
    # a warning. llama.cpp lost every ggml.c signature to "inferred" that way:
    # ggml_version wrapped as returning Cint. `_assert_debug_info_kept` makes that
    # loud should any other mix reach the linker.
    compiler = endswith(cpp_file, ".c") ? "clang" : "clang++"
    (output, exitcode) = config.wrap.language == :c ?
        _clang_for_c_bucket(compiler, cmd_args) :
        BuildBridge.execute(compiler, cmd_args)

    if !isempty(output) && exitcode != 0
        println("  $(basename(cpp_file)): $output")
    end

    success = exitcode == 0 && isfile(ir_file)
    if success
        # Stamp the fingerprint that produced this IR so a later flag/define/
        # include/compiler change invalidates it (not just a source-mtime change).
        write_compile_key(ir_file, file_fp)
    end
    return (ir_file, success, exitcode)
end

"""
Compile multiple C++ files to LLVM IR (with parallel support).
Returns vector of IR file paths.
"""
function compile_to_ir(config::RepliBuildConfig, cpp_files::Vector{String})
    # Compile to LLVM IR

    if isempty(cpp_files)
        @warn "No source files to compile"
        return String[]
    end

    # Check which files need compilation
    build_dir = get_build_path(config)
    mkpath(build_dir)

    # Compile-config fingerprint computed once for the whole batch (it shells out
    # to detect the target triple), then threaded into both the cache pre-check
    # below and each compile_single_to_ir call.
    compile_fingerprint = is_cache_enabled(config) ? compute_compile_fingerprint(config) : ""

    files_to_compile = String[]
    ir_files = String[]
    cached_files = 0

    # One IR path per source, and every path distinct. Two sources sharing an
    # output used to be silent all the way to the linker (see _ir_output_path);
    # now a repeated source is folded and anything else is a hard error rather
    # than an overwrite. `owner` also catches the same file arriving twice under
    # different spellings (./x.c vs x.c), which would double-link it.
    owner = Dict{String,String}()
    for cpp_file in cpp_files
        ir_file = _ir_output_path(build_dir, cpp_file)

        prev = get(owner, ir_file, "")
        if !isempty(prev)
            # `_canon_path`, as the IR name's directory key is: on Windows
            # `C:\p\a.c` and `c:/p/a.c` are one file and one IR name.
            if _canon_path(abspath(prev)) != _canon_path(abspath(cpp_file))
                error("""
                      Two different sources map to the same IR output:
                        $(prev)
                        $(cpp_file)
                        → $(ir_file)
                      This would overwrite one TU and double-link the other.""")
            end
            continue   # same file listed twice — fold it
        end
        owner[ir_file] = cpp_file

        if needs_recompile(cpp_file, ir_file, is_cache_enabled(config),
                           _file_compile_fingerprint(compile_fingerprint, cpp_file))
            push!(files_to_compile, cpp_file)
        else
            cached_files += 1
        end
        push!(ir_files, ir_file)
    end

    if isempty(files_to_compile)
        println("  compile: $(length(cpp_files)) cached")
        return ir_files
    end

    if cached_files > 0
        print("  compile: $(length(files_to_compile))/$(length(cpp_files)) files ($(cached_files) cached)")
    else
        print("  compile: $(length(files_to_compile)) files")
    end

    # Compile in parallel if enabled
    if is_parallel_enabled(config) && length(files_to_compile) > 1

        results = Vector{Tuple{String,Bool,Int}}(undef, length(files_to_compile))
        Threads.@threads for i in 1:length(files_to_compile)
            results[i] = compile_single_to_ir(config, files_to_compile[i], compile_fingerprint)
        end

        println()
        # Check for failures
        failures = [(file, res) for (file, res) in zip(files_to_compile, results) if !res[2]]
        if !isempty(failures)
            for (file, (_, _, exitcode)) in failures
                println("    FAIL: $(basename(file)) (exit $exitcode)")
            end
            error("Compilation failed for $(length(failures)) files")
        end
    else
        # Sequential compilation
        for cpp_file in files_to_compile
            (ir_file, success, exitcode) = compile_single_to_ir(config, cpp_file, compile_fingerprint)
            if !success
                println()
                error("Compilation failed for $cpp_file (exit: $exitcode)")
            end
        end
        println()
    end
    return ir_files
end

# =============================================================================
# INCLUDE PATH
# =============================================================================

# The headers whose names a dependency's folder must not take from the system's:
# ISO C's, and the POSIX ones nearly every C file reaches. What THEY include
# (`features.h`, `bits/…`) comes from the compiler, not from this list. Names
# outside both (`regex.h`, `error.h`, `zlib.h`) are left alone on purpose: a
# library that brings its own copy of one means its own.
const _C_LIBRARY_HEADERS = split("""
    assert.h complex.h ctype.h errno.h fenv.h float.h inttypes.h iso646.h limits.h locale.h
    math.h setjmp.h signal.h stdalign.h stdarg.h stdatomic.h stdbool.h stddef.h stdint.h
    stdio.h stdlib.h stdnoreturn.h string.h tgmath.h threads.h time.h uchar.h wchar.h wctype.h
    pthread.h unistd.h sys/stat.h sys/time.h sys/types.h""")
const _CXX_LIBRARY_HEADERS = split("""
    algorithm any array atomic bit bitset charconv chrono codecvt compare complex concepts
    condition_variable deque exception execution filesystem forward_list fstream functional future
    initializer_list iomanip ios iosfwd iostream istream iterator limits list locale map memory
    memory_resource mutex new numbers numeric optional ostream queue random ranges ratio regex
    scoped_allocator set shared_mutex span sstream stack stdexcept streambuf string string_view
    system_error thread tuple type_traits typeindex typeinfo unordered_map unordered_set utility
    valarray variant vector version""")

const _SYSTEM_HEADER_NAMES = Dict{Vector{String},Vector{String}}()
const _SYSTEM_HEADER_NAMES_LOCK = ReentrantLock()

"The flags of `flags` that say which system headers a compile finds."
function _system_header_flags(flags::AbstractVector)::Vector{String}
    out = String[]
    i = 1
    while i <= length(flags)
        f = String(flags[i])
        if f in ("-target", "-isysroot", "--sysroot") && i < length(flags)
            push!(out, f, String(flags[i + 1]))
            i += 1
        elseif any(p -> startswith(f, p), ("-std=", "-stdlib=", "--sysroot=", "-isysroot", "--target=",
                                           "-nostd", "-nobuiltininc", "--gcc-toolchain=")) || f in ("-m32", "-m64")
            push!(out, f)
        end
        i += 1
    end
    return out
end

"""
    _system_header_names(language, flags) -> Vector{String}

Every name by which the C library's (for `:cpp`, the C++ library's too) own
headers are included: the standard ones and all they include in turn, as the
build's compiler finds them with `flags`. Asked of the compiler once per
process and flags. Empty where it finds no system headers (`-nostdinc`) or
could not be asked.
"""
function _system_header_names(language::Symbol, flags::AbstractVector)::Vector{String}
    c = language === :c
    sysflags = _system_header_flags(flags)
    key = vcat(String(language), sysflags)
    lock(_SYSTEM_HEADER_NAMES_LOCK) do
        haskey(_SYSTEM_HEADER_NAMES, key) && return _SYSTEM_HEADER_NAMES[key]
        names = mktempdir() do dir
            unit = joinpath(dir, c ? "replibuild_headers.c" : "replibuild_headers.cpp")
            deps = joinpath(dir, "replibuild_headers.d")
            headers = c ? _C_LIBRARY_HEADERS : vcat(_CXX_LIBRARY_HEADERS, _C_LIBRARY_HEADERS)
            write(unit, join("#if __has_include(<$h>)\n#include <$h>\n#endif\n" for h in headers))
            args = vcat(sysflags, ["-w", "-v", "-E", "-M", "-MF", deps, unit])
            (out, rc) = try
                c ? _clang_for_c_bucket("clang", args) : BuildBridge.execute("clang++", args)
            catch
                ("", 1)
            end
            (rc == 0 && isfile(deps)) || return nothing
            _header_names(out, read(deps, String))
        end
        names === nothing && return String[]
        return _SYSTEM_HEADER_NAMES[key] = names
    end
end

"""
The names by which the files of the Makefile rule `deps` (`-M`) are included,
relative to the `#include <...>` folders the compiler listed in `verbose` (`-v`).
"""
function _header_names(verbose::AbstractString, deps::AbstractString)::Vector{String}
    m = match(r"#include <\.\.\.> search starts here:\n(.*?)End of search list"s, verbose)
    m === nothing && return String[]
    dirs = [rstrip(normpath(String(strip(l))), '/') * "/" for l in split(m[1], '\n') if !isempty(strip(l))]
    names = Set{String}()
    for tok in split(replace(deps, "\\\n" => " "))
        isabspath(tok) || continue
        file = normpath(String(tok))
        for d in dirs
            startswith(file, d) && push!(names, file[(ncodeunits(d) + 1):end])
        end
    end
    return sort!(collect(names))
end

"The first of `names` that `dir` holds a header of, unless that header is a wrapper of the system's own."
function _shadowed_system_header(dir::AbstractString, names::AbstractVector)::Union{Nothing,String}
    for n in names
        p = joinpath(dir, n)
        # `#include_next` says the file is meant to be found first and to bring
        # the system's in itself.
        isfile(p) && !occursin("include_next", read(p, String)) && return String(n)
    end
    return nothing
end

"""
    late_include_dirs(config) -> Vector{String}

The include folders searched for `#include <x.h>` only after the system's:
those a dependency added by itself (`auto_include_dirs`) that hold a header
with a name the C library's own headers include. With `-I`, a project's
`src/features.h` was what `<stdio.h>` got for `<features.h>`, and no file that
includes a libc header compiled. `#include "features.h"` finds the project's
as before (`ConfigurationManager.include_args`).

A folder the recipe names in `[compile] include_dirs` is never one: that is how
a recipe asks for its own header first.

The folders are looked through once: every compile of a build asks, and C++'s
headers have close to a thousand names. The answer is kept per process, and
`fresh` looks again, which `compile_project` does as a build starts (a header
may have been added since the last one).
"""
function late_include_dirs(config::RepliBuildConfig; fresh::Bool = false)::Vector{String}
    auto = get_auto_include_dirs(config)
    isempty(auto) && return String[]
    language = config.wrap.language === :c ? :c : :cpp
    flags = _system_header_flags(get_compile_flags(config))
    key = (get_include_dirs(config), auto, language, flags)
    lock(_LATE_INCLUDE_DIRS_LOCK) do
        !fresh && haskey(_LATE_INCLUDE_DIRS, key) && return copy(_LATE_INCLUDE_DIRS[key])
        names = _system_header_names(language, flags)
        late = String[d for d in key[1] if d in auto && _shadowed_system_header(d, names) !== nothing]
        _LATE_INCLUDE_DIRS[deepcopy(key)] = late
        return copy(late)
    end
end

const _LATE_INCLUDE_DIRS = Dict{Tuple{Vector{String},Vector{String},Symbol,Vector{String}},Vector{String}}()
const _LATE_INCLUDE_DIRS_LOCK = ReentrantLock()

"""
    discovered_include_path(config) -> (include_dirs, flags)

What `discover` writes for the folders its scan found, `config`'s
`include_dirs`. Nobody chose those, so one that holds a C library header's name
is searched after the system's, as a dependency's is. The project file says so
in the compiler's own words, and `include_dirs` stays the author's list, never
demoted: the folder leaves `include_dirs`, and `flags` gets `-idirafter` for
it and `-iquote` for it and the folders in front of it, so that a quoted include
is looked up in the order it was. No such folder: both as they are.
"""
function discovered_include_path(config::RepliBuildConfig)
    dirs, flags = get_include_dirs(config), config.compile.flags
    late = late_include_dirs(ConfigurationManager.with_auto_include_dirs(config, dirs); fresh = true)
    isempty(late) && return (dirs, flags)
    spelled(d) = ConfigurationManager._portable_path(d, config.project.root)
    quoted = dirs[1:findlast(in(late), dirs)]
    return (filter(!in(late), dirs),
            vcat(flags, [["-iquote", spelled(d)] for d in quoted]..., [["-idirafter", spelled(d)] for d in late]...))
end

"The folders `flags` searches late the way `discover` writes it: named by `-iquote` and by `-idirafter`."
function _flag_late_dirs(flags::AbstractVector)::Vector{String}
    after(opt) = String[flags[i + 1] for i in 1:(length(flags) - 1) if flags[i] == opt]
    return intersect(after("-idirafter"), after("-iquote"))
end

"""The arguments that give a compile of this project its include path, for every unit and probe of the build."""
include_args(config::RepliBuildConfig)::Vector{String} =
    ConfigurationManager.include_args(get_include_dirs(config), late_include_dirs(config), get_compile_flags(config))

"Say which folders are searched after the system's, and how a recipe asks otherwise."
function _announce_late_include_dirs(config::RepliBuildConfig)
    for d in late_include_dirs(config)
        n = _shadowed_system_header(d, _system_header_names(config.wrap.language === :c ? :c : :cpp,
                                                            get_compile_flags(config)))
        println("  includes: $d holds a $n, a name of the C library's headers: <$n> is the system's, " *
                "\"$n\" the project's (list the folder in [compile] include_dirs to search it first)")
    end
end

"The compiler the shim TU is really built with — JLL clang for C (version-locked to
Julia's libLLVM), system clang++ for C++ — so the probe's include resolution matches."
function _probe_compiler(language::Symbol)::Cmd
    if language == :c
        try
            Clang_mod = Base.require(Base.PkgId(
                Base.UUID("40e3b903-d033-50b4-a0cc-940c62c95e31"), "Clang"))
            if isdefined(Clang_mod, :Clang_unified_jll)
                clang_cmd = Clang_mod.Clang_unified_jll.clang()
                # Same sysroot the real compile gets, or the probe would resolve a
                # different set of headers than the build it is vouching for.
                sysroot = _c_bucket_sysroot()
                return isempty(sysroot) ? clang_cmd : `$clang_cmd --sysroot=$sysroot`
            end
        catch
        end
        return `clang`
    else
        return `clang++`
    end
end
