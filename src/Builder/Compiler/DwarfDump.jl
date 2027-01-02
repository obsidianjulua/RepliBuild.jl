# Compiler/DwarfDump.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Getting a DWARF dump: which dumper and which reader, the file tables, the
# errors, `extract_dwarf_return_types`.

function _is_gnu_binutils(version_out::AbstractString)::Bool
    # LLVM's llvm-objdump has printed `compatible with GNU objdump`. A
    # substring `GNU` accepts that dialect, which `parse_dwarf_dump` cannot
    # read. GNU binutils identifies itself as `GNU Binutils` on Debian, Arch
    # and MSYS2 (`GNU nm (GNU Binutils for Debian) 2.42`), and by the program's
    # own line everywhere: Fedora builds print `GNU nm version 2.46.1-1.fc44`
    # with no `Binutils` in it (issue #68), so every binutils program name is
    # accepted at the start of a line. LLVM's tools never start one with `GNU`.
    occursin("GNU Binutils", version_out) ||
        occursin(r"(?m)^GNU (objdump|readelf|nm|ar|objcopy|strip|ranlib|size|strings)\b", version_out)
end

"""
    _dumper_candidates() -> Vector{String}

The programs `_dwarf_dumper` tries, in order: `REPLIBUILD_OBJDUMP` when set,
then `readelf` and `objdump` on PATH, and on Windows the GNU objdump of each
GCC-flavoured MSYS2 tree by absolute path (CLANG64's bare `objdump` is
llvm-objdump).
"""
function _dumper_candidates()::Vector{String}
    candidates = String[]
    env_override = get(ENV, "REPLIBUILD_OBJDUMP", "")
    isempty(env_override) || push!(candidates, env_override)
    if Sys.iswindows()
        # MSYS2 ships GNU binutils in the GCC-flavoured trees; CLANG64's own
        # `objdump` is llvm-objdump and will fail the GNU check, so the bare
        # name is tried first only for the case where a GNU one is on PATH.
        push!(candidates, "objdump")
        msys_root = get(ENV, "MSYS2_ROOT", "C:/msys64")
        for envdir in ("mingw64", "ucrt64", "mingw32")
            push!(candidates, joinpath(msys_root, envdir, "bin", "objdump.exe"))
        end
    else
        push!(candidates, "readelf", "objdump")
    end
    return candidates
end

"""
    _dumper_candidate_report() -> Vector{String}

One line per `_dumper_candidates()` entry saying what `--version` did: the
exit code and the first line it printed, or that it did not start. The
doctor shows these when no candidate was accepted, so a report of "no GNU
binutils" carries what RepliBuild saw instead of leaving the user to guess
(issue #68: binutils installed, every candidate refused, no way to tell why).
"""
function _dumper_candidate_report()::Vector{String}
    lines = String[]
    for tool in _dumper_candidates()
        (out, ec) = try
            BuildBridge.execute(tool, ["--version"])
        catch e
            (sprint(showerror, e), 1)
        end
        first_line = strip(first(split(out, '\n'; limit=2)))
        isempty(first_line) && (first_line = "(no output)")
        if ec == BuildBridge.SPAWN_FAILED
            push!(lines, "$tool: did not start — $first_line")
        else
            verdict = ec == 0 ? (_is_gnu_binutils(out) ? "accepted" : "not GNU binutils") : "exit $ec"
            push!(lines, "$tool: $verdict — `$first_line`")
        end
    end
    return lines
end

"""
    _gnu_objdump() -> String

A GNU binutils `objdump`, or the bare name when none can be identified.

Separate from `_dwarf_dumper` because that one may legitimately answer
`readelf` (it does on Linux, where readelf is preferred), and readelf cannot
disassemble. Same trap underneath, though: `Debug.disassemble` passes
`--disassemble=<symbol>`, which is GNU spelling that llvm-objdump rejects
outright (`unknown argument`), and in a CLANG64 shell the bare `objdump` IS
llvm-objdump. `_is_gnu_binutils` is what actually decides; the GCC-flavoured
MSYS2 trees are named because that is where a GNU one lives on Windows.

Falls back to the bare name rather than `nothing` so a machine with no objdump
at all fails by naming the tool, which is what the caller reports.
"""
function _gnu_objdump()::String
    candidates = String[]
    env_override = get(ENV, "REPLIBUILD_OBJDUMP", "")
    isempty(env_override) || push!(candidates, env_override)
    push!(candidates, "objdump")
    if Sys.iswindows()
        msys_root = get(ENV, "MSYS2_ROOT", "C:/msys64")
        for envdir in ("mingw64", "ucrt64", "mingw32")
            push!(candidates, joinpath(msys_root, envdir, "bin", "objdump.exe"))
        end
    end
    for tool in candidates
        (out, ec) = try
            BuildBridge.execute(tool, ["--version"])
        catch
            ("", 1)
        end
        ec == 0 || continue
        _is_gnu_binutils(out) && return tool
    end
    return "objdump"
end


"""
    _dwarf_dumper() -> NamedTuple or nothing

The GNU binutils program used to dump DWARF, plus how it spells its flags.
`nothing` when no acceptable one is installed.

`parse_dwarf_dump` is a GNU **binutils**-format parser: it keys every DIE on
`<level><offset>: Abbrev Number: N (DW_TAG_*)`. Two binutils programs print
exactly that, and they print it from the same source file (binutils' `dwarf.c`),
so their output is not merely similar — it is the same text:

    readelf --debug-dump=info   ==   objdump --dwarf=info

Verified byte-identical over the DIE lines of one object, for `info` and for
`rawline`. What they do NOT share is the set of containers they can open, and
that is the only reason to choose between them:

  * `readelf` is a standalone ELF reader. It cannot open a PE/COFF `.dll` at all.
  * `objdump` goes through BFD, so it reads `pei-x86-64` as readily as ELF.

Hence Windows uses objdump. Linux keeps readelf, which is what the reference
host has always run; there is nothing to gain by moving a proven path.

**The `--version` check is load-bearing, not a formality.** In an MSYS2 CLANG64
environment the names `objdump` and `readelf` on PATH are `llvm-objdump` and
`llvm-readelf`, and LLVM's dump format is a different dialect entirely — no
level, no abbrev number. Accepting one would not fail loudly: `parse_dwarf_dump`
would match nothing, return zero functions, and every signature would fall back
to `parameters_source: "inferred"` — the exact silent-guess failure the
llvm-dwarfdump fallback was deleted for. So a candidate is used only if it
identifies itself as GNU.

Set `REPLIBUILD_OBJDUMP` to an explicit path to override the search.
"""
function _dwarf_dumper()
    for tool in _dumper_candidates()
        (out, ec) = try
            BuildBridge.execute(tool, ["--version"])
        catch
            ("", 1)
        end
        ec == 0 || continue
        _is_gnu_binutils(out) || continue   # rejects llvm-objdump / llvm-readelf

        # readelf spells it `--debug-dump=info` and lists sections with `-S`;
        # objdump spells the same dump `--dwarf=info`, and sections with `-h`.
        is_readelf = occursin("readelf", lowercase(basename(tool)))
        return (tool     = tool,
                dwarf    = is_readelf ? "--debug-dump=" : "--dwarf=",
                sections = is_readelf ? "-S" : "-h")
    end
    return nothing
end

"""
    _no_dwarf_dumper_error() -> String

Shared text for "no GNU DWARF dumper", so the ingest gate and the extractor
cannot drift into describing the same missing tool two different ways.
"""
function _no_dwarf_dumper_error()
    if Sys.iswindows()
        """
        No GNU binutils DWARF dumper found — DWARF extraction cannot run.

        RepliBuild parses GNU binutils' dump format specifically. On Windows the
        container is PE/COFF, which GNU `readelf` cannot open at all, so the
        dumper must be GNU `objdump` (BFD-based, reads PE and prints the same
        format from the same code).

        The `objdump` in an MSYS2 CLANG64 shell is llvm-objdump, which prints a
        DIFFERENT dialect and is deliberately rejected — accepting it would
        yield zero parsed functions and a wrapper full of guessed signatures.

        Install GNU binutils:   pacman -S mingw-w64-x86_64-binutils
        Or point at one:        REPLIBUILD_OBJDUMP=/path/to/objdump.exe

        That is the MINGW64 package on purpose, and it is the fix even though
        you are in a CLANG64 shell: MSYS2 ships GNU binutils only in the
        GCC-flavoured trees, and both resolvers look for
        `$(get(ENV, "MSYS2_ROOT", "C:/msys64"))/{mingw64,ucrt64,mingw32}/bin/objdump.exe`
        by absolute path, so PATH and the active MSYSTEM do not matter. Do NOT
        "correct" this to a mingw-w64-clang-x86_64-* package — CLANG64's
        objdump is llvm-objdump, which is the thing being rejected."""
    else
        """
        GNU readelf/objdump not found — DWARF extraction cannot run.
        RepliBuild's DWARF parser reads GNU binutils' format specifically; no
        other dumper is substitutable. Install binutils."""
    end
end

"""
    _dwarf_file_tables(dumper, binary_path) -> Vector{Dict{Int,String}}

One `file index => resolved path` table per compilation unit, in CU order,
parsed from `readelf --debug-dump=rawline`.

`DW_AT_decl_file` is an index into the CU's own line-program file table, so the
tables are **CU-relative** — index 2 names a different file in every CU, and a
single flattened map would mis-attribute every type in a multi-CU library. CU
order is the only thing tying the two dumps together: readelf emits line
programs and DIEs in the same section order.

Names are resolved against the Directory Table, itself relative to directory 0
(the compilation directory) when an entry is not absolute.
"""
function _dwarf_file_tables(dumper, binary_path::AbstractString)::Vector{Dict{Int,String}}
    (out, ec) = BuildBridge.execute(dumper.tool, [dumper.dwarf * "rawline", binary_path])
    ec == 0 || return Vector{Dict{Int,String}}()

    tables = Vector{Dict{Int,String}}()
    dirs = Dict{Int,String}()
    mode = :none
    # DWARF 4 and earlier print `Entry Dir Time Size Name`; DWARF 5 prints
    # `Entry Dir [MD5] Name`. Read off each table's own column header: taken
    # as the DWARF 5 shape, a DWARF 4 row's name came out as `0\t0\t<name>`
    # and no declaration file of a `-gdwarf-4` build matched anything.
    legacy_columns = false
    # readelf renders a string-table indirection as `(indirect line string,
    # offset: 0x..): <value>` — the value is everything after the last `): `.
    strip_indirect(s) = begin
        m = match(r"\):\s*(.*)$", s)
        String(strip(m === nothing ? s : m.captures[1]))
    end

    for line in split(out, '\n')
        l = strip(line)
        if occursin("The Directory Table", l)
            dirs = Dict{Int,String}(); mode = :dirs; continue
        elseif occursin("The File Name Table", l)
            push!(tables, Dict{Int,String}()); mode = :files; legacy_columns = false; continue
        elseif isempty(l) || startswith(l, "Entry") || occursin("Offset:", l)
            mode == :files && isempty(l) && (mode = :none)
            mode == :files && startswith(l, "Entry") &&
                (legacy_columns = occursin("Time", l) && occursin("Size", l))
            continue
        end

        if mode == :dirs
            m = match(r"^(\d+)\s+(.*)$", l)
            m === nothing && continue
            dirs[parse(Int, m.captures[1])] = strip_indirect(String(m.captures[2]))
        elseif mode == :files && !isempty(tables)
            # Entry, Dir, [MD5,] Name — MD5 is present only when the producer emitted it.
            m = legacy_columns ? match(r"^(\d+)\s+(\d+)\s+\d+\s+\d+\s+(.*)$", l) :
                                 match(r"^(\d+)\s+(\d+)\s+(?:0x[0-9a-fA-F]+\s+)?(.*)$", l)
            m === nothing && continue
            idx = parse(Int, m.captures[1]); dir = parse(Int, m.captures[2])
            name = strip_indirect(String(m.captures[3]))
            isempty(name) && continue
            base = get(dirs, dir, "")
            path = if startswith(name, "/")
                name
            elseif startswith(base, "/") || isempty(base)
                isempty(base) ? name : joinpath(base, name)
            else
                # Directory itself is relative to the compilation directory (dir 0).
                joinpath(get(dirs, 0, ""), base, name)
            end
            tables[end][idx] = path
        end
    end
    return tables
end

"""
    _is_system_decl_file(path) -> Bool

True when `path` is a toolchain or system header rather than project code.

A **blocklist**, deliberately, not a project-root allowlist: dropping a type the
project actually declares would produce an undeclared name in a signature, while
keeping a system type that slipped through costs only noise. So the failure mode
is biased toward keeping too much.
"""
function _is_system_decl_file(path::AbstractString)::Bool
    isempty(path) && return false
    p = _canon_path(path)
    for pat in ("/usr/include", "/usr/lib/gcc", "/usr/lib/clang", "/usr/lib64/gcc",
                "/usr/local/include", "/include/c++/", "/lib/clang/", "/lib64/gcc/",
                # MSYS2 / WinSDK — after `_canon_path`, backslashes are `/`.
                # `/include/c++/` already catches libc++ under clang64; these
                # catch the C library and compiler resource headers that do not
                # sit under `c++/` or `lib/clang/`.
                "/clang64/include", "/ucrt64/include", "/mingw64/include",
                "/mingw32/include", "/program files/llvm/include",
                "/windows kits/")
        occursin(pat, p) && return true
    end
    return false
end

"""
    _dwarf_format_mismatch_error(dumper, binary_path, nbytes) -> String

The empty-parse guard. Interpolating a removed local (`readelf_tool`) used to
throw `UndefVarError` on this path — hiding the mismatch this exists to name.
"""
function _dwarf_format_mismatch_error(dumper, binary_path::AbstractString, nbytes::Integer)::String
    flag = dumper.dwarf * "info"
    """
    DWARF parse produced no functions from a $(round(nbytes / 1024)) KB dump of
    $(basename(binary_path)).
    The dump is non-empty, so this is a format mismatch rather than a
    library without debug info. `parse_dwarf_dump` expects GNU binutils
    `$flag` output; check that `$(dumper.tool)` is GNU binutils
    (objdump/readelf) and not a differently-formatted stand-in
    (llvm-objdump, llvm-readelf, llvm-dwarfdump)."""
end

"""
    _dump_names_subprogram(output) -> Bool

Whether a DWARF dump (the dumper's text, or `LibDW.DumpLines`) has any
subprogram DIE. Every dumper, GNU or LLVM, spells the tag
`DW_TAG_subprogram`, so a dump of the wrong dialect still names one when the
library has a function.
"""
function _dump_names_subprogram(output)::Bool
    output isa AbstractString && return occursin("DW_TAG_subprogram", output)
    for line in output
        occursin("DW_TAG_subprogram", line) && return true
    end
    return false
end

"""
    _empty_parse_verdict(output, dump_bytes; no_functions_ok) -> Symbol

What a parse that found no function means, from the dump it read: `:ok` for a
dump of 4 KiB or less (a library with little or no debug info: the wrap
surface guard judges it), `:mismatch` for a larger dump that names a
subprogram the parser did not read (a dumper of another dialect), and for a
larger dump with no subprogram, a library whose debug info describes no
function: `:ok` where that is allowed (`no_functions_ok`: a graph library),
else `:no_functions`. A dump whose functions were read and are all `static`
(`_subprogram_linkages`) is `:ok` too: whether the library has anything to call
is the wrap surface guard's question.
"""
function _empty_parse_verdict(output, dump_bytes::Integer; no_functions_ok::Bool)::Symbol
    dump_bytes > 4096 || return :ok
    isempty(_subprogram_linkages(output).file_local) || return :ok
    _dump_names_subprogram(output) && return :mismatch
    return no_functions_ok ? :ok : :no_functions
end

"""
    _no_functions_error(binary_path, nbytes) -> String

The empty-parse guard for a dump that has no subprogram DIE: the library's
debug info describes types and no function, so there is nothing to wrap.
"""
function _no_functions_error(binary_path::AbstractString, nbytes::Integer)::String
    """
    $(basename(binary_path)) has debug info ($(round(nbytes / 1024)) KB) that describes no
    function: no DW_TAG_subprogram in it. Its sources compile to no function in
    this configuration (a unit of `#include`s only, or code behind a macro that
    is off), so there is nothing to wrap."""
end

"""
Extract return types and struct definitions from DWARF debug info.
Returns: (return_types, struct_defs, global_vars, typedef_table, record_abi, pointee_records, type_typedefs)
  - return_types: Dict{mangled_name => {c_type, julia_type, size}}
  - struct_defs: Dict{struct_name => {members: [{name, type, offset}]}}
  - record_abi: Dict{record_name => {byte_size, pass, empty}} for by-value records
  - pointee_records: Dict{record_name => {byte_size, empty, definition?}} for the system records
    the wrapper only names (`_pointee_records`)
"""
function extract_dwarf_return_types(binary_path::String;
                                    exported::Union{Nothing,AbstractSet{String}} = nothing,
                                    api::AbstractSet{String} = Set{String}(),
                                    named::AbstractSet{String} = Set{String}(),
                                    no_functions_ok::Bool = false)::Tuple{Dict{String,Dict{String,Any}}, Dict{String,Dict{String,Any}}, Dict{String,Any}, Dict{String,String}, Dict{String,Dict{String,Any}}, Dict{String,Dict{String,Any}}, Dict{String,Vector{Any}}}
    # GNU binutils format only — `_dwarf_dumper()` picks readelf (ELF) or
    # objdump (PE). Both print from binutils' dwarf.c; llvm-dwarfdump is a
    # different dialect and is rejected there. A fallback that returns empty
    # ships guessed signatures, so: no fallback.
    dumper = nothing
    if _dwarf_reader() === :libdw
        # In process: libdw walks the DIE tree and LibDW writes it in the
        # dumper's format, so the parser below is the same one either way.
        # `DumpLines` produces the lines as the parser asks for them, so
        # the dump is never in memory.
        output = LibDW.DumpLines(binary_path)
        file_tables = try
            LibDW.file_tables(binary_path)
        catch e
            @debug "DWARF file tables unavailable; system-header filter disabled" exception=e
            Vector{Dict{Int,String}}()
        end
    else
        dumper = _dwarf_dumper()
        dumper === nothing && error(_no_dwarf_dumper_error())

        (output, exitcode) = BuildBridge.execute(dumper.tool, [dumper.dwarf * "info", binary_path])
        exitcode == 0 || error("$(dumper.tool) $(dumper.dwarf)info failed on $binary_path:\n$output")

        # DW_AT_decl_file is a per-CU INDEX in readelf's output (llvm-dwarfdump
        # resolves it to a path; readelf does not), so the line-program file tables
        # are a second, separate dump. Failure here is non-fatal: without tables the
        # provenance filter simply does not run and extraction behaves as before.
        file_tables = try
            _dwarf_file_tables(dumper, binary_path)
        catch e
            @debug "DWARF file tables unavailable; system-header filter disabled" exception=e
            Vector{Dict{Int,String}}()
        end
    end

    (return_types, struct_defs, global_vars, typedefs, record_abi, pointee_records, type_typedefs) =
        parse_dwarf_dump(output; file_tables=file_tables, exported=exported, api=api, named=named)

    # A non-empty dump that yields nothing is a dialect or format mismatch, not
    # a library without debug info — and it is indistinguishable downstream from
    # "this library has no functions", which is how the dead fallback above went
    # unnoticed. Fail here instead of emitting a wrapper of guesses.
    #
    # Except where the dump describes no function at all: no subprogram DIE,
    # which every dumper spells `DW_TAG_subprogram`, so a misread dump still
    # names some. A unit of `#include`s only (Abseil's source_location.cc under
    # C++17) gives such a library, and a C++ one crosses the size threshold on
    # `<cstdint>`'s declarations alone. In a graph (`no_functions_ok`) that is a
    # library of the project with nothing to call, which its dependents still
    # link (GraphMode gives it no wrapper); a single library with nothing to
    # wrap stays an error, worded for what it is.
    dump_bytes = output isa LibDW.DumpLines ? output.bytes : length(output)
    verdict = isempty(return_types) ? _empty_parse_verdict(output, dump_bytes; no_functions_ok) : :ok
    verdict === :no_functions && error(_no_functions_error(binary_path, dump_bytes))
    if verdict === :mismatch
        dumper === nothing &&
            error("libdw read $dump_bytes bytes of DWARF from $binary_path and the parser " *
                  "found no function in it. Set REPLIBUILD_DWARF=readelf to read it with the " *
                  "GNU dumper instead, and report the library.")
        error(_dwarf_format_mismatch_error(dumper, binary_path, dump_bytes))
    end

    return (return_types, struct_defs, global_vars, typedefs, record_abi, pointee_records, type_typedefs)
end

"""
    _dwarf_reader() -> Symbol

What reads a library's DWARF: `:readelf` (the GNU dumper `_dwarf_dumper`
finds, as a subprocess) or `:libdw` (elfutils' libdw, in this process, through
`LibDW`). `REPLIBUILD_DWARF` chooses; unset, it is `:readelf`. libdw reads ELF
only, so asking for it anywhere else, or where it cannot be loaded, is an
error and never a silent fall back to the other reader: the two are meant to
give one answer, and a difference must be seen.
"""
function _dwarf_reader()::Symbol
    v = lowercase(strip(get(ENV, "REPLIBUILD_DWARF", "")))
    (isempty(v) || v == "readelf") && return :readelf
    v == "libdw" || error("REPLIBUILD_DWARF is $(repr(v)); it takes `readelf` or `libdw`")
    Sys.islinux() || error("REPLIBUILD_DWARF=libdw: libdw reads ELF, and this host's libraries are not ELF")
    LibDW.available() || error("REPLIBUILD_DWARF=libdw: libdw (Elfutils_jll) cannot be loaded on this host")
    return :libdw
end
