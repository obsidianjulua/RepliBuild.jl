# Wrapper/Utils/ModuleText.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Text both generators write around the calls: the library's identity, the
# preload snippets, `__init__`, argument docs.

"""
    _library_sha256(path) -> String

SHA-256 of a library file as lowercase hex, or `""` if it cannot be read.

Identifies the library's bytes, not a version. That is exactly the question a
generated wrapper needs answered, because its struct layouts, enum values and
blob sizes are a snapshot of one compilation — point it at a different build
and nothing complains, it just reads the wrong offsets. Links are reproducible
(`Compiler._reproducible_link_flags`): relinking the same IR gives the same
bytes, so a rebuild that changed nothing keeps the hash, and a wrapper diff
shows a new one only when the library is different.

This used to read the GNU build ID out of PT_NOTE. On ELF a build ID is only
present if the linker was asked to emit one, and RepliBuild never asks: the C
bucket links through `Clang_unified_jll` (see `_clang_for_c_bucket`), which
unlike the system driver emits no note by default, so every C library built
after that routing landed carried no build ID and the check silently did nothing. Hashing
the file depends on no linker flag, behaves identically for the C and C++
buckets, and is stronger — it also catches post-link modification.

The one thing it gives up: a build ID survives `strip`, a file hash does not.
Nothing in the pipeline strips (`[binary] strip_symbols` is parsed, not
consulted), so the hash is of the library as linked; stripping a library
*after* generating its wrapper will warn.
"""
function _library_sha256(path::AbstractString)::String
    isfile(path) || return ""
    try
        return bytes2hex(open(SHA.sha256, path))
    catch
        return ""    # unreadable file is not worth failing a build over
    end
end

"""
    _slice_declared_symbols(ir) -> Vector{String}

Symbols a slice module binds by `declare` — the exact set the JIT must resolve.

Re-derived from the slice IR that will SHIP rather than carried over from the
Slicer's bookkeeping, so the runtime check can never disagree with the file it
guards. Intrinsics are excluded: LLVM supplies those, they are never dlsym'd.
"""
function _slice_declared_symbols(ir::AbstractString)::Vector{String}
    syms = String[]
    for m in eachmatch(r"^declare[^@\n]*@\"?([A-Za-z0-9_.$]+)\"?\("m, ir)
        push!(syms, m.captures[1])
    end
    for m in eachmatch(r"^@\"?([A-Za-z0-9_.$]+)\"?\s*=\s*external\b"m, ir)
        push!(syms, m.captures[1])
    end
    return sort!(unique!(filter(s -> !startswith(s, "llvm."), syms)))
end

"""
    _extra_link_libs_snippet(config) -> String

`__init__` prologue that pre-loads `[ingest] extra_link_libs`, or `""` when the
config declares none.

**Must run BEFORE the main library is opened.** An ingested `.so` is someone
else's build: if it was linked without recording a dependency in `DT_NEEDED`, or
that dependency lives somewhere the loader will not search, opening the main
library fails with an undefined-symbol error naming a symbol this wrapper never
mentions — the least actionable error the pipeline can produce. Opening these
`RTLD_GLOBAL` first puts their symbols in the global namespace so resolution
succeeds.

Names follow the `-l` convention the TOML key is named for, so `"m"` means
`libm`. A value that is already a path or a full soname is passed through: the
candidates are tried in order and the first that opens wins.

`-l` is a LINK-time name and does not always survive into a runtime one. On
glibc ≥ 2.34 `m`, `pthread`, `dl` and `rt` are all merged into libc and
`/usr/lib/libm.so` is a linker script rather than an object, so `-lm` links and
`dlopen("libm.so")` fails — correctly, since there is nothing left to preload.
Prefer a full soname or a path (`"libfoo.so.1"`, `"/opt/foo/lib/libfoo.so"`) for
anything that genuinely needs loading.

This was declared, documented and serialized for its whole life without ever
being read — the only code that touched it was the TOML writer and a test
asserting it round-tripped through the parser. See `test_config_surface.jl`,
which now refuses that class.
"""
function _extra_link_libs_snippet(config)
    # Plain field access, not `getfield`: the config-surface guard finds consumers
    # by reading the source, and `getfield(config, :ingest)` is invisible to it —
    # it reported this very function's field as unconsulted.
    ing = config.ingest
    ing === nothing && return ""
    libs = ing.extra_link_libs
    isempty(libs) && return ""
    lit = "[" * join(("\"" * escape_string(l) * "\"" for l in libs), ", ") * "]"
    return """
        # [ingest] extra_link_libs — opened RTLD_GLOBAL before the main library so
        # its undefined symbols can resolve against them. `-l` naming: "m" => libm.
        for _lib in $lit
            _h = nothing
            for _cand in (_lib, "lib" * _lib, "lib" * _lib * ".so")
                _h = Libdl.dlopen(_cand, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL; throw_error = false)
                _h === nothing || break
            end
            _h === nothing && @warn "extra_link_libs: no candidate soname opened. Harmless if this names a library merged into libc (m, pthread, dl, rt on glibc >= 2.34) — there is nothing left to preload. Otherwise the main library may fail to resolve; use a full soname or path." lib=_lib
        end
"""
end

"""
    _link_dir_preload_snippet(config) -> String

`__init__` source opening `Compiler._link_dir_dlls(config)` before the main library:
Windows' stand-in for the rpath `[link] link_dirs` emits on ELF. Each DLL is
looked for next to the wrapper first (a build directory travels as a unit), then at
its build-time path: the same order as rpath's `\$ORIGIN` then the absolute dir.
Empty off Windows and when no link-dir DLL exists. Shared by both generators.

A library of a graph (`config.graph`, graph mode) links the graph's own
libraries, and the graph travels as one unit: the registry vendors its whole
output tree. Each of those DLLs is looked for where it sits in that unit,
relative to this wrapper, which is the copy the graph's wrapper for it has
already opened, then at its build-time path. A sibling lookup would miss it
(each library has its own directory), and the build-time path of a vendored
graph is the project's copy: a second module of that name, or a load error once
the project is gone. A DLL outside the graph's output keeps the sibling lookup.
Wrappers of single libraries are unchanged.
"""
function _link_dir_preload_snippet(config)
    dlls = _link_dir_dlls(config)
    isempty(dlls) && return ""
    graph = config.graph
    if graph !== nothing
        here = get_output_path(config)
        root = _canon_path(graph.out_dir) * "/"
        rel(d) = startswith(_canon_path(d), root) ? replace(relpath(d, here), '\\' => '/') : basename(d)
        entries = "[" * join(["(" * repr(rel(d)) * ", " * repr(d) * ")" for d in dlls], ", ") * "]"
        return """
        # [link] link_dirs DLLs, opened before the main library: PE has no RUNPATH,
        # and Windows binds an import to a module already loaded under that name.
        # They are libraries of this graph, opened where they sit in it, relative
        # to this file, before their build-time paths.
        for (_rel, _dll) in $entries
            _here = normpath(joinpath(@__DIR__, _rel))
            Libdl.dlopen(isfile(_here) ? _here : _dll, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
        end
"""
    end
    lit = "[" * join(repr.(dlls), ", ") * "]"
    return """
        # [link] link_dirs DLLs, opened before the main library: PE has no RUNPATH,
        # and Windows binds an import to a module already loaded under that name.
        for _dll in $lit
            _sib = joinpath(@__DIR__, basename(_dll))
            Libdl.dlopen(isfile(_sib) ? _sib : _dll, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
        end
"""
end

"""
    _arguments_doc(arg_docs) -> String

A wrapper docstring's `# Arguments` section, ending in a blank line, or
nothing for a function with no parameters (2026-12-06): the heading was
written over nothing, followed by two blank lines (the lua audit counted 51
such functions, its `LUA_*` constants). Both generators' docstrings.
"""
_arguments_doc(arg_docs) =
    isempty(arg_docs) ? "" : "# Arguments\n" * join(arg_docs, "\n") * "\n\n"

"""
    _note_members_left_out!(chunks, at, members, branches)

A byte blob's header comment counts its members, and its `getproperty` reads
only the ones it has a branch for: a member of a type no accessor can load
(a `long double`) has none, and nothing said so. lua's `luaL_Buffer_init`
said "4 members" and had accessors for three (the audit, 2026-12-05). This
writes the names that have no accessor on a comment line of their own above
`struct` in `chunks[at]`. A comment: nothing the module does changes.
`names` is the name each member's branch tests (`_blob_member_names`), in the
order of `members`; without it, the member's own.
"""
function _note_members_left_out!(chunks, at::Integer, members, branches; names = nothing)
    read = Set{String}(m.captures[1] for b in branches for m in eachmatch(r"s === :(\S+)", b))
    left = String[]
    for (i, m) in enumerate(members)
        n = get(m, "name", nothing)
        (n === nothing || isempty(String(n))) && continue
        k = names === nothing ? String(n) : names[i]
        k !== nothing && k in read || push!(left, String(n))
    end
    isempty(left) && return nothing
    chunk = chunks[at]
    i = findfirst(r"\n(?:mutable )?struct ", chunk)      # a named union is mutable
    i === nothing && return nothing
    chunks[at] = chunk[1:first(i)] * "# Left out, no accessor: " * join(left, ", ") * "\n" *
                 chunk[(first(i) + 1):end]
    return nothing
end

"""
    _column0(s) -> String

`s` with the indentation its non-blank lines share taken off, its blank lines
emptied and no trailing newline: a snippet ready to be indented where it goes.
"""
function _column0(s::AbstractString)::String
    lines = split(chomp(String(s)), '\n')
    ind = typemax(Int)
    for l in lines
        isempty(strip(l)) && continue
        ind = min(ind, length(l) - length(lstrip(l, ' ')))
    end
    ind == typemax(Int) && return ""
    return join((isempty(strip(l)) ? "" : String(l[(ind + 1):end]) for l in lines), "\n")
end

"""
    _init_function(steps) -> String

The text of a wrapper's `__init__` from its steps, in order: each step is
brought to column 0 (`_column0`) and indented four spaces under
`function __init__()`, and an empty step is left out. Both generators write
`__init__` this way. The steps used to be interpolated into one triple-quoted
template at three different columns, so one function had four indentation
levels and its last line left trailing spaces that the next section's banner
was written after (the lua and cjson audits, 2026-12-05). Whitespace only:
the parsed code is the same.
"""
function _init_function(steps)::String
    body = String[]
    for step in steps
        t = _column0(step)
        isempty(t) || push!(body, replace(t, r"^(?=.)"m => "    "))
    end
    return "function __init__()\n" * join(body, "\n") * "\nend\n"
end
