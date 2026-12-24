# Compiler/UnitTools.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Shared by the generated units: writing a unit, the probe compile and its
# per-row diagnostics, reading a unit's IR (definitions, what a row reaches),
# and what the libraries a library loads with provide.

"Write `text` to `path` only when it differs, so an unchanged unit keeps its IR cache entry."
function _write_if_changed(path::String, text::String)
    (isfile(path) && read(path, String) == text) && return false
    write(path, text)
    return true
end

"Does `text`, written to `path`, compile (`-fsyntax-only`, the project's flags)? `(ok, first error line)`."
function _unit_compiles(config::RepliBuildConfig, path::String, text::String)
    write(path, text)
    (ok, out) = _template_tu_compiles(config, path)
    lines = split(out, '\n')
    k = findfirst(l -> occursin("error", l), lines)
    msg = k === nothing ? strip(first(out, 200)) : strip(lines[k])
    return (ok, String(msg))
end

"""
    _unit_probe(config, path, text; ir = nothing, extra = String[]) -> (ok, output)

Compile `text`, written to `path`, with the project's flags and no error
limit: `-fsyntax-only`, or to LLVM IR at `ir` (`-O0`, no debug info), which
is what says whether the unit DEFINES a member or only declares it. `extra`
flags follow those.
"""
function _unit_probe(config::RepliBuildConfig, path::String, text::String; ir::Union{Nothing,String} = nothing,
                     extra::Vector{String} = String[])
    write(path, text)
    probe = _probe_compiler(:cpp)
    flags = get_compile_flags(config)
    incs  = ["-I$dir" for dir in get_include_dirs(config)]
    defs  = ["-D$(k)=$(v)" for (k, v) in config.compile.defines]
    mode  = ir === nothing ? ["-fsyntax-only"] : ["-O0", "-g0", "-S", "-emit-llvm", "-o", ir]
    errbuf = IOBuffer()
    try
        p = run(pipeline(ignorestatus(`$probe $flags $incs $defs -ferror-limit=0 $mode $extra $path`),
                         stdout = devnull, stderr = errbuf))
        return (p.exitcode == 0, String(take!(errbuf)))
    catch e
        return (false, "probe compiler unavailable: $e")
    end
end

"""
    _unit_bad_lines(output, path) -> Dict{Int,String}

The lines of the unit at `path` a compiler's diagnostics name, each with the
error it belongs to. An error at a line of the unit is that line's; a note
there (`in instantiation of … requested here`) belongs to the error printed
before it, which sits in a header.
"""
function _unit_bad_lines(output::AbstractString, path::AbstractString)::Dict{Int,String}
    bad = Dict{Int,String}()
    last_error = ""
    unit = basename(path)
    for line in split(output, '\n')
        m = match(r"^(.*?):(\d+):\d+: (fatal error|error|note): (.*)$", line)
        m === nothing && continue
        kind = m.captures[3]
        kind == "note" || (last_error = String(strip(m.captures[4])))
        basename(String(m.captures[1])) == unit || continue
        get!(bad, parse(Int, m.captures[2]), isempty(last_error) ? String(strip(m.captures[4])) : last_error)
    end
    return bad
end

# An IR name after `@`: a quoted string or the characters LLVM allows bare.
const _IR_NAME = raw"(\"[^\"]*\"|[-a-zA-Z$._0-9]+)"
_ir_unquote(n::AbstractString) = startswith(n, "\"") ? String(n[2:end-1]) : String(n)

# The part of a global's line before its `global`, `constant` or `alias`
# word: where `external` and `extern_weak` say it is no definition.
function _ir_global_head(rhs::AbstractString)
    m = match(r"\b(?:global|constant|alias|ifunc)\b", rhs)
    return m === nothing ? rhs : SubString(rhs, 1, m.offset - 1)
end

"""
    _ir_defined_symbols(ir_files) -> Set{String}

Every name the IR files define: functions (`define`), global variables and
constants that are not `external`, and aliases, whatever their linkage or
visibility. What a library's own linked IR defines, hidden definitions
included, which its generated units may call.
"""
function _ir_defined_symbols(ir_files)::Set{String}
    names = Set{String}()
    fn = Regex("@" * _IR_NAME * raw"\(")
    gv = Regex("^@" * _IR_NAME * raw" = (.*)$")
    for f in ir_files
        isfile(f) || continue
        for line in eachline(f)
            if startswith(line, "define ")
                m = match(fn, line)
                m === nothing || push!(names, _ir_unquote(m.captures[1]))
            elseif startswith(line, "@")
                m = match(gv, line)
                m === nothing && continue
                occursin(r"\bextern(?:al|_weak)\b", _ir_global_head(m.captures[2])) && continue
                push!(names, _ir_unquote(m.captures[1]))
            end
        end
    end
    return names
end

"""
    _ir_symbol_graph(ir_path) -> (defined, declared, weak)

What a module defines and what each definition names: `defined` maps every
function, global and alias the module defines to the names its body, its
initializer or its aliasee mention; `declared` is every name it only
declares, and `weak` those declared `extern_weak`, which the loader leaves
null when nothing defines them.
"""
function _ir_symbol_graph(ir_path::AbstractString)
    defined = Dict{String,Vector{String}}()
    declared = Set{String}()
    weak = Set{String}()
    ref = Regex("@" * _IR_NAME)
    fn = Regex("@" * _IR_NAME * raw"\(")
    gv = Regex("^@" * _IR_NAME * raw" = (.*)$")
    refs_in(text, self) = unique!(String[n for n in (_ir_unquote(m.captures[1]) for m in eachmatch(ref, text)) if n != self])
    current = nothing
    body = String[]
    for line in eachline(ir_path)
        if current !== nothing
            if line == "}"
                defined[current] = unique!(body)
                current = nothing
            else
                append!(body, refs_in(line, current))
            end
            continue
        end
        if startswith(line, "define ")
            m = match(fn, line)
            m === nothing && continue
            current = _ir_unquote(m.captures[1])
            body = refs_in(line, current)
            if endswith(rstrip(line), "}")         # a body on the define line itself
                defined[current] = unique!(body)
                current = nothing
            end
        elseif startswith(line, "declare ")
            m = match(fn, line)
            m === nothing && continue
            n = _ir_unquote(m.captures[1])
            push!(declared, n)
            occursin("extern_weak", line) && push!(weak, n)
        elseif startswith(line, "@")
            m = match(gv, line)
            m === nothing && continue
            n = _ir_unquote(m.captures[1])
            head = _ir_global_head(m.captures[2])
            if occursin(r"\bextern_weak\b", head)
                push!(declared, n); push!(weak, n)
            elseif occursin(r"\bexternal\b", head)
                push!(declared, n)
            else
                defined[n] = refs_in(m.captures[2], n)
            end
        end
    end
    return (defined, declared, weak)
end

"""
Names a library resolves with no IR defining them and no shared library
exporting them: what the static linker supplies (`__dso_handle` from the
start files, the GOT and dynamic section, section bounds), and the
toolchain's own helpers. A name that is not C++ (no `_Z`) and starts with
`__` is taken for the latter (libgcc's and compiler-rt's builtins, linked
statically): a library's own C function with such a name that nothing
defines is then left to the link, which still refuses the unit.
"""
function _linker_provided(n::AbstractString)::Bool
    n in ("__dso_handle", "_GLOBAL_OFFSET_TABLE_", "_DYNAMIC", "__ImageBase", "_init", "_fini") && return true
    (startswith(n, "__start_") || startswith(n, "__stop_") || startswith(n, "llvm.")) && return true
    return startswith(n, "__") && !startswith(n, "_Z")
end

"""
    _unit_reach(graph, provides) -> function (roots) -> Union{Nothing,String}

For a module's symbol graph (`_ir_symbol_graph`) and the names everything
it will be linked and loaded with defines (`provides`), a function of a
row's root names that answers the first name the roots reach, through the
module's own definitions, that nothing defines, or `nothing`. A root the
module neither defines nor declares is not part of it (a constructor the
unit's guard declined) and reaches nothing. Answers are remembered across
rows.
"""
function _unit_reach(graph, provides::AbstractSet{String})
    (defined, declared, weak) = graph
    memo = Dict{String,Union{Nothing,String}}()
    function visit(n::String)
        haskey(memo, n) && return memo[n]
        if haskey(defined, n)
            memo[n] = nothing                  # a cycle back here reaches nothing new
            for r in defined[n]
                x = visit(r)
                if x !== nothing
                    memo[n] = x
                    return x
                end
            end
            return nothing
        end
        r = (n in provides || n in weak || _linker_provided(n)) ? nothing : n
        memo[n] = r
        return r
    end
    return roots -> begin
        for n in roots
            (haskey(defined, n) || n in declared) || continue
            x = visit(String(n))
            x === nothing || return x
        end
        nothing
    end
end

"""
    _runpath_dirs(dynamic_section, origin) -> Vector{String}

The `DT_RUNPATH` (else `DT_RPATH`) directories of GNU `readelf -d` output,
`\$ORIGIN` read as `origin`, in the file's order.
"""
function _runpath_dirs(dynamic_section::AbstractString, origin::AbstractString)::Vector{String}
    m = match(r"\(RUNPATH\)\s+Library runpath:\s*\[([^\]]*)\]", dynamic_section)
    m === nothing && (m = match(r"\(RPATH\)\s+Library rpath:\s*\[([^\]]*)\]", dynamic_section))
    m === nothing && return String[]
    return String[replace(String(d), r"\$\{?ORIGIN\}?" => origin) for d in split(m.captures[1], ':') if !isempty(d)]
end

"""
    _ldconfig_paths(listing; arch) -> Dict{String,String}

`soname => path` from `ldconfig -p`, the first entry of the host's
architecture (`x86-64`, `AArch64`) for each soname, else the first.
"""
function _ldconfig_paths(listing::AbstractString; arch::Symbol = Sys.ARCH)::Dict{String,String}
    tag = arch === :x86_64 ? "x86-64" : arch === :aarch64 ? "AArch64" : string(arch)
    best = Dict{String,String}()
    other = Dict{String,String}()
    for line in split(listing, '\n')
        m = match(r"^\s*(\S+)\s+\(([^)]*)\)\s+=>\s+(\S+)\s*$", line)
        m === nothing && continue
        (so, tags, path) = (String(m.captures[1]), String(m.captures[2]), String(m.captures[3]))
        occursin(tag, tags) ? get!(best, so, path) : get!(other, so, path)
    end
    for (so, path) in other
        get!(best, so, path)
    end
    return best
end

const _SYSTEM_LIBRARY_DIRS = ("/lib64", "/usr/lib64", "/lib", "/usr/lib",
                              "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
                              "/lib/aarch64-linux-gnu", "/usr/lib/aarch64-linux-gnu")

"""
    _load_closure_names(lib_path) -> Union{Nothing,Set{String}}

What the shared libraries `lib_path` loads with define: every `DT_NEEDED`
entry, its own, and so on, each found as the loader finds it (the needing
file's runpath, then the loader's cache, then the system directories) and
read from its dynamic symbol table (`_runtime_defined_names`). Read from
files, never by loading one. `nothing` when one cannot be found or read,
and on PE, which resolves its imports at link time.
"""
function _load_closure_names(lib_path::AbstractString)::Union{Nothing,Set{String}}
    host_record_abi() === :win64 && return nothing
    cache = let (out, code) = try BuildBridge.execute("ldconfig", ["-p"]) catch; ("", 1) end
        code == 0 ? _ldconfig_paths(out) : Dict{String,String}()
    end
    names = Set{String}()
    seen = Set{String}()
    queue = String[String(lib_path)]
    while !isempty(queue)
        path = popfirst!(queue)
        (out, code) = try BuildBridge.execute("readelf", ["-d", path]) catch; ("", 1) end
        code == 0 || return nothing
        dirs = _runpath_dirs(out, dirname(path))
        for so in _needed_sonames(out)
            so in seen && continue
            push!(seen, so)
            found = nothing
            for d in vcat(dirs, [dirname(get(cache, so, ""))], collect(_SYSTEM_LIBRARY_DIRS))
                isempty(d) && continue
                p = joinpath(d, so)
                isfile(p) && (found = p; break)
            end
            found === nothing && return nothing
            defs = _runtime_defined_names(found)
            defs === nothing && return nothing
            union!(names, defs)
            push!(queue, found)
        end
    end
    return names
end

"""
    _library_provides(linked_ir, binary_path) -> Union{Nothing,Set{String}}

What a generated unit linked into a library may call: what the library's own
linked IR defines (`_ir_defined_symbols`: hidden definitions included), what
the built file defines (`_image_defined_names`: a static archive's too), and
what every library it loads with exports (`_load_closure_names`). `nothing`
when one of the last two cannot be read.
"""
function _library_provides(linked_ir, binary_path::AbstractString)::Union{Nothing,Set{String}}
    closure = _load_closure_names(binary_path)
    closure === nothing && return nothing
    image = _image_defined_names(binary_path)
    image === nothing && return nothing
    return union!(_ir_defined_symbols(_ir_list(linked_ir)), closure, image)
end

"""
    _image_defined_names(binary_path) -> Union{Nothing,Set{String}}

Every name the built file itself defines, from its full symbol table (`nm
--defined-only`): hidden and local definitions, and what a static archive
it was linked with brought in, which neither its IR nor the libraries it
loads with show.
"""
function _image_defined_names(binary_path::AbstractString)::Union{Nothing,Set{String}}
    (out, code) = try BuildBridge.execute("nm", ["--defined-only", String(binary_path)]) catch; ("", 1) end
    code == 0 || return nothing
    names = Set{String}()
    for line in split(out, '\n')
        f = split(line)
        length(f) >= 3 && push!(names, String(f[3]))
    end
    return names
end

"The names an IR file defines and the names it only declares."
function _ir_defined_declared(ir_path::AbstractString)
    defined = Set{String}()
    declared = Set{String}()
    for line in eachline(ir_path)
        isdef = startswith(line, "define ")
        (isdef || startswith(line, "declare ")) || continue
        m = match(r"@((?:[\w\.\$]|\\[0-9a-fA-F]{2})+|\"[^\"]*\")\(", line)
        m === nothing && continue
        push!(isdef ? defined : declared, String(strip(m.captures[1], '"')))
    end
    return (defined, declared)
end

# Linkages under which a second definition of the same name is merged or
# invisible, never a link error.
const _MERGEABLE_LINKAGES = ("private", "internal", "available_externally", "linkonce", "linkonce_odr",
                             "weak", "weak_odr", "common", "appending", "extern_weak")
_has_mergeable_linkage(head::AbstractString) =
    any(w -> occursin(Regex("(?:^|\\s)" * w * "(?:\\s|\$)"), head), _MERGEABLE_LINKAGES)

"""
    _strong_definitions(ir_path) -> Vector{String}

The functions and variables an IR file defines with external linkage and no
ODR merging (`define void @f(`, `@g = global`): a second definition of one of
these anywhere in the link is "multiple definition of", an error. An inline
function, a template instantiation, a `static` and a declaration are none of
them (`linkonce_odr`, `weak_odr`, `internal`, `declare`, `external global`).
"""
function _strong_definitions(ir_path::AbstractString)::Vector{String}
    out = String[]
    name = raw"((?:[\w\.\$]|\\[0-9a-fA-F]{2})+|\"[^\"]*\")"
    fn = Regex("@" * name * raw"\(")
    var = Regex("^@" * name * raw" = (.*?)\b(?:global|constant)\b")
    for line in eachline(ir_path)
        if startswith(line, "define ")
            m = match(fn, line)
            m === nothing && continue
            _has_mergeable_linkage(SubString(line, 8, m.offset - 1)) && continue
            push!(out, String(strip(m.captures[1], '"')))
        elseif startswith(line, "@")
            m = match(var, line)
            m === nothing && continue
            head = m.captures[2]
            (occursin(r"(?:^|\s)external(?:\s|$)", head) || _has_mergeable_linkage(head)) && continue
            push!(out, String(strip(m.captures[1], '"')))
        end
    end
    return sort!(unique!(out))
end
