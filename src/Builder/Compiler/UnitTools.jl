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
    return (ok, _first_error_line(out))
end

"""
    _first_error_line(output) -> String

The first line of a compiler's output that is an error (`…: error: …`,
`…: fatal error: …`), else the start of the output. Not any line with the word
in it: `In file included from /src/error_codes/x.cpp:2:` names a path.
"""
function _first_error_line(output::AbstractString)::String
    lines = split(output, '\n')
    k = findfirst(l -> occursin("error: ", l), lines)
    return String(strip(k === nothing ? first(output, 200) : lines[k]))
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
    incs  = include_args(config)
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

"A symbol's demangled name, or the symbol itself where it has none (a C function, a variable)."
_demangled_or_self(symbol::AbstractString)::String = something(_demangle(String(symbol)), String(symbol))

"""
    _defining_headers_in_block(defined, block) -> Dict{String,String}

The headers of a unit's include block that make it define something of the
library's own, each with one symbol it brings, judged where the unit includes
them. `defined(headers, tag)` compiles the headers in that order and answers
the foreign definitions (`_foreign_strong_definitions`), or `nothing` where
they do not compile; `tag` names the compile's files.

The header at `i` is blamed for what `block[1:i]` defines and `block[1:i-1]`
does not. That judges a header the unit compiles only after another one
(spdlog's `details/thread_pool-inl.h`, whose class header uses an enum
declared in `async_logger.h`), which compiled by itself could not be judged
at all. What a prefix defines only grows, so the prefixes are bisected, the
halves of a round in parallel: a header at fault costs about log2 of the
block's length in compiles, not one per header. The blamed headers are taken
out and the rest asked again, since one of them may include a header that was
blamed. A prefix that does not compile (it ends inside a scope a later header
closes) is passed over for its neighbour, and headers no compiling prefix
tells apart are not blamed.
"""
function _defining_headers_in_block(defined, block::AbstractVector)::Dict{String,String}
    bad = Dict{String,String}()
    left = String[String(h) for h in block]
    sweep = 0
    while !isempty(left)
        sweep += 1
        whole = defined(left, "b$(sweep)_$(length(left))")
        (whole === nothing || isempty(whole)) && break
        named = _block_definers(defined, left, Set{String}(whole), sweep)
        isempty(named) && break
        merge!(bad, named)
        filter!(h -> !haskey(named, h), left)
    end
    return bad
end

# One sweep of `_defining_headers_in_block` over a block that defines `whole`.
function _block_definers(defined, block::Vector{String}, whole::Set{String}, sweep::Int)::Dict{String,String}
    named = Dict{String,String}()
    # Prefix lengths and what each defines: something between `lo` and `hi` brings the difference.
    Span = Tuple{Int,Set{String},Int,Set{String}}
    spans = Span[(0, Set{String}(), length(block), whole)]
    while !isempty(spans)
        halves = Vector{Vector{Span}}(undef, length(spans))
        let spans = spans
            Threads.@threads for s in eachindex(spans)
                (lo, dlo, hi, dhi) = spans[s]
                halves[s] = Span[]
                # The middle first, then its neighbours, nearest first.
                for m in sort!(collect(lo+1:hi-1); by = m -> abs(m - (lo + hi) ÷ 2))
                    d = defined(block[1:m], "b$(sweep)_$(m)")
                    d === nothing && continue
                    dm = Set{String}(d)
                    halves[s] = Span[(lo, dlo, m, dm), (m, dm, hi, dhi)]
                    break
                end
            end
        end
        spans = Span[]
        for h in Iterators.flatten(halves)
            (lo, dlo, hi, dhi) = h
            brings = setdiff(dhi, dlo)
            isempty(brings) && continue
            hi - lo == 1 ? (named[block[hi]] = minimum(brings)) : push!(spans, h)
        end
    end
    return named
end

# How many prefixes of an include block `_append_headers!` compiles at once.
const _PREFIX_POINTS = 8

"`f(x, i)` for every element of `xs`, in parallel, in order."
function _each_verdict(f, xs::AbstractVector)
    out = Vector{Union{Nothing,String}}(nothing, length(xs))
    Threads.@threads for i in eachindex(xs)
        out[i] = f(xs[i], i)
    end
    return out
end

"""
    _append_headers!(block, hs, compiles, tag) -> Vector{String}

Append `hs` to `block` (which compiles) in order, less the headers at fault,
which are returned. The header at fault is the last one of the shortest prefix
that does not compile, found by bisecting the prefixes, a few at a time in
parallel; what follows it is then judged without it. So a header is blamed for
what it does where it stands, never for failing by itself.
"""
function _append_headers!(block::Vector{String}, hs::AbstractVector, compiles, tag::AbstractString)::Vector{String}
    bad = String[]
    left = String[String(h) for h in hs]
    step = 0
    while !isempty(left)
        compiles(vcat(block, left), "$(tag)_$(step)") === nothing && (append!(block, left); break)
        (lo, hi) = (0, length(left))
        while hi - lo > 1
            step += 1
            points = unique(Int[lo + cld(k * (hi - lo), _PREFIX_POINTS + 1) for k in 1:_PREFIX_POINTS])
            filter!(<(hi), points)
            let left = left, step = step
                verdicts = _each_verdict((n, i) -> compiles(vcat(block, left[1:n]), "$(tag)_$(step)_$(i)"), points)
                k = findfirst(!isnothing, verdicts)
                (lo, hi) = k === nothing ? (points[end], hi) : (k == 1 ? lo : points[k-1], points[k])
            end
        end
        append!(block, left[1:lo])
        push!(bad, left[hi])
        left = left[hi+1:end]
        step += 1
    end
    return bad
end

"""
    _settle_include_block(compiles, groups) -> (block, left_out)

An include block that compiles, of the headers of `groups` (lists, in order):
every header that can be in it, and `left_out`, the others with the compiler's
error (header => why). `compiles(headers, tag)` compiles exactly those headers
in that order and answers `nothing`, or the error; `tag` names its files.

A header that compiles only after another one is right where the other comes
first, so none is left out for failing by itself: that is a hint, asked in
parallel, of which ones to try in their place, after the headers before them.
One that does not compile there goes behind the others (concurrencpp's
`errors.h`, which uses a macro of a header that sorts after it), and is left out
only when it does not compile there either.

A group is settled before the next one is looked at, and a later group never
costs an earlier one a header: a kind of row that is new to a unit puts the
headers only it brings in a group of its own, after the rest.
"""
function _settle_include_block(compiles, groups)
    block = String[]
    behind = String[]
    why = Dict{String,String}()
    for (g, group) in enumerate(groups)
        new = String[h for h in unique(String[String(h) for h in group]) if !(h in block || h in behind)]
        isempty(new) && continue
        if compiles(vcat(block, new), "g$(g)") === nothing
            append!(block, new)
        else
            first_error = _each_verdict((h, i) -> compiles(vcat(block, [h]), "g$(g)a$(i)"), new)
            fine = Set{String}(new[i] for i in eachindex(new) if first_error[i] === nothing)
            in_place = _each_verdict(new) do h, i
                h in fine ? nothing : compiles(vcat(block, String[x for x in new[1:i-1] if x in fine], [h]), "g$(g)p$(i)")
            end
            append!(behind, String[new[i] for i in eachindex(new) if in_place[i] !== nothing])
            append!(behind, _append_headers!(block, String[new[i] for i in eachindex(new) if in_place[i] === nothing],
                                             compiles, "g$(g)w"))
        end
        # Behind the others, as long as one more of them compiles there.
        round = 0
        while !isempty(behind)
            round += 1
            verdicts = let round = round
                _each_verdict((h, i) -> compiles(vcat(block, [h]), "g$(g)b$(round)_$(i)"), behind)
            end
            foreach(i -> verdicts[i] === nothing || (why[behind[i]] = verdicts[i]), eachindex(behind))
            fits = String[behind[i] for i in eachindex(behind) if verdicts[i] === nothing]
            isempty(fits) && break
            behind = vcat(String[h for h in behind if !(h in fits)],
                          _append_headers!(block, fits, compiles, "g$(g)c$(round)"))
        end
    end
    return (block, Dict{String,String}(h => why[h] for h in behind))
end

"""
A generated unit's include block across the rounds that judge its rows
(`_settle_block!`, `_unit_block!`): `order`, the headers as they were settled,
where the block as planned did not compile; `known`, the last block seen to
compile; `refused`, a smaller one that did not.
"""
mutable struct _UnitBlock
    compiles::Any
    order::Vector{String}
    known::Vector{String}
    refused::Vector{String}
end
_UnitBlock(compiles) = _UnitBlock(compiles, String[], String[], String[])

_in_settled_order(u::_UnitBlock, hs) =
    isempty(u.order) ? String[String(h) for h in hs] :
    vcat(String[h for h in u.order if h in hs], String[h for h in hs if !(h in u.order)])

"""
    _settle_block!(u, planned, groups) -> Dict{String,String}

Make `u`'s block one that compiles: `planned` where that does, and then nothing
about the unit changes; else what `_settle_include_block` makes of `groups()`,
whose left-out headers are returned.
"""
function _settle_block!(u::_UnitBlock, planned, groups)::Dict{String,String}
    planned = _in_settled_order(u, planned)
    u.refused = String[]
    u.known = planned
    (isempty(planned) || u.compiles(planned, "whole") === nothing) && return Dict{String,String}()
    (block, bad) = _settle_include_block(u.compiles, groups())
    u.known = block
    u.order = copy(block)
    return bad
end

"""
    _unit_block!(u, hs) -> Vector{String}

The include block for the headers `hs` the rows left in the unit list. A row
that leaves can take away the header another one compiles after, so a block
smaller than the last one that compiled is compiled first, and where it does
not, the last one stays.
"""
function _unit_block!(u::_UnitBlock, hs)::Vector{String}
    block = _in_settled_order(u, hs)
    (block == u.known || block == u.refused) && return u.known
    issubset(block, u.known) || return block
    u.compiles(block, "less") === nothing ? (u.known = block) : (u.refused = block)
    return u.known
end

"What the build says of the headers a generated unit had to leave out (header => the compiler's error)."
_left_out_line(bad::AbstractDict)::String =
    "left out $(length(bad)) header(s) that do not compile, in their place or after the others: " *
    join(String["$(basename(h)) ($(bad[h]))" for h in first(sort!(collect(String, keys(bad))), 8)], "; ") *
    (length(bad) > 8 ? "; …" : "")

"Why a row is not in a generated unit whose include block had to leave its header out (`_settle_include_block`)."
_left_out_reason(header::AbstractString, why::AbstractString) =
    _LEFT_OUT_HEADER * " ($(basename(header)): $why)"
const _LEFT_OUT_HEADER = "its header does not compile, in its place or after the library's other headers"
