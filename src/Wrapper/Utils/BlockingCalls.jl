# Wrapper/Utils/BlockingCalls.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# `[wrap] blocking`: which functions wait, and the call a wrapper makes to one.
#
# One derivation for both generators and every call they emit. A generator
# writes its calls as always; `_with_blocking_calls` reads the finished text and
# makes each call of a named function's SYMBOL one during which Julia's
# collector may run (`Runtime/BlockingCalls.jl`), whichever emitter wrote it: a
# plain `ccall`, a variadic `@ccall`, a thunk by name or by its slot, a
# finalizer. So a recipe without the key wraps byte for byte as before.

"""
    _BlockingCalls(patterns)

What `[wrap] blocking` comes to in one wrap, or over the libraries of a graph.
Per pattern: `symbols`, the functions it names (and, by class, what ends an
object whose destructor it names); `classes`, those destructors' classes;
`excluded`, whether it names a function `exclude_symbols` left out; `never`, the
functions it names that never return, whose calls stay plain. `called`:
the symbols the wrappers' text calls so, each with the name to report.
"""
struct _BlockingCalls
    patterns::Vector{String}
    symbols::Dict{String,Set{String}}
    classes::Dict{String,Set{String}}
    excluded::Set{String}
    never::Dict{String,Set{String}}
    called::Dict{String,String}
    labels::Dict{String,String}
end
_BlockingCalls(patterns::AbstractVector) =
    _BlockingCalls(unique(String[String(p) for p in patterns]), Dict(String(p) => Set{String}() for p in patterns),
                   Dict(String(p) => Set{String}() for p in patterns), Set{String}(),
                   Dict(String(p) => Set{String}() for p in patterns), Dict{String,String}(), Dict{String,String}())

# The wrap's own, while a generator runs: `_is_blocking`.
const _BLOCKING = Ref{Union{Nothing,_BlockingCalls}}(nothing)

"`with_renames(f, renames)`, with `b` as what `_is_blocking` answers from while the generator `f` runs."
function with_blocking_calls(f, b::_BlockingCalls, renames::AbstractDict)
    before = _BLOCKING[]
    _BLOCKING[] = b
    try
        return with_renames(f, renames)
    finally
        _BLOCKING[] = before
    end
end

"Whether the recipe names the function `symbol` in `[wrap] blocking`: it is then never an `llvmcall`."
_is_blocking(symbol::AbstractString)::Bool =
    _BLOCKING[] !== nothing && any(s -> symbol in s, values(_BLOCKING[].symbols))

_no_spaces(s) = replace(String(s), " " => "")
_is_destructor_row(f) = startswith(String(get(f, "name", "")), "~")

# The function a row of the build's own makes the call of, or "": a call that
# leaves default arguments out, one through the vtable, `new` with a
# constructor, a class's own version of a virtual function.
function _stands_for(f)::String
    for k in ("default_arguments", "virtual_dispatch", "heap_constructor", "virtual_base")
        r = get(f, k, nothing)
        r isa AbstractDict && !isempty(String(get(r, "of", ""))) && return String(r["of"])
    end
    return ""
end

# What a pattern is tried on, as `_apply_symbol_filter!` does: the name, the
# symbol, and the signature without its return type.
function _blocking_spellings(f)::Vector{String}
    out = String[String(get(f, "name", "")), String(get(f, "mangled", "")), _own_signature(String(get(f, "demangled", "")))]
    of = _stands_for(f)
    if !isempty(of)
        push!(out, of)
        d = _demangle(of)
        d === nothing || append!(out, (_own_signature(d), String(last(_qualified_name_parts(d)))))
    end
    return out
end

# A record's C++ name, and its destructor as C++ spells it.
_record_cpp_name(key, info) = (s = String(something(get(info, "scope", ""), "")); isempty(s) ? String(key) : "$s::$key")
_destructor_spelling(cls) = (n = replace(_cpp_innermost_scope(cls), r"<.*$"s => ""); ("~$n", "$cls::~$n()"))

"""
    _match_blocking!(b, metadata, before)

Try every pattern of `b` on every function the wrap may bind
(`metadata["functions"]`), exactly as `exclude_symbols` is tried, and on the
destructor of every C++ record, which need not be a function of the library (the
build then compiled the `delete`).

A function the build knows never returns (`noreturn`, `Compiler._mark_noreturn!`)
is left a plain call whatever names it: one that leaves by `longjmp`
(`luaL_error`, `png_error`) skips the end of the call, where Julia hears that the
thread is back, and the collector then runs without stopping a thread that is in
Julia code again (measured 2026-12-31). `wrap` names them, and says so when the
metadata is from before the build recorded it. `before` holds the functions as they were
before `exclude_symbols`.
"""
function _match_blocking!(b::_BlockingCalls, metadata::AbstractDict, before::AbstractVector; cpp::Bool)
    isempty(b.patterns) && return b
    rows = [f for f in get(metadata, "functions", Any[]) if f isa AbstractDict]
    kept = Set{String}(String(get(f, "mangled", "")) for f in rows)
    spelled = [(f, _blocking_spellings(f)) for f in rows]
    gone = [_blocking_spellings(f) for f in before if f isa AbstractDict && !(String(get(f, "mangled", "")) in kept)]
    records = !cpp ? String[] :
        sort!(String[_record_cpp_name(k, v) for (k, v) in get(metadata, "struct_definitions", Dict{String,Any}())
                     if v isa AbstractDict && !startswith(String(k), "__enum__")])
    for f in rows
        d = _own_signature(String(get(f, "demangled", "")))
        b.labels[String(get(f, "mangled", ""))] = String(first(split(isempty(d) ? String(get(f, "name", "")) : d, '(')))
    end
    for p in b.patterns
        re = _glob_to_regex(p)
        hit(xs) = any(x -> occursin(re, x), xs)
        for (f, xs) in spelled
            hit(xs) || continue
            if get(f, "noreturn", false) === true
                push!(b.never[p], b.labels[String(get(f, "mangled", ""))])
                continue
            end
            push!(b.symbols[p], String(get(f, "mangled", "")))
            _is_destructor_row(f) && push!(b.classes[p], _no_spaces(get(f, "class", "")))
        end
        for cls in records
            hit(_destructor_spelling(cls)) && push!(b.classes[p], _no_spaces(cls))
        end
        any(hit, gone) && push!(b.excluded, p)
    end
    left = sort!(collect(union(Set{String}(), values(b.never)...)))
    isempty(left) ||
        println("  wrap: $(length(left)) function(s) named in [wrap] blocking never return to their caller, and are called as before: ",
                join(first(left, 8), ", "), length(left) > 8 ? ", …" : "")
    all(f -> haskey(f, "noreturn"), rows) ||
        println("  wrap: [wrap] blocking cannot tell which functions never return to their caller (`luaL_error`), and those must ",
                "not be named: the library was built before RepliBuild recorded it. Run RepliBuild.build again")
    # Every variant of a named destructor, whichever a pattern named by symbol.
    for f in rows, p in b.patterns
        _is_destructor_row(f) && _no_spaces(get(f, "class", "")) in b.classes[p] && push!(b.symbols[p], String(get(f, "mangled", "")))
    end
    return b
end

"""
    _blocking_enders!(b, metadata, deleters)

A named destructor covers every way the wrapper ends an object of its class.
`deleters` are the generator's, `(class key, symbol)`: what `Managed<X>` and a
factory class's finalizer call. From the metadata, what ends an object held by
value, and one held by a smart pointer.
"""
function _blocking_enders!(b::_BlockingCalls, metadata::AbstractDict, deleters)
    all(isempty, values(b.classes)) && return b
    defs = get(metadata, "struct_definitions", Dict{String,Any}())
    # A key as the generator may spell it (a factory class is under its Julia name).
    names = Dict{String,Set{String}}()
    for (k, v) in defs
        (v isa AbstractDict && !startswith(String(k), "__enum__")) || continue
        for spelling in unique((String(k), String(_sanitize_cpp_type_name(String(k)))))
            push!(get!(Set{String}, names, spelling), _no_spaces(_record_cpp_name(k, v)))
        end
    end
    enders = Tuple{Set{String},String}[(get(names, String(k), Set{String}([_no_spaces(k)])), String(s)) for (k, s) in deleters]
    own = get(metadata, "ownership", nothing)
    types = own isa AbstractDict ? get(own, "types", nothing) : nothing
    for (k, t) in (types isa AbstractDict ? types : ())
        (t isa AbstractDict && get(t, "ends", false) == true) || continue
        of = get(names, String(k), Set{String}())
        to = get(t, "pointee", nothing)
        to isa AbstractDict && (of = Set{String}([_no_spaces(get(to, "type", ""))]))
        push!(enders, (of, String(get(t, "end_symbol", ""))))
    end
    for p in b.patterns, (classes, symbol) in enders
        for c in classes
            c in b.classes[p] || continue
            push!(b.symbols[p], symbol)
            get!(b.labels, symbol, string(c, "::", first(_destructor_spelling(c))))
        end
    end
    return b
end

# The end of the call whose `(` is at `i`: string and character literals hold no parenthesis of it.
function _call_end(text::AbstractString, i::Int)::Int
    depth = 0
    n = lastindex(text)
    while i <= n
        c = text[i]
        if c == '"'
            i = nextind(text, i)
            while i <= n && text[i] != '"'
                i = nextind(text, i, text[i] == '\\' ? 2 : 1)
            end
        elseif c == '('
            depth += 1
        elseif c == ')'
            (depth -= 1) == 0 && return i
        end
        i = nextind(text, i)
    end
    Base.error("internal error: a call in the generated wrapper has no end")
end

const _BLOCKING_DOC = "Julia's other threads keep running while this waits (`[wrap] blocking`).\n"

"""
    _with_blocking_calls(text, b) -> String

The finished wrapper `text` with every call of a function `b` names made so that
Julia's collector can run meanwhile, and a line saying so in the docstring of
each function that makes one. Nothing else moves. The calls, by the symbol they
name:

  * `ccall((:f, LIBRARY_PATH), …)`, and a virtual call's `:thunk_<f>`, inside
    `RepliBuild.BlockingCalls.@gc_safe(…)`;
  * `@ccall LIBRARY_PATH.var"f"(…; …)`, which gains `gc_safe = true`;
  * `JITManager.invoke` and `invoke_aot_ptr` of its thunk, `BlockingCalls`' own;
  * the kind an object held by value is ended by, which is told (`waits!`).
"""
function _with_blocking_calls(text::AbstractString, b::_BlockingCalls)::String
    named = union(Set{String}(), values(b.symbols)...)
    isempty(named) && return String(text)
    slots = Dict{String,String}(String(m[1]) => String(m[2]) for m in
                                eachmatch(r"\((_FPTR_\w+), \"_mlir_ciface_(\S+?)_thunk(?:_inplace)?\"\)", text))
    edits = Tuple{UnitRange{Int},String}[]               # what is replaced, by what (an empty range is an insertion)
    said(s) = (b.called[s] = get(b.labels, s, s); true)
    called = Int[]                                       # where a call was changed
    for m in eachmatch(r"(?<![\w@.])ccall\(\(:([^,\s()]+), (?:THUNKS_)?LIBRARY_PATH\)", text)
        s = replace(String(m[1]), r"^thunk_(?=_Z)" => "")
        (s in named && said(s)) || continue
        stop = _call_end(text, m.offset + 5)
        push!(edits, (m.offset:m.offset-1, "RepliBuild.BlockingCalls.@gc_safe("), (stop+1:stop, ")"))
        push!(called, m.offset)
    end
    for m in eachmatch(r"@ccall (?=LIBRARY_PATH\.var\"([^\"]+)\"\()", text)
        (String(m[1]) in named && said(String(m[1]))) || continue
        at = m.offset + ncodeunits(m.match)
        push!(edits, (at:at-1, "gc_safe = true "))
        push!(called, m.offset)
    end
    for m in eachmatch(r"RepliBuild\.JITManager\.(?=invoke\(\"_mlir_ciface_([^\"\s]+?)_thunk(?:_inplace)?\"|invoke_aot_ptr\((_FPTR_\w+)\[\])", text)
        s = m[1] === nothing ? get(slots, String(m[2]), "") : String(m[1])
        (s in named && said(s)) || continue
        push!(edits, (m.offset:m.offset+ncodeunits(m.match)-1, "RepliBuild.BlockingCalls."))
        push!(called, m.offset)
    end
    for m in eachmatch(r"^const (_RB_OWN_\d+) = RepliBuild\.CxxObjects\.Kind\(.*\"(replibuild_own_end_\d+)\".*\n"m, text)
        (String(m[2]) in named && said(String(m[2]))) || continue
        at = m.offset + ncodeunits(m.match)
        push!(edits, (at:at-1, "RepliBuild.CxxObjects.waits!($(m[1]))\n"))
    end
    append!(edits, _blocking_doc_lines(text, called))
    out = IOBuffer()
    at = 1
    for (r, new) in sort!(edits; by = e -> (first(e[1]), last(e[1])))
        print(out, SubString(text, at, prevind(text, first(r))), new)
        at = last(r) + 1
    end
    print(out, SubString(text, at))
    return String(take!(out))
end

# Where `_BLOCKING_DOC` goes: the last line of the docstring of each top-level
# function with a changed call in its body.
function _blocking_doc_lines(text::AbstractString, called::Vector{Int})
    out = Tuple{UnitRange{Int},String}[]
    isempty(called) && return out
    sort!(called)
    heads = Int[m.offset for m in eachmatch(r"^function "m, text)]
    ends = Int[m.offset for m in eachmatch(r"^end$"m, text)]
    for (i, h) in enumerate(heads)
        j = searchsortedfirst(ends, h)
        j > length(ends) && continue
        k = searchsortedfirst(called, h)
        (k <= length(called) && called[k] < ends[j]) || continue
        # `"""` alone on the line above closes this function's docstring.
        (h > 5 && SubString(text, max(1, prevind(text, h, 5)), prevind(text, h)) == "\n\"\"\"\n") || continue
        push!(out, (h-4:h-5, "\n" * _BLOCKING_DOC))
    end
    return out
end

"""
    _check_blocking_calls(b)

Every pattern of `[wrap] blocking` has to name a function a wrapper calls: one
that names none is stale or mistyped, and the call its author thinks is safe
still hangs. The error says which of three it is.
"""
function _check_blocking_calls(b::_BlockingCalls)
    lines = String[]
    for p in b.patterns
        any(s -> haskey(b.called, s), b.symbols[p]) && continue
        found = sort!(unique(vcat(String[get(b.labels, s, s) for s in b.symbols[p]],
                                  String[string(c, "::", first(_destructor_spelling(c))) for c in b.classes[p]])))
        push!(lines, "  $(repr(p)): " *
            (!isempty(found) ? "matched only functions the wrapper makes no call to (it refuses them, ends no object with them, " *
                               "or calls another overload in their place): " *
                               join(first(found, 4), ", ") * (length(found) > 4 ? ", …" : "") :
             !isempty(b.never[p]) ? "matched only functions that never return to their caller, which cannot be called so: " *
                                    join(sort!(collect(b.never[p])), ", ") :
             p in b.excluded ? "matched only functions that [wrap] exclude_symbols leaves out" :
                               "matched nothing"))
    end
    isempty(lines) && return nothing
    Base.error("""
    [wrap] blocking: $(length(lines)) pattern(s) name no function the wrapper calls:
    $(join(lines, "\n"))

    The key lists the functions that wait, so that they are called without holding up
    Julia's other threads; a pattern that reaches none of them leaves the hang it was
    written for. Patterns are written as in exclude_symbols: `*` and `?`, against the
    WHOLE name, the full C++ name with its parameters (`ns::Pool::wait(int)`, a
    destructor `ns::Pool::~Pool()`), or the symbol. Fix or remove the pattern.""")
end

"The wrap's line: how many functions are called so, and their names."
function _report_blocking_calls(names)
    names = sort!(unique(names))
    isempty(names) && return nothing
    println("  wrap: $(length(names)) function(s) wait, and are called so that Julia's other threads keep running ",
            "([wrap] blocking): ", join(first(names, 8), ", "), length(names) > 8 ? ", …" : "")
end
