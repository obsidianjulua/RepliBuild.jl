# Wrapper/Utils/ReturnedLengths.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# `[wrap.lengths]`: a function that returns a pointer, and the parameter that
# holds how long what it points at is.
#
# One derivation for both generators and every call they emit. The entry is put
# on the function's row of the metadata (`counted`, `_match_lengths!`), where
# the function loops, the method proxies and the factory search read it. A
# function with no entry has no such key, and is emitted as it always was.

"""
    _Lengths(entries)

What `[wrap.lengths]` comes to in one wrap, or over the libraries of a graph.
Per pattern: `symbols`, the functions it names; `excluded`, whether it names one
`exclude_symbols` left out. `bound`: the symbols a wrapper reads so.
"""
struct _Lengths
    entries::Dict{String,Union{String,Int}}
    symbols::Dict{String,Set{String}}
    excluded::Set{String}
    bound::Set{String}
    labels::Dict{String,String}
end
_Lengths(entries::AbstractDict) =
    _Lengths(Dict{String,Union{String,Int}}(entries), Dict(String(p) => Set{String}() for p in keys(entries)),
             Set{String}(), Set{String}(), Dict{String,String}())

_lengths_entry(l::_Lengths, p) = "$(repr(p)) = $(repr(l.entries[p]))"

"""
    _count_type(param) -> Union{Nothing,Tuple{String,Bool}}

The integer type a parameter counts in, and whether the function fills it (a
pointer or a reference to one that is not `const`) or the caller gives it (by
value). `nothing` for a parameter that is neither: plain `char` is text, and an
enum or a `bool` is no count.
"""
function _count_type(param)::Union{Nothing,Tuple{String,Bool}}
    FG = JLCSIRGenerator.FunctionGen
    jt, ct = String(get(param, "julia_type", "")), String(get(param, "c_type", ""))
    m = match(r"^(?:Ptr|Ref)\{(\w+)\}$", jt)
    t = m === nothing ? jt : String(m[1])
    (Base.isidentifier(t) && isdefined(Base, Symbol(t))) || return nothing
    T = getglobal(Base, Symbol(t))
    (T isa Type && T <: Base.BitInteger) || return nothing
    # Before the last `*` or `&`: `_strip_top_cv` would take the pointee's `const` off.
    i = findlast(in("*&"), ct)
    pointee = m === nothing || i === nothing ? ct : ct[1:prevind(ct, i)]
    FG._strip_top_cv(pointee) == "char" && return nothing
    m !== nothing && i !== nothing && occursin(r"\bconst\b", pointee) && return nothing
    return (t, m !== nothing)
end

# Whether a function returns an address by its return type's row: a pointer, not
# a reference and not a pointer to a function.
function _returns_pointer(ret)::Bool
    ret isa AbstractDict || return false
    jt, ct = String(get(ret, "julia_type", "")), JLCSIRGenerator.FunctionGen._strip_top_cv(String(get(ret, "c_type", "")))
    (endswith(ct, "&") || occursin('(', _outside_template_args(ct))) && return false
    return jt == "Cstring" || startswith(jt, "Ptr{") || endswith(ct, "*")
end

# The parameters a function declares (its object is not one): index in the row, and the row.
_declared_rows(f) = [(i, p) for (i, p) in enumerate(get(f, "parameters", Any[])) if get(p, "name", "") != "this"]

# The place in `f`'s own list of the parameter an entry's value names, or `nothing`.
function _named_parameter(f, value)
    rows = _declared_rows(f)
    value isa Int && return value <= length(rows) ? rows[value][1] : nothing
    k = findfirst(((_, p),) -> String(get(p, "name", "")) == value, rows)
    return k === nothing ? nothing : rows[k][1]
end

"""
    _match_lengths!(l, metadata, before)

Try every pattern of `l` on every function the wrap may bind, as
`exclude_symbols` is tried (`_blocking_spellings`), and put on each function it
names `counted`: where the count is (`at`, in the row's own parameter list),
whether the function fills it, its integer type, and the entry. What an entry
says wrong of a function is an error naming it: no such parameter, one that is no
count, a return that is no pointer.

A row of the build's own that makes the call of a named function (one through
the vtable) takes the parameter in the same place. One that leaves the count out
is the short call of a function whose wrapper now takes that very call, and goes:
`data()` beside `data(size_t* n = nullptr)` read to the next NUL.
"""
function _match_lengths!(l::_Lengths, metadata::AbstractDict, before::AbstractVector)
    isempty(l.entries) && return l
    rows = [f for f in get(metadata, "functions", Any[]) if f isa AbstractDict && !haskey(f, "heap_constructor")]
    symbol(f) = String(get(f, "mangled", ""))
    kept = Set{String}(symbol(f) for f in rows)
    gone = [_blocking_spellings(f) for f in before if f isa AbstractDict && !(symbol(f) in kept)]
    spelled = [(f, _blocking_spellings(f)) for f in rows]
    by_symbol = Dict{String,Any}(symbol(f) => f for f in rows)
    wrong = String[]
    short = Set{String}()
    for p in sort!(collect(keys(l.entries)))
        re = _glob_to_regex(p)
        value = l.entries[p]
        for (f, xs) in spelled
            any(x -> occursin(re, x), xs) || continue
            d = _own_signature(String(get(f, "demangled", "")))
            label = l.labels[symbol(f)] = isempty(d) ? String(get(f, "name", "")) : d
            whole = get(by_symbol, _stands_for(f), nothing)          # the member this row makes the call of
            at = _named_parameter(f, value)
            if at === nothing && whole !== nothing
                j = _named_parameter(whole, value)
                j === nothing && continue                            # said of the member itself
                k = findfirst(r -> r[1] == j, _declared_rows(whole))
                own = _declared_rows(f)
                k <= length(own) ? (at = own[k][1]) : (k == length(own) + 1 == length(_declared_rows(whole)) && push!(short, symbol(f)); continue)
            elseif at === nothing && !isempty(_stands_for(f))
                continue
            end
            bad(why) = push!(wrong, "  $(_lengths_entry(l, p)): `$label` $why")
            if at === nothing
                names = [String(get(q, "name", "?")) for (_, q) in _declared_rows(f)]
                bad(isempty(names) ? "has no parameters" :
                    "has no parameter $(value isa Int ? "number $value" : "`$value`"); it has " * join(("`$n`" for n in names), ", "))
                continue
            end
            param = f["parameters"][at]
            count = _count_type(param)
            if count === nothing
                bad("has `$(get(param, "c_type", "?")) $(get(param, "name", ""))`, which is no integer and no pointer to one it can fill")
            elseif !_returns_pointer(get(f, "return_type", nothing))
                bad("returns `$(get(get(f, "return_type", Dict()), "c_type", "void"))`, which is no pointer")
            elseif get(f, "is_vararg", false) == true
                bad("takes a variable number of arguments, which cannot have an entry yet")
            elseif haskey(f, "counted") && f["counted"]["at"] != at
                bad("is named by $(repr(f["counted"]["pattern"])) too, with another parameter")
            else
                f["counted"] = Dict{String,Any}("at" => at, "filled" => count[2], "type" => count[1], "pattern" => p,
                                                "parameter" => String(get(param, "name", "")))
                push!(l.symbols[p], symbol(f))
            end
        end
        any(xs -> any(x -> occursin(re, x), xs), gone) && push!(l.excluded, p)
    end
    isempty(wrong) || Base.error("[wrap.lengths]: $(length(wrong)) function(s) an entry does not fit:\n" * join(wrong, "\n") * "\n\n" *
        "An entry is `function = \"parameter\"`: a function that returns a pointer, and the name (or the\n" *
        "place, 1 for the first) of the parameter that holds how long what it points at is.")
    # A virtual member the build's own function calls is bound as that function.
    for f in rows
        haskey(f, "virtual_dispatch") && haskey(f, "counted") && foreach(s -> delete!(s, _stands_for(f)), values(l.symbols))
    end
    isempty(short) || filter!(f -> !(f isa AbstractDict && symbol(f) in short), metadata["functions"])
    return l
end

# A function's row without the count it fills, as its wrapper is called.
function _without_filled_count(f)
    c = get(f, "counted", nothing)
    (c === nothing || !c["filled"]) && return f
    return merge(f, Dict{String,Any}("parameters" => Any[p for (i, p) in enumerate(f["parameters"]) if i != c["at"]]))
end

"""
    _counted_plan(func, sig_parts, param_names, shift, julia_ret, free) -> Union{Nothing,NamedTuple}

What the wrapper of a function with a `[wrap.lengths]` entry does; `nothing` for
any other. `sig_parts` and `param_names` are the function loop's, one per
argument, `shift` how many of them it put in front of the metadata's (an object
it injects). `julia_ret` is the pointer type the call returns, and `free` what
`[wrap.cstring_owned]` names for it, or "".

`elem` is what is read: `String` for a `char*`, `UInt8` for a `void*`, else the
pointee. Whether the module has elements of that type is asked of the finished
text (`_check_lengths`).
"""
function _counted_plan(func, sig_parts, param_names, shift::Int, julia_ret::AbstractString, free::AbstractString)
    c = get(func, "counted", nothing)
    c === nothing && return nothing
    at = c["at"] + shift
    ct = JLCSIRGenerator.FunctionGen._strip_top_cv(String(get(func["return_type"], "c_type", "")))
    m = match(r"^Ptr\{(.+)\}$", julia_ret)
    elem = julia_ret == "Cstring" ? "String" :
           m !== nothing && m[1] != "Cvoid" ? String(m[1]) :
           endswith(ct, "*") && JLCSIRGenerator.FunctionGen._strip_top_cv(chop(ct)) == "void" ? "UInt8" :
           Base.error("[wrap.lengths]: $(repr(c["pattern"])): `$(get(func, "demangled", func["name"]))` returns `$ct`, " *
                      "a pointer to a type this wrapper cannot read elements of (one it does not describe, or a union " *
                      "or a struct with bit fields).")
    return (; at, filled = c["filled"]::Bool, name = String(param_names[at]), count = String(c["type"]), elem,
            rtype = elem == "String" ? "Union{String,Nothing}" : "Union{Vector{$elem},Nothing}",
            raw = String(julia_ret), free = String(free), symbol = String(func["mangled"]), parameter = String(c["parameter"]),
            sig = join((s for (i, s) in enumerate(sig_parts) if !(c["filled"] && i == at)), ", "))
end

_lengths_marker(symbol) = "    # [wrap.lengths] $symbol"

# The function's docstring, for what its wrapper takes and returns.
function _counted_doc(doc::AbstractString, name::AbstractString, full::AbstractString, plan)::String
    isempty(doc) && return ""
    lines = split(String(doc), '\n')
    head = findfirst(s -> startswith(s, "    $name($full) -> "), lines)
    head === nothing || (lines[head] = "    $name($(plan.sig)) -> $(plan.rtype)")
    plan.filled && filter!(s -> !startswith(s, "- `$(plan.parameter)::"), lines)
    ret = findfirst(==("# Returns"), lines)
    if ret !== nothing
        what = plan.elem == "String" ? "text" : "elements"
        lines[ret+1] = "- `$(plan.rtype)`: a copy of the $what, as long as " *
                       (plan.filled ? "the function says" : "`$(plan.name)` says") * "; `nothing` for a null pointer.\n" *
                       (isempty(plan.free) ? "  The memory it was copied from is not freed: where it is the caller's to free, call\n" *
                                             "  `$(name)_ptr`, which returns its address." :
                                             "  The memory it was copied from is then released with `$(plan.free)`; `$(name)_ptr` returns\n" *
                                             "  its address and releases nothing.")
    end
    # An "# Arguments" section with nothing left in it.
    at = findfirst(==("# Arguments"), lines)
    at !== nothing && at < length(lines) && isempty(strip(lines[at+1])) && deleteat!(lines, at:at+1)
    return join(lines, "\n")
end

"""
    _counted_wrapper_pair(name, full, plan, doc, head, call, within) -> String

The two functions of a `[wrap.lengths]` entry: `name`, which returns the copy,
and `<name>_ptr`, the call as it was, with every argument and the raw pointer.

A count the function fills is a `Ref` of the wrapper's own, bound to the
argument's name, so `head` (the conversions, which end in a line's indentation)
and `call` are the same text in both. The copy is made where the call's arguments
are still alive (`within`, `_within_call`): the pointer may be into one of them.
"""
function _counted_wrapper_pair(name::AbstractString, full::AbstractString, plan, doc::AbstractString,
                               head::AbstractString, call::AbstractString, within)::String
    n = plan.filled ? "$(plan.name)[]" : plan.name
    copied = "RepliBuild.ReturnedLengths.copied($(plan.elem), _rb_ptr, $n)"
    release = isempty(plan.free) ? "" :
        plan.free == "free" ? "libc_free(_rb_ptr)" :
        "ccall((:$(plan.free), LIBRARY_PATH), Cvoid, (Ptr{Cvoid},), Base.reinterpret(Ptr{Cvoid}, _rb_ptr))"
    block(c) = """
    begin
            _rb_ptr = $c
            _rb_ptr == C_NULL ? nothing : $(isempty(release) ? copied : "begin
                _rb_copy = $copied
                $release
                _rb_copy
            end")
        end"""
    fills = plan.filled ? "    $(plan.name) = Base.RefValue{$(plan.count)}(0)\n" : ""
    return """
    $(_counted_doc(doc, name, full, plan))
    function $name($(plan.sig))::$(plan.rtype)
    $(_lengths_marker(plan.symbol))
    $(fills)$(head)return $(within === nothing ? block(call) : within(block))
    end

    \"\"\"
        $(name)_ptr($full) -> $(plan.raw)

    `$name` with every argument the function has, returning the pointer it returned:
    nothing is copied and nothing is freed.$(_temporary_address_doc(within))
    \"\"\"
    function $(name)_ptr($full)::$(plan.raw)
    $(head)return $call
    end

    """
end

# The arguments a plain call's returned pointer may point into (`_text_arguments`
# for any pointer): all of them values the `ccall` roots already. Not the count
# the wrapper makes: it is read after the call.
_pointer_arguments(names, ccall_types, plan)::Vector{String} =
    String[n for (i, (n, t)) in enumerate(zip(names, ccall_types))
           if !(plan.filled && i == plan.at) && (t == "Cstring" || startswith(t, "Ptr{") || startswith(t, "Ref{"))]

"""
    _check_counted_overloads(chunks)

Without the count it fills, a function may be called as another one of its name
is: `f(x, &n)` beside `f(x)`. Julia would take one for the other, or the
duplicate-method rules drop one, so that is an error naming both. Asked of the
function section before any duplicate is dropped; two functions with an entry
each are told apart by their other arguments as they were.
"""
function _check_counted_overloads(chunks::Vector{String})
    any(c -> occursin("    # [wrap.lengths] ", c), chunks) || return nothing
    named(k) = (i = findfirst('(', k); (k[1:i-1], length(_split_toplevel_commas(k[i+1:end-1]))))
    mine = Tuple{Int,Vector{String}}[(i, _method_sig_keys(c)) for (i, c) in enumerate(chunks) if occursin("    # [wrap.lengths] ", c)]
    own = Set{Int}(first.(mine))
    at = Dict{Tuple{String,Int},Vector{Int}}()
    exact = Dict{String,Vector{Int}}()
    for (i, c) in enumerate(chunks), k in unique(_method_sig_keys(c))
        push!(get!(() -> Int[], exact, k), i)
        i in own || push!(get!(() -> Int[], at, named(k)), i)
    end
    lines = String[]
    for (i, ks) in mine, (j, k) in enumerate(ks)
        others = filter(!=(i), j == 1 ? union(get(at, named(k), Int[]), exact[k]) : exact[k])
        isempty(others) || push!(lines, "  $(k): " * join(sort!([_chunk_mangled_symbol(chunks[o]) for o in [i; others]]), ", "))
    end
    isempty(lines) && return nothing
    Base.error("[wrap.lengths]: with the length left out of its arguments, a function is called as another of its name is:\n" *
               join(unique(lines), "\n") * "\n\nGive one of them a name of its own in [wrap.rename], keyed by its symbol (above).")
end

"""
    _bind_lengths!(l, text)

Which functions of `l` the finished wrapper reads so, and whether it has the
elements they return: a struct only declared, a union or a struct with bit
fields (a `mutable struct` here) has none to copy.
"""
function _bind_lengths!(l::_Lengths, text::AbstractString)
    named = union(Set{String}(), values(l.symbols)...)
    isempty(named) && return l
    code = _strip_docstrings(text)
    fields = nothing
    wrong = String[]
    entry(s) = join((_lengths_entry(l, p) for p in sort!(collect(keys(l.entries))) if s in l.symbols[p]), ", ")
    for m in eachmatch(r"^function \S+\(.*\)::Union\{(?:Vector\{(.+)\}|String),Nothing\}\n    # \[wrap\.lengths\] (\S+)$"m, code)
        s = String(m[2])
        s in named || continue
        push!(l.bound, s)
        t = m[1] === nothing ? "UInt8" : String(m[1])
        (startswith(t, "Ptr{") || (Base.isidentifier(t) && isdefined(Base, Symbol(t)))) && continue
        fields === nothing && (fields = _emitted_field_lists(code))
        (haskey(fields, t) ? !isempty(fields[t]) && !occursin(Regex("^\\s*mutable struct \\Q$t\\E\\b", "m"), code) :
                             occursin(Regex("^\\s*(?:primitive type|const) \\Q$t\\E\\b", "m"), code)) ||
            push!(wrong, "  $(entry(s)): `$(l.labels[s])` returns a pointer to `$t`")
    end
    isempty(wrong) || Base.error("[wrap.lengths]: $(length(wrong)) function(s) return a pointer to a type this wrapper has no " *
        "elements of (one the library only declares, a union, or a struct with bit fields):\n" * join(wrong, "\n") *
        "\nRemove the entry; the function then returns the pointer.")
    return l
end

"""
    _check_lengths(l; bound = true)

Every entry of `[wrap.lengths]` has to name a function, and with `bound` one the
wrapper reads so. A function of a pattern that reaches others is named in the
wrap's output instead.
"""
function _check_lengths(l::_Lengths; bound::Bool = true)
    lines, left = String[], String[]
    for p in sort!(collect(keys(l.entries)))
        out = sort!([l.labels[s] for s in l.symbols[p] if !(s in l.bound)])
        if isempty(l.symbols[p])
            push!(lines, "  $(_lengths_entry(l, p)): matched " *
                (p in l.excluded ? "only functions that [wrap] exclude_symbols leaves out" : "nothing"))
        elseif bound && length(out) == length(l.symbols[p])
            push!(lines, "  $(_lengths_entry(l, p)): the wrapper refuses to call `$(first(out))`, or calls another overload in its place")
        elseif bound
            append!(left, out)
        end
    end
    isempty(lines) || Base.error("[wrap.lengths]: $(length(lines)) entr$(length(lines) == 1 ? "y names" : "ies name") no function the wrapper calls:\n" *
        join(lines, "\n") * "\n\nNames and patterns are written as in exclude_symbols: `*` and `?`, against the WHOLE name,\n" *
        "the full C++ name with its parameters, or the symbol. Fix or remove the entry.")
    isempty(left) || println("  wrap: $(length(left)) function(s) named in [wrap.lengths] are not called by the wrapper: ", join(left, ", "))
    return nothing
end
