# TuplesCpp.jl — a Julia `Pair` or `Tuple` where C++ takes a `std::pair` or a `std::tuple`
# of plain data: what the generator decides and the text it writes.
#
# The build asked its compiler what each such type is made of and where
# (`Builder/OwnershipTuples.jl`: the metadata's `ownership`, `tuples`);
# `RepliBuild.CxxTuples` puts a Julia value there and reads one from there. A wrapper keeps
# its struct for the type, which is what a function returns and a member reads as;
# `_tuple_convert_chunk` makes the two values of each other. A parameter that is one goes
# through what a fixed array's does (`_fixed_param_spelling`, as a `std::complex`).

const _TUP = "RepliBuild.CxxTuples"
_tuple_const(id::Int) = "_RB_TUP_$id"
_is_tuple_plan(plan) = plan isa NamedTuple && hasproperty(plan, :layout)

"""
    _tuple_plan(key, own_tuples, structs; value_struct, enum_name) -> nothing | NamedTuple | String

What a wrapper does where C++ takes the type filed under `key` (`OwnershipUnit.tuple_key`):
`nothing` where the build said nothing of it; a `String`, why it takes no Julia value; or the
plan: the row's `id`, whether it is a `std::pair` (`pair`), the number of its elements
(`count`), `jtuple` and `jpair`, the types of exactly it, `layout`, its `CxxTuples.Layout`
as text, its `size`, and `struct_name`, this module's plain struct of it (`nothing` where it
has none).
"""
function _tuple_plan(key::AbstractString, own_tuples, structs; value_struct = _ -> false, enum_name = (_, _) -> nothing)
    e = get(own_tuples, key, nothing)
    e isa AbstractDict || return nothing
    no(why) = "C++ `$(replace(String(key), r"[\r\n`]" => " "))` takes no Julia Pair or Tuple: $why"
    version = Int(get(e, "version", 0))
    version in CxxTuples.SERVED ||
        return no("the library was built by a RepliBuild whose description of it follows convention $version, and this one reads " *
                  "$(first(CxxTuples.SERVED)) to $(last(CxxTuples.SERVED)). Run RepliBuild.build again")
    Int(get(e, "align", 0)) <= 16 || return no("it is aligned to $(e["align"]) bytes, beyond what Julia's memory is")
    types = String[]
    offsets = Int[]
    for x in get(e, "elems", Any[])
        (size, kind, type) = (Int(get(x, "size", 0)), Int(get(x, "kind", 15)), get(x, "type", nothing))
        shown = _shown_type(type)
        t = nothing
        if kind == 11
            return no("it holds $shown, an empty class")
        elseif kind == 12
            t = _complex_julia_type(type, size)
            if t === nothing
                found = _array_leaf_struct(type, size, structs, value_struct)
                found isa Tuple || return no("of what it holds, " * found)
                t = found[1]
            end
        elseif kind == 5
            t = size == sizeof(Ptr{Cvoid}) ? "Ptr{Cvoid}" : nothing
        else
            t = kind in (8, 9) ? enum_name(type, size) : nothing
            t === nothing && (t = CxxFunctions._scalar(kind, size))
        end
        t === nothing && return no("it holds $shown, a value of $size byte(s) no Julia type is")
        push!(types, String(t))
        push!(offsets, Int(get(x, "offset", 0)))
    end
    isempty(types) && return no("the build did not describe it")
    size = Int(get(e, "size", 0))
    pair = get(e, "form", "") == "pair" && length(types) == 2
    struct_name = nothing
    for cand in JLCSIRGenerator.FunctionGen._scope_suffixes(String(key))
        def = get(structs, cand, nothing)
        def isa AbstractDict || continue
        jn = String(_sanitize_cpp_type_name(cand))
        (get(def, "conflict", false) != true && value_struct(jn) &&
         JLCSIRGenerator.FunctionGen._parse_num(get(def, "byte_size", nothing)) == size) && (struct_name = jn)
        break
    end
    jtuple = "Core.Tuple{$(join(types, ", "))}"
    return (key = String(key), id = Int(e["id"]), pair = pair, count = length(types), jtuple = jtuple,
            jpair = "Base.Pair{$(join(types, ", "))}", size = size, struct_name = struct_name,
            layout = "$(_TUP).Layout{$jtuple, ($(join(offsets, ", "))$(length(offsets) == 1 ? "," : "")), $size, $pair}")
end

"""
The Julia types a position takes beside what it took, for a plan: a `Pair` and a tuple of as
many elements, whatever they are (`:any`: they are converted), of exactly the type's own
(`:exact`), or not (`:none`); by reference a `Ref` of each too.
"""
function _tuple_forms(plan, byref::Bool, pair::Symbol, tuple::Symbol)::Vector{String}
    out = String[]
    any_tuple = "Core.Tuple{$(join(fill("Any", plan.count), ", "))}"
    for (how, wide, exact) in ((plan.pair ? pair : :none, "Base.Pair", plan.jpair), (tuple, any_tuple, plan.jtuple))
        how === :none && continue
        push!(out, how === :any ? wide : exact)
        byref && push!(out, how === :any ? "Base.RefValue{<:$wide}" : "Base.RefValue{$exact}")
    end
    return out
end

"The Julia type a pair's or a tuple's position takes (`_fixed_param_spelling` for its plan): what it took, and `forms`. `Any` stays `Any`."
_tuple_param_spelling(spelled::AbstractString, plan) = spelled == "Any" ? "Any" : "Union{$(join(plan.forms, ", ")), $spelled}"

# What of a Julia `Pair` and of a tuple the type `t` (one member of a spelling) takes:
# (whether a pair, `nothing` or the number of elements of a tuple, -1 for any).
function _takes_pair_or_tuple(t::AbstractString)
    s = replace(String(t), r"\b(?:Base|Core)\." => "")
    s = replace(s, r"^(?:Ref|RefValue)\{" => "")
    s = replace(s, r"^<:" => "")
    s == "Any" && return (true, -1)
    startswith(s, r"Pair\b") && return (true, nothing)
    m = match(r"^NTuple\{(\d+),", s)
    m === nothing || return (false, parse(Int, m.captures[1]))
    startswith(s, r"N?Tuple\b") || return (false, nothing)
    m = match(r"^Tuple\{(.*?)\}*$"s, s)
    (m === nothing || occursin("Vararg", s)) && return (false, -1)
    return (false, length(_split_toplevel_commas(m.captures[1])))
end

"""
    _tuple_positions(functions, spellings, plan_at, tuples_at) -> Dict{Tuple{String,Int},NamedTuple}

The positions `(symbol, place in func["parameters"])` that take a Julia `Pair` or tuple
where C++ takes a `std::pair` or a `std::tuple` (`plan_at(p)` answers `(plan, byref)`), with
the plan and its `forms`. `spellings` is what every function's arguments are spelled as
without them (`_integer_width_overloads`), and `tuples_at(p, symbol, place)` how many
elements a tuple has that the position of another function takes already in a way its
strict spelling does not say (a `std::array`, a list of initial values): a number, -1 for
any, or `nothing`.

No call that reached a function before may be taken from it, and none may have two methods
to choose from. So beside each other function of the name with as many arguments:

  * the same type taken the same way tells nothing apart there; taken the other way (by
    value beside by reference), neither takes a Julia value;
  * another pair, or a tuple of as many elements: each takes exactly its own, and where
    those are one Julia type, neither does (a tuple of two beside both a `std::pair<int,
    double>` and a `std::tuple<int, double>`; the `Pair` still goes to the pair);
  * a position that takes a tuple of as many elements, or a `Pair`, already keeps it;
  * nothing where the other position is `::Any` or the object of a member function, or
    where what it takes overlaps with what this one took: this one was the more specific
    method, and widened it would not be (`_positions_taking_more`).
"""
function _tuple_positions(functions, spellings::AbstractDict, plan_at, tuples_at)
    Found = NamedTuple{(:plan, :byref),Tuple{Any,Bool}}
    at = Dict{Tuple{String,Int},Found}()
    params = Dict{String,Vector{Any}}()
    for f in functions
        m = String(get(f, "mangled", get(f, "name", "")))
        params[m] = Any[p for p in get(f, "parameters", Any[])]
        for (i, p) in enumerate(params[m])
            x = plan_at(p)
            x === nothing || (at[(m, i)] = Found(x))
        end
    end
    out = Dict{Tuple{String,Int},NamedTuple}()
    isempty(at) && return out
    groups = Dict{Tuple{String,Int},Vector{String}}()
    for (symbol, s) in spellings
        push!(get!(() -> String[], groups, (s.name, length(s.types))), symbol)
    end
    apart(a, b) = _concrete_sig_type(a) == _concrete_sig_type(b) ? :none : :exact
    worse(a, b) = a === :none || b === :none ? :none : a === :exact || b === :exact ? :exact : :any
    for ((m, i), (plan, byref)) in at
        s = get(spellings, m, nothing)
        j = s === nothing ? 0 : i + s.shift
        (pair, tuple) = (:any, :any)
        mine = s === nothing ? Set{String}() : _spelled_members(s.types[j])
        for o in (s === nothing ? String[] : groups[(s.name, length(s.types))])
            o == m && continue
            os = spellings[o]
            q = get(at, (o, j - os.shift), nothing)
            theirs = _spelled_members(os.types[j])
            if q !== nothing && q.plan.key == plan.key
                (q.byref == byref && theirs == mine) || ((pair, tuple) = (:none, :none))
                continue
            end
            if q !== nothing
                q.plan.pair && (pair = worse(pair, apart(plan.jpair, q.plan.jpair)))
                q.plan.count == plan.count && (tuple = worse(tuple, apart(plan.jtuple, q.plan.jtuple)))
            end
            if (j == 1 && os.receiver) || "Any" in theirs ||
               !(isdisjoint(theirs, mine) || (issubset(theirs, mine) && length(theirs) < length(mine)))
                (pair, tuple) = (:none, :none)
                continue
            end
            for t in theirs
                (takes_pair, n) = _takes_pair_or_tuple(t)
                takes_pair && (pair = :none)
                (n == -1 || n == plan.count) && (tuple = :none)
            end
            place = j - os.shift
            n = 1 <= place <= length(params[o]) ? tuples_at(params[o][place], o, place) : nothing
            (n == -1 || n == plan.count) && (tuple = :none)
        end
        forms = _tuple_forms(plan, byref, pair, tuple)
        isempty(forms) || (out[(m, i)] = merge(plan, (forms = forms,)))
    end
    return out
end

"The line of a wrapper's body that makes what the call is given for such a parameter."
function _tuple_setup(plan, position::Symbol, sym::AbstractString, name::AbstractString, was::AbstractString)
    c = _tuple_const(plan.id)
    position === :value && return "$sym = $(_TUP).tuple_value($(plan.struct_name), $c, $name)\n    "
    return "$sym = $(_TUP).$(position === :ref ? "tuple_out" : "tuple_arg")($c, $was, $name)\n    "
end

"""
    _tuple_convert_chunk(text, plans, values) -> String

What the wrapper says of its structs for the pairs and tuples the build described (`plans`,
`_tuple_plan`), for each the final structs `text` defines: which `CxxTuples.Layout` it is,
that a `Pair` or a tuple converts to it, and it to one of any such type its elements convert to.
Empty where there is none, which leaves every other wrapper's text as it was.
"""
function _tuple_convert_chunk(text::AbstractString, plans)
    lines = String[]
    for p in sort!(Any[p for p in plans if _is_tuple_plan(p) && p.struct_name !== nothing]; by = p -> p.id)
        jn = p.struct_name
        occursin(Regex("\\nstruct $(jn)\\n"), "\n" * text) || continue
        c = _tuple_const(p.id)
        push!(lines, "$(_TUP).layout(::Core.Type{$jn}) = $c")
        for (T, back) in ((p.pair ? (("Base.Pair", "pair"),) : ())..., ("Core.Tuple", "elements"))
            push!(lines, "Base.convert(::Core.Type{$jn}, x::$T) = $(_TUP).value($jn, $c, x)",
                         "Base.convert(::Core.Type{T}, x::$jn) where {T<:$T} = Base.convert(T, $(_TUP).$back($c, x))")
        end
    end
    isempty(lines) && return ""
    return "\n# A `std::pair` or `std::tuple` of plain data, element by element where the build's compiler said\n" *
           "# each is: a Julia `Pair` or tuple goes where the struct is taken, and the struct converts to one.\n" * join(lines, "\n") * "\n"
end

"One constant per description the final text names, in id order (`_tuple_const`)."
function _tuple_layout_chunk(text::AbstractString, plans)
    ids = Set{Int}(parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_TUP_(\d+)\b", text))
    lines = String["const $(_tuple_const(p.id)) = $(p.layout)"
                   for p in sort!(Any[p for p in plans if _is_tuple_plan(p) && p.id in ids]; by = p -> p.id)]
    isempty(lines) && return ""
    return "\n# What the build's compiler said each C++ pair and tuple holds, and where: the elements' types and offsets.\n" *
           join(lines, "\n") * "\n"
end

function _report_tuples(plans::AbstractDict, not_tuples)
    used = sort!(unique(String[replace(p.pair ? p.jpair : p.jtuple, r"\b(?:Base|Core)\." => "") for p in values(plans) if _is_tuple_plan(p)]))
    isempty(used) ||
        println("  wrap: $(length(used)) C++ pair and tuple type(s) of plain data also take a Julia Pair or Tuple, as: ",
                join(first(used, 8), ", "), length(used) > 8 ? ", …" : "")
    for key in sort!(collect(keys(plans)))
        plans[key] isa String && println("  wrap: ", plans[key])
    end
    names = sort!(unique(String[String(get(n, "key", "")) for n in not_tuples if n isa AbstractDict]))
    isempty(names) ||
        println("  wrap: $(length(names)) C++ pair or tuple type(s) take no Julia value at a position of their own (the build's ",
                "compiler says each is no pair or tuple of plain data): ", join(first(names, 6), "; "), length(names) > 6 ? "; …" : "")
    return
end
