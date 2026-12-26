# ContainersCpp.jl — a Julia collection where C++ takes or returns a container:
# what the generator decides and the text it writes.
#
# The build asked its compiler what each such type is and of what
# (`Builder/OwnershipContainers.jl`: the metadata's `ownership`, `containers` and
# `parts`); `RepliBuild.CxxContainers` reads and builds one at run time. Here a
# type becomes the Julia type it is named by, its tree of `Shape` constants, how a
# position takes one, and the two functions of a return. GeneratorCpp calls these
# where it does the same for a `std::vector` (`_array_plan`): a container's plan has
# the fields that code reads.

const _CTR = "RepliBuild.CxxContainers"

"Whether what a position does with a Julia value is a container's plan (`_container_plan`), not an array's."
_is_container(plan) = plan isa NamedTuple && hasproperty(plan, :container)

"""
    _ContainerContext

What planning a container asks, for one wrapper: the metadata's `containers`,
`parts`, `types` and `skipped`, the records, which names this module emits as plain
structs (`value_struct`) and enums (`enum_name(type, size)`, or `nothing`), and what
it fills: `arrays`, the plan of each array inside a container by kind id, for the
arrays' constants, and `nodes`, each container's by kind id. `owners(name)` answers the
types that own an object of the module's class `name` (`Managed<X>`, a factory's struct).
"""
struct _ContainerContext
    containers::AbstractDict
    parts::AbstractDict
    types::AbstractDict
    skipped::AbstractDict
    structs::AbstractDict
    value_struct::Any
    enum_name::Any
    arrays::Dict{Int,Any}
    nodes::Dict{Int,Any}
    owners::Any
end
_ContainerContext(containers, parts, types, skipped, structs, value_struct, enum_name, arrays, nodes) =
    _ContainerContext(containers, parts, types, skipped, structs, value_struct, enum_name, arrays, nodes, _ -> String[])

_shown_type(t) = t isa AbstractString ? "`$(replace(String(t), r"[\r\n`]" => " "))`" : "an element type"

"""
    _enum_julia_name(type, size, structs, emitted) -> Union{Nothing,String}

The enum this module emits for the C++ enum `type` (the compiler's name), of `size`
bytes, or `nothing`: an element that is one is a value of the wrapper's enum.
`emitted(name)` answers the integer type an emitted enum has, or `nothing`.
"""
function _enum_julia_name(type, size::Int, structs, emitted)
    type isa AbstractString || return nothing
    for cand in JLCSIRGenerator.FunctionGen._scope_suffixes(String(type))
        def = get(structs, "__enum__" * cand, nothing)
        def isa AbstractDict || continue
        get(def, "conflict", false) == true && return nothing
        jn = String(_sanitize_cpp_type_name(cand))
        base = emitted(jn)
        base === nothing && return nothing
        T = _concrete_ctype(base)
        return get(_INTEGER_BYTES, T, 0) == size ? jn : nothing
    end
    return nothing
end
const _INTEGER_BYTES = Dict("Int8" => 1, "UInt8" => 1, "Int16" => 2, "UInt16" => 2, "Int32" => 4, "UInt32" => 4,
                            "Int64" => 8, "UInt64" => 8)

# A part: what the wrapper names it by (`jtype`), the value it is (`rtype`), the
# type of exactly it (`exact`), what the `Shape` has for it (`expr`), and the kinds
# and shapes that names. A `String` is why there is none.
# `uncopied`: why no Julia value is made of it (C++ cannot copy it), and it is read
# where it is alone; empty for any other.
_part(jtype, rtype, exact, expr; builds = true, kinds = Any[], shape = nothing, uncopied = "") =
    (jtype = String(jtype), rtype = String(rtype), exact = String(exact), expr = String(expr), builds = builds,
     kinds = kinds, shape = shape, uncopied = String(uncopied))

# `AbstractVector{X}` of what is exactly `x`: a type of its own, or any subtype.
_of(x::AbstractString) = occursin(r"^(?:Union|Abstract|Pair|Tuple)", x) ? "<:$x" : String(x)

function _container_part(p, ctx::_ContainerContext, seen::Vector{String}; variant::Bool = false, in_place::Bool = false)
    (class, size, align, kind) = (Int(get(p, "class", 0)), Int(get(p, "size", 0)), Int(get(p, "align", 0)), Int(get(p, "kind", 15)))
    type = get(p, "type", nothing)
    shown = _shown_type(type)
    class == OwnershipUnit.PART_TEXT && return _part("String", "String", "AbstractString", "$(_CTR).Text()")
    (size > 0 && align <= 16) || return "it holds $shown, which no Julia value is made of (an abstract class, a reference, or an alignment above 16)"
    # (An element with no address is its value all the same: `OwnershipValues.jl`.)
    plain(t) = _part(t, t, t, "$(_CTR).$(class == OwnershipUnit.PART_VALUE ? "Value" : "Plain")($size)")
    if class in (OwnershipUnit.PART_PLAIN, OwnershipUnit.PART_VALUE)
        if kind == 11
            variant && return plain("Nothing")
            return "it holds $shown, an empty class"
        elseif kind == 12
            number = _complex_julia_type(type, size)
            number === nothing || return plain(number)
            found = _array_leaf_struct(type, size, ctx.structs, ctx.value_struct)
            return found isa Tuple ? plain(found[1]) : "of what it holds, " * found
        elseif kind == 5
            return size == sizeof(Ptr{Cvoid}) ? plain("Ptr{Cvoid}") : "it holds $shown, a pointer of $size byte(s)"
        end
        e = kind in (8, 9) ? ctx.enum_name(type, size) : nothing
        e === nothing && (e = CxxFunctions._scalar(kind, size))
        return e === nothing ? "it holds $shown, a value of $size byte(s) no Julia type is" : plain(e)
    end
    entry = type isa AbstractString ? get(ctx.parts, type, nothing) : nothing
    if !(entry isa AbstractDict)
        why = type isa AbstractString ? get(ctx.skipped, OwnershipUnit._part_key(type), nothing) : nothing
        return "it holds $shown, which the build has no functions for" * (why === nothing ? "" : ": $why")
    end
    why = nothing
    if haskey(entry, "depth")
        ap = _array_plan_of(String(type), entry, ctx.structs; value_struct = ctx.value_struct, enum_name = ctx.enum_name)
        if ap isa NamedTuple
            ctx.arrays[ap.kind.id] = ap
            return _part(ap.jtype, ap.jtype, ap.vector, _array_const(ap.kind); builds = ap.builds, kinds = Any[ap.kind])
        end
        why = ap
    elseif haskey(entry, "form")
        node = type in seen ? "it holds $shown, a container of itself" : _container_node(String(type), entry, ctx, seen)
        node isa NamedTuple && (isempty(node.uncopied) || !(node.form in _CTR_VALUES)) &&
            return _part(node.jtype, node.rtype, node.exact, _container_const(node.kind); builds = node.builds,
                         kinds = node.kinds, shape = node, uncopied = node.uncopied)
        # (An optional or a pair is read as the value it is; one that cannot be copied is
        # an object like any other, at its address.)
        why = node isa NamedTuple ? node.uncopied : node
    end
    # Any other class, and a container the wrapper makes no value of: a held copy.
    copies = get(entry, "copy", false) == true
    uncopied = copies ? "" : "it holds $shown, which C++ cannot copy" * (why === nothing ? "" : "; and $why")
    (copies || in_place) || return uncopied
    # The type's own kind, where a function returns or takes it by value: one
    # name and one struct for it, wherever the wrapper got it.
    kind_of = nothing
    for cand in JLCSIRGenerator.FunctionGen._scope_suffixes(String(type))
        want = _same_type_spelling(cand)
        for k in sort!(String[String(k) for k in keys(ctx.types) if _same_type_spelling(k) == want])
            f = ctx.types[k]
            (f isa AbstractDict && Int(get(f, "size", 0)) == size && Int(get(f, "align", 0)) == align &&
             get(f, "ends", false) == get(entry, "ends", false) && get(f, "copy", false) == copies) || continue
            kind_of = _kind_from_facts(k, f)
            break
        end
        kind_of === nothing || break
    end
    kind_of === nothing && (kind_of = _kind_from_facts(String(type), entry))
    kind_of === nothing && return "it holds $shown, which the build did not describe"
    found = _array_leaf_struct(type, size, ctx.structs, ctx.value_struct)
    T = found isa Tuple ? found[1] : "NTuple{$size, UInt8}"
    held = "$(_OWNED){$T}"
    # ...and the types that own an object of the class: one goes in by a copy, as a
    # held object does.
    owning = String[]
    for cand in JLCSIRGenerator.FunctionGen._scope_suffixes(String(type))
        owning = String[o for o in ctx.owners(String(_sanitize_cpp_type_name(cand))) if !startswith(o, _OWNED)]
        isempty(owning) || break
    end
    exact = unique(vcat([held, "$(_MOVED){$T}"], found isa Tuple ? [T] : String[], owning))
    return _part(held, held, "Union{$(join(exact, ", "))}",
                 "$(_CTR).Held($(_ownership_const(kind_of)))"; builds = copies, kinds = Any[kind_of], uncopied)
end

_first_uncopied(parts) = (i = findfirst(p -> !isempty(p.uncopied), parts); i === nothing ? "" : parts[i].uncopied)
# The forms read as the value they are, never visited (`CxxElements._VALUES`).
const _CTR_VALUES = ("optional", "variant", "pair", "tuple")

# A container and all inside it, from its entry; a `String` says why there is none. One
# with something in it that C++ cannot copy (`uncopied`) is read in place, and no Julia
# value is made of it (`_container_plan`).
function _container_node(name::AbstractString, entry::AbstractDict, ctx::_ContainerContext, seen::Vector{String} = String[])
    kind = _kind_from_facts(name, entry)
    kind === nothing && return "the build did not describe it"
    haskey(ctx.nodes, kind.id) && return ctx.nodes[kind.id]
    version = Int(get(entry, "version", 0))
    version in CxxContainers.SERVED ||
        return "the library was built by a RepliBuild whose functions for it follow convention $version, and this one serves " *
               "$(first(CxxContainers.SERVED)) to $(last(CxxContainers.SERVED)). Run RepliBuild.build again"
    (kind.size > 0 && kind.align <= 16) ||
        return "an object of $(kind.size) byte(s) aligned to $(kind.align) is not one the wrapper holds"
    form = String(get(entry, "form", ""))
    own = String(something(get(entry, "type", nothing), name))
    builds = get(entry, "builds", false) == true
    # A class of the library's that is more than its elements (it cannot be made
    # from them) stays the object it is.
    startswith(own, "std::") || builds ||
        return "it is a class of the library's that cannot be built from its elements, so they are not all it is"
    inner = vcat(seen, [own])
    parts = Any[]
    for p in get(entry, "parts", Any[])
        x = _container_part(p, ctx, inner; variant = form == "variant", in_place = get(entry, "in_place", false) == true)
        x isa String && return x
        push!(parts, x)
    end
    isempty(parts) && return "the build did not describe it"
    form == "variant" && count(p -> p.jtype == "Nothing", parts) > 1 && return "it has several alternatives that hold nothing"
    J = String[p.jtype for p in parts]
    R = String[p.rtype for p in parts]
    X = String[p.exact for p in parts]
    pair(t) = "Pair{$(t[1]), $(t[2])}"
    (jtype, rtype, exact) =
        form in ("range", "multiset") ? ("Vector{$(J[1])}", "Vector{$(R[1])}", "AbstractVector{$(_of(X[1]))}") :
        form == "set" ? ("Set{$(J[1])}", "Set{$(R[1])}", "AbstractSet{$(_of(X[1]))}") :
        form == "map" ? ("Dict{$(J[1]), $(J[2])}", "Dict{$(R[1]), $(R[2])}", "AbstractDict{$(_of(X[1])), $(_of(X[2]))}") :
        form == "multimap" ? ("Vector{$(pair(J))}", "Vector{$(pair(R))}", "AbstractVector{<:Pair{$(_of(X[1])), $(_of(X[2]))}}") :
        form == "optional" ? ("$(_CTR).Opt{$(J[1])}", "Union{Nothing, $(R[1])}", "Union{Nothing, $(X[1])}") :
        form == "variant" ? ("$(_CTR).OneOf{Tuple{$(join(J, ", "))}}", "Union{$(join(unique(R), ", "))}", "Union{$(join(unique(X), ", "))}") :
        form == "pair" ? (pair(J), pair(R), "Pair{$(_of(X[1])), $(_of(X[2]))}") :
        form == "tuple" ? ("Tuple{$(join(J, ", "))}", "Tuple{$(join(R, ", "))}", "Tuple{$(join(X, ", "))}") :
        return "the build describes it as a `$form`, which this RepliBuild does not know"
    kinds = Any[kind]
    foreach(p -> append!(kinds, p.kinds), parts)
    node = (kind = kind, name = String(own), form = form, jtype = jtype, rtype = rtype, exact = exact,
            takes = form == "optional" ? X[1:1] : form == "variant" ? unique(X) : String[exact],
            builds = builds && all(p -> p.builds, parts), uncopied = _first_uncopied(parts), parts = parts, kinds = kinds, version = version,
            where_symbol = String(get(entry, "where_symbol", "")), make_symbol = String(get(entry, "make_symbol", "")),
            assign_symbol = String(get(entry, "assign_symbol", "")), data_symbol = String(get(entry, "data_symbol", "")),
            find_symbol = get(entry, "finds", false) == true ? String(get(entry, "find_symbol", "")) : "",
            block = get(entry, "block", false) == true, writes = get(entry, "writes", false) == true)
    ctx.nodes[kind.id] = node
    return node
end

"""
    _container_plan(key, ctx) -> nothing | NamedTuple | String

What a wrapper does where C++ takes or returns the type filed under `key`
(`FunctionGen.container_key`, or `array_key` for a `std::vector` of objects) by value
or by reference: `nothing` where the build's compiler said nothing of it or that it
is none; a `String`, why the wrapper makes no Julia value of it; or the plan:
`jtype`, the type `CxxContainers` is told (`Dict{String, Int32}`, `Opt{Int32}`),
`rtype`, the type of the value itself, `vector`, the Julia type of exactly it (what
a position takes where an overload set disagrees), `takes`, the same as a list,
`builds`, and what its constants are written from.
"""
function _container_plan(key::AbstractString, ctx::_ContainerContext)
    entry = get(ctx.containers, key, nothing)
    entry isa AbstractDict || return nothing
    node = _container_node(key, entry, ctx)
    why = node isa String ? node : node.uncopied
    isempty(why) || return "C++ `$(replace(String(key), r"[\r\n]" => " "))` takes no Julia value and is not read into one: $why" *
                           (node isa NamedTuple && !(node.form in _CTR_VALUES) ? ". `RepliBuild.elements(x)` reads the elements of one where they are" : "")
    return _container_plan_of(key, node)
end

"""
    _in_place_plan(key, ctx) -> nothing | NamedTuple

The plan of a container that `_container_plan` refuses because C++ cannot copy what it
holds, for what reads one where it is (`RepliBuild.elements`) and nothing else: no
position and no return makes a Julia value of it.
"""
function _in_place_plan(key::AbstractString, ctx::_ContainerContext)
    entry = get(ctx.containers, key, nothing)
    node = entry isa AbstractDict ? _container_node(key, entry, ctx) : nothing
    plan = node isa NamedTuple && !isempty(node.uncopied) ? _container_plan_of(key, node) : nothing
    return _has_elements(plan) ? plan : nothing
end
_container_plan_of(key, node) = node isa NamedTuple ?
    (container = true, key = String(key), kind = node.kind, jtype = node.jtype, rtype = node.rtype, vector = node.exact,
     takes = node.takes, form = node.form, builds = node.builds, node = node) : nothing

"The wrapper's constant for a container type (`_container_chunk` defines the ones its text names)."
_container_const(kind) = "_RB_CTR_$(kind.id)"

"""
    _container_chunk(text, nodes) -> String

One `const _RB_CTR_<id> = RepliBuild.CxxContainers.Shape(…)` per container type the
FINAL text names, and per one inside those, which comes first; in id order. Derived
from the text, like the ownership kinds and the arrays' constants it names
(`_ownership_kind_chunk` and `_array_shape_chunk`, which must see this chunk).
"""
function _container_chunk(text::AbstractString, nodes::AbstractDict)
    ids = sort!(unique(Int[parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_CTR_(\d+)\b", text)]))
    isempty(ids) && return ""
    io = IOBuffer()
    println(io, "# What the build's compiler said about each C++ container this wrapper takes a Julia value for, or")
    println(io, "# reads into one: its form, what each part of an element is, and the functions the build compiled")
    println(io, "# that say where the elements are, build one and assign one (found in the library at first use).")
    done = Set{Int}()
    function write_one(n)
        foreach(p -> p.shape === nothing || write_one(p.shape), n.parts)
        n.kind.id in done && return
        push!(done, n.kind.id)
        parts = join((p.expr for p in n.parts), ", ") * (length(n.parts) == 1 ? "," : "")
        println(io, "const $(_container_const(n.kind)) = $(_CTR).Shape($(_ownership_const(n.kind)), $(n.version), :$(n.form), ",
                "($parts), $(repr(n.where_symbol)), $(repr(n.make_symbol)), $(repr(n.assign_symbol)), LIBRARY_PATH",
                isempty(n.data_symbol) ? "" : ", $(repr(n.data_symbol)), $(repr(n.find_symbol)), $(n.block), $(n.writes)", ")")
    end
    for id in ids
        haskey(nodes, id) || Base.error("internal error: the wrapper names _RB_CTR_$id and no container was recorded for it")
        write_one(nodes[id])
    end
    println(io)
    return String(take!(io))
end

# ── A position ───────────────────────────────────────────────────────────────

"""
    _container_passing(c_type, kind, structs, record_abi; class_raii, value_struct)
        -> nothing | (how, struct)

How a call takes a container's C type: `:ref`, by any reference, and `:address`, by
value through the address of a temporary the wrapper makes; `:lend`, by value where
the thunk copies from the object; `:bytes`, by value as the wrapper's struct of its
bytes. The last two name that struct. `nothing` where a wrapper has no struct of the
type's size to pass: the position is then what it was.
"""
function _container_passing(c_type::AbstractString, kind, structs, record_abi; class_raii, value_struct)
    FG = JLCSIRGenerator.FunctionGen
    c = String(c_type)
    FG.array_position(c) === :value || return (:ref, "")
    (_caller_made_class(c, class_raii, structs, record_abi) || FG._stl_by_value(c) ||
     FG.takes_object_address(c, structs, record_abi)) && return (:address, "")
    (how, key) = FG.by_value_crossing(c, structs, record_abi)
    how === :layout || return nothing
    jn = String(_sanitize_cpp_type_name(key))
    (value_struct(jn) && FG._parse_num(get(get(structs, key, Dict()), "byte_size", nothing)) == kind.size) || return nothing
    return (FG.record_passes_by_reference(FG._strip_top_cv(c), key, record_abi) ? :lend : :bytes, jn)
end

"""
    _container_param_spelling(spelled, plan, how) -> String

The Julia type a parameter that is a container (`_container_plan`) takes: anything
(`Any`) where no other C++ function has its Julia name and as many arguments
(`how === :free`), so that any iterable goes there; else what it took (`spelled`) or
a value of the container: any of its form (`:same`, the other functions take the same
type there), or of exactly its types (`:beside`, `:exact`, `:apart`). `Any` stays `Any`. The function loop
and the overload prediction both spell it through this.
"""
function _container_param_spelling(spelled::AbstractString, plan, how::Symbol)
    (how === :free || spelled == "Any") && return "Any"
    how in (:exact, :apart, :beside) && return "Union{$(join(_container_takes(plan), ", ")), $spelled}"
    wide = plan.form == "map" ? "AbstractDict" : plan.form == "set" ? "AbstractSet" :
           plan.form in ("optional", "variant") ? join(_container_takes(plan), ", ") : "AbstractVector"
    return "Union{$wide, $spelled}"
end
_container_takes(plan) = plan.form == "optional" ? vcat(["Nothing"], plan.takes) : plan.takes

"""
    _container_strict(plan, how, was, pointer_type, struct_name) -> String

The Julia type a container parameter takes at a position an overload set disagrees
on. `was` is what it took there before it took Julia values. Where that was anything
(`Any`) and no other container is there, it still is: the other functions' types are
the more specific ones, and every call that reached this one still does. Beside
another container (`how === :exact`), whose position was `Any` too and neither of
which any call reached, it is a value of exactly its types, a pointer to the type
(`pointer_type`), and the forms the wrapper holds one as (`_array_strict`), with its
own struct where it has one. Beside an array of other elements (`:apart`) it is that
too, and any pointer, as it was: only an untyped one could be either's. A position that
named its type takes that and a value of exactly its types.
"""
function _container_strict(plan, how::Symbol, was::AbstractString, pointer_type::AbstractString, struct_name::AbstractString)
    was == "Any" && !(how in (:exact, :apart)) && return "Any"
    forms = String[_container_takes(plan)...]
    if was != "Any"
        push!(forms, was)
        return "Union{$(join(unique(forms), ", "))}"
    end
    push!(forms, pointer_type)
    for b in unique(isempty(struct_name) ? ["NTuple{$(plan.kind.size), UInt8}"] : ["NTuple{$(plan.kind.size), UInt8}", struct_name])
        append!(forms, [b, "Base.RefValue{$b}", "$(_OWNED){$b}", "$(_MOVED){$b}", "Base.RefValue{$(_OWNED){$b}}"])
    end
    how === :apart && push!(forms, "Ptr")
    return "Union{$(join(unique(forms), ", "))}"
end

"""
    _container_overload_positions(functions, struct_types, plan_at, beside; others) -> Dict{String,Dict{Int,Symbol}}

For each mangled symbol, how a position of `func["parameters"]` that is a container
(`plan_at(p)`, a `_container_plan`) takes a Julia value, where another C++ function has
its Julia name and as many arguments (a receiver counted): `:same`, `:exact`,
`:beside`, `:apart` or `:none`, not at all. A position with no entry is `:free`.

No call that reached a function before may be taken from it, and none may have two
methods to choose from. So by what each other function takes at the position:

  * the same type: nothing is told apart there (`:same`);
  * another container: each takes a value of exactly its own types (`:exact`), and
    neither takes one where some value is both's;
  * a `std::vector` of plain data or text (`beside(plan, p)` answers `:array`), beside a
    sequence of other elements: the element types pick, so each takes a vector of exactly
    its own (`:apart`, or `:exact` where another such sequence is there);
  * anything else (`beside`: whether a value the container would take is one that
    position took): `:none` where so, else `:beside`.

`others` is given the positions of the functions with no container where a container
takes Julia values in another: an array that takes no vector there still takes its own
objects alone (`_array_objects`), not anything.
"""
function _container_overload_positions(functions, struct_types, plan_at, beside; others = Dict{String,Set{Int}}())
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Any}}}}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        (jname, _, injected) = _overload_receiver(func, struct_types)
        ps = Any[p for p in get(func, "parameters", Any[])]
        if injected
            ip = _injected_receiver(func, struct_types)
            pushfirst!(ps, ip === nothing ? Dict{String,Any}() : ip)
        end
        push!(get!(() -> Tuple{String,Int,Vector{Any}}[], groups, (jname, length(ps))),
              (String(get(func, "mangled", get(func, "name", ""))), injected ? 1 : 0, ps))
    end
    out = Dict{String,Dict{Int,Symbol}}()
    for gkey in sort!(collect(keys(groups)))
        members = groups[gkey]
        length(unique(first.(members))) >= 2 || continue
        for j in 1:gkey[2]
            plans = Any[plan_at(m[3][j]) for m in members]
            hows = Symbol[:none for _ in members]
            for (a, (mangled, skip, _)) in enumerate(members)
                plan = plans[a]
                plan === nothing && continue
                (how, array) = (:same, false)
                for (b, (other, _, ps)) in enumerate(members)
                    (other == mangled || how === :none) && continue
                    q = plans[b]
                    q !== nothing && q.key == plan.key && continue
                    how = if q !== nothing
                        _values_meet(plan, q) ? :none : :exact
                    else
                        told = beside(plan, ps[j])
                        array |= told === :array
                        told === true ? :none : (told === :array || how === :exact) ? :exact : :beside
                    end
                end
                hows[a] = how === :exact && array ? :apart : how
            end
            # (Of two sequences beside an array, no pointer is one's more than the other's.)
            count(==(:apart), hows) > 1 && replace!(hows, :apart => :exact)
            for (a, (mangled, skip, _)) in enumerate(members)
                if plans[a] !== nothing
                    get!(() -> Dict{Int,Symbol}(), out, mangled)[j - skip] = hows[a]
                elseif any(!=(:none), hows)
                    push!(get!(() -> Set{Int}(), others, mangled), j - skip)
                end
            end
        end
    end
    return out
end

"""
What a function takes at an argument that is a container or an array: its C++ `type`, the
`size` of an object of it, for a sequence the type of an `element` as a vector of exactly
it is spelled, and whether a Julia vector may be a value of it without being a sequence
(`loose`: an optional, a variant).
"""
const _ArgumentKind = @NamedTuple{type::String, size::Int, element::Union{Nothing,String}, loose::Bool}
function _argument_kind(plan)::_ArgumentKind
    m = match(r"^AbstractVector\{(?:<:)?(.*)\}$"s, plan.vector)
    return (type = plan.kind.key, size = plan.kind.size, element = m === nothing ? nothing : String(m.captures[1]),
            loose = _is_container(plan) && plan.form in ("optional", "variant"))
end

"""
    _undecided_vectors(name, defs, kind_at) -> Vector{Tuple{String,Vector{String}}}

The signatures of a vector whose element type picks no overload, with the functions it
might be for: where two or more of `defs` (symbol, _, argument types) that are otherwise
alike take sequences of different elements at one argument, a vector whose element type
could hold the elements of each (`Any[]`, a `Vector{Real}` for two of numbers) or of none
(`Union{}[]`). None where one function takes any vector there.
"""
function _undecided_vectors(name::AbstractString, defs, kind_at)
    out = Tuple{String,Vector{String}}[]
    number(t) = occursin(r"^(?:U?Int\d+|Float\d+|Bool)$", _concrete_sig_type(t))
    n = isempty(defs) ? 0 : length(defs[1][3])
    for k in 1:n, rest in unique(Any[deleteat!(copy(d[3]), k) for d in defs])
        alike = [d for d in defs if deleteat!(copy(d[3]), k) == rest]
        any(alike) do (sym, _, types)
            kd = kind_at(sym, k)
            kd === nothing ? (types[k] == "Any" || occursin(r"\bAbstractVector(?!\{)", types[k])) : kd.loose
        end && continue
        found = Tuple{String,String}[]
        for (sym, _, _) in alike
            kd = kind_at(sym, k)
            (kd === nothing || kd.element === nothing) && continue
            push!(found, (sym, kd.element))
        end
        # (Two whose elements one value may be of both of count as one.)
        told = String[]
        foreach(f -> any(t -> _types_meet(t, f[2]), told) || push!(told, f[2]), found)
        length(told) >= 2 || continue
        with(t) = "$name($(join(vcat(rest[1:k-1], [t], rest[k:end]), ",")))"
        above(of) = with("AbstractVector{>:Union{$(join(sort(of), ", "))}}")
        push!(out, (above(told), first.(found)), (with("AbstractVector{Union{}}"), first.(found)))
        numbers = filter(number, told)
        2 <= length(numbers) < length(told) && push!(out, (above(numbers), String[f[1] for f in found if f[2] in numbers]))
    end
    return out
end

"""
    _container_overlap_stubs(chunks, describe; kinds) -> Vector{String}

A refusal for each argument two overloads would both take where a container is told
from another by the Julia value alone (`_container_overload_positions`, `:exact`). A
position there also takes an untyped pointer and the bytes the wrapper holds an
object as, and those say nothing of which container they are: `size_of(::Dict)` and
`size_of(::Vector)` are two methods, and `size_of(C_NULL)` is a value of both. Julia
does not always call that an ambiguity. Of two `Union`s that share a member it may take
one for the more specific, and the pointer went to the vector's function with no
error.

Read off the final text, after the dedup: two definitions of one name and as many
arguments, of two C++ functions, one of which takes a container (its body names
`CxxContainers`) or both of which take an array where they differ, whose types are equal at every position but some, and at each of
those are `Union`s with members in common. The stub (`_overload_refusal_stub`) takes
exactly those members, so it is more specific than both and takes no other call from
either. None where the members in common are all that one of the two takes (it is
the more specific one; an array that takes its objects alone aside), nor where a
definition has that signature already. A container whose position takes anything (a map
beside an array) shares an address with the other, and bytes or an object of its size.
A vector whose element type picks neither of two sequences has the same refusal
(`_undecided_vectors`).

An object the wrapper holds does say what it is: not by its Julia type, which is its
bytes, but by the C++ type it was built as. `kinds[symbol][position]` says what a
function takes at an argument that is a container or an array (`_ArgumentKind`); where every function has
one at each position they differ in, the stub asks the argument
(`CxxObjects.overload`) and calls the one function that takes it, by its own signature.
"""
function _container_overlap_stubs(chunks::Vector{String}, describe; kinds = Dict{String,Dict{Int,_ArgumentKind}}())
    members(t) = (m = match(r"^Union\{(.*)\}$"s, t);
                  m === nothing ? nothing : String[strip(x) for x in _split_toplevel_commas(m.captures[1])])
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Bool,Vector{String}}}}()
    taken = Set{String}()
    for chunk in chunks
        sym = _chunk_mangled_symbol(chunk)
        for key in _method_sig_keys(chunk)
            push!(taken, key)
            m = match(r"^([^(]+)\((.*)\)$"s, key)
            (m === nothing || sym == "<unknown symbol>" || isempty(m.captures[2])) && continue
            types = String[strip(t) for t in _split_toplevel_commas(m.captures[2])]
            push!(get!(() -> Tuple{String,Bool,Vector{String}}[], groups, (String(m.captures[1]), length(types))),
                  (sym, occursin("$(_CTR).", chunk), types))
        end
    end
    stubs = Dict{String,Set{String}}()           # signature => the symbols that share it
    differ = Dict{String,Set{Int}}()             # ...and the positions they differ in
    own = Dict{Tuple{String,String,Int},Vector{String}}()    # (name, symbol, arity) => its types
    kind_at(s, k) = get(get(kinds, s, Dict{Int,_ArgumentKind}()), k, nothing)
    # What a function whose container goes there as anything shares with one that says
    # what it takes: an address, and an object or bytes of the container's size.
    either(ms, kd) = filter(m -> m == "Ptr{Cvoid}" || occursin("NTuple{$(kd.size), UInt8}", m), ms)
    for (name, n) in sort!(collect(keys(groups)))
        defs = groups[(name, n)]
        for i in eachindex(defs), j in i+1:length(defs)
            ((sa, ca, ta), (sb, cb, tb)) = (defs[i], defs[j])
            sa != sb || continue
            ks = Int[k for k in 1:n if ta[k] != tb[k]]
            (ca || cb || all(k -> kind_at(sa, k) !== nothing && kind_at(sb, k) !== nothing, ks)) || continue
            types = String[]
            (within_a, within_b) = (true, true)      # whether all one takes is taken by the other
            for k in 1:n
                ta[k] == tb[k] && (push!(types, ta[k]); continue)
                (ma, mb) = (members(ta[k]), members(tb[k]))
                (qa, qb) = (kind_at(sa, k), kind_at(sb, k))
                shared = ma !== nothing && mb !== nothing ? filter(in(mb), ma) :
                         (qa === nothing || qb === nothing) ? String[] :
                         (ta[k] == "Any" && mb !== nothing) ? either(mb, qa) :
                         (tb[k] == "Any" && ma !== nothing) ? either(ma, qb) : String[]
                isempty(shared) && break
                within_a &= ma !== nothing && length(shared) == length(ma)
                within_b &= mb !== nothing && length(shared) == length(mb)
                push!(types, length(shared) == 1 ? shared[1] : "Union{" * join(sort!(shared), ", ") * "}")
            end
            length(types) == n || continue
            shapes = [types]
            if within_a || within_b
                # An array that takes its objects alone (`_array_objects`): all it takes, a
                # sequence beside it takes. Asked in two parts, each less than either's.
                objects(t) = (ms = members(t); ms !== nothing && any(startswith("$(_OWNED){"), ms) && !any(startswith("Abstract"), ms))
                (length(ks) == 1 && kind_at(sa, ks[1]) !== nothing && kind_at(sb, ks[1]) !== nothing &&
                 objects((within_a ? ta : tb)[ks[1]])) || continue
                k = ks[1]
                shared = something(members(types[k]), [types[k]])
                part(ms) = (length(ms) == 1 ? ms[1] : "Union{" * join(ms, ", ") * "}")
                shapes = [vcat(types[1:k-1], [part(ms)], types[k+1:end])
                          for ms in (filter(==("Ptr{Cvoid}"), shared), filter(!=("Ptr{Cvoid}"), shared)) if !isempty(ms)]
            end
            keys_of = filter(!in(taken), ["$name($(join(ts, ",")))" for ts in shapes])
            isempty(keys_of) && continue
            for key in keys_of
                union!(get!(() -> Set{String}(), stubs, key), (sa, sb))
                union!(get!(() -> Set{Int}(), differ, key), ks)
            end
            own[(name, sa, n)] = ta
            own[(name, sb, n)] = tb
        end
        for (key, syms) in _undecided_vectors(name, defs, kind_at)
            key in taken || union!(get!(() -> Set{String}(), stubs, key), syms)
        end
    end
    function first_asked(key)
        m = match(r"^([^(]+)\((.*)\)$"s, key)
        (name, n) = (String(m.captures[1]), length(_split_toplevel_commas(m.captures[2])))
        (syms, at) = (sort!(collect(stubs[key])), sort!(collect(get(differ, key, Int[]))))
        isempty(at) && return ""
        all(s -> all(k -> kind_at(s, k) !== nothing, at), syms) || return ""
        occursin("$(_OWNED){", key) || return ""
        one(xs) = "(" * join(xs, ", ") * ",)"
        io = IOBuffer()
        println(io, "    # An object held here says which C++ type it was built as.")
        println(io, "    _rb_to = RepliBuild.CxxObjects.overload(", one("arg$k" for k in at), ", ",
                one(one(repr(kind_at(s, k).type) for k in at) for s in syms), ")")
        for (i, s) in enumerate(syms)
            println(io, "    _rb_to == $i && return Base.invoke($name, Core.Tuple{", join(own[(name, s, n)], ", "), "}, ",
                    join(("arg$k" for k in 1:n), ", "), ")")
        end
        return String(take!(io))
    end
    return String[_overload_refusal_stub(key, sort!([String(describe(s)) for s in stubs[key]]), sort!(collect(stubs[key]));
                                         before = first_asked(key))
                  for key in sort!(collect(keys(stubs)))]
end

# Whether some Julia value is taken by both of two container positions: one type
# in both, or two that a value of one is also a value of (text, an integer that is
# an enum's). `nothing` alone in both is no value of one more than of the other,
# and as ambiguous as it is in C++.
_values_meet(p, q) = any(t -> any(u -> _concrete_sig_type(t) == _concrete_sig_type(u), q.takes), p.takes)

"""
    _types_meet(a, b) -> Bool

Whether some Julia value may be of both types, each spelled as a container's or an
array's position spells the values of exactly it: a member of a `Union` by itself, and a
collection by its elements, at every depth.
"""
function _types_meet(a::AbstractString, b::AbstractString)::Bool
    (a, b) = (_concrete_sig_type(replace(String(strip(t)), r"^<:" => "")) for t in (a, b))
    a == b && return true
    parts(t) = (m = match(r"^([\w.]+)\{(.*)\}$"s, t);
                m === nothing ? (t, String[]) : (String(m.captures[1]), String[strip(x) for x in _split_toplevel_commas(m.captures[2])]))
    ((ha, pa), (hb, pb)) = (parts(a), parts(b))
    ha == "Union" && return any(x -> _types_meet(x, b), pa)
    hb == "Union" && return any(x -> _types_meet(a, x), pb)
    return ha == hb && length(pa) == length(pb) && !isempty(pa) && ha in ("AbstractVector", "AbstractSet", "AbstractDict", "Pair", "Tuple") &&
           all(((x, y),) -> _types_meet(x, y), zip(pa, pb))
end

"Whether a list of initial values or a view of elements beside this container takes no Julia vector, so that the container does: a `std::vector`, whatever it holds."
_taken_before_lists(plan)::Bool = JLCSIRGenerator.FunctionGen.array_key(plan.key) !== nothing

"""
    _container_beside(plan, spelled, vectors, array = nothing) -> Bool | :array

Whether a value a container position takes is one that another function's position
took: that one is spelled `spelled` where a set disagrees on it, and takes the Julia
vectors `vectors` says (`:any`, the element types, or `nothing`). `:array` where that one
is an array (`array`, its `_array_plan`) and the container a sequence of other elements.
"""
function _container_beside(plan, spelled::AbstractString, vectors, array = nothing)::Union{Bool,Symbol}
    if plan.form in ("range", "multiset", "multimap")
        array === nothing ||
            return any(v -> v !== nothing && _types_meet(plan.vector, v), (array.vector, array.integers)) ? true : :array
        vectors === nothing && return occursin("AbstractVector", spelled)
        vectors === :any && return true
        m = match(r"^AbstractVector\{(.*)\}$", plan.vector)
        return m === nothing || any(v -> _types_meet(m.captures[1], v), vectors)
    end
    plan.form in ("map", "set") && return false
    # An optional or a variant takes the values themselves.
    m = match(r"^Union\{(.*)\}$", spelled)
    others = m === nothing ? [String(spelled)] : String[String(strip(x)) for x in _split_toplevel_commas(m.captures[1])]
    integer(x) = occursin(r"^(?:Integer|Real|Number|U?Int\d+|C(?:u?int|u?long|u?longlong|u?short|u?char|char|size_t|ssize_t))$", x)
    for t in plan.takes
        t == "Nothing" && continue
        t == "AbstractString" && ((t in others || spelled == "Any") ? (return true) : continue)
        startswith(t, "Ptr") && return true
        integer(t) && (any(integer, others) ? (return true) : continue)
        for m in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", t)
            m.match in ("RepliBuild", "CxxObjects", "Owned", "Moved", "Union", "NTuple", "UInt8") && continue
            occursin(Regex("\\b\\Q$(m.match)\\E\\b"), spelled) && return true
        end
        (spelled == "Any" && startswith(t, "Abstract")) && return true
    end
    return false
end

"""
Whether a string or a byte vector may be a value of a container beside an input
stream (`_stream_text_positions`): of anything but a map or a set. It then goes to the
container, and the stream takes an `IO`.
"""
_container_takes_vectors_or_text(plan) = _is_container(plan) && !(plan.form in ("map", "set"))

"""
The line of a body that makes what the call is given of parameter `name` (`sym`), the
argument it is, and whether that is an address. `alone`: no other function has the name
and as many arguments. `took`: the type the position took before it took Julia values.
"""
function _container_setup(sym, plan, passing, position::Symbol, was::AbstractString, name::AbstractString, alone::Bool,
                          took::AbstractString)
    (how, S) = passing
    shape = _container_const(plan.kind)
    # Beside other functions of the name, a value of its own form alone.
    alone || (name = "$(_CTR).formed($shape, $name)")
    # ...and where it is `::Any` and was not, nothing it had no method for.
    alone && took != "Any" &&
        (name = "$(_CTR).given($took, $(plan.jtype), $(isempty(S) ? "NTuple{$(plan.kind.size), UInt8}" : S), $shape, $name)")
    how === :lend && return ("$sym = $(_CTR).container_lent($(plan.jtype), $S, $shape, $name)", "$sym.arg", false)
    how === :bytes && return ("$sym = $(_CTR).container_value($(plan.jtype), $S, $shape, $name)", sym, false)
    bytes = "NTuple{$(plan.kind.size), UInt8}"
    position === :ref &&
        return ("$sym = $(_CTR).container_inout($(plan.jtype), $bytes, $shape, $was, $name)", "$sym.ptr", true)
    return ("$sym = $(_CTR).container_arg($(plan.jtype), $bytes, $shape, $was, $(position === :value), $name)", "$sym.ptr", true)
end

# ── A return ─────────────────────────────────────────────────────────────────

_container_words(plan) = plan.form == "optional" ? "a copy of what the C++ object holds, or `nothing`" :
    plan.form == "variant" ? "a copy of the value the C++ object holds" : "a copy of the C++ container"

"`doc`, a function's docstring, saying that it returns the container's Julia value."
function _container_return_doc(doc::AbstractString, plan)
    isempty(doc) && return String(doc)
    out = replace(String(doc), r"(\) -> )[^\n]*" => SubstitutionString("\\1" * escape_string(plan.rtype)); count = 1)
    return replace(out, r"(# Returns\n\s*- )`[^\n]*" =>
        SubstitutionString("\\1`" * escape_string(plan.rtype) * "`: $(_container_words(plan))."); count = 1)
end

"""
    _container_value_wrapper_pair(julia_name, param_sig, comment, read_body, held_body, plan; doc_comment, held) -> String

The functions for a container returned by value: `<name>`, which returns the Julia
value (`read_body`), and `<name>_held`, whose body (`held_body`) is what `<name>` was:
the C++ object itself, or the wrapper's struct of its bytes (`held` is the type it
returns). With `held_body === nothing` only `<name>` is written.
"""
function _container_value_wrapper_pair(julia_name::AbstractString, param_sig::AbstractString, comment::AbstractString,
                                       read_body::AbstractString, held_body, plan; doc_comment::AbstractString = "",
                                       held::AbstractString = "")::String
    shown = replace(plan.key, r"[\r\n`]" => " ")
    read = """
    $doc_comment
    function $julia_name($param_sig)::$(plan.rtype)
        $comment
    $read_body
    end

    """
    held_body === nothing && return read
    return read * """
    \"\"\"
        $(julia_name)_held($param_sig) -> $held

    `$julia_name`, with what it returns left as the C++ `$shown` it is, as C++ built it:
    for a function that takes one, and for what a Julia copy does not have (its order,
    its identity). `$julia_name` returns $(_container_words(plan)).
    \"\"\"
    function $(julia_name)_held($param_sig)
        $comment
    $held_body
    end

    """
end

"""
    _container_ref_wrapper_pair(julia_name, param_sig, head, call, plan; doc_comment, with_ptr, within) -> String

The two functions for a container returned by `const&`: `<name>`, which reads the one
the reference names, and `<name>_ptr`, which returns the address as the function
always did (`_array_ref_wrapper_pair`'s shape). `within` is where it is read when the
call builds its arguments (`_within_call`).
"""
function _container_ref_wrapper_pair(julia_name::AbstractString, param_sig::AbstractString, head::AbstractString,
                                     call::AbstractString, plan; doc_comment::AbstractString = "",
                                     with_ptr::Bool = true, within::Union{Nothing,Function} = nothing)::String
    shown = replace(plan.key, r"[\r\n`]" => " ")
    body = _reference_body(head, call, "$julia_name: the library returned a null reference where a C++ container was expected.",
                           "$(_CTR).read($(plan.jtype), $(_container_const(plan.kind)), ptr)", within)
    read = """
    $doc_comment
    function $julia_name($param_sig)::$(plan.rtype)
    $(with_ptr ? "" : "    # The address of this container is not offered as `$(julia_name)_ptr`: the library has a function of that name.\n")$body
    end

    """
    with_ptr || return read
    return read * """
    \"\"\"
        $(julia_name)_ptr($param_sig) -> Ptr

    The address of the C++ `$shown` `$julia_name` reads: the library's own
    object, not a copy. It is good for as long as the library keeps the object.
    `RepliBuild.elements(p)` reads its elements where they are.$(_temporary_address_doc(within))
    \"\"\"
    function $(julia_name)_ptr($param_sig)
    $(head)return $call
    end

    """
end

"""
    _report_containers(nodes, refusals, not_containers, returns, text)

The wrap's lines for containers: how many C++ types a Julia value stands for (the
ones the final `text` names), each type the build described that the wrapper makes no
value of, with why, the types asked about that are none, and every function whose
return is now a Julia value (`returns`: Julia name => type). Silent for a library with
none of these.
"""
function _report_containers(nodes::AbstractDict, refusals::AbstractDict, not_containers, returns::AbstractDict, text::AbstractString)
    shown = sort!(unique(String[nodes[id].rtype for id in keys(nodes) if occursin(Regex("\\b_RB_CTR_$(id)\\b"), text)]))
    isempty(shown) ||
        println("  wrap: C++ containers take a Julia value or come back as one, copied by the functions the build compiled, as: ",
                join(first(shown, 8), ", "), length(shown) > 8 ? ", …" : "")
    for key in sort!(collect(keys(refusals)))
        println("  wrap: ", refusals[key])
    end
    names = sort!(unique(String[String(get(n, "key", "")) for n in not_containers if n isa AbstractDict]))
    isempty(names) ||
        println("  wrap: $(length(names)) type(s) that look like a container are none a Julia value stands for (the build's ",
                "compiler says so): ", join(first(names, 6), "; "), length(names) > 6 ? "; …" : "")
    isempty(returns) ||
        println("  wrap: $(length(returns)) function(s) return a Julia value where they returned the C++ container; what each ",
                "returned is under `<name>_held` (by value) or `<name>_ptr` (by reference): ",
                join(("$n -> $(returns[n])" for n in sort!(collect(keys(returns)))), ", "))
    return
end
