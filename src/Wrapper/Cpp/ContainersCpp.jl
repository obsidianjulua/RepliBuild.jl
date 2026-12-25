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
arrays' constants, and `nodes`, each container's by kind id.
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
end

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
    plain(t) = _part(t, t, t, "$(_CTR).Plain($size)")
    if class == OwnershipUnit.PART_PLAIN
        if kind == 11
            variant && return plain("Nothing")
            return "it holds $shown, an empty class"
        elseif kind == 12
            m = type isa AbstractString ? match(r"^std::(?:\w+::)*complex<(double|float)>$", type) : nothing
            m !== nothing && size == (m.captures[1] == "double" ? 16 : 8) &&
                return plain(m.captures[1] == "double" ? "Base.ComplexF64" : "Base.ComplexF32")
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
    return _part(held, held, "Union{$held, $(_MOVED){$T}$(found isa Tuple ? ", $T" : "")}",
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
type there), or of exactly its types (`:beside`, `:exact`). `Any` stays `Any`. The function loop
and the overload prediction both spell it through this.
"""
function _container_param_spelling(spelled::AbstractString, plan, how::Symbol)
    (how === :free || spelled == "Any") && return "Any"
    how in (:exact, :beside) && return "Union{$(join(_container_takes(plan), ", ")), $spelled}"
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
own struct where it has one. A position that named its type takes that and a value
of exactly its types.
"""
function _container_strict(plan, how::Symbol, was::AbstractString, pointer_type::AbstractString, struct_name::AbstractString)
    was == "Any" && how !== :exact && return "Any"
    forms = String[_container_takes(plan)...]
    if was != "Any"
        push!(forms, was)
        return "Union{$(join(unique(forms), ", "))}"
    end
    push!(forms, pointer_type)
    for b in unique(isempty(struct_name) ? ["NTuple{$(plan.kind.size), UInt8}"] : ["NTuple{$(plan.kind.size), UInt8}", struct_name])
        append!(forms, [b, "Base.RefValue{$b}", "$(_OWNED){$b}", "$(_MOVED){$b}", "Base.RefValue{$(_OWNED){$b}}"])
    end
    return "Union{$(join(unique(forms), ", "))}"
end

"""
    _container_overload_positions(functions, struct_types, plan_at, beside) -> Dict{String,Dict{Int,Symbol}}

For each mangled symbol, how a position of `func["parameters"]` that is a container
(`plan_at(p)`, a `_container_plan`) takes a Julia value, where another C++ function has
its Julia name and as many arguments (a receiver counted): `:same`, `:exact`,
`:beside` or `:none`, not at all. A position with no entry is `:free`.

No call that reached a function before may be taken from it, and none may have two
methods to choose from. So by what each other function takes at the position:

  * the same type: nothing is told apart there (`:same`);
  * another container: each takes a value of exactly its own types (`:exact`), and
    neither takes one where some value is both's;
  * anything else (`beside(plan, p)`: whether a value the container would take is one
    that position took): `:none` where so, else `:beside`.
"""
function _container_overload_positions(functions, struct_types, plan_at, beside)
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
            for (a, (mangled, skip, _)) in enumerate(members)
                plan = plans[a]
                plan === nothing && continue
                how = :same
                for (b, (other, _, ps)) in enumerate(members)
                    (other == mangled || how === :none) && continue
                    q = plans[b]
                    q !== nothing && q.key == plan.key && continue
                    clash = q !== nothing ? _values_meet(plan, q) : beside(plan, ps[j])
                    how = clash ? :none : (q !== nothing || how === :exact) ? :exact : :beside
                end
                get!(() -> Dict{Int,Symbol}(), out, mangled)[j - skip] = how
            end
        end
    end
    return out
end

"""
    _container_overlap_stubs(chunks, describe) -> Vector{String}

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
`CxxContainers`), whose types are equal at every position but some, and at each of
those are `Union`s with members in common. The stub (`_overload_refusal_stub`) takes
exactly those members, so it is more specific than both and takes no other call from
either. None where the members in common are all that one of the two takes (it is
the more specific one), nor where a definition has that signature already.
"""
function _container_overlap_stubs(chunks::Vector{String}, describe)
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
    for (name, n) in sort!(collect(keys(groups)))
        defs = groups[(name, n)]
        for i in eachindex(defs), j in i+1:length(defs)
            ((sa, ca, ta), (sb, cb, tb)) = (defs[i], defs[j])
            ((ca || cb) && sa != sb) || continue
            types = String[]
            (within_a, within_b) = (true, true)      # whether all one takes is taken by the other
            for k in 1:n
                ta[k] == tb[k] && (push!(types, ta[k]); continue)
                (ma, mb) = (members(ta[k]), members(tb[k]))
                shared = (ma === nothing || mb === nothing) ? String[] : filter(in(mb), ma)
                isempty(shared) && break
                within_a &= length(shared) == length(ma)
                within_b &= length(shared) == length(mb)
                push!(types, length(shared) == 1 ? shared[1] : "Union{" * join(sort!(shared), ", ") * "}")
            end
            (length(types) == n && !within_a && !within_b) || continue
            key = "$name($(join(types, ",")))"
            key in taken || union!(get!(() -> Set{String}(), stubs, key), (sa, sb))
        end
    end
    return String[_overload_refusal_stub(key, sort!([String(describe(s)) for s in stubs[key]]), sort!(collect(stubs[key])))
                  for key in sort!(collect(keys(stubs)))]
end

# Whether some Julia value is taken by both of two container positions: one type
# in both, or two that a value of one is also a value of (text, an integer that is
# an enum's). `nothing` alone in both is no value of one more than of the other,
# and as ambiguous as it is in C++.
_values_meet(p, q) = any(t -> any(u -> _concrete_sig_type(t) == _concrete_sig_type(u), q.takes), p.takes)

"""
    _container_beside(plan, spelled, vectors) -> Bool

Whether a value a container position takes is one that another function's position
took: that one is spelled `spelled` where a set disagrees on it, and takes the Julia
vectors `vectors` says (`:any`, the element types, or `nothing`).
"""
function _container_beside(plan, spelled::AbstractString, vectors)::Bool
    if plan.form in ("range", "multiset", "multimap")
        vectors === nothing && return occursin("AbstractVector", spelled)
        vectors === :any && return true
        m = match(r"^AbstractVector\{(.*)\}$", plan.vector)
        return m === nothing || startswith(m.captures[1], "<:") || _concrete_sig_type(String(m.captures[1])) in vectors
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
