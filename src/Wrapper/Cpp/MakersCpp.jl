# MakersCpp.jl — a held C++ container's elements, and a container that lasts: the text a
# wrapper has for `RepliBuild.elements` and its makers (`std_vector_int([1, 2, 3])`).
#
# What a type is comes from the plans the call sites have (`_array_plan`,
# `_container_plan`) and from the members' (`_members_section`). Here each gets a line that
# says what an object of it holds (`CxxElements.holds!`), one that says what a pointer to
# it points at (`CxxElements.contents`), and a function that makes one from a Julia value.
# GeneratorCpp calls `_held_containers_section` once its text is final.

const _ELE = "RepliBuild.CxxElements"

"The type a pointer to a container the module has no struct for points at (`_held_containers_section` defines the ones its text names)."
_container_at(kind) = "_RB_AT_$(kind.id)"

"Whether a plan is of a container `RepliBuild.elements` visits: an optional, a variant and a tuple are values."
_has_elements(plan) = plan isa NamedTuple && (!_is_container(plan) || plan.form in ("range", "set", "map", "multiset", "multimap"))

"""
    _returned_container_pointers(functions, names, sanitize, plan_of) -> Dict{String,Tuple{Int,String}}

By C type, for each `T&`, `const T&`, `T*` and `const T*` some function returns where `T`
is a container the build described (`plan_of(c_type)`) and the module has no type of its
name (`_typed_pointer_return` with `names`): the container's kind id and the Julia type of
the pointer, which says what it points at and whether C++ lets one write there
(`CxxElements.At`). Such a return was a `Ptr{Cvoid}`, which says neither.
"""
function _returned_container_pointers(functions, names, sanitize, plan_of)
    out = Dict{String,Tuple{Int,String}}()
    FG = JLCSIRGenerator.FunctionGen
    for f in functions
        c = String(get(get(f, "return_type", Dict()), "c_type", ""))
        (haskey(out, c) || !(endswith(c, "&") || endswith(c, "*")) || endswith(c, "&&")) && continue
        _typed_pointer_return(c, names, sanitize) === nothing || continue
        to = String(strip(chop(c)))
        occursin(r"[*&]\s*(?:const)?$", to) && continue
        plan = plan_of(to * "&")
        _has_elements(plan) || continue
        writes = FG.array_position(to * "&") === :ref
        out[c] = (plan.kind.id, "Ptr{$(_container_at(plan.kind)){$writes}}")
    end
    return out
end

"""
    _held_container_plans(call_plans, own_members, member_text, ctx) -> Vector

The containers a module says something of for `RepliBuild.elements`: every one a call
site has a plan of (`call_plans`, by key), and every one a member of `member_text`
(`_members_section`) is, once per kind, in id order.
"""
function _held_container_plans(call_plans::AbstractDict, own_members::AbstractDict, member_text::AbstractString, ctx::_ContainerContext)
    out = Dict{Int,Any}(p.kind.id => p for p in values(call_plans) if p isa NamedTuple)
    types = get(own_members, "types", Dict{String,Any}())
    for key in sort!(collect(String, keys(types)))
        entry = types[key]
        kind = _kind_from_facts(key, entry)
        (kind === nothing || haskey(out, kind.id)) && continue
        how = get(entry, "how", "")
        occursin(Regex("\\b_RB_$(how == "array" ? "ARR" : "CTR")_$(kind.id)\\b"), member_text) || continue
        plan = how == "array" ? _array_plan_of(key, entry, ctx.structs; value_struct = ctx.value_struct, enum_name = ctx.enum_name) :
               how == "container" ? _container_plan_of(key, _container_node(key, entry, ctx)) : nothing
        plan isa NamedTuple && (out[kind.id] = plan)
    end
    return Any[out[id] for id in sort!(collect(keys(out)))]
end

"""
    _maker_type(t) -> String

The C++ type `t` as one writes it: the arguments the standard library fills in itself
left out (its allocator, `std::less<K>`, `std::hash<K>`, `std::equal_to<K>`,
`std::char_traits<char>`, at every depth), the inline namespaces of the runtime cut, and
`std::string` by that name. An allocator, a comparator or a hash of the library's stays.
"""
function _maker_type(t::AbstractString)::String
    s = String(strip(replace(String(t), r"\bstd::(?:__cxx11|__\d+)::" => "std::")))
    m = match(r"^([^<>]*[\w>])\s*<(.*)>$"s, s)
    m === nothing && return replace(s, r"\s+" => " ")
    args = String[_maker_type(a) for a in Compiler._split_depth0_commas(String(m.captures[2]))]
    isempty(args) && return s
    k = args[1]
    filled(a) = startswith(a, "std::allocator<") || a == "std::char_traits<char>" ||
                a in ("std::less<$k>", "std::hash<$k>", "std::equal_to<$k>")
    while length(args) > 1 && filled(args[end])
        pop!(args)
    end
    head = String(strip(m.captures[1]))
    (occursin(r"^(?:std::)?basic_string$", head) && args == ["char"]) && return "std::string"
    return head * "<" * join(args, ", ") * ">"
end

# The type a plan is of, as `_maker_type` writes it, and whether it is the standard library's.
# (The debug information's name for one has no scope; `scope` is what the build recorded.)
function _maker_spelling(plan, scope)
    _is_container(plan) && return (_maker_type(plan.node.name), startswith(plan.node.name, "std::"))
    key = plan.key
    std = startswith(key, "std::") || (scope === nothing ? occursin("std::allocator<", key) : occursin(r"^std\b", String(scope)))
    return (_maker_type(std && !startswith(key, "std::") ? "std::" * key : key), std)
end

# A type in a function's name. (`2UL` is `2`: compilers write an integer's suffix two ways.)
_maker_word(type) = String(_sanitize_cpp_type_name(replace(_with_renamed_types(type), r"(?<![\w.])(\d+)[uUlL]+\b" => s"\1")))

"""
    _container_makers(plans; scope_of, taken, struct_of) -> (makers, shared)

The makers of a module: for each container in `plans` it can build, `(name, plan, type,
T)`: the function's name, the C++ type as `_maker_type` writes it and the Julia type its
object is held as. A standard container's is `std_<template>_<arguments>`, a class of the
library's `make_<name>`; a name in `taken` is passed over for `make_<name>`. Two types that
come out as one name have no maker, and `shared` lists them by it; one type two signatures
spell differently is one.
"""
function _container_makers(plans; scope_of = _ -> nothing, taken = Set{String}(), struct_of = _ -> nothing)
    by_name = Dict{String,Vector{Any}}()
    for plan in sort(collect(Any, plans); by = p -> p.kind.id)
        (_has_elements(plan) && plan.builds) || continue
        (type, std) = _maker_spelling(plan, scope_of(plan.key))
        base = std ? _maker_word(type) : "make_" * something(_renamed_type(plan.key), _maker_word(_maker_type(plan.key)))
        ms = get!(() -> Any[], by_name, base)
        any(m -> _same_type_spelling(m.type) == _same_type_spelling(type), ms) ||
            push!(ms, (plan = plan, type = type, T = something(std ? nothing : struct_of(plan), "NTuple{$(plan.kind.size), UInt8}")))
    end
    makers = Any[]
    shared = Dict{String,Vector{String}}()
    used = Set{String}(taken)
    for base in sort!(collect(keys(by_name)))
        ms = by_name[base]
        if length(ms) > 1
            shared[base] = sort!(String[m.type for m in ms])
            continue
        end
        name = base
        while name in used
            name = "make_" * name
        end
        push!(used, name)
        push!(makers, (name = name, plan = ms[1].plan, type = ms[1].type, T = ms[1].T))
    end
    return (makers, shared)
end

_shape_const(plan) = _is_container(plan) ? _container_const(plan.kind) : _array_const(plan.kind)

"The function a module makes a container that lasts with (`_container_makers`)."
function _container_maker_text(m)::String
    shown = replace(m.type, r"[\r\n`]" => " ")
    what = !_is_container(m.plan) || m.plan.form in ("range", "multiset") ? "a vector" : m.plan.form == "set" ? "a set" :
           m.plan.form == "map" ? "a dictionary" : "a vector of pairs"
    return """
    \"\"\"
        $(m.name)(x = ()) -> $(_OWNED){$(m.T)}

    A C++ `$shown` holding a copy of `x` ($what, or anything one is made of), which lasts
    until Julia collects it or `RepliBuild.release!(c)` ends it. Pass it where a function
    keeps the container it is given: it goes as the object itself, and what the library
    writes is in it. `RepliBuild.elements(c)` reads its elements where they are.
    \"\"\"
    $(m.name)(x = ()) = $(_ELE).lasting($(m.plan.jtype), $(m.T), $(_shape_const(m.plan)), x)

    """
end

"""
    _held_containers_section(plans, pointers, makers, shared, types_of) -> String

The text for `RepliBuild.elements` and the makers: per container in `plans`, what an object
of it holds; what a pointer to one points at, a type of its own where a function returns
one the module has no struct for (`pointers`, `_returned_container_pointers`) and the
module's own types of its name (`types_of(plan)`); then the makers. Empty for a library
with no container.
"""
function _held_containers_section(plans, pointers::AbstractDict, makers, shared::AbstractDict, types_of)::String
    isempty(plans) && return ""
    io = IOBuffer()
    println(io, "# The containers `RepliBuild.elements(x)` reads where they are: what an object of each type holds, and")
    println(io, "# what a pointer to one that a function returns points at (`{false}`: C++ gave it as `const`).")
    ids = Set{Int}(first.(values(pointers)))
    for p in sort(collect(Any, plans); by = p -> p.kind.id)
        println(io, "$(_ELE).holds!($(_shape_const(p)), $(p.jtype))")
        _has_elements(p) || continue
        of = "$(_ELE).Contents{$(p.jtype)}($(_shape_const(p)))"
        if p.kind.id in ids
            println(io, "struct $(_container_at(p.kind)){W} <: $(_ELE).At{W} end")
            println(io, "$(_ELE).contents(::Core.Type{<:$(_container_at(p.kind))}) = $of")
        end
        for t in types_of(p)
            println(io, "$(_ELE).contents(::Core.Type{$t}) = $of")
        end
    end
    println(io)
    for name in sort!(collect(keys(shared)))
        println(io, "# No `$name` makes a container that lasts: $(length(shared[name])) C++ types would have that name, ",
                join(("`$(replace(t, r"[\r\n`]" => " "))`" for t in shared[name]), " and "), ".")
    end
    isempty(shared) || println(io)
    foreach(m -> print(io, _container_maker_text(m)), makers)
    return String(take!(io))
end

"What the wrap says of the makers (`_container_makers`)."
function _report_makers(makers, shared::AbstractDict)
    isempty(makers) ||
        println("  wrap: $(length(makers)) container type(s) can be made in Julia to last, for a function that keeps the one it is ",
                "given: ", join((m.name for m in first(makers, 8)), ", "), length(makers) > 8 ? ", …" : "")
    for name in sort!(collect(keys(shared)))
        println("  wrap: no `$name` makes a container that lasts: it would be the name of ", join(shared[name], " and "))
    end
    return
end
