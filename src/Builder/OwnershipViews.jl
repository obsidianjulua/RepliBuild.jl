# OwnershipViews.jl — views of elements: `std::span<const T>`, `std::span<T>`,
# abseil's `Span<T>`, a library's own.
#
# A view owns nothing: it is a pointer and a count over memory somebody else has.
# So a Julia vector's own memory can be behind one for the length of a call, and
# nothing is copied or ended. `FunctionGen.element_view_key` nominates a type, by its
# name or its declarations; the question an `array` row asks (`ARRAY_PREAMBLE`)
# already answers for one: `ARR_VIEW` says it is trivially copyable and
# destructible, so it owns no elements, `ARR_WRITES` that its elements can be
# written through it, and `arrmake` makes one over the memory it is given and
# checks that `data()` gives that memory back. Such a row is an `array` row marked
# `elem_view`, of the same convention (`ARRAY_VERSION`), and only where its answers
# are filed differs: a view is made and read by other rules than an array that owns
# its elements.
#
# The wrapper's side is `Wrapper/Cpp/ViewsCpp.jl`, the runtime's `Runtime/CxxViews.jl`.

"Why a type the build asked about is no view of elements (`checked!`)."
const NOT_A_VIEW = "the build's compiler says it is no view of elements (`data()` and `size()` of one do not give a " *
                   "pointer and a count, or it owns what it holds: it is not trivially copyable and destructible)"

# The key of a type the build asks about as a view. A type that is a container by its
# declarations (`begin()` and `end()`) is one only where the debug information says C++
# passes it as its bytes, which nothing that owns its elements is (Jolt's `Array` has
# every declaration a view has, and no such fact); any other is asked about as a container.
function _elem_view_nominee(c_type::AbstractString, structs, record_abi)
    key = FG.element_view_key(c_type, structs, record_abi)
    (key === nothing || startswith(key, "span<") || FG.container_key(key, record_abi) === nothing) && return key
    facts = get(record_abi, key, nothing)
    return facts isa AbstractDict && get(facts, "pass", nothing) == "value" ? key : nothing
end

# Mark a candidate row as the question whether its type is a view of elements.
function _mark_elem_view!(w::AbstractDict, key::AbstractString)
    w["array"] = w["array_only"] = w["elem_view"] = true
    w["array_key"] = String(key)
    occursin(r"\barray<", key) && (w["leaf_fixed"] = true)
    return w
end

# Why the row's type is no view, for a row that asks; `nothing` for one that is, and
# for every other row. The plan's `not_element_views` names it.
function _elem_view_refusal!(plan::AbstractDict, r::AbstractDict, flags::Integer)
    (get(r, "elem_view", false) != true || (flags & ARR_VIEW) != 0) && return nothing
    push!(get!(() -> Dict{String,Any}[], plan, "not_element_views"),
          Dict{String,Any}("key" => String(r["array_key"]), "reason" => NOT_A_VIEW))
    return NOT_A_VIEW
end

# Move the entry of a view's row, written as an array's, to where views are filed.
function file_elem_view!(elem_views::AbstractDict, r::AbstractDict, arrays::AbstractDict)
    get(r, "elem_view", false) == true || return
    key = String(r["array_key"])
    haskey(arrays, key) && (elem_views[key] = pop!(arrays, key))
    return
end

# The metadata's `element_views` and `not_element_views`, each only where there is one.
function elem_view_metadata!(out::AbstractDict, elem_views::AbstractDict, plan::AbstractDict)
    isempty(elem_views) || (out["element_views"] = elem_views)
    none = Dict{String,String}(String(n["key"]) => String(n["reason"]) for n in get(plan, "not_element_views", Any[])
                               if !haskey(elem_views, String(n["key"])))
    isempty(none) || (out["not_element_views"] =
        Dict{String,Any}[Dict{String,Any}("key" => k, "reason" => none[k]) for k in sort!(collect(keys(none)))])
    return out
end
