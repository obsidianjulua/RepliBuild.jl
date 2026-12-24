include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const MI = "std::map<int, int>"
case(MI, "make") do
    m = M.create_std_map_int_int()
    m[1] = 10; m[7] = 70
    works((length(m), m[7], haskey(m, 1), haskey(m, 2)), (2, Cint(70), true, false), "create_std_map_int_int(), setindex!, getindex, haskey")
end
case(MI, "takes a Julia Dict") do
    takes(10, "a Dict{Cint,Cint}") do
        M.map_get(Dict{Cint,Cint}(1 => 10), 1)
    end
end
case(MI, "pass by reference") do
    m = M.create_std_map_int_int(); m[1] = 10; m[7] = 70
    works((M.map_get(m, 7), M.map_get(m, 3), M.map_last_key(m)), (70, -1, 7), "a CppMap")
end
case(MI, "pass by value") do
    m = M.create_std_map_int_int(); m[1] = 10; m[7] = 70
    works((M.map_size_val(m), M.map_size_val(m)), (2, 2), "a CppMap, passed twice")
end
case(MI, "return by value") do
    works(M.map_make(4), Dict{Int32,Int32}(0 => 0, 1 => 1, 2 => 4, 3 => 9), "a Dict")
end
case(MI, "intact after the return") do
    # The map's end marker is inside the map object, and the tree's root points
    # back at it. The library reads its last key through rbegin().
    intact(M.map_last_key_self(), M.map_last_key(M.map_make_held(4)), 3)
end

const MS = "std::map<std::string, int>"
case(MS, "make") do
    m = M.create_std_map_std_string_int()
    m["one"] = 1
    works((length(m), m["one"]), (1, Cint(1)), "create_std_map_std_string_int() with String keys")
end
case(MS, "return by value") do
    works(fn(:smap_make)(), Dict{String,Int32}("one" => 1, "two" => 2), "a Dict with String keys")
end
case(MS, "pass by reference") do
    works((M.smap_get(Dict("two" => 2), "two"), M.smap_get(Dict("two" => 2), "six")), (2, -1), "a Dict{String,Int}")
end

const UM = "std::unordered_map<int, int>"
case(UM, "make") do
    m = M.create_std_unordered_map_int_int()
    m[1] = 10; m[7] = 70
    works((length(m), m[7], M.umap_get(m, 7), M.umap_get(m, 2)), (2, Cint(70), 70, -1), "create_std_unordered_map_int_int()")
end
case(UM, "return by value") do
    works(M.umap_make(5), Dict{Int32,Int32}(k => k + 10 for k in 0:4), "a Dict")
end
case(UM, "pass by reference") do
    works((M.umap_get(Dict(7 => 70), 7), M.umap_get(Dict(7 => 70), 2)), (70, -1), "a Dict{Int,Int}")
end

case(UM, "intact after the return") do
    # The bucket of the map's first element points at the list head inside the
    # map object, and every lookup goes through that pointer.
    intact(M.umap_intact_self(), M.umap_intact(M.umap_make_held(5)), 1)
end

const SI = "std::set<int>"
case(SI, "make") do
    nomake(r"set", "the entry is in [types] templates and gets no constructor")
end
case(SI, "return by value") do
    works(M.set_make(4), Set{Int32}([0, 2, 4, 6]), "a Set")
end
case(SI, "pass by reference") do
    works((M.set_has(Set([6, 5]), 6), M.set_has(Set([6, 5]), 4)), (1, 0), "a Set{Int}")
end
case(SI, "intact after the return") do
    intact(M.set_last_self(), M.set_last(M.set_make_held(4)), 6)
end
done()
