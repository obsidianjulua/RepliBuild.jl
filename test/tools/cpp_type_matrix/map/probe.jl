include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const RB = M.RepliBuild                 # what `using RepliBuild` gives a user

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

case(MI, "pass by value") do
    works(M.map_size_val(Dict(1 => 10, 7 => 70)), 2, "a Dict{Int,Int}")
end
case(MI, "pass by reference") do
    d = Dict(1 => 10, 2 => 20)
    M.map_grow(d)
    works(d, Dict(2 => 20, 9 => 90), "std::map<int, int>& the library writes: the caller's Dict holds what it left")
end
case(MI, "return by reference") do
    works((M.map_kept(), M.map_get(M.map_kept_ptr(), 3)), (Dict{Int32,Int32}(1 => 10, 3 => 30), 30), "const std::map<int, int>& is a Dict; `map_kept_ptr` is the address")
end
case(MI, "read in place") do
    m = RB.elements(M.map_make_held(4))
    works((length(m), m[3], haskey(m, 9), collect(keys(m))), (4, Cint(9), false, Cint[0, 1, 2, 3]), "`RepliBuild.elements(M.map_make_held(4))`: lookup, and the keys in C++'s order")
end

const MS = "std::map<std::string, int>"
case(MS, "make") do
    m = M.create_std_map_std_string_int()
    m["one"] = 1
    works((length(m), m["one"]), (1, Cint(1)), "create_std_map_std_string_int() with String keys")
end
case(MS, "make") do
    m = M.std_map_std_string_int(Dict("one" => 1, "two" => 2))
    works((M.smap_get(m, "two"), M.smap_get(m, "six")), (2, -1), "`M.std_map_std_string_int(Dict(…))`")
end
case(MS, "kept by the library, called later") do
    m = M.std_map_std_string_int(Dict("one" => 1))
    M.smap_keep(m)
    GC.gc()
    GC.@preserve m works(M.smap_kept_get("one"), 1, "one a maker made: the library keeps its address")
end
case(MS, "read in place") do
    m = RB.elements(fn(:smap_make, :_held)())
    works((m["two"], haskey(m, "six"), sort!(collect(keys(m)))), (Cint(2), false, ["one", "two"]), "`RepliBuild.elements` of the held map")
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
    s = M.std_set_int([4, 6])
    M.set_drop(s, 4)
    works((M.set_has(s, 6), M.set_has(s, 4)), (1, 0), "`M.std_set_int([4, 6])`: one that lasts, and that the library writes into")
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
case(SI, "pass by reference") do
    s = Set([4, 6])
    M.set_drop(s, 4)
    works(s, Set([6]), "std::set<int>& the library writes: the caller's Set holds what it left")
end
case(SI, "read in place") do
    s = RB.elements(M.set_make_held(4))
    works((length(s), 6 in s, 5 in s, collect(s)), (4, true, false, Cint[0, 2, 4, 6]), "`RepliBuild.elements(M.set_make_held(4))`")
end

const MM = "std::multimap<std::string, int>"
case(MM, "return by value") do
    works(fn(:mmap_make)(), ["a" => Cint(1), "a" => Cint(2), "b" => Cint(3)], "a Vector of Pairs, in C++'s order")
end
case(MM, "pass by reference") do
    works((M.mmap_count(["k" => 1, "k" => 2], "k"), M.mmap_count(Dict("k" => 1), "k")), (2, 1), "a Vector of Pairs, and a Dict")
end
const MU = "std::multiset<int>"
case(MU, "return by value") do
    works(M.mset_make(), Cint[1, 5, 5], "a Vector, in C++'s order")
end
case(MU, "pass by reference") do
    works(M.mset_count([5, 1, 5], 5), 2, "a Vector{Int}")
end
const US = "std::unordered_set<std::string>"
case(US, "return by value") do
    works(fn(:uset_make)(), Set(["x", "yy"]), "a Set{String}")
end
case(US, "pass by reference") do
    works((M.uset_has(Set(["p", "q"]), "q"), M.uset_has(Set(["p"]), "q")), (1, 0), "a Set{String}")
end
const NM = "std::map<std::string, std::vector<int>>"
case(NM, "return by value") do
    works(fn(:nmap_make)(), Dict("a" => Cint[1, 2], "b" => Cint[]), "a Dict of Vectors")
end
case(NM, "pass by reference") do
    works(M.nmap_total(Dict("a" => [1, 2], "b" => [40])), 43, "a Dict of Vectors")
end
done()
