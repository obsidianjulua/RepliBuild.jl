include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const RB = M.RepliBuild                 # what `using RepliBuild` gives a user

const VI = "std::vector<int>"
case(VI, "make") do
    v = M.create_std_vector_int()
    push!(v, 2); push!(v, 5); push!(v, 9)
    works((length(v), v[1], v[3], collect(v)), (3, Cint(2), Cint(9), Cint[2, 5, 9]), "create_std_vector_int(), push!, indexing")
end
case(VI, "takes a Julia Vector") do
    takes(6, "a Vector{Cint}") do
        M.vec_sum_ref(Cint[1, 2, 3])
    end
end
case(VI, "pass by reference") do
    works((M.vec_sum_ref(Cint[2, 5]), M.vec_sum_ref([2, 5]), M.vec_sum_ref(Cint[])), (7, 7, 0),
          "const std::vector<int>&: a Vector{Cint}, a Vector{Int} (converted), an empty one; the elements are copied")
end
case(VI, "pass by reference") do
    v = M.create_std_vector_int(); push!(v, 2); push!(v, 5)
    works(M.vec_sum_ref(v), 7, "const std::vector<int>&, a CppVector")
end
case(VI, "pass by reference") do
    works(M.vec_sum_moved(Cint[2, 5]), 7, "std::vector<int>&&, a Vector{Cint}: the function takes the copy")
end
case(VI, "pass by reference") do
    v = M.create_std_vector_int(); push!(v, 2)
    M.vec_push(v, 40)
    works((length(v), v[2]), (2, Cint(40)), "std::vector<int>& the library grows: a CppVector, or the object a `_held` function returned")
end
case(VI, "pass by reference") do
    v = Cint[2]
    same = v
    M.vec_push(v, 40)
    w = [2, 5]
    M.vec_push(w, 40)
    works((v, same === v, w), (Cint[2, 40], true, [2, 5, 40]),
          "std::vector<int>& the library grows (an out-parameter): the caller's Vector{Cint} is written back after the call; a Vector{Int} too")
end
case(VI, "pass by value") do
    v = M.create_std_vector_int(); push!(v, 2); push!(v, 5)
    works((M.vec_sum_val(v), M.vec_sum_val(v), length(v)), (7, 7, 2), "a CppVector, passed twice")
end
case(VI, "pass by value") do
    v = Cint[2, 5]
    works((M.vec_sum_val(v), M.vec_sum_val(1:4), v), (7, 10, Cint[2, 5]), "a Vector{Cint} and a range; the caller's vector is untouched")
end
case(VI, "return by value") do
    r = M.vec_make(4)
    works((r, typeof(r), M.vec_sum_val(r), M.vec_sum_ref(Ref(r))), (Cint[1, 2, 3, 4], Vector{Cint}, 10, 10),
          "a Vector{Cint}, a copy of the elements; it passes back by value and by reference")
end
case(VI, "return by value") do
    h = M.vec_make_held(4)
    M.vec_push(h, 40)
    works((M.vec_sum_ref(h), M.vec_sum_val(h)), (50, 50), "`vec_make_held`: the C++ object, a $(describe(h)), which an out-parameter writes into")
end
case(VI, "return by reference") do
    r = M.vec_kept()
    works((r, typeof(r)), (Cint[3, 4, 5], Vector{Cint}), "const std::vector<int>&: a Vector{Cint}, a copy; `vec_kept_ptr` is the address")
end
case(VI, "return by reference") do
    p = M.vec_kept_writable()
    M.vec_push(p, 8)
    opaque(M.vec_sum_ref(p), 15, "std::vector<int>&: the address, a $(describe(p)); it passes where the type is taken")
end

case(VI, "make") do
    v = M.std_vector_int([1, 2, 3])
    M.vec_push(v, 4)
    works((M.vec_sum_ref(v), collect(RB.elements(v))), (10, Cint[1, 2, 3, 4]), "`M.std_vector_int([1, 2, 3])`: one that lasts, and that the library writes into")
end
case(VI, "kept by the library, called later") do
    v = M.std_vector_int([1, 2, 3])
    M.vec_keep(v)
    GC.gc()
    GC.@preserve v works(M.vec_kept_sum(), 6, "one a maker made: the library keeps its address")
end
case(VI, "read in place") do
    h = M.vec_make_held(4)
    e = RB.elements(h)
    e[1] = 100
    M.vec_push(h, 5)
    works((length(e), e[5], sum(e), M.vec_sum_ref(h)), (5, Cint(5), 114, 114), "`RepliBuild.elements(M.vec_make_held(4))`: indexed, written, and it follows the vector as it grows")
end
case(VI, "read in place") do
    works(collect(RB.elements(M.vec_kept_writable()))[1], Cint(7), "`RepliBuild.elements` of the address a std::vector<int>& return gives")
end

const VD = "std::vector<double>"
case(VD, "make") do
    v = M.create_std_vector_double(); push!(v, 1.5); push!(v, 2.0)
    works((length(v), v[2], M.vecd_sum(v)), (2, 2.0, 3.5))
end
case(VD, "pass by reference") do
    works((M.vecd_sum([0.5, 1.5]), M.vecd_sum([1, 2])), (2.0, 3.0), "a Vector{Float64}, and a Vector{Int} converted")
end
case(VD, "return by value") do
    works(M.vecd_make(4), [0.5, 0.5, 0.5, 0.5], "a Vector{Float64}")
end

const VP = "std::vector<P2> (a library struct)"
case(VP, "make") do
    v = M.create_std_vector_P2()
    push!(v, M.P2(1, 2)); push!(v, M.P2(10, 20))
    works((length(v), v[2], M.vecp_sum(v)), (2, M.P2(10, 20), 33))
end
case(VP, "pass by reference") do
    works(M.vecp_sum([M.P2(1, 2), M.P2(10, 20)]), 33, "a Vector{P2} of the wrapper's struct")
end
case(VP, "return by value") do
    works(M.vecp_make(3), [M.P2(0, 0), M.P2(1, 2), M.P2(2, 4)], "a Vector{P2}")
end

const VS = "std::vector<std::string>"
case(VS, "make") do
    works(M.vecs_total(["ab", "cde", ""]), 5, "a Vector{String} is the value: no constructor function is needed")
end
case(VS, "pass by reference") do
    works(M.vecs_total(split("one two three")), 11, "any vector of strings")
end
case(VS, "pass by reference") do
    out = ["old"]
    M.vecs_fill(out, 3)
    works(out, ["xy", "xy", "xy"], "std::vector<std::string>& the library fills: the caller's Vector{String}")
end
case(VS, "return by value") do
    works(fn(:vecs_make)(3), ["ab", "ab", "ab"], "a Vector{String}")
end

const VV = "std::vector<std::vector<int>>"
case(VV, "make") do
    works(M.vecv_total([[1, 2], Int[], [3]]), 6, "a Vector of Vectors is the value: no constructor function is needed")
end
case(VV, "pass by reference") do
    out = Vector{Vector{Cint}}()
    M.vecv_fill(out, 3)
    works(out, [Cint[1], Cint[2, 2], Cint[3, 3, 3]], "std::vector<std::vector<int>>& the library fills: the caller's Vector{Vector{Cint}}")
end
case(VV, "return by value") do
    works(M.vecv_make(3), [Cint[1, 2], Cint[1, 2], Cint[1, 2]], "a Vector{Vector{Cint}}")
end

const VB = "std::vector<bool>"
case(VB, "make") do
    nomake(r"vector.*bool", "not in [types] templates")
end
case(VB, "takes a Julia Vector") do
    takes(2, "a Vector{Bool}") do
        M.vecb_count(Bool[true, false, true])
    end
end
case(VB, "return by value") do
    r = M.vecb_make(5)
    opaque(M.vecb_count(Ref(r)), 5, "the C++ object, a $(describe(r)): std::vector<bool> packs its elements into bits and is no array of them")
end
case(VB, "pass by value") do
    r = M.vecb_make(5)
    works((M.vecb_take(r), M.vecb_take(r)), (5, 5), "the object the library returned, passed twice")
end

const VE = "std::vector<Hue> (an enum)"
case(VE, "pass by reference") do
    works((M.vece_sum([M.Green, M.Red]), M.vece_sum([4, 4])), (5, 8), "values of the wrapper's enum, and integers")
end
case(VE, "return by value") do
    works(M.vece_make(), [M.Green, M.Red], "values of the wrapper's enum")
end

const VT = "std::vector<VTok> (a class with a destructor)"
case(VT, "return by value") do
    v = M.vect_make(3)
    works((length(v), [M.VTok_value(t) for t in v]), (3, Cint[1, 2, 3]), "a Vector of objects, each held by Julia")
end
case(VT, "pass by reference") do
    works(M.vect_total([M.ManagedVTok(4), M.ManagedVTok(5)]), 9, "a Vector of objects made with `M.ManagedVTok(4)`")
end
case(VT, "ended by Julia") do
    before = M.vtok_live()
    v = M.vect_make(3)
    made = M.vtok_live() - before
    foreach(RB.release!, v)
    works((made, M.vtok_live() - before), (3, 0), "each element is a copy of its own, ended once")
end
done()
