include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const S = "std::span<const int>"
const CSpan = M.span_const_int_18446744073709551615UL
const MSpan = M.span_int_18446744073709551615UL
const Extent = M._extent_storage_18446744073709551615UL

case(S, "make") do
    v = Cint[1, 2, 3, 4]
    GC.@preserve v works(M.span_sum(CSpan(pointer(v), Extent(length(v)))), 10, "built by hand: pointer(v), and the length inside a second struct; the caller keeps the Vector alive")
end
case(S, "takes a Julia Vector") do
    takes(10, "a Vector{Cint}") do
        M.span_sum(Cint[1, 2, 3, 4])
    end
end
case(S, "pass by value") do
    v = Cint[5, 6]
    GC.@preserve v works(M.span_sum(CSpan(pointer(v), Extent(2))), 11)
end
case(S, "pass by reference") do
    v = Cint[5, 6, 7]
    GC.@preserve v works(M.span_sum_ref(Ref(CSpan(pointer(v), Extent(3)))), 18)
end

const W = "std::span<int>"
case(W, "pass by value") do
    v = Cint[1, 2, 3]
    GC.@preserve v M.span_fill(MSpan(pointer(v), Extent(3)), 9)
    works(v, Cint[9, 9, 9], "the library writes the Julia Vector's memory")
end
case(W, "return by value") do
    works(M.span_global(), Cint[1, 2, 3, 4], "a Vector{Cint}, a copy")
end

const F = "std::span<const int, 3> (fixed extent)"
case(F, "pass by value") do
    e = try M.span_fixed([1, 2]); nothing catch err; err end
    works((M.span_fixed([1, 2, 3]), e isa ArgumentError), (6, true), "a Vector of exactly 3; one of 2 is an ArgumentError")
end
case(S, "pass by reference") do
    works((M.span_sum_ref([5, 6, 7]), M.span_sum(1:4)), (18, 10), "a Vector{Int} and a range, converted for the call")
end
case(W, "takes a Julia Vector") do
    v = Cint[1, 2, 3]
    takes(Cint[9, 9, 9], "a Vector{Cint}, which the library writes where it is") do
        M.span_fill(v, 9); v
    end
end
case(W, "return by value") do
    r = M.span_global_struct()
    works(M.span_sum(CSpan(r._M_ptr, r._M_extent)), 10, "the view itself, under `span_global_struct`: a pointer and a length")
end
case(F, "pass by reference") do
    e = try M.span_fixed_ref([1, 2]); nothing catch err; err end
    works((M.span_fixed_ref([1, 2, 3]), e isa ArgumentError), (123, true), "a Vector of exactly 3; one of 2 is an ArgumentError")
end
done()
