include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const RB = M.RepliBuild                 # what `using RepliBuild` gives a user

const DQ = "std::deque<int>"
case(DQ, "make") do
    d = M.std_deque_int([1, 2, 3])
    M.dq_front(d, 10)
    works(M.dq_sum(d), 16, "`M.std_deque_int([1, 2, 3])`: one that lasts, and that the library writes into")
end
case(DQ, "return by value") do
    works(M.dq_make(5), Int32[0, 1, 2, 3, 4], "a Vector")
end
case(DQ, "pass by reference") do
    works((M.dq_sum([1, 2, 3]), M.dq_sum(1:4)), (6, 10), "a Vector{Int}, and a range")
end

case(DQ, "pass by value") do
    works(M.dq_sum_val([1, 2, 3]), 6, "a Vector{Int}")
end
case(DQ, "pass by reference") do
    v = [2, 3]
    M.dq_front(v, 1)
    works(v, [1, 2, 3], "std::deque<int>& the library writes: the caller's Vector holds what it left")
end
case(DQ, "kept by the library, called later") do
    d = M.std_deque_int([1, 2, 3])
    M.dq_keep(d)
    GC.gc()
    GC.@preserve d works(M.dq_kept_sum(), 6, "one a maker made: the library keeps its address")
end
case(DQ, "read in place") do
    s = RB.elements(M.dq_make_held(4))
    works((length(s), sum(s), collect(s)), (4, 6, Cint[0, 1, 2, 3]), "`RepliBuild.elements(M.dq_make_held(4))`")
end

const LI = "std::list<int>"
case(LI, "make") do
    works(M.list_sum(M.std_list_int([4, 5])), 9, "`M.std_list_int([4, 5])`")
end
case(LI, "intact after the return") do
    # A list's end marker is inside the list object. The library walks size()
    # nodes from begin() and says whether it arrived at end().
    held = first(getfield(M, n) for n in names(M; all = true) if occursin(r"^list_make\w*_held$", String(n)))
    intact(M.list_intact_self(), M.list_intact(held(4)), 1)
end
case(LI, "return by value") do
    works(fn(:list_make)(4), Int32[0, 1, 2, 3], "a Vector")
end
case(LI, "pass by reference") do
    works(M.list_sum([4, 5]), 9, "a Vector{Int}")
end

const LS = "std::list<std::string>"
case(LS, "return by value") do
    works(fn(:lists_make)(), ["one", "two"], "a Vector{String}")
end
case(LS, "pass by reference") do
    works(M.lists_total(["ab", "cde"]), 5, "a Vector{String}")
end
const FL = "std::forward_list<int>"
case(FL, "return by value") do
    works(M.fl_make(3), Cint[1, 2, 3], "a Vector")
end
case(FL, "pass by reference") do
    works(M.fl_sum([4, 5]), 9, "a Vector{Int}")
end
const SK = "std::stack<int>"
case(SK, "make") do
    nomake(r"stack", "the manual lists std::stack among what is not converted")
end
case(SK, "return by value") do
    s = M.stk_make(3)
    opaque(M.stk_top(s), 2, "the C++ object, a $(describe(s)); its elements are read only through the library")
end
case(SK, "pass by reference") do
    works(M.stk_top(M.stk_make(5)), 4, "the object the library returned")
end
const RG = "a sequence class of the library's own (Ring)"
case(RG, "make") do
    works(M.ring_sum(M.make_Ring(1:3)), 6, "`M.make_Ring(1:3)`")
end
case(RG, "return by value") do
    works(M.ring_make(3), Cint[0, 10, 20], "a Vector")
end
case(RG, "pass by reference") do
    works(M.ring_sum([4, 5]), 9, "a Vector{Int}")
end

const BS = "std::bitset<8>"
case(BS, "make") do
    works(M.bits_count(M.bitset_8UL(0xff)), 8, "the struct's one field, a word")
end
case(BS, "pass by value") do
    works(M.bits_count(M.bitset_8UL(0b1011)), 3)
end
case(BS, "return by value") do
    works(M.bits_make(0b1011)._M_w, 0b1011, "read from the field `_M_w`")
end
done()
