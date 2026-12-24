include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const DQ = "std::deque<int>"
case(DQ, "make") do
    nomake(r"deque", "not in [types] templates, and a deque gets no constructor there either")
end
case(DQ, "return by value") do
    works(M.dq_make(5), Int32[0, 1, 2, 3, 4], "a Vector")
end
case(DQ, "pass by reference") do
    works((M.dq_sum([1, 2, 3]), M.dq_sum(1:4)), (6, 10), "a Vector{Int}, and a range")
end

const LI = "std::list<int>"
case(LI, "make") do
    nomake(r"list", "not in [types] templates, and a list gets no constructor there either")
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
