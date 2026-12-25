include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const P = "std::pair<int, double>"
case(P, "make") do
    p = M.setproperties(M.pair_int_double(); first = 3, second = 2.5)
    works(M.pair_sum(p), 5.5, "`pair_int_double()` zeroed, then setproperties; the positional constructor also wants the padding field")
end
case(P, "takes a Julia Pair or Tuple") do
    takes(5.5, "a Tuple{Cint,Float64}") do
        M.pair_sum((Cint(3), 2.5))
    end
end
case(P, "pass by value") do
    works(M.pair_sum(M.pair_make(3, 2.5)), 5.5)
end
case(P, "pass by reference") do
    works(M.pair_sum_ref(Ref(M.pair_make(3, 2.5))), 5.5)
end
case(P, "return by value") do
    p = M.pair_make(3, 2.5)
    works((p.first, p.second), (Cint(3), 2.5), "fields `first` and `second`")
end

const S = "std::pair<std::string, int>"
case(S, "return by value") do
    p = fn(:pairs_make)(4)
    works((p.first, p.second, M.pairs_len(Ref(p))), ("key", Cint(4), 7), "`second` is a field, and `first` reads as a Julia String from the held object")
end
case(S, "intact after the return") do
    p = fn(:pairs_make)(4)
    intact(M.pairs_intact_self(), M.pairs_intact(Ref(p)), 1)
end

const T = "std::tuple<int, double, char>"
const TT = M.tuple_int_double_char
case(T, "return by value") do
    t = M.tup_make(1, 2.5, 3)
    names = filter(n -> !startswith(string(n), "_pad"), fieldnames(TT))
    works(Tuple(getfield(t, n) for n in names), (UInt8(3), 2.5, Cint(1)),
          "the elements are fields in the order the library stores them (last first): $(join(names, ", "))")
end
case(T, "make") do
    t = M.setproperties(TT(); _M_head_impl = 3, _M_head_impl_1 = 2.5, _M_head_impl_2 = 1)
    works(M.tup_sum(t), 6.5, "zeroed, then setproperties on the library's internal field names")
end
case(T, "takes a Julia Tuple") do
    takes(6.5, "a Tuple{Cint,Float64,Cchar}") do
        M.tup_sum((Cint(1), 2.5, Cchar(3)))
    end
end
case(T, "pass by value") do
    works(M.tup_sum(M.tup_make(1, 2.5, 3)), 6.5)
end
case(T, "pass by reference") do
    works(M.tup_sum_ref(Ref(M.tup_make(1, 2.5, 3))), 6.5)
end
const PV = "std::vector<std::pair<std::string, int>>"
case(PV, "return by value") do
    works(fn(:pairv_make)(), ["a" => Cint(1), "bb" => Cint(2)], "a Vector of Pairs")
end
case(PV, "pass by reference") do
    works(M.pairv_total(["a" => 1, "bcd" => 2]), 7, "a Vector of Pairs")
end
const TV = "std::vector<std::tuple<int, double, std::string>>"
case(TV, "return by value") do
    works(fn(:tupv_make)(), [(Cint(1), 0.5, "one"), (Cint(2), 1.5, "two")], "a Vector of Tuples")
end
case(TV, "pass by reference") do
    works(M.tupv_total([(2, 1.5, "ab"), (1, 0.5, "")]), 5.5, "a Vector of Tuples")
end
done()
