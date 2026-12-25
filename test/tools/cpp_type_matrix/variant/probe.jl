include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const V = "std::variant<int, double>"
case(V, "make") do
    nomake(r"variant", "`M.variant_int_double()` is an empty struct")
end
case(V, "return by value") do
    r = M.var_make(0)
    "ERROR the call was made and answered a $(describe(r))"
end
case(V, "pass by value") do
    r = M.var_index(M.variant_int_double())
    "ERROR the call was made with an empty struct and answered $(repr(r))"
end
case(V, "pass by reference") do
    works((M.var_value(3), M.var_value(2.5)), (3.0, 2.5), "an Int and a Float64")
end

const S = "std::variant<int, std::string>"
case(S, "return by value") do
    works((fn(:vars_make)(0), fn(:vars_make)(1)), (Cint(7), "text"), "the value it holds")
end
case(S, "pass by reference") do
    works((M.vars_index(7), M.vars_index("text")), (0, 1), "an Int and a String")
end
case(S, "pass by reference") do
    r = Ref{Union{Cint, String}}(Cint(3))
    M.vars_swap(r); a = r[]
    M.vars_swap(r)
    works((a, r[]), ("was a number", Cint(-1)), "std::variant<int, std::string>& the library writes: a Ref{Union{Cint,String}}")
end
case(S, "pass by value") do
    works((M.vars_take(7), M.vars_take("text")), (7, 4), "an Int and a String")
end
case(S, "make (one that lasts)") do
    nomake(r"variant", "a Julia value goes in for the length of a call, and only the library's `vars_make_held` gives an object to keep")
end
done()
