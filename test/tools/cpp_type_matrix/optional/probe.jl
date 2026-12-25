include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const O = "std::optional<int>"
case(O, "make") do
    works(M.opt_or(M.optional_int(), 9), 9, "an empty one: `M.optional_int()`, all zero")
end
case(O, "a Julia value") do
    works((M.opt_or(5, 9), M.opt_or(nothing, 9), M.opt_or_ref(5, 9), M.opt_or_ref(nothing, 9)), (5, 9, 5, 9), "a number, or `nothing`")
end
case(O, "pass by value") do
    works((M.opt_or(M.opt_make(5, true), 9), M.opt_or(M.opt_make(5, false), 9)), (5, 9))
end
case(O, "pass by reference") do
    works((M.opt_or_ref(Ref(M.opt_make(5, true)), 9), M.opt_or_ref(Ref(M.opt_make(5, false)), 9)), (5, 9))
end
case(O, "return by value") do
    works((M.opt_make(5, true), M.opt_make(5, false)), (Cint(5), nothing), "a number, or `nothing`")
end

const D = "std::optional<double>"
case(D, "return by value") do
    works((M.optd_make(2.5, true), M.optd_make(2.5, false)), (2.5, nothing))
end

const S = "std::optional<std::string>"
case(S, "return by value") do
    works((fn(:opts_make)(true), fn(:opts_make)(false)), ("text", nothing), "a String, or `nothing`")
end
case(S, "pass by reference") do
    works((M.opts_len("four"), M.opts_len(nothing)), (4, -1), "a String, or `nothing`")
end
case(S, "intact after the return") do
    held = first(getfield(M, n) for n in names(M; all = true) if occursin(r"^opts_make\w*_held$", String(n)))
    intact(M.opts_intact_self(), M.opts_intact(held(true)), 1)
end
case(S, "pass by reference") do
    r = Ref{Union{Nothing, String}}(nothing)
    M.opts_toggle(r); a = r[]
    M.opts_toggle(r)
    works((a, r[]), ("filled", nothing), "std::optional<std::string>& the library writes: a Ref{Union{Nothing,String}}")
end
case(S, "make (one that lasts)") do
    nomake(r"optional", "a Julia value goes in for the length of a call, and only the library's `opts_make_held` gives an object to keep")
end

const OV = "std::optional<std::vector<int>>"
case(OV, "return by value") do
    works((M.optv_make(2), M.optv_make(-1)), (Cint[3, 3], nothing), "a Vector{Cint}, or `nothing`")
end
case(OV, "pass by reference") do
    works((M.optv_len([1, 2, 3]), M.optv_len(nothing)), (3, -1), "a Vector, or `nothing`")
end
done()
