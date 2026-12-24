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
done()
