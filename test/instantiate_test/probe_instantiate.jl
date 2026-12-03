# Subprocess probe for test_instantiate_live.jl: calls, through the wrapper,
# every function the fixture's [types] instantiate names, none of which the
# library's own source defines. In a child so a wrong binding cannot take the
# suite down. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_instantiate.jl <wrapper_path>

wrapper, = ARGS
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
end

check(p, what, got, want) = got == want || push!(p, "$what = $(repr(got)), expected $(repr(want))")

square(x::Cdouble) = x * x

probe("library_function") do p
    check(p, "inst_version()", M.inst_version(), 3)
end
probe("overloaded_template_by_parameters") do p
    check(p, "twice<double>(2.5)", M.inst_twice_double(2.5), 5.0)
    check(p, "twice<int>(1, 2)", M.inst_twice_int(1, 2), 5)
end
probe("template_one_overload") do p
    check(p, "scale<float>(1.5, 4)", M.inst_scale_float(1.5f0, 4), 6.0f0)
    check(p, "zero<double>()", M.inst_zero_double(), 0.0)
end
probe("inline_free_functions") do p
    check(p, "answer()", M.inst_answer(), 42)
    check(p, "bump(41)", M.inst_bump(41), 42)
end
probe("static_member_template") do p
    check(p, "Acc::clamp<int>(9, 0, 5)", M.inst_Acc_clamp_int(9, 0, 5), 5)
end
probe("const_member_by_parameters") do p
    acc = Ref(M.Acc(2.5))
    check(p, "Acc{2.5}.get() const", M.inst_Acc_get(acc), 2.5)
end
probe("member_function_template") do p
    acc = Ref(M.Acc(1.0))
    f = @cfunction(square, Cdouble, (Cdouble,))
    check(p, "Acc{1}.apply(square, 3)", M.inst_Acc_apply_double_mul_double(acc, f, 3.0), 10.0)
end
probe("member_template_of_class_template") do p
    g = Ref(M.Grid_float_4((1.0f0, 2.0f0, 3.0f0, 4.5f0)))
    check(p, "Grid<float,4>{1,2,3,4.5}.sum_as<double>()", M.inst_Grid_float_4_sum_as_double(g), 10.5)
end
println("PROBE_DONE")
