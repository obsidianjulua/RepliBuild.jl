# Subprocess probe for test_instantiate_live.jl: calls the functions of
# inst/stdlib.hpp a recipe names in namespace std, through the wrapper.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_stdlib.jl <wrapper_path>

using RepliBuild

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

# `std::make_shared<inst::Widget, int>(int&&)`: the owner it returns is held
# where C++ built it, and the library takes it by value.
probe("make_shared_owner_passed_by_value") do p
    isdefined(M, :std_make_shared_inst_Widget_int) || return push!(p, "no std_make_shared_inst_Widget_int")
    w = M.std_make_shared_inst_Widget_int(Ref{Cint}(7))
    check(p, "widget_value(make_shared<Widget>(7))", M.inst_widget_value(w), 7)
    check(p, "again (the owner is still held)", M.inst_widget_value(w), 7)
    w2 = M.std_make_shared_inst_Widget_int(Ref{Cint}(-3))
    check(p, "widget_value(make_shared<Widget>(-3))", M.inst_widget_value(w2), -3)
    RepliBuild.release!(w2)
end

# Members of the library's own `std::numeric_limits<inst::Q>`.
probe("numeric_limits_specialization_members") do p
    isdefined(M, :std_numeric_limits_inst_Q_max) || return push!(p, "no std_numeric_limits_inst_Q_max")
    check(p, "numeric_limits<Q>::max().v", M.std_numeric_limits_inst_Q_max().v, Cint(42))
    check(p, "numeric_limits<Q>::lowest().v", M.std_numeric_limits_inst_Q_lowest().v, Cint(-42))
end

println("PROBE_DONE")
