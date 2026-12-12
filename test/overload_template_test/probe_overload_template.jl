# Subprocess probe for test_overload_template_live.jl: calls, through the
# wrapper, every plain function of the fixture whose overload set also holds
# a function template, none of which the library's own source defines. Each
# template, had it been named instead, gives a value told apart here (-1, or
# the argument plus 1000). In a child so a wrong binding cannot take the
# suite down. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_overload_template.jl <wrapper_path>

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

# The forced unit: ot::Meter's inline members.
probe("forced_member") do p
    m = Ref(M.Meter(0.0))
    M.ot_Meter_set(m, 2.5)
    check(p, "Meter.set(2.5); v", m[].v, 2.5)
    check(p, "Meter.get()", M.ot_Meter_get(m), 2.5)
end
probe("forced_const_member") do p
    m = Ref(M.Meter(3.0))
    check(p, "Meter{3}.scaled(2.0) const", M.ot_Meter_scaled(m, 2.0), 6.0)
end
probe("forced_const_twins") do p
    m = Ref(M.Meter(4.0))
    q = M.ot_Meter_at(m, 0)
    check(p, "Meter{4}.at(0)[]", unsafe_load(q), 4.0)
    unsafe_store!(q, 9.0)
    check(p, "after *at(0) = 9: v", m[].v, 9.0)
end
probe("forced_static_member") do p
    check(p, "Meter::twice(21)", M.ot_Meter_twice(21), 42)
end
probe("forced_operator") do p
    a = Ref(M.Meter(1.5))
    b = Ref(M.Meter(2.0))
    M.ot_Meter_operatorplusassign(a, b)
    check(p, "Meter{1.5} += Meter{2}: v", a[].v, 3.5)
end
probe("forced_const_scalar_return") do p
    check(p, "Meter{7.9}.whole()", M.ot_Meter_whole(Ref(M.Meter(7.9))), 7)
end

# [types] instantiate: ot::Box's members and free functions.
probe("instantiate_member") do p
    b = Ref(M.Box(0.0))
    M.ot_Box_put(b, 1.25)
    check(p, "Box.put(1.25); v", b[].v, 1.25)
end
probe("instantiate_const_member") do p
    check(p, "Box{1}.peek(2) const", M.ot_Box_peek(Ref(M.Box(1.0)), 2), 3.0)
end
probe("instantiate_static_member") do p
    check(p, "Box::half(9)", M.ot_Box_half(9), 4)
end
probe("instantiate_operator") do p
    a = Ref(M.Box(5.0))
    M.ot_Box_operatorminusassign(a, Ref(M.Box(1.5)))
    check(p, "Box{5} -= Box{1.5}: v", a[].v, 3.5)
end
probe("instantiate_free_function") do p
    check(p, "triple(1.5)", M.ot_triple(1.5), 4.5)
end
probe("instantiate_free_operator") do p
    b = Ref(M.Box(0.0))
    M.ot_operatorlessless(b, 12)
    check(p, "Box << 12: v", b[].v, 12.0)
end
probe("instantiate_deduced_argument") do p
    check(p, "square(1.5), named as ot::square(double)", M.ot_square_double(1.5), 2.25)
end
println("PROBE_DONE")
