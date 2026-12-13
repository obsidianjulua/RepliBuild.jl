# Subprocess probe for test_tn_names_live.jl: calls, through the wrapper and
# under their demangled names, the template instances whose symbols carry
# clang's `Tn`. In a child so a wrong binding cannot take the suite down.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_tn.jl <wrapper_path>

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

probe("library_function") do p
    check(p, "version()", M.tnt_version(), 7)
end
probe("member_template_of_class_template") do p
    b = Ref(M.Box_double(3.25))
    check(p, "Box<double>::twice<double, 0>()", M.tnt_Box_double_twice_double_0(b), 6.5)
    check(p, "Box<double>::scaled<double, 0>(4)", M.tnt_Box_double_scaled_double_0(b, 4.0), 13.0)
    check(p, "box_read", M.tnt_box_read(b), 3.25)
end
probe("free_function_template") do p
    check(p, "half_of<double, 0>(9)", M.tnt_half_of_double_0(9.0), 4.5)
end
probe("free_function_template_cxx17") do p
    check(p, "doubled<int, 0>(21)", M.tnt_doubled_int_0(21), 42)
end
println("PROBE_DONE")
