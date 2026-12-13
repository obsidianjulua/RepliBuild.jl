# Subprocess probe for test_void_typedef_live.jl: functions whose return type
# is a typedef of `void`, called from Julia through the wrapper of
# void_typedef_test. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_void.jl <wrapper_path>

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
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")

# A store through an int*: the function returns nothing and the int changed.
function stores(p, f, x, want)
    r = Ref(Cint(0))
    check(p, "return", f(r, x), nothing)
    check(p, "stored", r[], Cint(want))
end

probe(p -> stores(p, M.vt_store_plain, 5, 5), "a_typedef_of_void")
probe(p -> stores(p, M.vt_store_tt, 5, 6), "a_typedef_of_a_typedef")
probe(p -> stores(p, M.vt_store_cq, 5, 7), "a_const_qualified_typedef")
probe(p -> stores(p, M.vt_store_cv, 5, 8), "a_typedef_of_const_void")
probe(p -> stores(p, M.vt_store_alias, 5, 9), "an_alias_template")
probe(p -> stores(p, M.vt_store_voidt, 5, 10), "std_void_t")
probe(p -> stores(p, M.vt_store_int, 41, 41), "enable_if_on_a_template")

function with_box(f)
    b = M.vt_box_new()
    try
        return f(b)
    finally
        M.vt_box_delete(b)
    end
end
probe("enable_if_on_a_member") do p
    with_box() do b
        check(p, "return", M.vt_Box_set(b, 12), nothing)
        check(p, "value", M.vt_box_value(b), Cint(12))
    end
end
probe("a_typedef_on_a_member") do p
    with_box() do b
        M.vt_Box_set(b, 1)
        check(p, "return", M.vt_Box_add(b, 2), nothing)
        check(p, "value", M.vt_box_value(b), Cint(3))
    end
end
probe("a_pointer_to_a_typedef_of_void") do p
    r = Ref(Cint(7))
    GC.@preserve r begin
        a = Base.unsafe_convert(Ptr{Cint}, r)
        check(p, "is_set", M.vt_is_set(a), Cint(1))
        check(p, "pass_through", M.vt_pass_through(a), Ptr{Cvoid}(a))
    end
end
probe(p -> check(p, "twice", M.vt_twice_int(21), Cint(42)), "the_control")

println("PROBE_DONE")
