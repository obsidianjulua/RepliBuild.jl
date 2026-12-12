# Subprocess probe for test_underscore_names_live.jl: C++ functions whose
# names differ only in underscores, each called from Julia through the wrapper
# of underscore_names_test. Prints one "PROBE <case>: PASS|FAIL …" line each,
# then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_underscore_names.jl <wrapper_path>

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

# A constructed `us::Pump` in memory of its own, for the length of `f`.
function with_pump(f)
    p = Ptr{M.Pump}(Libc.malloc(M.struct_size(:Pump)))
    try
        M.us_Pump_Pump(p)
        return f(p)
    finally
        Libc.free(p)
    end
end

probe("member_and_helper") do p
    # C++: p.flush() counts and returns 1000 + flush_(); p.flush_() only works.
    with_pump() do x
        check(p, "flush()", M.us_Pump_flush(x), Int32(1001))
        check(p, "flush_calls() after flush()", M.us_Pump_flush_calls(x), Int32(1))
        check(p, "flush_()", M.us_Pump_flush_(x), Int32(2))
        check(p, "flush_calls() after flush_()", M.us_Pump_flush_calls(x), Int32(1))
    end
end

probe("member_and_helper_overloads") do p
    with_pump() do x
        check(p, "flush(5)", M.us_Pump_flush(x, 5), Int32(2005))
        check(p, "flush_(5)", M.us_Pump_flush_(x, 5), Int32(10))
        check(p, "flush_calls()", M.us_Pump_flush_calls(x), Int32(1))
    end
end

probe("leading_underscores") do p
    check(p, "thread_id()", M.us_thread_id(), Int32(1))
    check(p, "_thread_id()", M.us__thread_id(), Int32(2))
    check(p, "__thread_id()", M.us___thread_id(), Int32(3))
end

probe("c_linkage_pair") do p
    check(p, "c_tick()", M.c_tick(), Int32(100))
    check(p, "c_tick_()", M.c_tick_(), Int32(200))
end

probe("method_proxies") do p
    # Valve is made by a factory: its methods also answer to their short names.
    v = M.Valve(Int32(3))
    check(p, "Valve_vent", M.Valve_vent(v.handle), Int32(13))
    check(p, "Valve_vent_", M.Valve_vent_(v.handle), Int32(23))
    check(p, "vent(v)", M.vent(v), Int32(13))
    check(p, "vent_(v)", M.vent_(v), Int32(23))
    finalize(v)
end

probe("no_sibling_keeps_its_name") do p
    with_pump() do x
        check(p, "drain_() as us_Pump_drain", M.us_Pump_drain(x), Int32(7))
    end
    check(p, "lone_() as us_lone", M.us_lone(), Int32(42))
    check(p, "no us_lone_", isdefined(M, :us_lone_), false)
end

println("PROBE_DONE")
