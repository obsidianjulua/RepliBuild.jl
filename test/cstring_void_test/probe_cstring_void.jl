# Subprocess probe for test_cstring_void_live.jl. One "PROBE <case>: PASS|FAIL …"
# line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_cstring_void.jl <wrapper_path>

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

probe("given_back_as_in_c") do p
    before = M.cv_released()
    M.cv_release(M.cv_text_ptr(3))
    check(p, "released", M.cv_released() - before, 1)
end

probe("read_at_every_position") do p
    t = M.cv_text_ptr(3)
    t isa Cstring || push!(p, "cv_text_ptr gave a $(typeof(t))")
    check(p, "const void*", M.cv_first(t), Int('x'))
    check(p, "const char*", M.cv_length(t), 3)
    check(p, "a variadic function", M.cv_sum_Cint(t, 1), Int('x') + 1)
    isdefined(M, :cv_thunked) && check(p, "a thunk", M.cv_thunked(t), Int('x'))
    M.cv_release(t)
end

probe("what_passed_before") do p
    v = UInt8[65, 0]
    fs = isdefined(M, :cv_thunked) ? (M.cv_first, M.cv_thunked) : (M.cv_first,)
    for f in fs
        check(p, "a vector", f(v), 65)
        check(p, "a Ref", f(Ref(0x42)), 66)
        check(p, "a Ptr", GC.@preserve(v, f(pointer(v))), 65)
    end
    # (A Julia string is no `void*`, as before: `codeunits` or a byte vector is.)
    e = try M.cv_first("C") catch err; err end
    e isa MethodError || push!(p, "a String: got $(repr(e)), want a MethodError")
    check(p, "C_NULL", M.cv_first(C_NULL), -1)
end

println("PROBE_DONE")
