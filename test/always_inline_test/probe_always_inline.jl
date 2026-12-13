# Subprocess probe for test_always_inline_ctors_live.jl: builds objects with
# the always_inline constructors through the wrapper and checks each against
# the same object the library builds in C++. In a child so a wrong binding
# cannot take the suite down. Prints one "PROBE <case>: PASS|FAIL …" line
# each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_always_inline.jl <wrapper_path>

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

check(p, what, got, want) = got == want || push!(p, "$what = $(repr(got)), want $(repr(want))")

probe("vector_from_three_floats") do p
    v = Ref(M.V(9f0, 9f0, 9f0))
    M.ai_V_V(v, 1f0, 2f0, 4f0)
    check(p, "V(1, 2, 4)", (v[].x, v[].y, v[].z), (1f0, 2f0, 4f0))
    # The always_inline member, on the object the constructor made.
    check(p, "sum()", M.ai_V_sum(v), 7f0)
end

probe("vector_default") do p
    v = Ref(M.V(9f0, 9f0, 9f0))
    M.ai_V_V(v)
    check(p, "V()", (v[].x, v[].y, v[].z), (0f0, 0f0, 0f0))
end

probe("quaternion_from_axis_and_angle") do p
    axis = Ref(M.V(1f0, 2f0, 3f0))
    q = Ref(M.Q(0f0, 0f0, 0f0, 0f0))
    M.ai_Q_Q(q, axis, 0.5f0)
    # C++: Q(V(1, 2, 3), 0.5) is {0.5, 1, 1.5, 0.5}; the library compares.
    check(p, "Q(axis, 0.5)", (q[].x, q[].y, q[].z, q[].w), (0.5f0, 1f0, 1.5f0, 0.5f0))
    check(p, "same_q", M.ai_same_q(q, 1f0, 2f0, 3f0, 0.5f0), 1)
end

probe("quaternion_from_scalar") do p
    q = Ref(M.Q(0f0, 0f0, 0f0, 0f0))
    M.ai_Q_Q(q, 2f0)
    check(p, "Q(2)", (q[].x, q[].y, q[].z, q[].w), (2f0, 4f0, 6f0, 8f0))
    check(p, "same_q_scaled", M.ai_same_q_scaled(q, 2f0), 1)
end

probe("control_and_member") do p
    w = Ref(M.W(0f0, 0f0))
    M.ai_W_W(w, 1f0, 2f0)
    check(p, "W(1, 2)", (w[].x, w[].y), (1f0, 2f0))
    v = Ref(M.V(0f0, 0f0, 0f0))
    M.ai_V_V(v, 1f0, 1f0, 1f0)
    check(p, "use(v, w)", M.ai_use(v, w), 6f0)
end

probe("by_value_through_the_always_inline_copy") do p
    c = Libc.calloc(1, M.struct_size(:Counted))
    M.ai_Counted_Counted(c, 5)
    v = unsafe_load(Ptr{M.Counted}(c))     # the object, as a Julia value
    (c0, e0) = (M.ai_copies_so_far(), M.ai_ends_so_far())
    # C++: take_counted(c) copies `c` once into its parameter (the
    # always_inline copy counts it), reads 5 + 50, and ends the copy after.
    check(p, "take_counted(c)", M.ai_take_counted(v), 55)
    check(p, "copies per call", M.ai_copies_so_far() - c0, 1)
    check(p, "temporaries ended per call", M.ai_ends_so_far() - e0, 1)
    check(p, "second call", M.ai_take_counted(v), 55)
    check(p, "copies after two calls", M.ai_copies_so_far() - c0, 2)
    check(p, "ended after two calls", M.ai_ends_so_far() - e0, 2)
    M.ai_Counted_destroy_Counted(c)
    check(p, "the original ended once", M.ai_ends_so_far() - e0, 3)
    Libc.free(c)
end

println("PROBE_DONE")
