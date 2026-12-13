# Subprocess probe for test_member_receivers_live.jl: member functions of
# different classes renamed to one Julia name per operation, each called from
# Julia through the wrapper of member_receivers_test with each kind of object
# a caller holds. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE. Every class answers in its own range (Alpha v, Beta 100 + v,
# Delta 1000 + v, Held 10000 + v, Gadget 20000 + v), so a value says which
# class's member ran.
# Run: julia --project=<RepliBuild> probe_member_receivers.jl <wrapper_path>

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

# Called from compiled functions, as a caller's code is.
get_of(x) = M.get_value(x)
scaled_of(x, k) = M.scaled_by(x, k)

probe("each_class_its_own_member") do p
    # A `Ref` of each class's struct: what the C++ call on that object gives.
    check(p, "get(Ref(Alpha(1)))", get_of(Ref(M.Alpha(Int32(1)))), Int32(1))
    check(p, "get(Ref(Beta(1)))", get_of(Ref(M.Beta(Int32(1)))), Int32(101))
    check(p, "methods(get_value)", length(methods(M.get_value)), 5)
end

probe("a_typed_pointer") do p
    # Pointers the library hands out, typed by the wrapper.
    pa = M.mr_alpha_at(0)
    pb = M.mr_beta_at(1)
    check(p, "typeof(mr_alpha_at(0))", typeof(pa), Ptr{M.Alpha})
    check(p, "get(alpha_at(0))", get_of(pa), Int32(7))
    check(p, "get(beta_at(1))", get_of(pb), Int32(108))
end

probe("a_derived_object") do p
    # Gamma begins with an Alpha and has no `get`: Alpha's member runs on it.
    check(p, "get(gamma_at(0))", get_of(M.mr_gamma_at(0)), Int32(5))
    check(p, "scaled(Ref(Gamma), 3)", scaled_of(Ref(M.Gamma(Int32(4), Int32(9))), 3), Int32(12))
end

probe("a_derived_member") do p
    # Delta has a `get` of its own, which C++ calls on a Delta.
    check(p, "get(Ref(Delta(2)))", get_of(Ref(M.Delta(Int32(2)))), Int32(1002))
    # ...and Alpha's `scaled`, which it inherits
    check(p, "scaled(Ref(Delta(2)), 5)", scaled_of(Ref(M.Delta(Int32(2))), 5), Int32(10))
end

@noinline function held_calls(p)
    h = M.mr_make_held(4)
    check(p, "typeof(make_held(4))", h isa RepliBuild.CxxObjects.Owned, true)
    check(p, "get(make_held(4))", get_of(h), Int32(10004))
    check(p, "scaled(make_held(4), 2)", scaled_of(h, 2), Int32(10008))
    return nothing
end

probe("managed_and_held") do p
    before = M.mr_live_held()
    let m = M.ManagedHeld(3)
        check(p, "get(ManagedHeld(3))", get_of(m), Int32(10003))
        check(p, "scaled(ManagedHeld(3), 2)", scaled_of(m, 2), Int32(10006))
        RepliBuild.release!(m)
    end
    held_calls(p)
    # The held object is ended by its finalizer.
    for _ in 1:20
        M.mr_live_held() == before && break
        GC.gc(true); yield()
    end
    check(p, "every Held ended", M.mr_live_held(), before)
end

probe("a_factory_object") do p
    # A factory class's object, and its method proxy, which hands the
    # renamed member the object itself.
    g = M.Gadget(Int32(6))
    check(p, "typeof(Gadget(6))", typeof(g), M.Gadget)
    check(p, "get(Gadget(6))", get_of(g), Int32(20006))
    check(p, "get proxy", M.get(g), Int32(20006))
end

probe("a_thunk_with_an_argument") do p
    check(p, "scaled(Ref(Alpha(2)), 3)", scaled_of(Ref(M.Alpha(Int32(2))), 3), Int32(6))
    check(p, "scaled(Ref(Beta(2)), 3)", scaled_of(Ref(M.Beta(Int32(2))), 3), Int32(106))
    check(p, "scaled(alpha_at(1), 2)", scaled_of(M.mr_alpha_at(1), 2), Int32(16))
end

probe("a_class_returned_by_value") do p
    a = M.twice(Ref(M.Alpha(Int32(5))))
    b = M.twice(Ref(M.Beta(Int32(5))))
    check(p, "twice(Alpha(5))", (typeof(a), a.v), (M.Alpha, Int32(10)))
    check(p, "twice(Beta(5))", (typeof(b), b.v), (M.Beta, Int32(10)))
end

probe("an_untyped_handle_is_refused") do p
    # An untyped pointer is no class's object: no member takes it.
    raw = Ptr{Cvoid}(M.mr_alpha_at(0))
    threw = try
        get_of(raw); false
    catch e
        e isa MethodError
    end
    check(p, "get(Ptr{Cvoid}) is a MethodError", threw, true)
end

println("PROBE_DONE")
