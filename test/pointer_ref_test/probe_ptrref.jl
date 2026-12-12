# Subprocess probe for test_pointer_references_live.jl: a wrong typing here
# reads an object's bytes as a pointer, so this runs in a child. The include
# is itself a case (the wrapper with a reference to a pointer to a scoped
# nested class did not load). Prints one "PROBE <case>: PASS|FAIL …" line
# each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_ptrref.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 400)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = got == want || push!(p, "$what: got $got, want $want")
refused(f) = try f(); "the call was made" catch e; e isa MethodError ? "" : "threw a $(typeof(e))" end

M = nothing
probe("wrapper_loads") do p
    global M = include(wrapper)
end
M === nothing && (println("PROBE_DONE"); exit(0))

# Storage for a C++ object and its address, held for the length of `f`.
function with_object(f, x)
    r = Ref(x)
    GC.@preserve r f(Base.unsafe_convert(Ptr{typeof(x)}, r))
end

# `Top* const&` and `const Top* const&`: the address of a pointer, on the
# thunk path and on the plain-call path.
probe("reads_through_reference_to_pointer") do p
    with_object(M.Top(Cint(42))) do pt
        check(p, "read_ref", M.pr_read_ref(Ref(pt)), 42)
        check(p, "read_cref", M.pr_read_cref(Ref(pt)), 43)
        check(p, "read_ref_nx", M.pr_read_ref_nx(Ref(pt)), 44)
        # A pointer to the pointer, as a library would return one.
        q = Ref(pt)
        GC.@preserve q begin
            pq = Base.unsafe_convert(Ptr{Ptr{M.Top}}, q)
            check(p, "read_ref(Ptr{Ptr{Top}})", M.pr_read_ref(pq), 42)
            check(p, "read_ref_nx(Ptr{Ptr{Top}})", M.pr_read_ref_nx(pq), 44)
        end
    end
end

# `Top*&`: the callee writes a pointer into the caller's storage.
probe("writes_through_reference_to_pointer") do p
    with_object(M.Top(Cint(7))) do pt
        out = Ref(Ptr{M.Top}(C_NULL))
        M.pr_set_out(out, pt)
        check(p, "set_out", out[], pt)
        out2 = Ref(Ptr{M.Top}(C_NULL))
        M.pr_set_out_nx(out2, pt)
        check(p, "set_out_nx", out2[], pt)
        check(p, "read back", M.pr_read_ref(out), 7)
    end
end

# The object itself where the address of a pointer is wanted: refused before
# any C++ runs. Before 2026-12-12 it was taken and its bytes read as a
# pointer (0 on one run, a crash on another).
probe("object_is_refused") do p
    for (name, f) in (("read_ref", () -> M.pr_read_ref(Ref(M.Top(Cint(42))))),
                      ("read_cref", () -> M.pr_read_cref(Ref(M.Top(Cint(42))))),
                      ("read_ref_nx", () -> M.pr_read_ref_nx(Ref(M.Top(Cint(42))))),
                      ("set_out", () -> M.pr_set_out(Ref(M.Top(Cint(1))), C_NULL)),
                      ("set_out_nx", () -> M.pr_set_out_nx(Ref(M.Top(Cint(1))), C_NULL)),
                      ("read_scoped", () -> M.pr_read_scoped(Ref(M.pr_A_V(Cint(1))))))
        r = refused(f)
        isempty(r) || push!(p, "$name: $r")
    end
end

# `pick(Top*)` and `pick(Top* const&)`: two methods, each its own C++ function.
probe("overload_pointer_and_reference_to_pointer") do p
    check(p, "methods", length(methods(M.pr_pick)), 2)
    with_object(M.Top(Cint(5))) do pt
        check(p, "pick(Top*)", M.pr_pick(pt), 1005)
        check(p, "pick(Top* const&)", M.pr_pick(Ref(pt)), 2005)
    end
end

# `const A::V* const&`, `A::V` named by its scope.
probe("scoped_nested_class") do p
    with_object(M.pr_A_V(Cint(11))) do pv
        check(p, "read_scoped", M.pr_read_scoped(Ref(pv)), 11)
    end
    with_object(M.pr_B_V(2.5)) do pw
        check(p, "read_b", M.pr_read_b(pw), 2.5)
    end
end

# `Pair<const A::V*, const A::V*>::Pair(const T1&, const T2&)`, the forced
# inline constructor: built into Julia storage, then read by C++.
probe("template_constructor_of_pointers") do p
    P = M.Pair_const_pr_A_V_star_const_pr_A_V_star
    ctors = [n for n in names(M; all = true)
             if startswith(String(n), "pr_Pair_") && endswith(String(n), "_Pair")]
    check(p, "one constructor", length(ctors), 1)
    ctor = getfield(M, only(ctors))
    with_object(M.pr_A_V(Cint(3))) do pa
        with_object(M.pr_A_V(Cint(4))) do pb
            buf = Ref(P(Ptr{M.pr_A_V}(C_NULL), Ptr{M.pr_A_V}(C_NULL)))
            GC.@preserve buf ctor(Base.unsafe_convert(Ptr{P}, buf), Ref(pa), Ref(pb))
            check(p, "first", buf[].first, pa)
            check(p, "second", buf[].second, pb)
            check(p, "pair_sum", M.pr_pair_sum(buf), 7)
        end
    end
end

println("PROBE_DONE")
