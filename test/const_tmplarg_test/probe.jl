# Subprocess probe for test_const_tmplarg_records_live.jl. Every call here
# crosses a record by value through a thunk, and a wrong class reads the wrong
# registers, so this runs in a child. Prints one "PROBE <case>: PASS|FAIL …"
# line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)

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

const XS = [1.5, 2.5, 3.5, 4.5]

# View<double> : Base<const double> { Ptr<const double> data; long n; }
probe("view_return") do p
    GC.@preserve XS begin
        v = M.ct_make_view(pointer(XS), 4)
        check(p, "data", v.data.p, pointer(XS))          # built by C++, read by Julia
        check(p, "n", v.n, 4)
    end
end
probe("view_by_value") do p
    GC.@preserve XS begin
        v = M.View_double(M.Ptr_const_double(pointer(XS, 2)), 3)   # built by Julia, read by C++
        check(p, "view_size", M.ct_view_size(v), 3)
        check(p, "view_first", M.ct_view_first(v), 2.5)
    end
end
probe("view_in_and_out") do p
    GC.@preserve XS begin
        w = M.ct_view_advance(M.ct_make_view(pointer(XS), 4), 2)
        check(p, "data", w.data.p, pointer(XS, 3))
        check(p, "n", w.n, 2)
        check(p, "view_first", M.ct_view_first(w), 3.5)
    end
end

# Tagged<double> : Head<const double> { double t; }: the base holds the first double
probe("tagged_return") do p
    t = M.ct_make_tagged(5.0, -2.0)
    check(p, "h", t.h, 5.0)
    check(p, "t", t.t, -2.0)
end
probe("tagged_by_value") do p
    check(p, "tagged_diff", M.ct_tagged_diff(M.Tagged_double(9.5, 0.25)), 9.25)
    s = M.ct_tagged_swap(M.Tagged_double(1.25, 7.0))
    check(p, "swapped", (s.h, s.t), (7.0, 1.25))
end

# Mixed { Pair2<const float> f; int k; }: SSE then INTEGER
probe("mixed_return") do p
    m = M.ct_make_mixed(1.5f0, 2.25f0, 4)
    check(p, "f", (m.f.a, m.f.b), (1.5f0, 2.25f0))
    check(p, "k", m.k, 4)
end
probe("mixed_by_value") do p
    m = M.Mixed(M.Pair2_const_float(0.5f0, 8.0f0), Cint(-3))
    check(p, "mixed_sum", M.ct_mixed_sum(m), 5.5)
    b = M.ct_mixed_bump(m, 2)
    check(p, "bumped", (b.f.a, b.f.b, b.k), (2.5f0, 6.0f0, Cint(-6)))
end

println("PROBE_DONE")
