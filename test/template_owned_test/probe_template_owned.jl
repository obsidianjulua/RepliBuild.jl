# Subprocess probe for test_template_instance_ownership_live.jl: calls the
# wrapper of template_owned_test from Julia, as a user would. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE. The counts are the
# library's own (`tow::made`, `tow::ended`): every object C++ constructs is
# destroyed exactly once.
# Run: julia --project=<RepliBuild> probe_template_owned.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)
const Owned = RepliBuild.CxxObjects.Owned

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
check(p, what, got, want) = got == want || push!(p, "$what: got $got, want $want")

# The instance's members, found by what they end in: the module names them
# after the instance's spelling, which is the C++ runtime's.
member(suffix) = getfield(M, only(filter(n -> startswith(String(n), "tow_Named_") && endswith(String(n), suffix),
                                         names(M; all = true))))
const make = member("_make")
const twice = member("_twice")
const size = member("_size")
const S = "a name longer than fifteen bytes, so it is on the heap"

collect_all() = (GC.gc(true); GC.gc(true); GC.gc(true); nothing)

# A [types] templates instance returned by value is held where C++ built it,
# and is the object its members are called on.
probe("returned_by_value_is_held") do p
    r = make(S)
    check(p, "make returns", r isa Owned, true)
    check(p, "size", Int(size(r)), length(S))
    t = twice(r)
    check(p, "twice returns", t isa Owned, true)
    check(p, "size of twice", Int(size(t)), 2 * length(S))
    check(p, "the first is untouched", Int(size(r)), length(S))
end

# Every object a call returns is ended once, by the collector: one
# construction per return (built in the caller's buffer, never copied), and
# as many destructions.
# In a frame of its own, which has returned before the collection: the last
# object a loop made can still be in its frame's registers.
@noinline function churn(n)
    for _ in 1:n
        r = make(S)
        twice(r)
    end
    return nothing
end
probe("every_object_is_ended_once") do p
    collect_all()
    (m0, e0) = (Int(M.tow_made()), Int(M.tow_ended()))
    churn(200)
    collect_all()
    (m1, e1) = (Int(M.tow_made()), Int(M.tow_ended()))
    check(p, "constructed", m1 - m0, 400)
    check(p, "destroyed", e1 - e0, 400)
    check(p, "live", Int(M.tow_live()), m0 - e0)
end

println("PROBE_DONE")
