# Subprocess probe for test_header_order_live.jl. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper_path>
using RepliBuild
const M = include(ARGS[1])

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")

probe("made_with_its_constructor") do p
    before = M.ho_ended_so_far()
    r = M.ManagedRes(7)
    check(p, "get", M.ho_Res_get(r), 7)
    check(p, "an inline member", M.ho_Res_twice(r), 14)
    RepliBuild.release!(r)
    check(p, "ended once", M.ho_ended_so_far() - before, 1)
end
probe("made_with_an_implicit_constructor") do p
    before = M.ho_ended_so_far()
    l = M.ManagedLock()
    check(p, "first", M.ho_Lock_try_lock(l), true)
    check(p, "second", M.ho_Lock_try_lock(l), false)
    RepliBuild.release!(l)
    check(p, "ended once", M.ho_ended_so_far() - before, 1)
end
probe("returned_by_value") do p
    r = M.ManagedRes(21)
    d = M.ho_doubled(r)
    check(p, "get", M.ho_Res_get(d), 42)
    before = M.ho_ended_so_far()
    RepliBuild.release!(d)
    check(p, "ended once", M.ho_ended_so_far() - before, 1)
    check(p, "an Exec", M.ho_Exec_width(M.ho_wider(M.ManagedExec(3))), 4)
end
probe("ended_by_its_own_destructor") do p
    before = M.ho_ended_so_far()
    M.ho_base_error_delete_base_error(M.ho_make_error())
    check(p, "late_error's destructor ran", M.ho_ended_so_far() - before, 1)
end
probe("a_class_of_the_header_left_out") do p
    check(p, "ManagedStray", isdefined(M, :ManagedStray), false)
end
println("PROBE_DONE")
