# Subprocess probe for test_override_virtuality_live.jl: builds `ov::Manual`
# in place with its own constructor, calls its overrides directly and through
# `Executor`'s vtable, makes one with `new`, and checks that `ov::Hider`'s
# constructor stays a refusal. In a child so a wrong binding cannot take the
# suite down. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_override.jl <wrapper_path>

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

const N = M.struct_size(:Manual)
const P = Ptr{M.Manual}(Libc.calloc(1, N))

# Set once the constructor ran: an object it did not build has no vtable, and
# the cases after it would end the process instead of failing.
const BUILT = Ref(false)
built(p) = BUILT[] || (push!(p, "no object: the constructor did not run"); false)

probe("concrete_class_built_in_place") do p
    M.ov_Manual_Manual(P)
    m = unsafe_load(P)
    BUILT[] = m._vptr_Executor != C_NULL
    # C++: `Manual m;` has a vtable, flag == false, runs == 0.
    check(p, "vptr set", m._vptr_Executor != C_NULL, true)
    check(p, "flag", m.flag, false)
    check(p, "runs", m.runs, Cint(0))
end

probe("overrides_run") do p
    built(p) || return
    check(p, "stopped()", M.ov_Manual_stopped(P), false)
    check(p, "work()", M.ov_Manual_work(P), 11)
    check(p, "scaled(4)", M.ov_Manual_scaled(P, 4), 12)
end

probe("overrides_through_the_base") do p
    built(p) || return
    # Executor's pure virtuals, called through the object's vtable.
    check(p, "Executor::work()", M.ov_Executor_work(P), 12)
    check(p, "Executor::scaled(5)", M.ov_Executor_scaled(P, 5), 15)
    check(p, "Executor::stopped()", M.ov_Executor_stopped(P), false)
    # The library's own call through the base: work() == 13, scaled(2) == 6.
    check(p, "run(e)", M.ov_run(P), 19)
    M.ov_Manual_stop(P)
    check(p, "stopped() after stop()", M.ov_Executor_stopped(P), true)
    check(p, "work() after stop()", M.ov_Executor_work(P), -1)
    check(p, "runs", unsafe_load(P).runs, Cint(4))
end

probe("made_with_new") do p
    m = M.ManagedManual()
    check(p, "work()", M.ov_Manual_work(m), 11)
    check(p, "run(m)", M.ov_run(m), 18)
    RepliBuild.release!(m)
end

probe("hiding_class_is_not_constructed") do p
    q = Libc.calloc(1, M.struct_size(:Hider))
    threw = try
        M.ov_Hider_Hider(q)
        false
    catch e
        occursin("abstract class", sprint(showerror, e))
    end
    check(p, "Hider() refused", threw, true)
    check(p, "storage untouched", all(iszero, unsafe_wrap(Vector{UInt8}, Ptr{UInt8}(q), M.struct_size(:Hider))), true)
    Libc.free(q)
end

Libc.free(P)
println("PROBE_DONE")
