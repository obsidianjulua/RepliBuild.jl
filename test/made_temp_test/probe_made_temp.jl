# Subprocess probe for test_unemitted_copy_live.jl: passes classes by value
# whose copy constructor the library never emitted, from Julia, as a user
# would. A temporary made by its bytes frees memory twice, so this runs in a
# child. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# The counts are the library's own (`mt::made`, `ended`, `copied`).
#
# Run: julia --project=<RepliBuild> probe_made_temp.jl <wrapper_path> jit
#      julia --project=<RepliBuild> probe_made_temp.jl <replibuild.toml> aot
# With `aot` the child wraps first: compiling the thunks is wrap's last stage.

using RepliBuild

target, mode = ARGS
wrapper = mode == "aot" ? (RepliBuild.build(target); RepliBuild.wrap(target)) : target
const M = include(wrapper)
const JM = RepliBuild.JITManager
const Owned = RepliBuild.CxxObjects.Owned

collect_all() = (GC.gc(true); GC.gc(true); GC.gc(true); nothing)
counts() = (Int(M.mt_made()), Int(M.mt_ended()), Int(M.mt_copied()))
# What changed since `c0`: constructed, destroyed, copied.
delta(c0) = counts() .- c0

function probe(f, name)
    # Objects an earlier case left to the collector are ended before the
    # case takes its baseline.
    collect_all()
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

if mode == "aot"
    probe("thunks_loaded") do p
        unresolved = [sym for (slot, sym) in M._THUNK_SLOTS if slot[] == C_NULL]
        check(p, "thunks library open", M.THUNKS_HANDLE[] != C_NULL, true)
        check(p, "unresolved thunk slots", unresolved, String[])
        check(p, "JIT engines", length(JM.GLOBAL_JIT.engines), 0)
    end
else
    probe("thunks_loaded") do p
        check(p, "JIT engines", length(JM.GLOBAL_JIT.engines), 1)
        for eng in JM.GLOBAL_JIT.engines
            check(p, "engine init error", eng.init_error === nothing ? "none" : sprint(showerror, eng.init_error), "none")
        end
    end
end

# The object a return handed back, passed by value twice: each call gets a
# copy made by the class's own copy constructor (through the build's
# function), which is ended after it; the caller's object is untouched.
probe("an_object_is_copied_for_the_call") do p
    cb = M.mt_make_cb(3)
    check(p, "make_cb returns", cb isa Owned, true)
    c0 = counts()
    check(p, "run_cb, twice", (M.mt_run_cb(cb, 5), M.mt_run_cb(cb, 7)), (15, 21))
    check(p, "made, ended, copied", delta(c0), (2, 2, 2))
    check(p, "the caller's object is whole", RepliBuild.isalive(cb), true)
end

# A string longer than the short buffer: a copy of the bytes would share its
# heap block with the caller's, and both would free it.
probe("a_string_member_is_copied") do p
    s = "a label longer than fifteen bytes"
    l = M.mt_make_label(7, s)
    c0 = counts()
    check(p, "label_sum, twice", (M.mt_label_sum(l), M.mt_label_sum(l)), (7 + length(s) + 7, 7 + length(s) + 7))
    check(p, "made, ended, copied", delta(c0), (2, 2, 2))
end

# The plain value a struct constructor makes (an empty std::function): copied
# the same way.
probe("a_plain_value_is_copied") do p
    c0 = counts()
    check(p, "run_cb(Cb())", M.mt_run_cb(M.Cb(), 4), -1)
    check(p, "made, ended, copied", delta(c0), (1, 1, 1))
end

# The callee keeps what it is given, as tinygltf keeps its callbacks: moved
# out of the temporary, which is then ended.
probe("what_the_callee_keeps_is_a_real_copy") do p
    cb = M.mt_make_cb(6)
    check(p, "keep_cb", M.mt_keep_cb(cb), true)
    cb = nothing
    collect_all()
    check(p, "call_kept", M.mt_call_kept(2), 12)
end

# `move(x)`: the call takes the object itself, and it is spent.
probe("a_moved_object_is_taken") do p
    cb = M.mt_make_cb(2)
    c0 = counts()
    check(p, "run_cb(move(cb))", M.mt_run_cb(RepliBuild.move(cb), 3), 6)
    check(p, "made, ended, copied", delta(c0), (0, 1, 0))
    check(p, "the object is spent", RepliBuild.isalive(cb), false)
end

# Every object made is ended once, the callers' by the collector.
# In a frame of its own, which has returned before the collection: the last
# object a loop made can still be in its frame's registers.
@noinline function churn(n)
    for i in 1:n
        M.mt_run_cb(M.mt_make_cb(i), 1)
        M.mt_label_sum(M.mt_make_label(i, "a label longer than fifteen bytes"))
    end
    return nothing
end
probe("every_object_is_ended_once") do p
    c0 = counts()
    churn(100)
    collect_all()
    (made, ended, copied) = delta(c0)
    check(p, "copies", copied, 200)
    check(p, "made == ended", (made, ended), (made, made))
    check(p, "made", made, 400)
end

println("PROBE_DONE")
