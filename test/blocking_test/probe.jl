# One case of test_blocking_live.jl, in a process of its own with several
# threads: `julia --threads=4 probe.jl <wrapper> <seconds> <case>`. A case that
# has not answered <seconds> after its call began is killed, from outside.
using RepliBuild

const (WRAPPER, LIMIT, CASE) = (ARGS[1], parse(Float64, ARGS[2]), ARGS[3])
const M = include(WRAPPER)

const KEEP = Ref{Any}(nothing)
collects(n::Cint)::Cint = (GC.gc(); n + Cint(1))
function allocates(n::Cint)::Cint                    # enough that one of them collects
    for _ in 1:3000
        KEEP[] = Vector{UInt8}(undef, 100_000)
    end
    return n + Cint(1)
end
const F = CASE == "allocates" ? allocates : collects
F(Cint(0))                                           # compiled before the call
const C_F = CASE == "allocates" ? @cfunction(allocates, Cint, (Cint,)) : @cfunction(collects, Cint, (Cint,))

answered(before) = M.bl_answers() - before
twice() = (GC.gc(); GC.gc())                          # finalizers run here

# An object made in a function of its own, so that nothing holds it after.
@noinline dropped(make) = (make(); nothing)

# 0 while Julia knows this thread is in Julia code, 2 while it takes it to be in C.
gc_state() = (s = ccall(:jl_gc_unsafe_enter, Int8, ()); ccall(:jl_gc_unsafe_leave, Cvoid, (Int8,), s); s)
jumps()::Cvoid = (M.bl_fail("out"); nothing)
jumps_too()::Cvoid = (M.bl_fail_with(1); nothing)
# (Text as an address: converted here it gives the function a GC frame, and jumping
# over one of those ends the process whichever way the call is made.)
const OUT = "out"
jumps_unguarded(why::Ptr{UInt8}) = RepliBuild.BlockingCalls.@gc_safe(ccall((:bl_fail, M.LIBRARY_PATH), Cvoid, (Ptr{UInt8},), why))
jumps_unguarded()::Cvoid = (jumps_unguarded(pointer(OUT)); nothing)
# Back from the jump: lists of new objects, checked, while another thread collects.
function sound()
    stop = Threads.Atomic{Bool}(false)
    t = Threads.@spawn while !stop[]; GC.gc(); sleep(0.001); end
    good = all(1:200) do i
        v = [string(i, "-", j) for j in 1:1000]
        all(j -> v[j] == string(i, "-", j), 1:1000)
    end
    stop[] = true; wait(t); GC.gc()
    return good
end

const CASES = Dict{String,Function}(
    "collects" => () -> M.bl_run(C_F) => 42,
    "allocates" => () -> M.bl_run(C_F) => 42,
    "lock" => () -> begin
        M.bl_lock()
        t = Threads.@spawn begin
            while M.bl_waiting() == 0; Libc.systemsleep(0.01); end   # until the other thread is in bl_lock
            GC.gc()
            M.bl_unlock()
        end
        r = M.bl_lock()                              # waits for that thread
        wait(t); M.bl_unlock()
        r => 1
    end,
    "values" => () -> begin
        s = SubString("xthe rest", 2)
        p = M.bl_scale(M.bl_point((1.0, 2.0, 3.0)), 2.0)
        (M.bl_rest(s, 4), M.bl_rest("héllo", 3), M.bl_rest_ptr("abc", 1) isa Cstring, p.at,
         M.bl_dot([1.0, 2.0], [3.0, 4.0], 2), M.bl_sum_Cint_Cdouble("id", 3, 4.0), M.bl_sum("")) =>
            ("rest", "llo", true, (2.0, 4.0, 6.0), 11.0, 7, 0)
    end,
    "jumped" => () -> begin
        n = M.bl_failures()
        r = M.bl_protected(@cfunction(jumps, Cvoid, ())); s = gc_state()
        q = M.bl_protected(@cfunction(jumps_too, Cvoid, ())); z = gc_state()
        (r, s, q, z, sound(), M.bl_failures() - n) => (7, 0, 7, 0, true, 2)
    end,
    # What the wrapper does not do: the thread is left marked as in C, and a
    # collection on another thread no longer waits for it.
    "unguarded" => () -> (ccall((:bl_protected, M.LIBRARY_PATH), Cint, (Ptr{Cvoid},), @cfunction(jumps_unguarded, Cvoid, ())), gc_state()) => (7, 2),
    "released" => () -> (n = M.bl_answers(); p = M.ManagedPool(i -> F(Cint(i))); RepliBuild.release!(p); answered(n) => 42),
    "collected" => () -> (n = M.bl_answers(); dropped(() -> M.ManagedPool(i -> F(Cint(i)))); twice(); answered(n) => 42),
    "by_value" => () -> (n = M.bl_answers(); h = M.bl_make_held(C_F); RepliBuild.release!(h); answered(n) => 42),
    "by_value_collected" => () -> (n = M.bl_answers(); dropped(() -> M.bl_make_held(C_F)); twice(); answered(n) => 42),
    "shared" => () -> (n = M.bl_answers(); h = M.bl_share_held(C_F); RepliBuild.release!(h); answered(n) => 42),
    "deleter" => () -> (n = M.bl_answers(); g = M.create_gate(C_F); M.delete_gate(g); answered(n) => 42),
    "factory_collected" => () -> (n = M.bl_answers(); dropped(() -> M.Gate(C_F)); twice(); answered(n) => 42),
    "virtual" => () -> (n = M.bl_answers(); r = M.ManagedRunner(M.bl_start_runner(C_F)); RepliBuild.release!(r); answered(n) => 42),
    "virtual_delete" => () -> (n = M.bl_answers(); r = M.bl_start_runner(C_F); M.bl_Runner_delete_Runner(r); answered(n) => 42),
    "thunk" => () -> M.bl_wait_for(C_F) => 42,
    "plain" => () -> M.bl_wait_quietly(C_F) => 42,
    "in_place" => () -> M.bl_wait_name(C_F, "n") => "n42",
)

killer = run(pipeline(`sh -c "sleep $LIMIT; kill -KILL $(getpid())"`; stdout = devnull, stderr = devnull); wait = false)
println("CALLING"); flush(stdout)
(got, want) = CASES[CASE]()
kill(killer)
println("PROBE $CASE: ", isequal(got, want) ? "PASS" : "FAIL got $(repr(got)), not $(repr(want))")
