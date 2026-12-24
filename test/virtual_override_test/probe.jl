# Implements the fixture's C++ classes in Julia and lets the library call them
# (test_virtual_overrides_live.jl): one `PROBE <case>: PASS|FAIL …` line each.
using RepliBuild
include(ARGS[1])
const V = Vo
const CO = RepliBuild.CxxOverrides

function probe(f, name)
    r = try
        f()
    catch e
        "threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $(replace(name, r"[^A-Za-z]+" => "_")): ", r === true ? "PASS" : "FAIL $r")
    flush(stdout)
end
same(got, want) = isequal(got, want) ? true : "got $(repr(got)), wanted $(repr(want))"
thrown(f) = try
    f()
    nothing
catch e
    e
end
collected() = (for _ in 1:4 GC.gc() end; CO.CxxFunctions.sweep(); nothing)

# ── the shapes of a call ─────────────────────────────────────────────────────

const got = Any[]
listener(; kw...) = V.ManagedListener(; onValue = v -> push!(got, v), onData = (d, m) -> Int(m), kw...)

probe("abstract listener, called at once") do
    empty!(got)
    l = listener()
    same((V.vo_fire(l, 5), copy(got)), (6, Any[Int32(5)]))
end
probe("by pointer: a typed struct pointer, an enum's integer, a computed result") do
    l = listener(onData = (d, m) -> (x = unsafe_load(d); x.id * 10 + Int(m) + Int(x.weight)))
    same(V.vo_ask(l, 4, 3.0), 45)
end
probe("text in and out") do
    l = listener(onText = s -> uppercase(s) * "é\0!")
    same(V.vo_text(l, "aüc"), "AÜCé\0!")
end
probe("a function not given is the class's own") do
    l = listener()
    same((V.vo_text(l, "x"), V.vo_quiet(l, 9)), ("base:x", 9))
end
probe("do block for the one pure function") do
    j = V.ManagedJob("sum", 4) do i
        i * i
    end
    same((V.vo_run_job(j, 4), V.vo_Job_step(j)), (0 + 1 + 4 + 9 + 4, 4))
end
probe("a default constructor argument, protected virtual functions") do
    j = V.ManagedJob("j"; doStep = i -> 1, finish = s -> -s)
    same((V.vo_run_job(j, 5), V.vo_Job_step(j)), (-5, 3))
end
probe("only some functions of a concrete class") do
    t = V.ManagedTracked(weight = () -> 7)
    same((V.vo_weigh(t), V.vo_scale_int(t, 3), V.vo_peek_both(t)), (700, 6, 12))
end
probe("a concrete class with none is the ordinary object") do
    t = V.ManagedTracked()
    same((t.made, V.vo_weigh(t)), (nothing, 1000))
end
probe("overloads: one Julia function, by its methods") do
    f(v::Int32) = v + 100
    g(v) = v + 1
    a = V.ManagedTracked(scale = f)
    b = V.ManagedTracked(scale = g)
    same((V.vo_scale_int(a, 1), V.vo_scale_double(a, 1.0), V.vo_scale_int(b, 1), V.vo_scale_double(b, 1.0)), (101, 0.5, 2, 2.0))
end
probe("const and not const are both the Julia function") do
    t = V.ManagedTracked(peek = () -> 4)
    same(V.vo_peek_both(t), 44)
end
probe("two bases, each called at its own part") do
    s = V.ManagedStream(read = () -> 6, write = v -> v * 7)
    same((V.vo_copy_one(s), V.vo_Stream_kind(s)), (42, 2))
end
probe("a virtual base, a covariant return") do
    l = V.ManagedLeaf(depth = () -> 9)
    r = V.ManagedRoot(depth = () -> 3)
    direct = V.vo_root_depth(r)
    q = V.ManagedRoot(self = () -> r)
    same((V.vo_root_depth(V.Leaf_as_Root(l)), direct, V.vo_root_depth(q)), (9, 3, 3))
end
probe("a class a factory function makes") do
    g = V.ManagedGadget(spin = v -> 3v)
    same((V.vo_spin_gadget(g, 5), V.vo_spin_gadget(V.ManagedGadget(2), 5)), (15, 7))
end
probe("no virtual destructor: made here, ended here") do
    collected()
    before = CO.RELEASED[]
    p = V.ManagedPlain(value = () -> 70)
    v = V.vo_plain_value(p)
    RepliBuild.release!(p)
    collected()
    adopt = thrown(() -> V.ManagedPlain(Ptr{V.Plain}(16)))
    same((v, CO.RELEASED[] - before, adopt isa ErrorException), (70, 1, true))
end
probe("a virtual function a subclass may not override is left out") do
    p = V.ManagedPartlyFixed(open = () -> 11)
    e = thrown(() -> V.ManagedPartlyFixed(sealed = () -> 1))
    same((V.vo_PartlyFixed_fixed(p), e isa ArgumentError && occursin("no virtual function `sealed`", e.msg)), (5, true))
end

# ── what is refused when the object is made ──────────────────────────────────

probe("a wrong name, a function that cannot take the call, no function") do
    a = thrown(() -> listener(onVlaue = identity))
    b = thrown(() -> listener(onText = () -> ""))
    c = thrown(() -> listener(onText = 3))
    same(map(e -> e isa ArgumentError, (a, b, c)), (true, true, true)) === true || return (a, b, c)
    same((occursin("onValue", a.msg), occursin("(String)", b.msg), occursin("not a function", c.msg)), (true, true, true))
end
probe("constructor arguments C++ does not take leave nothing behind") do
    collected()
    alive = CO.CxxFunctions.alive()
    e = thrown(() -> V.ManagedJob(1, 2, 3; doStep = identity))
    collected()
    same((e isa MethodError, CO.CxxFunctions.alive()), (true, alive))
end

# ── errors ───────────────────────────────────────────────────────────────────

struct Oops <: Exception
    n::Int
end
probe("a Julia error comes back through C++ as itself") do
    l = listener(onValue = v -> throw(Oops(v)))
    e = thrown(() -> V.vo_fire(l, 3))
    same((e, V.vo_swallow(l, 1)), (Oops(3), 1))
end
probe("in a noexcept virtual function it is kept, and the running call throws it") do
    n = Ref(0)
    l = listener(onQuiet = v -> (n[] += 1; throw(Oops(v))))
    e = thrown(() -> V.vo_quiet(l, 8))
    f = thrown(() -> V.vo_quiet(l, 9))
    same((e, f, n[]), (Oops(8), Oops(9), 2))
end
probe("from a noexcept function it is kept") do
    l = listener(onData = (d, m) -> throw(Oops(1)))
    e = thrown(() -> V.vo_ask_noexcept(l, 1))
    ok = listener(onData = (d, m) -> 21)
    same((e, V.vo_ask_noexcept(ok, 1), CO.NO_THROW[]), (Oops(1), 21, 0))
end
probe("on a library thread it is kept") do
    l = listener(onValue = v -> throw(Oops(v)))
    same(thrown(() -> V.vo_fire_on_thread(l, 2)), Oops(2))
end
probe("a pure function not given is a clear error, on any thread") do
    l = V.ManagedListener(onValue = identity)
    e = thrown(() -> V.vo_ask(l, 1, 1.0))
    m = V.ManagedListener()
    f = thrown(() -> V.vo_fire_on_thread(m, 1))
    says(x, name) = x isa ErrorException && occursin("vo::Listener::$name", x.msg) && occursin("pure virtual", x.msg)
    same((says(e, "onData"), says(f, "onValue"), V.vo_swallow(m, 1)), (true, true, 1))
end

# ── threads and lifetime ─────────────────────────────────────────────────────

probe("a library thread, while the Julia thread waits") do
    empty!(got)
    l = listener()
    same((V.vo_fire_on_thread(l, 12), copy(got)), (13, Any[Int32(12)]))
end
probe("a thread that calls while Julia collects") do
    seen = Threads.Atomic{Int}(0)
    l = listener(onValue = v -> (Threads.atomic_add!(seen, length(collect(1:100)) ÷ 100); nothing))
    V.vo_keep(l)
    V.vo_start_worker(2000)
    for _ in 1:20
        GC.gc()
    end
    n = GC.@preserve l V.vo_stop_worker()
    V.vo_keep(C_NULL)
    same((n, seen[]), (2000, 2000))
end
probe("the functions outlive every Julia reference but the object") do
    hits = Ref(0)
    l = let big = fill(1, 1000)
        listener(onValue = v -> (hits[] += sum(big)))
    end
    V.vo_keep(l)
    collected()
    r = GC.@preserve l V.vo_fire_kept(1)
    V.vo_keep(C_NULL)
    same((r, hits[]), (1, 1000))
end
mutable struct Canary end
# In a frame of its own, so nothing of the caller's still names the canary.
@noinline function with_canary(freed)
    c = Canary()
    finalizer(_ -> freed[] += 1, c)
    x = V.ManagedTracked(weight = () -> (c; 5))
    return (x, V.vo_weigh(x))
end
probe("the functions are let go of once, when the object is deleted") do
    freed = Ref(0)
    (x, w) = with_canary(freed)
    collected()
    held = freed[]
    before = (CO.RELEASED[], unsafe_load(V.vo_alive_ptr()))
    RepliBuild.release!(x)
    RepliBuild.release!(x)
    collected()
    after = (CO.RELEASED[], unsafe_load(V.vo_alive_ptr()))
    gone = thrown(() -> V.vo_weigh(x))
    same((w, held, freed[], after .- before, gone isa ArgumentError, RepliBuild.isalive(x)), (500, 0, 1, (1, -1), true, false))
end
probe("Julia's collector deletes the object") do
    before = (CO.RELEASED[], unsafe_load(V.vo_alive_ptr()))
    make() = (V.vo_weigh(V.ManagedTracked(weight = () -> 1)); nothing)
    foreach(_ -> make(), 1:50)
    collected()
    collected()
    after = (CO.RELEASED[], unsafe_load(V.vo_alive_ptr()))
    n = after[1] - before[1]
    # The last ones may still be named by a stack slot.
    n >= 48 && before[2] - after[2] == 0 ? true : "released $n of 50, alive went $(before[2]) to $(after[2])"
end
probe("handed over: the library deletes it, and Julia does not") do
    t = V.ManagedTracked(weight = () -> 6)
    p = RepliBuild.disown!(t)
    V.vo_own(p)
    used = thrown(() -> V.vo_weigh(t))
    t = nothing
    collected()
    before = (CO.RELEASED[], unsafe_load(V.vo_alive_ptr()))
    w = V.vo_weigh(p)
    V.vo_drop_owned()
    collected()
    after = (CO.RELEASED[], unsafe_load(V.vo_alive_ptr()))
    same((w, used isa ArgumentError, after .- before), (600, true, (1, -1)))
end
probe("deleted by the library all the same: Julia sees it and does nothing") do
    t = V.ManagedTracked(weight = () -> 6)
    before = unsafe_load(V.vo_alive_ptr())
    V.vo_own(t)
    V.vo_drop_owned()
    dead = (RepliBuild.isalive(t), thrown(() -> V.vo_weigh(t)) isa ArgumentError)
    RepliBuild.release!(t)
    same((dead, unsafe_load(V.vo_alive_ptr()) - before), ((false, true), -1))
end
probe("nothing waits, nothing is released twice") do
    same((RepliBuild.JITManager.KEPT[], RepliBuild.JITManager.IN_FLIGHT[], CO.CxxFunctions.RELEASED_TWICE[]), (0, 0, 0))
end
println("PROBE_DONE")
