# Subprocess probe for test_smart_pointee_live.jl: calls the wrapper of
# smart_pointee_test from Julia, as a user would. A smart pointer's own bytes
# read as the object it points at are a wrong value at best and a crash at
# worst, so this runs in a child. Prints one "PROBE <case>: PASS|FAIL …" line
# each, then PROBE_DONE. Every value it wants is what C++ gives for the same
# calls (`s->get()`, `read_box(s.get())`, …).
# Run: julia --project=<RepliBuild> probe_pointee.jl <wrapper_path>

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
raised(f) = try f(); nothing catch e; e end
# An `ArgumentError` whose message has every one of `needles`.
argerr(p, what, f, needles...) = (e = raised(f); (e isa ArgumentError && all(n -> occursin(n, e.msg), needles)) ||
                                  push!(p, "$what: got $(e === nothing ? "no error" : sprint(showerror, e)), " *
                                           "want an ArgumentError with $(join(needles, ", "))"))

# ── What is right today stays right ──────────────────────────────────────────

# A Box returned by value is held as a Box: it is the object, at its own type,
# at a reference to it and at the base it begins with.
probe("a_held_object_at_its_own_type") do p
    b = M.sp_make_box_value(5)
    check(p, "held as", typeof(b), Owned{M.Box})
    check(p, "Box::get", M.sp_Box_get(b), 5)
    check(p, "read_box(Box*)", M.sp_read_box(b), 5)
    check(p, "read_box_ref(Box&)", M.sp_read_box_ref(b), 5)
    check(p, "read_base(Base*)", M.sp_read_base(b), 50)
    check(p, "Base::base_tag", M.sp_Base_base_tag(b), 50)
    check(p, "Box::get_quick, a plain call", M.sp_Box_get_quick(b), 5)
end

# The smart pointer itself, where C++ takes a reference to one.
probe("the_smart_pointer_by_reference") do p
    s = M.sp_make_shared_box(7)
    check(p, "use_count", M.sp_use_count(s), 1)
    check(p, "use_count of Ref(s)", M.sp_use_count(Ref(s)), 1)
end

# An object made with `new` and a typed pointer pass as they did.
probe("a_managed_object_and_a_typed_pointer") do p
    m = M.ManagedBox(4)
    check(p, "Box::get of a ManagedBox", M.sp_Box_get(m), 4)
    check(p, "read_box of a ManagedBox", M.sp_read_box(m), 4)
    check(p, "Box::get of its Ptr{Box}", M.sp_Box_get(m.handle), 4)
end

# ── A smart pointer passes as the object it points at ────────────────────────

# As `s->get()`, `read_box(s.get())` and `read_base(s.get())` do in C++: the
# object, through either smart pointer, at its own type and at the base it
# begins with, through a thunk and through a plain call.
probe("a_smart_pointer_is_the_object_it_points_at") do p
    s = M.sp_make_shared_box(7)
    u = M.sp_make_unique_box(9)
    check(p, "Box::get(shared_ptr)", M.sp_Box_get(s), 7)
    check(p, "read_box(shared_ptr)", M.sp_read_box(s), 7)
    check(p, "read_base(shared_ptr)", M.sp_read_base(s), 70)
    check(p, "Base::base_tag(shared_ptr)", M.sp_Base_base_tag(s), 70)
    check(p, "Box::get_quick(shared_ptr), a plain call", M.sp_Box_get_quick(s), 7)
    check(p, "Box::get(unique_ptr)", M.sp_Box_get(u), 9)
    check(p, "read_box(unique_ptr)", M.sp_read_box(u), 9)
    check(p, "Box::get_quick(unique_ptr)", M.sp_Box_get_quick(u), 9)
    # A change made through it is the object's: a copy of the shared_ptr sees it.
    s2 = copy(s)
    check(p, "Box::add(shared_ptr)", M.sp_Box_add(s, 3), 10)
    check(p, "Box::get(its copy)", M.sp_Box_get(s2), 10)
    check(p, "use_count", M.sp_use_count(s), 2)
    # `Ref(x)`, as a held object is passed by reference, passes it too.
    check(p, "Box::get(Ref(shared_ptr))", M.sp_Box_get(Ref(s)), 10)
end

# `RepliBuild.pointee(x)`: the object's address, typed as the wrapper's struct,
# which passes where a `Ptr` does (a strictly typed `Box&` included).
probe("pointee_is_the_objects_address") do p
    s = M.sp_make_shared_box(7)
    a = RepliBuild.pointee(s)
    check(p, "type", typeof(a), Ptr{M.Box})
    check(p, "the same each time", RepliBuild.pointee(s) == a && a != C_NULL, true)
    check(p, "the same through Ref", RepliBuild.pointee(Ref(s)), a)
    GC.@preserve s begin
        check(p, "Box::get(pointee)", M.sp_Box_get(a), 7)
        check(p, "read_box_ref(pointee)", M.sp_read_box_ref(a), 7)
        check(p, "the struct read there", unsafe_load(a).v, 7)
    end
    u = M.sp_make_unique_box(9)
    GC.@preserve u check(p, "read_box_ref(pointee(unique_ptr))", M.sp_read_box_ref(RepliBuild.pointee(u)), 9)
    # A Box held as a Box is no smart pointer.
    argerr(p, "pointee(Box)", () -> RepliBuild.pointee(M.sp_make_box_value(5)), "no smart pointer")
end

# Where C++ takes another class, a held smart pointer is refused, naming the
# smart pointer, the class it was given for, and what it points at. A base
# that is not at the start of the object (`Second`) is another class too.
probe("another_class_is_refused") do p
    s = M.sp_make_shared_box(7)
    argerr(p, "Second::second_value(shared_ptr)", () -> M.sp_Second_second_value(s),
           "`shared_ptr<sp::Box>`", "`Second`", "`sp::Box`", "RepliBuild.pointee")
    argerr(p, "read_other(shared_ptr)", () -> M.sp_read_other(s), "`shared_ptr<sp::Box>`", "`Other`")
    argerr(p, "Other::get(shared_ptr)", () -> M.sp_Other_get(s), "`shared_ptr<sp::Box>`", "`Other`")
    # The second base, through the pointee and the wrapper's own upcast, as C++ does it.
    GC.@preserve s check(p, "Second::second_value(Box_as_Second(pointee))",
                         M.sp_Second_second_value(M.Box_as_Second(RepliBuild.pointee(s))), 700)
end

# One that points at nothing is refused, and nothing is called on null.
probe("an_empty_one_is_refused") do p
    e = M.sp_make_empty_box()
    argerr(p, "Box::get(empty)", () -> M.sp_Box_get(e), "points at no object")
    argerr(p, "read_box(empty)", () -> M.sp_read_box(e), "points at no object")
    argerr(p, "Box::get_quick(empty)", () -> M.sp_Box_get_quick(e), "points at no object")
    argerr(p, "pointee(empty)", () -> RepliBuild.pointee(e), "points at no object")
    check(p, "the smart pointer itself still passes", M.sp_use_count(e), 0)
end

# The holder lives across the call: a smart pointer nothing else holds is
# not collected while C++ runs on the object it owns, and is ended after.
probe("the_holder_lives_across_the_call") do p
    for _ in 1:4; GC.gc(true); end
    before = M.sp_live_boxes()
    bad = 0
    for i in 1:300
        M.sp_read_box(M.sp_make_shared_box(i)) == i || (bad += 1)
        M.sp_Box_get(M.sp_make_unique_box(i)) == i || (bad += 1)
        i % 50 == 0 && GC.gc(false)
    end
    check(p, "calls that read the wrong object", bad, 0)
    for _ in 1:4; GC.gc(true); end
    # Each was ended once collected: a leak per call would leave 600. The
    # last few may still be on the stack when the collector runs.
    left = M.sp_live_boxes() - before
    0 <= left < 10 || push!(p, "Boxes left alive: $left")
end

println("PROBE_DONE")
