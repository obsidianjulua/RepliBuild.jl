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

# ── A smart pointer is not the object it points at ───────────────────────────

probe("a_smart_pointer_is_no_box") do p
    s = M.sp_make_shared_box(7)
    u = M.sp_make_unique_box(9)
    argerr(p, "Box::get(shared_ptr)", () -> M.sp_Box_get(s), "`shared_ptr<sp::Box>`", "`Box`")
    argerr(p, "read_box(shared_ptr)", () -> M.sp_read_box(s), "`shared_ptr<sp::Box>`", "`Box`")
    argerr(p, "Box::add(shared_ptr)", () -> M.sp_Box_add(s, 1), "`shared_ptr<sp::Box>`")
    argerr(p, "Box::get(unique_ptr)", () -> M.sp_Box_get(u), "`unique_ptr<sp::Box", "`Box`")
    argerr(p, "read_other(shared_ptr)", () -> M.sp_read_other(s), "`shared_ptr<sp::Box>`", "`Other`")
    argerr(p, "Other::get(shared_ptr)", () -> M.sp_Other_get(s), "`shared_ptr<sp::Box>`", "`Other`")
    # A plain call has no conversion for it: refused before C++ runs.
    e = raised(() -> M.sp_Box_get_quick(s))
    (e isa MethodError || e isa ArgumentError) || push!(p, "Box::get_quick(shared_ptr): got $(e === nothing ? "a call" : e)")
    check(p, "the objects are untouched", (M.sp_use_count(s), M.sp_live_boxes() >= 2), (1, true))
end

println("PROBE_DONE")
