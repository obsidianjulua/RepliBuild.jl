# Subprocess probe for test_smart_upcast_live.jl: gives the smart pointers the library
# returns to the functions that take one to a base, as a user would. A smart pointer's
# bytes read as another's are a wrong object, or a control block counted down twice, so
# this runs in a child. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Every value is what C++ gives for the same calls.
# Run: julia --project=<RepliBuild> probe_upcast.jl <wrapper_path>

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
    flush(stdout)
end
check(p, what, got, want) = got == want || push!(p, "$what: got $got, want $want")
raised(f) = try f(); nothing catch e; e end
argerr(p, what, f, needles...) = (e = raised(f); (e isa ArgumentError && all(n -> occursin(n, e.msg), needles)) ||
                                  push!(p, "$what: got $(e === nothing ? "no error" : sprint(showerror, e)), " *
                                           "want an ArgumentError with $(join(needles, ", "))"))

probe("a_shared_ptr_by_value") do p
    d = M.up_make_derived()
    check(p, "use(d)", M.up_use(d), 207)
    check(p, "use(Ref(d))", M.up_use(Ref(d)), 207)
    check(p, "owners(d): the caller's and the temporary", M.up_owners(d), 2)
    check(p, "...which is gone after each call", M.up_owners(d), 2)
    check(p, "use_const(d)", M.up_use_const(d), 207)
    check(p, "live", M.up_live(), 1)
    RepliBuild.release!(d)
    check(p, "live after release", M.up_live(), 0)
end

probe("a_virtual_base") do p
    check(p, "use(make_virtual())", M.up_use(M.up_make_virtual()), 108)
    check(p, "use_ref(make_virtual())", M.up_use_ref(M.up_make_virtual()), 108)
end

probe("an_empty_one_stays_empty") do p
    check(p, "use(make_empty())", M.up_use(M.up_make_empty()), -1)
    check(p, "use_ref(make_empty())", M.up_use_ref(M.up_make_empty()), -1)
end

probe("by_reference") do p
    d = M.up_make_derived()
    check(p, "use_ref(d)", M.up_use_ref(d), 207)
    check(p, "use_ref(Ref(d))", M.up_use_ref(Ref(d)), 207)
    check(p, "owners_ref(d)", M.up_owners_ref(d), 2)
    check(p, "...after each call", M.up_owners_ref(d), 2)
    check(p, "use_ref_noexcept(d)", M.up_use_ref_noexcept(d), 207)
    check(p, "use_rvalue(d)", M.up_use_rvalue(d), 207)
    check(p, "d is still the caller's", M.up_owners(d), 2)
    RepliBuild.release!(d)
    check(p, "live after release", M.up_live(), 0)
end

# The library gives out no `std::shared_ptr<Seen>` and takes none by value.
probe("a_base_taken_only_by_reference") do p
    d = M.up_make_seen()
    check(p, "see(d)", M.up_see(d), 61)
    check(p, "see(Ref(d))", M.up_see(Ref(d)), 61)
end

probe("the_library_keeps_it") do p
    d = M.up_make_derived()
    M.up_keep(d)
    RepliBuild.release!(d)
    GC.gc()
    check(p, "live", M.up_live(), 1)
    check(p, "kept_id", M.up_kept_id(), 207)
    M.up_drop()
    check(p, "live after drop", M.up_live(), 0)
end

probe("move_gives_it_away") do p
    d = M.up_make_derived()
    check(p, "owners(move(d))", M.up_owners(RepliBuild.move(d)), 1)
    check(p, "spent", RepliBuild.isalive(d), false)
    argerr(p, "use(d) afterwards", () -> M.up_use(d), "moved")
    check(p, "live", M.up_live(), 0)
end

probe("a_call_that_throws_ends_the_temporary") do p
    d = M.up_make_derived()
    e = raised(() -> M.up_throws_after(d))
    check(p, "the error", e !== nothing && occursin("id 207", sprint(showerror, e)), true)
    check(p, "owners afterwards", M.up_owners(d), 2)
    RepliBuild.release!(d)
end

probe("a_unique_ptr_is_taken") do p
    u = M.up_make_unique_derived()
    check(p, "take_unique(u)", M.up_take_unique(u), 207)
    check(p, "spent", RepliBuild.isalive(u), false)
    check(p, "live", M.up_live(), 0)
    # C++ makes a shared_ptr of one too, by taking it.
    u = M.up_make_unique_derived()
    check(p, "owners(unique_ptr)", M.up_owners(u), 1)
    check(p, "spent", RepliBuild.isalive(u), false)
    check(p, "live", M.up_live(), 0)
end

# `std::unique_ptr<Plain>` would delete a PlainDerived as a Plain.
probe("a_base_that_cannot_delete_it") do p
    u = M.up_make_unique_plain()
    argerr(p, "take_plain(u)", () -> M.up_take_plain(u), "PlainDerived", "Plain")
    check(p, "still the caller's", RepliBuild.isalive(u), true)
end

probe("one_inside_a_container") do p
    v = M.up_make_many(3)
    check(p, "use(v[3])", M.up_use(v[3]), 202)
    check(p, "use_ref(v[2])", M.up_use_ref(v[2]), 201)
end

probe("a_constructor_and_a_method") do p
    h = M.ManagedHolder(M.up_make_derived())
    check(p, "id", M.up_Holder_id(h), 207)
    check(p, "set(virtual)", M.up_Holder_set(h, M.up_make_virtual()), 207)
    check(p, "id after", M.up_Holder_id(h), 108)
    GC.gc()
    RepliBuild.release!(h)
    GC.gc()
end

probe("another_class_is_refused") do p
    o = M.up_make_other()
    argerr(p, "use(other)", () -> M.up_use(o), "shared_ptr<up::Other>", "shared_ptr<up::Base>")
    e = raised(() -> M.up_use_ref(o))
    check(p, "use_ref(other) is refused", e isa ArgumentError || e isa MethodError, true)
    check(p, "use_other(o), its own", M.up_use_other(o), 5)
    d = M.up_make_derived()
    e = raised(() -> M.up_use_other(d))
    check(p, "use_other(derived) is refused", e isa ArgumentError || e isa MethodError, true)
    e = raised(() -> M.up_see(o))
    check(p, "see(other) is refused", e isa ArgumentError, true)
    # What worked beside an overload still does, and there the other is no method's.
    check(p, "pick(other)", M.up_pick(o), 1005)
    check(p, "pick(seen)", raised(() -> M.up_pick(M.up_make_seen())) isa Union{MethodError,ArgumentError}, true)
end

println("PROBE_DONE")
