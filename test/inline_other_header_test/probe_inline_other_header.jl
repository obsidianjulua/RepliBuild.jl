# Subprocess probe for test_inline_other_header_live.jl: calls the members the
# build defined from a header other than their class's, and holds and ends
# what the library returns by value, against the library's own counters and
# its own C++ answers. In a child so a wrong binding or a wrong ending cannot
# take the suite down. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_inline_other_header.jl <wrapper_path>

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
collect_all() = (for _ in 1:4; GC.gc(true); end; nothing)

# The members widget_impl.h defines, bound and right: C++'s own answer for
# make(v).get() against the same through the wrapper.
probe("members_from_the_other_header") do p
    for f in (:ih_Widget_get, :ih_Widget_set, :ih_Widget_shared_with, :ih_Widget_destroy_Widget,
              :ih_Knob_turn, :ih_Knob_position)
        check(p, "$f is bound", isdefined(M, f), true)
    end
    for v in (0, 5, -7, 41)
        check(p, "make($v).get()", M.ih_Widget_get(M.ih_make(v)), M.ih_cxx_make_get(v))
    end
    w = M.ManagedWidget(3)
    check(p, "get of a new Widget", M.ih_Widget_get(w), 3)
    M.ih_Widget_set(w, 9)
    check(p, "get after set", M.ih_Widget_get(w), 9)
    c = M.ManagedWidget(w)                       # the copy constructor: shares the int
    check(p, "a copy shares its value", M.ih_Widget_shared_with(c, w), true)
    check(p, "a new one does not", M.ih_Widget_shared_with(M.ManagedWidget(9), w), false)
    RepliBuild.release!(c)
    RepliBuild.release!(w)
end
collect_all()

# A header that is written to follow its class's (inl_knob.h): its members
# are defined by the build too, and agree with the library's own use of them.
probe("members_from_a_header_that_follows") do p
    k = Ref(M.Knob())
    M.ih_Knob_Knob(k, 4)
    check(p, "turn", M.ih_Knob_turn(k, 3), M.ih_knob_turned(4, 3))
    check(p, "position", M.ih_Knob_position(k), 7)
end

# What make() returns is held where C++ built it and ended once: as many
# Widgets end as are made, over many calls.
probe("returned_objects_are_ended") do p
    collect_all()
    (m0, e0) = (M.ih_made(), M.ih_ended())
    n = 500
    for i in 1:n
        w = M.ih_make(i)
        w isa Owned{M.Widget} || (push!(p, "make returned a $(typeof(w))"); break)
    end
    collect_all()
    (m1, e1) = (M.ih_made(), M.ih_ended())
    check(p, "Widgets made by the loop", m1 - m0 >= n, true)
    check(p, "Widgets ended, against made", e1 - e0, m1 - m0)
end

# A class whose members no unit of the library defines, and the two whose
# definition headers the unit left out: unbound, and the functions of the
# library around them still right.
probe("unreachable_members_unbound") do p
    for f in (:ih_Gadget_value, :ih_Dial_read, :ih_Lamp_glow)
        check(p, "$f is not bound", isdefined(M, f), false)
    end
    check(p, "dial_read", M.ih_dial_read(2), 6)
    check(p, "lamp_glow", M.ih_lamp_glow(3), 6)
end

println("PROBE_DONE")
