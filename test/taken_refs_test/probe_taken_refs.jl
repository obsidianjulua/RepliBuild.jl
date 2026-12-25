# Subprocess probe for test_taken_refs_live.jl: calls the wrapper of
# taken_refs_test from Julia, as a user would. An object read at the wrong
# address is a wrong value at best, so this runs in a child. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_taken_refs.jl <wrapper_path>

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
raised(f) = try f(); catch e; e end
# `f()` is `want`; a throw is a mismatch that says what was thrown.
check(p, what, f, want) = (got = raised(f); isequal(got, want) ||
    push!(p, "$what: got $(got isa Exception ? first(sprint(showerror, got), 200) : repr(got)), want $(repr(want))"))
argerr(p, what, f, needles...) = (e = raised(f); (e isa ArgumentError && all(n -> occursin(n, e.msg), needles)) ||
    push!(p, "$what: got $(e isa Exception ? first(sprint(showerror, e), 200) : repr(e)), want an ArgumentError with $(join(needles, ", "))"))
nomethod(p, what, f) = (e = raised(f); (e isa MethodError && !occursin("ambiguous", sprint(showerror, e))) ||
    push!(p, "$what: got $(e isa Exception ? first(sprint(showerror, e), 200) : repr(e)), want a MethodError"))

# ── Smart pointers ───────────────────────────────────────────────────────────

probe("a_smart_pointer_at_a_reference") do p
    s = M.tr_make_box(7)
    for (what, x, want) in (("shared_ptr", s, 7), ("unique_ptr", M.tr_make_unique_box(9), 9), ("Handle", M.tr_make_handle(4), 4))
        check(p, "read($what)", () -> M.tr_read(x), want)
        check(p, "read(Ref($what))", () -> M.tr_read(Ref(x)), want)
        check(p, "bump($what)", () -> M.tr_bump(x), want + 1)
        check(p, "read($what) after", () -> M.tr_read(x), want + 1)
    end
    check(p, "the object itself, not a copy", () -> M.tr_same(s, RepliBuild.pointee(s)), 1)
end
probe("a_plain_call") do p
    s = M.tr_make_box(7)
    check(p, "read_quick", () -> M.tr_read_quick(s), 7)
    check(p, "bump_quick", () -> M.tr_bump_quick(s), 8)
    check(p, "read_quick(Ref)", () -> M.tr_read_quick(Ref(s)), 8)
    check(p, "read_quick(Handle)", () -> M.tr_read_quick(M.tr_make_handle(4)), 4)
    argerr(p, "empty", () -> M.tr_read_quick(M.tr_make_empty()), "points at no object")
    argerr(p, "another class", () -> M.tr_read_quick(M.tr_make_other(1)), "shared_ptr<tr::Other>", "`Box`")
end
probe("a_base_of_the_object") do p
    t = M.tr_make_tile(3)
    check(p, "the base it begins with", () -> M.tr_read_sides(t), 30)
    check(p, "a base elsewhere in it", () -> M.tr_read_name(t), 300)
    check(p, "a plain call", () -> M.tr_read_name_quick(t), 300)
end
probe("another_class_and_none") do p
    argerr(p, "another class", () -> M.tr_read(M.tr_make_other(1)), "shared_ptr<tr::Other>", "`Box`")
    argerr(p, "empty", () -> M.tr_read(M.tr_make_empty()), "points at no object")
    argerr(p, "empty, bump", () -> M.tr_bump(M.tr_make_empty()), "points at no object")
end
probe("what_passed_still_passes") do p
    held = M.tr_box_value(5)
    made = M.ManagedBox(6)
    s = M.tr_make_box(7)
    ptr = RepliBuild.pointee(s)
    GC.@preserve s for f in (M.tr_read, M.tr_read_quick)
        check(p, "$f(held)", () -> f(held), 5)
        check(p, "$f(Ref(held))", () -> f(Ref(held)), 5)
        check(p, "$f(Managed)", () -> f(made), 6)
        check(p, "$f(Ptr{Box})", () -> f(ptr), 7)
        check(p, "$f(Ref(Box))", () -> f(Ref(unsafe_load(ptr))), 7)
        nomethod(p, "$f(Ptr{Cvoid})", () -> f(Ptr{Cvoid}(ptr)))
        nomethod(p, "$f(Box)", () -> f(unsafe_load(ptr)))
        nomethod(p, "$f(Ref(Other))", () -> f(Ref(M.Other(1))))
    end
end
probe("beside_overloads") do p
    s = M.tr_make_box(7); o = M.tr_make_other(8); box = M.ManagedBox(6); other = M.ManagedOther(5)
    a = RepliBuild.pointee(s)
    GC.@preserve s begin
        # The same class at the position of both: the other argument decides.
        check(p, "with(s, 1)", () -> M.tr_with(s, 1), 1008)
        check(p, "with(s, 1.0)", () -> M.tr_with(s, 1.0), 2008)
        check(p, "beside_number(s)", () -> M.tr_beside_number(s), 1007)
        check(p, "beside_number(3)", () -> M.tr_beside_number(3), 2003)
        check(p, "beside_lone(s)", () -> M.tr_beside_lone(s), 1007)
        check(p, "beside_lone(Lone)", () -> M.tr_beside_lone(Ref(M.Lone(2))), 2002)
        # Both classes have a shared_ptr, held as the same bytes: neither takes
        # it, as before, and the address says which.
        nomethod(p, "beside_other(s)", () -> M.tr_beside_other(s))
        check(p, "beside_other(pointee(s))", () -> M.tr_beside_other(a), 1007)
        check(p, "beside_other(ManagedOther)", () -> M.tr_beside_other(other), 2005)
        # The pointer took a smart pointer before: it still does.
        check(p, "beside_pointer(o)", () -> M.tr_beside_pointer(o), 1008)
        argerr(p, "beside_pointer(s)", () -> M.tr_beside_pointer(s), "`Other`")
        check(p, "beside_pointer(ManagedBox)", () -> M.tr_beside_pointer(box), 2006)
        # A reference to the smart pointer itself.
        check(p, "beside_smart(s)", () -> M.tr_beside_smart(s), 1001)
        check(p, "beside_smart(ManagedBox)", () -> M.tr_beside_smart(box), 2006)
        # Beside `Box&&`: every Ref{Box} call goes where it went.
        check(p, "beside_rvalue(a, 1)", () -> M.tr_beside_rvalue(a, 1), 2008)
        check(p, "beside_rvalue(a, C_NULL)", () -> M.tr_beside_rvalue(a, C_NULL), 1007)
        nomethod(p, "beside_rvalue(s, 1)", () -> M.tr_beside_rvalue(s, 1))
        # A member function's object and the static of its name.
        check(p, "Box_get(s)", () -> M.tr_Box_get(s), 7)
        check(p, "Box_get(Ptr{Cvoid})", () -> M.tr_Box_get(Ptr{Cvoid}(a)), 7)
        # (What its reference took before goes to the static, as it did.)
        check(p, "Box_get(ManagedBox)", () -> M.tr_Box_get(box), 5006)
    end
end
probe("the_holder_lives_across_the_call") do p
    for _ in 1:4; GC.gc(true); end
    before = M.tr_live()
    bad = 0
    for i in 1:300
        M.tr_read(M.tr_make_box(i)) == i || (bad += 1)
        M.tr_read_quick(M.tr_make_unique_box(i)) == i || (bad += 1)
        i % 50 == 0 && GC.gc(false)
    end
    bad == 0 || push!(p, "$bad calls read the wrong object")
    for _ in 1:4; GC.gc(true); end
    left = M.tr_live() - before
    left < 10 || push!(p, "Boxes left alive: $left")
end

# ── String streams ───────────────────────────────────────────────────────────

probe("a_lasting_stream_at_its_own_class") do p
    s = M.std_ostringstream()
    check(p, "put", () -> M.tr_put(s, 5), 2)
    check(p, "through the base class", () -> M.tr_base_put(s, 6), 6)
    check(p, "text_of", () -> M.tr_text_of(s), "p5o6")
    check(p, "take!", () -> String(take!(s)), "p5o6")
    check(p, "text_of after", () -> M.tr_text_of(s), "")
    i = M.std_istringstream("10 20 30")
    check(p, "next", () -> (M.tr_next(i), M.tr_next(i)), (10, 20))
    check(p, "all_of", () -> M.tr_all_of(i), "10 20 30")
    e = raised(() -> M.tr_text_of(i))
    e isa Union{MethodError, ArgumentError} || push!(p, "an input stream at an output one: $(repr(e))")
    RepliBuild.release!(s)
    argerr(p, "released", () -> M.tr_text_of(s), "released")
end
probe("a_lasting_stream_at_a_pointer") do p
    s = M.std_ostringstream()
    check(p, "put_to", () -> M.tr_put_to(s, 1), 2)
    check(p, "put_quick, a plain call", () -> M.tr_put_quick(s, 2), 4)
    check(p, "put_base_quick, a plain call", () -> M.tr_put_base_quick(s, 3), 3)
    check(p, "text", () -> M.tr_text_of(s), "t1q2b3")
    i = M.std_istringstream("4 5")
    check(p, "next_of", () -> M.tr_next_of(i), 4)
    argerr(p, "another class at a plain call", () -> M.tr_put_quick(i, 1), "basic_ostringstream")
end
probe("an_io_at_a_string_stream") do p
    io = IOBuffer()
    check(p, "put", () -> M.tr_put(io, 5), 2)
    check(p, "written", () -> String(take!(io)), "p5")
    check(p, "chain returns the IO", () -> M.tr_chain(M.tr_chain(io, 1), 2) === io, true)
    check(p, "chained", () -> String(take!(io)), "1;2;")
    e = raised(() -> M.tr_put_then_throw(io))
    e isa Exception && occursin("after writing", sprint(showerror, e)) || push!(p, "put_then_throw: $(repr(e))")
    check(p, "nothing written", () -> String(take!(io)), "")
    check(p, "an input IO, text, bytes", () -> (M.tr_next(IOBuffer("7 8")), M.tr_next("9"), M.tr_next(UInt8['1', '0'])), (7, 9, 10))
    check(p, "a const input", () -> M.tr_all_of("abc"), "abc")
    # What is written is what a `const std::ostringstream&` reads: none in one made for an IO.
    nomethod(p, "text_of(IO)", () -> M.tr_text_of(io))
end
probe("streams_beside_overloads") do p
    # The base class's overload took an IO and a stream: it still does.
    io = IOBuffer(); s = M.std_ostringstream(); i = M.std_istringstream("3")
    check(p, "out(IO)", () -> (M.tr_out(io), String(take!(io))), (1000, "base"))
    check(p, "out(stream)", () -> (M.tr_out(s), String(take!(s))), (1000, "base"))
    # One reads and one writes: a stream says which, an IO does not.
    check(p, "which(output)", () -> (M.tr_which(s), String(take!(s))), (1000, "out"))
    check(p, "which(input)", () -> M.tr_which(i), 2003)
    nomethod(p, "which(IO)", () -> M.tr_which(io))
    # Beside a `const char*`, which is `::Any`: every call as it was.
    check(p, "load(text)", () -> M.tr_load("abc"), 1003)
end
probe("a_constructor_keeps_it") do p
    s = M.std_ostringstream()
    k = M.ManagedLog(s)
    M.tr_Log_say(k, 1)
    GC.@preserve s check(p, "kept", () -> String(take!(s)), "say 1;")
    argerr(p, "an IO", () -> M.ManagedLog(IOBuffer()), "std_ostringstream()")
end

println("PROBE_DONE")
