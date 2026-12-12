# Subprocess probe for test_overload_dispatch_live.jl: overloads of one name
# called from Julia through the wrapper of overload_dispatch_test, each
# checked against the number the C++ function C++ would call returns. Prints
# one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_overload_dispatch.jl <wrapper_path>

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
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
# What a call raised, or `nothing`.
raised(f) = try f(); nothing catch e; e end

# Every case is called from a compiled function. C++ (`od::Matcher m("b@c")`):
# m.match("ab@cd") is 101 (found at 1), m.match("ab@cd", 2) is 99 (not after
# 2), Matcher::match("ab@cd", "ab@cd") is 201 and match("label", "x") is 200.

probe("untyped_handle_reaches_the_member") do p
    # An object made in memory Julia allocated, as the manual's placement
    # constructor examples make one: a `Ptr{Cvoid}`.
    h = Libc.malloc(M.struct_size(:Matcher))
    try
        M.od_Matcher_Matcher(h, "b@c")
        check(p, "match(h, s)", M.od_Matcher_match(h, "ab@cd"), Int32(101))
        check(p, "match(h, s, 0)", M.od_Matcher_match(h, "ab@cd", 0), Int32(101))
        check(p, "match(h, s, 2)", M.od_Matcher_match(h, "ab@cd", 2), Int32(99))
        # The static overload compares its two strings: given the object it
        # read the object's first member ("label") as `subject`.
        check(p, "match(h, \"label\") is not the static", M.od_Matcher_match(h, "label"), Int32(99))
        M.od_Matcher_destroy_Matcher(h)
    finally
        Libc.free(h)
    end
end

probe("typed_pointer_reaches_the_member") do p
    m = M.od_make_matcher("b@c")
    try
        check(p, "typeof(m)", typeof(m), Ptr{M.Matcher})
        check(p, "match(m, s)", M.od_Matcher_match(m, "ab@cd"), Int32(101))
        check(p, "match(m, s, 2)", M.od_Matcher_match(m, "ab@cd", 2), Int32(99))
    finally
        M.od_free_matcher(m)
    end
end

probe("held_object_reaches_the_member") do p
    # The library's deleter (`free_matcher`) owns what `make_matcher` made.
    m = M.ManagedMatcher(M.od_make_matcher("b@c"))
    check(p, "typeof(m)", typeof(m), M.ManagedMatcher)
    check(p, "match(m, s)", M.od_Matcher_match(m, "ab@cd"), Int32(101))
    check(p, "match(m, s, 0)", M.od_Matcher_match(m, "ab@cd", 0), Int32(101))
    RepliBuild.release!(m)
end

probe("julia_string_reaches_the_static") do p
    check(p, "match(s, s)", M.od_Matcher_match("ab@cd", "ab@cd"), Int32(201))
    check(p, "match(s, t)", M.od_Matcher_match("label", "x"), Int32(200))
    check(p, "match(s, s, 0)", M.od_Matcher_match("ab@cd", "ab@cd", 0), Int32(201))
end

probe("containers_julia_cannot_tell_apart_call_neither") do p
    obj = M.od_make_object_abi_cxx11()
    arr = M.od_make_array()
    # C++ calls size_of(const Object&) for the map (202) and size_of(const
    # Array&) for the vector (103). Julia's argument is the same kind of
    # object for both, so the call is an error naming them, never the other.
    for (what, x) in (("map", obj), ("vector", arr), ("untyped pointer", Ptr{Cvoid}(0)))
        e = raised(() -> M.od_size_of(x))
        check(p, "size_of($what) raised", e isa ErrorException, true)
        e isa ErrorException && check(p, "size_of($what) names both",
                                      occursin("od::size_of(std::map<", e.msg) && occursin("od::size_of(std::vector<", e.msg), true)
    end
    check(p, "methods(size_of)", length(methods(M.od_size_of)), 1)
    # The constructors from the two containers, alike.
    h = Libc.malloc(M.struct_size(:Node))
    try
        check(p, "Node(h, map) raised", raised(() -> M.od_Node_Node(h, obj)) isa ErrorException, true)
    finally
        Libc.free(h)
    end
end

probe("a_name_of_its_own_calls_it") do p
    # [wrap.rename] gave the map's `count_of` a name of its own: each is called.
    check(p, "count_of_object(map)", M.od_count_of_object(M.od_make_object_abi_cxx11()), Int32(402))
    check(p, "count_of(vector)", M.od_count_of(M.od_make_array()), Int32(303))
end

println("PROBE_DONE")
