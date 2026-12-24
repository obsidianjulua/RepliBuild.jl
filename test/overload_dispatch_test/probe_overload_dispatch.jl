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

# Whether calling `f` raised the wrapper's refusal, which names each of `both`.
function refused(p, what, f, both...)
    e = raised(f)
    check(p, "$what raised", e isa ErrorException, true)
    e isa ErrorException && check(p, "$what names both", all(b -> occursin(b, e.msg), both), true)
end

probe("each_container_reaches_its_own") do p
    # C++ calls size_of(const Object&) for a map (202) and size_of(const
    # Array&) for a vector (103): so do a dictionary and a vector, and the C++
    # objects themselves.
    check(p, "size_of(dictionary)", M.od_size_of(M.od_make_object_abi_cxx11()), Int32(202))
    check(p, "size_of(vector)", M.od_size_of(M.od_make_array()), Int32(103))
    check(p, "size_of(the map)", M.od_size_of(M.od_make_object_abi_cxx11_held()), Int32(202))
    check(p, "size_of(the std::vector)", M.od_size_of(M.od_make_array_held()), Int32(103))
    # The constructors from the two containers, alike: kind() says which ran.
    for (what, x, kind) in (("dictionary", M.od_make_object_abi_cxx11(), 2), ("vector", M.od_make_array(), 1))
        h = Libc.malloc(M.struct_size(:Node))
        try
            M.od_Node_Node(h, x)
            check(p, "Node(h, $what).kind()", M.od_Node_kind(h), Int32(kind))
            M.od_Node_destroy_Node(h)
        finally
            Libc.free(h)
        end
        n = M.ManagedNode(x)
        check(p, "ManagedNode($what).kind()", M.od_Node_kind(n), Int32(kind))
        RepliBuild.release!(n)
    end
end

probe("containers_julia_cannot_tell_apart_call_neither") do p
    # An untyped pointer is a value of both overloads: an error naming them,
    # never one of the two (it went to the vector's, a null read as a vector).
    refused(p, "size_of(untyped pointer)", () -> M.od_size_of(C_NULL), "od::size_of(std::map<", "od::size_of(std::vector<")
    h = Libc.malloc(M.struct_size(:Node))
    try
        refused(p, "Node(h, untyped pointer)", () -> M.od_Node_Node(h, C_NULL), "std::map<", "std::vector<")
    finally
        Libc.free(h)
    end
    # A std::vector and a std::deque of one class are one Julia type: nothing
    # tells the two functions apart, so no argument calls either.
    for (what, x) in (("vector", M.od_make_array()), ("the std::vector", M.od_make_array_held()), ("untyped pointer", C_NULL))
        refused(p, "tally($what)", () -> M.od_tally(x), "od::tally(std::vector<", "od::tally(std::deque<")
    end
    check(p, "methods(tally)", length(methods(M.od_tally)), 1)
end

probe("a_name_of_its_own_calls_it") do p
    # [wrap.rename] gave the map's `count_of` a name of its own: each is called.
    check(p, "count_of_object(map)", M.od_count_of_object(M.od_make_object_abi_cxx11()), Int32(402))
    check(p, "count_of(vector)", M.od_count_of(M.od_make_array()), Int32(303))
    check(p, "count_of(untyped pointer to one)", (a = M.od_make_array_held(); GC.@preserve a M.od_count_of(Ptr{Cvoid}(pointer_from_objref(a)))), Int32(303))
end

# A const char* overload and a std::string overload at one position, beside
# an enum overload (od.hpp, section 3). C++: Table("abc") is the
# std::string one only for a std::string argument; from Julia a string goes
# there (which() 3), whole ("a\0b" is 3 characters), and a Cstring or a byte
# vector still reaches the const char* one (which() 2).
function table_which(args...)
    h = Libc.malloc(M.struct_size(:Table))
    try
        M.od_Table_Table(h, args...)
        r = (M.od_Table_which(h), M.od_Table_size(h))
        M.od_Table_destroy_Table(h)
        return r
    finally
        Libc.free(h)
    end
end

probe("string_beside_char_pointer") do p
    check(p, "Table(\"abc\")", table_which("abc"), (Int32(3), Int32(3)))
    check(p, "Table(SubString)", table_which(SubString("xabcx", 2, 4)), (Int32(3), Int32(3)))
    check(p, "Table(\"a\\0b\")", table_which("a\0b"), (Int32(3), Int32(3)))
    s = "abcd"
    check(p, "Table(Cstring)", GC.@preserve(s, table_which(Base.unsafe_convert(Cstring, s))), (Int32(2), Int32(4)))
    bytes = UInt8['x', 'y', 0x00]
    check(p, "Table(bytes)", table_which(bytes), (Int32(2), Int32(2)))
    check(p, "Table(pointer)", GC.@preserve(bytes, table_which(pointer(bytes))), (Int32(2), Int32(2)))
    check(p, "Table(kNamed)", table_which(M.kNamed)[1], Int32(1))
    # made with new: the same overloads
    t = M.ManagedTable("hello")
    check(p, "ManagedTable(\"hello\")", (M.od_Table_which(t), M.od_Table_size(t)), (Int32(3), Int32(5)))
    check(p, "put(t, \"abc\")", M.od_Table_put(t, "abc"), Int32(33))
    check(p, "put(t, Cstring)", GC.@preserve(s, M.od_Table_put(t, Base.unsafe_convert(Cstring, s))), Int32(24))
    check(p, "put(t, kEmpty)", M.od_Table_put(t, M.kEmpty), Int32(10))
    RepliBuild.release!(t)
end

probe("without_an_enum_nothing_changes") do p
    h = Libc.malloc(M.struct_size(:Label))
    try
        M.od_Label_Label(h, "abc")
        check(p, "Label(\"abc\")", M.od_Label_which(h), Int32(3))
        s = "abc"
        GC.@preserve s M.od_Label_Label(h, Base.unsafe_convert(Cstring, s))
        check(p, "Label(Cstring)", M.od_Label_which(h), Int32(2))
    finally
        Libc.free(h)
    end
end

probe("a_kept_string_is_refused_not_ambiguous") do p
    # Keeper::hold keeps what it is given and deletes the overload for a
    # temporary: a Julia string goes to the std::string overload, which
    # refuses it, never to the const char* one.
    h = Libc.malloc(M.struct_size(:Keeper))
    try
        M.od_Keeper_Keeper(h)
        e = raised(() -> M.od_Keeper_hold(h, "abc"))
        check(p, "hold(\"abc\") raised", e isa ArgumentError, true)
        e isa ArgumentError && check(p, "the error names std_string", occursin("std_string", e.msg), true)
        s = M.std_string("abcde")
        check(p, "hold(std_string)", M.od_Keeper_hold(h, s), Int32(3))
        check(p, "held_size", M.od_Keeper_held_size(h), Int32(5))
        c = "xy"
        check(p, "hold(Cstring)", GC.@preserve(c, M.od_Keeper_hold(h, Base.unsafe_convert(Cstring, c))), Int32(2))
        check(p, "hold(kNamed)", M.od_Keeper_hold(h, M.kNamed), Int32(1))
        RepliBuild.release!(s)
    finally
        Libc.free(h)
    end
end

probe("told_apart_by_another_position") do p
    check(p, "pick(\"abc\", 5)", M.od_pick("abc", 5), Int32(205))
    check(p, "pick(\"abc\", 2.5)", M.od_pick("abc", 2.5), Int32(303))
    check(p, "pick(kNamed, 5)", M.od_pick(M.kNamed, 5), Int32(105))
end

println("PROBE_DONE")
