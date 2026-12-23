# Subprocess probe for test_init_list_live.jl: a Julia vector or tuple where
# C++ takes a list of initial values, called from Julia through the wrapper of
# init_list_test. A list made wrong is a read through a bad pointer, so this
# runs in a child. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_lists.jl <wrapper_path> [jit|aot]

using RepliBuild

wrapper = ARGS[1]
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"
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
raised(f) = try f(); nothing catch e; e end
# A function whose signature names std::string has libstdc++'s ABI tag.
lib(name) = getfield(M, isdefined(M, Symbol("il_", name)) ? Symbol("il_", name) : Symbol("il_", name, "_abi_cxx11"))
record() = M.il_record()
# What a call returned, and what the function wrote down that it received.
seen(name, args...) = (r = lib(name)(args...); (Int(r), record()))

if mode == "aot"
    probe("aot_thunks_resolved") do p
        slots = M._THUNK_SLOTS
        unresolved = [sym for (slot, sym) in slots if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("take_ints", s[2]), slots) || push!(p, "no slot for take_ints")
    end
end

const Pt = M.Pt

# Calls made from compiled functions, not only at top level: a pointer taken
# from something no longer rooted is right at top level and garbage here.
function compiled_rounds(n)
    total = 0
    for i in 1:n
        total += M.il_take_ints((i, i + 1, i + 2)) + M.il_take_doubles([1.0, i])
        total += M.il_take_strings_ref(["text $i, longer than a short string's own buffer", "b"])
    end
    return total
end

probe("plain_by_value") do p
    check(p, "a Vector{Cint}", seen("take_ints", Cint[3, 1, 2]), (3, "ints 3 1 2"))
    check(p, "a tuple", seen("take_ints", (3, 1, 2)), (3, "ints 3 1 2"))
    check(p, "a Vector{Int}", seen("take_ints", [7, -8]), (2, "ints 7 -8"))
    check(p, "a range", seen("take_ints", 1:4), (4, "ints 1 2 3 4"))
    check(p, "a view", seen("take_ints", view([9, 1, 2, 9], 2:3)), (2, "ints 1 2"))
    check(p, "mixed integers", seen("take_ints", (0x01, Int8(-2), big(3))), (3, "ints 1 -2 3"))
    check(p, "empty vector", seen("take_ints", Int[]), (0, "ints"))
    check(p, "empty tuple", seen("take_ints", ()), (0, "ints"))
    check(p, "doubles", seen("take_doubles", [1.5, 2, -0.25]), (3, "doubles 1.5 2 -0.25"))
    check(p, "bools", seen("take_flags", (true, false, true)), (3, "flags 1 0 1"))
    check(p, "bytes", seen("take_bytes", (1, 255)), (2, "bytes 1 255"))
    check(p, "enumerators", seen("take_colors", [M.Green, M.Blue]), (2, "colors 5 -2"))
    check(p, "integers for enumerators", seen("take_colors", (0, M.Green)), (2, "colors 0 5"))
    check(p, "structs", seen("take_points", [Pt(1, 1.5), Pt(2, -2.5)]), (2, "points 1:1.5 2:-2.5"))
    r = Ref(Pt(4, 0.5))
    GC.@preserve r check(p, "pointers", seen("take_pointers", (Base.unsafe_convert(Ptr{Pt}, r), C_NULL)), (2, "pointers 4:0.5 null"))
    check(p, "noexcept", seen("quiet", (5, 6)), (2, "quiet 5 6"))
    check(p, "an element that does not fit", raised(() -> M.il_take_ints([1, 2^40])) isa InexactError, true)
    check(p, "a fraction", raised(() -> M.il_take_ints((1, 1.5))) isa InexactError, true)
    big_list = collect(1:100_000)
    check(p, "large", Int(M.il_take_ints(big_list)), 100_000)
    check(p, "from a compiled function", compiled_rounds(2000), 2000 * 7)
end

probe("plain_by_reference") do p
    check(p, "const&, a vector", seen("take_ints_ref", [3, 1]), (2, "ints& 3 1"))
    check(p, "const&, a tuple", seen("take_ints_ref", (3, 1)), (2, "ints& 3 1"))
    check(p, "const&, empty", seen("take_ints_ref", ()), (0, "ints&"))
    check(p, "&&", seen("take_ints_rvalue", (4, 5, 6)), (3, "ints&& 4 5 6"))
    check(p, "structs", seen("take_points_ref", (Pt(1, 2.0),)), (1, "points& 1:2"))
    check(p, "two lists in one call", seen("two_lists", (1, 2), 7, [0.5]), (3, "first 1 2 7 second 0.5"))
end

probe("the_count_first") do p
    # A list whose words are the other way round from the standard library's.
    check(p, "by value", seen("take_reversed", (3, -1, 2)), (3, "reversed 3 -1 2"))
    check(p, "by const&", seen("take_reversed_ref", [4, 5]), (2, "reversed& 4 5"))
    check(p, "empty", seen("take_reversed", ()), (0, "reversed"))
end

probe("the_struct_still_passes") do p
    # What each position took before: the wrapper's struct filled in by hand,
    # a Ref of it, a typed pointer.
    v = Cint[10, 20]
    GC.@preserve v begin
        s = M.initializer_list_int(pointer(v), length(v))
        check(p, "by value", seen("take_ints", s), (2, "ints 10 20"))
        check(p, "by reference", seen("take_ints_ref", Ref(s)), (2, "ints& 10 20"))
        r = Ref(s)
        GC.@preserve r check(p, "by pointer", seen("take_ints_ref", Base.unsafe_convert(Ptr{M.initializer_list_int}, r)), (2, "ints& 10 20"))
    end
end

probe("strings") do p
    long = "a name that is longer than a short string's own buffer"
    want = "[5|alpha] [0|] [$(length(long))|$long]"
    check(p, "a vector", seen("take_strings", ["alpha", "", long]), (3, "strings " * want))
    check(p, "a tuple, by const&", seen("take_strings_ref", ("alpha", "", long)), (3, "strings& " * want))
    check(p, "a SubString", seen("take_strings", (SubString("xabcx", 2, 4),)), (1, "strings [3|abc]"))
    check(p, "a NUL inside", seen("take_strings", ["a\0b"]), (1, "strings [3|a]"))
    check(p, "empty", seen("take_strings", String[]), (0, "strings"))
    # An allocator that counts: every string is ended once.
    before = M.il_live_text()
    check(p, "its own allocator", seen("take_texts", [long, "b", long]), (3, "texts [$(length(long))|$long] [1|b] [$(length(long))|$long]"))
    check(p, "ended after the call", M.il_live_text(), before)
    e = raised(() -> M.il_take_texts(Any[long, long, 3]))
    check(p, "an element that is no string", e isa ArgumentError && occursin("strings", e.msg), true)
    check(p, "the ones already built are ended", M.il_live_text(), before)
    check(p, "a call that throws", raised(() -> M.il_throw_texts((long, long))) !== nothing, true)
    check(p, "it ran", record(), "texts [$(length(long))|$long] [$(length(long))|$long]")
    check(p, "ended after a throw", M.il_live_text(), before)
end

probe("shared_pointers") do p
    alive = M.il_live_boxes()
    (a, b) = (M.il_make_box(11), M.il_make_box(22))
    count(x) = Int(M.il_use_count(x))
    check(p, "before", (count(a), count(b)), (1, 1))
    # Each element is a copy: one more owner while the function runs.
    check(p, "by value", seen("take_boxes", [a, b]), (2, "boxes 11#2 22#2"))
    check(p, "after", (count(a), count(b)), (1, 1))
    check(p, "by const&, one twice", seen("take_boxes_ref", (a, b, a)), (3, "boxes& 11#3 22#2 11#3"))
    check(p, "after", (count(a), count(b)), (1, 1))
    check(p, "empty", seen("take_boxes", ()), (0, "boxes"))
    check(p, "a call that throws", raised(() -> M.il_throw_boxes([a, b])) !== nothing, true)
    check(p, "it ran", record(), "boxes 11#2 22#2")
    check(p, "after a throw", (count(a), count(b)), (1, 1))
    # Something that is no std::shared_ptr<Box> halfway: nothing ran.
    lib("take_ints")((9,))
    check(p, "a wrong element", raised(() -> M.il_take_boxes(Any[a, b, 3])) isa MethodError, true)
    check(p, "a null pointer", raised(() -> M.il_take_boxes(Any[a, C_NULL])) isa ArgumentError, true)
    check(p, "nothing ran", record(), "ints 9")
    check(p, "the copies made are ended", (count(a), count(b)), (1, 1))
    # `move`: the call takes the object.
    c = M.il_make_box(33)
    check(p, "moved", seen("take_boxes", (a, RepliBuild.move(c)))[1], 2)
    check(p, "spent", RepliBuild.CxxObjects.isalive(c), false)
    check(p, "and its box is gone", M.il_live_boxes() - alive, 2)
    RepliBuild.release!(a); RepliBuild.release!(b)
    check(p, "released", M.il_live_boxes(), alive)
    check(p, "a released one", raised(() -> M.il_take_boxes([a])) isa ArgumentError, true)
end

probe("a_class_with_a_copy_constructor") do p
    alive = M.il_live_tags()
    (a, b) = (M.il_make_tag(1), M.il_make_tag(2))
    # `Tag` knows where it is: a copy of its bytes would print a `?`.
    check(p, "copies, built in place", seen("take_tags", [a, b, a]), (3, "tags 1 2 1"))
    check(p, "ended", M.il_live_tags() - alive, 2)
    # Its copy constructor throws for this one, after another was copied.
    bad = M.il_make_tag(-1)
    held = M.il_live_tags()
    e = raised(() -> M.il_take_tags((a, bad)))
    check(p, "a copy that throws", e isa ErrorException && occursin("copying", e.msg), true)
    check(p, "the one before it is ended", M.il_live_tags(), held)
    foreach(RepliBuild.release!, (a, b, bad))
    check(p, "released", M.il_live_tags(), alive)
end

probe("a_class_only_lists_hold") do p
    # Nothing returns or takes a `Part` by value: the build asked how one is
    # copied because a list holds it. `new` made these.
    (a, b, bad) = (M.ManagedPart(1), M.ManagedPart(2), M.ManagedPart(-1))
    counts() = (M.il_parts_built(), M.il_parts_ended())
    since(c) = Int.(counts() .- c)
    c = counts()
    check(p, "three copies", seen("take_parts", [a, b, a]), (3, "parts 1 2 1"))
    check(p, "built and ended", since(c), (3, 3))
    c = counts()
    check(p, "by const&, a tuple", seen("take_parts_ref", (b, a)), (2, "parts& 2 1"))
    check(p, "built and ended", since(c), (2, 2))
    c = counts()
    check(p, "a call that throws", raised(() -> M.il_throw_parts((a, b))) !== nothing, true)
    check(p, "it ran, and the copies are ended", (record(), since(c)), ("parts 1 2", (2, 2)))
    c = counts()
    check(p, "a copy that throws", raised(() -> M.il_take_parts([a, b, bad])) isa ErrorException, true)
    check(p, "the two before it are ended", since(c), (2, 2))
    # In a list of lists: the first row and a half were built.
    c = counts()
    check(p, "nested", seen("take_nested_parts", ([a, b], (), (b,))), (3, "parts (1 2) () (2)"))
    check(p, "built and ended", since(c), (3, 3))
    c = counts()
    check(p, "nested, a throw", raised(() -> M.il_throw_nested_parts([[a], [b, a]])) !== nothing, true)
    check(p, "it ran, and the copies are ended", (record(), since(c)), ("parts (1) (2 1)", (3, 3)))
    c = counts()
    check(p, "nested, halfway", raised(() -> M.il_take_nested_parts([[a, b], [a, bad]])) isa ErrorException, true)
    check(p, "what was built is ended", since(c), (3, 3))
    foreach(RepliBuild.release!, (a, b, bad))
    # A template's instance that owns memory.
    alive = M.il_live_slabs()
    (s, t) = (M.ManagedSlab_unsigned_int(7), M.ManagedSlab_unsigned_int(8))
    check(p, "slabs", seen("take_slabs", (s, t)), (2, "slabs 7 8"))
    check(p, "their copies ended", M.il_live_slabs() - alive, 2)
    foreach(RepliBuild.release!, (s, t))
    check(p, "released", M.il_live_slabs(), alive)
end

probe("lists_of_lists") do p
    want = (3, "nested (1 2 3) () (4)")
    check(p, "vectors, ragged", seen("take_nested", [[1, 2, 3], Int[], [4]]), want)
    check(p, "tuples", seen("take_nested", ((1, 2, 3), (), (4,))), want)
    check(p, "a mix", seen("take_nested", (Cint[1, 2, 3], (), 4:4)), want)
    check(p, "by const&", seen("take_nested_ref", [(1, 2), (3, 4)]), (2, "nested& (1 2) (3 4)"))
    check(p, "empty", seen("take_nested", ()), (0, "nested"))
    check(p, "three deep", seen("take_deep", [[[1, 2], [3]], [], [[], (4,)]]), (3, "deep ((1 2) (3)) () (() (4))"))
    check(p, "complex", seen("take_complex", [1.5 + 2im, 3, -1im]), (3, "complex 1.5+2i 3+0i 0+-1i"))
    check(p, "nested complex", seen("take_nested_complex", ((1 + 0.5im,), (2im, 3))), (2, "complex (1+0.5i) (0+2i 3+0i)"))
    check(p, "does not fit", raised(() -> M.il_take_nested([[1], [2^40]])) isa InexactError, true)
    check(p, "not a list", raised(() -> M.il_take_nested([1, 2])) isa ArgumentError, true)
    big_list = [collect(1:i % 7) for i in 1:5000]
    check(p, "many", Int(M.il_take_nested(big_list)), 5000)
    long = "a name that is longer than a short string's own buffer"
    before = M.il_live_text()
    check(p, "strings", seen("take_nested_texts", [["a", long], [long]]), (2, "texts ([1|a] [$(length(long))|$long]) ([$(length(long))|$long])"))
    check(p, "ended", M.il_live_text(), before)
    check(p, "halfway", raised(() -> M.il_take_nested_texts(Any[[long, long], Any[long, 3]])) isa ArgumentError, true)
    check(p, "ended", M.il_live_text(), before)
    # Beside a flat list, and beside vectors of vectors.
    check(p, "flat", seen("by_depth", Cint[1, 2]), (102, "flat 1 2"))
    check(p, "nested", seen("by_depth", [Cint[1, 2], Cint[3]]), (902, "nested (1 2) (3)"))
    check(p, "nested tuples", seen("by_depth", ((Cint(1),), (Cint(3),))), (902, "nested (1) (3)"))
    check(p, "rows, vectors", seen("beside_rows", [[1, 2], [3]]), (202, "vector (1 2) (3)"))
    check(p, "rows, a tuple", seen("beside_rows", ([1, 2], (3,))), (102, "list (1 2) (3)"))
end

probe("a_constructor") do p
    x = M.ManagedBag([1, 2, 3])
    check(p, "from a vector", (Int(M.il_Bag_total(x)), Int(M.il_Bag_size(x))), (6, 3))
    y = M.ManagedBag((10, 20))
    check(p, "from a tuple", (Int(M.il_Bag_total(y)), Int(M.il_Bag_size(y))), (30, 2))
    z = M.ManagedBag(4)
    check(p, "from a count", (Int(M.il_Bag_total(z)), Int(M.il_Bag_size(z))), (4, 4))
    w = M.ManagedBag(y)
    check(p, "a copy", (Int(M.il_Bag_total(w)), Int(M.il_Bag_size(w))), (30, 2))
    foreach(RepliBuild.release!, (x, y, z, w))
end

probe("overloads") do p
    # Beside a std::vector: a vector goes where it went, a tuple is the list's.
    check(p, "vector, Cint", seen("beside_vector", Cint[1, 2]), (202, "vector 1 2"))
    check(p, "vector, converted", seen("beside_vector", [1, 2]), (202, "vector 1 2"))
    check(p, "vector, a tuple", seen("beside_vector", (1, 2)), (102, "list 1 2"))
    # Beside a std::array: a tuple goes where it went, a vector is the list's.
    check(p, "array, a tuple", seen("beside_array", (1, 2)), (302, "array 1 2"))
    check(p, "array, a tuple of three", raised(() -> M.il_beside_array((1, 2, 3))) isa MethodError, true)
    check(p, "array, a vector", seen("beside_array", [1, 2, 3]), (103, "list 1 2 3"))
    # Beside a pointer to the same elements, and beside text.
    check(p, "pointer, a vector", Int(M.il_beside_pointer(Cint[7, 8])), 407)
    check(p, "pointer, a tuple", seen("beside_pointer", (7, 8)), (102, "list 7 8"))
    check(p, "text, a string", Int(M.il_beside_text("a")), 597)
    check(p, "text, bytes", Int(M.il_beside_text(UInt8['b', 0])), 598)
    check(p, "text, ints", seen("beside_text", Cint[1, 2]), (102, "list 1 2"))
    check(p, "text, a tuple", seen("beside_text", (1, 2)), (102, "list 1 2"))
    # Beside one object of the element's type.
    b = M.il_make_box(5)
    check(p, "one", (Int(lib("beside_box")("solo", b)), record()), (605, "solo"))
    check(p, "a vector of them", (Int(lib("beside_box")("many", [b, b])), record()), (102, "many 5#3 5#3"))
    check(p, "a tuple of them", (Int(lib("beside_box")("many", (b,))), record()), (101, "many 5#2"))
    # Two lists: told apart by what the vector or tuple holds.
    check(p, "ints", seen("by_element", Cint[1, 2]), (102, "ints 1 2"))
    check(p, "doubles", seen("by_element", [1.5]), (701, "doubles 1.5"))
    check(p, "a tuple of doubles", seen("by_element", (1.5, 2.5)), (702, "doubles 1.5 2.5"))
    check(p, "a tuple of Cint", seen("by_element", (Cint(1),)), (101, "ints 1"))
    check(p, "neither", raised(() -> M.il_by_element([1, 2])) isa MethodError, true)
    # Two lists Julia cannot tell apart, and one beside both other kinds: the
    # list takes neither, and the wrapper's struct still reaches it.
    check(p, "same to Julia", raised(() -> M.il_same_to_julia(Cint[1])) isa MethodError, true)
    check(p, "three ways, a vector", seen("three_ways", [1]), (201, "vector 1"))
    check(p, "three ways, a tuple", seen("three_ways", (1, 2)), (302, "array 1 2"))
    v = Cint[4]
    GC.@preserve v check(p, "three ways, the struct", seen("three_ways", M.initializer_list_int(pointer(v), 1)), (101, "list 4"))
end

probe("a_throw") do p
    check(p, "throws", raised(() -> M.il_throw_ints((1, 2))) !== nothing, true)
    check(p, "it ran", record(), "ints 1 2")
    check(p, "the next call is fine", seen("take_ints", (3,)), (1, "ints 3"))
end

probe("not_made") do p
    check(p, "a list of pairs is", Int(M.il_take_pairs([1 => "a", (2, "b")])), 2)
    # A type that only looks like a list, by name: its struct passes.
    v = Clong[1, 2, 3]
    GC.@preserve v check(p, "looks like one", Int(M.il_take_look(M.initializer_list_long(pointer(v), 3))), 6)
    check(p, "and takes no vector", raised(() -> M.il_take_look([1, 2])) isa MethodError, true)
    # A list of lists filled by hand still passes.
    (a, b) = (Cint[1, 2], Cint[3])
    GC.@preserve a b begin
        inner = [M.initializer_list_int(pointer(a), 2), M.initializer_list_int(pointer(b), 1)]
        GC.@preserve inner begin
            outer = M.initializer_list_std_initializer_list_int(pointer(inner), 2)
            check(p, "nested, by hand", seen("take_nested", outer), (2, "nested (1 2) (3)"))
            check(p, "nested, by hand, const&", seen("take_nested_ref", Ref(outer)), (2, "nested& (1 2) (3)"))
        end
    end
    for f in ("take_seats", "take_nested_seats", "Vault_take_secrets", "take_owners", "take_wide")
        e = raised(() -> lib(f)([1, 2]))
        e isa MethodError || push!(p, "$f took a vector: $(e === nothing ? "no error" : typeof(e))")
    end
end

println("PROBE_DONE")
