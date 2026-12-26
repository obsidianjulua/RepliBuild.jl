# Subprocess probe for test_foreign_objects_live.jl: objects of one class given
# to C++ functions that take another, through the wrapper of foreign_ref_test.
# Every reader answers a word of what it was handed (`SEEN`, 4242, where the
# object of another class went through), so a wrong call fails here with that
# number. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_foreign.jl <wrapper_path>

using RepliBuild

const M = include(ARGS[1])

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
# A refusal is an error raised in Julia; which one says how the call was stopped.
function refused(p, what, f, E = ArgumentError)
    r = try f() catch e; e end
    r isa E || push!(p, "$what: got $(first(repr(r), 120)), want $E")
    return r
end

const padded = M.ManagedPadded(5)                       # made with `new`
const token = M.fr_make_token(3)                        # held
const widget = M.ManagedWidget(M.fr_create_widget(1))   # a factory function's
typed(x) = Base.unsafe_convert(Ptr{M.Padded}, x)
const FOREIGN = ["Managed" => padded, "Owned" => token, "Ref of Owned" => Ref(token), "a factory's" => widget,
                 "Ref" => Ref(token[]), "Ref of a number" => Ref(Int64[1, 2, 3, 4], 1)]
everywhere(p, name, f; E = ArgumentError) = for (what, x) in FOREIGN
    refused(p, "$name given $what", () -> f(x), E)
end

probe("the_fixture_reads_what_it_is_given") do p
    # The control: through an untyped pointer (the caller's word) the readers
    # do see the other object's words, so a refusal is what stops the rest.
    GC.@preserve padded check(p, "string_ref", M.fr_string_ref(Ptr{Cvoid}(typed(padded))), 4242)
    check(p, "anything", M.fr_anything(padded), 0x5041)
    check(p, "anything held", M.fr_anything(token), 0x5042)
end
probe("a_string_position_refuses_every_other_class") do p
    everywhere(p, "string_ref", M.fr_string_ref)
    everywhere(p, "string_ptr", M.fr_string_ptr)
    everywhere(p, "string_ref_plain", M.fr_string_ref_plain)
    everywhere(p, "string_ptr_plain", M.fr_string_ptr_plain)
    everywhere(p, "string_cref", M.fr_string_cref; E = MethodError)
    refused(p, "a held vector", () -> M.fr_string_ref(M.std_vector_int([1, 2])))
    e = refused(p, "the message", () -> M.fr_string_ref(padded))
    e isa ArgumentError && (occursin("ManagedPadded", e.msg) && occursin("fr::Padded", e.msg) &&
                            occursin("basic_string<char", e.msg) || push!(p, "message: $(e.msg)"))
end
probe("a_raw_pointer_is_the_callers_word") do p
    # Its element type is no evidence: arithmetic keeps it (`Ptr{Outer}(p) + offset`),
    # and a `ccall` converts any pointer. So it passes, on a thunk's call and on a
    # plain one, and the reader sees the words that are there.
    q = typed(padded)
    GC.@preserve padded begin
        check(p, "a string", (M.fr_string_ref(q), M.fr_string_ptr(q), M.fr_string_ref_plain(q)), (4242, 4242, 4242))
        check(p, "a vector", M.fr_ints_ref(q), 0x5041)
        check(p, "a class, a number", (M.fr_box_ptr(q), M.fr_number_ptr(q)), (0x5041, 0x5041))
        check(p, "a method", M.fr_Second_second_value(q), 4242)
        check(p, "arithmetic", M.fr_box_ptr(q + 8), 4242)
        check(p, "a plain call to a class", (M.fr_box_plain(q), M.fr_box_plain(q + 8)), (0x5041, 4242))
    end
    multi = M.ManagedMulti(2)
    GC.@preserve multi check(p, "as it is, no base's part", M.fr_second_ptr(Base.unsafe_convert(Ptr{M.Multi}, multi)), 79)
end
probe("containers_streams_and_smart_pointers") do p
    everywhere(p, "ints_ref", M.fr_ints_ref)
    everywhere(p, "ostream_ref", M.fr_ostream_ref; E = MethodError)
    everywhere(p, "boxes_ref", M.fr_boxes_ref; E = MethodError)
    everywhere(p, "declared_ref", M.fr_declared_ref; E = MethodError)
end
probe("a_class_position_and_a_method_refuse_another_class") do p
    everywhere(p, "box_ptr", M.fr_box_ptr)
    everywhere(p, "base_ptr", M.fr_base_ptr)
    everywhere(p, "Second::second_value", M.fr_Second_second_value)
    for x in (padded, token, widget)
        refused(p, "number_ptr", () -> M.fr_number_ptr(x))
    end
end
probe("what_belongs_there_still_passes") do p
    s = M.std_string("abcd")
    check(p, "string_ref", M.fr_string_ref(s), 4)
    check(p, "string_ptr", M.fr_string_ptr(s), 4)
    check(p, "string_ref_plain", M.fr_string_ref_plain(s), 4)
    check(p, "string_cref", M.fr_string_cref(s), 4)
    check(p, "the library's string", M.fr_string_ref(M.fr_kept_string_abi_cxx11()), 4)
    check(p, "a Julia string", M.fr_string_cref("abc"), 3)
    held = M.std_vector_int([1, 2, 3])
    for v in (held, M.fr_kept_ints(), Int32[1, 2])
        check(p, "ints_ref($(typeof(v)))", M.fr_ints_ref(v) != 0, true)
    end
    out = M.std_ostringstream()
    check(p, "ostream_ref", M.fr_ostream_ref(out) != 0 && M.fr_ostream_ref(IOBuffer()) != 0, true)
    box = M.fr_make_box(4)
    check(p, "a smart pointer's object", M.fr_box_ptr(box), 1004)
    check(p, "the smart pointer", M.fr_boxes_ref(box) != 0, true)
    check(p, "declared", M.fr_declared_ref(M.fr_the_declared()), 555)
    check(p, "own class", (M.fr_Padded_mark(padded), M.fr_Token_mark(token), M.fr_Widget_mark(widget)), (0x5041, 0x5042, 0x5043))
    check(p, "numbers", M.fr_number_ptr(Int32[9]), 9)
    check(p, "null", M.fr_anything(C_NULL), -1)
end
probe("a_derived_object_passes_at_its_base") do p
    leaf = M.ManagedLeaf(1)
    multi = M.ManagedMulti(2)
    check(p, "leaf as Base", M.fr_base_ptr(leaf), 78)
    check(p, "leaf's method", M.fr_Base_base_value(leaf), 78)
    check(p, "multi as Base", M.fr_base_ptr(multi), 79)
    check(p, "multi as Second", M.fr_second_ptr(multi), 88)
    check(p, "multi's method of Second", M.fr_Second_second_value(multi), 88)
    GC.@preserve multi begin
        check(p, "the upcast's pointer", M.fr_second_ptr(M.Multi_as_Second(multi)), 88)
        value = Ref(unsafe_load(Base.unsafe_convert(Ptr{M.Multi}, multi)))
        check(p, "a Ref of the struct", M.fr_second_ptr(value), 88)
    end
    refused(p, "leaf as Second", () -> M.fr_second_ptr(leaf))
    # std::exception has no struct here, and Failure derives from it.
    check(p, "a base with no struct", M.fr_exception_ptr(M.ManagedFailure(6)), 6)
    refused(p, "no exception", () -> M.fr_exception_ptr(padded))
end
probe("the_overload_set_of_the_report") do p
    r = Ref(M.Reader())
    # C++ converts a Padded to a View; the wrapper does not, and says so.
    for (what, x) in FOREIGN
        refused(p, "pick given $what", () -> M.fr_Reader_pick(r, x))
    end
    check(p, "no overload ran", r[].reads, 0)
    check(p, "the view", M.fr_Reader_pick(r, M.fr_Padded_operator_fr_View(padded)), 3)
    check(p, "a Julia string is a temporary", (M.fr_Reader_pick(r, "abc"), M.fr_pick("abc")), (2, 2))
    s = M.std_string("abc")
    check(p, "a string object is not const", (M.fr_Reader_pick(r, s), M.fr_pick(s)), (1, 1))
    check(p, "an untyped pointer goes where it went",
          GC.@preserve(s, M.fr_pick(Base.unsafe_convert(Ptr{Cvoid}, s))), 2)
    M.fr_grow(s, 2)
    check(p, "the writer wrote", String(s), "abc!!")
    check(p, "the reader beside it", M.fr_grow("abc", 2), 5)
end
println("PROBE_DONE")
