# Subprocess probe for test_member_static_live.jl: a member function and a
# static member function of one name, each called from Julia through the
# wrapper of member_static_test. Prints one "PROBE <case>: PASS|FAIL …" line
# each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_member_static.jl <wrapper_path>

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

# Every case is called from a compiled function, on a field of its own.
function with_field(f, kind)
    x = M.ms_field_new(kind)
    try
        return f(x)
    finally
        M.ms_field_delete(x)
    end
end

probe("member_returns_object_static_returns_text") do p
    # The member's Text is an object Julia holds; its characters are read by a
    # function of the library, so the check does not rest on Julia's reading.
    got = with_field(M.kInt) do x
        t = M.ms_Field_name(x)
        unsafe_string(M.ms_text_data_ptr(t))
    end
    check(p, "name(object)", got, "member:int")
    check(p, "name(kDouble)", M.ms_Field_name(M.kDouble), "static:double")
    check(p, "name(kChar)", M.ms_Field_name(M.kChar), "static:char")
    check(p, "name_ptr(kInt)", unsafe_string(M.ms_Field_name_ptr(M.kInt)), "static:int")
end

probe("both_return_an_int") do p
    check(p, "size(object)", with_field(M.ms_Field_size, M.kInt), Int32(104))
    check(p, "size(kDouble)", M.ms_Field_size(M.kDouble), Int32(8))
end

probe("static_takes_another_class") do p
    check(p, "rank(object)", with_field(M.ms_Field_rank, M.kChar), Int32(1001))
    check(p, "rank(Ref(Other))", M.ms_Field_rank(Ref(M.Other(Int32(7)))), Int32(7))
end

probe("a_second_argument") do p
    check(p, "scaled(object, 3)", with_field(x -> M.ms_Field_scaled(x, 3), M.kInt), Int32(1012))
    check(p, "scaled(kDouble, 3)", M.ms_Field_scaled(M.kDouble, 3), Int32(24))
end

probe("one_signature_stays_one_method") do p
    # A static taking a pointer to the class, or a void*, is not told from the
    # member: one method each, and it runs one of the two.
    check(p, "methods(twin)", length(methods(M.ms_Field_twin)), 1)
    check(p, "methods(raw)", length(methods(M.ms_Field_raw)), 1)
    check(p, "twin(object) ran one of them", with_field(M.ms_Field_twin, M.kInt) in (Int32(1), Int32(2)), true)
end

println("PROBE_DONE")
