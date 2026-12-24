# Subprocess probe for test_partial_templates_live.jl: calls, through the
# wrapper, the members that compile of specializations with one that does not.
# One "PROBE <case>: …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper_path>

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
end

check(p, what, got, want) = got == want || push!(p, "$what = $(repr(got)), expected $(repr(want))")

probe("library_function") do p
    check(p, "version()", M.pt_version(), 6)
end
probe("constructors_and_members_that_compile") do p
    v = Ref{M.Vec_double_2}()
    M.pt_Vec_double_2_Vec(v)
    M.pt_Vec_double_2_set(v, 1, Ref(2.5))
    check(p, "get(0)", unsafe_load(M.pt_Vec_double_2_get(v, 0)), 0.0)
    check(p, "get(1)", unsafe_load(M.pt_Vec_double_2_get(v, 1)), 2.5)
    check(p, "size()", M.pt_Vec_double_2_size(v), 2)
    M.pt_Vec_double_2_Vec(v, Ref(7.0))
    check(p, "Vec(const double&)", unsafe_load(M.pt_Vec_double_2_get(v, 1)), 7.0)
end
probe("a_static_assert_in_one_member") do p
    (a, b) = (Ref(M.Num_double(1.5)), Ref(M.Num_double(2.0)))
    M.pt_Num_double_add(a, b)
    check(p, "add, get", M.pt_Num_double_get(a), 3.5)
    check(p, "mod is left out", isdefined(M, :pt_Num_double_mod), false)
end
probe("an_ill_formed_conversion") do p
    r = Ref(M.Result_double(4.0, 0))
    check(p, "error()", M.pt_Result_double_error(r), 0)
    check(p, "get_or(9)", M.pt_Result_double_get_or(r, 9.0), 4.0)
end
probe("an_element_type_from_another_header") do p
    v = Ref{M.Vec_pt_Elem_2}()
    M.pt_Vec_pt_Elem_2_Vec(v)
    M.pt_Vec_pt_Elem_2_set(v, 1, Ref(M.Elem(3, 4)))
    check(p, "get(1)", unsafe_load(Ptr{M.Elem}(M.pt_Vec_pt_Elem_2_get(v, 1))), M.Elem(3, 4))
end
probe("an_instance_compiled_whole") do p
    w = Ref{M.Whole_int}()
    M.pt_Whole_int_Whole(w)
    M.pt_Whole_int_bump(w, 4)
    check(p, "bump twice", M.pt_Whole_int_bump(w, 5), 9)
end
println("PROBE_DONE")
