# Subprocess probe for test_c_header_walk_live.jl: what only the C header has,
# compared with what the library returns. Prints one "PROBE <case>: PASS|FAIL …"
# line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_c_header_walk.jl <wrapper>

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
    println("PROBE $name: ", replace(verdict, '\n' => ' '))
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")

probe("constants_of_an_unnamed_enum") do p
    check(p, "values", Int.((M.UL_OFF, M.UL_SINGLE, M.UL_CURLY)), (0, 1, 9))
    check(p, "as C has it", M.UL_CURLY, M.ul_curly())
end

probe("an_enum_only_the_header_has") do p
    check(p, "values", Int.((M.UNUSED_LOW, M.UNUSED_HIGH)), (-5, 7))
    check(p, "as C has it", Int(M.UNUSED_LOW), Int(M.unused_low()))
end

probe("the_record_of_that_header") do p
    r = Ref(M.setproperty(M.set_initial(M.Fragment(), 1), :class, 42))
    check(p, "fragment_class", Int(GC.@preserve r M.fragment_class(r)), 42)
end

println("PROBE_DONE")
