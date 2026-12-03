# Subprocess probe for test_header_sources_live.jl: calls, through the wrapper,
# the functions the fixture's header source defines and the one its library
# source defines. In a child so a wrong binding cannot take the suite down.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_header_sources.jl <wrapper_path> <c|cpp>

wrapper, lang = ARGS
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

probe("library_source_function") do p
    check(p, "hu_norm1({3, -4})", M.hu_norm1(M.hu_point(3, -4)), 7)
end
probe("header_source_functions") do p
    check(p, "hu_sum({3, -4})", M.hu_sum(M.hu_point(3, -4)), -1)
    check(p, "hu_scaled({3, -4}, 2)", M.hu_scaled(M.hu_point(3, -4), 2), 14)
end
if lang == "cpp"
    probe("header_source_class") do p
        b = Ref(M.HuBox(5))
        check(p, "hu_box_area({5})", M.hu_box_area(b), 25)
    end
end
println("PROBE_DONE")
