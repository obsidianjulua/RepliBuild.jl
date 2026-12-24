# Subprocess probe for test_source_declared_live.jl: makes and calls, through
# the wrapper, a class an amalgamated source declares and the library's header
# repeats. One "PROBE <case>: …" line each, then PROBE_DONE.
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
    check(p, "library_version()", M.amal_library_version(), 7)
end
probe("inline_members_of_a_class_the_source_declares") do p
    c = Ref{M.Counter}()
    M.amal_Counter_Counter(c)
    check(p, "Counter().get()", M.amal_Counter_get(c), 0)
    M.amal_Counter_Counter(c, 5)
    check(p, "bump()", M.amal_Counter_bump(c), 6)
    check(p, "get()", M.amal_Counter_get(c), 6)
    check(p, "late(4), the library's own", M.amal_Counter_late(c, 4), 10)
end
println("PROBE_DONE")
