# Subprocess probe for test_template_members_hidden_live.jl: calls the
# members a [types] templates entry instantiated, in a library built with
# -fvisibility=hidden, through the wrapper as a user would, and compares each
# value with what C++ gave for the same call (expect.cpp's output). Prints
# one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_template_hidden.jl <wrapper_path> <expected_path>

using RepliBuild

wrapper, expected_path = ARGS
const M = include(wrapper)
const WANT = Dict(String(a) => parse(Float64, b) for (a, b) in split.(readlines(expected_path)))

function probe(f, name)
    verdict = try
        got = f()
        want = WANT[name]
        got == want ? "PASS" : "FAIL got $got, want $want"
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end

# Acc<double> is plain data: a Julia value, passed by reference.
const a = Ref(M.Acc_double(2.5))
probe(() -> M.th_Acc_double_get(a), "acc_get")
probe(() -> M.th_Acc_double_twice(a), "acc_twice")
probe(() -> M.th_Acc_double_scaled(a, 3.0), "acc_scaled")

println("PROBE_DONE")
