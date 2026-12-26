# Subprocess probe for test_variant_value_live.jl: a std::variant that is not
# plain data, by value, beside one that is (src/owned.cpp, C++17). Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_owned.jl <wrapper_path>

using RepliBuild
const M = include(ARGS[1])

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e, catch_backtrace()), 900)
    end
    println("PROBE $name: ", replace(verdict, '\n' => " | "))
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")

probe("not_plain_data") do p
    check(p, "an int returned", M.vo_make_own(0), -7)
    owner = M.vo_make_own(5)
    check(p, "an object returned", M.vo_own_n(owner), 5)
    check(p, "an int given", M.vo_take_own(3), 3)
    check(p, "an object given", M.vo_take_own(owner), 1005)
    check(p, "by const&", (M.vo_take_own_ref(3), M.vo_take_own_ref(owner)), (3, 1005))
end

# What a function returned is the C++ object as its bytes, and goes where one is
# taken by value: the two agree on what holds it.
probe("held_by_its_bytes") do p
    held = M.vo_make_own_held(6)
    held isa RepliBuild.CxxObjects.Owned{<:NTuple{N,UInt8} where N} || push!(p, "it is a $(typeof(held))")
    check(p, "by value", M.vo_take_own(held), 1006)
    check(p, "again, it was copied", M.vo_take_own(held), 1006)
    check(p, "by const&", M.vo_take_own_ref(held), 1006)
    before = M.vo_live_owners()
    RepliBuild.release!(held)
    check(p, "ended once", before - M.vo_live_owners(), 1)
end

probe("plain_data_beside_it") do p
    check(p, "returned", (M.vo_make_num(0), M.vo_make_num(1)), (-7, 2.5))
    check(p, "given", (M.vo_take_num(Int32(3)), M.vo_take_num(0.5)), (3.0, 1000.5))
    check(p, "held", M.vo_take_num(M.vo_make_num_held(1)), 1002.5)
end

println("PROBE_DONE")
