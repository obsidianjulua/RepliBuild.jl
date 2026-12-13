# Subprocess probe for test_exclude_inline_live.jl: the members a recipe
# excludes are not in the module, and the rest are called against the values
# the library's constructor sets. In a child so a wrong binding cannot take
# the suite down. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_exclude_inline.jl <wrapper_path>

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
end

check(p, what, got, want) = got == want || push!(p, "$what = $(repr(got)), want $(repr(want))")

probe("excluded_members_are_not_bound") do p
    for n in (:ex_Bag_count, :ex_Bag_first, :ex_Bag_scaled, :ex_Pt_Pt)
        check(p, "isdefined($n)", isdefined(M, n), false)
    end
end

probe("kept_members_are_called") do p
    b = Libc.calloc(1, M.struct_size(:Bag))
    M.ex_Bag_Bag(b)
    # C++: Bag() sets a_ = 3, b_ = 5.
    check(p, "last()", M.ex_Bag_last(b), 5)
    check(p, "sum()", M.ex_Bag_sum(b), 8)
    Libc.free(b)
    check(p, "pt_sum", M.ex_pt_sum(Ref(M.Pt(4, 6))), 10)
end

println("PROBE_DONE")
