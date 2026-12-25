# Subprocess probe for test_uncopyable_live.jl: objects C++ can end and move and not copy.
# Every un::Thing counts itself, so an object ended twice, or never, shows in the count.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_uncopyable.jl <wrapper_path>

using RepliBuild
using RepliBuild: elements, member, release!, isalive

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
raised(f) = try f(); nothing catch e; e end
refused(p, what, f, says) = (e = raised(f); (e isa ArgumentError && occursin(says, e.msg)) ||
                             push!(p, "$what: $(e === nothing ? "no error" : sprint(showerror, e))"))
collected() = for _ in 1:3; GC.gc(true); end
# (libstdc++ tags a function that returns a std::list.)
tokens_make(n) = getfield(M, isdefined(M, :un_tokens_make) ? :un_tokens_make : :un_tokens_make_abi_cxx11)(n)
live() = Int(M.un_live())
values_of(v) = Int[M.un_thing_value(x) for x in v]
# `f()` makes objects and keeps none; how many Things are left once Julia has collected.
@noinline function left_by(f)
    collected()
    before = live()
    (() -> (f(); nothing))()
    made = live() - before
    collected()
    return (made, live() - before)
end

probe("ended_once") do p
    for (what, make) in ("a vector of unique_ptr" => () -> M.un_things_make(3), "a list" => () -> tokens_make(3),
                         "a map" => () -> M.un_index_make(3), "a vector of vectors" => () -> M.un_nested_make(1, 3),
                         "a vector of pairs" => () -> M.un_pairs_make(3), "a class that holds one" => () -> M.un_crew_make(1, 3),
                         "a class with neither copy nor move" => () -> M.un_pinned_make(3), "box 1" => () -> M.un_box1_make(3),
                         "box 6" => () -> M.un_box6_make(3))
        check(p, what, left_by(make), (3, 0))
        collected()
        before = live()
        x = make()
        release!(x); release!(x)
        check(p, "$what, released twice", live() - before, 0)
    end
    check(p, "a thousand", left_by(() -> for _ in 1:1000; M.un_things_make(2); end)[2], 0)
end
probe("read_in_place") do p
    x = M.un_things_make(3)
    v = elements(x)
    check(p, "a vector", (v isa AbstractVector, eltype(v) === Union{Nothing,Ptr{M.Thing}} || eltype(v), length(v), values_of(v)), (true, true, 3, [1, 2, 3]))
    M.un_things_grow(x, 9)
    M.un_things_grow(x, 0)
    check(p, "after the library adds two", (length(v), M.un_thing_value(v[4]), v[5]), (5, 9, nothing))
    t = elements(tokens_make(2))
    check(p, "a list of a class", Int[M.un_token_n(o) for o in t], [1, 2])
    m = elements(M.un_index_make(2))
    check(p, "a map", (m isa AbstractDict, haskey(m, 20), haskey(m, 5), M.un_thing_value(m[20])), (true, true, false, 2))
    n = elements(M.un_nested_make(2, 3))
    check(p, "a vector of vectors", [values_of(w) for w in n], [[1, 2, 3], [1, 2, 3]])
    g = M.un_things_shared()
    M.un_things_grow(g, 4)
    check(p, "a reference the library returned", values_of(elements(g)), [4])
end
probe("a_member") do p
    j = M.un_job_global()
    check(p, "a vector", values_of(elements(j, :many)), [1, 2])
    check(p, "a map", M.un_thing_value(elements(j, :by_id)[30]), 3)
    c = M.un_crew_make(4, 3)
    check(p, "of a held object", values_of(elements(c, :members)), [1, 2, 3])
    refused(p, "copied out", () -> member(j, :many), "`RepliBuild.elements` reads its elements where they are")
    refused(p, "written", () -> RepliBuild.setmember!(j, :many, []), "C++ cannot copy its elements")
end
probe("passed") do p
    x = M.un_things_make(3)
    check(p, "by reference", (M.un_things_sum(x), M.un_things_sum(Ref(x)), isalive(x)), (6, 6, true))
    collected()
    before = live()
    check(p, "by value", (M.un_things_take(x), isalive(x), live() - before), (6, false, -3))
    refused(p, "a second time", () -> M.un_things_take(x), "")
    refused(p, "the elements of a spent one", () -> elements(x)[1], "")
    c = M.un_crew_make(10, 2)
    check(p, "a class by reference", M.un_crew_size(c), 2)
    before = live()
    check(p, "a class by value", (M.un_crew_take(c), isalive(c), live() - before), (13, false, -2))
    refused(p, "a copy", () -> copy(M.un_things_make(1)), "cannot be copied")
    check(p, "neither copied nor moved, by reference", M.un_pinned_size(M.un_pinned_make(2)), 2)
end
probe("no_julia_value") do p
    v = elements(M.un_pairs_make(2))
    check(p, "a vector of pairs, each at its address", (length(v), v[1] isa Ptr, unsafe_load(Ptr{Cint}(v[2]))), (2, true, Cint(2)))
    o = M.un_onces_make(4)
    check(p, "an array none can be built of", (M.un_onces_sum(o), isalive(o)), (10, true))
end
println("PROBE_DONE")
