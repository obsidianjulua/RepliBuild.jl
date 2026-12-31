# Subprocess probe for test_array_of_class_live.jl: a std::array of a class that
# has `[0]` and no size(), called from Julia as a tuple. Every value is compared
# with what C++ made or says it received. Prints one "PROBE <case>: PASS|FAIL …"
# line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_array_of_class.jl <wrapper_path>

using RepliBuild
const M = include(ARGS[1])

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
floats(x) = collect(reinterpret(Float32, [x]))
weigh(v) = sum(k * x for (k, x) in enumerate(v))
make(T, v...) = reinterpret(T, map(Float32, v))

probe("plain_struct_as_before") do p
    a = M.aoc_plain(1)
    check(p, "type", typeof(a), NTuple{3, M.Plain})
    check(p, "sum", M.aoc_plain_sum(a), Float32(weigh(1:6)))
end
probe("returned") do p
    a = M.aoc_vecs(1)
    check(p, "type", typeof(a), NTuple{3, M.Vec})
    check(p, "values", floats(a), Float32.(1:6))
    check(p, "a field", a[2].y, 4f0)
    check(p, "kept", floats(M.aoc_kept()), Float32.(10:10:60))
    check(p, "as its struct", floats(M.aoc_vecs_struct(1)), Float32.(1:6))
end
probe("taken") do p
    t = (make(M.Vec, 3, 1), make(M.Vec, 4, 1), make(M.Vec, 5, 9))
    want = Float32(weigh((3, 1, 4, 1, 5, 9)))
    check(p, "by const&", M.aoc_vec_sum(t), want)
    check(p, "by value", M.aoc_vec_sum_value(t), want)
    check(p, "a Ref", M.aoc_vec_sum(Ref(t)), want)
    # What the position took before still goes there.
    check(p, "the struct", M.aoc_vec_sum(Ref(M.aoc_vecs_struct(1))), Float32(weigh(1:6)))
    check(p, "the struct by value", M.aoc_vec_sum_value(M.aoc_vecs_struct(1)), Float32(weigh(1:6)))
end
probe("written") do p
    r = Ref(M.aoc_vecs(1))
    M.aoc_vec_scale(r, 2)
    check(p, "scaled", floats(r[]), Float32.(2:2:12))
end
probe("class_of_classes") do p
    a = M.aoc_mats(1)
    check(p, "type", typeof(a), NTuple{2, M.Mat})
    check(p, "values", floats(a), Float32.(1:8))
    check(p, "sum", M.aoc_mat_sum(a), Float32(weigh(1:8)))
end
probe("size_that_is_no_count") do p
    a = M.aoc_named(1)
    check(p, "type", typeof(a), NTuple{2, M.Named})
    check(p, "sum", M.aoc_named_sum(a), Int32(weigh(1:6)))
end
probe("element_that_is_an_array") do p
    # Its element has `[0]` and size(): two levels of plain numbers.
    a = M.aoc_pairs(1)
    check(p, "value", a, ((Int32(1), Int32(2)), (Int32(3), Int32(4))))
    check(p, "sum", M.aoc_pair_sum(((1, 2), (3, 4))), Int32(30))
end
probe("vector_of_arrays") do p
    s = M.aoc_segments(3)
    check(p, "type", typeof(s), Vector{NTuple{2, M.Vec}})
    check(p, "length", length(s), 3)
    check(p, "last", floats(s[3]), Float32.(2:5))
    check(p, "sum", M.aoc_segments_sum(s), Float32(sum(weigh(i:i+3) for i in 0:2)))
end
probe("not_asked_keeps_its_struct") do p
    # Neither has a tuple, and both still work as the struct they were.
    check(p, "odd", M.aoc_odd(1) isa Tuple, false)
    check(p, "odd sum", M.aoc_odd_sum(Ref(M.aoc_odd(1))), 5f0)
    check(p, "hidden", collect(reinterpret(Int32, [M.aoc_hidden(1)])), Int32.(1:4))
end
println("PROBE_DONE")
