# Subprocess probe for test_ref_returns_live.jl: functions that return a
# reference into an argument, called from Julia through the wrapper of
# ref_return_test. A late read is a read of freed memory, so this runs in a
# child. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_refs.jl <wrapper_path>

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
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
raised(f) = try f(); nothing catch e; e end

# Longer than any string object keeps inside itself.
const LONG = "a string that is longer than the short string buffer"
const SHORT = "short"

# Each call is made from a compiled function, as user code makes it.
pick(a, b) = M.rr_pick(a, b)
pick_text(a, b) = M.rr_pick_text(a, b)
chars_of(s) = M.rr_chars_of(s)

probe("a_string_by_const_reference") do p
    check(p, "first", pick_text(LONG, SHORT), LONG)
    check(p, "second", pick_text(SHORT, LONG), LONG)
    check(p, "kept inside the object", pick_text(SHORT, "ab"), SHORT)
end

probe("a_std_string_by_const_reference") do p
    check(p, "first", pick(LONG, SHORT), LONG)
    check(p, "second", pick(SHORT, LONG), LONG)
    check(p, "kept inside the object", pick(SHORT, "ab"), SHORT)
end

probe("a_vector_by_const_reference") do p
    v = Int32.(1:40)
    check(p, "poisoned", M.rr_same_ints(v), v)
    check(p, "std", M.rr_same(v), v)
    check(p, "empty", M.rr_same_ints(Int32[]), Int32[])
end

probe("a_fixed_array_by_const_reference") do p
    check(p, "inside a vector", M.rr_front([(1.5, 2.5), (3.0, 4.0)]), (1.5, 2.5))
    check(p, "a tuple", M.rr_same_array((1, 2, 3)), (Int32(1), Int32(2), Int32(3)))
end

probe("characters_of_an_argument") do p
    check(p, "a string's", chars_of(LONG), LONG)
    check(p, "null is nothing", chars_of(""), nothing)
    n = M.rr_live_blocks()
    check(p, "a copy given back", M.rr_copy_of(LONG), LONG)
    check(p, "no copy", M.rr_copy_of(""), nothing)
    check(p, "blocks left", M.rr_live_blocks(), n)
    check(p, "a view's", M.rr_after_space("skip " * LONG), LONG)
end

probe("a_throw_still_ends_the_temporaries") do p
    n = M.rr_live_blocks()
    check(p, "returned", M.rr_checked(LONG, false), LONG)
    e = raised(() -> M.rr_checked(LONG, true))
    e === nothing && push!(p, "no error")
    e === nothing || occursin("told to fail", sprint(showerror, e)) || push!(p, "raised $(sprint(showerror, e))")
    for _ in 1:20
        pick_text(LONG, LONG); M.rr_same_ints(Int32[1, 2]); chars_of(LONG); M.rr_front([(1.0, 2.0)])
        raised(() -> M.rr_front(NTuple{2,Float64}[]))        # `at` throws
    end
    check(p, "blocks left", M.rr_live_blocks(), n)
end

probe("beside_an_out_parameter") do p
    n = M.rr_live_blocks()
    v = Int32[1, 2]
    check(p, "returned", M.rr_grow(v, 3), Int32[1, 2, 3])
    check(p, "written back", v, Int32[1, 2, 3])
    check(p, "blocks left", M.rr_live_blocks(), n)
end

probe("beside_a_julia_function") do p
    n = M.rr_live_blocks()
    seen = Int32[]
    check(p, "returned", M.rr_visit(Int32[4, 5], x -> (push!(seen, x); x)), Int32[4, 5])
    check(p, "called", seen, Int32[4, 5])
    e = raised(() -> M.rr_visit(Int32[4, 5], x -> error("from Julia")))
    e isa ErrorException && e.msg == "from Julia" || push!(p, "raised $(repr(e))")
    check(p, "blocks left", M.rr_live_blocks(), n)
end

probe("by_value_beside_temporaries") do p
    check(p, "joined", M.rr_joined(LONG, " and " * LONG), LONG * " and " * LONG)
end

# What comes back as an address or a view is the caller's to keep alive: an
# argument that lasts (`std_string`) keeps it good.
probe("an_argument_that_lasts") do p
    s = M.std_string(LONG)
    check(p, "read", pick(s, SHORT), LONG)
    GC.@preserve s begin
        a = M.rr_pick_ptr(s, SHORT)
        check(p, "address", a, Base.unsafe_convert(Ptr{Cvoid}, s))
        check(p, "read again", M.rr_pick(a, a), LONG)
    end
end

# ── The same with every other container, and with views over the argument ───
const COUNTS = Dict(LONG => 1, SHORT => 2)

probe("a_map_by_const_reference") do p
    check(p, "poisoned", M.rr_same_counts(COUNTS), COUNTS)
    check(p, "std", M.rr_same_std_counts(COUNTS), COUNTS)
    check(p, "empty", M.rr_same_counts(Dict{String,Int32}()), Dict{String,Int32}())
end

probe("other_containers_by_const_reference") do p
    check(p, "set", M.rr_same_ids(Set(Int32.(1:40))), Set(Int32.(1:40)))
    check(p, "list", M.rr_same_names([LONG, SHORT]), [LONG, SHORT])
    check(p, "an element of a list", M.rr_name_at([SHORT, LONG], 1), LONG)
    check(p, "tuples", M.rr_same_entries([(1, LONG), (2, SHORT)]), [(Int32(1), LONG), (Int32(2), SHORT)])
    check(p, "optional", M.rr_same_maybe(LONG), LONG)
    check(p, "no value", M.rr_same_maybe(nothing), nothing)
end

probe("a_view_over_an_argument") do p
    v = Int32.(1:40)
    check(p, "of a vector", M.rr_head(v, 30), v[1:30])
    check(p, "of a view", M.rr_tail(v), v[2:end])
    check(p, "of a converted view", M.rr_tail(1:40), v[2:end])
    check(p, "of a list", M.rr_listed(v), v)
    check(p, "of strings", M.rr_texts([LONG, SHORT]), [LONG, SHORT])
    check(p, "of characters", M.rr_view_of(LONG), LONG)
end

probe("read_from_the_bytes_returned") do p
    check(p, "found", M.rr_find(Int32[5, 6, 7], 7), Int32(2))
    check(p, "not found", M.rr_find(Int32[5, 6, 7], 8), nothing)
end

probe("containers_and_views_beside_an_out_parameter") do p
    n = M.rr_live_blocks()
    d = Dict{String,Int32}(SHORT => 2)
    check(p, "a map", M.rr_put(d, LONG, 1), COUNTS)
    check(p, "written back", d, COUNTS)
    d = Dict{String,Int32}()
    check(p, "a view of the key", M.rr_put_view(d, LONG, 1), LONG)
    check(p, "written back beside it", d, Dict(LONG => 1))
    v = Int32[1, 2]
    check(p, "a view of the vector", M.rr_grow_view(v, 3), Int32[1, 2, 3])
    check(p, "written back under it", v, Int32[1, 2, 3])
    check(p, "blocks left", M.rr_live_blocks(), n)
end

# Where the Julia function threw, what C++ returned cannot be read: the error
# has to come before the read.
probe("a_kept_julia_error_before_the_read") do p
    n = M.rr_live_blocks()
    for (what, f, x) in (("a map", M.rr_quiet_counts, COUNTS), ("elements", M.rr_quiet_head, Int32[1, 2, 3]),
                         ("characters", M.rr_quiet_view, LONG))
        check(p, what, f(x, i -> i), x)
        e = raised(() -> f(x, i -> error("from Julia")))
        e isa ErrorException && e.msg == "from Julia" || push!(p, "$what: raised $(repr(e))")
    end
    check(p, "blocks left", M.rr_live_blocks(), n)
end

probe("nothing_temporary") do p
    check(p, "greeting", M.rr_greeting_abi_cxx11(), "hello from a string the library keeps")
    check(p, "motto", (M.rr_motto(1), M.rr_motto(0)), ("read it before it ends", nothing))
    check(p, "primes", M.rr_primes(), Int32[2, 3, 5, 7])
    check(p, "table", M.rr_table_abi_cxx11(), Dict("one" => 1, "two" => 2))
    check(p, "digits", M.rr_digits(), Int32[3, 1, 4, 1, 5])
    check(p, "slogan", M.rr_slogan(), "kept by the library")
    check(p, "lucky", (M.rr_lucky(1), M.rr_lucky(0)), (Int32(7), nothing))
end

println("PROBE_DONE")
