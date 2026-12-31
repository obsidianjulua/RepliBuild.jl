# Subprocess probe for test_pointed_containers_live.jl: containers made in Julia and filled
# by the library through a pointer, and the `create_std_…` factories, in a wrapper with its
# thunks compiled ahead of time or at load. Prints one "PROBE <case>: PASS|FAIL …" line
# each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_pointed.jl <wrapper_path> aot|jit

using RepliBuild
using RepliBuild: elements, release!

const M = include(ARGS[1])
const AOT = ARGS[2] == "aot"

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
collected() = for _ in 1:3; GC.gc(true); end
const LONG = "a word that is longer than a short string's own buffer"

# How this process finds its thunks is what the two runs differ in.
probe("thunks_from") do p
    check(p, "JIT engines", isempty(RepliBuild.JITManager.GLOBAL_JIT.engines), AOT)
end

probe("filled_through_a_pointer") do p
    v = M.std_vector_std_string()
    M.pc_words(v)
    check(p, "words", collect(elements(v)), ["alpha", LONG])
    check(p, "count", M.pc_count(v), 2)
    check(p, "count of one made from a vector", M.pc_count(M.std_vector_std_string(["a", "b", "c"])), 3)
    check(p, "a null one", M.pc_count(C_NULL), -1)
    q = M.std_vector_int([7])
    M.pc_squares(q, 3)
    check(p, "squares", collect(elements(q)), Cint[7, 1, 4, 9])
    c = M.std_vector_pc_Pt()
    M.pc_corners(c)
    check(p, "corners", [(e.x, e.y) for e in elements(c)], [(0.0, 1.5), (2.0, 3.5)])
    m = M.std_map_std_string_int(Dict("x" => 4))
    foreach(w -> M.pc_tally(m, w), ("x", LONG, LONG))
    check(p, "tally", Dict(elements(m)), Dict("x" => 5, LONG => 2))
end

probe("kept_and_ended_once") do p
    q = M.std_vector_int(1:4)
    M.pc_keep(q)
    collected()
    M.pc_squares(q, 2)
    GC.@preserve q check(p, "kept", M.pc_kept_sum(), 15)
    t = M.std_vector_pc_Tok()
    M.pc_toks(t, 5)
    check(p, "alive", M.pc_live_toks(), 5)
    release!(t)
    release!(t)
    collected()
    check(p, "ended once", M.pc_live_toks(), 0)
end

# A Julia value is still not converted there, and nothing of another type passes.
probe("what_is_refused") do p
    for (what, f) in ("a Vector" => () -> M.pc_words(String[]), "a Ref" => () -> M.pc_words(Ref(String[])),
                      "another vector" => () -> M.pc_words(M.std_vector_int()))
        e = raised(f)
        (e isa MethodError || e isa ArgumentError) || push!(p, "$what: $(repr(e))")
    end
    # `pc::vector<int>` only has the name.
    check(p, "makers of vectors of int", [n for n in names(M; all = true) if occursin(r"^(std|make)_\w*vector_int$", String(n))],
          [:std_vector_int])
end

probe("named_by_a_reference_too") do p
    d = M.std_vector_double([1.0, 2.5])
    M.pc_scale(d, 2.0)
    check(p, "sum", M.pc_sum(d), 7.0)
    check(p, "sum of a Vector", M.pc_sum([1.0, 2.0]), 3.0)
end

# re2's `std::optional<int> *`: the wrapper knows its size and no layout, so nothing of no
# size can be made to pass, and a buffer of that size is filled.
probe("an_optional_by_pointer") do p
    T = M.optional_int
    check(p, "size", M.struct_size(:optional_int), 8)
    for (what, f) in ("T()" => () -> M.pc_digit(UInt8('7'), Ref(T())), "Ref{T}()" => () -> M.pc_digit(UInt8('7'), Ref{T}()))
        e = raised(f)
        (e isa ArgumentError && occursin("is 8 bytes in C", e.msg)) || push!(p, "$what: $(repr(e))")
    end
    buf = fill(0xff, M.struct_size(:optional_int))
    got = GC.@preserve buf M.pc_digit(UInt8('7'), Ptr{T}(pointer(buf)))
    check(p, "filled", (got, reinterpret(Cint, buf[1:4])[1], buf[5]), (true, Cint(7), 0x01))
    got = GC.@preserve buf M.pc_digit(UInt8('x'), Ptr{T}(pointer(buf)))
    check(p, "emptied", (got, buf[5]), (false, 0x00))
end

probe("the_factories") do p
    v = M.create_std_vector_int()
    push!(v, 10)
    M.pc_squares(v, 3)
    check(p, "vector", (collect(v), length(v), v[1]), (Cint[10, 1, 4, 9], 4, Cint(10)))
    e = raised(() -> v[9])
    e isa BoundsError || push!(p, "past the end: $(repr(e))")
    s = M.create_std_basic_string_char()
    check(p, "string", (String(s), length(s)), ("", 0))
    m = M.create_std_map_int_int()
    m[3] = 30
    m[4] = 40
    check(p, "map", (length(m), m[3], haskey(m, 4), haskey(m, 5)), (2, Cint(30), true, false))
    v = s = m = nothing
    collected()
    check(p, "JIT engines", isempty(RepliBuild.JITManager.GLOBAL_JIT.engines), AOT)
end

println("PROBE_DONE")
