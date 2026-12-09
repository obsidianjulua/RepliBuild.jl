# Subprocess probe for test_stdarray_live.jl: a Julia tuple where C++ takes a
# `std::array`, and a Julia vector of tuples where it takes or returns a
# `std::vector` of them, called from Julia through the wrapper of
# stdarray_test. Every function lets C++ say what it received. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_stdarray.jl <wrapper_path> [jit|aot]

using RepliBuild

wrapper = ARGS[1]
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"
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
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
raised(f) = try f(); nothing catch e; e end

if mode == "aot"
    probe("aot_thunks_resolved") do p
        slots = M._THUNK_SLOTS
        unresolved = [sym for (slot, sym) in slots if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("rings_sum", s[2]), slots) || push!(p, "no slot for rings_sum")
    end
end

const Pt = M.Pt
const P2 = NTuple{2, Cdouble}

# Calls made from compiled functions, not only at top level: a pointer taken
# from something no longer rooted is right at top level and garbage here.
compiled_vsum(v) = M.sa_vsum(v)
compiled_isum(t) = M.sa_isum4(t)
function compiled_rounds(n)
    total = 0.0
    for i in 1:n
        sq = M.sa_square(Float64(i % 7))
        total += M.sa_vsum(sq) + M.sa_sum2((1.0, Float64(i))) + M.sa_isum4((i, 1, 1, 1))
        GC.gc(false)
    end
    return total
end

probe("a_vector_of_arrays") do p
    check(p, "tuples of Float64", M.sa_vsum([(1.0, 2.0), (3.0, 4.5)]), 10.5)
    check(p, "tuples of Int, converted", M.sa_vsum([(1, 2), (3, 4)]), 10.0)
    check(p, "empty", M.sa_vsum(P2[]), 0.0)
    big = [(Float64(i), 1.0) for i in 1:100_000]
    check(p, "large", M.sa_vsum(big), sum(first, big) + 100_000)
    check(p, "by value", Int(M.sa_vcount([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)])), 3)
    check(p, "compiled", compiled_vsum([(0.5, 0.5)]), 1.0)
    # A tuple of another length, before any C++ runs.
    check(p, "a tuple of three", raised(() -> M.sa_vsum([(1.0, 2.0, 3.0)])) isa ArgumentError, true)
    # An element that does not fit is the conversion's error.
    check(p, "a value that does not fit", raised(() -> M.sa_vsum([(1.0, "x")])) isa MethodError, true)
end

probe("a_polygon") do p
    # The shape earcut takes: an outline, then holes.
    outline = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hole = [(4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0)]
    check(p, "points", Int(M.sa_rings_points([outline, hole])), 8)
    check(p, "coordinates", M.sa_rings_sum([outline, hole]), 40.0 + 40.0)
    check(p, "literal, Int", M.sa_rings_sum([[(0, 0), (1, 0), (1, 1)]]), 3.0)
    check(p, "no rings", Int(M.sa_rings_points(Vector{P2}[])), 0)
end

probe("returned_vectors") do p
    sq = M.sa_square(2.0)
    check(p, "by value", sq, P2[(0, 0), (2, 0), (2, 2), (0, 2)])
    check(p, "its type", typeof(sq), Vector{P2})
    check(p, "two levels", M.sa_grid(3), [P2[(0, 0)], P2[(1, 0), (1, 1)], P2[(2, 0), (2, 1), (2, 2)]])
    check(p, "by const&", M.sa_kept(), P2[(1, 2), (3, 4), (5, 6)])
    check(p, "the object", M.sa_square_held(1.0) isa RepliBuild.CxxObjects.Owned, true)
    check(p, "the object passes", M.sa_vsum(M.sa_square_held(1.0)), 4.0)
    check(p, "round trip", M.sa_vsum(M.sa_square(3.0)), 12.0)
    check(p, "rounds from compiled code", compiled_rounds(50) > 0, true)
end

probe("out_parameters") do p
    v = [(1.0, 2.0), (3.0, 4.0)]
    M.sa_vscale(v, 2.0)
    check(p, "written back", v, P2[(2, 4), (6, 8), (2, -2)])
    w = P2[]
    M.sa_vscale(w, 3.0)
    check(p, "empty, then one", w, P2[(3, -3)])
    r = [P2[(1, 1)]]
    M.sa_rings_push(r, 5.0)
    check(p, "a ring appended", r, [P2[(1, 1)], P2[(5, 5)]])
    t = [(1, 2)]
    check(p, "a vector of other tuples", raised(() -> M.sa_vscale(t, 0.5)) isa InexactError, true)
    check(p, "left as it was", t, [(1, 2)])
end

probe("nested") do p
    m = ((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0))
    check(p, "a tuple of tuples", M.sa_trace3(m), 6.0)
    check(p, "of Int", M.sa_trace3(((1, 0, 0), (0, 1, 0), (0, 0, 1))), 3.0)
    check(p, "a vector of them", M.sa_vtrace([m, m]), 12.0)
    check(p, "a Ref of the tuple it returns", M.sa_trace3(Ref(M.sa_identity3())), 3.0)
    check(p, "the tuple it returns", M.sa_identity3(), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    check(p, "its struct, as a tuple", convert(NTuple{3, NTuple{3, Cdouble}}, M.sa_identity3_struct()),
          ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
end

probe("element_kinds") do p
    check(p, "enum", Int(M.sa_colors_code((M.Red, M.Green, M.Blue))), 123)
    check(p, "enum as integers", Int(M.sa_colors_code((3, 2, 1))), 321)
    check(p, "a vector of enum pairs", Int(M.sa_vcolors([(M.Red, M.Green), (0x03, 0x01)])), 7)
    check(p, "struct", M.sa_pts_sum((Pt(1.0, 2.0), Pt(3.0, 4.0))), 10.0)
    check(p, "a vector of struct pairs", M.sa_vpts([(Pt(1.0, 2.0), Pt(3.0, 4.0)), (Pt(0.5, 0.5), Pt(0.0, 0.0))]), 11.0)
    check(p, "bool", Int(M.sa_bools((true, false, true, true))), 3)
    check(p, "a vector of bool triples", Int(M.sa_vbools([(true, false, true), (false, false, true)])), 3)
    check(p, "returned bools", M.sa_bool_rows(3), NTuple{3, Bool}[(false, true, false), (true, true, false), (false, true, false)])
    check(p, "narrow integers", Int(M.sa_bytes_sum((1, 2, 3, 250))), 256)
    check(p, "one that does not fit", raised(() -> M.sa_bytes_sum((1, 2, 3, 256))) isa InexactError, true)
end

probe("an_array_taken") do p
    check(p, "by value, a tuple", M.sa_sum2((1.0, 2.5)), 3.5)
    check(p, "by value, Int", M.sa_sum2((1, 2)), 3.0)
    check(p, "by value, a Ref", M.sa_sum2(Ref((1.0, 2.0))), 3.0)
    check(p, "by value, the struct", M.sa_sum2(M.array_double_2UL((1.0, 2.0))), 3.0)
    check(p, "by const&, a tuple", Int(M.sa_isum4((1, 2, 3, 4))), 10)
    check(p, "by const&, exact", Int(M.sa_isum4(Cint.((1, 2, 3, 4)))), 10)
    check(p, "by const&, a Ref", Int(M.sa_isum4(Ref(Cint.((5, 5, 5, 5))))), 20)
    check(p, "compiled", Int(compiled_isum((1, 1, 1, 1))), 4)
    check(p, "too few", raised(() -> M.sa_isum4((1, 2, 3))) isa MethodError, true)
    check(p, "does not fit", raised(() -> M.sa_isum4((1, 2, 3, 2^40))) isa InexactError, true)
end

probe("an_array_written") do p
    r = Ref{NTuple{4, Cint}}((0, 0, 0, 0))
    M.sa_fill4(r, 5)
    check(p, "written in place", r[], Cint.((5, 6, 7, 8)))
    e = raised(() -> M.sa_fill4((0, 0, 0, 0), 5))
    check(p, "a tuple is refused", e isa ArgumentError && occursin("Ref{NTuple{4, Int32}}", sprint(showerror, e)), true)
    check(p, "a Ref of another tuple is refused", raised(() -> M.sa_fill4(Ref((0, 0, 0, 0)), 5)) isa ArgumentError, true)
end

probe("overloads") do p
    # Each takes its own exact tuple, so a tuple reaches one of them.
    check(p, "int", Int(M.sa_pick(Cint.((1, 2)))), 1)
    check(p, "double", Int(M.sa_pick((1.0, 2.0))), 2)
    check(p, "Int64 reaches neither", raised(() -> M.sa_pick((1, 2))) isa MethodError, true)
end

probe("returned_arrays") do p
    # Returned by value: the tuple, the struct it was under `_struct`.
    o = M.sa_origin()
    check(p, "the tuple", o, (1.5, 2.5))
    check(p, "indexed and destructured", (o[2], ((x, y) = o; x)), (2.5, 1.5))
    check(p, "taken back by const&", Int(M.sa_pick(o)), 2)
    check(p, "in a vector of tuples", M.sa_vsum([o, (1.0, 1.0)]), 6.0)
    s = M.sa_origin_struct()
    check(p, "the struct", s isa M.array_double_2UL, true)
    check(p, "the struct, as a tuple", convert(P2, s), (1.5, 2.5))
    check(p, "the struct where a tuple is taken", M.sa_vsum([s, (1.0, 1.0)]), 6.0)
    # A vector of the struct the function rewrites takes back what it wrote.
    sv = [M.sa_origin_struct()]
    M.sa_vscale(sv, 2.0)
    check(p, "a vector of the struct, rewritten", sv, [M.array_double_2UL((3.0, 5.0)), M.array_double_2UL((2.0, -2.0))])
    # Returned by const&: a copy of the library's array, the address under `_ptr`.
    check(p, "read by const&", M.sa_basis(1), (0.0, 1.0, 0.0))
    check(p, "each row", [M.sa_basis(i) for i in 0:2], [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
    b = M.sa_basis_ptr(2)
    check(p, "the address", b isa Ptr{M.array_double_3UL}, true)
    check(p, "read through it", convert(NTuple{3, Cdouble}, unsafe_load(b)), (0.0, 0.0, 1.0))
    # Nested, returned and taken again.
    m = M.sa_identity3()
    check(p, "nested", m[3][3], 1.0)
    check(p, "taken by const&", M.sa_trace3(m), 3.0)
    check(p, "the nested struct", M.sa_identity3_struct() isa M.array_std_array_double_3UL_3UL, true)
    # A member is the struct's field, as it was.
    t = M.sa_tri_make(2.0)
    check(p, "a member", convert(NTuple{3, Cdouble}, t.w), (2.0, 4.0, 6.0))
    check(p, "the struct holding it", M.sa_tri_sum(Ref(t)), 19.0)
end

probe("not_a_fixed_array") do p
    # Named like one, and one more element than it counts: the compiler says
    # so, and its struct is the element.
    A = M.array_double_2U
    check(p, "its struct", M.sa_lookalike([A((1.0, 2.0), 0.5), A((0.0, 0.0), 1.0)]), 4.5)
    check(p, "no tuple", raised(() -> M.sa_lookalike([(1.0, 2.0)])) isa MethodError, true)
end

println("PROBE_DONE")
