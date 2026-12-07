# Subprocess probe for test_vectors_live.jl: a Julia vector where C++ takes or
# returns a `std::vector`, called from Julia through the wrapper of
# vectors_test. An array built or read wrong is a read through a bad pointer,
# so this runs in a child. Prints one "PROBE <case>: PASS|FAIL …" line each,
# then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_vectors.jl <wrapper_path> [jit|aot]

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
# A function whose signature names std::string has libstdc++'s ABI tag in its
# symbol, and in its Julia name; libc++ has no tag.
lib(name) = getfield(M, isdefined(M, Symbol("vec_", name)) ? Symbol("vec_", name) : Symbol("vec_", name, "_abi_cxx11"))

if mode == "aot"
    # Every thunk is an address resolved at load: these calls go through the
    # thunks library the wrap compiled, not through the JIT.
    probe("aot_thunks_resolved") do p
        slots = M._THUNK_SLOTS
        unresolved = [sym for (slot, sym) in slots if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("iota", s[2]), slots) || push!(p, "no slot for iota")
    end
end

const Pt = M.Pt
const BIG = 200_000

# Calls made from compiled functions, not only at top level: a pointer taken
# from something no longer rooted is right at top level and garbage here.
compiled_sum(v) = M.vec_sum(v)
compiled_iota(n) = M.vec_iota(n)
compiled_area(path) = M.vec_twice_area(path)
function compiled_round_trip(n)
    total = 0
    for i in 1:n
        v = M.vec_iota(i % 50)
        total += M.vec_sum(v) + length(v)
    end
    return total
end

probe("a_vector_by_reference") do p
    check(p, "a Vector{Cint}", M.vec_sum(Cint[1, 2, 3]), 6)
    check(p, "empty", M.vec_sum(Cint[]), 0)
    big = Cint.(1:BIG)
    check(p, "large", M.vec_sum(big), sum(Int, big))
    # Another element type is converted first, as `convert(Vector{Cint}, v)` converts.
    check(p, "a Vector{Int}", M.vec_sum([1, 2, 3, 4]), 10)
    check(p, "a range", M.vec_sum(1:100), 5050)
    check(p, "a view", M.vec_sum(view(Cint[9, 1, 2, 3, 9], 2:4)), 6)
    check(p, "a Vector{Any}", M.vec_sum(Any[1, 0x02, Int8(3)]), 6)
    check(p, "an empty Vector{Any}", M.vec_sum(Any[]), 0)
    # An element that does not fit is the conversion's error, before any C++ runs.
    e = raised(() -> M.vec_sum([1, 2^40]))
    check(p, "an element that does not fit", e isa InexactError, true)
    e = raised(() -> M.vec_sum([1.5]))
    check(p, "a fraction", e isa InexactError, true)
    e = raised(() -> M.vec_sum(["a"]))
    check(p, "a string for an int", e isa Exception, true)
    # No vector at all is refused as before.
    e = raised(() -> M.vec_sum(3))
    check(p, "a number", e isa MethodError, true)
    # C++ gets a copy: the elements it reads are not the caller's memory, and
    # the caller's vector is as it was.
    v = Cint[5, 6, 7]
    there = M.vec_where(v)
    check(p, "a copy", GC.@preserve(v, there != pointer(v)), true)
    check(p, "the caller's vector", v, Cint[5, 6, 7])
    # doubles, bytes, pointers, a noexcept function
    check(p, "doubles", M.vec_mean([1.0, 2.0, 6.0]), 3.0)
    check(p, "doubles from ints", M.vec_mean([1, 2, 6]), 3.0)
    check(p, "no doubles", M.vec_mean(Float64[]), 0.0)
    check(p, "bytes", M.vec_sum_bytes(UInt8[250, 5, 1]), 256)
    check(p, "bytes from a string's", M.vec_sum_bytes(codeunits("AB")), 131)
    check(p, "pointers", M.vec_count_null([C_NULL, Ptr{Cvoid}(8), C_NULL]), 2)
    check(p, "two arrays and a number", M.vec_both(Cint[1, 2], 10, [3, 4]), 37)
    # A C++ exception from the call comes back as an error, and the copy is ended.
    e = raised(() -> M.vec_at(Cint[1, 2], 5))
    check(p, "a C++ exception", e !== nothing, true)
    check(p, "in range", M.vec_at(Cint[1, 2], 1), 2)
    # From compiled code, with collections between.
    check(p, "compiled", compiled_sum(Cint[4, 5]), 9)
    ok = true
    for i in 1:2000
        ok &= compiled_sum(collect(Cint, 1:(i % 40))) == sum(1:(i % 40))
        i % 500 == 0 && GC.gc()
    end
    check(p, "2000 calls", ok, true)
end

probe("a_vector_by_value") do p
    v = Cint[1, 2, 3]
    check(p, "a Vector", M.vec_sum_value(v), 6)
    # The function emptied its own copy.
    check(p, "the caller's vector", v, Cint[1, 2, 3])
    check(p, "twice", (M.vec_sum_value(v), M.vec_sum_value(v)), (6, 6))
    check(p, "empty", M.vec_sum_value(Cint[]), 0)
    check(p, "converted", M.vec_sum_value(1:10), 55)
    check(p, "large", M.vec_sum_value(Cint.(1:BIG)), sum(1:BIG))
    # An rvalue reference: the function takes what it is given; that is the copy.
    w = Cint[7, 8]
    check(p, "moved from", M.vec_sum_moved(w), 15)
    check(p, "the caller's vector after a move", w, Cint[7, 8])
end

probe("records") do p
    sq = [Pt(0, 0), Pt(10, 0), Pt(10, 10), Pt(0, 10)]
    check(p, "a square", M.vec_twice_area(sq), 200)
    check(p, "compiled", compiled_area(sq), 200)
    check(p, "no points", M.vec_twice_area(Pt[]), 0)
    check(p, "a Vector{Any} of points", M.vec_twice_area(Any[Pt(0, 0), Pt(4, 0), Pt(0, 3)]), 12)
    n = 50_000
    ring = [Pt(round(Int, 1000cos(2pi * k / n)), round(Int, 1000sin(2pi * k / n))) for k in 0:n-1]
    check(p, "a large polygon", abs(M.vec_twice_area(ring) / 2 - pi * 1e6) < 2e4, true)
    e = raised(() -> M.vec_twice_area([(0, 0), (1, 1)]))
    check(p, "tuples are no points", e isa Exception, true)
    # Through a member function, and read back by reference.
    poly = M.vec_shared_poly()
    M.vec_Poly_set(poly, sq)
    check(p, "set", Int(M.vec_Poly_size(poly)), 4)
end

probe("vectors_of_vectors") do p
    paths = [[Pt(0, 0), Pt(1, 0)], Pt[], [Pt(2, 2), Pt(3, 3), Pt(4, 4)]]
    check(p, "points", Int(M.vec_count_points(paths)), 5)
    check(p, "no paths", Int(M.vec_count_points(Vector{Pt}[])), 0)
    check(p, "a Vector{Any} of vectors", Int(M.vec_count_points(Any[[Pt(1, 1)], Pt[]])), 1)
    many = [[Pt(i, j) for j in 1:(i % 7)] for i in 1:5000]
    check(p, "many paths", Int(M.vec_count_points(many)), sum(i % 7 for i in 1:5000))
    cube = [[[1, 2], [3]], [[4, 5, 6]], Vector{Int}[]]
    check(p, "three levels", M.vec_sum_deep(cube), 21)
    e = raised(() -> M.vec_count_points([Pt(0, 0)]))
    check(p, "points where vectors of points go", e isa ArgumentError, true)
end

probe("strings") do p
    words = ["ab", "", "a word longer than the buffer a short string keeps inside itself"]
    check(p, "words", Int(M.vec_total_chars(words)), sum(sizeof, words))
    check(p, "no words", Int(M.vec_total_chars(String[])), 0)
    check(p, "substrings", Int(M.vec_total_chars(split("one two three"))), 11)
    check(p, "a NUL inside", Int(M.vec_total_chars(["a\0b"])), 3)
    e = raised(() -> M.vec_total_chars([1, 2]))
    check(p, "numbers are no strings", e isa ArgumentError, true)
end

probe("enums") do p
    check(p, "the enum's values", M.vec_count_color([M.Green, M.Red, M.Green], M.Green), 2)
    check(p, "integers", M.vec_count_color(Cint[5, 0, 5, 5], M.Green), 3)
end

probe("returned_by_value") do p
    v = M.vec_iota(5)
    check(p, "a Vector", (v, typeof(v)), (Cint[1, 2, 3, 4, 5], Vector{Cint}))
    check(p, "empty", M.vec_iota(0), Cint[])
    big = M.vec_iota(BIG)
    check(p, "large", (length(big), big[end], sum(Int, big)), (BIG, BIG, sum(1:BIG)))
    check(p, "compiled", compiled_iota(3), Cint[1, 2, 3])
    # The vector is Julia's own: it outlives the call and can be changed.
    push!(v, 6)
    check(p, "Julia's own", M.vec_sum(v), 21)
    sq = M.vec_square(7)
    check(p, "records", (sq, typeof(sq)), ([Pt(0, 0), Pt(7, 0), Pt(7, 7), Pt(0, 7)], Vector{Pt}))
    check(p, "and back", M.vec_twice_area(M.vec_square(7)), 98)
    check(p, "doubles, noexcept", M.vec_halves(4), [0.0, 0.5, 1.0, 1.5])
    check(p, "bytes", M.vec_bytes(3), UInt8[250, 251, 252])
    check(p, "enums as their integers", M.vec_colors(), Cint[0, 5, -2, 5])
    g = M.vec_grid(3, 2)
    check(p, "vectors of vectors", (typeof(g), length.(g), g[3][4]), (Vector{Vector{Pt}}, [2, 3, 4], Pt(2, 3)))
    check(p, "no rows", M.vec_grid(0, 5), Vector{Pt}[])
    check(p, "and back", Int(M.vec_count_points(M.vec_grid(40, 3))), sum(3 + r for r in 0:39))
    w = lib("words")(4)
    check(p, "strings", (typeof(w), w), (Vector{String}, ["", "b"^9, "c"^18, "d"^27]))
    # Many calls from compiled code, with collections between: each C++
    # vector is ended when its elements have been copied.
    check(p, "500 round trips", compiled_round_trip(500), sum((i % 50) * ((i % 50) + 1) ÷ 2 + i % 50 for i in 1:500))
    GC.gc()
end

probe("the_object_held") do p
    # What the function returned before a wrapper read arrays: the C++ object.
    h = M.vec_iota_held(4)
    check(p, "an object", h isa RepliBuild.CxxObjects.Owned, true)
    # It goes where the type is taken, by reference, by value and as an out-parameter.
    check(p, "by reference", M.vec_sum(h), 10)
    check(p, "by value", (M.vec_sum_value(h), M.vec_sum_value(h)), (10, 10))
    M.vec_append(h, 40)
    check(p, "the library grew it", M.vec_sum(h), 50)
    check(p, "a Ref of it", M.vec_sum(Ref(h)), 50)
    RepliBuild.release!(h)
    check(p, "released", raised(() -> M.vec_sum(h)) isa ArgumentError, true)
    # A Ref of a Julia vector passes as the vector: how a returned container
    # was passed by reference while it was its bytes.
    check(p, "a Ref of a Julia vector", M.vec_sum(Ref(M.vec_iota(4))), 10)
    # An out-parameter takes no Julia vector: the library would write a copy.
    check(p, "an out-parameter", raised(() -> M.vec_append(Cint[1], 2)) isa MethodError, true)
end

probe("returned_by_reference") do p
    poly = M.vec_shared_poly()
    pts = [Pt(1, 2), Pt(3, 4), Pt(5, 6)]
    M.vec_Poly_set(poly, pts)
    got = M.vec_Poly_points(poly)
    check(p, "a Vector", (got, typeof(got)), (pts, Vector{Pt}))
    # A copy: a later change to the library's vector does not reach it.
    M.vec_Poly_set(poly, Pt[])
    check(p, "a copy", (got, M.vec_Poly_points(poly)), (pts, Pt[]))
    M.vec_Poly_set(poly, pts)
    check(p, "noexcept", M.vec_Poly_points_quiet(poly), pts)
    # The address is still there, and is the library's own object.
    a = M.vec_Poly_points_ptr(poly)
    check(p, "the address", (a isa Ptr, a == M.vec_Poly_points_address(poly)), (true, true))
    # ...which goes back where a vector is taken, and is written through as before.
    check(p, "the address, passed on", M.vec_twice_area(a), M.vec_twice_area(pts))
    # Not read: a reference the caller may write through, and a pointer.
    for f in ("Poly_points_writable", "Poly_points_address")
        r = lib(f)(poly)
        r isa Ptr || push!(p, "$f: got a $(typeof(r))")
    end
    names = lib("names")()
    check(p, "strings", names, ["alpha", "", "a name that is longer than a short string's own buffer"])
end

probe("overloads") do p
    # Told apart by what the vector holds.
    check(p, "ints", M.vec_kind_of(Cint[1, 2]), 102)
    check(p, "doubles", M.vec_kind_of([1.0, 2.0, 3.0]), 203)
    check(p, "by value, ints", M.vec_scale(Cint[1, 2]), 8)
    check(p, "by value, longs", M.vec_scale([1, 2]), 16)
    # No conversion picks between them: another element type is no method.
    check(p, "neither", raised(() -> M.vec_kind_of(Float32[1])) isa MethodError, true)
    # A pointer beside an array of the same elements: the vector is the
    # pointer's, as it was.
    check(p, "the pointer's", M.vec_pick(Cint[7, 8]), 17)
    h = M.vec_iota_held(3)
    check(p, "the array's, as an object", M.vec_pick(h), 23)
end

probe("not_arrays") do p
    # A Julia vector is refused, and the object still passes.
    for (f, v) in (("count_true", Bool[true, false]), ("count_tokens", Any[]), ("sum_long", Float64[1.0]),
                   ("block_size", Cint[1]), ("deque_size", Cint[1]))
        e = raised(() -> lib(f)(v))
        e isa MethodError || push!(p, "$f took a $(typeof(v)): $(e === nothing ? "no error" : typeof(e))")
    end
    b = M.vec_bits(5)
    check(p, "vector<bool> is the object", b isa RepliBuild.CxxObjects.Owned, true)
    check(p, "and passes", Int(M.vec_count_true(b)), 5)
    before = M.vec_live_tokens()
    t = M.vec_tokens(3)
    check(p, "a vector of what is not plain data is the object", t isa RepliBuild.CxxObjects.Owned, true)
    check(p, "and passes", (Int(M.vec_count_tokens(t)), M.vec_live_tokens() - before), (3, 3))
    RepliBuild.release!(t)
    check(p, "ended once", M.vec_live_tokens() - before, 0)
end

println("PROBE_DONE")
