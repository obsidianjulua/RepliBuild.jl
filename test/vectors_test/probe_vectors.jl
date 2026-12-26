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
    check(p, "enums as the wrapper's enum", M.vec_colors(), [M.Red, M.Green, M.Blue, M.Green])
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
end

compiled_refill(v, n) = (M.vec_refill(v, n); v)

# A reference that is not const: the function writes the caller's vector.
# C++ gets one built from the Julia vector, and what it left is written back.
probe("an_out_parameter") do p
    v = Cint[9, 9]
    M.vec_append(v, 5)
    check(p, "appended", v, Cint[9, 9, 5])
    # A result longer than what was passed, shorter, empty, large.
    M.vec_refill(v, 6)
    check(p, "a longer result", v, Cint[1, 2, 3, 4, 5, 6])
    M.vec_refill(v, 2)
    check(p, "a shorter result", v, Cint[1, 2])
    M.vec_clear(v)
    check(p, "an empty result", v, Cint[])
    M.vec_refill(v, BIG)
    check(p, "a large result", (length(v), v[end], sum(Int, v)), (BIG, BIG, sum(1:BIG)))
    # The caller's own vector is resized and overwritten, not replaced.
    w = Cint[]
    same = w
    M.vec_refill(w, 3)
    check(p, "the caller's own vector", (same === w, same), (true, Cint[1, 2, 3]))
    check(p, "compiled", compiled_refill(Cint[7], 4), Cint[1, 2, 3, 4])
    # A vector type the library names nowhere but at this parameter.
    q = UInt16[7, 7, 7, 7, 7, 7]
    M.vec_squares(q, 4)
    check(p, "a type named only here", q, UInt16[0, 1, 4, 9])
    # A Vector of another element type: converted in, and the result
    # converted back to its own type.
    x = [10, 20]
    M.vec_append(x, 30)
    check(p, "a Vector{Int}", (x, typeof(x)), ([10, 20, 30], Vector{Int}))
    a = Any[1, 2]
    M.vec_append(a, 3)
    check(p, "a Vector{Any}", (a, typeof(a)), (Any[1, 2, 3], Vector{Any}))
    f = Float64[1.0]
    M.vec_append(f, 2)
    check(p, "a Vector{Float64}", f, [1.0, 2.0])
    # An element that does not fit on the way in: before any C++ runs.
    big = [2^40]
    e = raised(() -> M.vec_append(big, 1))
    check(p, "an element that does not fit", (e isa InexactError, big), (true, [2^40]))
    # A result that does not fit the Julia vector's element type: an error
    # after the call, with the vector as it was.
    u = UInt8[1]
    e = raised(() -> M.vec_append(u, -5))
    check(p, "a result that does not fit", (e isa InexactError, u), (true, UInt8[1]))
    # What Julia cannot resize is refused before the call, and says what to pass.
    for bad in (1:3, view(Cint[1, 2, 3], 1:2))
        e = raised(() -> M.vec_append(bad, 1))
        (e isa ArgumentError && occursin("collect", e.msg)) || push!(p, "a $(typeof(bad)): $(e === nothing ? "no error" : typeof(e))")
    end
    check(p, "a tuple", raised(() -> M.vec_append((1, 2), 1)) isa MethodError, true)
    # A value comes back too, and records are written in place.
    path = [Pt(1, 1), Pt(2, 2), Pt(3, 3)]
    check(p, "the return value", Int(M.vec_reverse(path)), 3)
    check(p, "records", path, [Pt(3, 3), Pt(2, 2), Pt(1, 1)])
    d = Cint[1, 2, 3]
    check(p, "noexcept", (M.vec_drain(d), d), (6, Cint[]))
    # A Ref of a Julia vector is the vector.
    r = Cint[1]
    M.vec_append(Ref(r), 2)
    check(p, "a Ref of a Vector", r, Cint[1, 2])
    acc = Cint[]
    for i in 1:2000
        M.vec_append(acc, i)
        i % 500 == 0 && GC.gc()
    end
    check(p, "2000 appends", (length(acc), acc[end], sum(Int, acc)), (2000, 2000, sum(1:2000)))
end

probe("out_parameters_of_vectors_and_strings") do p
    out = Vector{Vector{Pt}}()
    M.vec_split([Pt(1, 2), Pt(3, 4)], out)
    check(p, "vectors of vectors", (out, typeof(out)), ([[Pt(1, 2)], [Pt(3, 4)]], Vector{Vector{Pt}}))
    M.vec_split(Pt[], out)
    check(p, "emptied", out, Vector{Pt}[])
    # What was in it is replaced: the inner vectors it held are not written.
    old = [[Pt(9, 9), Pt(8, 8)], [Pt(7, 7)], Pt[]]
    inner = old[1]
    M.vec_split([Pt(5, 5)], old)
    check(p, "replaced", (old, inner), ([[Pt(5, 5)]], [Pt(9, 9), Pt(8, 8)]))
    a = Any[]
    M.vec_split([Pt(1, 1)], a)
    check(p, "a Vector{Any}", a, Any[[Pt(1, 1)]])
    many = Vector{Vector{Pt}}()
    M.vec_split([Pt(i, -i) for i in 1:5000], many)
    check(p, "many paths", (length(many), many[5000]), (5000, [Pt(5000, -5000)]))
    words = ["ab", "cde"]
    M.vec_upper(words)
    check(p, "strings", words, ["AB", "CDE", "DONE"])
    e = raised(() -> M.vec_split([Pt(1, 1)], [Pt(1, 1)]))
    check(p, "points where vectors of points are written", e isa ArgumentError, true)
end

# A call that throws writes nothing back, and what was built for it is ended.
# What the C library has allocated and not freed, where it says (glibc's
# `mallinfo2`); `nothing` elsewhere.
struct MallInfo2
    arena::Csize_t; ordblks::Csize_t; smblks::Csize_t; hblks::Csize_t; hblkhd::Csize_t
    usmblks::Csize_t; fsmblks::Csize_t; uordblks::Csize_t; fordblks::Csize_t; keepcost::Csize_t
end
function allocated()
    Sys.islinux() || return nothing
    libc = Base.Libc.Libdl.dlopen("libc.so.6"; throw_error = false)
    libc === nothing && return nothing
    f = Base.Libc.Libdl.dlsym(libc, :mallinfo2; throw_error = false)
    f === nothing && return nothing
    GC.gc(); GC.gc()
    return Int(ccall(f, MallInfo2, ()).uordblks)
end
compiled_take_evens(v) = (M.vec_take_evens(v), v)
function refused_widen(n, f)
    k = 0
    for _ in 1:n
        u = UInt8[1]
        k += (raised(() -> f(u)) isa InexactError) && u == UInt8[1]
    end
    return k
end

# A function that writes one vector and returns an object by value: the
# return is made a Julia value before the vector is written back.
probe("an_out_parameter_and_a_return") do p
    v = Cint[1, 2, 3, 4, 5, 6]
    e = M.vec_take_evens(v)
    check(p, "the vector returned and the vector written", (e, v), (Cint[2, 4, 6], Cint[1, 3, 5]))
    check(p, "compiled", compiled_take_evens(Cint[1, 2]), (Cint[2], Cint[1]))
    x = [10, 11]
    h = M.vec_take_evens_held(x)
    check(p, "the object returned", (M.vec_sum(h), x), (10, [11]))
    wide = Cint[1]
    check(p, "both, where the result fits", (length(M.vec_widen(wide)), wide), (256, Cint[1, 1000]))
    # A result the caller's vector cannot hold: raised when the call has
    # returned, the vector as it was, and the object the function returned
    # ended. Written back before the return was made a Julia value, each
    # such call left the returned vector's 1024 bytes allocated.
    n = 5000
    refused_widen(200, M.vec_widen); refused_widen(200, M.vec_widen_held)
    before = allocated()
    check(p, "a result that does not fit", refused_widen(n, M.vec_widen), n)
    check(p, "and with the object held", refused_widen(n, M.vec_widen_held), n)
    after = allocated()
    if before === nothing
        println("NOTE allocation not measured: the C library does not say what is allocated")
    else
        per = (after - before) / 2n
        per < 256 || push!(p, "each refused call left $(round(per; digits = 1)) bytes allocated")
    end
end

probe("an_out_parameter_and_a_throw") do p
    v = Cint[4, 5]
    e = raised(() -> M.vec_refill_checked(v, -1))
    check(p, "the C++ exception", e !== nothing && occursin("out of range", sprint(showerror, e)), true)
    check(p, "the vector is as it was", v, Cint[4, 5])
    M.vec_refill_checked(v, 3)
    check(p, "written when the call returns", v, Cint[1, 2, 3])
    ok = true
    for i in 1:500
        ok &= raised(() -> M.vec_refill_checked(v, 1000)) !== nothing && v == Cint[1, 2, 3]
    end
    check(p, "500 throws", ok, true)
end

probe("two_out_parameters") do p
    a = Cint[1, 2, 3]
    b = Cint[9]
    M.vec_exchange(a, b)
    check(p, "both written", (a, b), (Cint[9], Cint[1, 2, 3]))
    # One Julia vector at both: C++ would see one object, a wrapper two
    # copies. Refused before anything is built, the vector as it was.
    e = raised(() -> M.vec_exchange(a, a))
    check(p, "one vector twice", (e isa ArgumentError, a), (true, Cint[9]))
    e = raised(() -> M.vec_exchange(a, Ref(a)))
    check(p, "and behind a Ref", e isa ArgumentError, true)
    # One vector read and written in one call: the function reads a copy made
    # before the call (C++ itself would have emptied it first).
    v = Cint[1, 2]
    M.vec_mirror(v, v)
    check(p, "read and written", v, Cint[1, 1, 2, 2])
    # A C++ object at one and a Julia vector at the other.
    h = M.vec_iota_held(3)
    M.vec_exchange(h, b)
    check(p, "an object and a vector", (M.vec_sum(h), b), (6, Cint[1, 2, 3]))
    # One C++ object at both is one object, as in C++.
    M.vec_exchange(h, h)
    check(p, "one object twice", M.vec_sum(h), 6)
end

# What such a position took before still passes, and is written where it is.
probe("out_parameter_objects") do p
    h = M.vec_iota_held(3)
    M.vec_append(h, 40)
    M.vec_append(Ref(h), 2)
    check(p, "the held object", M.vec_sum(h), 48)
    poly = M.vec_shared_poly()
    M.vec_Poly_set(poly, [Pt(1, 1), Pt(2, 2)])
    n = M.vec_reverse(M.vec_Poly_points_writable(poly))
    check(p, "the library's own vector, by its address", (Int(n), M.vec_Poly_points(poly)), (2, [Pt(2, 2), Pt(1, 1)]))
end

probe("out_parameter_overloads") do p
    # One that reads and one that writes, under one name: a Julia vector
    # reaches the one that writes, as a vector that is not const does in C++.
    t = Cint[1, 2, 3]
    check(p, "the one that writes", (M.vec_tally(t), t), (2006, Cint[1, 2, 3, 6]))
    check(p, "one method", length(methods(M.vec_tally)), 1)
    # A pointer beside an array the function writes: the vector is the
    # pointer's, as it was, and the object reaches the array's.
    q = Cint[1, 2]
    check(p, "the pointer's", (M.vec_place(q), q), (10, Cint[101, 2]))
    check(p, "the array's, as an object", M.vec_place(M.vec_iota_held(2)), 23)
    # A reference to a class beside a vector, with the same vector after it
    # in both: each takes its own, and the last is written in both.
    log = Cint[]
    pt = Ref(Pt(1, 1))
    check(p, "the class's", (M.vec_route(pt, log), pt[].x, log), (1, 2, Cint[1]))
    path = [Pt(0, 0)]
    check(p, "the vector's", (M.vec_route(path, log), path, log), (2, [Pt(0, 0), Pt(9, 9)], Cint[1, 2]))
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
    # What says nothing of which one it is for calls neither, and a vector Julia
    # holds goes to the one that takes its type.
    for x in (C_NULL, Any[], Real[1])
        e = raised(() -> M.vec_kind_of(x))
        check(p, "a $(typeof(x)) names both", e isa ErrorException && occursin("None of them is called", e.msg), true)
    end
    check(p, "a held vector", M.vec_kind_of(M.std_vector_double([1.0])), 201)
    # A pointer beside an array of the same elements: the vector is the
    # pointer's, as it was.
    check(p, "the pointer's", M.vec_pick(Cint[7, 8]), 17)
    h = M.vec_iota_held(3)
    check(p, "the array's, as an object", M.vec_pick(h), 23)
end

probe("not_arrays") do p
    # A Julia vector is refused, and the object still passes.
    for (f, v) in (("sum_long", Float64[1.0]),
                   ("block_size", Cint[1]))
        e = raised(() -> lib(f)(v))
        e isa MethodError || push!(p, "$f took a $(typeof(v)): $(e === nothing ? "no error" : typeof(e))")
    end
    # Bits have no address, and are copied by their values.
    bits = Bool[]; M.vec_set_bits(bits, 3)
    check(p, "vector<bool>& is written back", length(bits), 3)
    check(p, "vector<bool> takes a Vector{Bool}", Int(M.vec_count_true(Bool[true, false])), 1)
    b = M.vec_bits_held(5)
    check(p, "vector<bool> as the object", b isa RepliBuild.CxxObjects.Owned, true)
    check(p, "and passes", Int(M.vec_count_true(b)), 5)
    check(p, "vector<bool> as a value", M.vec_bits(5), fill(true, 5))
    before = M.vec_live_tokens()
    ts = M.vec_tokens(3)
    check(p, "what is not plain data is a held copy each", (length(ts), M.vec_live_tokens() - before), (3, 3))
    check(p, "and they pass", Int(M.vec_count_tokens(ts)), 3)
    foreach(RepliBuild.release!, ts)
    t = M.vec_tokens_held(3)
    check(p, "the vector itself is the object", t isa RepliBuild.CxxObjects.Owned, true)
    check(p, "and passes", (Int(M.vec_count_tokens(t)), M.vec_live_tokens() - before), (3, 3))
    RepliBuild.release!(t)
    check(p, "ended once", M.vec_live_tokens() - before, 0)
end

println("PROBE_DONE")
