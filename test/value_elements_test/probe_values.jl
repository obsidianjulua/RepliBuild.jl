# Subprocess probe for test_value_elements_live.jl: Julia vectors where C++ takes and
# returns containers whose elements have no address (`std::vector<bool>`), called through
# the wrapper of value_elements_test. Prints one "PROBE <case>: PASS|FAIL …" line each,
# then PROBE_DONE. With the mode `table`, one "CALL <function> <argument>: <answer>" line
# per overload and kind of argument instead, for the wrapper of a build that did not ask
# the question and for this one.
# Run: julia --project=<RepliBuild> probe_values.jl <wrapper_path> [jit|aot|table]

using RepliBuild

wrapper = ARGS[1]
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"
const M = include(wrapper)
const Owned = RepliBuild.CxxObjects.Owned

function lib(name)
    s = Symbol("ve_", name)
    isdefined(M, s) && return getfield(M, s)
    # (The tag of a function whose type names std::string goes before the wrapper's own ending.)
    m = match(r"^(.*?)(_held|_ptr)?$", name)
    return getfield(M, Symbol("ve_", m.captures[1], "_abi_cxx11", something(m.captures[2], "")))
end
record() = lib("record")()
raised(f) = try f(); nothing catch e; e end
words(e) = first(replace(sprint(showerror, e), '\n' => " "), 300)

if mode == "table"
    # (Without the question a returned one is the object, and so is what `<name>_held` gives with it.)
    either(name, plain) = isdefined(M, Symbol("ve_", name)) ? lib(name) : lib(plain)
    (HELD, KEPT) = (either("make_held", "make"), either("kept_ptr", "kept"))
    LASTING = [true, false, true]
    # What each overload set does with each kind of argument: which function ran and what
    # it received, or that no call was made.
    # (Each made anew for its call: some functions write what they are given.)
    arguments = Pair{String,Any}[
        "Vector{Bool}" => () -> [true, false, true], "BitVector" => () -> BitVector([1, 0, 1]), "a view" => () -> view([true, false, true], 1:2),
        "Vector{Int64}" => () -> [1, 0], "Vector{Int32}" => () -> Int32[1, 0], "Vector{UInt8}" => () -> UInt8[1, 0],
        "Vector{Cchar}" => () -> Cchar[1, 0], "Bool[]" => () -> Bool[], "Int32[]" => () -> Int32[], "Any[]" => () -> Any[],
        "Vector{Any}" => () -> Any[true], "a tuple" => () -> (true, false), "held" => () -> HELD(3),
        "Ref(held)" => () -> Ref(HELD(3)), "Ref(vector)" => () -> Ref([true, false, true]), "kept_ptr" => () -> KEPT(),
        "Ptr{Bool}" => () -> pointer(LASTING), "Ref{Bool}" => () -> Ref(true), "C_NULL" => () -> C_NULL, "Int" => () -> 5,
        "Bool" => () -> true, "String" => () -> "text"]
    # Not made: an address that is no container's, where only the caller's word says what it is.
    unsafe = Set([(f, a) for f in ("o_int", "o_char", "o_uchar", "o_list", "o_span", "o_num", "o_twin", "o_deque", "take", "take_value", "flip")
                  for a in ("Ptr{Bool}", "C_NULL", "Ref{Bool}")])
    union!(unsafe, [("o_ptr", "C_NULL"), ("o_ptr", "Ref{Bool}"), ("o_void", "Ptr{Bool}"), ("o_void", "C_NULL"), ("o_void", "Ref{Bool}"),
                    ("o_twin", "kept_ptr"), ("flip", "kept_ptr")])
    for f in ("o_int", "o_char", "o_uchar", "o_ptr", "o_list", "o_span", "o_deque", "o_num", "o_void", "o_twin", "take", "take_value", "flip"),
        (name, x) in arguments
        (f, name) in unsafe && continue
        answer = try
            r = lib(f)(x())
            string(r, " ", f == "flip" ? "" : record())
        catch e
            "error"
        end
        println("CALL $f $name: ", replace(answer, '\n' => " "))
        flush(stdout)
    end
    # A list or a view beside a `std::vector` of objects, of strings, of vectors.
    obj(n) = lib("make_obj")(n)
    kinds = ["objs" => (() -> [obj(1), obj(2)], () -> (obj(1), obj(2))),
             "words" => (() -> ["a", "b"], () -> ("a", "b")),
             "introws" => (() -> [[1, 2], [3]], () -> ([1, 2], [3]))]
    for (f, kind) in ("p_objlist" => 1, "p_objspan" => 1, "p_words" => 2, "p_rows" => 3, "p_mixed" => 1)
        (what, (vector, tuple)) = kinds[kind]
        held = lib("make_" * what * "_held")
        ptr = lib("kept_" * what * "_ptr")
        for (name, x) in ("a vector" => vector, "a tuple" => tuple, "Vector{Any}" => () -> Any[vector()...], "Any[]" => () -> Any[],
                          "Vector{Int32}" => () -> Int32[4, 5], "ints in a tuple" => () -> (4, 5), "Ref(vector)" => () -> Ref(vector()),
                          "held" => held, "Ref(held)" => () -> Ref(held()), "typed pointer" => ptr,
                          "untyped pointer" => () -> Ptr{Cvoid}(ptr()), "Int" => () -> 5)
            answer = try string(lib(f)(x()), " ", record()) catch; "error" end
            println("CALL $f $name: ", replace(answer, '\n' => " "))
            flush(stdout)
        end
    end
    println("PROBE_DONE")
    exit(0)
end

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
check(p, what, got, want) = (isequal(got, want) && typeof(got) == typeof(want)) ||
    push!(p, "$what: got $(repr(got))::$(typeof(got)), want $(repr(want))::$(typeof(want))")
refused(p, what, f, T, text) = (e = raised(f); (e isa T && occursin(text, words(e))) || push!(p, "$what: $(e === nothing ? "no error" : words(e))"))

pattern(n) = Bool[i % 3 == 0 || i % 7 == 2 for i in 0:n-1]
bits(v) = join(Int.(v))
const SIZES = (0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1000)

if mode == "aot"
    probe("aot_thunks_resolved") do p
        unresolved = [sym for (slot, sym) in M._THUNK_SLOTS if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
    end
end

probe("returned") do p
    for n in SIZES
        check(p, "$n by value", lib("make")(n), pattern(n))
    end
    check(p, "by const&", lib("kept")(), Bool[1, 1, 0])
    h = lib("make_held")(65)
    h isa Owned || push!(p, "make_held gave a $(typeof(h))")
    check(p, "the held one passes", (lib("take")(h), record()), (Int32(count(pattern(65))), "const&:" * bits(pattern(65))))
    lib("kept_ptr")() isa Ptr || push!(p, "kept_ptr gives no pointer")
end

probe("given") do p
    for n in SIZES, (what, v) in (("Vector", pattern(n)), ("BitVector", BitVector(pattern(n))))
        check(p, "$what of $n", (lib("take")(v), record()), (Int32(count(v)), "const&:" * bits(v)))
        check(p, "$what of $n by value", (lib("take_value")(v), record()), (Int32(count(v) + 1), "value:" * bits(v) * "1"))
        check(p, "$what of $n by &&", (lib("take_rvalue")(v), record()), (Int32(count(v)), "&&:" * bits(v)))
        check(p, "$what of $n, noexcept", lib("quiet")(v), Int32(n))
        length(v) == n || push!(p, "the caller's $what of $n was changed")
    end
    check(p, "a view", (lib("take")(view(pattern(70), 2:69)); record()), "const&:" * bits(pattern(70)[2:69]))
    check(p, "a comprehension of comparisons", (lib("take")([1, 5, 2] .> 1); record()), "const&:011")
    check(p, "integers that are 0 and 1", (lib("take")([1, 0, 1]); record()), "const&:101")
    refused(p, "an integer that is neither", () -> lib("take")([1, 2]), InexactError, "Bool(2)")
    refused(p, "a number", () -> lib("take")(5), Union{ArgumentError,MethodError}, "")
end

probe("written") do p
    for n in SIZES, T in (Vector{Bool}, BitVector)
        v = T(pattern(n))
        r = lib("flip")(v)
        check(p, "$T of $n", v, T(vcat(.!pattern(n), true)))
        r === nothing || push!(p, "flip returned a $(typeof(r))")
    end
    v = trues(100); lib("clear")(v)
    check(p, "emptied", v, falses(0))
    w = BitVector([true, false])
    check(p, "with a return beside it", (lib("flip_and_count")(w), w), (Bool[1, 0], BitVector([0, 1])))
    i = [1, 0]; lib("flip")(i)
    check(p, "a vector of integers", i, [0, 1, 1])
    u = BitVector([true, false])
    raised(() -> lib("flip_then_throw")(u)) === nothing && push!(p, "nothing thrown")
    check(p, "after a throw", u, BitVector([1, 0]))
    refused(p, "a view", () -> lib("flip")(view([true, false], 1:1)), ArgumentError, "`Vector`")
    (a, b) = (falses(9), Bool[])
    lib("two_out")(a, b)
    check(p, "two of them", (a, b), (trues(2), Bool[0, 0, 0]))
    refused(p, "one at both", () -> lib("two_out")(a, a), ArgumentError, "Pass two")
    h = lib("make_held")(2); lib("flip")(h)
    check(p, "a held one, where it is", collect(RepliBuild.elements(h)), convert(Vector{Bool}, vcat(.!pattern(2), true)))
end

probe("inside_others") do p
    check(p, "rows returned", lib("make_rows")(), [pattern(3), Bool[], pattern(65)])
    check(p, "rows given", (lib("take_rows")([[true], BitVector([0, 1]), Bool[]]), record()), (Int32(3), "rows:1:01:"))
    check(p, "a map returned", lib("make_named")(), Dict{Int32,Vector{Bool}}(2 => pattern(4), -1 => Bool[]))
    check(p, "a map given", (lib("take_named")(Dict(2 => BitVector([1, 0]), 1 => Bool[])), record()), (Int32(2), "named:1=:2=10"))
    check(p, "an optional returned", (lib("make_maybe")(true), lib("make_maybe")(false)), (pattern(5), nothing))
    check(p, "an optional given", (lib("take_maybe")(BitVector([1, 0])); record()), "some:10")
    check(p, "an empty optional", (lib("take_maybe")(nothing); record()), "none")
end

probe("members") do p
    x = lib("new_holder")()
    check(p, "read", RepliBuild.member(x, :flags), Bool[1, 0, 1])
    check(p, "read in a vector", RepliBuild.member(x, :rows), [Bool[1], Bool[0, 1]])
    RepliBuild.setmember!(x, :flags, BitVector(pattern(65)))
    check(p, "written", lib("Holder_shown")(x), bits(pattern(65)) * "/1/01")
    RepliBuild.setmember!(x, :rows, [trues(2)])
    RepliBuild.setmember!(x, :flags, Bool[])
    check(p, "written in a vector", lib("Holder_shown")(x), "/11")
    check(p, "what is beside it", (RepliBuild.member(x, :id), RepliBuild.member(x, :after)), (Int32(7), Int32(9)))
    e = RepliBuild.elements(x, :rows)
    check(p, "elements of one inside", collect(e[1]), Bool[1, 1])
    lib("delete_holder")(x)
end

probe("in_place") do p
    h = lib("make_held")(130)
    e = RepliBuild.elements(h)
    e isa AbstractVector{Bool} || push!(p, "elements is a $(typeof(e))")
    check(p, "length", length(e), 130)
    check(p, "by index", [e[i] for i in eachindex(e)], pattern(130))
    check(p, "all at once", collect(e), pattern(130))
    check(p, "in a loop", [x for x in e], pattern(130))
    check(p, "sum", count(e), count(pattern(130)))
    refused(p, "past the end", () -> e[131], BoundsError, "")
    refused(p, "before the start", () -> e[0], BoundsError, "")
    refused(p, "written", () -> (e[1] = false), ArgumentError, "Change a copy")
    lib("clear")(h)
    check(p, "after the library emptied it", (length(e), collect(e)), (0, Bool[]))
    q = lib("library_flags")()
    check(p, "the library's own, by its address", collect(RepliBuild.elements(q)), lib("kept")())
    lib("set_kept")(trues(3))
    check(p, "...after the library changed it", collect(RepliBuild.elements(q)), Bool[1, 1, 1])
end

probe("one_that_lasts") do p
    v = M.std_vector_bool(BitVector(pattern(200)))
    lib("keep")(v)
    GC.gc()
    check(p, "kept", (GC.@preserve v (lib("kept_count")(), record())), (Int32(count(pattern(200))), "kept:" * bits(pattern(200))))
    lib("flip")(v)
    check(p, "written where it is", (GC.@preserve v (lib("kept_count")(); record())), "kept:" * bits(.!pattern(200)) * "1")
    check(p, "an empty one", length(RepliBuild.elements(M.std_vector_bool())), 0)
    RepliBuild.release!(v)
    raised(() -> lib("take")(v)) isa ArgumentError || push!(p, "a released one was passed")
end

probe("the_librarys_own") do p
    live() = Int(lib("live_bitsets")())
    before = live()
    for n in SIZES
        check(p, "returned, $n", lib("make_bitset")(n), pattern(n))
        check(p, "given, $n", (lib("take_bitset")(BitVector(pattern(n))); record()), "bitset:" * bits(pattern(n)))
        check(p, "by value, $n", (lib("take_bitset_value")(pattern(n)); record()), "bitset value:" * bits(pattern(n)) * "1")
        v = BitVector(pattern(n)); lib("flip_bitset")(v)
        check(p, "written, $n", v, BitVector(.!pattern(n)))
    end
    check(p, "every one ended", live() - before, 0)
    check(p, "a set returned", lib("make_members")(), Set{Int32}([3, 64, 200]))
    check(p, "a set given", lib("take_members")(Set([1, 63, 64, 255])), Int32(383))
    check(p, "a set in place", (s = RepliBuild.elements(lib("make_members_held")()); (length(s), sort(collect(s)))), (3, Int32[3, 64, 200]))
    refused(p, "one the set refuses", () -> lib("take_members")(Set([300])), ErrorException, "threw a C++ exception")
    check(p, "one that keeps what it is given", lib("take_latch")([1, 2]), Int32(3))
    refused(p, "one that keeps something else", () -> lib("take_latch")([1, -2]), ErrorException, "does not hold them")
end

probe("look_alikes") do p
    # References: the elements have addresses, as they had.
    check(p, "a range of references", (lib("make_plain")(), lib("take_plain")([true, false]), record()), (Bool[1, 0], Int32(1), "plain:10"))
    c = lib("make_countdown")(4)
    c isa Union{AbstractVector,AbstractSet} && push!(p, "a range that computes what it gives came back as a $(typeof(c))")
    check(p, "...and passes", lib("take_countdown")(c isa Owned ? c : Ref(c)), Int32(10))
    raised(() -> lib("take_countdown")([1, 2])) === nothing && push!(p, "a vector was taken for a Countdown")
end

probe("many_times") do p
    v = BitVector(pattern(500))
    for i in 1:3000
        lib("make")(300) == pattern(300) || (push!(p, "a wrong return at $i"); break)
        lib("take")(v)
        i % 500 == 0 && GC.gc()
    end
end

println("PROBE_DONE")
