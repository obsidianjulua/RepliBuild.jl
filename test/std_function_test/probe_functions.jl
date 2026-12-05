# Subprocess probe for test_std_function_live.jl: a Julia function where C++
# takes a std::function, through the wrapper of std_function_test, as a user
# would call it. A function C++ keeps is called after the call that passed it
# returned, and from other threads: a wrong lifetime is a use after free and a
# wrong thread state a hang, so this runs in a child. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_functions.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)
const CF = RepliBuild.CxxFunctions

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
collect_all() = (for _ in 1:4; GC.gc(true); end; nothing)
# Every function C++ has let go of is let go of here too, and collected.
settle() = (collect_all(); CF.sweep(); collect_all())

struct Boom <: Exception
    n::Int
end

twice(x::Cint)::Cint = 2x
struct Adder            # callable, and not a Function
    k::Int
end
(a::Adder)(x) = x + a.k

probe("called_during_the_call") do p
    check(p, "a named function by value", M.fnl_apply_value(twice, 21), 42)
    check(p, "a named function by const&", M.fnl_apply_ref(twice, 21), 42)
    check(p, "a named function by &&", M.fnl_apply_rvalue(twice, 21), 42)
    k = 100
    check(p, "a closure by value", M.fnl_apply_value(x -> x + k, 1), 101)
    check(p, "a closure by const&", M.fnl_apply_ref(x -> x + k, 2), 102)
    check(p, "a closure by &&", M.fnl_apply_rvalue(x -> x + k, 3), 103)
    check(p, "a callable object", M.fnl_apply_ref(Adder(7), 3), 10)
    check(p, "a type", M.fnl_apply_ref(Cint, 9), 9)
end

probe("signatures") do p
    n = Ref(0)
    check(p, "void()", (M.fnl_run(() -> n[] += 1, 5), n[]), (5, 5))
    seen = Int[]
    check(p, "void(int)", (M.fnl_each(i -> push!(seen, i), 4), seen), (4, [0, 1, 2, 3]))
    check(p, "double(double, double)", M.fnl_fold(+, 2.5, 4.0), 6.5)
    check(p, "bool(int) true", M.fnl_any_of(i -> i == 3, 5), true)
    check(p, "bool(int) false", M.fnl_any_of(i -> i == 9, 5), false)
    check(p, "unsigned long(const char*)", M.fnl_measure(s -> length(unsafe_string(s)), "héllo"), 5)
    v = Float32[1, 2, 3]
    M.fnl_scale((x, by) -> unsafe_store!(x, unsafe_load(x) * by), v, 3, 2.5f0)
    check(p, "void(float&, const float&)", v, Float32[2.5, 5, 7.5])
    check(p, "Mode(Mode)", M.fnl_mode_of(m -> m + 1, 1), 2)
    got = Ref((0, 0.0))
    r = M.fnl_visit(4) do item, out
        it = unsafe_load(Ptr{M.Item}(item))
        got[] = (Int(it.id), it.weight)
        unsafe_store!(Ptr{M.Item}(out), M.fnl_item(10))     # {10, 2.5}
        1.0
    end
    check(p, "double(const Item&, Item*) read", got[], (4, 6.0))
    check(p, "double(const Item&, Item*) wrote", r, 13.5)
    check(p, "int(const std::string&)", M.fnl_spell(s -> M.fnl_length_of(s) * 2, "abcd"), 8)
    # What a Julia function returns is converted as a C return is, or is an error.
    e = raised(() -> M.fnl_apply_ref(x -> "text", 1))
    e isa MethodError || push!(p, "a String for an int: got $(repr(e)), want a MethodError")
    e = raised(() -> M.fnl_apply_ref(x -> 2.5, 1))
    e isa InexactError || push!(p, "2.5 for an int: got $(repr(e)), want an InexactError")
end

probe("text_in_a_callback") do p
    # A std::string in the function's call is a Julia String: by const&...
    seen = Any[]
    check(p, "const std::string& is a String", M.fnl_spell(s -> (push!(seen, s); ncodeunits(s)), "héllo"), 6)
    check(p, "…that String", (seen[1], typeof(seen[1])), ("héllo", String))
    # ...and the text it gives back is any Julia string, copied by C++.
    check(p, "std::string(const std::string&)", M.fnl_decorate(uppercase, "hey"), "<HEY>")
    check(p, "a SubString comes back", M.fnl_decorate(s -> SubString(s, 2, 3), "abcd"), "<bc>")
    check(p, "an empty string both ways", M.fnl_decorate(identity, ""), "<>")
    big = "é" ^ 20_000
    check(p, "40,000 bytes both ways", M.fnl_decorate(reverse, big), "<" * big * ">")
    nul = "a\0b\0"
    check(p, "bytes with a NUL both ways", M.fnl_decorate(s -> s * s, nul), "<" * nul * nul * ">")
    # The String is the Julia function's own: C++'s is gone when the call returns.
    kept = String[]
    M.fnl_decorate(s -> (push!(kept, s); s), "first")
    M.fnl_decorate(s -> (push!(kept, s); s), "second")
    collect_all()
    check(p, "a String outlives the call it came in", kept, ["first", "second"])
    # By value, with another argument; and by &&.
    check(p, "std::string(std::string, int)", M.fnl_repeat_text((s, n) -> s ^ n, "ab", 3), "ababab")
    moved = Ref("")
    check(p, "void(std::string&&)", (M.fnl_consume(s -> (moved[] = s; nothing), "moved text"), moved[]), (10, "moved text"))
    # A string the function is to WRITE is an address, as any reference is:
    # the library's own function writes it.
    check(p, "void(std::string&) is an address",
          M.fnl_fill_text(s -> (s isa Ptr{Cvoid} || error("got a $(typeof(s))"); M.fnl_set_text(s, "written"); nothing)), 7)
    # What is no string is no text, and the error is the Julia function's.
    e = raised(() -> M.fnl_decorate(s -> 42, "x"))
    (e isa ArgumentError && occursin("a Julia string goes there", e.msg) && occursin("Int64", e.msg)) ||
        push!(p, "a number given back for text: got $(repr(e))")
    e = raised(() -> M.fnl_decorate(s -> throw(Boom(7)), "x"))
    check(p, "an error in it comes back as it was", e, Boom(7))
    # Where C++ cannot throw the error is kept: C++ went on with an empty
    # string, and the call throws when it returns.
    e = raised(() -> M.fnl_decorate_noexcept(s -> throw(Boom(8)), "x"))
    check(p, "kept where C++ cannot throw", e, Boom(8))
    # Kept by the library and called later; the Julia function lives as long.
    settle()
    base = CF.alive()
    k = 0
    M.fnl_keep_text(s -> (k += 1; string(s, "#", k)))
    collect_all()
    check(p, "called later", (M.fnl_call_kept_text("a"), M.fnl_call_kept_text("b")), ("a#1", "b#2"))
    check(p, "alive while kept", CF.alive() - base, 1)
    M.fnl_drop_text()
    settle()
    check(p, "let go of when dropped", CF.alive() - base, 0)
    # From a thread of the library's, while this one waits: each call
    # allocates its Strings.
    check(p, "from another thread", M.fnl_text_on_thread(s -> (length(s) % 2 == 0 && GC.gc(false); "[" * s * "]"), 200),
          join("[$(i)]" for i in 0:199))
end

probe("what_is_not_a_function_is_refused") do p
    for (what, x) in ("an integer" => 5, "a string" => "f", "an untyped pointer" => Ptr{Cvoid}(M.fnl_twice()),
                      "a C function pointer" => @cfunction(twice, Cint, (Cint,)))
        e = raised(() -> M.fnl_apply_ref(x, 1))
        e isa MethodError || push!(p, "$what by const&: got $(repr(e)), want a MethodError")
    end
    e = raised(() -> M.fnl_apply_value(5, 1))
    e isa MethodError || push!(p, "an integer by value: got $(repr(e)), want a MethodError")
    # A pointer the library returned still passes, by value (a copy) and by reference.
    t = M.fnl_twice()
    check(p, "the library's own, by value", M.fnl_apply_value(t, 4), 8)
    check(p, "the library's own, by const&", M.fnl_apply_ref(t, 4), 8)
end

probe("kept_and_called_later") do p
    settle()
    base = CF.RELEASED[]
    calls = Ref(0)
    f = x -> (calls[] += 1; x + 1000)
    M.fnl_keep(f, 3)
    check(p, "copies kept", M.fnl_kept(), 3)
    # The temporary made for the call is ended; three copies are alive.
    check(p, "copies alive after the call", CF.counts(f), [(3, 0)])
    settle()
    check(p, "called after a collection", M.fnl_call_kept(0, 1), 1001)
    check(p, "another copy", M.fnl_call_kept(2, 2), 1002)
    check(p, "from another function, nested", M.fnl_call_kept_twice(5), 2005)
    check(p, "calls made", calls[], 4)
    M.fnl_drop_one()
    check(p, "one copy fewer", CF.counts(f), [(2, 0)])
    check(p, "not released while a copy lives", CF.RELEASED[] - base, 0)
    M.fnl_drop_all()
    check(p, "released once", CF.counts(f), [(0, 1)])
    CF.sweep()
    check(p, "let go of once", (CF.counts(f), CF.RELEASED[] - base, CF.RELEASED_TWICE[]), (Tuple{Int,Int}[], 1, 0))
end

# A function reachable only through what C++ holds: made in a function of its
# own, so no local of the probe keeps it. What is watched is the array it
# closes over: a closure is an immutable value, and a `WeakRef` to one watches
# a copy.
function keep_weak()
    big = zeros(1000)
    M.fnl_keep(x -> x + Int(length(big)), 1)
    return WeakRef(big)
end
probe("alive_while_cpp_holds_it_then_collectable") do p
    settle()
    w = keep_weak()
    collect_all(); collect_all()
    w.value === nothing && push!(p, "the function was collected while C++ held a copy")
    check(p, "and still called", M.fnl_call_kept(0, 1), 1001)
    M.fnl_drop_all()
    settle()
    check(p, "collected once C++ let go", w.value, nothing)
end

probe("a_made_function_is_an_object") do p
    settle()
    calls = Ref(0)
    f = M.function_int_int(x -> (calls[] += 1; 3x))
    f isa RepliBuild.CxxObjects.Owned || push!(p, "made: got a $(typeof(f))")
    check(p, "by value (a copy)", M.fnl_apply_value(f, 2), 6)
    check(p, "by const&", M.fnl_apply_ref(f, 3), 9)
    check(p, "still alive", RepliBuild.isalive(f), true)
    check(p, "moved in", M.fnl_apply_value(RepliBuild.move(f), 4), 12)
    check(p, "spent", RepliBuild.isalive(f), false)
    check(p, "calls", calls[], 3)
    g = M.function_int_int(twice)
    M.fnl_keep(g, 2)
    RepliBuild.release!(g)
    check(p, "the library's copies outlive the object", M.fnl_call_kept(1, 8), 16)
    M.fnl_drop_all()
end

probe("called_back_into_the_library") do p
    # A Julia function that calls a wrapped function, and one that passes
    # another Julia function on: a wrapped call inside a wrapped call.
    check(p, "a wrapped call inside", M.fnl_apply_ref(x -> M.fnl_triple(x) + 1, 5), 16)
    check(p, "a function passed inside", M.fnl_apply_ref(x -> M.fnl_apply_value(y -> y * 10, x) + 1, 5), 51)
    check(p, "three deep", M.fnl_apply_ref(x -> M.fnl_apply_ref(y -> M.fnl_apply_ref(z -> z + 1, y) + 1, x) + 1, 0), 3)
end

probe("an_error_becomes_a_cpp_exception_and_comes_back") do p
    before = M.fnl_guards_ended()
    e = raised(() -> M.fnl_apply_guarded(x -> throw(Boom(x)), 7))
    check(p, "the error itself", e, Boom(7))
    # C++ unwound its own frame: the local object was destroyed.
    check(p, "C++ unwound", M.fnl_guards_ended() - before, 1)
    check(p, "and the library still works", M.fnl_apply_guarded(twice, 4), 9)
    # Through two wrapped calls, the inner one's catching frame first.
    e = raised(() -> M.fnl_apply_ref(x -> M.fnl_apply_guarded(y -> throw(Boom(y + 1)), x), 1))
    check(p, "through a nested call", e, Boom(2))
    # A library that catches everything keeps the error to itself, as it
    # would a C++ one.
    check(p, "caught by the library", M.fnl_apply_caught(x -> throw(Boom(x)), 1), -1)
    # Kept by the library and called from another function later.
    M.fnl_keep(x -> x > 5 ? throw(Boom(x)) : x, 1)
    check(p, "kept, no error", M.fnl_call_kept(0, 2), 2)
    check(p, "kept, an error", raised(() -> M.fnl_call_kept(0, 9)), Boom(9))
    M.fnl_drop_all()
end

probe("an_error_where_cpp_cannot_throw_is_kept") do p
    # `noexcept`: a C++ exception would end the process. C++ gets a zero, the
    # function is not called again, and the call throws when it returns.
    calls = Ref(0)
    e = raised(() -> M.fnl_apply_noexcept(x -> (calls[] += 1; throw(Boom(x))), 3))
    check(p, "the error", e, Boom(3))
    check(p, "called once, not twice", calls[], 1)
    check(p, "no error, no throw", M.fnl_apply_noexcept(twice, 3), 14)
end

probe("called_from_another_thread_while_the_caller_waits") do p
    # The callback allocates and collects on a thread C++ started, while the
    # Julia thread that made the call waits in C++.
    sum = M.fnl_apply_thread(40) do i
        v = [zeros(100) for _ in 1:20]
        i % 10 == 0 && GC.gc()
        i + length(v) - 20
    end
    check(p, "the sum", sum, 780)
    # An error there has no Julia frame to reach: kept, and thrown by the
    # call that is waiting.
    calls = Ref(0)
    e = raised(() -> M.fnl_apply_thread(i -> (calls[] += 1; i == 2 ? throw(Boom(i)) : i), 10))
    check(p, "an error on that thread", e, Boom(2))
    check(p, "not called again after it", calls[], 3)
end

probe("called_from_a_thread_after_the_call_returned") do p
    M.fnl_keep(i -> (v = [zeros(50) for _ in 1:10]; i + length(v) - 10), 1)
    M.fnl_call_kept_detached(200)
    t0 = time()
    while M.fnl_detached_done() == 0 && time() - t0 < 60
        GC.gc()
        sleep(0.005)
    end
    check(p, "finished", M.fnl_detached_done(), 1)
    check(p, "the sum", M.fnl_detached_result(), 19900)
    # The last copies destroyed on a thread Julia did not start.
    base = CF.RELEASED[]
    M.fnl_drop_all_on_thread()
    CF.sweep()
    check(p, "released from that thread, once", (CF.RELEASED[] - base, CF.RELEASED_TWICE[]), (1, 0))
end

probe("an_error_nobody_waits_for_is_printed") do p
    # No Julia call is waiting and no Julia frame is under the C++ ones: the
    # error is printed (the test reads this process's output), C++ gets zeros.
    M.fnl_keep(i -> throw(Boom(4242)), 1)
    M.fnl_call_kept_detached(3)
    t0 = time()
    while M.fnl_detached_done() == 0 && time() - t0 < 60
        sleep(0.005)
    end
    check(p, "finished", (M.fnl_detached_done(), M.fnl_detached_result()), (1, 0))
    M.fnl_drop_all()
end

probe("overloads") do p
    check(p, "the function overload", M.fnl_pick(x -> x + 41), 42)
    check(p, "the integer overload", M.fnl_pick(5), -5)
    check(p, "a function, where the set disagrees", M.fnl_choose(x -> x * 2), 20)
    check(p, "a made function there", M.fnl_choose(M.function_int_int(x -> x * 3)), 30)
    check(p, "the library's own there", M.fnl_choose(M.fnl_twice()), 20)
    check(p, "the record overload", M.fnl_choose(Ref(M.fnl_item(77))), 77)
end

probe("signatures_not_carried_say_why") do p
    for f in (M.fnl_with_record, M.fnl_with_long_double)
        e = raised(() -> f(x -> x))
        e isa MethodError || push!(p, "$f: got $(repr(e)), want a MethodError")
    end
end

probe("nothing_left") do p
    M.fnl_drop_all()
    settle()
    check(p, "no function still held", CF.alive(), 0)
    check(p, "calls are plain again", RepliBuild.JITManager.SAFE_CALLS[], 0)
    check(p, "none released twice", CF.RELEASED_TWICE[], 0)
    check(p, "as many let go of as made", CF.RELEASED[], CF.MADE[])
end
println("PROBE_DONE")
