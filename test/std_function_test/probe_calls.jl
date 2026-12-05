# Subprocess probe for test_std_function_live.jl: a std::function Julia holds,
# and calls. One the library returns by value is held where C++ built it and
# ended once; that one, and one the library owns behind a pointer, are called
# from Julia as C++ would call them. A wrong buffer is a smashed stack and a
# missed ending a leak the library counts, so this runs in a child. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_calls.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)
const CF = RepliBuild.CxxFunctions
const Owned = RepliBuild.CxxObjects.Owned
const CxxException = RepliBuild.JITManager.CxxException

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

struct Boom <: Exception
    n::Int
end

probe("returned_by_value_is_held") do p
    base = M.fnl_made_alive()
    a = M.fnl_adder(5)
    a isa Owned || push!(p, "adder: got a $(typeof(a)), want the held object")
    check(p, "its closure is alive, once", M.fnl_made_alive() - base, 1)
    check(p, "called from Julia", a(10), 15)
    check(p, "the result's type", typeof(a(10)), Cint)
    check(p, "an Int8 argument is widened", a(Int8(-1)), 4)
    # It passes where the type is taken: by reference the object, by value a copy.
    check(p, "by const&", M.fnl_apply_ref(a, 1), 6)
    check(p, "by value", M.fnl_apply_value(a, 2), 7)
    check(p, "the copy was ended", M.fnl_made_alive() - base, 1)
    check(p, "kept by the library", (M.fnl_keep(a, 2); M.fnl_made_alive() - base), 3)
    RepliBuild.release!(a)
    check(p, "released: the library's copies remain", M.fnl_made_alive() - base, 2)
    check(p, "and are called", M.fnl_call_kept(1, 1), 6)
    e = raised(() -> a(1))
    (e isa ArgumentError && occursin("was released", e.msg)) || push!(p, "a released one called: got $(repr(e))")
    M.fnl_drop_all()
    check(p, "nothing left", M.fnl_made_alive() - base, 0)
end

# Made and dropped in a frame of its own, so nothing of the probe keeps it.
make_and_drop(k) = (M.fnl_adder(k)(1); nothing)
probe("ended_when_julia_collects_it") do p
    base = M.fnl_made_alive()
    for k in 1:20
        make_and_drop(k)
    end
    collect_all()
    check(p, "twenty made, twenty ended", M.fnl_made_alive() - base, 0)
end

probe("an_empty_one_is_a_julia_exception") do p
    e = M.fnl_empty()
    e isa Owned || push!(p, "empty: got a $(typeof(e))")
    err = raised(() -> e(1))
    (err isa CxxException && occursin("bad_function_call", err.message) && occursin("is empty", err.message)) ||
        push!(p, "called from Julia: got $(repr(err)), want a CxxException naming bad_function_call")
    # Called by the library, it is C++'s own exception, caught the same way.
    err = raised(() -> M.fnl_apply_ref(e, 1))
    (err isa CxxException && occursin("bad_function_call", err.message)) ||
        push!(p, "called by the library: got $(repr(err))")
    check(p, "and the process is still here", M.fnl_triple(2), 6)
end

probe("a_cpp_exception_in_it_is_a_julia_exception") do p
    t = M.fnl_thrower()
    err = raised(() -> t(7))
    check(p, "the C++ message", err, CxxException("thrower was called with 7"))
end

probe("the_librarys_own_behind_a_pointer") do p
    t = M.fnl_twice()
    t isa Ptr || push!(p, "twice: got a $(typeof(t))")
    check(p, "called through the pointer", t(21), 42)
    check(p, "twice", t(t(3)), 12)
    e = raised(() -> typeof(t)(C_NULL)(1))
    e isa ArgumentError || push!(p, "a null pointer called: got $(repr(e))")
end

probe("a_julia_function_cpp_holds_called_from_julia") do p
    calls = Ref(0)
    M.fnl_keep(x -> (calls[] += 1; x > 5 ? throw(Boom(x)) : 2x), 1)
    k = M.fnl_kept_copy(0)
    check(p, "through C++ and back", k(2), 4)
    # Its error is its own, not a C++ exception's.
    check(p, "its error", raised(() -> k(9)), Boom(9))
    check(p, "calls", calls[], 2)
    RepliBuild.release!(k)
    M.fnl_drop_all()
end

probe("arguments_are_checked") do p
    a = M.fnl_adder(1)
    e = raised(() -> a())
    (e isa ArgumentError && occursin("1 argument(s)", e.msg)) || push!(p, "no argument: got $(repr(e))")
    e = raised(() -> a(1, 2))
    (e isa ArgumentError && occursin("2 were given", e.msg)) || push!(p, "two arguments: got $(repr(e))")
    e = raised(() -> a("text"))
    e isa MethodError || push!(p, "a String for an int: got $(repr(e)), want a MethodError")
    e = raised(() -> a(2.5))
    e isa InexactError || push!(p, "2.5 for an int: got $(repr(e)), want an InexactError")
    # An object that is no function is not callable.
    it = M.fnl_item(3)
    e = raised(() -> it(1))
    e isa MethodError || push!(p, "a record called: got $(repr(e))")
    RepliBuild.release!(a)
end

probe("made_from_julia_then_called_from_julia") do p
    seen = Float32[]
    f = M.function_void_float_const_float((x, by) -> (push!(seen, by); unsafe_store!(x, unsafe_load(x) * by)))
    v = Ref(2.0f0)
    check(p, "void result", f(v, 3.0f0), nothing)
    check(p, "written through the reference", (v[], seen), (6.0f0, Float32[3.0]))
    g = M.function_unsigned_long_const_char_star(s -> ncodeunits(unsafe_string(s)))
    check(p, "a String for a const char*", g("héllo"), 6)
    h = M.function_fnl_Mode_fnl_Mode(m -> m + 1)
    check(p, "an enum's integer", h(1), 0x02)
    RepliBuild.release!(f); RepliBuild.release!(g); RepliBuild.release!(h)
end

# A function that returns a type naming std::string has libstdc++'s ABI tag in
# its symbol, and in its Julia name; libc++ has no tag.
lib(name) = getfield(M, isdefined(M, Symbol("fnl_", name)) ? Symbol("fnl_", name) : Symbol("fnl_", name, "_abi_cxx11"))

probe("text_when_julia_calls") do p
    # A returned std::function whose call carries text: a Julia string goes in
    # and a String comes out.
    sh = lib("shouter")()
    sh isa Owned || push!(p, "shouter: got a $(typeof(sh))")
    r = sh("abc")
    check(p, "std::string(const std::string&)", (r, typeof(r)), ("ABC!", String))
    check(p, "a SubString goes in", sh(SubString("xabcx", 2, 4)), "ABC!")
    check(p, "empty", sh(""), "!")
    big = "q" ^ 50_000
    check(p, "50,000 bytes both ways", sh(big), uppercase(big) * "!")
    check(p, "bytes with a NUL both ways", sh("a\0b"), "A\0B!")
    check(p, "one made by a function that takes a string", M.fnl_suffixer("!")("hey"), "hey!")
    check(p, "std::string(std::string, int)", lib("repeater")()("ab", 3), "ababab")
    check(p, "int(const std::string&)", lib("counter")()("héllo"), 6)
    # What is no string is refused before C++ is called, by name.
    e = raised(() -> sh(12))
    (e isa ArgumentError && occursin("a Julia string goes there", e.msg)) || push!(p, "a number for text: got $(repr(e))")
    e = raised(() -> sh())
    (e isa ArgumentError && occursin("(String)", e.msg)) || push!(p, "arity: got $(repr(e))")
    # A C++ exception in it is a Julia exception, and no text.
    e = raised(() -> lib("text_thrower")()("boom"))
    (e isa CxxException && occursin("text_thrower was given boom", sprint(showerror, e))) || push!(p, "thrower: got $(repr(e))")
    # Made from Julia, held, called from Julia and by the library.
    # The type's own name in the module makes one (`M.function_…(f)`).
    maker = getfield(M, Symbol(RepliBuild.Wrapper._sanitize_cpp_type_name(RepliBuild.CxxObjects._kind(sh).name)))
    q = maker(s -> s * "?")
    check(p, "made from Julia, called from Julia", q("why"), "why?")
    check(p, "made from Julia, called by the library", M.fnl_decorate(q, "so"), "<so?>")
    e = raised(() -> q(3))
    e isa ArgumentError || push!(p, "made one, a number: got $(repr(e))")
    q = nothing; sh = nothing
    collect_all(); CF.sweep(); collect_all()
end

probe("nothing_left") do p
    M.fnl_drop_all()
    collect_all(); CF.sweep(); collect_all()
    check(p, "no closure of the library's alive", M.fnl_made_alive(), 0)
    check(p, "no Julia function still held", CF.alive(), 0)
    check(p, "none released twice", CF.RELEASED_TWICE[], 0)
end
println("PROBE_DONE")
