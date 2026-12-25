# The wrapper of exception_object_test, called from Julia in a child of
# test_exception_objects_live.jl: `julia -t 4 probe.jl <wrapper>`.
# One `PROBE <name>: PASS|FAIL …` line per case, then PROBE_DONE.

using RepliBuild
include(ARGS[1])
const M = Eolib
const CxxException = RepliBuild.JITManager.CxxException
import RepliBuild: exception_object

function probe(f, name)
    p = String[]
    try
        f(p)
    catch e
        push!(p, "threw " * sprint(showerror, e, catch_backtrace()))
    end
    println("PROBE $name: ", isempty(p) ? "PASS" : "FAIL " * replace(join(p, "; "), '\n' => ' '))
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
raised(f) = try f(); nothing catch e; e end
refused(p, what, f, words...) = begin
    e = raised(f)
    (e isa ArgumentError && all(w -> occursin(w, e.msg), words)) || push!(p, "$what: got $(repr(e)), want an ArgumentError")
end
collect_all() = for _ in 1:4 GC.gc(true); yield() end
# libstdc++ tags a function returning std::string, and the tag is in its name here.
tagged(name) = getfield(M, only(n for n in names(M; all = true) if n in (Symbol(name), Symbol(name, "_abi_cxx11"))))
const Error_text = tagged("eo_Error_displayText")
const SyntaxError_text = tagged("eo_SyntaxError_displayText")
const LONG = "a message long enough that no string keeps it inside itself"

probe("class_and_message") do p
    for (kind, type, msg) in ((M.SYNTAX, "eo::SyntaxError", "Syntax error"), (M.NESTED, "eo::Error", "Error"),
                              (M.FILE_ERROR, "eo::FileError", "Error"), (M.STD, "std::runtime_error", "plain runtime error"),
                              (M.HIDDEN, "eo::Hidden", "hidden"), (M.EXCEPTION, "eo::Exception", "Error"))
        e = raised(() -> M.eo_fail(Integer(kind)))
        e isa CxxException || (push!(p, "$kind: got $(repr(e))"); continue)
        check(p, "$kind", (e.type, e.message), (type, msg))
        check(p, "$kind shown", sprint(showerror, e), "C++ exception: $type: $msg")
    end
    check(p, "no throw", M.eo_fail(99), 99)
end

probe("as_its_class_and_as_a_base") do p
    e = raised(() -> M.eo_fail(1))
    s = exception_object(e, M.SyntaxError)
    b = exception_object(e, M.Error)
    (s === nothing || b === nothing) && return push!(p, "got $(repr(s)), $(repr(b))")
    check(p, "displayText of the class", SyntaxError_text(s), "Syntax error: $LONG at 7")
    check(p, "displayText of the base, a virtual call", Error_text(b), "Syntax error: $LONG at 7")
    check(p, "column", M.eo_SyntaxError_column(s), 7)
    check(p, "code, a plain call", M.eo_Error_code(b), 22)
    check(p, "code, of the derived object", M.eo_Error_code(s), 22)
    check(p, "what", M.eo_Error_what(b), "Syntax error")
    check(p, "a member", b.code_, 22)
    check(p, "a string member", (b.msg_, RepliBuild.member(s, :msg_)), (LONG, LONG))
    check(p, "an unrelated class", exception_object(e, M.Unrelated), nothing)
    check(p, "a class beside it", exception_object(e, M.FileError), nothing)
    refused(p, "a class it is not, as an argument", () -> M.eo_FileError_FileError(s, "x", 1), "eo::SyntaxError", "eo::FileError")
end

probe("a_base_that_is_not_first") do p
    e = raised(() -> M.eo_fail(3))
    f = exception_object(e, M.FileError)
    l = exception_object(e, M.Located)
    b = exception_object(e, M.Error)
    any(isnothing, (f, l, b)) && return push!(p, "got $(repr((f, l, b)))")
    at(x) = Ptr{Cvoid}(Base.unsafe_convert(Ptr{Cvoid}, x))
    check(p, "Located is first", at(l), at(f))
    at(b) == at(f) && push!(p, "the Error part is at the object's start, so this case shows nothing")
    check(p, "the Error part", Error_text(b), "Error: no such file")
    # C++ finds the part from the whole object too, in a thunk and a plain call.
    check(p, "displayText of the whole object", Error_text(f), "Error: no such file")
    check(p, "code of the whole object", M.eo_Error_code(f), 2)
    check(p, "line", M.eo_Located_line(f), 41)
end

probe("named_like_a_julia_type") do p
    e = raised(() -> M.eo_fail(8))
    x = exception_object(e, M.Exception)
    x === nothing && return push!(p, "nothing")
    check(p, "text", Error_text(x), "Error: named like a Julia type")
end

probe("a_nested_exception") do p
    e = raised(() -> M.eo_fail(2))
    x = exception_object(e, M.Error)
    n = GC.@preserve x M.eo_Error_nested(x)
    n isa Ptr{M.Error} && n != C_NULL || return push!(p, "nested: $(repr(n))")
    check(p, "its text", GC.@preserve(x, Error_text(n)), "Error: inner")
    check(p, "no nested one", M.eo_Error_nested(exception_object(raised(() -> M.eo_fail(1)), M.Error)), Ptr{M.Error}(C_NULL))
end

probe("no_std_exception") do p
    e = raised(() -> M.eo_fail(5))
    check(p, "int", e.type, "int")
    occursin("has no what()", e.message) || push!(p, "the message: $(e.message)")
    check(p, "an int is no Error", exception_object(e, M.Error), nothing)
    e = raised(() -> M.eo_fail(6))
    check(p, "a class", e.type, "eo::Refusal")
    x = exception_object(e, M.Refusal)
    r = exception_object(e, M.Reason)
    (x === nothing || r === nothing) && return push!(p, "got $(repr(x)), $(repr(r))")
    check(p, "its value", (x[].amount, x.amount, r.why), (2.5, 2.5, 13))
    check(p, "by reference", M.eo_refusal_why(x), 13)
    check(p, "at a pointer to its base", M.eo_reason_why(x), 13)
    check(p, "a std::exception it is not", exception_object(e, M.Error), nothing)
end

probe("classes_that_are_refused") do p
    e = raised(() -> M.eo_fail(7))
    refused(p, "declared in no header", () -> exception_object(e, M.Hidden), "eo::Hidden", "no header declares it")
    refused(p, "no exception class", () -> exception_object(e, M.Shared), "no exception class")
    refused(p, "only a message", () -> exception_object(CxxException("m"), M.Error), "only its message crossed")
end

@noinline kept() = raised(() -> M.eo_fail(1))
@noinline only_the_object() = exception_object(kept(), M.Error)
@noinline function throw_and_drop(n)
    for _ in 1:n
        e = kept()
        e isa CxxException || error("not thrown")
    end
end

probe("the_object_itself_and_not_a_copy") do p
    e = kept()
    made = M.eo_last_made()
    x = exception_object(e, M.Error)
    check(p, "where it was thrown", Ptr{Cvoid}(Base.unsafe_convert(Ptr{Cvoid}, x)), Ptr{Cvoid}(made))
    throw_and_drop(200)
    collect_all()
    y = exception_object(e, M.Error)
    check(p, "the same address after collections", Base.unsafe_convert(Ptr{Cvoid}, y), Base.unsafe_convert(Ptr{Cvoid}, x))
    check(p, "and the same text", Error_text(x), "Syntax error: $LONG at 7")
end

probe("alive_as_long_as_julia_holds_it") do p
    collect_all()
    (alive, gone) = (M.eo_alive(), M.eo_destroyed())
    x = only_the_object()                       # the exception value is gone, its object is held
    collect_all()
    check(p, "alive", M.eo_alive() - alive, 1)
    check(p, "text", Error_text(x), "Syntax error: $LONG at 7")
    e = kept()
    check(p, "two alive", M.eo_alive() - alive, 2)
    y = exception_object(e, M.Error)
    RepliBuild.isalive(e) || push!(p, "not alive before release!")
    RepliBuild.release!(e)
    check(p, "released now", (M.eo_alive() - alive, M.eo_destroyed() - gone), (1, 1))
    RepliBuild.release!(e)
    check(p, "once", M.eo_destroyed() - gone, 1)
    (RepliBuild.isalive(e) || RepliBuild.isalive(y)) && push!(p, "alive after release!")
    check(p, "class and message stay", (e.type, e.message), ("eo::SyntaxError", "Syntax error"))
    refused(p, "a released one", () -> exception_object(e, M.Error), "released")
    refused(p, "its object, in a thunk", () -> Error_text(y), "released")
    refused(p, "its object, in a plain call", () -> M.eo_Error_code(y), "released")
    refused(p, "its member", () -> y.code_, "released")
    GC.@preserve x nothing
end

probe("collected_once_each") do p
    collect_all()
    (alive, gone) = (M.eo_alive(), M.eo_destroyed())
    throw_and_drop(500)
    collect_all()
    check(p, "none left", M.eo_alive() - alive, 0)
    check(p, "each destroyed once", M.eo_destroyed() - gone, 500)
end

probe("a_julia_error_comes_back_as_itself") do p
    err = raised(() -> M.eo_apply(x -> error("boom $x"), 3))
    check(p, "the error", err, ErrorException("boom 3"))
    # A C++ exception that crossed a Julia function and C++ again.
    alive = M.eo_alive()
    err = raised(() -> M.eo_apply(x -> M.eo_fail(x), 1))
    err isa CxxException || return push!(p, "got $(repr(err))")
    check(p, "a C++ one", err.type, "eo::SyntaxError")
    check(p, "with its object", M.eo_Error_code(exception_object(err, M.Error)), 22)
    check(p, "the call still works", M.eo_apply(x -> 2x, 3), 7)
end

probe("two_threads_at_once") do p
    Threads.nthreads() >= 2 || return push!(p, "one thread: this case shows nothing")
    bad = Threads.Atomic{Int}(0)
    ran = Threads.Atomic{Int}(0)
    Threads.@threads :static for t in 1:Threads.nthreads()
        for k in 1:300
            kind = isodd(t + k) ? 1 : 3
            e = raised(() -> M.eo_fail(kind))
            x = exception_object(e, M.Error)
            ok = e.type == (kind == 1 ? "eo::SyntaxError" : "eo::FileError") && x !== nothing &&
                 M.eo_Error_code(x) == (kind == 1 ? 22 : 2)
            Threads.atomic_add!(ran, 1)
            ok || Threads.atomic_add!(bad, 1)
        end
    end
    check(p, "ran", ran[], 300 * Threads.nthreads())
    check(p, "wrong", bad[], 0)
end

# What the C library has allocated and not freed, where it says.
struct MallInfo2
    arena::Csize_t; ordblks::Csize_t; smblks::Csize_t; hblks::Csize_t; hblkhd::Csize_t
    usmblks::Csize_t; fsmblks::Csize_t; uordblks::Csize_t; fordblks::Csize_t; keepcost::Csize_t
end
allocated() = (collect_all(); Int(ccall(:mallinfo2, MallInfo2, ()).uordblks))

probe("ten_thousand_throws_leak_nothing") do p
    # A round as large first: Julia's own list of finalizers grows once.
    throw_and_drop(10_000)
    alive = (collect_all(); M.eo_alive())
    before = allocated()
    throw_and_drop(10_000)
    after = allocated()
    println("LEAK 10000 throws: ", after - before, " bytes, ", M.eo_alive() - alive, " objects")
    check(p, "objects", M.eo_alive() - alive, 0)
    # One object is over 150 bytes with its string: a leak is over 1.5 MB.
    after - before < 100_000 || push!(p, "$(after - before) bytes more after 10,000 throws")
end

println("PROBE_DONE")
