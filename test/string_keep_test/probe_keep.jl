# Subprocess probe for test_string_keep_live.jl: a function that keeps a
# reference to the std::string it is given, called from Julia through the
# wrapper of string_keep_test. A view of freed memory is a read through a bad
# pointer, so this runs in a child. Prints one "PROBE <case>: PASS|FAIL …"
# line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_keep.jl <wrapper_path> [jit|aot]

using RepliBuild

wrapper = ARGS[1]
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"
const M = include(wrapper)
const SS = RepliBuild.StdStrings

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

# Bytes allocated by malloc and not freed, after a collection (glibc's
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

# Freed memory handed out again and overwritten: what a view of a destroyed
# string would read.
function scribble()
    junk = [Libc.malloc(1200) for _ in 1:256]
    foreach(q -> ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), q, Int('Z'), 1200), junk)
    foreach(Libc.free, junk)
end

# What a Keep holds now, read through its own accessors.
kept(k) = GC.@preserve k begin
    kp = Base.unsafe_convert(Ptr{M.Keep}, k)
    n = Int(M.sk_Keep_length(kp))
    d = M.sk_Keep_data_ptr(kp)
    d == C_NULL ? (n == 0 ? "" : nothing) : unsafe_string(Ptr{UInt8}(d), n)
end
hold(k, s) = GC.@preserve k M.sk_Keep_hold(Base.unsafe_convert(Ptr{M.Keep}, k), s)

const LONG = "A"^300 * "|tail"
const SHORT = "abc"      # held inside the object itself (libstdc++'s short string)

if mode == "aot"
    probe("aot_thunks_resolved") do p
        slots = M._THUNK_SLOTS
        unresolved = [sym for (slot, sym) in slots if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("4Keep4hold", s[2]), slots) || push!(p, "no slot for Keep::hold")
    end
end

probe("julia_string_refused_where_cxx_deletes_the_temporary") do p
    k = Ref(M.Keep())
    built = SS.RELEASES[]
    for (what, f) in (("hold", () -> hold(k, LONG)),
                      ("hold of a SubString", () -> hold(k, SubString(LONG, 2))),
                      ("hold_from", () -> GC.@preserve k M.sk_Keep_hold_from(Base.unsafe_convert(Ptr{M.Keep}, k), 2, LONG)),
                      ("the constructor", () -> GC.@preserve k M.sk_Keep_Keep(Base.unsafe_convert(Ptr{M.Keep}, k), LONG)))
        e = raised(f)
        e isa ArgumentError || (push!(p, "$what: $(repr(e)), not an ArgumentError"); continue)
        msg = sprint(showerror, e)
        occursin("keeps a reference", msg) || push!(p, "$what: the message does not say why: $msg")
        occursin("Sk.std_string(text)", msg) || push!(p, "$what: the message does not name the maker: $msg")
    end
    # Refused before anything was built, and the object was not touched.
    check(p, "temporaries built and ended", SS.RELEASES[] - built, 0)
    check(p, "what the Keep holds", kept(k), "")
end

probe("a_lasting_string_is_kept_while_it_lives") do p
    for text in (LONG, SHORT)
        s = M.std_string(text)
        k = Ref(M.Keep())
        hold(k, s)
        scribble()
        check(p, "read back ($(sizeof(text)) bytes)", kept(k), text)
        check(p, "still alive after the call", RepliBuild.isalive(s), true)
        # The function was given the object itself: the view is into it.
        GC.@preserve s k begin
            (d, n) = SS._characters(s)
            check(p, "the kept pointer is the string's own", M.sk_Keep_data_ptr(Base.unsafe_convert(Ptr{M.Keep}, k)) == Ptr{Cchar}(d), true)
        end
        RepliBuild.release!(s)
    end
end

probe("hold_from_and_the_constructor_take_it_too") do p
    s = M.std_string(LONG)
    k = Ref(M.Keep())
    GC.@preserve k M.sk_Keep_hold_from(Base.unsafe_convert(Ptr{M.Keep}, k), 3, s)
    scribble()
    check(p, "hold_from", kept(k), LONG[4:end])
    k2 = Ref(M.Keep())
    GC.@preserve k2 M.sk_Keep_Keep(Base.unsafe_convert(Ptr{M.Keep}, k2), s)
    scribble()
    check(p, "constructor", kept(k2), LONG)
    RepliBuild.release!(s)
end

probe("what_the_position_took_still_passes") do p
    s = M.std_string(LONG)
    k = Ref(M.Keep())
    GC.@preserve s hold(k, Base.unsafe_convert(Ptr{Cvoid}, s))
    check(p, "a pointer to an existing std::string", kept(k), LONG)
    RepliBuild.release!(s)
end

probe("no_deleted_twin_takes_a_julia_string") do p
    # Reads during the call only, beside the kept ones of its class.
    k = Ref(M.Keep())
    check(p, "measure", GC.@preserve(k, M.sk_Keep_measure(Base.unsafe_convert(Ptr{M.Keep}, k), "hello")), UInt(5))
    # Keeps a view, and says nothing: C++ gives no sign, so the string is taken.
    pk = Ref(M.Peek())
    check(p, "Peek::hold refused", raised(() -> GC.@preserve(pk, M.sk_Peek_hold(Base.unsafe_convert(Ptr{M.Peek}, pk), "hello"))), nothing)
    # A free function's deleted overload leaves nothing to read: taken too.
    check(p, "remember refused", raised(() -> M.sk_remember("hello")), nothing)
    check(p, "length_of", M.sk_length_of("hello"), UInt(5))
end

probe("a_free_function_keeps_a_lasting_string") do p
    s = M.std_string(LONG)
    M.sk_remember(s)
    scribble()
    check(p, "remembered", unsafe_string(Ptr{UInt8}(M.sk_remembered_ptr()), M.sk_remembered_length()), LONG)
    RepliBuild.release!(s)
end

probe("a_writer_changes_the_lasting_string") do p
    s = M.std_string("abc")
    M.sk_append_to(s, "def")                   # through a thunk
    check(p, "append_to", String(s), "abcdef")
    M.sk_append_nx(s, "-" * "x"^100)           # a plain call; past the short buffer
    check(p, "append_nx", String(s), "abcdef-" * "x"^100)
    check(p, "length_of", M.sk_length_of(s), UInt(107))
    RepliBuild.release!(s)
end

probe("by_value_and_by_const_reference") do p
    s = M.std_string("banana")
    built = SS.RELEASES[]
    check(p, "count_a", M.sk_count_a(s), UInt(3))
    check(p, "unchanged after a by-value call", String(s), "banana")
    # By value the call got a copy of its own, built and ended by the call.
    check(p, "temporaries ended by the by-value call", SS.RELEASES[] - built, 1)
    built = SS.RELEASES[]
    check(p, "length_of", M.sk_length_of(s), UInt(6))
    check(p, "no temporary at const&", SS.RELEASES[] - built, 0)
    check(p, "still alive", RepliBuild.isalive(s), true)
    # A function that moves out of its by-value parameter moves out of a
    # copy: the caller's string is as it was, as in C++.
    ended = SS.LASTING_ENDED[]
    t = M.std_string("x"^50)
    check(p, "consume", M.sk_consume(t), UInt(50))
    check(p, "a string moved from by value is unchanged", String(t), "x"^50)
    RepliBuild.release!(s); RepliBuild.release!(t)
    check(p, "both ended once", SS.LASTING_ENDED[] - ended, 2)
end

probe("it_is_a_julia_string") do p
    text = "héllo → wörld"
    s = M.std_string(text)
    check(p, "String", String(s), text)
    check(p, "==", s == text && text == s, true)
    check(p, "chars", collect(s), collect(text))
    check(p, "length", length(s), length(text))
    check(p, "ncodeunits", ncodeunits(s), ncodeunits(text))
    check(p, "isvalid", [isvalid(s, i) for i in 1:ncodeunits(s)], [isvalid(text, i) for i in 1:ncodeunits(text)])
    check(p, "string()", string(s), text)
    check(p, "hash", hash(s), hash(text))
    check(p, "show", repr(s), "StdString($(repr(text)))")
    # Where a function takes characters (`const char*`), a copy of them.
    t = M.std_string("abc")
    M.sk_append_to(t, s)
    check(p, "as const char*", String(t), "abc" * text)
    RepliBuild.release!(s); RepliBuild.release!(t)
end

probe("released_once_and_refused_after") do p
    ended = SS.LASTING_ENDED[]
    s = M.std_string(LONG)
    RepliBuild.release!(s)
    RepliBuild.release!(s)                     # a second release is nothing
    check(p, "ended", SS.LASTING_ENDED[] - ended, 1)
    check(p, "isalive", RepliBuild.isalive(s), false)
    check(p, "read after release", raised(() -> String(s)) isa ArgumentError, true)
    check(p, "passed after release", raised(() -> hold(Ref(M.Keep()), s)) isa ArgumentError, true)
    check(p, "shown after release", repr(s), "StdString(<released>)")
end

probe("ended_once_nothing_leaks") do p
    n = 4000
    text = "q"^1000
    run(released) = for i in 1:n
        s = M.std_string(text)
        k = Ref(M.Keep())
        hold(k, s)
        M.sk_append_to(s, "!")
        String(s) == text * "!" || error("read back wrong at $i")
        released && RepliBuild.release!(s)
    end
    run(true); run(false)                      # warm up: code, caches
    GC.gc(); GC.gc()
    before = allocated()
    ended = SS.LASTING_ENDED[]
    run(true)                                  # ended by release!
    run(false)                                 # ended by the collector
    for _ in 1:5
        GC.gc(); yield()
    end
    after = allocated()
    check(p, "ended, each once", SS.LASTING_ENDED[] - ended, 2n)
    if before !== nothing
        # 8000 strings of 1001 bytes on the heap: 8 MB if they leaked.
        (after - before) < 400_000 || push!(p, "malloc grew by $(after - before) bytes over $(2n) strings")
    end
end

println("PROBE_DONE")
