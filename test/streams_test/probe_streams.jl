# Subprocess probe for test_streams_live.jl: a Julia IO where C++ takes a
# standard stream, called through the wrapper of streams_test. A stream ended
# too early, or an address read wrong, is a crash, so this runs in a child.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_streams.jl <wrapper_path> [jit|aot]

using RepliBuild

wrapper = ARGS[1]
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"
const M = include(wrapper)
const CS = RepliBuild.CxxStreams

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
# A function whose return type names std::string has libstdc++'s ABI tag.
lib(name) = getfield(M, isdefined(M, Symbol("st_", name)) ? Symbol("st_", name) : Symbol("st_", name, "_abi_cxx11"))
# Everything `f(io)` writes to an IOBuffer.
printed(f) = (io = IOBuffer(); f(io); String(take!(io)))
live() = CS.MADE[] - CS.ENDED[]

# What glibc's allocator has handed out and not got back (`mallinfo2`): the C++
# side of a stream nothing ended.
struct MallInfo; f::NTuple{10,Csize_t}; end
allocated() = (m = ccall(:mallinfo2, MallInfo, ()); Int(m.f[8] + m.f[5]))      # uordblks + hblkhd
const HAS_MALLINFO = Sys.islinux() && Base.Libc.Libdl.dlsym(Base.Libc.Libdl.dlopen("libc.so.6"), :mallinfo2; throw_error = false) !== nothing
# Bytes left allocated per call of `f`, over `n` calls.
function leak_per_call(f, n)
    for _ in 1:20; f(); end
    GC.gc(); GC.gc()
    GC.enable(false)
    try
        a = allocated()
        for _ in 1:n; f(); end
        return (allocated() - a) / n
    finally
        GC.enable(true)
    end
end

if mode == "aot"
    probe("aot_thunks_resolved") do p
        slots = M._THUNK_SLOTS
        unresolved = [sym for (slot, sym) in slots if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("print_point", s[2]), slots) || push!(p, "no slot for print_point")
    end
end

const ALL = UInt8.(0:255)

probe("output_to_an_iobuffer") do p
    io = IOBuffer()
    write(io, "before ")
    check(p, "the value", M.st_print_point(io, 3, 4), 7)
    check(p, "the text, after what was there", String(take!(io)), "before (3, 4)")
    check(p, "a noexcept function", printed(io -> check(p, "its value", M.st_print_quietly(io, 5), 5)), "quiet 5")
    check(p, "all 256 bytes, twice", (io = IOBuffer(); M.st_put_bytes(io, 512); take!(io)), vcat(ALL, ALL))
    check(p, "nothing written", printed(io -> M.st_put_bytes(io, 0)), "")
    check(p, "a stream that seeks", printed(M.st_hex_after_seek), "affdef")
    check(p, "beside a std::string", printed(io -> M.st_put_text(io, "ab\0", 2)), "ab\0ab\0")
end

probe("output_to_other_ios") do p
    mktemp() do path, io
        M.st_print_point(io, 1, 2)
        close(io)
        check(p, "a file", read(path, String), "(1, 2)")
    end
    pipe = Pipe()
    Base.link_pipe!(pipe; reader_supports_async = true, writer_supports_async = true)
    reader = @async read(pipe.out)
    M.st_put_bytes(pipe, 200_000)
    close(pipe.in)
    check(p, "a pipe, more than it holds", length(fetch(reader)), 200_000)
    buf = IOBuffer()
    M.st_print_point(IOContext(buf, :compact => true), 5, 6)
    check(p, "an IOContext", String(take!(buf)), "(5, 6)")
    path = tempname()
    open(path, "w") do f
        redirect_stdout(() -> M.st_print_point(stdout, 7, 8), f)
    end
    check(p, "stdout, redirected", read(path, String), "(7, 8)")
end

probe("a_large_output") do p
    n = 8 * 1024 * 1024 + 3
    io = IOBuffer()
    M.st_put_bytes(io, n)
    got = take!(io)
    check(p, "its size", length(got), n)
    check(p, "its bytes", all(i -> got[i] == (i - 1) % UInt8, eachindex(got)), true)
    check(p, "a large input", M.st_count_bytes(got), n)
end

probe("a_call_that_throws") do p
    io = IOBuffer()
    e = raised(() -> M.st_write_then_throw(io, 5000))
    check(p, "the C++ error", e !== nothing && occursin("after writing 5000", sprint(showerror, e)), true)
    check(p, "nothing reached the IO", position(io), 0)
    e = raised(() -> M.st_read_then_throw("abc"))
    check(p, "a reader's error", e !== nothing && occursin("read 3", sprint(showerror, e)), true)
    check(p, "every stream was ended", live(), 0)
end

probe("the_stream_comes_back") do p
    io = IOBuffer()
    pt = Ref(M.Point(1, 2))
    check(p, "operator<< gives the IO", M.st_operatorlessless(io, pt) === io, true)
    M.st_operatorlessless(M.st_operatorlessless(io, pt), Ref(M.Point(3, 4)))
    check(p, "and is chained", String(take!(io)), "<1 2><1 2><3 4>")
    check(p, "a pointer to it", M.st_same_address(io) === io, true)
    input = IOBuffer("7 8 rest")
    r = Ref(M.Point(0, 0))
    check(p, "operator>> gives the IO", M.st_operatorgreatergreater(input, r) === input, true)
    check(p, "and read", (r[].x, r[].y), (7, 8))
    check(p, "given a string, the string", M.st_operatorgreatergreater("5 6", r), "5 6")
    # The library's own stream: its address, as before, which passes as before.
    own = M.st_log()
    check(p, "the library's own stream is a pointer", own isa Ptr && own != C_NULL, true)
    check(p, "which comes back as it is", M.st_same(own), own)
    M.st_print_point(own, 9, 9)
    check(p, "and was written to in place", lib("log_text")(), "same(9, 9)")
    check(p, "through a typed Ptr parameter", (M.st_print_to(own, 1); lib("log_text")()), "same(9, 9)to 1")
end

probe("input_every_way") do p
    for (what, x, n) in (("an IOBuffer", IOBuffer("hello"), 5), ("a String", "hello", 5), ("a SubString", SubString("hello", 2, 4), 3),
                         ("bytes", UInt8[1, 2, 3], 3), ("a NUL inside", "a\0b\0", 4), ("codeunits", codeunits("héllo"), 6),
                         ("a view of bytes", view(ALL, 11:20), 10), ("a range of bytes", 0x01:0x09, 9),
                         ("an empty String", "", 0), ("no bytes", UInt8[], 0), ("an empty IO", IOBuffer(), 0))
        check(p, what, M.st_count_bytes(x), n)
    end
    check(p, "all 256 bytes", M.st_sum_bytes(ALL), sum(Int, ALL))
    check(p, "seeking to the end and back", M.st_size_by_seeking("12345"), 5005)
    check(p, "a word", lib("first_word")("  first second"), "first")
    io = IOBuffer("skipped,the rest")
    readuntil(io, ',')
    check(p, "from where the IO is", M.st_count_bytes(io), 8)
    check(p, "and to its end", eof(io), true)
    mktemp() do path, f
        write(f, "from a file"); close(f)
        check(p, "a file", open(M.st_count_bytes, path), 11)
    end
    check(p, "every stream was ended", live(), 0)
end

probe("overloads") do p
    # A string goes where it went before there were streams; an IO to the stream.
    check(p, "a string to the view", M.st_parse("abcd"), 1004)
    check(p, "an IO to the stream", M.st_parse(IOBuffer("abcd")), 2004)
    check(p, "a string to the const char*", M.st_load("abcd"), 1004)
    check(p, "bytes to the const char*", M.st_load(UInt8[0x61, 0x62, 0x00]), 1002)
    check(p, "a Symbol to the const char*", M.st_load(:abc), 1003)
    check(p, "an IO beside it", M.st_load(IOBuffer("abcd")), 2004)
    check(p, "bytes to the byte pointer", M.st_blob(UInt8[9, 8]), 1009)
    check(p, "an IO beside it", M.st_blob(IOBuffer("ab")), 2002)
    # Told apart by the other parameter, and beside an integer: text too.
    check(p, "an integer beside", M.st_mixed("abc", 10), 1013)
    check(p, "a double beside", M.st_mixed("abc", 10.0), 2013)
    check(p, "a string beside an integer overload", M.st_numbered("abc"), 2003)
    check(p, "the integer overload", M.st_numbered(5), 1005)
    # An input beside an output: an IO is either, and nothing picks one.
    check(p, "a string can only be read", M.st_either("abc"), 1003)
    e = raised(() -> M.st_either(IOBuffer("abc")))
    check(p, "an IO is refused as ambiguous", e isa MethodError && occursin("ambiguous", sprint(showerror, e)), true)
    s = M.std_ostringstream()
    check(p, "a stream that lasts says which", (M.st_either(s), String(take!(s))), (2000, "either"))
    RepliBuild.release!(s)
end

probe("two_streams_in_one_call") do p
    out = IOBuffer()
    M.st_copy(ALL, out)
    check(p, "binary bytes, in and out", take!(out), ALL)
    M.st_copy(IOBuffer(ALL), out)
    check(p, "from an IO", take!(out), ALL)
    (a, b) = (IOBuffer(), IOBuffer())
    M.st_tee(a, b, 3)
    check(p, "two outputs", (String(take!(a)), String(take!(b))), ("a3", "b3"))
    M.st_tee(a, a, 4)
    check(p, "one IO at both", String(take!(a)), "a4b4")
end

probe("beside_a_built_return") do p
    io = IOBuffer()
    check(p, "a std::string", lib("describe")(io, 40), "d"^40)
    check(p, "a std::vector", M.st_digits(io, 3), Int32[0, 1, 2])
    v = Int32[]
    M.st_fill(io, v, 2)
    check(p, "a vector written back", v, Int32[7, 7])
    check(p, "what was printed", String(take!(io)), "described012filled 2")
    # An IO that refuses: its error, and nothing left behind.
    closed = IOBuffer(); close(closed)
    check(p, "a closed IO raises", raised(() -> lib("describe")(closed, 40)) isa Exception, true)
    check(p, "every stream was ended", live(), 0)
end

probe("a_stream_the_object_keeps") do p
    s = M.std_ostringstream()
    k = M.ManagedKeeper(s)
    M.st_Keeper_say(k, 1)
    M.st_Keeper_say(k, 2)
    check(p, "read once", String(take!(s)), "say 1;say 2;")
    M.st_Keeper_say(k, 3)
    check(p, "and emptied by it", take!(s), codeunits("say 3;"))
    check(p, "nothing since", take!(s), UInt8[])
    check(p, "at a pointer", (M.st_print_to(s, 4); String(take!(s))), "to 4")
    check(p, "comes back as an address", M.st_same(s) isa Ptr, true)
    GC.@preserve s RepliBuild.release!(k)
    check(p, "shown", (sprint(show, s), RepliBuild.isalive(s)), ("std::ostringstream()", true))
    RepliBuild.release!(s); RepliBuild.release!(s)
    check(p, "released", (sprint(show, s), RepliBuild.isalive(s)), ("std::ostringstream(<released>)", false))
    for (what, f) in (("passed", () -> M.st_print_point(s, 1, 2)), ("read", () -> take!(s)), ("at a pointer", () -> M.st_print_to(s, 1)))
        e = raised(f)
        check(p, "a released stream $what", e isa ArgumentError && occursin("released", e.msg), true)
    end
    # An input one keeps its place between calls.
    i = M.std_istringstream("10 20 30")
    r = M.ManagedReader(i)
    check(p, "read on", (M.st_Reader_next(r), M.st_Reader_next(r)), (10, 20))
    RepliBuild.release!(r)
    check(p, "the rest", M.st_count_bytes(i), 3)
    check(p, "from bytes", M.st_sum_bytes(M.std_istringstream(ALL)), sum(Int, ALL))
    e = raised(() -> M.st_print_point(i, 1, 2))
    check(p, "not where one is written", e isa MethodError, true)
    # Ended once by the collector.
    n = CS.ENDED[]
    make() = (for _ in 1:50; M.std_ostringstream(); end; nothing)
    make(); GC.gc(); GC.gc()
    check(p, "collected", CS.ENDED[] - n >= 49, true)
end

probe("nothing_is_left_allocated") do p
    HAS_MALLINFO || return
    io = IOBuffer(sizehint = 1 << 16)
    text = "x"^4000
    for (what, f) in (("an output", () -> (M.st_put_bytes(io, 4000); truncate(io, 0))),
                      ("an input", () -> M.st_count_bytes(text)),
                      ("a call that throws", () -> raised(() -> M.st_write_then_throw(io, 4000))))
        per = leak_per_call(f, 500)
        # A stream of 4000 characters left behind is over 4000 bytes a call.
        per < 2000 || push!(p, "$what leaves $(round(per)) bytes a call")
    end
end

probe("what_takes_no_io") do p
    io = IOBuffer()
    check(p, "a wide stream", raised(() -> M.st_print_wide(io, 1)) isa MethodError, true)
    check(p, "a derived class", raised(() -> M.st_print_file(io, 1)) isa MethodError, true)
    check(p, "a pointer to a stream", raised(() -> M.st_print_to(io, 1)) isa MethodError, true)
    check(p, "a string where one is written", raised(() -> M.st_print_point("text", 1, 2)) isa MethodError, true)
end

println("PROBE_DONE")
