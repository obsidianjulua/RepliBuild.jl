# test_lengths_live.jl's calls, in a process of their own: `julia probe.jl <wrapper> c|cpp`.
using RepliBuild
const M = include(ARGS[1])

verdict(name, ok) = println("PROBE $name: ", ok === true ? "PASS" : "FAIL $ok")
case(f, name) = verdict(name, try; r = f(); r === true ? true : repr(r); catch e; sprint(showerror, e); end)
throws(f, what) = try; f(); "no error"; catch e; occursin(what, sprint(showerror, e)) ? true : sprint(showerror, e); end
check(pairs...) = (bad = [p for p in pairs if !isequal(p[1], p[2]) || typeof(p[1]) != typeof(p[2])]; isempty(bad) ? true : bad)

# Calls whose result points into an argument nothing else holds, made until the
# collector has run inside the wrapper's read. The strings are larger than the
# largest block glibc's malloc keeps for itself (32 MiB), so a freed one is
# unmapped there and then: a read of it ends this process, and is never a right
# answer by luck (as in cstring_return_c_test/probe.jl).
const N = 40 * 2^20
letter(i) = UInt8('a' + i % 26)
text(i) = string(Char(letter(i)))^N
right(r, i) = r !== nothing && sizeof(r) == N && all(==(letter(i)), r isa String ? codeunits(r) : r)
function held(f)
    before = Base.gc_num().pause
    for i in 1:12
        right(Base.invokelatest(f, i), i) || return "round $i"
    end
    return Base.gc_num().pause > before || "no collection"
end

if ARGS[2] == "c"
    case("owned_text") do
        st = Ref{Cint}(0)
        before = M.ln_released()
        r = M.ln_get("ab\0c"|>codeunits, 4, st)
        check(r => "ab\0cab\0c", st[] => Cint(7), M.ln_released() - before => Cint(1))
    end
    case("null") do
        st = Ref{Cint}(0)
        check(M.ln_get("", 0, st) => nothing, M.ln_kept(-1) => nothing, M.ln_ints(5) => nothing)
    end
    case("raw") do
        n, st = Ref{Csize_t}(0), Ref{Cint}(0)
        before = M.ln_released()
        p = M.ln_get_ptr("ab", 2, n, st)
        r = check(p isa Cstring => true, n[] => Csize_t(4), unsafe_string(Ptr{UInt8}(p), 4) => "abab", M.ln_released() - before => Cint(0))
        M.ln_release(p)
        k = Ref{Cint}(0)
        q = M.ln_marks_ptr(k)
        r === true ? check(q isa Ptr{M.ln_mark} => true, k[] => Cint(3), unsafe_load(q, 2).at => 1.5) : r
    end
    case("text") do
        check(M.ln_kept(0) => "a\0bc", M.ln_kept(1) => "", M.ln_head("hello", 2) => "he", M.ln_head("hello", 0) => "")
    end
    case("elements") do
        check(M.ln_bytes() => UInt8[1, 0, 255], M.ln_raw() => UInt8[7, 0, 8], M.ln_signed() => Int8[-1, 2],
              M.ln_ints(3) => Cint[10, 20, 30], M.ln_ints(0) => Cint[], M.ln_unnamed(1) => Cint[20, 30, 40],
              [(m.row, m.at) for m in M.ln_marks()] => [(Int32(1), 0.5), (Int32(2), 1.5), (Int32(3), 2.5)],
              M.ln_marks() isa Vector{M.ln_mark} => true, unsafe_string.(M.ln_names()) => ["ada", "bob"])
    end
    case("a_copy") do
        v = M.ln_bytes()
        v[1] = 99
        check(M.ln_bytes() => UInt8[1, 0, 255])
    end
    case("negative") do
        throws(M.ln_negative, "the length -1")
    end
    case("into_an_argument") do
        held(i -> M.ln_from(SubString(text(i) * "--", 1, N + 1), 0))      # all but the last character
    end
    case("into_a_buffer") do
        held(i -> M.ln_find(Vector{UInt8}(text(i)), N, letter(i)))
    end
else
    s = M.ln_make_named()
    plain = M.ManagedStore(2)
    case("members") do
        check(M.ln_Store_key(plain) => "k\0y", [(x.from, x.to) for x in M.ln_Store_spans(plain)] => [(Cint(0), Cint(0)), (Cint(1), Cint(10))],
              M.ln_Store_spans(M.ManagedStore(-1)) => nothing, M.ln_Store_data(plain) => "da\0t")
    end
    case("raw") do
        n = Ref{Csize_t}(0)
        p = M.ln_Store_key_ptr(plain, n)
        check(p isa Cstring => true, n[] => Csize_t(3))
    end
    case("virtual") do
        check(M.ln_Store_kind(plain) => "store", M.ln_Store_kind(s) => "nam", M.ln_Store_kind_base(s) => "store")
    end
    case("overloads") do
        check(M.ln_Store_pick(plain, "abc") => Cint[1, 2, 3], M.ln_Store_pick(plain, 2) => Cint[3])
    end
    case("into_an_argument") do
        held(i -> M.ln_tail(text(i), 0))
    end
    case("into_a_char_argument") do
        held(i -> M.ln_same(SubString(text(i) * "-", 1, N)))
    end
    case("into_a_char_argument_thunk") do
        held(i -> M.ln_through(SubString(text(i) * "-", 1, N)))
    end
    case("plain_call") do
        check(M.ln_quiet(2) => Cint[3, 4, 5], length(M.ln_marks()) => 3)
    end
end
println("PROBE_DONE")
