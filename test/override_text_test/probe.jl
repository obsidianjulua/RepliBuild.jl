# The library's side of test_override_text_live.jl calls Julia functions that
# take and give text: one `PROBE <case>: PASS|FAIL …` line each.
using RepliBuild
include(ARGS[1])
const T = Ot
const CF = RepliBuild.CxxFunctions

function probe(f, name)
    r = try
        f()
    catch e
        "threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $(replace(name, r"[^A-Za-z]+" => "_")): ", r === true ? "PASS" : "FAIL $r")
    flush(stdout)
end
same(got, want) = isequal(got, want) ? true : "got $(repr(got)), wanted $(repr(want))"
thrown(f) = try
    f()
    nothing
catch e
    e
end
# Freed strings are written over: collect, and allocate many of their size.
churn() = (for _ in 1:4 GC.gc(); global junk = [string("x", i, "yyyyyyyy") for i in 1:20_000] end; CF.sweep(); nothing)
fresh(i) = string("label-", i)          # a new String at every call

# ── a const char* given back ─────────────────────────────────────────────────

greet(n) = T.ot_greet_abi_cxx11(n)
probe("a String, a SubString, a symbol's text and one that is empty") do
    texts = Any["julia", SubString("a julia b", 3, 7), string(:julia), ""]
    same([greet(T.ManagedNamed(name = () -> t)) for t in texts], ["hello julia", "hello julia", "hello julia", "hello "])
end
probe("nothing is a null pointer") do
    same(greet(T.ManagedNamed(name = () -> nothing)), "hello (null)")
end
probe("a pointer passes as it did") do
    s = "constant\0"
    same(GC.@preserve(s, greet(T.ManagedNamed(name = () -> pointer(s)))), "hello constant")
end
probe("the same text is the same address") do
    same(T.ot_same_address(T.ManagedNamed(name = () -> fresh(1))), true)
end
probe("C++ keeps the pointer") do
    n = T.ManagedNamed(name = () -> fresh(77))
    T.ot_keep_name(n)
    churn()
    foreach(_ -> greet(n), 1:100)
    GC.@preserve n same(T.ot_kept_name_abi_cxx11(), "label-77")
end
probe("two results held at once") do
    n = T.ManagedNamed(name = () -> "n", label = i -> (GC.gc(false); fresh(i)))
    same(T.ot_both_labels_abi_cxx11(n, 1, 2), "label-1,label-2")
end
probe("the class's own version") do
    same(T.ot_both_labels_abi_cxx11(T.ManagedNamed(name = () -> "n"), 1, -1), "own,(null)")
end
probe("from several threads of the library") do
    n = T.ManagedNamed(name = () -> "n", label = i -> string(i))
    same(T.ot_race_labels(n, 4, 2000), 0)
end
probe("a text with a zero byte, and what is no text, are errors") do
    a = thrown(() -> greet(T.ManagedNamed(name = () -> "a\0b")))
    b = thrown(() -> greet(T.ManagedNamed(name = () -> 5)))
    same((a isa ArgumentError && occursin("NUL", a.msg), b isa MethodError), (true, true))
end
probe("a std::function that gives a const char*") do
    same((T.ot_call_text_abi_cxx11(fresh, 3), T.ot_call_text_abi_cxx11(i -> nothing, 3)), ("label-3", "(null)"))
end
probe("a std::function the library keeps") do
    T.ot_keep_text_function(fresh)
    churn()
    r = T.ot_kept_function_labels_abi_cxx11(4, 5)
    T.ot_drop_text_function()
    churn()
    same((r, CF.alive()), ("label-4,label-5", 0))
end

probe("a string is refused where C++ may write, and a kept buffer passes") do
    buf = UInt8[0x61, 0x00]
    named(; kw...) = T.ManagedNamed(; name = () -> "n", kw...)
    refused(f) = (e = thrown(f); e isa ArgumentError && occursin("may write", e.msg))
    a = refused(() -> T.ot_fill_buffer(named(buffer = () -> fresh(1))))
    b = refused(() -> T.ot_first_byte(named(bytes = () -> fresh(1))))
    r = GC.@preserve buf (T.ot_first_byte(named(bytes = () -> pointer(buf))), T.ot_fill_buffer(named(buffer = () -> pointer(buf))))
    same((a, b, r, buf[1], T.ot_first_byte(named(bytes = () -> nothing))), (true, true, (0x61, 1), UInt8('x'), -1))
end

# ── a std::string to fill ────────────────────────────────────────────────────

const LONG = "a text longer than the short buffer of any std::string there is, 1234567890"
build(create, start = "head:"; n = 3) = T.ot_build(T.ManagedFilter(create = create), n, start)

probe("append to it") do
    same(build((n, dst) -> append!(T.std_string(dst), "x"^n)), "head:xxx|")
end
probe("replace it, short and long, each over the other") do
    set(text) = (n, dst) -> (T.std_string(dst)[] = text)
    same([build(set(a), b) for a in ("", "new", LONG) for b in ("", "old", LONG * "!")],
         [a * "|" for a in ("", "new", LONG) for _ in 1:3])
end
probe("many writes to one, and its own text") do
    f(n, dst) = (s = T.std_string(dst); for i in 1:n; append!(s, string(i), ","); end; append!(s, s); s[] = SubString(s[], 6))
    want = "head:" * join((string(i, ",") for i in 1:200))
    same(build(f; n = 200), (want * want)[6:end] * "|")
end
probe("bytes, a zero byte among them, and the vector left as it was") do
    b = UInt8[0x00, 0xff, 0x41]
    got = build((n, dst) -> append!(T.std_string(dst), b, "é\0"))
    same((codeunits(got), b), (codeunits("head:\0\xffAé\0|"), UInt8[0x00, 0xff, 0x41]))
end
probe("read what C++ put there") do
    seen = Any[]
    build((n, dst) -> (s = T.std_string(dst); push!(seen, s[], s == "head:", length(s)); nothing))
    same(seen, Any["head:", true, 5])
end
probe("the address passes to the library as it did") do
    same(build((n, dst::Ptr{Cvoid}) -> T.ot_append_twice(dst, n)), "head:33|")
end
probe("the string passes to the library as the object") do
    same(build((n, dst) -> T.ot_append_twice(T.std_string(dst), n)), "head:33|")
end
probe("Julia never ends it") do
    before = RepliBuild.StdStrings.LASTING_ENDED[]
    r = build((n, dst) -> (s = T.std_string(dst); s[] = LONG; RepliBuild.release!(s); s = nothing; GC.gc()))
    same((r, RepliBuild.StdStrings.LASTING_ENDED[] - before), (LONG * "|", 0))
end
probe("by reference, and the class's own") do
    f = T.ManagedFilter(create = (n, d) -> nothing, shorten = s -> (T.std_string(s)[] = "short"))
    g = T.ManagedFilter(create = (n, d) -> nothing)
    same((T.ot_shortened(f, LONG), T.ot_shortened(g, "x")), ("short", "x/own"))
end
probe("through a std::function") do
    same(T.ot_filled(s -> append!(T.std_string(s), "def"), "abc"), "abcdef")
end
probe("a null pointer is an error that comes back") do
    e = thrown(() -> T.ot_build_none_abi_cxx11(T.ManagedFilter(create = (n, d) -> append!(T.std_string(d), "x"))))
    same(e isa ArgumentError && occursin("null pointer", e.msg), true)
end
probe("a string Julia made is written the same way") do
    s = T.std_string("a")
    s[] = LONG
    append!(s, "b", "c")
    r = (s[], String(s))
    RepliBuild.release!(s)
    same((r, thrown(() -> (s[] = "x")) isa ArgumentError), ((LONG * "bc", LONG * "bc"), true))
end

# ── a va_list ────────────────────────────────────────────────────────────────

lines = String[]
function logv(format, ap)
    buf = zeros(UInt8, 4096)
    @ccall vsnprintf(buf::Ptr{UInt8}, length(buf)::Csize_t, format::Cstring, ap::Ptr{Cvoid})::Cint
    push!(lines, GC.@preserve buf unsafe_string(pointer(buf)))
    nothing
end
probe("a va_list, read by the C library with its format") do
    l = T.ManagedLogger(logv = logv)
    T.ot_log_line(l, 7, 2.5, "text")
    T.ot_log_line(l, -1, 0.125, "é")
    same((lines, T.ot_first_of(l, 42)), (["n=7 x=2.50 s=text", "n=-1 x=0.12 s=é"], 42))
end
probe("a function given for one that takes a va_list alone") do
    l = T.ManagedLogger(logv = logv, first = ap -> ap == C_NULL ? 0 : 5)
    same(T.ot_first_of(l, 42), 5)
end

probe("a class's inline members take the va_list, and a default beside it") do
    r = Ref(T.Reader(100))
    read(f) = T.ot_first_of(T.ManagedLogger(logv = logv, first = f), 7)
    same((read(ap -> T.ot_Reader_next(r, ap)), read(ap -> T.ot_Reader_plus(r, ap)), read(ap -> T.ot_Reader_plus(r, ap, 20))), (107, 12, 27))
end

println("PROBE_DONE")
