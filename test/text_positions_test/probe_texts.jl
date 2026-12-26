# Called by test_text_positions_live.jl in a child: probe_texts.jl <wrapper>
# One PROBE line per case, then PROBE_DONE.
const M = include(abspath(ARGS[1]))
const RB = M.RepliBuild

# The wrapper's name for a function: one whose return type or parameter names std::string
# has libstdc++'s ABI tag in its symbol, and so in its Julia name.
struct Names end
const W = Names()
function Base.getproperty(::Names, n::Symbol)
    isdefined(M, n) && return getfield(M, n)
    m = match(r"^(.*?)(_held|_ptr)?$", String(n))
    return getfield(M, Symbol(m[1], "_abi_cxx11", something(m[2], "")))
end

function probe(f, name)
    r = try
        f()
    catch e
        "threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE ", name, ": ", r === true ? "PASS" : "FAIL " * string(r))
end
# Every pair equal, or what is not.
same(pairs...) = (bad = [i => p for (i, p) in enumerate(pairs) if !isequal(p[1], p[2])]; isempty(bad) ? true : bad)
throws(f, T, words...) = try
    f(); "no error"
catch e
    e isa T && all(w -> occursin(w, sprint(showerror, e)), words) ? true : e
end
# 2-, 3- and 4-byte code points, a NUL and nothing.
const TEXTS = ["plain", "", "é ß", "€ 漢字", "😀 a \U10ffff", "nul\0inside", "x"^300 * "é"]

probe("a_ref_the_function_writes") do
    r = Ref("abc")
    W.tp_append(r, "é, long enough that no short buffer holds it")
    q = Ref(SubString("xabcx", 2, 4)); W.tp_append(q, "d")
    a = Ref{AbstractString}("any"); W.tp_append(a, "!")
    e = Ref(""); W.tp_append(e, "")
    s = Ref("old"); old = W.tp_swap_out(s, "new")
    (x, y) = (Ref("x"), Ref("y")); W.tp_cross(x, y)
    same(r[] => "abcé, long enough that no short buffer holds it", q[] => "abcd", a[] => "any!", e[] => "",
         (old, s[]) => ("old", "new"), (x[], y[]) => ("y", "x"))
end
probe("a_ref_after_a_throw") do
    r = Ref("before")
    t = try W.tp_fail_after(r); false catch; true end
    same(t => true, r[] => "before")
end
probe("a_bare_string_is_refused") do
    for bad in ("abc", SubString("abc", 1, 2))
        t = throws(() -> W.tp_append(bad, "x"), ArgumentError, "Ref", "std_string")
        t === true || return t
    end
    r = Ref("one")
    throws(() -> W.tp_cross(r, r), ArgumentError, "two")
end
probe("an_object_that_keeps_it") do
    t = throws(() -> W.ManagedSink(Ref("x")), ArgumentError, "keep the reference", "std_string(text)")
    t === true || return t
    s = W.std_string("out: ")
    k = W.ManagedSink(s)
    W.tp_Sink_put(k, "a"); W.tp_Sink_put(k, "b")
    same(String(s) => "out: ab")
end
probe("the_objects_that_passed_still_do") do
    s = W.std_string("last"); W.tp_append(s, "ing")
    rs = Ref(s); W.tp_append(rs, "!")
    p = RB.StdStrings.address(s)
    GC.@preserve s W.tp_append(p, "?")
    same(String(s) => "lasting!?")
end
probe("beside_a_const_string") do
    s = W.std_string("a")
    r = Ref("a")
    same(W.tp_which_ref("a") => 2, W.tp_which_ref(s) => 1, W.tp_which_ref(r) => 1, r[] => "a!", String(s) => "a!",
         W.tp_which_out(Ref("a")) => 1, W.tp_which_out(Ref(Cint(1))) => 2)
end
probe("strings_as_views") do
    v = ["ab", "é", "", "nul\0"]
    n = sum(ncodeunits, v)
    same(W.tp_total(v) => n, W.tp_total(view(v, 1:2)) => 4, W.tp_total(SubString.(["xab"], 2)) => 2, W.tp_total(String[]) => 0,
         W.tp_total(Any["a", "bc"]) => 3, W.tp_joined(v) => join(v .* "|"), W.tp_joined_span(v) => join(v .* "|"),
         W.tp_joined_list(v) => join(v .* "|"), W.tp_joined_list(("x", "y")) => "x|y|",
         W.tp_wide_total(["ab", "é€😀"]) => 5, W.tp_nested_total([["a", "bc"], String[], ["é"]]) => 5)
end
probe("views_come_back_as_strings") do
    t = join(("word$(i)é" for i in 1:200), ' ')
    held = W.tp_fixed_words_held()
    same(W.tp_words(t) => String.(split(t, ' ')), W.tp_fixed_words() => ["one", "", "drei"], W.tp_kept_words() => ["kept", "words"],
         W.tp_total(held) => 7, W.tp_total(W.tp_kept_words_ptr()) => 9)
end
probe("views_over_garbage_collected_strings") do
    f(i) = W.tp_total([string("s", i, "é"^k) for k in 1:20])
    ok = all(i -> f(i) == sum(ncodeunits(string("s", i)) + 2k for k in 1:20), 1:3000)
    GC.gc()
    same(ok => true)
end
probe("views_beside_strings") do
    same(W.tp_which_words(["a"]) => 2, W.tp_which_words(W.tp_fixed_words_held()) => 1)
end
probe("paths") do
    p = W.tp_path_join("a dir", "é.txt")
    up = Ref("a/b/c"); W.tp_path_up(up)
    held = W.tp_path_join_held("a", "b")
    W.tp_path_up(held)
    same(W.tp_path_length("a/b.txt") => 7, W.tp_path_length(SubString("a/b", 1, 1)) => 1, W.tp_path_length("") => 0,
         W.tp_path_extension("x/" * "y"^80 * ".tar") => ".tar", p => "a dir/é.txt", W.tp_path_kept() => "a/kept/pfad é",
         W.tp_path_length(W.tp_path_kept_ptr()) => ncodeunits("a/kept/pfad é"), up[] => "a/b", String(held) => "a",
         W.tp_path_extension(W.std_filesystem_path("q.z")) => ".z", W.tp_path_join(held, "c") => "a/c")
end
probe("a_path_that_lasts") do
    p = W.std_filesystem_path("kept/by/the/library/longer/than/a/short/buffer")
    W.tp_path_keep(p)
    GC.gc()
    n = GC.@preserve p W.tp_path_kept_length()
    s = String(p)
    RB.release!(p)
    same(n => ncodeunits(s), RB.isalive(p) => false, throws(() -> String(p), ArgumentError, "released") => true)
end
probe("a_path_beside_others") do
    io = IOBuffer("x")
    p = W.std_filesystem_path("p")
    same(W.tp_which_path("s") => 2, W.tp_which_path(p) => 1, W.tp_which_path_c("s") => 2, W.tp_which_path_c(p) => 1,
         W.tp_which_path_in("s") => 2, W.tp_which_path_in(io) => 2, W.tp_which_path_in(p) => 1,
         W.tp_which_path_int("s") => 1, W.tp_which_path_int(3) => 2, W.tp_which_path_int(p) => 1)
end
probe("every_encoding_and_back") do
    for s in TEXTS
        r = same(W.tp_wtwice(s) => s * s, W.tp_u8twice(s) => s * s, W.tp_u16twice(s) => s * s, W.tp_u32twice(s) => s * s,
                 W.tp_wlen(s) => length(s), W.tp_wsum(s) => sum(Int ∘ codepoint, s; init = 0),
                 W.tp_u16sum(s) => sum(Int, transcode(UInt16, s); init = 0),
                 W.tp_u16view_sum(s) => sum(Int, transcode(UInt16, s); init = 0), W.tp_wview_len(s) => length(s),
                 String(W.std_wstring(s)) => s, String(W.std_u8string(s)) => s, String(W.std_u16string(s)) => s, String(W.std_u32string(s)) => s)
        r === true || return s => r
    end
    same(W.tp_wlong(500) => "€"^500, W.tp_wkept() => "kept é€😀", W.tp_wlen(W.tp_wkept_ptr()) => 8)
end
probe("text_that_is_not_valid") do
    # What `transcode` does: a malformed byte has no code point; a lone surrogate passes.
    same(throws(() -> W.tp_wlen("a\xffb"), Base.InvalidCharError) => true, throws(() -> W.tp_u16sum("a\xffb"), Base.InvalidCharError) => true,
         W.tp_u16twice("\ud800") => "\ud800\ud800", W.tp_u8twice("\xff") => "\xff\xff")
end
probe("wide_text_written_and_held") do
    r = Ref("é"); W.tp_wappend(r, "😀")
    h = W.tp_wtwice_held("ab"); W.tp_wappend(h, "c")
    n = W.tp_wlen(h)
    same(r[] => "é😀", String(h) => "ababc", n => 5, W.tp_wtwice(h) => "ababcababc", String(h) => "ababc",
         throws(() -> W.tp_wappend("bare", "x"), ArgumentError, "Ref") => true)
end
probe("wide_beside_others") do
    w = W.std_wstring("w")
    same(W.tp_which_wide("s") => 2, W.tp_which_wide(w) => 1, W.tp_which_wide_int("s") => 1, W.tp_which_wide_int(1) => 2)
end
probe("a_class_that_owns_its_characters") do
    n0 = W.tp_labels_alive()
    l = W.make_Label("né")
    a = (W.tp_label_length("né\0x"), W.tp_label_length_value("abc"), W.tp_label_length(l), W.tp_label_length_value(l))
    t = W.tp_label_twice("ab")
    s = (String(l), t isa RB.CxxObjects.Owned, String(t))
    during = W.tp_labels_alive() - n0
    RB.release!(l); RB.release!(t)
    same(a => (5, 3, 3, 3), s => ("né", true, "abab"), during => 2, W.tp_labels_alive() => n0)
end
probe("members") do
    e = W.tp_make_entry(3)
    p = W.tp_shared_entry()
    r1 = same(e.title => "title €", e.code => "code 😀", e.where => "dir/file.txt", RB.member(p, :title) => "title €",
              e.mark => "mark 😀", throws(() -> RB.setmember!(p, :mark, "x"), ArgumentError, "view") => true)
    r1 === true || return r1
    RB.setmember!(p, :title, "néw 😀"); RB.setmember!(p, :where, "o/p"); RB.setmember!(e, :code, W.std_u16string("held"))
    same(RB.member(p, :title) => "néw 😀", W.tp_entry_title_length(p) => 5, RB.member(p, :where) => "o/p", e.code => "held",
         throws(() -> RB.setmember!(p, :title, 3), ArgumentError) => true)
end
probe("nothing_leaks") do
    function round()
        for _ in 1:2000
            W.tp_wtwice("x"^200); W.tp_path_join("a"^200, "b"^200); W.tp_append(Ref("y"^200), "z"); W.tp_words("a b "^50)
            W.tp_which_path_int("p"^200)
        end
        GC.gc()
    end
    used() = ccall(:mallinfo2, NTuple{10,Csize_t}, ())[8]
    round()
    a = used(); round(); b = used()
    b < a + 200_000 ? true : "grew by $(Int(b) - Int(a)) bytes"
end
println("PROBE_DONE")
