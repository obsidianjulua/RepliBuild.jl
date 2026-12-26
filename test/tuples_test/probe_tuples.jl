# Calls the wrapper test_tuples_live.jl built, in a process of its own.
#   julia probe_tuples.jl <wrapper.jl>
import RepliBuild
Base.include(Main, abspath(ARGS[1]))
const M = getfield(Main, Symbol(first(splitext(basename(ARGS[1])))))
const RB = RepliBuild

function probe(f, name)
    try
        r = f()
        println("PROBE $name: ", r === true ? "PASS" : "FAIL $(repr(r))")
    catch e
        println("PROBE $name: FAIL ", first(replace(sprint(showerror, e), '\n' => ' '), 300))
    end
end
all_of(xs...) = all(x -> x === true, xs) || xs
throws(f, T, said = "") = try f(); "returned" catch e; (e isa T && occursin(said, sprint(showerror, e))) || e end
said(m) = M.tp_rec_text(M.tp_rec(), String(m))
put!(m, x) = (RB.setmember!(M.tp_rec(), m, x); said(m))
const ID = Pair{Cint,Cdouble}
const IDC = Tuple{Cint,Cdouble,Cchar}

probe("by_value") do
    s = M.tp_pair_make(3, 2.5)
    t = M.tp_tup_make(1, 2.5, 3)
    all_of(M.tp_pair_sum(3 => 2.5) == 28, M.tp_pair_sum((3, 2.5)) == 28, M.tp_pair_sum(0x03 => 5//2) == 28, M.tp_pair_sum(s) == 28,
           M.tp_pair_sum_quiet(3 => 2.5) == 28, M.tp_pair_sum_quiet(s) == 28,
           M.tp_tup_sum((1, 2.5, 3)) == 326, M.tp_tup_sum((Cint(1), 2.5, Cchar(3))) == 326, M.tp_tup_sum(t) == 326, M.tp_tup_sum_quiet((1, 2.5, 3)) == 326,
           M.tp_one((7,)) == 7, M.tp_c_sum(1 => 2) == 21, M.tp_tup_sum((-1, 0.5, -2)) == -196)
end
probe("by_reference") do
    s = Ref(M.tp_pair_make(3, 2.5))
    t = Ref(M.tp_tup_make(1, 2.5, 3))
    all_of((f(3 => 2.5) == f((3, 2.5)) == f(Ref(3 => 2.5)) == f(Ref((Cint(3), 2.5))) == f(s) == 28 for f in (M.tp_pair_sum_ref, M.tp_pair_sum_move))...,
           (f((1, 2.5, 3)) == f(Ref((1, 2.5, 3))) == f(t) == 326 for f in (M.tp_tup_sum_ref, M.tp_tup_sum_move))...,
           M.tp_tup_sum_ref(M.tp_tup_kept()) == 659, M.tp_wide_sum(2^40 => 2) == 2^40 + 2,         # no struct for this one
           M.tp_nested((1 => 2) => 3) == M.tp_nested(((1, 2), 3)) == 321)
end
probe("written") do
    p = Ref(3 => 2.5)                                                       # converted back to its own type
    M.tp_pair_swap_in(p, 4)
    q = Ref(ID(3, 2.5)); M.tp_pair_swap_in(q, 4)
    a = Ref((3, 2.5)); M.tp_pair_swap_in(a, 4)
    s = Ref(M.tp_pair_make(3, 2.5)); M.tp_pair_swap_in(s, 4)
    t = Ref((1, 2.5, 3)); M.tp_tup_grow(t)
    w = Ref((1, 2, 3)); M.tp_wide_set(w)
    all_of(p[] === (7 => 5.0), q[] === ID(7, 5.0), a[] === (7, 5.0), convert(ID, s[]) === ID(7, 5.0), t[] === (2, 5.0, 6), w[] === (3, 3, 1),
           throws(() -> M.tp_pair_swap_in(3 => 2.5, 1), ArgumentError, "Ref"), throws(() -> M.tp_tup_grow((1, 2.5, 3)), ArgumentError, "Ref"))
end
probe("two_written") do
    (p, t) = (Ref(1 => 2.0), Ref((1, 2.0, 3)))
    r = M.tp_both_grow(p, t, false)
    (u, v) = (Ref(1 => 2.0), Ref((1, 2.0, 3)))
    failed = throws(() -> M.tp_both_grow(u, v, true), Exception, "after writing")
    # A result that does not fit the caller's own type raises, and its `Ref` is as it was.
    small = Ref((Int8(1), Int8(100), Int8(3)))
    all_of(r == 22.0 + 2 + 40 + 600, p[] === (2 => 2.0), t[] === (2, 4.0, 6), failed, u[] === (1 => 2.0), v[] === (1, 2.0, 3),
           throws(() -> M.tp_tup_grow(small), InexactError), small[] === (Int8(1), Int8(100), Int8(3)))
end
probe("elements") do
    n = Ref(Cint(5))
    GC.@preserve n begin
        p = Base.unsafe_convert(Ptr{Cint}, n)
        x = M.setproperties(M.Pt(); x = 1, y = 0.5)
        all_of(M.tp_rich((M.On, true, x, 2.0 + 3.0im, p, 0.5)) == 7 + 10 + 150 + 3000 + 50000 + 0.5,
               M.tp_rich((7, false, x, 1im, C_NULL, 0)) == 7 + 150 + 1000)
    end
end
probe("refused") do
    all_of(throws(() -> M.tp_pair_sum(2^40 => 2.5), InexactError), throws(() -> M.tp_pair_sum(3.5 => 2.5), InexactError),
           throws(() -> M.tp_pair_sum((1, 2.5, 3)), MethodError), throws(() -> M.tp_tup_sum(1 => 2.5), MethodError),
           throws(() -> M.tp_pair_sum("a" => 2.5), Exception), throws(() -> M.tp_tup_sum((1, 2.5, 300)), InexactError),
           # What only looks like a pair or a tuple, and one C++ does not copy as its bytes.
           throws(() -> M.tp_look_pair(1 => 2), MethodError), throws(() -> M.tp_look_tuple((1, 2)), MethodError),
           throws(() -> M.tp_named_len("key" => 5), MethodError))
end
probe("returns") do
    s = M.tp_pair_make(3, 2.5)
    t = M.tp_tup_make(1, 2.5, 3)
    n = M.tp_nested_make(1, 2, 3)
    all_of(s isa M.pair_int_double, t isa M.tuple_int_double_char,             # what a function returns did not move
           convert(ID, s) === ID(3, 2.5), convert(Pair, s) === ID(3, 2.5), convert(Tuple{Cint,Cdouble}, s) === (Cint(3), 2.5),
           convert(Pair{Int,Float32}, s) === (3 => 2.5f0), convert(IDC, t) === (Cint(1), 2.5, Cchar(3)), convert(Tuple, t) === (Cint(1), 2.5, Cchar(3)),
           convert(Tuple{Int,Int,Int}, M.tp_tup_make(1, 2.0, 3)) === (1, 2, 3), convert(ID, convert(Pair, n).first |> x -> M.tp_pair_make(convert(Pair, x).first, 0.0)) === ID(1, 0.0),
           convert(M.pair_int_double, 3 => 2.5) == s, convert(M.tuple_int_double_char, (1, 2.5, 3)) == t,
           convert(IDC, unsafe_load(M.tp_tup_kept())) === (Cint(4), 5.5, Cchar(6)))
end
probe("members") do
    r = M.tp_rec()
    first_ = all_of(convert(ID, RB.member(r, :pr)) === ID(3, 4.5), convert(IDC, RB.member(r, :tu)) === (Cint(1), 2.5, Cchar('c')),
                    RB.member(r, :pr) isa M.pair_int_double)
    all_of(first_, put!(:pr, 1 => 2.5) == "1 2.5", put!(:pr, (2, 3.5)) == "2 3.5", put!(:pr, M.tp_pair_make(4, 0.5)) == "4 0.5",
           put!(:tu, (9, 8.5, 7)) == "9 8.5 7", put!(:only, 6 => 65) == "6 65", put!(:alone, (66, 2^40)) == "66 $(2^40)",
           throws(() -> RB.setmember!(r, :pr, (1, 2.5, 3)), ArgumentError, "Pair{Int32, Float64}"), throws(() -> RB.setmember!(r, :pr, 3), ArgumentError, "Pair{Int32, Float64}"),
           throws(() -> RB.setmember!(r, :tu, 1 => 2.5), ArgumentError, "Tuple{Int32, Float64, Int8}"), throws(() -> RB.setmember!(r, :pr, 1.5 => 2.5), InexactError),
           throws(() -> RB.setmember!(r, :fixed, 1 => 2.5), ArgumentError, "const"), throws(() -> RB.setmember!(r, :named, "a" => 1), ArgumentError),
           throws(() -> RB.setmember!(r, :look, 1 => 2), ArgumentError),
           said(:pr) == "4 0.5", said(:tu) == "9 8.5 7", said(:fixed) == "8 8.5", said(:look) == "1 2 3", said(:named) == "key 5")
end
probe("overloads") do
    (d, i) = (M.tp_pair_make(1, 2.0), Cint(1))
    all_of(M.tp_over(i => 2.0) == 1, M.tp_over(i => i) == 2, M.tp_over((i, 2.0)) == 1, M.tp_over(5) == 3, M.tp_over(d) == 1,
           # A tuple of two is as much the pair as the tuple: neither takes it, and the pair goes to the pair.
           M.tp_near2(1 => 2.0) == 1, throws(() -> M.tp_near2((i, 2.0)), MethodError), M.tp_near2((1, 2.0, 3)) == 3, M.tp_near2(d) == 1,
           M.tp_plain(1 => 2.0) == 1, M.tp_plain((1, 2.0)) == 1, M.tp_plain(d) == 1, M.tp_plain(Ref(M.Pt())) == 2)
end
probe("methods") do
    b = M.ManagedBox(3 => 2.5)
    all_of(convert(ID, M.tp_Box_get(b)) === ID(3, 2.5), M.tp_Box_set(b, 1 => 2.0) == 3.0, M.tp_Box_set(b, (2, 2.0)) == 4.0, convert(ID, M.tp_Box_get(b)) === ID(2, 2.0),
           # Into storage of its own, which nothing but the call holds.
           all(i -> (GC.gc(false); M.tp_pair_sum_ref(i => 1.0) == i + 10 && M.tp_tup_sum_ref((i, 1.0, 1)) == i + 110), 1:50))
end
probe("inside_a_vector") do
    v = M.tp_tup_list(2)
    all_of(v == [(1, 1.5, 1), (2, 2.5, 2)], M.tp_tup_list_sum(v) == 1 + 15 + 100 + 2 + 25 + 200)
end
println("PROBE_DONE")
