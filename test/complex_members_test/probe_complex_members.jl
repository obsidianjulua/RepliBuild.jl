# Calls the wrapper test_complex_members_live.jl built, in a process of its own.
#   julia probe_complex_members.jl <wrapper.jl>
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
said(m) = M.cm_text(M.cm_frame(), String(m))
put!(m, x) = (RB.setmember!(M.cm_frame(), m, x); said(m))
pt(x, y) = M.setproperties(M.Pt(); x, y)
got(T, m) = convert(T, RB.member(M.cm_frame(), m))

probe("array_members_read") do
    all_of(got(NTuple{3,Cint}, :dims) == (1, 2, 3), got(NTuple{2,Float64}, :origin) == (0.5, 1.5),
           got(NTuple{2,NTuple{2,Int16}}, :grid) == ((1, 2), (3, 4)), got(NTuple{2,UInt8}, :modes) == (0, 7),
           [(p.x, p.y) for p in got(NTuple{2,M.Pt}, :pts)] == [(1, 1.5), (2, 2.5)],
           got(NTuple{4,Cint}, :fixed) == (8, 9, 10, 11),
           reinterpret(NTuple{2,Cint}, RB.member(M.cm_frame(), :two)) == (1, 2),       # no struct for it: bytes, as before
           # What `member` gives is the wrapper's struct, as it was.
           convert(NTuple{3,Cint}, M.cm_snapshot().dims) == (1, 2, 3), RB.member(M.cm_frame(), :dims) isa M.array_int_3UL, RB.member(M.cm_frame(), :z) isa M.complex_double)
end
probe("array_members_written") do
    all_of(put!(:dims, (4, 5, 6)) == "4 5 6", put!(:dims, [7, 8, 9]) == "7 8 9", put!(:origin, (1, 2.5)) == "1 2.5",
           put!(:pts, (pt(3, 3.5), pt(4, 4.5))) == "3:3.5 4:4.5", put!(:modes, (M.On, 0)) == "7 0", put!(:two, (3, 4)) == "3 4",
           put!(:grid, ((5, 6), (7, 8))) == "5678",
           put!(:dims, convert(M.array_int_3UL, Cint.((1, 2, 3)))) == "1 2 3")      # the struct still goes
end
probe("array_members_refused") do
    all_of(throws(() -> RB.setmember!(M.cm_frame(), :dims, (1, 2)), ArgumentError, "3 values"),
           throws(() -> RB.setmember!(M.cm_frame(), :dims, 3), ArgumentError, "3 values"),
           throws(() -> RB.setmember!(M.cm_frame(), :dims, (1, 2, 2.5)), InexactError),
           throws(() -> RB.setmember!(M.cm_frame(), :fixed, (1, 2, 3, 4)), ArgumentError, "const"),
           said(:dims) == "1 2 3", said(:fixed) == "8 9",
           # The library's own `array`, which holds one more than it counts.
           throws(() -> RB.setmember!(M.cm_frame(), :look, (1, 2)), ArgumentError),
           throws(() -> RB.setmember!(M.cm_frame(), :alone, (1, 2, 3, 4, 5)), ArgumentError),
           throws(() -> convert(NTuple{2,Cint}, RB.member(M.cm_frame(), :look)), MethodError),
           # C++ does not copy an array of strings as its bytes.
           throws(() -> RB.setmember!(M.cm_frame(), :names, ("x", "y")), ArgumentError))
end
probe("complex_members") do
    all_of(got(ComplexF64, :z) == 1.0 - 2.0im, put!(:z, 3.0 + 4.0im) == "3 4", put!(:z, 5 + 6im) == "5 6", put!(:z, 7) == "7 0",
           put!(:z, M.complex_double(1.0 - 2.0im)) == "1 -2",
           put!(:taps, (5 + 6im, 7.0 + 8.0im)) == "5 6 7 8",
           throws(() -> RB.setmember!(M.cm_frame(), :z, "3"), ArgumentError, "ComplexF64"),
           put!(:samples, [1.0 + 2.0im, 3.0 + 0.0im]) == "1,2 3,0 ")
end
probe("one_number") do
    r = Ref(1.0 + 2.0im)
    s = Ref(M.complex_double(1.0 + 2.0im))
    M.cm_rotate(r); M.cm_rotate(s)
    all_of(M.cm_abs_value(3.0 + 4.0im) == 5.0, M.cm_abs_value(3 + 4im) == 5.0, M.cm_abs_value(M.complex_double(3.0 + 4.0im)) == 5.0,
           M.cm_abs_ref(3.0 + 4.0im) == 5.0, M.cm_abs_ref(3f0 + 4f0im) == 5.0, M.cm_abs_ref(Ref(3.0 + 4.0im)) == 5.0,
           M.cm_abs_ref(Ref(M.complex_double(3.0 + 4.0im))) == 5.0, M.cm_abs_quiet(3.0 + 4.0im) == 25.0,
           M.cm_real_f(1 + 2im) == 21f0, r[] == -2.0 + 1.0im, s[]._M_value == -2.0 + 1.0im,
           throws(() -> M.cm_rotate(1.0 + 2.0im), ArgumentError, "Ref{ComplexF64}"),
           throws(() -> M.cm_rotate(Ref(1f0 + 2f0im)), MethodError),
           throws(() -> M.cm_abs_value("3"), MethodError),
           # What a function returns is what it was.
           M.cm_twice(1.0 + 2.0im) isa M.complex_double, convert(ComplexF64, M.cm_twice(1.0 + 2.0im)) == 2.0 + 4.0im)
end
probe("vectors") do
    v = [1.0 + 2.0im, 3.0 + 0.0im]
    w = copy(v); M.cm_conj_all(w)
    f = ComplexF32.(v)
    i = [1 + 2im]
    s = M.complex_double.(v); M.cm_conj_all(s)
    all_of(M.cm_sum_im(v) == 204.0, M.cm_sum_im([1 + 2im]) == 201.0, M.cm_sum_im([1.0, 2.0]) == 3.0, M.cm_sum_im(ComplexF64[]) == 0.0,
           M.cm_sum_im(M.complex_double.(v)) == 204.0, M.cm_sum_im(view(v, 1:1)) == 201.0, M.cm_sum_im_f(v) == 204f0, M.cm_sum_im_f(f) == 204f0,
           w == [1.0 - 2.0im, 3.0 - 0.0im, 4.0 - 2.0im], [convert(ComplexF64, z) for z in s] == w, v == [1.0 + 2.0im, 3.0 + 0.0im],
           (M.cm_conj_all(i); i == [1 - 2im, 1 - 2im]),
           M.cm_count_all([v, [1.0 + 0.0im]]) == 25, M.cm_ramp(2) isa Vector{M.complex_double},
           M.cm_sum_im(M.cm_ramp(2)) == -297.0, M.cm_list_im(v) == 204.0, M.cm_list_im(M.complex_double.(v)) == 204.0,
           M.cm_il_im(v) == 204.0, M.cm_il_im((1 + 2im, 3)) == 204.0, M.cm_il_im(M.complex_double.(v)) == 204.0,
           throws(() -> M.cm_sum_im(["x"]), MethodError))
end
probe("views") do
    v = [1.0 + 2.0im, 3.0 + 0.0im]
    all_of(M.cm_span_im(v) == 204.0, M.cm_span_im([1 + 2im]) == 201.0,
           (M.cm_span_scale(v, 2.0); v == [2.0 + 4.0im, 6.0 + 0.0im]),                 # the caller's own memory
           (M.cm_span_scale(view(v, 2:2), 0.5); v == [2.0 + 4.0im, 3.0 + 0.0im]),
           throws(() -> M.cm_span_scale([1 + 2im], 2.0), ArgumentError, "Vector{ComplexF64}"))
end
probe("overloads") do
    z = 1.0 + 2.0im
    all_of(M.cm_kind(z) == 1, M.cm_kind(1 + 2im) == 1, M.cm_kind(1.0) == 2, M.cm_width(z) == 16, M.cm_width(ComplexF32(z)) == 8, M.cm_width(Ref(z)) == 16,
           throws(() -> M.cm_width(1 + 2im), MethodError),
           M.cm_which([z]) == 1, M.cm_which([ComplexF32(z)]) == 2, M.cm_which([1.0]) == 3, M.cm_which([M.complex_double(z)]) == 1,
           # Beside a pointer to the struct, whose vector goes to the pointer as it did.
           M.cm_where([M.complex_double(z)]) == 2)
end
println("PROBE_DONE")
