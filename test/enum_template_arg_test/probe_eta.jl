# Subprocess probe for test_enum_template_args_live.jl: makes each
# specialization of test/enum_template_arg_test from Julia, through the
# constructors the build's forced unit defined ([types] records) and the
# members explicit instantiation defined ([types] templates), and compares
# what the library gives with what C++ gave for the same calls (expect.cpp's
# output, a file of "<case> <value>" lines). In a child so a wrong binding
# cannot take the suite down. Prints one "PROBE <case>: PASS|FAIL …" line
# each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_eta.jl <wrapper_path> <expected_path>

wrapper, expected_path = ARGS
const M = include(wrapper)
const WANT = Dict(String(a) => parse(Int, b) for (a, b) in (split(l) for l in eachline(expected_path) if !isempty(strip(l))))

function probe(f, name)
    verdict = try
        got = Int(f())
        want = WANT[name]
        got == want ? "PASS" : "FAIL got $got, C++ gives $want"
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
end

# [types] records: the forced unit's constructors, on Julia storage.
probe("paint_default") do
    r = Ref(M.Paint_eta_Color_1()); M.eta_Paint_eta_Color1_Paint(r); r[].v
end
probe("paint_int") do
    r = Ref(M.Paint_eta_Color_1()); M.eta_Paint_eta_Color1_Paint(r, 5); r[].v
end
probe("notch_default") do
    r = Ref(M.Notch_short_minus_16382()); M.eta_Notch_shortminus16382_Notch(r); r[].v
end
probe("notch_int") do
    r = Ref(M.Notch_short_minus_16382()); M.eta_Notch_shortminus16382_Notch(r, 10); r[].v
end
probe("flag_default") do
    r = Ref(M.Flag_true()); M.eta_Flag_true_Flag(r); r[].v
end
probe("count_default") do
    r = Ref(M.Count_7U()); M.eta_Count_7u_Count(r); r[].v
end
probe("holder_default") do
    r = Ref(M.Holder_eta_Notch_short_minus_2_eta_Color_2())
    M.eta_Holder_eta_Notch_shortminus2_eta_Color2_Holder(r)
    r[].t.v * 10 + r[].c
end
# Not plain data: made with `new`, owned by its Managed type, read in place.
gear_v(m) = unsafe_load(Base.unsafe_convert(Ptr{M.Gear_eta_Mode_minus_3}, m)).v
probe("gear_default") do
    m = M.ManagedGear_eta_Mode_minus_3(); v = gear_v(m); M.RepliBuild.release!(m); v
end
probe("gear_two") do
    m = M.ManagedGear_eta_Mode_minus_3(5, 3); v = gear_v(m); M.RepliBuild.release!(m); v
end
probe("gear_one") do                                   # the header's default for `scale`
    m = M.ManagedGear_eta_Mode_minus_3(5); v = gear_v(m); M.RepliBuild.release!(m); v
end
# [types] templates: the specialization's members, instantiated.
probe("paint_blue_get") do
    r = Ref(M.Paint_eta_Color_2()); M.eta_Paint_eta_Color2_Paint(r, 3); M.eta_Paint_eta_Color2_get(r)
end
probe("paint_blue_plus") do
    r = Ref(M.Paint_eta_Color_2()); M.eta_Paint_eta_Color2_Paint(r, 3); M.eta_Paint_eta_Color2_plus(r, 4)
end
probe("gear_fast_get") do
    r = Ref(M.Gear_eta_Mode_2()); M.eta_Gear_eta_Mode2_Gear(r, 4, 5); M.eta_Gear_eta_Mode2_get(r)
end
probe("notch_minus2_get") do
    r = Ref(M.Notch_short_minus_2()); M.eta_Notch_shortminus2_Notch(r, 9); M.eta_Notch_shortminus2_get(r)
end
println("PROBE_DONE")
