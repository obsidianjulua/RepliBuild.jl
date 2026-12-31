# Subprocess probe for test_integer_params_live.jl. One "PROBE <case>: PASS|FAIL …"
# line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_integer_params.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)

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
raises(p, what, T, f) = (e = try f() catch e; e end; e isa T || push!(p, "$what: got $(repr(e)), want a $T"))

probe("a_character_type") do p
    for x in (200, 0xc8, Int32(200), big(200))
        check(p, "of_uchar($(typeof(x)))", M.ip_of_uchar(x), 200)
        check(p, "of_cuchar($(typeof(x)))", M.ip_of_cuchar(x), 200)
    end
    for x in (-5, Int8(-5), Int16(-5), big(-5))
        check(p, "of_schar($(typeof(x)))", M.ip_of_schar(x), -5)
        check(p, "of_cschar($(typeof(x)))", M.ip_of_cschar(x), -5)
    end
end

probe("out_of_range") do p
    raises(p, "of_uchar(256)", InexactError, () -> M.ip_of_uchar(256))
    raises(p, "of_uchar(-1)", InexactError, () -> M.ip_of_uchar(-1))
    raises(p, "of_schar(200)", InexactError, () -> M.ip_of_schar(200))
    raises(p, "of_uchar(1.0)", MethodError, () -> M.ip_of_uchar(1.0))
end

probe("every_width_through_a_thunk") do p
    want = 200 + 2 * -5 + 3 * 60000 + 4 * -300 + 5 * 4_000_000_000 + 6 * -70000 + 7 * 2^40 + 8 * -(2^41)
    check(p, "Int", M.ip_mixed(200, -5, 60000, -300, 4_000_000_000, -70000, 2^40, -(2^41)), want)
    check(p, "exact", M.ip_mixed(0xc8, Int8(-5), UInt16(60000), Int16(-300), UInt32(4_000_000_000), Int32(-70000), UInt64(2^40), -(2^41)), want)
    # Narrower than C's: widened before the thunk reads it.
    check(p, "Int8", M.ip_mixed(ntuple(_ -> Int8(1), 8)...), 36)
end

probe("beside_an_int") do p
    check(p, "over(5)", M.ip_over(5), 2005)
    check(p, "over(0x05)", M.ip_over(0x05), 1005)
    check(p, "over(Int8(5))", M.ip_over(Int8(5)), 2005)
end

probe("beside_a_bool_or_an_enum") do p
    check(p, "flag(true)", M.ip_flag(true), 2001)
    check(p, "flag(0x05)", M.ip_flag(0x05), 1005)
    raises(p, "flag(5)", MethodError, () -> M.ip_flag(5))
    check(p, "mode(B)", M.ip_mode(M.B), 2005)
    check(p, "mode(0x05)", M.ip_mode(0x05), 1005)
    check(p, "mode(5)", M.ip_mode(5), 2005)
end

probe("beside_what_takes_no_integer") do p
    check(p, "text(5)", M.ip_text(5), 1005)
    check(p, "text(\"abc\")", M.ip_text("abc"), 2003)
    check(p, "real(5)", M.ip_real(5), 1005)
    check(p, "real(5.0)", M.ip_real(5.0), 2005)
end

probe("a_constructor") do p
    r = Ref(M.Rgb_unsigned_char())
    M.ip_Rgb_unsigned_char_Rgb(r, 200, 20, 2)
    check(p, "sum", M.ip_sum(r[]), 222)
end

probe("a_variadic_function") do p
    check(p, "total(200, 7)", M.ip_total_Cint(200, 7), 207)
    check(p, "total(0xc8, 7)", M.ip_total_Cint(0xc8, 7), 207)
end

println("PROBE_DONE")
