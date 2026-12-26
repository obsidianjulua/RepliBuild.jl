# Subprocess probe for test_real_params_live.jl: `double` and `float` parameters
# called from Julia with every kind of real number, each result checked against
# what the C++ function C++ calls returns. One "PROBE <case>: PASS|FAIL …" line
# each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_real_params.jl <wrapper_path>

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
raised(f) = try f(); nothing catch e; e end
refuses(p, what, f) = (e = raised(f); e isa MethodError || push!(p, "$what: got $(repr(e)), want a MethodError"))

const REALS = (3, Int32(3), 0x03, big(3), Float16(3), 3.0f0, 3.0, big(3.0), 3 // 1)
const FLOATS = (1.5, 1.5f0, Float16(1.5), big(1.5), 3 // 2, pi)

probe("plain_call") do p
    for x in REALS
        check(p, "half($(typeof(x)))", M.rp_half(x), 1.5)
        check(p, "halff($(typeof(x)))", M.rp_halff(x), 3.0)
    end
    check(p, "half(true)", M.rp_half(true), 0.5)
    check(p, "half(pi)", M.rp_half(pi), Float64(pi) / 2)
    check(p, "halff(0.1)", M.rp_halff(0.1), Float64(0.1f0))
    check(p, "halff(1e300)", M.rp_halff(1e300), Inf)
    check(p, "halff(NaN)", M.rp_halff(NaN), NaN)
    check(p, "halff(2^53+1)", M.rp_halff(2^53 + 1), Float64(Float32(2^53 + 1)))
end

probe("through_a_thunk") do p
    for a in REALS, b in REALS
        check(p, "mixed($(typeof(a)), $(typeof(b)))", M.rp_mixed(a, b, 4), 334.0)
    end
    check(p, "mixed(1, 0.1, 0)", M.rp_mixed(1, 0.1, 0), 100 + Float64(0.1f0) * 10)
    # Every argument at its own width, mixed kinds side by side.
    check(p, "sum8", M.rp_sum8(1, 1.0, 1 // 1, 1.0f0, big(1), true, Float16(1), 0x01), 255.0)
end

probe("not_a_real_number") do p
    for (what, x) in ("a Complex" => 1.0 + 0im, "a String" => "1", "a Ref" => Ref(1.0), "a Vector" => [1.0], "nothing" => nothing)
        refuses(p, "half of $what", () -> M.rp_half(x))
        refuses(p, "mixed of $what", () -> M.rp_mixed(x, 1, 1))
    end
end

probe("beside_an_integer") do p
    for x in FLOATS
        check(p, "beside_int($(typeof(x)))", M.rp_beside_int(x), Int32(2))
        check(p, "beside_intf($(typeof(x)))", M.rp_beside_intf(x), Int32(2))
    end
    for x in (1, Int32(1), 0x01, big(1), true)
        check(p, "beside_int($(typeof(x)))", M.rp_beside_int(x), Int32(1))
        check(p, "beside_intf($(typeof(x)))", M.rp_beside_intf(x), Int32(1))
    end
end

probe("beside_the_other_floating_type") do p
    check(p, "a Float32", M.rp_beside_float(1.5f0), Int32(1))
    check(p, "a Float64", M.rp_beside_float(1.5), Int32(2))
    refuses(p, "an Int", () -> M.rp_beside_float(1))          # ambiguous in C++
end

probe("beside_a_bool") do p
    check(p, "true", M.rp_beside_bool(true), Int32(1))
    check(p, "1.5f0", M.rp_beside_bool(1.5f0), Int32(2))
    refuses(p, "an Int", () -> M.rp_beside_bool(1))           # ambiguous in C++
end

probe("beside_what_takes_no_number") do p
    for x in (1, 1.5, 1.5f0, 1 // 2, pi, true)
        for f in (M.rp_beside_text, M.rp_beside_string, M.rp_beside_vector, M.rp_beside_complex, M.rp_beside_function)
            check(p, "$f($(typeof(x)))", f(x), Int32(2))
        end
    end
    check(p, "text", M.rp_beside_text("1"), Int32(1))
    check(p, "a string", M.rp_beside_string("1"), Int32(1))
    check(p, "a vector", M.rp_beside_vector([1.0, 2.0]), Int32(12))
    check(p, "a vector of Int", M.rp_beside_vector([1, 2]), Int32(12))
    check(p, "a complex", M.rp_beside_complex(1.0 + 2.0im), Int32(1))
    check(p, "make_complex(1, 2)", M.rp_beside_complex(Ref(M.rp_make_complex(1, 2))), Int32(1))
    check(p, "a complex of Int", M.rp_beside_complex(1 + 2im), Int32(1))
    check(p, "a function", M.rp_beside_function(x -> x + 4), Int32(15))
end

# An enum took a number before a `double` did: those calls stay its own. An optional and a
# variant beside a `double` take no Julia value, so C++'s own choice is the `double`.
probe("beside_what_takes_numbers") do p
    check(p, "an enumerator", M.rp_beside_enum(M.Seven), Int32(107))
    check(p, "an Int at an enum", M.rp_beside_enum(7), Int32(107))
    check(p, "a Float64 at an enum", M.rp_beside_enum(7.0), Int32(2))
    for x in (1, 1.5, 1.5f0)
        check(p, "$(typeof(x)) at an optional", M.rp_beside_optional(x), Int32(2))
        check(p, "$(typeof(x)) at a variant", M.rp_beside_variant(x), Int32(2))
    end
end

probe("told_apart_by_another_argument") do p
    check(p, "two(1, s)", M.rp_two(1, "s"), Int32(1))
    check(p, "two(1.5, s)", M.rp_two(1.5, "s"), Int32(2))
    check(p, "two(1.5f0, s)", M.rp_two(1.5f0, "s"), Int32(2))
end

probe("made_with_new") do p
    for x in (3, 3.0, 3.0f0, 3 // 1)
        d = M.ManagedDial(x)
        check(p, "at", M.rp_Dial_at(d), 3.0)
        d = M.ManagedDial(x, 2)
        check(p, "turn(2)", M.rp_Dial_turn(d, 2), 1007.0)       # the int one: 2 clicks of the step 2
        check(p, "turn(0.5f0)", M.rp_Dial_turn(d, 0.5f0), 1007.5)
        check(p, "which()", M.rp_Dial_which(d), Int32(1))
        RepliBuild.release!(d)
    end
    check(p, "which(1)", M.rp_Dial_which(1), Int32(2))
    check(p, "which(1.5)", M.rp_Dial_which(1.5), Int32(2))
end

probe("a_factory_class") do p
    s = M.Slab(2, 3)
    check(p, "area", M.area(s), 6.0)
    check(p, "area of a Rational and a Float64", M.area(M.Slab(1 // 2, 0.5)), 0.25)
    check(p, "grow(1.5f0)", M.grow(s, 1.5f0), 3.5)
    check(p, "grow(Cint(1))", M.grow(s, Cint(1)), 1003.5)
    check(p, "tilt(2)", M.tilt(s, 2), 2.0)
    check(p, "Slab_grow(s, 1)", M.Slab_grow(s, 1), 2003.5)
end

probe("a_variadic_function") do p
    check(p, "add_all(1, 0)", M.rp_add_all(1, 0), 1.0)
    check(p, "add_all(1, 1, 2)", M.rp_add_all_Cdouble(1, 1, 2), 3.0)
end

println("PROBE_DONE")
