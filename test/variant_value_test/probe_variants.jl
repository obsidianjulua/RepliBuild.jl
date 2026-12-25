# Subprocess probe for test_variant_value_live.jl: standard records whose bytes
# are described through bases, unions and empty records, crossing by value. A
# wrong register class is a wrong value or a crash, so this runs in a child.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_variants.jl <wrapper_path> [jit|aot]

using RepliBuild

wrapper = ARGS[1]
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e, catch_backtrace()), 900)
    end
    println("PROBE $name: ", replace(verdict, '\n' => " | "))
    flush(stdout)
end
check(p, what, got, want) = (isequal(got, want) && typeof(got) == typeof(want)) ||
    push!(p, "$what: got $(repr(got))::$(typeof(got)), want $(repr(want))::$(typeof(want))")
raised(f) = try f(); nothing catch e; e end

if mode == "aot"
    probe("aot_thunks_resolved") do p
        unresolved = [sym for (slot, sym) in M._THUNK_SLOTS if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("take_id", s[2]), M._THUNK_SLOTS) || push!(p, "no slot for take_id")
    end
end

# Every alternative, both ways. `make` returns alternative `w`; `take` answers
# 1000 times the alternative it was given, and its value.
probe("every_alternative") do p
    for (make, take, values) in (
            (M.vv_make_id,  M.vv_take_id,  Pair[Cint(-7) => -7.0, 2.5 => 1002.5]),
            (M.vv_make_fd,  M.vv_take_fd,  Pair[1.5f0 => 1.5, -2.25 => 997.75]),
            (M.vv_make_ifc, M.vv_take_ifc, Pair[Cint(-7) => -7.0, 0.5f0 => 1000.5, Cchar('z') => 2122.0]),
            (M.vv_make_bc,  M.vv_take_bc,  Pair[true => 1.0, Cchar('q') => 1113.0]),
            (M.vv_make_pi,  M.vv_take_pi,  Pair[M.Point(1.5, -2.5) => 12.5, Cint(77) => 1077.0]),
            (M.vv_make_di,  M.vv_take_di,  Pair[M.Dot(1.5, -2.5) => 12.5, Cint(77) => 1077.0]),
            (M.vv_make_mi,  M.vv_take_mi,  Pair[nothing => 0.0, Cint(41) => 1041.0]),
            (M.vv_make_me,  M.vv_take_me,  Pair[M.on => 9.0, 123456789012 => 123456790012.0]))
        for (w, (value, seen)) in enumerate(values)
            check(p, "$make($(w - 1))", make(w - 1), value)
            check(p, "$take($(repr(value)))", take(value), seen)
        end
    end
end

# The object as C++ made it, handed back: nothing read or built in between.
probe("the_object_itself") do p
    for w in 0:1
        held = M.vv_make_id_held(w)
        check(p, "index $w", M.vv_take_id(held), (-7.0, 1002.5)[w + 1])
    end
end

# The same calls from code compiled for them, and often.
function in_a_loop(n)
    bad = 0
    for i in 1:n
        i32 = Int32(i)
        bad += M.vv_take_id(i32) != i
        bad += M.vv_take_id(i + 0.5) != 1000.5 + i
        bad += M.vv_id_pass(i + 0.25) !== i + 0.25
        bad += M.vv_id_pass(i32) !== i32
        bad += M.vv_take_fd(Float32(i)) != i
        bad += M.vv_sum3(Int32[i, 2, 3]) != 100i + 23
    end
    return bad
end
probe("from_a_compiled_function") do p
    check(p, "wrong answers", in_a_loop(2000), 0)
end

probe("beside_other_arguments") do p
    # Five integers leave one register, and the variant wants two.
    check(p, "in memory", M.vv_id_after_five(1, 2, 3, 4, 5, 2.5, 6), 1002.5 + 10000.0 * 55 + 6e7)
    check(p, "in memory, an int", M.vv_id_after_five(1, 2, 3, 4, 5, Int32(8), 6), 8.0 + 10000.0 * 55 + 6e7)
    check(p, "int and sse", M.vv_id_and_fd(Int32(3), 2.0, 1.5f0, 4), 3 + 2e4 + 1.5e6 + 4e11)
    check(p, "noexcept", M.vv_id_twice(2.5, Int32(3)), 1002.5 + 3e6)
    check(p, "noexcept, both ways", (M.vv_id_pass(Int32(5)), M.vv_id_pass(0.5)), (Int32(5), 0.5))
end

probe("in_a_record") do p
    cell = M.vv_make_cell(1, 6)
    check(p, "a Cell and back", M.vv_take_cell(cell), 1002.5 + 6e6)
    check(p, "its tag", cell.tag, Int32(6))
    check(p, "with a monostate", M.vv_take_marked(M.vv_make_marked(41)), Int32(42))
    check(p, "optional of one", (M.vv_maybe_id(-1), M.vv_maybe_id(0), M.vv_maybe_id(1)), (nothing, Int32(-7), 2.5))
end

probe("a_member_function") do p
    m = Ref(M.Meter())
    GC.@preserve m begin
        check(p, "set", M.vv_Meter_set(m, 7.5), Int32(1))
        check(p, "read, noexcept", M.vv_Meter_read(m), 7.5)
        check(p, "set an int", M.vv_Meter_set(m, Int32(4)), Int32(0))
        check(p, "read it", M.vv_Meter_read(m), Int32(4))
        at = Base.unsafe_convert(Ptr{M.Meter}, m)
        check(p, "the member", RepliBuild.member(at, :last), Int32(4))
    end
end

probe("refused_values") do p
    for x in ("text", nothing, [1, 2])
        e = raised(() -> M.vv_take_id(x))
        e isa Union{ArgumentError,MethodError} || push!(p, "$(repr(x)) gave $(repr(e))")
    end
end

probe("a_view_of_three") do p
    check(p, "a vector", M.vv_sum3(Int32[1, 2, 3]), Int32(123))
    check(p, "converted", M.vv_sum3(4:6), Int32(456))
    check(p, "between arguments", M.vv_sum3_after(2, Int32[1, 2, 3], 7), Int32(253))
    for v in ([1, 2], [1, 2, 3, 4])
        e = raised(() -> M.vv_sum3(v))
        e isa ArgumentError || push!(p, "$(length(v)) elements gave $(repr(e))")
    end
    out = zeros(2)
    M.vv_fill2(out, 1.5)
    check(p, "written where it is", out, [1.5, -1.5])
    check(p, "returned", M.vv_table3(), Int32[4, 5, 6])
end

probe("other_records") do p
    ms = M.vv_to_ms(M.duration_long_std_ratio_1L_1L(3))
    check(p, "chrono", (getfield(ms, 1), M.vv_seconds_of(M.duration_long_std_ratio_1L_1L(41))), (3000, 42))
    pair = M.vv_with_nothing(21)
    check(p, "a pair with a monostate", (pair.first, M.vv_take_nothing(pair)), (Int32(21), Int32(42)))
    if isdefined(M, :vv_half_of)
        check(p, "expected", (M.vv_take_expected(M.vv_half_of(8)), M.vv_take_expected(M.vv_half_of(5))), (1004.0, 2.5))
    end
end

println("PROBE_DONE")
