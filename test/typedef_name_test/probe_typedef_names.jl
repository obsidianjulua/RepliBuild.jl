# Subprocess probe for test_typedef_names_live.jl: the types of
# typedef_name_test used under their typedef names, compared to what C says.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_typedef_names.jl <wrapper_path> <c|cpp>

using RepliBuild

wrapper, language = ARGS
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", replace(verdict, '\n' => ' '))
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
same(p, a, b) = check(p, "$a === $b", isdefined(M, a) && getfield(M, a) === getfield(M, b), true)

probe("struct") do p
    same(p, :tick_t, :tick_s)
    t = M.tick_t(3, 4.5)
    check(p, "tick_sum", M.tick_sum(t), 7.5)
    check(p, "tick_make", M.tick_make(3, 4.5), t)
    r = Ref{M.tick_t}()
    check(p, "tick_init", M.tick_init(r), Int32(0))
    check(p, "what tick_init wrote", (r[].a, r[].b), (Int64(1), 2.0))
end

probe("chain_and_const") do p
    same(p, :clock_tick, :tick_s)
    same(p, :fixed_tick, :tick_s)
    check(p, "tick_peek", M.tick_peek(Ref(M.fixed_tick(2, 5.0))), 205.0)
end

probe("union_and_enum") do p
    same(p, :val_t, :val_u)
    v = M.val_t(reinterpret(NTuple{8,UInt8}, 2.25))
    check(p, "val_get", M.val_get(Ref(v)), 2.25)
    same(p, :mode_kind, :mode_e)
    check(p, "mode_next", M.mode_next(M.mode_kind(7)), M.MODE_OFF)
end

probe("no_tag") do p
    same(p, :couple_t, :pair_t)
    c = M.couple_swap(M.couple_t(1, 2))
    check(p, "couple_swap", (c.x, c.y), (Int16(2), Int16(1)))
end

probe("only_declared") do p
    same(p, :ghost_t, :ghost_s)
    g = M.ghost_get()
    check(p, "typeof(ghost_get())", typeof(g), Ptr{M.ghost_t})
    check(p, "ghost_is", M.ghost_is(g), Int32(1))
end

probe("renamed_type") do p
    same(p, :real_box, :c_Float64)
    check(p, "real_tag", M.real_tag(Ref(M.real_box(1, 2, 3))), Int32(3))
end

probe("sizes_and_offsets") do p
    for (i, n) in enumerate((:tick_t, :val_t, :couple_t, :real_box))
        check(p, "struct_size(:$n)", Int(M.struct_size(n)), Int(M.size_of(i - 1)))
        check(p, "sizeof($n)", sizeof(getfield(M, n)), Int(M.size_of(i - 1)))
    end
    check(p, "member_offset(:tick_t, :b)", Int(M.member_offset(:tick_t, :b)), Int(M.size_of(4)))
end

probe("not_names_of_the_type") do p
    # An array of it is no name of anything, and a pointer to it is the pointer.
    check(p, "tick_one is bound", isdefined(M, :tick_one), false)
    check(p, "tick_ptr", M.tick_ptr, Ptr{M.tick_s})
end

probe("names_with_two_meanings") do p
    check(p, "side_t is bound", isdefined(M, :side_t), false)
    check(p, "taken(1)", M.taken(1), Int32(2))
    check(p, "taken_get", M.taken_get(Ref(M.taken_s(9))), Int32(9))
    check(p, "Dict", M.Dict === Base.Dict, true)
    check(p, "dict_n", M.dict_n(Ref(M.dict_s(5))), Int32(5))
    check(p, "left_get", M.left_get(Ref(M.left_s(4))), Int32(4))
    check(p, "right_get", M.right_get(Ref(M.right_s(4.0, 1.5))), 2.5)
end

language == "cpp" && probe("cpp_namespace") do p
    same(p, :PointD, :Point_double)
    same(p, :Point2i, :Point_int)
    check(p, "point_make", M.geo_point_make(1.5, 2.5), M.PointD(1.5, 2.5))
    check(p, "point_sum", M.geo_point_sum(Ref(M.Point2i(3, 4))), Int32(7))
    check(p, "corner_t is bound", isdefined(M, :corner_t), false)
    check(p, "shape_area", M.geo_shape_area(Ref(M.Shape(M.PointD(3.0, 4.0)))), 12.0)
end

println("PROBE_DONE")
