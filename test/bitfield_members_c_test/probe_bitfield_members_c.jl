# Subprocess probe for test_bitfield_members_live.jl, C library. One
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE. What a setter stored
# is read by the library's own C functions; every case runs compiled.
# Run: julia --project=<RepliBuild> probe_bitfield_members_c.jl <wrapper_path>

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
end
check(p, what, ok) = ok || push!(p, what)
throws(T, f) = try f(); false catch e; e isa T end

probe("bool_bitfield_stores_what_c_stores") do p
    s = M.flags()
    for v in (0, 1, 2, 3, 4, 256, -1, -2, typemin(Int64), big(2)^70, 0x10, false, true)
        want = v isa BigInt || !(typemin(Cint) <= v <= typemax(Cint)) ? 1 : M.bm_on(M.bm_flags(v))
        check(p, "set_on($v): C reads $(M.bm_on(M.set_on(s, v))), want $want", M.bm_on(M.set_on(s, v)) == want)
        check(p, "set_last($v), a typedef of bool", M.bm_last(M.set_last(s, v)) == want)
    end
    full = M.set_delta(M.set_level(s, 5), -3)
    on = M.set_on(full, 2)
    check(p, "neighbours", (M.bm_level(on), M.bm_delta(on), M.bm_last(on)) == (5, -3, 0))
    check(p, "cleared", M.bm_on(M.set_on(on, 0)) == 0)
    check(p, "get_on is as it was", M.get_on(on) === UInt32(1))
    check(p, "an unsigned field keeps the low bits", M.bm_level(M.set_level(s, 9)) == 1)
    check(p, "0.5 accepted", throws(MethodError, () -> M.set_on(s, 0.5)))
    check(p, "a string accepted", throws(MethodError, () -> M.set_on(s, "yes")))
end

# `r` is an argument: the reads are compiled, not constants of the script.
@noinline read_all(r) = (M.get_symbol(r), M.get_ids(r), M.get_kind(r), M.get_at(r).row, M.get_at(r).col,
                         M.get_weight(r), M.get_type(r), M.get_visible(r), M.get_depth(r))
probe("members_read") do p
    r = M.bm_make()
    want = (0x0007, (0x0001, 0x0002, 0x0003), M.K_NODE, Cint(4), Cint(5), 0.5, 0x71, UInt32(1), UInt32(9))
    bad = 0
    for i in 1:20_000
        read_all(r) == want || (bad += 1)
        i % 5_000 == 0 && GC.gc()
    end
    check(p, "$bad of 20000 compiled reads wrong: $(read_all(r))", bad == 0)
    check(p, "name", unsafe_string(Ptr{UInt8}(M.get_name(r))) == "node")
    check(p, "slots", unsafe_load.(Ptr{Cint}.(M.get_slots(r))) == (41, 42))
    check(p, "n", M.get_num_d(M.get_n(r)) == 2.5)
    check(p, "inner", M.get_level(M.get_inner(r)) == 5)
end

const NAME = "other"
@noinline function write_all(r, x, y)
    r = M.set_symbol(r, 12)
    r = M.set_ids(r, (7, 8, 9))
    r = M.set_kind(r, M.K_LEAF)
    r = M.set_at(r, M.pos(6, 7))
    r = M.set_weight(r, 3)
    r = M.set_slots(r, (y, x))
    r = M.set_type(r, 33)
    return M.set_depth(r, 3)
end
probe("members_write") do p
    r0 = M.bm_make()
    c = Cint[1, 2]
    GC.@preserve c NAME begin
        for i in 1:2_000
            r = write_all(r0, pointer(c, 1), pointer(c, 2))
            got = (M.bm_symbol(r), M.bm_ids(r, 0), M.bm_ids(r, 1), M.bm_ids(r, 2), M.bm_kind(r), M.bm_at(r),
                   M.bm_weight(r), M.bm_slot(r, 0), M.bm_slot(r, 1), M.bm_type(r), M.bm_bits(r), M.bm_inner(r), M.bm_num(r))
            got == (12, 7, 8, 9, 1, 607, 3.0, 2, 1, 33, 31, 51, 2.5) || (push!(p, "C reads $got"); break)
        end
        r = M.set_name(r0, pointer(NAME))
        check(p, "name", M.bm_name(r) == "other")
    end
    check(p, "the original is untouched", (M.bm_symbol(r0), M.bm_ids(r0, 0), M.bm_kind(r0)) == (7, 1, 2))
    check(p, "an enum member takes an integer", M.bm_kind(M.set_kind(r0, 1)) == 1)
    u = M.num(); M.set_num_d!(u, 8.25)
    check(p, "n", M.bm_num(M.set_n(r0, u)) == 8.25)
    f = M.set_level(M.set_on(M.flags(), 4), 2)
    check(p, "inner", M.bm_inner(M.set_inner(r0, f)) == 21)
    check(p, "70000 accepted for an unsigned short", throws(InexactError, () -> M.set_symbol(r0, 70000)))
end

probe("properties_and_with") do p
    r = M.bm_make()
    check(p, "properties", (r.symbol, r.ids, r.at.col, r.type, r.visible, r.depth) == (7, (1, 2, 3), 5, 0x71, 1, 9))
    r2 = M.with(r; symbol = 12, depth = 3, ids = (4, 5, 6))
    check(p, "with", (M.bm_symbol(r2), M.bm_bits(r2), M.bm_ids(r2, 2)) == (12, 31, 6))
    check(p, "setproperties", M.bm_symbol(M.setproperties(r; symbol = 13)) == 13)
    check(p, "a bool by property", M.bm_on(M.with(M.flags(); on = 2)) == 1)
    check(p, "no such member", throws(ErrorException, () -> M.with(r; nosuch = 1)))
    check(p, "r.symbol = 1 accepted", throws(ErrorException, () -> (r.symbol = 1)))
    check(p, "member_offset", M.member_offset(:rec, :ids) == 2)
end

probe("a_library_function_keeps_its_name") do p
    r = M.set_cells(M.rec2(), (30, 4))
    check(p, "get_cells is the library's", M.get_cells(r) == 34)
    check(p, "r.cells", r.cells == (30, 4))
end

println("PROBE_DONE")
