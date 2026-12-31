# Subprocess probe for test_bitfield_members_live.jl, C++ library; the C probe's
# twin. The record is a `mutable struct` here: `set_<member>!` changes it.
# Run: julia --project=<RepliBuild> probe_bitfield_members_cpp.jl <wrapper_path>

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

probe("bool_bitfield_stores_what_cpp_stores") do p
    for v in (0, 1, 2, 4, 256, 512, -2, true)
        c = M.bmx_make(); M.bmx_set_on(Ref(c), v)
        r = M.bmx_make(); M.set_on!(r, v); M.set_wide!(r, v)
        check(p, "on = $v: $(M.bmx_on(Ref(r))), want $(M.bmx_on(Ref(c)))", M.bmx_on(Ref(r)) == M.bmx_on(Ref(c)))
        check(p, "wide = $v: $(M.bmx_wide(Ref(r))), want $(M.bmx_wide(Ref(c)))", M.bmx_wide(Ref(r)) == M.bmx_wide(Ref(c)))
        check(p, "depth moved", M.bmx_depth(Ref(r)) == 9)
    end
end

@noinline read_all(r) = (M.get_symbol(r), M.get_ids(r), M.get_kind(r), M.get_at(r).row, M.get_at(r).col,
                         M.get_weight(r), M.get_depth(r), M.get_lo(M.get_tiny(r)))
probe("members_read") do p
    r = M.bmx_make()
    want = (0x0007, (0x0001, 0x0002, 0x0003), M.Node, Cint(4), Cint(5), 0.5, UInt32(9), UInt32(5))
    bad = 0
    for i in 1:20_000
        read_all(r) == want || (bad += 1)
        i % 5_000 == 0 && GC.gc()
    end
    check(p, "$bad of 20000 compiled reads wrong: $(read_all(r))", bad == 0)
    check(p, "n", M.get_d(M.get_n(r)) == 2.5)
end

const NAME = "other"
@noinline function write_all(r)
    M.set_symbol!(r, 12)
    M.set_ids!(r, (7, 8, 9))
    M.set_kind!(r, M.Leaf)
    M.set_at!(r, M.Pos(6, 7))
    M.set_weight!(r, 3)
    M.set_name!(r, pointer(NAME))
    u = M.Num(); M.set_d!(u, 8.25)
    M.set_n!(r, u)
    t = M.Tiny(); M.set_lo!(t, 2); M.set_hi!(t, 2)
    M.set_tiny!(r, t)
    M.set_depth!(r, 3)
    return r
end
probe("members_write") do p
    for i in 1:2_000
        r = M.bmx_make()
        GC.@preserve NAME write_all(r)
        got = (M.bmx_symbol(Ref(r)), M.bmx_ids(Ref(r), 0), M.bmx_ids(Ref(r), 1), M.bmx_ids(Ref(r), 2), M.bmx_kind(Ref(r)), M.bmx_at(Ref(r)),
               M.bmx_weight(Ref(r)), Char(M.bmx_name0(Ref(r))), M.bmx_num(Ref(r)), M.bmx_tiny(Ref(r)), M.bmx_depth(Ref(r)), M.bmx_on(Ref(r)))
        got == (12, 7, 8, 9, 1, 607, 3.0, 'o', 8.25, 12, 3, 1) || (push!(p, "C++ reads $got"); break)
    end
    check(p, "70000 accepted for an unsigned short",
          throws(InexactError, () -> M.set_symbol!(M.bmx_make(), 70000)))
end

probe("not_the_objects_bytes") do p
    # A static data member is no part of the object, and a `std::string` is not
    # copied as its bytes.
    check(p, "get_count reads the object", !isdefined(M, :get_count) || !hasmethod(M.get_count, Tuple{M.Rec}))
    check(p, "set_count! writes the object", !isdefined(M, :set_count!))
    check(p, "set_text!", !isdefined(M, :set_text!))
    h = M.Holder(); M.set_plain!(h, 6); M.set_a!(h, 5)
    check(p, "plain", (M.bmx_plain(Ref(h)), M.get_plain(h), M.get_a(h)) == (6, 6, 5))
end

println("PROBE_DONE")
