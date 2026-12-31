# Subprocess probe for test_type_underscores_live.jl: records, unions, enums and
# enumerators whose names differ only in underscores, called through the
# wrapper of type_underscore_test and compared to what C says. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_type_underscores.jl <wrapper_path> <c|cpp>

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
at(f, x) = (r = Ref(x); GC.@preserve r f(r))

probe("sizes_and_offsets") do p
    names = [:pt_s, :pt__s, :tie__a, :tie_a_, :un_v, :un__v, :op_q, :op__q, :hold]
    for (i, n) in enumerate(names)
        c = Int(M.size_of(i - 1))
        check(p, "struct_size(:$n)", Int(M.struct_size(n)), c)
        check(p, "sizeof($n)", sizeof(getfield(M, n)), c)
    end
    for (i, n, m) in ((0, :pt_s, :d), (1, :pt__s, :k), (7, :op__q, :kind), (8, :hold, :m))
        check(p, "member_offset(:$n, :$m)", Int(M.member_offset(n, m)), Int(M.last_offset(i)))
    end
end

probe("by_value") do p
    a = M.pt_make(3.5)
    check(p, "typeof(pt_make(3.5))", typeof(a), M.pt_s)
    check(p, "pt_make(3.5).d", a.d, 3.5)
    check(p, "pt_get(pt_make(3.5))", M.pt_get(a), 3.5)
    b = M.pt_make_in(1, 2, 3)
    check(p, "typeof(pt_make_in(1, 2, 3))", typeof(b), M.pt__s)
    check(p, "pt_make_in(1, 2, 3)", (b.i, b.j, b.k), (Int32(1), Int32(2), Int32(3)))
    check(p, "pt_get_in", M.pt_get_in(b), Int32(123))
    check(p, "pt_get_in(pt__s(4, 5, 6))", M.pt_get_in(M.pt__s(4, 5, 6)), Int32(456))
end

probe("no_name_is_the_shared_one") do p
    check(p, "tie_get", M.tie_get(M.tie__a(7), M.tie_a_(8.0)), Int32(7008))
    check(p, "tie_a is bound", isdefined(M, :tie_a), false)
end

probe("unions") do p
    a = M.un_v(reinterpret(NTuple{8,UInt8}, Int64(5)))
    b = M.un__v(reinterpret(NTuple{2,UInt8}, Int16(-3)))
    check(p, "un_get", at(x -> at(y -> M.un_get(x, y), b), a), Int32(4997))
end

probe("handle_and_record") do p
    h = M.op_open(42)
    check(p, "typeof(op_open(42))", typeof(h), Ptr{M.op__q})
    check(p, "op_kind", M.op_kind(h), Int32(42))
    check(p, "op_value", at(M.op_value, M.op_q(1.25)), 1.25)
end

probe("enum_types") do p
    check(p, "md_get", M.md_get(M.MD_TOP, M.MD_OUT), Int32(9300))
    check(p, "typeof(md_out())", typeof(M.md_out()), M.md__e)
    check(p, "md_out()", M.md_out(), M.MD_OUT)
    check(p, "typeof(MD_LOW)", typeof(M.MD_LOW), M.md_e)
    # what the name screen called them while they shared a name
    check(p, "earlier names", (M.c_md_e, M.c_c_md_e), (M.md__e, M.md_e))
end

probe("enumerators") do p
    check(p, "EV_READ", (Int(M.EV_READ), typeof(M.EV_READ)), (3, M.ev))
    check(p, "EV__READ", (Int(M.EV__READ), typeof(M.EV__READ)), (100, M.ev_in))
    check(p, "ONE_X, ONE__X", (Int(M.ONE_X), Int(M.ONE__X)), (1, 5))
    check(p, "values of one", length(RepliBuild.OpenEnums.enumerators(M.one)), 2)
    check(p, "ev_get", M.ev_get(M.EV_READ, M.EV__READ, M.ONE__X), Int32(31005))
end

probe("earlier_enumerator_names") do p
    check(p, "ev_EV_READ", M.ev_EV_READ, M.EV_READ)
    check(p, "ev_in_EV_READ", M.ev_in_EV_READ, M.EV__READ)
end

probe("unnamed_members") do p
    # The unnamed structs of the twins differ in a member's type alone.
    (V, W) = (fieldtype(M.in_s, :v), fieldtype(M.in__s, :v))
    check(p, "types of a", (fieldtype(V, :a), fieldtype(W, :a)), (Cint, Cfloat))
    check(p, "in_get", at(M.in_get, M.in_s(V(11))), Int32(11))
    check(p, "in_get_in", at(M.in_get_in, M.in__s(W(1.5f0))), 1.5f0)
end

probe("no_twin_keeps_its_name") do p
    # `lone__s`, `node_`, `solo__e`, `SOLO__A`, `SOLO_B_`: as every wrapper had them.
    check(p, "lone_get", M.lone_get(M.lone_s(1), M.node(2), M.SOLO_A), Int32(124))
    check(p, "SOLO_B", Int(M.SOLO_B), 7)
    for n in (:lone__s, :node_, :SOLO__A, :SOLO_B_)
        check(p, "$n is bound", isdefined(M, n), false)
    end
end

probe("held") do p
    h = M.hold_make()
    check(p, "a", h.a, M.pt_s(2.5))
    check(p, "b", h.b, (M.pt__s(1, 2, 3), M.pt__s(4, 5, 6)))
    check(p, "op_kind(h)", M.op_kind(h.h), Int32(7))
    check(p, "m", h.m, M.MD_IN)
    check(p, "hold_get", at(M.hold_get, h), Int32(100625))
end

language == "cpp" && probe("classes") do p
    check(p, "Cell", at(M.tw_Cell_get, M.Cell(2.5)), 2.5)
    check(p, "Cell_", at(M.tw_Cell__get, M.Cell_(1, 2, 3)), Int32(123))
end

language == "cpp" && probe("templates") do p
    a = M.tw_box_out(6.5)
    b = M.tw_box_in(4)
    check(p, "Box<pt_s>", (a.item.d, a.tag), (6.5, Int32(1)))
    check(p, "Box<pt__s>", (b.item.i, b.item.k, b.tag), (Int32(4), Int32(6), Int32(2)))
    check(p, "box_tag", at(M.tw_box_tag, b), Int32(62))
end

language == "cpp" && probe("scoped_enumerators") do p
    check(p, "kinds", M.tw_kinds(M.null_, M.null), Int32(240))
    check(p, "earlier names", (M.Kind_null, M.Other_null), (M.null_, M.null))
end

println("PROBE_DONE")
