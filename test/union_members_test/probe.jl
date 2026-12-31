# Subprocess probe for test_union_members_live.jl: loads a wrapper of
# test/union_members_test, reads what C wrote through a union's accessors and an
# anonymous member's names, writes through them and lets C check. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper> <c|cpp>

wrapper, lang = ARGS

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(unique(p)[1:min(end, 6)], "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
end

# A module that fails to load ends the probe here, with no PROBE_DONE.
const G = include(wrapper)
using RepliBuild

want(p, what, got, w) = isequal(got, w) || push!(p, "$what is $(repr(got)), not $(repr(w))")
refused(f) = try f(); false catch; true end
accessor(op, m) = getfield(G, Symbol(op, lang == "c" ? "_val_" : "_", m, op == "set" ? "!" : ""))
get_(m, u) = accessor("get", m)(u)
set_(m, v) = (u = G.val(); accessor("set", m)(u, v); u)
put(f) = (u = G.val(); f(u isa Ref ? u : Ref(u)); u)
xy(q) = (q.x, q.y)

probe("read_what_c_wrote") do p
    want(p, "k", get_("k", put(G.val_put_k)), G.S_BLUE)
    want(p, "v", get_("v", put(G.val_put_v)), (1.5f0, 2.5f0))
    want(p, "text", String(collect(UInt8, Iterators.takewhile(!iszero, get_("text", put(G.val_put_text))))), "hello")
    want(p, "two", map(xy, get_("two", put(G.val_put_two))), ((1, 2), (3, 4)))
    want(p, "ks", get_("ks", put(G.val_put_ks)), (G.S_RED, G.S_NONE, G.S_BLUE))
    # Two dimensions are one tuple in C's order, as in a struct's field.
    want(p, "grid", get_("grid", put(G.val_put_grid)), (0, 1, 2, 10, 11, 12))
    want(p, "qs", map(q -> unsafe_load(Ptr{Cint}(q)), get_("qs", put(G.val_put_ptrs))), (41, 42))
    want(p, "d", get_("d", G.val_make(2.25)), 2.25)
end

probe("a_union_in_a_union") do p
    u = put(G.val_put_ns)
    n = lang == "c" ? (G.get_num_i, G.get_num_f) : (G.get_i, G.get_f)
    ns = get_("ns", u)
    want(p, "ns", (n[1](ns[1]), n[2](ns[2])), (7, 0.5f0))
    want(p, "n", n[1](get_("n", u)), 7)
    GC.gc()
    want(p, "n after a collection", n[1](get_("n", u)), 7)
end

probe("c_reads_what_julia_wrote") do p
    num(f, v) = (x = G.num(); getfield(G, Symbol("set_", lang == "c" ? "num_" : "", f, "!"))(x, v); x)
    P = G.pt
    q = first(get_("qs", put(G.val_put_ptrs))) + sizeof(Cint)
    rows = [("i", -5), ("b", 200), ("d", 5), ("k", 2), ("p", P(8, 9)), ("v", (1, 0.25)), ("two", (P(1, 2), P(3, 4))),
            ("ks", (G.S_BLUE, G.S_RED, 0)), ("n", num("f", 0.5)), ("ns", (num("f", 0.5), num("i", 6))),
            ("grid", (1, 2, 3, -4, 5, 6)), ("q", q)]
    for (i, (m, v)) in enumerate(rows)
        G.val_check(Ref(set_(m, v)), i - 1) == 1 || push!(p, "C does not read what set $m wrote")
    end
    want(p, "rows", length(rows), 12)
    G.val_check(Ref(G.val()), 0) == 0 || push!(p, "the check passes on an empty union")
    refused(() -> set_("b", 256)) || push!(p, "256 fits an unsigned char")
    refused(() -> set_("i", 0.5)) || push!(p, "0.5 is an int")
end

probe("the_exact_type_still_works") do p
    want(p, "i", get_("i", set_("i", Cint(7))), Cint(7))
    want(p, "d", get_("d", set_("d", 7.5)), 7.5)
    want(p, "k", get_("k", set_("k", G.S_RED)), G.S_RED)
    want(p, "q", get_("q", set_("q", Ptr{Cint}(C_NULL))), Ptr{Cint}(C_NULL))
end

probe("anonymous_names_read") do p
    o = G.op_make(3)
    want(p, "op_make(3)", (o.r, o.g, o.b, o.data, o.size), (0.5f0, 1.5f0, 2.5f0, (0.5f0, 1.5f0, 2.5f0), 12))
    want(p, "reg", o.reg, reinterpret(Int32, 0.5f0))
    want(p, "op's own names", (o.type, o.type_), (3, 3))
end

probe("anonymous_names_set") do p
    change(x; kw...) = lang == "c" ? G.with(x; kw...) : G.setproperties(x; kw...)
    read_(o, w) = G.op_read(Ref(o), w)
    o = change(G.op(); type = 2, size = 7)
    want(p, "imm", read_(change(o; imm = -5), 1), -5)
    want(p, "reg", read_(change(o; reg = 6), 0), 6)
    want(p, "at", read_(change(o; at = G.pt(1, 9)), 2), 9)
    want(p, "g", read_(change(o; g = 1.5), 3), 6)
    want(p, "data", read_(change(o; data = (1, 2, 3)), 4), 12)
    want(p, "the rest", read_(change(o; imm = -5), 5), 207)
    want(p, "two of one struct", (x = change(o; r = 1, b = 2); (x.r, x.g, x.b)), (1f0, 0f0, 2f0))
    t = change(G.tight(); tag = 1, tail = 5)
    want(p, "tight.imm", G.tight_read(Ref(change(t; imm = 2^40)), 1), 2^40)
    want(p, "tight.g", G.tight_read(Ref(change(t; g = 1.5)), 2), 6)
    want(p, "tight's rest", G.tight_read(Ref(change(t; g = 1.5)), 3), 105)
    want(p, "tight.reg", change(t; reg = 4).reg, 4)
end

probe("anonymous_names_located_and_listed") do p
    want(p, "op", [G.member_offset(:op, m) for m in (:imm, :b, :data)], [G.off_op(i) for i in 0:2])
    want(p, "tight", [G.member_offset(:tight, m) for m in (:imm, :g)], [G.off_tight(i) for i in 0:1])
    for (T, ns) in ((G.op, (:type_, :size, :reg, :imm, :at, :r, :g, :b, :data)), (G.tight, (:tag, :tail, :reg, :imm, :r, :g)))
        x = T()
        for n in ns
            n in propertynames(x) || push!(p, "$T does not list $n")
        end
        foreach(n -> getproperty(x, n), propertynames(x))
    end
end

if lang == "cpp"
    probe("a_base_with_an_anonymous_union") do p
        d = G.make_derived(1.5, 4)
        want(p, "make_derived", (d.x, d.u, d.w, d.y, d.v), (1.5f0, 1.5f0, 9f0, 4, 4))
        e = G.setproperties(d; x = 2, y = 5)
        want(p, "derived_sum", G.derived_sum(Ref(e)), 16)
    end
    probe("an_object_c++_owns") do p
        h = G.make_holder(77)
        h isa RepliBuild.CxxObjects.Owned || push!(p, "make_holder gives a $(typeof(h))")
        want(p, "left", h.left, 77)
        (:left in propertynames(h) && :heap in propertynames(h)) || push!(p, "it lists $(propertynames(h))")
        want(p, "heap", unsafe_load(Ptr{Cint}(h.heap)), 77)
        refused(() -> h.nosuch) || push!(p, "h.nosuch is something")
        RepliBuild.release!(h)
        refused(() -> h.left) || push!(p, "a released object is read")
    end
end

println("PROBE_DONE")
