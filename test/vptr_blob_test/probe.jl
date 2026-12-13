# Subprocess probe for test_vptr_blob_live.jl: loads a wrapper of
# test/vptr_blob_test and reads and writes the members of a byte blob whose
# vtable pointer DWARF calls `_vptr$Base` (C++), or one with a `$` in a
# member's own name (C), through the library's own pointers. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper> <c|cpp>

wrapper, lang = ARGS[1], ARGS[2]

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
check(p, ok, what) = ok || push!(p, what)

# A module that fails to load ends the probe here, with no PROBE_DONE.
const G = include(wrapper)

if lang == "cpp"
    probe("blob_is_a_blob") do p
        check(p, fieldnames(G.Poly) == (:_data,), "Poly's fields: $(fieldnames(G.Poly))")
    end
    probe("blob_members_read") do p
        q = G.vb_make_poly()
        v = unsafe_load(q)
        check(p, v.flag == 1, "flag = $(repr(v.flag))")
        check(p, v.n == 7, "n = $(repr(v.n))")
        check(p, v._vptr_Base != C_NULL, "the vtable pointer is null")
        G.vb_free_poly(q)
    end
    probe("blob_members_write_back") do p
        q = G.vb_make_poly()
        w = G.setproperty(unsafe_load(q), :n, 41)
        unsafe_store!(q, w)
        check(p, G.vb_poly_n(q) == 41, "C++ reads n = $(G.vb_poly_n(q))")
        # The vtable pointer's bytes went round with the rest.
        check(p, G.vb_poly_kind(q) == 2, "C++ calls kind() = $(G.vb_poly_kind(q))")
        unsafe_store!(q, G.setproperties(unsafe_load(q); flag = 0))
        check(p, G.vb_poly_flag(q) == 0, "C++ reads flag = $(G.vb_poly_flag(q))")
        check(p, G.vb_poly_n(q) == 41, "n after setproperties = $(G.vb_poly_n(q))")
        G.vb_free_poly(q)
    end
    probe("layout_table_names_the_vptr_as_the_blob_does") do p
        off = G.member_offset(:c_Base, :_vptr_Base)
        check(p, off == 0, "member_offset(:c_Base, :_vptr_Base) = $off")
        check(p, G.member_offset(:Poly, :n) == 9, "member_offset(:Poly, :n) = $(G.member_offset(:Poly, :n))")
    end
    probe("bitfield_record_with_a_vptr") do p
        q = G.vb_make_bits()
        b = G.Bits(unsafe_load(Ptr{NTuple{sizeof(G.Bits), UInt8}}(Ptr{Cvoid}(q))))
        check(p, G.get_k(b) == 5, "k = $(G.get_k(b))")
        check(p, G.get__vptr_Bits(b) != C_NULL, "the vtable pointer is null")
        md = Base.Docs.meta(G)[Base.Docs.Binding(G, :get__vptr_Bits)]
        doc = join((join(string.(d.text)) for d in values(md.docs)), "\n")
        check(p, occursin("_vptr\$Bits", doc), "docstring: $(repr(doc))")
        G.vb_free_bits(q)
    end
else
    probe("blob_is_a_blob") do p
        check(p, fieldnames(G.P) == (:_data,), "P's fields: $(fieldnames(G.P))")
    end
    probe("blob_members_read") do p
        q = G.make_p()
        v = unsafe_load(q)
        check(p, v.c == 2, "c = $(repr(v.c))")
        check(p, v.x_y == 9, "x_y = $(repr(v.x_y))")
        G.free_p(q)
    end
    probe("blob_members_write_back") do p
        q = G.make_p()
        unsafe_store!(q, G.setproperty(unsafe_load(q), :x_y, 12))
        check(p, G.p_xy(q) == 12, "C reads x\$y = $(G.p_xy(q))")
        check(p, G.member_offset(:P, :x_y) == 1, "member_offset(:P, :x_y) = $(G.member_offset(:P, :x_y))")
        G.free_p(q)
    end
end
println("PROBE_DONE")
