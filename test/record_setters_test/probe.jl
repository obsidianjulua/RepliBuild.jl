# Subprocess probe for test_record_setters_live.jl: changes records of every
# kind and lets C read them. One "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE. Run: julia --project=<RepliBuild> probe.jl <wrapper> <c|cpp>

wrapper, lang = ARGS

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
end

const G = include(wrapper)
using .G        # `setproperties` and `setproperty` by their exported names

want(p, what, got, w) = isequal(got, w) || push!(p, "$what is $(repr(got)), not $(repr(w))")
raised(f) = try f(); "nothing" catch e; sprint(showerror, e) end

probe("a_struct_by_value") do p
    s = "zed"
    GC.@preserve s begin
        want(p, "setproperties", G.map_read(setproperties(G.name_map(); id = 7, name = pointer(s))), 7000 + Int('z'))
        want(p, "setproperty", G.map_read(setproperty(G.name_map(), :id, 7)), 7000)
    end
end
probe("converted_and_both_names") do p
    x = setproperties(G.plain(); type = 3, w = 2, v = (4, 5, 6))
    want(p, "C reads", [G.plain_read(Ref(x), i) for i in 0:4], [3.0, 2.0, 4.0, 5.0, 6.0])
    want(p, "type_", setproperties(x; type_ = 9), setproperties(x; type = 9))
    h = setproperties(G.holds(); p = x, tag = 200)
    want(p, "a record in a record", [G.holds_read(Ref(h), i) for i in 0:5], [200.0, 3.0, 2.0, 4.0, 5.0, 6.0])
    startswith(raised(() -> setproperties(x; type = 2^40)), "InexactError") || push!(p, "2^40 is an int")
end
probe("the_records_that_had_one") do p
    o = setproperties(G.op(); type = 4, imm = -5)
    want(p, "op", (G.op_read(Ref(o), 0), G.op_read(Ref(o), 1)), (4, -5))
    t = setproperties(G.tight(); type = 4, tag = 5)
    want(p, "tight", (G.tight_read(Ref(t), 0), G.tight_read(Ref(t), 1)), (5, 4))
end
probe("both_names_are_listed") do p
    want(p, "plain", propertynames(G.plain()), (fieldnames(G.plain)..., :type))
    want(p, "op", filter(in((:type, :type_, :reg, :imm)), propertynames(G.op())), (:type_, :type, :reg, :imm))
    :type in propertynames(G.tight()) || push!(p, "tight lists $(propertynames(G.tight()))")
    for x in (G.plain(), G.holds(), G.op(), G.tight(), G.name_map())
        foreach(n -> getproperty(x, n), propertynames(x))
    end
end
if lang == "c"
    probe("as_with_does") do p
        x = G.plain(1, 2.5, (1, 2, 3))
        want(p, "a change", setproperties(x; type = 8, w = 1), G.with(x; type = 8, w = 1))
        for r in (x, G.name_map(), G.op(), G.tight(), G.num())
            w = raised(() -> G.with(r; nosuch = 1))
            occursin("nosuch", w) || push!(p, "with says $w")
            want(p, "an unknown name", raised(() -> setproperties(r; nosuch = 1)), w)
            want(p, "an unknown name, alone", raised(() -> setproperty(r, :nosuch, 1)), w)
        end
        want(p, "with's error", raised(() -> G.with(x; nosuch = 1)), "ArgumentError: $(G.plain) has no field nosuch")
        want(p, "a union's bytes", G.num_read(Ref(setproperties(G.num(); data = (5, 0, 0, 0)))), 5)
    end
end
println("PROBE_DONE")
