# Subprocess probe for test_scalar_constructors_live.jl: the structs of vecs.h made
# from their members' values, each checked by C.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper>

const G = include(ARGS[1])

function probe(f, name)
    verdict = try
        p = String[]
        f((what, got, want) -> isequal(got, want) || push!(p, "$what: want $(repr(want)), got $(repr(got))"))
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
end
threw(f) = try f(); nothing catch e; typeof(e) end
fields(x) = ntuple(i -> getfield(x, i), fieldcount(typeof(x)))

probe("a_union_for_each_component") do eq
    eq("integers", G.vec_sum(Ref(G.Vec3(1, 2, 3))), 321f0)
    eq("floats", G.vec_sum(Ref(G.Vec3(1f0, 2.0, 3//1))), 321f0)
    v = G.Vec3(1, 2, 3)
    eq("as set by name", v, G.setproperties(G.Vec3(); x = 1, y = 2, z = 3))
    eq("Julia's own constructor", G.Vec3(fields(v)...), v)
    eq("two values", threw(() -> G.Vec3(1, 2)), MethodError)
    eq("no number", threw(() -> G.Vec3("1", "2", "3")) !== nothing, true)
end
probe("one_union_of_whole_structs") do eq
    q = G.Quad(1, 2, 3, 4)
    eq("the first struct's members", G.quad_sum(Ref(q)), 4321f0)
    eq("Julia's own constructor", G.Quad(fields(q)...), q)
    eq("zeros", G.Quad(), G.Quad(0, 0, 0, 0))
end
probe("members_of_several_types") do eq
    s = "mov"
    GC.@preserve s begin
        eq("enumerator, shorts, address", G.mixed_ok(Ref(G.Mixed(G.KIND_B, 3, -4, pointer(s)))), 1)
        eq("an integer for the enumerator", G.mixed_ok(Ref(G.Mixed(5, 3, -4, pointer(s)))), 1)
    end
    eq("a value that does not fit", threw(() -> G.Mixed(5, 70000, 0, C_NULL)), InexactError)
end
probe("a_packed_struct") do eq
    p = G.Packed(1, 2, 0.5)
    eq("the value", G.packed_sum(Ref(p)), 21.5)
    eq("from its bytes as before", G.Packed(getfield(p, 1)), p)
end
probe("nothing_where_it_is_unclear") do eq
    eq("two readings", threw(() -> G.Either(1, 2)), MethodError)
    eq("bytes left over", threw(() -> G.Part(1, 2)), MethodError)
end
probe("a_function_of_the_structs_name_keeps_its_calls") do eq
    eq("the call", G.taken(5, 3), 2)
    eq("the struct", G.taken_sum(Ref(G.setproperties(G.taken(); x = 1, y = 2))), 21)
end
probe("a_plain_struct_as_before") do eq
    eq("the value", G.plain_sum(Ref(G.Plain3(1, 2, 3))), 321f0)
    eq("Julia's two constructors", length(methods(G.Plain3, Tuple{Any,Any,Any})), 2)
end
println("PROBE_DONE")
