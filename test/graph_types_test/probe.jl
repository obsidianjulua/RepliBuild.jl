# Subprocess probe for test_graph_types_live.jl: calls, through the graph
# module, what each library's [graph.types.<target>] table put in it. In a
# child so a wrong binding cannot take the suite down. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <graph module path>

using RepliBuild

graph_file, = ARGS
const G = include(graph_file)
const B = G.RBox
const C = G.Crate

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

check(p, what, got, want) = got == want || push!(p, "$what: got $(repr(got)), want $(repr(want))")

# `templates`: every member of the listed specialization.
probe("class_template") do p
    b = Ref{B.Box_int}()
    B.gt_Box_int_Box(b, 5)
    check(p, "get", B.gt_Box_int_get(b), 5)
    B.gt_Box_int_set(b, 8)
    check(p, "get after set", B.gt_Box_int_get(b), 8)
    check(p, "sets", B.gt_Box_int_sets(b), 1)
end

# `instantiate`: function templates' instances and a header-inline function.
probe("function_templates") do p
    check(p, "twice<double>", B.gt_twice_double(2.25), 4.5)
    check(p, "label<int>", B.gt_label_int("a long enough name", 7), "a long enough name=7")
end
probe("inline_function") do p
    check(p, "answer", B.gt_answer(), 42)
end

# `records`: a class nothing mentions, with the members the build defines.
probe("record") do p
    m = Ref{B.Marker}()
    B.gt_Marker_Marker(m, 3)
    check(p, "at", B.gt_Marker_at(m), 3)
    check(p, "moved(2)", B.gt_Marker_moved(m, 2), 23)
    check(p, "moved(2, 1)", B.gt_Marker_moved(m, 2, 1), 5)
end

# The second library's own entry, and box's type through its functions.
probe("second_library") do p
    check(p, "crate_scale<double>", C.gt_crate_scale_double(1.5), 4.5)
    check(p, "crate_total", C.gt_crate_total(4), 15)
end
probe("one_type") do p
    C.Box_int === B.Box_int || push!(p, "Crate.Box_int is not RBox.Box_int")
    b = C.gt_crate_make(6)
    b isa B.Box_int || push!(p, "crate_make gave a $(typeof(b))")
    r = Ref(b)
    C.gt_crate_fill(r, 9)
    check(p, "box reads what crate wrote", B.gt_Box_int_get(r), 9)
    check(p, "crate_open", C.gt_crate_open(r), 901)
end

# A standard container listed for both libraries: each module makes one, and
# they are one Julia type.
probe("containers") do p
    v = B.create_std_vector_double()
    w = C.create_std_vector_double()
    push!(v, 1.5); push!(v, 2.5); push!(w, 4.0)
    check(p, "v", collect(v), [1.5, 2.5])
    check(p, "w", collect(w), [4.0])
    typeof(v) === typeof(w) || push!(p, "two types: $(typeof(v)), $(typeof(w))")
end

println("PROBE_DONE")
