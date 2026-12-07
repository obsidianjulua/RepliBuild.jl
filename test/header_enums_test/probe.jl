# Subprocess probe for test_header_enums_live.jl: loads a wrapper of
# test/header_enums_test, calls the function whose parameter is a bitmask enum
# with plain integers, and reads the anonymous enums' constants. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper>

wrapper = ARGS[1]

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

probe("bitmask_parameter_takes_integers") do p
    for (mods, want) in ((0, 100), (5, 105), (UInt16(4), 104), (G.MOD_SHIFT | G.MOD_CTRL, 105),
                         (G.ALL_MODS, 107), (G.MOD_NONE, 100))
        got = try G.key_press(1, mods) catch e; sprint(showerror, e) end
        got == want || push!(p, "key_press(1, $(repr(mods))) = $(repr(got))")
    end
end

probe("bitmask_value_that_does_not_fit_is_refused") do p
    for bad in (2^40, -1)
        r = try G.key_press(1, bad); "returned" catch e; e end
        r isa InexactError || push!(p, "key_press(1, $bad): $(repr(r))")
    end
end

probe("anonymous_constants_bound") do p
    for (n, v) in ((:SHAPE_BLOCK, 1), (:SHAPE_UNDERLINE, 2), (:SHAPE_BAR, 3),
                   (:UL_OFF, 0), (:UL_SINGLE, 1), (:UL_DOUBLE, 2), (:UL_CURLY, 3), (:NOT_A_TAG, 12))
        isdefined(G, n) || (push!(p, "$n not bound"); continue)
        x = getfield(G, n)
        (x isa Integer && x == v) || push!(p, "$n = $(repr(x))")
    end
    # The values C has, through the library.
    G.SHAPE_BAR == G.shape_bar() || push!(p, "SHAPE_BAR vs C")
    G.UL_CURLY == G.ul_curly() || push!(p, "UL_CURLY vs C")
    # C's type for an enumeration constant, whatever the host gives the enum.
    typeof(G.UL_CURLY) === Cint || push!(p, "typeof(UL_CURLY) = $(typeof(G.UL_CURLY))")
end

probe("struct_tag_keeps_its_name") do p
    G.tag isa DataType || push!(p, "tag is $(repr(G.tag))")
    G.tag_x(Ref(G.tag(Cint(42)))) == 42 || push!(p, "tag_x")
end

println("PROBE_DONE")
