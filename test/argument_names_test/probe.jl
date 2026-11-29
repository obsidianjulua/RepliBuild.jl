# Subprocess probe for test_argument_names_live.jl: loads a wrapper of
# test/argument_names_test and calls every function whose parameters are
# named with words Julia or the wrapper's own text uses. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper> c|cpp

wrapper = ARGS[1]
lang = ARGS[2]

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

# What a call answered against what the library computes from its arguments.
function same(p, what, got, want)
    isequal(got, want) || push!(p, "$what = $(repr(got)), not $(repr(want))")
end

# The names a function's one method takes its arguments under.
argument_names(f) = [String.(Base.method_argnames(m)[2:end]) for m in methods(f)]

probe("names_julia_cannot_read") do p
    same(p, "an_underscore(3, 4)", G.an_underscore(3, 4), 34)
    same(p, "an_taken(5, 6)", G.an_taken(5, 6), 56)
    same(p, "names of an_underscore", argument_names(G.an_underscore), [["arg1", "arg2"]])
    # `_` is the second argument, and the first is already `arg2`.
    same(p, "names of an_taken", argument_names(G.an_taken), [["arg2", "arg2_2"]])
end

probe("words_that_are_syntax") do p
    same(p, "an_ccall(1, 2)", G.an_ccall(1, 2), 12)
    same(p, "an_keywords(1, …, 6)", G.an_keywords(1, 2, 3, 4, 5, 6), 123456)
    same(p, "names of an_ccall", argument_names(G.an_ccall), [["ccall_", "cglobal_"]])
end

probe("names_the_body_is_written_with") do p
    same(p, "an_types(1, 2, 3, 4)", G.an_types(1, 2, 3, 4), 1234)
    same(p, "an_modules(1, 2, 3, 4)", G.an_modules(1, 2, 3, 4), 1234)
    same(p, "an_own(1, 2, 3)", G.an_own(1, 2, 3), 123)
    n = Ref{Cint}(0)
    same(p, "an_mixed(1.5, \"hello\", n)", G.an_mixed(1.5, "hello", n), 3.0)
    same(p, "the length an_mixed wrote", n[], Cint(5))
    same(p, "names of an_types", argument_names(G.an_types), [["Ptr_", "Cint_", "Ref_", "NTuple_"]])
    same(p, "names of an_modules", argument_names(G.an_modules), [["Base_", "Core_", "RepliBuild_", "GC_"]])
    same(p, "names of an_own", argument_names(G.an_own), [["LIBRARY_PATH_", "nothing_", "missing_"]])
end

probe("named_like_a_type_of_its_signature") do p
    same(p, "an_state(Ref(state(41)))", G.an_state(Ref(G.state(41))), 42)
    same(p, "an_cfg(Cfg(21))", G.an_cfg(G.Cfg(21)), 42)
    same(p, "an_mode(MODE_B)", G.an_mode(G.MODE_B), 20)
    # The types keep their names; the arguments are the ones that moved.
    (G.state isa DataType && G.Cfg isa DataType && G.Mode isa Type) || push!(p, "state, Cfg or Mode is not a type")
    for (f, taken) in ((G.an_state, "state"), (G.an_cfg, "Cfg"), (G.an_mode, "Mode"))
        names = argument_names(f)
        (length(names) == 1 && length(names[1]) == 1 && names[1][1] != taken && startswith(names[1][1], taken)) ||
            push!(p, "names of $(nameof(f)) = $(repr(names))")
    end
end

probe("ordinary_names_are_kept") do p
    same(p, "an_plain(1, …, 5)", G.an_plain(1, 2, 3, 4, 5), 12345)
    same(p, "names of an_plain", argument_names(G.an_plain), [["count", "read", "get", "size", "mod"]])
    # Words Julia reads between two values are arguments like any other.
    same(p, "an_infix(1, 2, 3)", G.an_infix(1, 2, 3), 123)
    same(p, "names of an_infix", argument_names(G.an_infix), [["isa", "in", "where"]])
end

probe("variadic") do p
    same(p, "an_sum(0)", G.an_sum(0), 0)
    same(p, "an_sum_Cint(1, 7)", G.an_sum_Cint(1, 7), 7)
    same(p, "an_sum_Cint_Cint(2, 3, 4)", G.an_sum_Cint_Cint(2, 3, 4), 7)
    same(p, "names of an_sum_Cint", first.(argument_names(G.an_sum_Cint)), ["ccall_"])
end

if lang == "cpp"
    probe("through_a_thunk_and_a_plain_call") do p
        same(p, "an_thunked(1, 2, 3, 4)", G.an_thunked(1, 2, 3, 4), 1234)
        same(p, "an_direct(1, 2, 3, 4)", G.an_direct(1, 2, 3, 4), 1234)
        same(p, "names of an_thunked", argument_names(G.an_thunked), [["Base_", "RepliBuild_", "GC_", "Ptr_"]])
        same(p, "names of an_direct", argument_names(G.an_direct), [["Base_", "Ptr_", "arg3", "ccall_"]])
    end

    probe("a_factory_class_and_its_methods") do p
        m = G.Meter(Cint(1), Cint(2))
        m isa G.Meter || push!(p, "Meter(1, 2) is a $(typeof(m))")
        same(p, "add(m, 3, 4)", G.add(m, Cint(3), Cint(4)), 46)       # 12 + 34
        same(p, "scaled(m, 2)", G.scaled(m, Cint(2)), 92)
        same(p, "Meter_add(m, 0, 1)", G.Meter_add(m, 0, 1), 47)
        same(p, "Meter_scaled(m, 3)", G.Meter_scaled(m, 3), 141)
        # A parameter named like the proxy's own receiver.
        same(p, "take(m, 1, 2)", G.take(m, Cint(1), Cint(2)), 35)     # 47 - 12
        same(p, "names of take", argument_names(G.take), [["obj", "obj_2", "handle"]])
        # ...and a factory's, named like what its constructor's body calls.
        m3 = G.Meter(Cint(1), Cint(2), Cint(3))
        same(p, "scaled(Meter(1, 2, 3), 1)", G.scaled(m3, Cint(1)), 123)
        same(p, "names of make_meter_of", argument_names(G.make_meter_of), [["finalizer", "handle", "obj"]])
        raw = G.make_meter(9, 9)
        same(p, "Meter_scaled(make_meter(9, 9), 1)", G.Meter_scaled(raw, 1), 99)
        G.destroy_meter(raw)
    end
end

println("PROBE_DONE")
