# Subprocess probe for test_call_site_decl_live.jl: the short calls of members
# the library's other unit only calls. Prints one "PROBE <case>: PASS|FAIL …"
# line each, then PROBE_DONE. Every expected value is what C++ computes.
# Run: julia --project=<RepliBuild> probe_call_site_decl.jl <wrapper_path>
using RepliBuild
const M = include(ARGS[1])

function probe(name, got, want)
    println("PROBE ", name, ": ", isequal(got, want) && typeof(got) == typeof(want) ? "PASS" :
            "FAIL got $(repr(got)), want $(repr(want))")
    flush(stdout)
end
attempt(f) = try f() catch e; first(sprint(showerror, e), 200) end

GC.@preserve begin
    p = Libc.malloc(M.struct_size(:RE))        # an untyped Ptr{Cvoid}
    M.cs_RE_RE(p, "b@c")
    probe("whole_call", attempt(() -> M.cs_RE_match(p, "ab@cd", 0)), true)
    # C++: re.match("ab@cd") is true, and RE::match(<the object's bytes>, "ab@cd") is not this call.
    probe("short_call_untyped", attempt(() -> M.cs_RE_match(p, "ab@cd")), true)
    probe("short_call_untyped_no_match", attempt(() -> M.cs_RE_match(p, "abcd")), false)
    probe("short_call_typed", attempt(() -> M.cs_RE_match(Ptr{M.RE}(p), "ab@cd")), true)
    probe("not_called_inline", attempt(() -> M.cs_RE_find(p, "ab@cd")), Cint(1))
    probe("static_on_no_object", attempt(() -> M.cs_RE_match("ab@cd", "b@c")), true)
    probe("static_no_match", attempt(() -> M.cs_RE_match("ab@cd", "zz")), false)
    M.cs_RE_destroy_RE(p); Libc.free(p)
end
re = M.ManagedRE("b@c")
probe("short_call_owned", attempt(() -> M.cs_RE_match(re, "ab@cd")), true)
probe("struct_short_call", attempt(() -> (b = Ref(M.Box(Cint(3))); M.cs_Box_shown(b, 1))), Cint(311))
gate = M.ManagedGate(7)
probe("unstated_whole_call", attempt(() -> M.cs_Gate_size(gate, 1, 2)), Cint(712))
probe("unstated_short_call", attempt(() -> M.cs_Gate_size(gate, 1)), Cint(714))
# Nobody but the class may call these: no call with the default left out.
shorter(f, n) = isdefined(M, f) ? count(m -> m.nargs - 1 == n, methods(getfield(M, f))) : 0
probe("private_no_short_call", shorter(:cs_RE_secret, 2), 0)
probe("protected_no_short_call", shorter(:cs_RE_guarded, 2), 0)
probe("struct_private_no_short_call", shorter(:cs_Box_hidden, 2), 0)
probe("unstated_private_no_short_call", shorter(:cs_Gate_inner, 2), 0)
println("PROBE_DONE")
