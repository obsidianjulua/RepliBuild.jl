# Subprocess probe for test_coroutine_frames_live.jl: loads a wrapper of
# test/coroutine_frame_test, runs its coroutines, and looks for the frame
# types. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper>

import RepliBuild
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
check(p, ok, what) = ok || push!(p, what)

# A module that fails to load ends the probe here, with no PROBE_DONE.
const G = include(wrapper)

probe("coroutine_runs") do p
    c = G.mini_doubled(21)
    check(p, G.mini_lazy_int_done(c) == false, "done before get")
    check(p, G.mini_lazy_int_get(c) == 42, "get")
    check(p, G.mini_lazy_int_done(c) == true, "done after get")
    RepliBuild.release!(c)
end
probe("coroutine_throws") do p
    f = G.mini_failing(1)
    r = try G.mini_lazy_int_get(f); "returned" catch e; sprint(showerror, e) end
    check(p, occursin("failing coroutine", r), "get of the failing one: $r")
    RepliBuild.release!(f)
end
probe("no_frame_type") do p
    frames = filter(n -> occursin("coro_frame", String(n)), names(G; all = true))
    check(p, isempty(frames), "bound: $frames")
    copies = filter(n -> startswith(String(n), "struct_mini") || startswith(String(n), "class_std"), names(G; all = true))
    check(p, isempty(copies), "the frame's copies bound: $copies")
    check(p, !any(k -> occursin("coro_frame", String(k)), keys(G.STRUCT_SIZES)), "STRUCT_SIZES has a frame")
end
probe("library_types_kept") do p
    check(p, isdefined(G, :lazy_int) && isdefined(G, :promise_type), "lazy_int or promise_type missing")
    check(p, G.struct_size(:lazy_int) == 8, "struct_size(:lazy_int) = $(G.struct_size(:lazy_int))")
    check(p, :value in fieldnames(G.promise_type), "promise_type's fields: $(fieldnames(G.promise_type))")
end
println("PROBE_DONE")
