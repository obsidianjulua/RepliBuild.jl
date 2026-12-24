# Subprocess probe for test_streams_live.jl: the library with a class that only
# looks like a standard stream. Run:
# julia --project=<RepliBuild> probe_lookalike.jl <wrapper_path>

using RepliBuild

const M = include(ARGS[1])

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
raised(f) = try f(); nothing catch e; e end

probe("the_real_stream") do p
    io = IOBuffer()
    check(p, "a printer", M.so_print_one(io, 1), 1)
    check(p, "a noexcept one", M.so_print_nothrow(io, 2), 2)
    check(p, "the stream comes back", M.so_chain(io) === io, true)
    check(p, "the text", String(take!(io)), "one 1nothrow 2chain")
end

probe("the_librarys_own_class") do p
    check(p, "takes no IO", raised(() -> M.lk_put_to(IOBuffer(), 3)) isa MethodError, true)
    own = M.lk_shared()
    n = M.lk_put_to(own, 3)
    check(p, "and takes its own object, as before", M.lk_put_to(own, 4), n + 4)
    # Two classes of the name and no parameter list to tell them apart.
    check(p, "C linkage takes no IO here", raised(() -> M.so_c_print(IOBuffer(), 1)) isa MethodError, true)
end

println("PROBE_DONE")
