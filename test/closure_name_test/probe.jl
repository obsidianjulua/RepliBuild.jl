# probe.jl <wrapper.jl>: calls the wrapped library and prints every name its module binds.
using RepliBuild
include(abspath(ARGS[1]))
const M = Closures

function probe(f, name)
    r = try
        f() ? "PASS" : "FAIL wrong value"
    catch e
        "FAIL " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE ", name, ": ", r)
end
bound(p) = [n for n in names(M; all = true) if occursin(p, string(n))]

for n in sort!(string.(names(M; all = true)))
    startswith(n, "#") || println("NAME ", n)
end
probe("count_front") do
    rows = [M.Row(1), M.Row(-1), M.Row(3)]
    M.count_front(rows, 3) == 2
end
probe("all_zero") do
    M.all_zero(Cfloat[0, 0], 2) == 1 && M.all_zero(Cfloat[0, 1], 2) == 0
end
probe(() -> M.guarded(4) == 9 + 1 + 6, "guarded")
probe(() -> M.from_header(4) == 12, "from_header")
probe("named_closure") do
    M.cl_with_named(Ref(M.Named(M.Twice(ntuple(_ -> 0x00, sizeof(M.Twice))), 7)), 5) == 17
end
# The exported instance over the header's closure is still called, with the
# struct under its name without a directory.
probe("exported_instance") do
    G = getfield(M, only(bound(r"^Guard_lambda_at_closures_h_\d+_\d+$")))
    run = getfield(M, only(bound(r"^cl_run_")))
    F = fieldtype(G, :f)
    sizeof(G) == 8 && run(G(F(Cint(3)), Cint(0)), 4) == 12
end
println("PROBE_DONE")
