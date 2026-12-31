# probe.jl <wrapper.jl>: calls the wrapped library and prints every name its module binds.
using RepliBuild
include(abspath(ARGS[1]))
const M = Tally

function probe(f, name)
    r = try
        f() ? "PASS" : "FAIL wrong value"
    catch e
        "FAIL " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE ", name, ": ", r)
end
bound(p) = getfield(M, only(n for n in names(M; all = true) if occursin(p, string(n))))

for n in sort!(string.(names(M; all = true)))
    startswith(n, "#") || println("NAME ", n)
end

# The static members of the class over the named closure, under their name
# without a directory: read, changed by the library, read again.
probe("named_closure") do
    T = bound(r"^Tally_ty_lambda_at_tally_h_\d+_\d+$")
    count, count_ptr = bound(r"^ty_Tally_ty_lambda_at_tally_h_\d+_\d+_count$"), bound(r"^ty_Tally_ty_.*_count_ptr$")
    before = count()
    t = Ref(T())
    M.ty_use(t, 21) == 42 && before == 40 && count() == 41 && unsafe_load(count_ptr()) == 41
end
probe(() -> Int(bound(r"^ty_Tally_ty_lambda_at_tally_h_\d+_\d+_mode$")()) == 1, "enum_member")
probe("returned_closure") do
    # The only one left with a count: the closures local to a function have none.
    n = only(n for n in string.(names(M; all = true)) if occursin(r"^ty_Tally_lambda_at_tally_h_\d+_\d+_count$", n))
    T, count = getfield(M, Symbol(n[4:end-6])), getfield(M, Symbol(n))
    F = fieldtype(T, 1)
    count() == 40 && M.ty_use_adder(Ref(T(F(Cint(5)), Cint(0))), 2) == 7 && count() == 41
end
probe("upcast") do
    b = M.ty_make_both()
    r = bound(r"^Both_ty_lambda_at_tally_h_\d+_\d+_as_Right$")(b)
    M.ty_use_both(b) == 4 && M.ty_Right_right(r) == 4
end
# 3x + the count hidden() bumped (41), + (1 + 4) + ('a' + 1).
probe(() -> M.run_hidden(2) == 6 + 41 + 5 + 98, "hidden")
println("PROBE_DONE")
