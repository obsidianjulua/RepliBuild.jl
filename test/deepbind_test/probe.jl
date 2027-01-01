# One wrapper, in a process of its own:
#   julia probe.jl <wrapper> <base wrapper> <what the C program printed> <case>
# <case>: `first` loads the wrapper, then the library it links; `base_first` the
# other way round; `opened_before` opens the library without the flag and then
# loads the wrapper, which is how every C wrapper's library was opened once.
using RepliBuild
import Libdl

const (WRAPPER, BASE, NATIVE, CASE) = ARGS
say(name, ok, seen = "") = (println("PROBE $name: ", ok ? "PASS" : "FAIL $(repr(seen))"); flush(stdout))

if CASE == "opened_before"
    lib = first(f for f in readdir(dirname(WRAPPER); join = true) if endswith(f, "math.so"))
    Libdl.dlopen(lib, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
end
CASE == "base_first" && (@eval const B = include(BASE))
const M = include(WRAPPER)
CASE == "base_first" || (@eval const B = include(BASE))

const (SUM, EXP_ERRNO, LOG_ERRNO) = parse.((UInt64, Cint, Cint), split(NATIVE, ','))
say("sum", M.dm_sum() == SUM, M.dm_sum())
say("errno", (M.dm_exp_errno(1e4), M.dm_log_errno(-1.0)) == (EXP_ERRNO, LOG_ERRNO), (M.dm_exp_errno(1e4), M.dm_log_errno(-1.0)))

# Julia's own function, called by the library.
twice(x::Cdouble)::Cdouble = (GC.gc(false); 2x)
say("callback", M.dm_apply(@cfunction(twice, Cdouble, (Cdouble,)), 4.0) == 9.0)

# One copy of the library it links, whichever of the two was loaded first.
say("one_copy", (M.dm_next(), B.db_next(), M.dm_next()) == (1, 2, 3))

copies(name) = unique(String[last(split(l)) for l in eachline("/proc/self/maps") if occursin(name, l)])
if isdefined(M, :dm_refuse)
    thrown(f) = try f(); nothing catch e; e end
    e = thrown(() -> M.dm_refuse(7))
    say("exception", e !== nothing && occursin("refused 7", sprint(showerror, e)), e)
    say("caught_inside", M.dm_caught() == true)
    say("text", M.dm_shout("x"^40) == "x"^40 * "!", M.dm_shout("x"^40))
    say("thunk", M.dm_root(8.0) ≈ 8.0^0.3)
    say("one_runtime", length(copies("libstdc++.so")) == 1, copies("libstdc++.so"))
    say("one_dialect", length(copies("libJLCS.so")) == 1, copies("libJLCS.so"))
end
println("PROBE_DONE")
