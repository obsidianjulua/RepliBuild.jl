# One wrapper, in a process of its own:
#   julia probe.jl <wrapper> <base wrapper> <what the C program printed> <case>
# <case>: `first` loads the wrapper, then the library it links; `base_first` the
# other way round; `opened_before` opens the library without the flag and then
# loads the wrapper, which is how every C wrapper's library was opened once;
# `decoy` loads `libdecoy.so` from beside the wrapper first, whose `dm::root` is
# another function of the same name; `interposed` runs with the allocator of
# interposer.c in front of the C library's (`LD_PRELOAD`).
using RepliBuild
import Libdl

const (WRAPPER, BASE, NATIVE, CASE) = ARGS
say(name, ok, seen = "") = (println("PROBE $name: ", ok ? "PASS" : "FAIL $(repr(seen))"); flush(stdout))

if CASE == "opened_before"
    lib = first(f for f in readdir(dirname(WRAPPER); join = true) if endswith(f, "math.so"))
    Libdl.dlopen(lib, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
end
CASE == "decoy" && Libdl.dlopen(joinpath(dirname(WRAPPER), "libdecoy.so"), Libdl.RTLD_NOW | Libdl.RTLD_GLOBAL)
CASE == "base_first" && (@eval const B = include(BASE))
const M = include(WRAPPER)
CASE == "base_first" || (@eval const B = include(BASE))

const (SUM, EXP_ERRNO, LOG_ERRNO) = parse.((UInt64, Cint, Cint), split(NATIVE, ','))
const ERRNO = (M.dm_exp_errno(1e4), M.dm_log_errno(-1.0))
if CASE == "interposed"
    # The library is opened as it was before the flag, and Julia's math answers.
    say("as_before", M.dm_sum() != SUM && ERRNO == (0, 0), ERRNO)
    ip = Libdl.dlopen(ENV["LD_PRELOAD"])
    calls() = ccall(Libdl.dlsym(ip, :ip_calls), Clong, ())
    before = calls()
    M.dm_allocate(200_000)
    n = calls() - before
    say("counted", n >= 200_000, n)
else
    say("sum", M.dm_sum() == SUM, M.dm_sum())
    say("errno", ERRNO == (EXP_ERRNO, LOG_ERRNO), ERRNO)
end

# The C library's memory freed by the library, and the library's freed by Julia.
say("strdup", all(_ -> M.dm_dup("hello") == 5, 1:200))
foreach(_ -> Libc.free(M.dm_make(100)), 1:200)
say("freed_here", true)
foreach(_ -> M.libc_free(M.dm_make(100)), 1:200)
say("libc_free", true)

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
    # What the library throws with is what its thunks catch with. (Counting the
    # files mapped would not say so: a package Julia 1.14 loads brings a second
    # libstdc++ that neither of them uses.)
    thrower(lib) = Libdl.dlsym(Libdl.dlopen(lib), :__cxa_throw)
    users = [M.LIBRARY_PATH, RepliBuild.MLIRNative.libJLCS_path()]
    isempty(M.THUNKS_LIBRARY_PATH) || push!(users, M.THUNKS_LIBRARY_PATH)
    say("one_runtime", length(unique(thrower.(users))) == 1, thrower.(users))
    say("one_dialect", length(copies("libJLCS.so")) == 1, copies("libJLCS.so"))
end
println("PROBE_DONE")
foreach(flush, (stdout, stderr))
# Not through the end of the process: there Julia's own libraries, which it opens
# with the flag, free what such an allocator gave them (Julia 1.13, `libgfortran`).
CASE == "interposed" && ccall(:_exit, Cvoid, (Cint,), 0)
