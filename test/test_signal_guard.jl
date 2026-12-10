#!/usr/bin/env julia
# test/test_signal_guard.jl — Julia's signal handlers are kept across a library's
# open (JITManager `_rb_keep_julia_signals`). In a child, since a test that
# changes a handler of its own process may take the process with it: the
# handlers Julia set are saved when RepliBuild loads, a replaced one is put
# back, a second check finds nothing to put back and warns no more, and a
# signal Julia never set is left to whoever set it. Needs no toolchain;
# test_signal_guard_live.jl opens a library whose initializer replaces them.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _SG_CHILD = raw"""
using RepliBuild
const J = RepliBuild.JITManager
check(name, ok, detail = "") = println("PROBE ", name, ": ", ok ? "PASS" : "FAIL " * string(detail))
saved = sort!(collect(keys(J._RB_JULIA_SIGNALS)))
check("saved", Cint(11) in saved && Cint(12) in saved, saved)
# A signal Julia never set (SIGALRM, 14) is not saved, so it is never touched.
check("not_julias", !(Cint(14) in saved), saved)
# Replace SIGUSR2 by SIG_IGN, as a library's initializer would replace it.
ign = zeros(UInt8, J._RB_SIGACTION_BYTES)
GC.@preserve ign unsafe_store!(Ptr{UInt}(pointer(ign)), UInt(1))
ccall(:sigaction, Cint, (Cint, Ptr{UInt8}, Ptr{Cvoid}), Cint(12), ign, C_NULL)
check("replaced", J._rb_handler(J._rb_sigaction(Cint(12))) == 1)
# ...and SIGALRM too, which is not Julia's.
ccall(:sigaction, Cint, (Cint, Ptr{UInt8}, Ptr{Cvoid}), Cint(14), ign, C_NULL)
restored = J._rb_keep_julia_signals("/somewhere/libfake.so")
check("restored", restored == Cint[12], restored)
check("back", J._rb_handler(J._rb_sigaction(Cint(12))) == J._rb_handler(J._RB_JULIA_SIGNALS[Cint(12)]))
check("alarm_left", J._rb_handler(J._rb_sigaction(Cint(14))) == 1)
check("again_nothing", isempty(J._rb_keep_julia_signals("/somewhere/libfake.so")))
println("PROBE_DONE")
"""

if !Sys.islinux()
    @testset "Signal guard (Linux only): nothing is kept here" begin
        @test isempty(RepliBuild.JITManager._rb_keep_julia_signals("libfake"))
    end
else
@testset "Signal guard: Julia's handlers are kept across a library's open" begin
    r = run_isolated(`-e $_SG_CHILD`; timeout = 300)
    v = probe_verdicts(r.output)
    @test r.ok && haskey(v, "PROBE_DONE")
    checked = 0
    for name in ("saved", "not_julias", "replaced", "restored", "back", "alarm_left", "again_nothing")
        @test (name, get(v, name, "no PROBE line")) == (name, "PASS"); checked += 1
    end
    @test checked == 7
    # One warning, naming the library and the signal.
    @test count("replaced Julia's handler", r.output) == 1
    @test occursin("libfake.so replaced Julia's handler for SIGUSR2", r.output)
end
end
