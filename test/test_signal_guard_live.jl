#!/usr/bin/env julia
# test/test_signal_guard_live.jl — a library whose static initializers replace
# Julia's signal handlers (as CERN ROOT's libCore does), opened through the JIT
# path every C++ wrapper's `__init__` takes (`initialize_global_jit`), then the
# collector run hard on four threads.
#
# test/signal_guard_test/sigtaker.c installs a handler for SIGSEGV, SIGBUS and
# SIGUSR2 that says so and ends the process. Checks, each in a child with four
# threads: opened with a plain `dlopen`, the first collections end the process
# in that handler (the fixture does what it is for); opened through
# `initialize_global_jit`, Julia's handlers are back and the child exits 0.
#
# Needs clang. The in-process half is test_signal_guard.jl.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _SGL_SRC = joinpath(@__DIR__, "signal_guard_test", "sigtaker.c")

_sgl_child(open_expr) = """
using RepliBuild, Libdl
lib = ARGS[1]
$open_expr
segv = zeros(UInt8, 256)
ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{UInt8}), Cint(11), C_NULL, segv)
info = zeros(UInt8, 32)
h = GC.@preserve segv unsafe_load(Ptr{UInt}(pointer(segv)))
ccall(:dladdr, Cint, (Ptr{Cvoid}, Ptr{UInt8}), Ptr{Cvoid}(h), info)
p = GC.@preserve info unsafe_load(Ptr{Ptr{UInt8}}(pointer(info)))
# Flushed: the library's handler ends the process with `_exit`, which writes
# nothing still in Julia's buffer.
println("PROBE segv_handler_in: ", p == C_NULL ? "?" : basename(unsafe_string(p))); flush(stdout)
println("PROBE answer: ", ccall(dlsym(dlopen(lib), :sigtaker_answer), Cint, ())); flush(stdout)
tasks = [Threads.@spawn begin
             s = 0
             for i in 1:200
                 v = [rand(100) for _ in 1:2000]; s += length(v)
                 i % 10 == 0 && GC.gc(i % 20 == 0)
             end
             s
         end for _ in 1:4]
println("PROBE collections: ", sum(fetch.(tasks)), " on ", Threads.nthreads(), " threads")
println("PROBE_DONE")
"""

if requires("Signal guard (live)", :clang)
if !Sys.islinux()
    @testset "Signal guard (live) (skipped — Linux only)" begin
        @test_skip false
    end
else
@testset "Signal guard (live): a library that takes Julia's signal handlers" begin
    dir = mktempdir()
    lib = joinpath(dir, "libsigtaker.so")
    run(`clang -shared -fPIC -g -O1 -o $lib $_SGL_SRC`)
    @test isfile(lib)

    @testset "opened with a plain dlopen, a collection on four threads ends the process" begin
        r = run_isolated(`-t 4 -e $(_sgl_child("Libdl.dlopen(lib)")) $lib`; timeout = 300, echo = false)
        @test !r.ok
        @test occursin("SIGTAKER: the library's handler ran", r.output)
        @test occursin("PROBE segv_handler_in: libsigtaker.so", r.output)
    end

    @testset "opened through initialize_global_jit, Julia's handlers are back and it exits 0" begin
        r = run_isolated(`-t 4 -e $(_sgl_child("RepliBuild.JITManager.initialize_global_jit(lib)")) $lib`;
                         timeout = 300)
        v = probe_verdicts(r.output)
        @test r.ok && haskey(v, "PROBE_DONE")
        @test startswith(get(v, "segv_handler_in", ""), "libjulia-internal")
        @test get(v, "answer", "") == "42"
        @test startswith(get(v, "collections", ""), "1600000 on 4 threads")
        @test !occursin("SIGTAKER", r.output)
        @test occursin("libsigtaker.so replaced Julia's handler for SIGBUS, SIGSEGV, SIGUSR2", r.output)
    end
end
end
end
