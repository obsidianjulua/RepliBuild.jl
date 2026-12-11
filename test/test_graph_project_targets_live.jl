#!/usr/bin/env julia
# test/test_graph_project_targets_live.jl — `[graph] project_targets` on a CMake
# project: the project's own build makes the named target beside the libraries
# RepliBuild builds and wraps.
#
# test/project_targets_test/ (copied to a temp dir first): a library `pt`, and a
# target `pt_data` that copies data.txt to <build>/share/pt/data.txt and that
# nothing depends on. Checks: without the key the file is not made; with it,
# `build` says so and the file is there, and `pt` is built and wrapped as
# before; a name that is no target is refused before anything is compiled.
#
# Needs cmake, ninja and clang. The planning half is test_graph_project_targets.jl.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const PTL_FIXTURE = joinpath(@__DIR__, "project_targets_test")

function ptl_project(extra::String)
    proj = joinpath(mktempdir(), "pt")
    cp(PTL_FIXTURE, proj)
    toml = joinpath(proj, "replibuild.toml")
    write(toml, "[project]\nname = \"pt_fixture\"\nroot = \".\"\n\n[graph]\nsource = \".\"\n" * extra)
    return (proj, toml)
end

if requires("Graph project targets (live)", :cmake, :clang, :llvm_link)
if Sys.which("ninja") === nothing
    @testset "Graph project targets (live) (skipped — not found: ninja)" begin
        @test_skip false
    end
else
@testset "Graph project targets (live): the project's own build makes a named target" begin
    withenv("REPLIBUILD_HOME" => mktempdir(), "REPLIBUILD_JULIA_ENV" => "none") do
        @testset "without the key, the file the target makes is not there" begin
            (_, toml) = ptl_project("")
            RepliBuild.build(toml)
            cfg = RepliBuild.ConfigurationManager.load_config(toml)
            @test !isfile(joinpath(cfg.graph.cmake_dir, "share", "pt", "data.txt"))
        end

        @testset "with it, build says so and the project's build makes the file" begin
            (_, toml) = ptl_project("project_targets = [\"pt_data\"]\n")
            log = tempname()
            open(log, "w") do io
                redirect_stdout(io) do
                    RepliBuild.build(toml)
                end
            end
            out = read(log, String)
            @test occursin("project targets: pt_data, made by the project's own build system", out)
            cfg = RepliBuild.ConfigurationManager.load_config(toml)
            data = joinpath(cfg.graph.cmake_dir, "share", "pt", "data.txt")
            @test isfile(data) && read(data, String) == "run-time data the project builds\n"
            # The library is RepliBuild's, built and wrapped as before.
            m = RepliBuild.wrap(toml)
            @test isfile(m)
            r = run_isolated(`-e "M = include($(repr(m))); println(\"PROBE value: \", M.Pt.pt_value()); println(\"PROBE_DONE\")"`)
            @test get(probe_verdicts(r.output), "value", "") == "7"
        end

        @testset "a name that is no target is refused before anything is compiled" begin
            (proj, toml) = ptl_project("project_targets = [\"pt_data\", \"no_such_target\"]\n")
            err = try RepliBuild.build(toml); "" catch e; sprint(showerror, e) end
            @test occursin("[graph] project_targets names \"no_such_target\", which is not a target", err)
            cfg = RepliBuild.ConfigurationManager.load_config(toml)
            @test !isdir(joinpath(cfg.graph.out_dir, "pt"))
        end
    end
end
end
end
