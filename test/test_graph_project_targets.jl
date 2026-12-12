#!/usr/bin/env julia
# test/test_graph_project_targets.jl — `[graph] project_targets`: targets of the
# project's own build that `build` makes beside the libraries it wraps (what a
# library reads at run time and no generator needs: ROOT's `move_artifacts`).
# Needs no toolchain: the key's reading and writing, and how a name resolves to
# a target of the configured graph or is refused. The live half, which has the
# project's ninja make one, is test_graph_project_targets_live.jl.

using Test
using RepliBuild

const _PT_CM = RepliBuild.ConfigurationManager
const _PT_BG = RepliBuild.BuildGraph
const _PT_GG = RepliBuild.GraphGenerators

function _pt_config(graph_lines::String)
    dir = mktempdir()
    toml = joinpath(dir, "replibuild.toml")
    write(toml, "[project]\nname = \"pt\"\nroot = \".\"\n\n[graph]\nsource = \".\"\n" * graph_lines)
    return (toml, dir)
end

@testset "Graph project targets" begin
    @testset "the key is read, written back, and checked like every [graph] key" begin
        (toml, _) = _pt_config("project_targets = [\"move_artifacts\", \"data\", \"move_artifacts\"]\n")
        cfg = _PT_CM.load_config(toml)
        @test cfg.graph.project_targets == ["move_artifacts", "data"]
        # Written back as it was read (`save_config`), so `build`'s own write
        # of the TOML keeps it.
        _PT_CM.save_config(cfg)
        @test _PT_CM.load_config(toml).graph.project_targets == ["move_artifacts", "data"]
        # Absent: no targets, and nothing written.
        (toml2, _) = _pt_config("")
        cfg2 = _PT_CM.load_config(toml2)
        @test cfg2.graph.project_targets == String[]
        _PT_CM.save_config(cfg2)
        @test !occursin("project_targets", read(toml2, String))
        # A value of the wrong type is an error naming the key.
        (bad, _) = _pt_config("project_targets = \"move_artifacts\"\n")
        @test_throws "[graph] project_targets must be a list" _PT_CM.load_config(bad)
        # `discover` keeps the whole [graph] section of an existing TOML.
        @test ("graph", "*") in RepliBuild.Discovery.PRESERVED_TOML_KEYS
        # The positional constructor without the field still works (no targets).
        gc = _PT_CM.GraphConfig("/s", "", String[], String[], "Release", "/b/cmake", "/o")
        @test gc.project_targets == String[]
    end

    @testset "a name resolves to a target of the configured graph, or is refused" begin
        grp = _PT_BG.CompileGroup("C", String[], String[], _PT_BG.IncludeDir[])
        t(name, kind; id = name * "::@1") = _PT_BG.GraphTarget(id, name, kind, _PT_BG.GraphSource[], [grp],
                                                              String[], String[], String[])
        g = _PT_BG.TargetGraph("/src", "/build", [t("pt", :shared), t("pt_data", :utility),
                                                  t("move_artifacts", :utility; id = "move_artifacts::@abc")])
        @test _PT_GG.project_target_names(g, ["pt_data"]) == ["pt_data"]
        # By File API id too, as `[graph] targets` takes either; named as ninja names it.
        @test _PT_GG.project_target_names(g, ["move_artifacts::@abc", "move_artifacts"]) == ["move_artifacts"]
        err = try _PT_GG.project_target_names(g, ["pt_data", "nope", "gone"]); "" catch e; sprint(showerror, e) end
        @test occursin("[graph] project_targets names \"nope\", \"gone\", which are not targets", err)
        @test occursin("/build", err)
        # Nothing asked: nothing to check, nothing run.
        @test _PT_GG.make_project_targets(g, String[]) == ""
    end
end
