#!/usr/bin/env julia
# test/test_graph_run_tree_live.jl — a graph project whose library finds files
# by its own location, called from Julia through a run tree (GraphRunTree).
#
# test/runtree_test/ (copied to a temp dir first; see its CMakeLists.txt):
# greet reads <its directory>/../share/greet/greeting.txt when it loads and
# opens <its directory>/libplug.so by path; plug holds a counter.
#
# Checks, in children: through the graph module as wrap writes it, greet finds
# itself in RepliBuild's <output>/greet/lib and finds neither file (what a
# graph project gets today). Through the same module opening each library
# through the run tree first: greet reads the project's greeting, opens plug
# by path, and that plug is the copy the wrapper calls (one counter, one
# loaded copy of each library).
#
# Needs cmake, ninja, clang and llvm-link. The file layout half is
# test_graph_run_tree.jl.

using Test
using TOML
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const RTL_FIXTURE = joinpath(@__DIR__, "runtree_test")

rtl_probe(mod) = """
    const _loaded = String[]
    function _cb(info::Ptr{Cvoid}, ::Csize_t, ::Ptr{Cvoid})::Cint
        n = unsafe_load(Ptr{Ptr{UInt8}}(info + 8))
        n == C_NULL || push!(_loaded, unsafe_string(n))
        return Cint(0)
    end
    M = include($(repr(mod)))
    println("PROBE dir: ", M.Greet.greet_dir())
    println("PROBE text: ", repr(M.Greet.greet_text()))
    a = M.Greet.greet_plug(); b = M.Plug.plug_bump(); c = M.Plug.plug_count()
    println("PROBE counter: ", (a, b, c))
    ccall(:dl_iterate_phdr, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), @cfunction(_cb, Cint, (Ptr{Cvoid}, Csize_t, Ptr{Cvoid})), C_NULL)
    println("PROBE copies: ", (count(endswith("/libgreet.so"), _loaded), count(endswith("/libplug.so"), _loaded)))
    println("PROBE_DONE")
    """

function rtl_run(mod)
    r = run_isolated(`-e $(rtl_probe(mod))`; timeout = 600)
    v = probe_verdicts(r.output)
    haskey(v, "PROBE_DONE") || println(stderr, r.output)
    return v
end

if requires("Graph run tree (live)", :cmake, :clang, :llvm_link)
if Sys.which("ninja") === nothing || !Sys.islinux()
    @testset "Graph run tree (live) (skipped — Linux with ninja only)" begin
        @test_skip false
    end
else
@testset "Graph run tree (live): a library that finds files by its own location" begin
    work = mktempdir()
    proj = joinpath(work, "rt")
    cp(RTL_FIXTURE, proj)
    toml = joinpath(proj, "replibuild.toml")
    write(toml, """
        [project]
        name = "runtree_fixture"
        root = "."

        [graph]
        source = "."
        """)
    withenv("REPLIBUILD_HOME" => mktempdir(), "REPLIBUILD_JULIA_ENV" => "none") do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    config = RepliBuild.ConfigurationManager.load_config(toml)
    out = config.graph.out_dir
    bld = config.graph.cmake_dir
    module_file = joinpath(out, "RuntreeFixture.jl")
    @test isfile(module_file)

    @testset "through RepliBuild's own folders, the library finds nothing beside it" begin
        v = rtl_run(module_file)
        @test get(v, "dir", "") == joinpath(out, "greet", "lib")
        @test get(v, "text", "") == "\"\""
        @test get(v, "counter", "") == "(-1, 1, 1)"
    end

    g = RepliBuild.CMakeGraph.read_cmake_graph(bld)
    pairs = RepliBuild.GraphRunTree.lay_out_graph(out, g)
    @testset "the run tree places each library where the project's build puts it" begin
        @test Dict(pairs) == Dict("run/lib/libplug.so" => "plug/lib/libplug.so",
                                  "run/lib/libgreet.so" => "greet/lib/libgreet.so")
        for (r, l) in pairs
            @test stat(joinpath(out, r)).inode == stat(joinpath(out, l)).inode
        end
        @test islink(joinpath(out, "run", "share"))
    end

    @testset "opened through the run tree first, it finds the project's files and one copy of plug" begin
        # What the graph module does once graph mode writes the run tree: the
        # preload submodule ahead of the library wrappers.
        text = read(module_file, String)
        head = "module RuntreeFixture\n"
        @test occursin(head, text)
        preloaded = replace(text, head => head * "\n" * RepliBuild.GraphRunTree.preload_text(pairs); count = 1)
        run_module = joinpath(out, "RuntreeFixtureRun.jl")
        write(run_module, preloaded)
        v = rtl_run(run_module)
        @test get(v, "dir", "") == joinpath(out, "run", "lib")
        @test get(v, "text", "") == "\"hello from beside the library\""
        # greet's dlopen of <its dir>/libplug.so reached the copy the wrapper
        # calls: one counter, bumped twice
        @test get(v, "counter", "") == "(1, 2, 2)"
        @test get(v, "copies", "") == "(1, 1)"
    end
end
end
end
