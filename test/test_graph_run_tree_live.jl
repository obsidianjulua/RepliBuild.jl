#!/usr/bin/env julia
# test/test_graph_run_tree_live.jl — a graph project whose library finds files
# by its own location, called from Julia through the run tree (GraphRunTree)
# that `build` lays out and the graph module opens first.
#
# test/runtree_test/ (copied to a temp dir first; see its CMakeLists.txt):
# greet reads <its directory>/../share/greet/greeting.txt when it loads and
# opens <its directory>/libplug.so by path; plug holds a counter.
#
# Checks: each library has its place in the run tree and is the same file
# there. In children: through a graph module without the run tree, greet
# finds itself in RepliBuild's <output>/greet/lib and finds neither file;
# through the graph module wrap writes, greet reads the project's greeting and
# opens plug by path, and that plug is the copy the wrapper calls (one
# counter, one loaded copy of each library). After an edit and a second build
# that links greet again, each run path is still its library's file; and in
# the registry's vendored copy too.
#
# Needs cmake, ninja, clang and llvm-link. The file layout half is
# test_graph_run_tree.jl.

using Test
using TOML
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const RTL_FIXTURE = joinpath(@__DIR__, "runtree_test")

rtl_probe(load, prelude) = """
    $prelude
    const _loaded = String[]
    function _cb(info::Ptr{Cvoid}, ::Csize_t, ::Ptr{Cvoid})::Cint
        n = unsafe_load(Ptr{Ptr{UInt8}}(info + 8))
        n == C_NULL || push!(_loaded, unsafe_string(n))
        return Cint(0)
    end
    M = $load
    println("PROBE dir: ", M.Greet.greet_dir())
    println("PROBE text: ", repr(M.Greet.greet_text()))
    a = M.Greet.greet_plug(); b = M.Plug.plug_bump(); c = M.Plug.plug_count()
    println("PROBE counter: ", (a, b, c))
    ccall(:dl_iterate_phdr, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), @cfunction(_cb, Cint, (Ptr{Cvoid}, Csize_t, Ptr{Cvoid})), C_NULL)
    println("PROBE copies: ", (count(endswith("/libgreet.so"), _loaded), count(endswith("/libplug.so"), _loaded)))
    println("PROBE_DONE")
    """

function rtl_run(load; prelude = "")
    r = run_isolated(`-e $(rtl_probe(load, prelude))`; timeout = 600)
    v = probe_verdicts(r.output)
    haskey(v, "PROBE_DONE") || println(stderr, r.output)
    return v
end
rtl_include(path) = "include($(repr(path)))"
same_file(a, b) = isfile(a) && isfile(b) && stat(a).inode == stat(b).inode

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
    home = joinpath(work, "home")
    withenv("REPLIBUILD_HOME" => home, "REPLIBUILD_JULIA_ENV" => "none") do

    RepliBuild.build(toml)
    RepliBuild.wrap(toml)
    config = RepliBuild.ConfigurationManager.load_config(toml)
    out = config.graph.out_dir
    module_file = joinpath(out, "RuntreeFixture.jl")
    libs = TOML.parsefile(joinpath(out, "graph.toml"))["libraries"]

    @testset "each library has its place in the run tree, and is the same file there" begin
        @test sort([l["run"] for l in libs]) == ["run/lib/libgreet.so", "run/lib/libplug.so"]
        for l in libs
            @test same_file(joinpath(out, l["run"]), joinpath(out, l["library"]))
        end
        @test islink(joinpath(out, "run", "share"))
        @test occursin("module _RunTree", read(module_file, String))
    end

    @testset "without the run tree, the library finds nothing beside it" begin
        own = RepliBuild.GraphMode.graph_module_text("RuntreeFixture", [l["module"] => l["wrapper"] for l in libs])
        write(joinpath(out, "RuntreeFixtureOwn.jl"), own)
        v = rtl_run(rtl_include(joinpath(out, "RuntreeFixtureOwn.jl")))
        @test get(v, "dir", "") == joinpath(out, "greet", "lib")
        @test get(v, "text", "") == "\"\""
        @test get(v, "counter", "") == "(-1, 1, 1)"
    end

    @testset "through the graph module wrap writes: the project's files, and one copy of plug" begin
        v = rtl_run(rtl_include(module_file))
        @test get(v, "dir", "") == joinpath(out, "run", "lib")
        @test get(v, "text", "") == "\"hello from beside the library\""
        # greet's dlopen of <its dir>/libplug.so reached the copy the wrapper
        # calls: one counter, bumped twice
        @test get(v, "counter", "") == "(1, 2, 2)"
        @test get(v, "copies", "") == "(1, 1)"
    end

    @testset "built again after an edit: each run path is still its library's file" begin
        greet = joinpath(out, "greet", "lib", "libgreet.so")
        before = read(greet)
        src = joinpath(proj, "greet", "greet.c")
        write(src, read(src, String) * "\nint greet_version(void) { return 2; }\n")
        RepliBuild.build(toml)
        @test read(greet) != before          # greet was linked again
        for l in libs
            @test same_file(joinpath(out, l["run"]), joinpath(out, l["library"]))
        end
        v = rtl_run(rtl_include(module_file))
        @test get(v, "text", "") == "\"hello from beside the library\""
    end

    @testset "registered: the vendored run tree is one file per library" begin
        entry = RepliBuild.register(toml)
        vend = joinpath(home, "builds", entry.build_hash)
        for l in libs
            @test same_file(joinpath(vend, l["run"]), joinpath(vend, l["library"]))
        end
        @test islink(joinpath(vend, "run", "share"))
        v = rtl_run("RepliBuild.use(\"runtree_fixture\")"; prelude = "using RepliBuild")
        @test get(v, "dir", "") == joinpath(vend, "run", "lib")
        @test get(v, "text", "") == "\"hello from beside the library\""
        @test get(v, "counter", "") == "(1, 2, 2)"
    end

    end # withenv
end
end
end
