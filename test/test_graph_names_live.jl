#!/usr/bin/env julia
# test/test_graph_names_live.jl — a graph project whose libraries the
# project's build does not call lib<target>.so, built, wrapped and called from
# Julia through the run tree (GraphRunTree.lay_out_graph).
#
# test/graph_names_test/ (copied to a temp dir first; see its CMakeLists.txt):
# `world` is libhelloworld.so (OUTPUT_NAME), `ver` is libabsl_ver.so.1.2 with
# its links (OUTPUT_NAME, VERSION, SOVERSION) and is made by the project's own
# build too (`[graph] project_targets`), `blank` compiles to no function, and
# `user` links the three. `log_entry` and `point` are C++ libraries whose
# target names are a class each binds: one only declared there, one defined.
#
# Checks: the build lays each library out at the project's file for it, the
# same file as RepliBuild's own; in a child, the graph module loads, `user`
# (which records RepliBuild's sonames, libworld.so and libver.so) calls both,
# and a dlopen of the project's versioned name (libabsl_ver.so.1) in the run
# tree is the copy the wrapper calls: one counter, one loaded copy of each.
# `blank` builds, is laid out and loaded, and has no wrapper and no module.
# `log_entry` and `point` get the modules RLogEntry and RPoint, and their
# types keep their names (GraphMode.library_module_names' `bound`).
#
# Needs cmake, ninja, clang and llvm-link. The layout half is
# test_graph_run_tree.jl.

using Test
using TOML
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const GNL_FIXTURE = joinpath(@__DIR__, "graph_names_test")

gnl_probe(module_file, verlink) = """
    const _loaded = String[]
    function _cb(info::Ptr{Cvoid}, ::Csize_t, ::Ptr{Cvoid})::Cint
        n = unsafe_load(Ptr{Ptr{UInt8}}(info + 8))
        n == C_NULL || push!(_loaded, unsafe_string(n))
        return Cint(0)
    end
    M = include($(repr(module_file)))
    println("PROBE world: ", M.World.world_answer())
    println("PROBE sum: ", M.User.user_sum())                 # 40 + 1
    h = Base.Libc.Libdl.dlopen($(repr(verlink)))
    bump = Base.Libc.Libdl.dlsym(h, :ver_bump)
    a = ccall(bump, Cint, ())                                  # 2, if it is the same copy
    println("PROBE counter: ", (a, M.Ver.ver_bump(), M.Ver.ver_count()))
    ccall(:dl_iterate_phdr, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), @cfunction(_cb, Cint, (Ptr{Cvoid}, Csize_t, Ptr{Cvoid})), C_NULL)
    world = count(n -> endswith(n, "/libhelloworld.so") || endswith(n, "/libworld.so"), _loaded)
    ver = count(n -> occursin("/libabsl_ver.so", n) || endswith(n, "/libver.so"), _loaded)
    blank = count(endswith("/libblank.so"), _loaded)
    println("PROBE copies: ", (world, ver, blank))
    println("PROBE modules: ", Base.names(M))
    println("PROBE types: ", (isdefined(M.RLogEntry, :LogEntry), isdefined(M.RPoint, :Point),
                              isdefined(M.RPoint, :c_Point)))
    println("PROBE point: ", M.RPoint.gn_point_x(Ref(M.RPoint.Point(Cint(7)))))
    println("PROBE entry: ", M.RLogEntry.gn_is_entry(C_NULL))
    println("PROBE_DONE")
    """

same_file(a, b) = isfile(a) && isfile(b) && stat(a).inode == stat(b).inode

if requires("Graph library names (live)", :cmake, :clang, :llvm_link)
if Sys.which("ninja") === nothing || !Sys.islinux()
    @testset "Graph library names (live) (skipped — Linux with ninja only)" begin
        @test_skip false
    end
else
@testset "Graph library names (live): files the project's build names its own way" begin
    work = mktempdir()
    proj = joinpath(work, "gn")
    cp(GNL_FIXTURE, proj)
    toml = joinpath(proj, "replibuild.toml")
    write(toml, """
        [project]
        name = "graph_names_fixture"
        root = "."

        [graph]
        source = "."
        targets = ["user", "log_entry", "point"]
        project_targets = ["ver"]
        """)
    withenv("REPLIBUILD_HOME" => joinpath(work, "home"), "REPLIBUILD_JULIA_ENV" => "none") do

    RepliBuild.build(toml)
    RepliBuild.wrap(toml)
    out = RepliBuild.ConfigurationManager.load_config(toml).graph.out_dir
    libs = Dict(l["name"] => l for l in TOML.parsefile(joinpath(out, "graph.toml"))["libraries"])
    module_file = joinpath(out, "GraphNamesFixture.jl")

    @testset "each library is laid out at the project's file for it" begin
        @test sort(collect(keys(libs))) == ["blank", "log_entry", "point", "user", "ver", "world"]
        # RepliBuild's own files keep RepliBuild's names
        @test libs["world"]["library"] == "world/lib/libworld.so"
        @test libs["ver"]["library"] == "ver/lib/libver.so"
        # the places are the project's: OUTPUT_NAME, and the versioned file
        # the project's build made, which its links name
        @test get(libs["world"], "run", "") == "run/lib/libhelloworld.so"
        @test get(libs["ver"], "run", "") == "run/lib/libabsl_ver.so.1.2"
        @test get(libs["user"], "run", "") == "run/lib/libuser.so"
        for l in values(libs)
            @test same_file(joinpath(out, l["run"]), joinpath(out, l["library"]))
        end
        for n in ("libabsl_ver.so", "libabsl_ver.so.1")
            p = joinpath(out, "run", "lib", n)
            @test islink(p) && same_file(p, joinpath(out, "ver", "lib", "libver.so"))
        end
        @test occursin("module _RunTree", read(module_file, String))
    end

    @testset "the graph module loads and calls them, one copy of each" begin
        r = run_isolated(`-e $(gnl_probe(module_file, joinpath(out, "run", "lib", "libabsl_ver.so.1")))`; timeout = 600)
        v = probe_verdicts(r.output)
        haskey(v, "PROBE_DONE") || println(stderr, r.output)
        @test get(v, "world", "") == "40"
        @test get(v, "sum", "") == "41"
        @test get(v, "counter", "") == "(2, 3, 3)"
        @test get(v, "copies", "") == "(1, 1, 1)"
        @test get(v, "modules", "") == "[:GraphNamesFixture, :RLogEntry, :RPoint, :User, :Ver, :World]"
        @test get(v, "types", "") == "(true, true, false)"
        @test get(v, "point", "") == "7"
        @test get(v, "entry", "") == "0"
    end

    # In `module LogEntry` no type LogEntry can be bound. A graph library's
    # module name is RepliBuild's own choice, so it gives way: the type is
    # what a caller names, and one Julia type across the graph.
    @testset "a module named like a type its library binds gives way" begin
        @test libs["log_entry"]["module"] == "RLogEntry"                # a class only declared there
        @test libs["point"]["module"] == "RPoint"                       # a class defined there
        @test libs["log_entry"]["wrapper"] == "log_entry/lib/RLogEntry.jl"
        @test occursin(r"(?m)^struct Point$", read(joinpath(out, libs["point"]["wrapper"]), String))
        @test occursin(r"(?m)^struct LogEntry <: RepliBuild\.NoLayout\.Record;", read(joinpath(out, libs["log_entry"]["wrapper"]), String))
        @test libs["user"]["module"] == "User" && libs["world"]["module"] == "World"
    end

    @testset "a library with nothing to call: built, laid out, no wrapper" begin
        b = libs["blank"]
        @test b["library"] == "blank/lib/libblank.so" && isfile(joinpath(out, b["library"]))
        @test get(b, "run", "") == "run/lib/libblank.so"
        @test !haskey(b, "wrapper") && !isfile(joinpath(out, "blank", "lib", "Blank.jl"))
        md = RepliBuild.Compiler._read_json(joinpath(out, b["metadata"]))
        @test isempty(md["functions"]) && RepliBuild.GraphMode.no_surface(md)
        @test "blank" in libs["user"]["link_dependencies"]
        @test !occursin("Blank", read(module_file, String))
    end

    end # withenv
end
end
end # requires
