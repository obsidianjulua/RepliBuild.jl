#!/usr/bin/env julia
# test/test_graph_generators_live.jl — `GraphGenerators.run_generators` against
# a real cmake configure of test/graph_generators_test/ with Ninja.
#
# The fixture's generated sources come from steps that run cmake only, in a
# library that links another library of the project, so cmake orders the steps
# after that library's artifact: the run must write them and compile nothing.
# A second library's header comes from a tool the project compiles: the
# project's own build makes the tool, and nothing else. A third set is
# rootcling's shape (a dictionary tool, a dictionary that reads another
# library and what that library's dictionary wrote), run by itself and then
# through `RepliBuild.build` and `wrap` as a `[graph]` project.
#
# Needs cmake, ninja and a C compiler (configure identifies one), hence
# devtests. test_graph_generators.jl covers the planning without a toolchain.

using Test
using TOML
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const GGL = RepliBuild.GraphGenerators
const BGL = RepliBuild.BuildGraph

_gg_posix(p) = replace(String(p), '\\' => '/')

# Files a compile or a link wrote, outside cmake's configure-time probes
# (CMakeFiles/<version>/ and CMakeFiles/CMakeScratch/).
function _gg_built(bld::String)
    out = String[]
    for (root, _, files) in walkdir(bld), f in files
        rel = _gg_posix(relpath(joinpath(root, f), bld))
        occursin(r"^CMakeFiles/(\d|CMakeScratch/)", rel) && continue
        occursin(r"\.(o|obj|a|lib|so|dll|exe)$", f) && push!(out, rel)
    end
    return sort!(out)
end

if requires("Graph generators (live)", :cmake, :clang, :llvm_link)
if Sys.which("ninja") === nothing
    @testset "Graph generators (live) (skipped — not found: ninja)" begin
        @test_skip false
    end
else
@testset "Graph generators (live)" begin
    src = _gg_posix(joinpath(@__DIR__, "graph_generators_test"))
    bld = _gg_posix(mktempdir()) * "/build"
    out, code = RepliBuild.BuildBridge.execute("cmake",
        ["-S", src, "-B", bld, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"]; use_llvm_env = false)
    code == 0 || println(stderr, out)
    @test code == 0

    b(p) = bld * "/" * p
    s(p) = src * "/" * p
    lib(name) = Sys.iswindows() ? [b("lib$name.dll"), b("lib$name.dll.a")] : [b("lib$name.so")]
    exe(name) = Sys.iswindows() ? [b("$name.exe")] : [b(name)]
    grp = BGL.CompileGroup("C", String[], String[], [BGL.IncludeDir(b("gen"), false)])
    target(name, kind, sources, deps, artifacts) =
        BGL.GraphTarget(name * "::@6890427a1f51a3e7e1df", name, kind, sources, [grp],
                        [d * "::@6890427a1f51a3e7e1df" for d in deps], String[], artifacts)
    base = target("gg_base", :shared, [BGL.GraphSource(s("base.c"), 1, false)], String[], lib("gg_base"))
    gg = target("gg", :shared,
                [BGL.GraphSource(s("main.c"), 1, false), BGL.GraphSource(b("gen/gg_gen.c"), 1, true),
                 BGL.GraphSource(b("gen/gg_gen.h"), 0, true), BGL.GraphSource(b("gen/gg_table.h"), 0, true)],
                ["gg_base"], lib("gg"))
    tool = target("gg_tool", :executable, [BGL.GraphSource(s("tool.c"), 1, false)], String[], exe("gg_tool"))
    tooluser = target("gg_tooluser", :shared,
                      [BGL.GraphSource(s("tooluser.c"), 1, false), BGL.GraphSource(b("tool_out.h"), 0, true)],
                      ["gg_tool"], lib("gg_tooluser"))

    @testset "steps that run cmake only write the sources and compile nothing" begin
        g = BGL.TargetGraph(src, bld, [base, gg])
        r = GGL.run_generators(g; use_llvm_env = false)
        @test r.plan.requested == [b("gen/gg_gen.c"), b("gen/gg_gen.h"), b("gen/gg_table.h")]
        @test all(isfile, r.plan.requested)
        @test strip(read(b("gen/gg_table.h"), String)) == "#define GG_TABLE_VALUE (21 * 2)"
        @test length(r.ran) == 2
        @test sort(basename.(r.ran[1].outputs)) == ["gg_gen.c", "gg_gen.h"]
        @test basename.(r.ran[2].outputs) == ["gg_table.h"]
        # cmake's order-only input on libgg_base was left out, and nothing built it
        @test r.plan.dropped == ["gg_base"]
        @test isempty(_gg_built(bld))
        @test !any(isfile, vcat(base.artifacts, gg.artifacts))
        # the project's own build was never run: ninja keeps no log for it
        @test !isfile(b(".ninja_log"))
        @test isfile(r.manifest) && startswith(r.manifest, b("CMakeFiles/replibuild_generators/"))

        # every call runs every step again, and writes the same files
        before = read(b("gen/gg_table.h"), String)
        r2 = GGL.run_generators(g; use_llvm_env = false)
        @test length(r2.ran) == 2
        @test read(b("gen/gg_table.h"), String) == before
        @test isempty(_gg_built(bld))
    end

    @testset "a tool the project compiles is made by the project's own build, and nothing else is" begin
        g = BGL.TargetGraph(src, bld, [tool, tooluser])
        r = GGL.run_generators(g; use_llvm_env = false)
        n = only(r.made)
        @test (n.target, n.why) == ("gg_tool", :tool)
        @test n.artifact == only(exe("gg_tool"))
        @test n.needed_by == [b("tool_out.h")]
        @test isfile(only(exe("gg_tool")))
        @test strip(read(b("tool_out.h"), String)) == "#define TOOL_OUT 7"
        @test length(r.ran) == 1 && isempty(r.plan.project)
        # the project's build ran (ninja's own log), and compiled the tool only
        @test isfile(b(".ninja_log"))
        built = _gg_built(bld)
        @test !isempty(built) && all(f -> occursin("gg_tool", f), built)
        @test !any(isfile, vcat(tooluser.artifacts, base.artifacts, gg.artifacts))

        # again: the tool is up to date and is not built again; the step runs again
        stamp = mtime(only(exe("gg_tool")))
        r2 = GGL.run_generators(g; use_llvm_env = false)
        @test mtime(only(exe("gg_tool"))) == stamp
        @test occursin("no work to do", r2.project_output)
        @test length(r2.ran) == 1
        @test _gg_built(bld) == built
    end

    @testset "an OBJECT library's objects as a consumer's sources request nothing" begin
        # The graph from cmake's own File API reply, not built by hand: gg_whole
        # lists gg_parts' object files (generated, spelled as CMake spells them).
        # Before the fix this refused with GeneratorNeedsCompile naming gg_parts.
        obld = _gg_posix(mktempdir()) * "/build"
        full = RepliBuild.CMakeGraph.cmake_graph(src; build_dir = obld, use_llvm_env = false)
        byname = Dict(t.name => t for t in full.targets)
        parts, whole = byname["gg_parts"], byname["gg_whole"]
        @test parts.kind == :object
        @test any(s -> s.generated && (endswith(s.path, ".o") || endswith(s.path, ".obj")), whole.sources)
        r = GGL.run_generators(BGL.TargetGraph(full.source_dir, full.build_dir,
                                               [parts, byname["gg_ver"], whole]);
                               use_llvm_env = false)
        @test isempty(r.plan.requested)
        @test isempty(r.ran)
        @test isempty(_gg_built(obld))      # nothing compiled

        # gg_whole links gg_ver, which has VERSION/SOVERSION: the link line
        # names libgg_ver.so.1.2.3 (ELF), the artifact libgg_ver.so. It is a
        # target of the graph, so it is not one of gg_whole's link libraries
        # (else the graph build would link a file only CMake's build writes).
        @test !any(l -> occursin("gg_ver", l) && !startswith(l, "-"), whole.link_libraries)
        @test byname["gg_ver"].id in whole.dependencies
    end

    @testset "rootcling's shape: the project's build makes the tool and the library a dictionary reads" begin
        dbld = _gg_posix(mktempdir()) * "/build"
        full = RepliBuild.CMakeGraph.cmake_graph(src; build_dir = dbld, use_llvm_env = false)
        d(p) = dbld * "/" * p
        # As graph mode asks: gg_db selected, and with it everything it depends
        # on, which is gg_da (it links it) and the tool (its command DEPENDS on
        # it), whose own generated header is therefore asked for too.
        g = RepliBuild.GraphMode.generator_graph(full, ["gg_db"])
        r = GGL.run_generators(g; use_llvm_env = false)
        # (gg_stamp is a custom target the dictionaries DEPEND on: its own name
        # is requested, and is no file)
        @test r.plan.requested == [d("dict/gg_dictcfg.h"), d("CMakeFiles/gg_stamp"), d("dict/da_dict.c"), d("dict/db_dict.c")]
        @test !ispath(d("CMakeFiles/gg_stamp")) && isfile(d("dict/stamp.txt"))
        @test sort([n.target for n in r.made]) == ["gg_da", "gg_dictgen"]
        @test all(n -> n.why === :input, r.made)       # DEPENDS names both
        # The header the tool is compiled against and gg_da's dictionary are run
        # by the project's build: the tool and libgg_da are built from them.
        # So is gg_stamp's command. The narrowed step is ordered after that
        # name, which no file stands for: the manifest declares it.
        @test [basename(first(s.outputs)) for s in r.plan.project] == ["gg_dictcfg.h", "gg_stamp", "da_dict.c"]
        @test occursin("build CMakeFiles/gg_stamp: phony", read(r.manifest, String))
        @test [basename(first(s.outputs)) for s in r.ran] == ["db_dict.c"]
        # 10 (the header the tool is compiled against) + 3; and 10 + 4 + 13 read from da.mod
        @test strip(read(d("dict/da_dict.c"), String)) == "int da_dict(void) { return 13; }"
        @test strip(read(d("dict/db_dict.c"), String)) == "int db_dict(void) { return 27; }"
        # the project's build made the tool and libgg_da, and no other library
        built = _gg_built(dbld)
        @test any(f -> occursin("gg_da", f), built) && any(f -> occursin("gg_dictgen", f), built)
        @test all(f -> occursin("gg_da", f) || occursin("gg_dictgen", f), built)
        @test !any(f -> occursin("gg_db", f), built)

        # again: what the project's build keeps is not rewritten (its ninja finds
        # it up to date), and the one narrowed step runs again
        stamps = (mtime(d("dict/da_dict.c")), mtime(only(filter(f -> occursin(r"libgg_da\.(so|dll)$", f), built) .|> d)))
        r2 = GGL.run_generators(g; use_llvm_env = false)
        @test (mtime(d("dict/da_dict.c")), mtime(only(filter(f -> occursin(r"libgg_da\.(so|dll)$", f), built) .|> d))) == stamps
        # the custom target's own command runs every time (its "output" never
        # appears), and nothing is compiled or linked for it
        @test !occursin("Building", r2.project_output) && !occursin("Linking", r2.project_output)
        @test !occursin("Generating", r2.project_output)
        @test [basename(first(s.outputs)) for s in r2.ran] == ["db_dict.c"]
        @test _gg_built(dbld) == built
    end

    @testset "a tool that does not compile: the project's build failed, and no step ran" begin
        xbld = _gg_posix(mktempdir()) * "/build"
        full = RepliBuild.CMakeGraph.cmake_graph(src; build_dir = xbld, use_llvm_env = false,
                                                 options = ["-DGG_BREAK_TOOL=ON"])
        g = RepliBuild.GraphMode.generator_graph(full, ["gg_da"])
        e = try
            GGL.run_generators(g; use_llvm_env = false)
            nothing
        catch err
            err
        end
        @test e isa GGL.GeneratorNeedFailed
        if e isa GGL.GeneratorNeedFailed
            @test [n.target for n in e.needs] == ["gg_dictgen"]
            msg = sprint(showerror, e)
            @test occursin("broken on purpose", msg) && occursin("No generator step ran", msg)
        end
        @test !isfile(xbld * "/dict/da_dict.c")
        @test !isdir(xbld * "/CMakeFiles/replibuild_generators")
    end
end

@testset "Graph generators (live): a [graph] project whose dictionaries come from its own tool" begin
    work = _gg_posix(mktempdir())
    proj = work * "/gg"
    cp(joinpath(@__DIR__, "graph_generators_test"), proj)
    toml = proj * "/replibuild.toml"
    write(toml, """
        [project]
        name = "gg_fixture"
        root = "."

        [graph]
        source = "."
        targets = ["gg_db"]
        build_type = "Release"
        """)
    withenv("REPLIBUILD_HOME" => work * "/home", "REPLIBUILD_JULIA_ENV" => "none") do
        log = work * "/build.log"
        out = open(log, "w") do io
            redirect_stdout(io) do
                RepliBuild.build(toml)
            end
        end
        text = read(log, String)
        @test occursin("built by the project's own build system first: ", text)
        @test occursin("gg_dictgen", text) && occursin("gg_da", text)
        @test occursin("generators: 1 step(s) ran", text)
        libs = TOML.parsefile(out * "/graph.toml")["libraries"]
        @test [l["name"] for l in libs] == ["gg_da", "gg_db"]
        RepliBuild.wrap(toml)
        code = """
            include($(repr(out * "/GgFixture.jl")))
            M = GgFixture
            println("PROBE da: ", M.GgDa.gg_da() == 13 ? "PASS" : "FAIL \$(M.GgDa.gg_da())")
            println("PROBE db: ", M.GgDb.gg_db() == 40 ? "PASS" : "FAIL \$(M.GgDb.gg_db())")
            println("PROBE_DONE")
            """
        r = run_isolated(`-e $code`; timeout = 600)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        @test get(v, "da", "no PROBE line") == "PASS"      # 10 + 3, from the dictionary the tool wrote
        @test get(v, "db", "no PROBE line") == "PASS"      # (10 + 4 + 13) + 13
    end
end
end # ninja
end # requires
