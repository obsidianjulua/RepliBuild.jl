#!/usr/bin/env julia
# test/test_graph_generators.jl — which build steps `GraphGenerators` asks for
# to make a graph's generated sources exist, in what order, and when it refuses.
#
# Needs no toolchain: graphs are built by hand, and ninja's graph comes from a
# fake that answers `-t targets`, `-t query` and `-t commands -s` with ninja's
# semantics. The edges mirror what cmake 4.4's Ninja generator writes; the
# parsers are fed text ninja 1.13 printed. test_graph_generators_live.jl runs
# the real thing.

using Test
using RepliBuild

const BG = RepliBuild.BuildGraph
const GG = RepliBuild.GraphGenerators

const ROOT = Sys.iswindows() ? "C:/rbgg" : "/rbgg"
const SRC = ROOT * "/src"
const BLD = ROOT * "/build"
bp(p) = BLD * "/" * p
sp(p) = SRC * "/" * p

# One build edge: the nodes it writes (ninja's spellings), the edge, its command.
struct FakeNinja <: GG.NinjaSource
    edges::Vector{Tuple{Vector{String},GG.NinjaEdge,String}}
end

_edge_index(f::FakeNinja, n) = findfirst(e -> n in e[1], f.edges)
GG.ninja_outputs(f::FakeNinja) = [o => e.rule for (outs, e, _) in f.edges for o in outs]
function GG.ninja_query(f::FakeNinja, nodes::Vector{String})
    out = Dict{String,Union{Nothing,GG.NinjaEdge}}()
    for n in nodes
        i = _edge_index(f, n)
        out[n] = i === nothing ? nothing : f.edges[i][2]
    end
    return out
end
# `-t commands -s`: each distinct non-phony edge once, in first-named order.
function GG.ninja_commands(f::FakeNinja, nodes::Vector{String})
    seen = Set{Int}()
    out = String[]
    for n in nodes
        i = _edge_index(f, n)
        (i === nothing || i in seen) && continue
        push!(seen, i)
        f.edges[i][2].rule == "phony" || push!(out, f.edges[i][3])
    end
    return out
end

E(rule; ex = String[], im = String[], oo = String[]) = GG.NinjaEdge(rule, ex, im, oo)
custom(outs, cmd; kw...) = (outs, E("CUSTOM_COMMAND"; kw...), cmd)
compile(out, target) = ([out], E("C_COMPILER__$(target)_unscanned_"; ex = [sp("x.c")]), "cc -c")
link(outs, kind, target) = (outs, E("C_$(kind)_LINKER__$(target)_"; ex = ["CMakeFiles/$target.dir/x.c.obj"]), "ld")

grp() = BG.CompileGroup("C", String[], String[], BG.IncludeDir[])
src(p; gen = false, group = 1) = BG.GraphSource(p, group, gen)
tgt(name, kind; sources = BG.GraphSource[], deps = String[], artifacts = String[]) =
    BG.GraphTarget(name, name, kind, sources, [grp()], deps, String[], artifacts)
graph(ts...) = BG.TargetGraph(SRC, BLD, collect(ts))

outs_of(plan) = [[basename(o) for o in s.outputs] for s in plan.steps]

# libbase, and a library `gg` that links it and lists two files one custom
# command writes. cmake gives the command an order-only input on libbase's
# artifact, and writes each output under a second, absolute spelling.
const BASE = tgt("base", :shared; sources = [src(sp("base.c"))],
                 artifacts = [bp("libbase.dll"), bp("libbase.dll.a")])
gg_target(extra = BG.GraphSource[]) =
    tgt("gg", :shared; deps = ["base"], artifacts = [bp("libgg.dll")],
        sources = vcat([src(sp("main.c")), src(bp("gen.c"); gen = true),
                        src(bp("gen.h"); gen = true, group = 0)], extra))
const COPY_CMD = "cmake -E copy $(sp("gen.h.in")) $(bp("gen.h")) && cmake -E copy $(sp("gen.c.in")) $(bp("gen.c"))"
base_edges() = [compile("CMakeFiles/base.dir/base.c.obj", "base"),
                link(["libbase.dll", "libbase.dll.a"], "SHARED_LIBRARY", "base"),
                (["cmake_object_order_depends_target_base"], E("phony"; oo = ["."]), "")]
gen_edge() = custom(["gen.h", "gen.c", bp("gen.h"), bp("gen.c")], COPY_CMD;
                    ex = [sp("gen.h.in"), sp("gen.c.in")], oo = ["libbase.dll"])

@testset "GraphGenerators" begin

    @testset "requested: generated sources, targets in dependency order, then listing order" begin
        a = tgt("a", :static; sources = [src(bp("a2.h"); gen = true, group = 0), src(sp("a.c")),
                                         src(bp("a1.c"); gen = true)])
        b = tgt("b", :shared; deps = ["a"],
                sources = [src(bp("b.c"); gen = true), src(bp("a1.c"); gen = true)])
        # listed b first: the order follows the graph, not the list
        @test GG.requested_sources(graph(b, a)) == [bp("a2.h"), bp("a1.c"), bp("b.c")]
        @test GG.requested_sources(graph(BASE)) == String[]
    end

    @testset "requested: an OBJECT target's objects, listed as a consumer's sources, are not" begin
        # add_library(whole SHARED whole.c $<TARGET_OBJECTS:parts>): CMake lists
        # parts' object files as generated sources of whole. A compile writes
        # them (GraphBuild folds parts into whole), so no generator step is
        # asked for them; whole's real generated header still is. The artifact
        # is spelled with CMake's `/./` and the source without it.
        parts = tgt("parts", :object; sources = [src(sp("parts.c"))],
                    artifacts = [bp("CMakeFiles/parts.dir/./parts.c.o")])
        whole = tgt("whole", :shared; deps = ["parts"], artifacts = [bp("libwhole.so")],
                    sources = [src(sp("whole.c")),
                               src(bp("CMakeFiles/parts.dir/parts.c.o"); gen = true, group = 0),
                               src(bp("whole_gen.h"); gen = true, group = 0)])
        @test GG.requested_sources(graph(whole, parts)) == [bp("whole_gen.h")]
        # Only an :object target's artifact is exempt: the same path listed with
        # no object target owning it is still a request.
        lone = tgt("lone", :shared; sources = [src(bp("CMakeFiles/parts.dir/parts.c.o"); gen = true, group = 0)])
        @test GG.requested_sources(graph(lone)) == [bp("CMakeFiles/parts.dir/parts.c.o")]
    end

    @testset "a library's artifact the command does not name is ordering, and dropped" begin
        ninja = FakeNinja(vcat(base_edges(), [gen_edge()]))
        plan = GG.plan_generators(graph(BASE, gg_target()), ninja)
        @test plan.requested == [bp("gen.c"), bp("gen.h")]
        @test isempty(plan.needs) && isempty(plan.unwritten) && isempty(plan.existing)
        @test plan.dropped == ["base"]
        # one step writes both
        @test length(plan.steps) == 1
        s = only(plan.steps)
        @test sort(s.outputs) == [bp("gen.c"), bp("gen.h")]
        @test s.command == COPY_CMD
        @test s.inputs == [sp("gen.h.in"), sp("gen.c.in")]
        @test isempty(s.after)

        m = GG.generator_manifest(plan)
        @test !occursin("libbase", m)
        @test occursin("builddir = CMakeFiles/replibuild_generators", m)
        line = only(filter(l -> startswith(l, "build "), split(m, '\n')))
        # one spelling per file: relative inside the build tree, escaped outside it
        esc(p) = replace(p, ':' => "\$:")
        @test line == "build gen.c gen.h: step $(esc(sp("gen.h.in"))) $(esc(sp("gen.c.in")))" ||
              line == "build gen.h gen.c: step $(esc(sp("gen.h.in"))) $(esc(sp("gen.c.in")))"
        @test occursin("  cmd = " * COPY_CMD, m)
    end

    @testset "chained steps run in dependency order, whatever order they are listed in" begin
        # table.h's step reads gen.h, which it names by cmake's absolute spelling
        table = custom(["table.h", bp("table.h")], "awk -f t.awk gen.h > table.h";
                       ex = [bp("gen.h"), sp("t.awk")], oo = ["libbase.dll"])
        ninja = FakeNinja(vcat(base_edges(), [table, gen_edge()]))
        # table.h listed before the files whose step it needs
        gg = tgt("gg", :shared; deps = ["base"],
                 sources = [src(bp("table.h"); gen = true, group = 0), src(sp("main.c")),
                            src(bp("gen.c"); gen = true), src(bp("gen.h"); gen = true, group = 0)])
        plan = GG.plan_generators(graph(BASE, gg), ninja)
        @test plan.requested == [bp("table.h"), bp("gen.c"), bp("gen.h")]
        @test length(plan.steps) == 2
        @test sort(outs_of(plan)[1]) == ["gen.c", "gen.h"]
        @test outs_of(plan)[2] == ["table.h"]
        @test bp("gen.h") in plan.steps[2].inputs
        # both spellings of gen.h are one node of the narrowed manifest
        m = GG.generator_manifest(plan)
        @test occursin("build table.h: step gen.h ", m)
        blines = filter(startswith("build "), split(m, '\n'))
        @test length(blines) == 2
        @test !any(l -> occursin(replace(bp("gen.h"), ':' => "\$:"), l), blines)
    end

    @testset "an executable the command runs is a need the project's own build makes" begin
        tool = tgt("tool", :executable; sources = [src(sp("tool.c"))], artifacts = [bp("tool.exe")])
        gt = tgt("gt", :shared; deps = ["tool"], artifacts = [bp("libgt.dll")],
                 sources = [src(sp("gt.c")), src(bp("tool_out.h"); gen = true, group = 0)])
        ninja = FakeNinja([compile("CMakeFiles/tool.dir/tool.c.obj", "tool"),
                           link(["tool.exe"], "EXECUTABLE", "tool"),
                           custom(["tool_out.h"], "$(bp("tool.exe")) $(bp("tool_out.h"))";
                                  oo = ["tool.exe"])])
        plan = GG.plan_generators(graph(tool, gt), ninja)
        n = only(plan.needs)
        @test (n.target, n.artifact, n.why, n.needed_by) == ("tool", bp("tool.exe"), :tool, [bp("tool_out.h")])
        # ninja's own spelling of the artifact is what the project's build is asked for
        @test n.node == "tool.exe"
        @test GG.project_needs(plan) == plan.needs
        @test isempty(GG.refused_needs(plan))
        @test isempty(plan.dropped)
        # nothing the tool is built from is a generated source: no step is the project's
        @test isempty(plan.project)
        @test GG.narrowed_steps(plan) == plan.steps
        # the narrowed manifest orders the step after its tool, which has no edge
        # there: missing, ninja says so instead of running the step without it
        m = GG.generator_manifest(plan)
        @test only(filter(startswith("build "), split(m, '\n'))) == "build tool_out.h: step || tool.exe"
        @test only(plan.steps).after == [bp("tool.exe")]

        # With no artifacts to go by, cmake's rule name says executable, and the
        # target is named from it.
        bare = tgt("tool", :executable; sources = [src(sp("tool.c"))])
        n2 = only(GG.plan_generators(graph(bare, gt), ninja).needs)
        @test (n2.target, n2.why) == ("tool", :tool)

        # the four-argument form stands for an artifact spelled as it is
        @test GG.NeededTarget("t", bp("t.exe"), :tool, String[]).node == bp("t.exe")
    end

    @testset "a library is a need when declared as an input or named by the command" begin
        # DEPENDS on the library file: an explicit input written by a link
        declared = custom(["gen.h", "gen.c"], COPY_CMD; ex = [sp("gen.h.in"), "libbase.dll.a"])
        plan = GG.plan_generators(graph(BASE, gg_target()), FakeNinja(vcat(base_edges(), [declared])))
        n = only(plan.needs)
        @test (n.target, n.artifact, n.why, n.node) == ("base", bp("libbase.dll.a"), :input, "libbase.dll.a")
        @test n.needed_by == [bp("gen.c"), bp("gen.h")]
        @test GG.project_needs(plan) == plan.needs
        # a declared input stays an input of the step
        @test bp("libbase.dll.a") in only(plan.steps).inputs
        line = only(filter(startswith("build "), split(GG.generator_manifest(plan), '\n')))
        @test endswith(line, " libbase.dll.a")

        # the command loads the library by path (say, a stub generator)
        cmd = Sys.iswindows() ? "python stubgen.py " * replace(bp("libbase.dll"), '/' => '\\') :
                                "python stubgen.py " * bp("libbase.dll")
        named = custom(["gen.h", "gen.c"], cmd; ex = [sp("stubgen.py")], oo = ["libbase.dll"])
        plan = GG.plan_generators(graph(BASE, gg_target()), FakeNinja(vcat(base_edges(), [named])))
        n = only(plan.needs)
        @test (n.target, n.why) == ("base", :named)
        @test isempty(plan.dropped)
        @test only(plan.steps).after == [bp("libbase.dll")]
        @test occursin(" || libbase.dll", GG.generator_manifest(plan))
    end

    @testset "a requested file a compile writes is the refusal" begin
        g = graph(BASE, tgt("odd", :static; deps = ["base"],
                            sources = [src(bp("CMakeFiles/base.dir/base.c.obj"); gen = true, group = 0)]))
        plan = GG.plan_generators(g, FakeNinja(base_edges()))
        n = only(plan.needs)
        @test (n.target, n.why, n.needed_by) == ("base", :requested, [bp("CMakeFiles/base.dir/base.c.obj")])
        @test GG.refused_needs(plan) == plan.needs
        @test isempty(GG.project_needs(plan))
        msg = sprint(showerror, GG.GeneratorNeedsCompile(BLD, plan.needs))
        @test occursin("target 'base'", msg) && occursin("Nothing ran", msg)
        @test occursin("lists it as a generated source", msg)
    end

    @testset "a requested object the project's build makes on the way to a tool is that build's" begin
        # ROOT's shape: rootcling (gen) links libCling (rt), and libCling takes
        # $<TARGET_OBJECTS:clangCppInterOp> of a STATIC library (ip), which CMake
        # lists as rt's generated sources. A dictionary step of `lib` runs gen.
        # rt is in lib's dependency closure, so its objects are requested; the
        # project's own build compiles them while it makes gen.
        ip = tgt("ip", :static; sources = [src(sp("ip.c"))], artifacts = [bp("libip.a")])
        rt = tgt("rt", :shared; deps = ["ip"], artifacts = [bp("librt.so")],
                 sources = [src(sp("rt.c")), src(bp("CMakeFiles/ip.dir/ip.c.o"); gen = true, group = 0)])
        gen = tgt("gen", :executable; deps = ["ip", "rt"], sources = [src(sp("gen.c"))], artifacts = [bp("gen")])
        lib = tgt("lib", :shared; deps = ["gen", "ip", "rt"], artifacts = [bp("liblib.so")],
                  sources = [src(sp("lib.c")), src(bp("dict.c"); gen = true)])
        edges = [compile("CMakeFiles/ip.dir/ip.c.o", "ip"),
                 link(["libip.a"], "STATIC_LIBRARY", "ip"),
                 compile("CMakeFiles/rt.dir/rt.c.o", "rt"),
                 (["librt.so"], E("C_SHARED_LIBRARY_LINKER__rt_";
                                  ex = ["CMakeFiles/rt.dir/rt.c.o", "CMakeFiles/ip.dir/ip.c.o"]), "ld"),
                 compile("CMakeFiles/gen.dir/gen.c.o", "gen"),
                 (["gen"], E("C_EXECUTABLE_LINKER__gen_"; ex = ["CMakeFiles/gen.dir/gen.c.o", "librt.so"]), "ld"),
                 custom(["dict.c"], "$(bp("gen")) $(bp("dict.c"))"; oo = ["gen"])]
        plan = GG.plan_generators(graph(ip, rt, gen, lib), FakeNinja(edges))
        @test plan.requested == [bp("CMakeFiles/ip.dir/ip.c.o"), bp("dict.c")]
        @test isempty(GG.refused_needs(plan))
        n = only(plan.needs)
        @test (n.target, n.artifact, n.why) == ("gen", bp("gen"), :tool)
        @test outs_of(plan) == [["dict.c"]]

        # An object nothing the steps need is built from: the refusal stands.
        iq = tgt("iq", :static; sources = [src(sp("iq.c"))], artifacts = [bp("libiq.a")])
        alone = tgt("alone", :shared; deps = ["iq"], artifacts = [bp("libalone.so")],
                    sources = [src(sp("alone.c")), src(bp("CMakeFiles/iq.dir/iq.c.o"); gen = true, group = 0)])
        more = vcat(edges, [compile("CMakeFiles/iq.dir/iq.c.o", "iq"), link(["libiq.a"], "STATIC_LIBRARY", "iq")])
        p2 = GG.plan_generators(graph(ip, rt, gen, lib, iq, alone), FakeNinja(more))
        @test [(r.target, r.why) for r in GG.refused_needs(p2)] == [("iq", :requested)]
        @test [(r.target, r.why) for r in GG.project_needs(p2)] == [("gen", :tool)]
    end

    @testset "a step the project's build runs on the way is that build's, not the narrowed manifest's" begin
        # The tool is compiled against cfg.h, which a custom command writes and
        # the library lists as a generated source too. Building the tool runs
        # that step under the project's own ninja.
        tool = tgt("tool", :executable; sources = [src(sp("tool.c"))], artifacts = [bp("tool.exe")])
        gt = tgt("gt", :shared; deps = ["tool"], artifacts = [bp("libgt.dll")],
                 sources = [src(sp("gt.c")), src(bp("cfg.h"); gen = true, group = 0),
                            src(bp("tool_out.h"); gen = true, group = 0)])
        cfg = custom(["cfg.h"], "cmake -E copy $(sp("cfg.h.in")) $(bp("cfg.h"))"; ex = [sp("cfg.h.in")])
        ninja = FakeNinja([cfg,
                           (["CMakeFiles/tool.dir/tool.c.obj"],
                            E("C_COMPILER__tool_unscanned_"; ex = [sp("tool.c")], oo = ["cfg.h"]), "cc -c"),
                           link(["tool.exe"], "EXECUTABLE", "tool"),
                           custom(["tool_out.h"], "$(bp("tool.exe")) $(bp("tool_out.h"))"; oo = ["tool.exe"])])
        # link()'s helper names x.c.obj; give the tool's link its real object
        ninja.edges[3] = (["tool.exe"], E("C_EXECUTABLE_LINKER__tool_"; ex = ["CMakeFiles/tool.dir/tool.c.obj"]), "ld")
        plan = GG.plan_generators(graph(tool, gt), ninja)
        @test [basename(only(s.outputs)) for s in plan.steps] == ["cfg.h", "tool_out.h"]
        @test only(GG.project_needs(plan)).target == "tool"
        # reached through an ORDER-ONLY input of the tool's compile: ninja builds those too
        @test [basename(only(s.outputs)) for s in plan.project] == ["cfg.h"]
        @test [basename(only(s.outputs)) for s in GG.narrowed_steps(plan)] == ["tool_out.h"]
        m = GG.generator_manifest(plan)
        @test !occursin("build cfg.h", m)
        @test only(filter(startswith("build "), split(m, '\n'))) == "build tool_out.h: step || tool.exe"
    end

    @testset "rootcling's shape: a dictionary reads another library and what its dictionary wrote" begin
        # liba's dictionary and a side file (a.mod) come from the tool. libb's
        # dictionary comes from the tool too, and its command DEPENDS on a.mod
        # and on liba itself. The project's build makes the tool and liba, and
        # so runs liba's dictionary step itself; libb's is the narrowed one.
        tool = tgt("tool", :executable; sources = [src(sp("tool.c"))], artifacts = [bp("tool.exe")])
        a = tgt("a", :shared; deps = ["tool"], artifacts = [bp("liba.dll")],
                sources = [src(sp("a.c")), src(bp("dict_a.c"); gen = true)])
        b = tgt("b", :shared; deps = ["a", "tool"], artifacts = [bp("libb.dll")],
                sources = [src(sp("b.c")), src(bp("dict_b.c"); gen = true)])
        ninja = FakeNinja([
            compile("CMakeFiles/tool.dir/tool.c.obj", "tool"),
            (["tool.exe"], E("C_EXECUTABLE_LINKER__tool_"; ex = ["CMakeFiles/tool.dir/tool.c.obj"]), "ld"),
            custom(["dict_a.c", "a.mod"], "$(bp("tool.exe")) -o dict_a.c -m a.mod";
                   ex = [sp("a.h")], oo = ["tool.exe"]),
            (["CMakeFiles/a.dir/a.c.obj"], E("C_COMPILER__a_unscanned_"; ex = [sp("a.c")]), "cc -c"),
            (["CMakeFiles/a.dir/dict_a.c.obj"], E("C_COMPILER__a_unscanned_"; ex = ["dict_a.c"]), "cc -c"),
            (["liba.dll"], E("C_SHARED_LIBRARY_LINKER__a_";
                             ex = ["CMakeFiles/a.dir/a.c.obj", "CMakeFiles/a.dir/dict_a.c.obj"]), "ld"),
            custom(["dict_b.c"], "$(bp("tool.exe")) -o dict_b.c -r a.mod";
                   ex = [sp("b.h"), "a.mod", "liba.dll"], oo = ["tool.exe", "liba.dll"]),
        ])
        plan = GG.plan_generators(graph(tool, a, b), ninja)
        @test plan.requested == [bp("dict_a.c"), bp("dict_b.c")]
        needs = GG.project_needs(plan)
        @test [(n.target, n.why, n.node) for n in needs] == [("a", :input, "liba.dll"), ("tool", :tool, "tool.exe")]
        @test isempty(GG.refused_needs(plan))
        @test [sort(basename.(s.outputs)) for s in plan.project] == [["a.mod", "dict_a.c"]]
        nb = only(GG.narrowed_steps(plan))
        @test basename.(nb.outputs) == ["dict_b.c"]
        @test bp("a.mod") in nb.inputs && bp("liba.dll") in nb.inputs
        @test nb.after == [bp("tool.exe")]
        @test only(filter(startswith("build "), split(GG.generator_manifest(plan), '\n'))) ==
              "build dict_b.c: step $(replace(sp("b.h"), ':' => "\$:")) a.mod liba.dll || tool.exe"

        # cmake writes a tool the command DEPENDS on twice: declared, and order-only
        # like every tool. One need, and the declaration is what it is called.
        both = FakeNinja(copy(ninja.edges))
        both.edges[3] = custom(["dict_a.c", "a.mod"], "$(bp("tool.exe")) -o dict_a.c -m a.mod";
                               ex = ["tool.exe", sp("a.h")], oo = ["tool.exe"])
        pb = GG.plan_generators(graph(tool, a, b), both)
        @test [(n.target, n.why) for n in GG.project_needs(pb)] == [("a", :input), ("tool", :input)]
        sa = only(filter(s -> bp("dict_a.c") in s.outputs, pb.steps))
        @test bp("tool.exe") in sa.inputs && !(bp("tool.exe") in sa.after)

        # Selecting liba alone: only its own dictionary, only the tool, nothing the project's.
        alone = GG.plan_generators(graph(tool, a, tgt("b", :shared; deps = ["a", "tool"],
                                                      artifacts = [bp("libb.dll")], sources = [src(sp("b.c"))])), ninja)
        @test [(n.target, n.why) for n in GG.project_needs(alone)] == [("tool", :tool)]
        @test isempty(alone.project)
        # (a step's outputs are the files the walk reached: nothing asks for a.mod here)
        @test [basename.(s.outputs) for s in GG.narrowed_steps(alone)] == [["dict_a.c"]]
    end

    @testset "a generated file no step writes: present is configure-time, absent is an error" begin
        dir = mktempdir()
        present = replace(joinpath(dir, "config.h"), '\\' => '/')
        write(present, "#define X 1\n")
        absent = replace(joinpath(dir, "never.h"), '\\' => '/')
        t = tgt("t", :static; sources = [src(present; gen = true, group = 0),
                                         src(absent; gen = true, group = 0)])
        # cmake's "may be missing" marker is a phony edge with no inputs
        plan = GG.plan_generators(graph(t), FakeNinja([([absent], E("phony"), "")]))
        @test plan.existing == [present]
        @test plan.unwritten == [absent]
        @test isempty(plan.steps)
        msg = sprint(showerror, GG.GeneratedSourceUnwritten(BLD, plan.unwritten))
        @test occursin("never.h", msg)
    end

    @testset "a custom target's own name is no file: walked, never expected to exist" begin
        # add_custom_target(hdrs DEPENDS gen.h): CMake lists CMakeFiles/hdrs and
        # CMakeFiles/hdrs.rule among its sources, marked generated; ninja has
        # the name as a phony over what the target depends on. LLVM's
        # clang-tablegen-targets is a phony with ORDER-ONLY inputs alone.
        hdrs = tgt("hdrs", :utility;
                   sources = [src(bp("CMakeFiles/hdrs"); gen = true, group = 0),
                              src(bp("CMakeFiles/hdrs.rule"); gen = true, group = 0),
                              src(bp("gen.h.rule"); gen = true, group = 0)])
        tabs = tgt("tabs", :utility; deps = ["hdrs"],
                   sources = [src(bp("sub/CMakeFiles/tabs"); gen = true, group = 0),
                              src(bp("sub/CMakeFiles/tabs.rule"); gen = true, group = 0)])
        ninja = FakeNinja([custom(["gen.h"], "cmake -E copy $(sp("gen.h.in")) $(bp("gen.h"))"; ex = [sp("gen.h.in")]),
                           (["CMakeFiles/hdrs"], E("phony"; ex = ["gen.h"]), ""),
                           (["sub/CMakeFiles/tabs"], E("phony"; oo = ["CMakeFiles/hdrs"]), "")])
        g = graph(hdrs, tabs)
        @test GG.symbolic_sources(g) == Set([bp("CMakeFiles/hdrs"), bp("sub/CMakeFiles/tabs")] .|> (Sys.iswindows() ? lowercase : identity))
        plan = GG.plan_generators(g, ninja)
        @test plan.requested == [bp("CMakeFiles/hdrs"), bp("gen.h"), bp("sub/CMakeFiles/tabs")]
        @test isempty(plan.unwritten) && isempty(plan.existing) && isempty(plan.needs)
        @test [basename(only(s.outputs)) for s in plan.steps] == ["gen.h"]
        # the same name in a library's sources is a file like any other
        lib = tgt("tabs", :shared; sources = [src(bp("sub/CMakeFiles/tabs"); gen = true, group = 0)])
        @test isempty(GG.symbolic_sources(graph(lib)))
        @test GG.plan_generators(graph(lib), ninja).unwritten == [bp("sub/CMakeFiles/tabs")]
    end

    @testset "a name the project's build ran and wrote no file for is declared, not looked for" begin
        # add_custom_target(stamp COMMAND …): ninja's edge "writes" CMakeFiles/stamp
        # and no file appears. A dictionary step DEPENDS on it (ROOT's gitinfotxt).
        # The tool is built from it too, so the project's build runs it.
        tool = tgt("tool", :executable; sources = [src(sp("tool.c"))], artifacts = [bp("tool.exe")])
        stamp = tgt("stamp", :utility; sources = [src(bp("CMakeFiles/stamp"); gen = true, group = 0)])
        lib = tgt("lib", :shared; deps = ["tool", "stamp"], artifacts = [bp("liblib.dll")],
                  sources = [src(sp("lib.c")), src(bp("dict.c"); gen = true)])
        ninja = FakeNinja([
            custom(["CMakeFiles/stamp"], "cmake -P $(sp("stamp.cmake"))"),
            (["CMakeFiles/tool.dir/tool.c.obj"],
             E("C_COMPILER__tool_unscanned_"; ex = [sp("tool.c")], oo = ["CMakeFiles/stamp"]), "cc -c"),
            (["tool.exe"], E("C_EXECUTABLE_LINKER__tool_"; ex = ["CMakeFiles/tool.dir/tool.c.obj"]), "ld"),
            custom(["dict.c"], "$(bp("tool.exe")) -o dict.c"; ex = [sp("lib.h"), "CMakeFiles/stamp"], oo = ["tool.exe"]),
        ])
        plan = GG.plan_generators(graph(tool, stamp, lib), ninja)
        @test [basename(only(s.outputs)) for s in plan.project] == ["stamp"]
        @test [basename(only(s.outputs)) for s in GG.narrowed_steps(plan)] == ["dict.c"]
        # with the name declared, the step that lists it has something to list
        m = GG.generator_manifest(plan; names = [bp("CMakeFiles/stamp")])
        blines = filter(startswith("build "), split(m, '\n'))
        @test blines[1] == "build CMakeFiles/stamp: phony"
        @test occursin("CMakeFiles/stamp", blines[2]) && startswith(blines[2], "build dict.c: step ")
        # a name no step here lists, or one a step here writes, is not declared
        @test !occursin(": phony", GG.generator_manifest(plan; names = [bp("CMakeFiles/other"), bp("dict.c")]))
        @test !occursin(": phony", GG.generator_manifest(plan))
    end

    @testset "steps are told apart by their commands, not their inputs" begin
        # Two commands of one target with no DEPENDS read the same inputs (only
        # the target's order-only ones). One of them writes two files.
        a = custom(["a.h", "a2.h"], "gen a"; oo = ["libbase.dll"])
        b = custom(["b.h"], "gen b"; oo = ["libbase.dll"])
        t = tgt("t", :shared; deps = ["base"],
                sources = [src(bp(f); gen = true, group = 0) for f in ("a.h", "b.h", "a2.h")])
        plan = GG.plan_generators(graph(BASE, t), FakeNinja(vcat(base_edges(), [a, b])))
        @test [s.command for s in plan.steps] == ["gen a", "gen b"]
        @test outs_of(plan) == [["a.h", "a2.h"], ["b.h"]]
    end

    @testset "phony edges pass needs and ordering through" begin
        # gen.h's step DEPENDS on a utility target (a phony over its custom
        # command) and is ordered after another target's generated header
        # through cmake's object-order phony.
        util = custom(["CMakeFiles/util.util"], "gen util"; oo = ["libbase.dll"])
        other = custom(["other.h"], "gen other")
        edges = vcat(base_edges(),
                     [util, (["util"], E("phony"; ex = ["CMakeFiles/util.util"]), ""),
                      (["cmake_object_order_depends_target_o"], E("phony"; oo = ["other.h"]), ""),
                      other,
                      custom(["gen.h"], "gen h"; ex = ["util"],
                             oo = ["cmake_object_order_depends_target_o", "libbase.dll"])])
        o = tgt("o", :static; sources = [src(bp("other.h"); gen = true, group = 0)])
        t = tgt("t", :shared; deps = ["base", "o"], sources = [src(bp("gen.h"); gen = true, group = 0)])
        plan = GG.plan_generators(graph(BASE, o, t), FakeNinja(edges))
        @test [s.command for s in plan.steps] == ["gen other", "gen util", "gen h"]
        h = plan.steps[end]
        @test h.inputs == [bp("CMakeFiles/util.util")]
        @test h.after == [bp("other.h")]
        @test plan.dropped == ["base"]
        m = GG.generator_manifest(plan)
        @test occursin("build gen.h: step CMakeFiles/util.util || other.h", m)
    end

    @testset "a step that only one walk reaches as ordering is not run for it" begin
        # o's generated header is not requested, so the step that writes it is
        # ordering for gen.h's, not a step.
        edges = [custom(["other.h"], "gen other"),
                 (["cmake_object_order_depends_target_o"], E("phony"; oo = ["other.h"]), ""),
                 custom(["gen.h"], "gen h"; oo = ["cmake_object_order_depends_target_o"])]
        t = tgt("t", :shared; sources = [src(bp("gen.h"); gen = true, group = 0)])
        plan = GG.plan_generators(graph(t), FakeNinja(edges))
        @test [s.command for s in plan.steps] == ["gen h"]
        @test isempty(only(plan.steps).after)
    end

    @testset "manifest escaping" begin
        plan = GG.GeneratorPlan(BLD, String[], String[], String[],
                                [GG.GeneratorStep([bp("out dir/x\$.h")], "echo \$HOME > x",
                                                  [ROOT * "/in put/a.txt"], String[])],
                                GG.NeededTarget[], String[])
        m = GG.generator_manifest(plan)
        @test occursin("build out\$ dir/x\$\$.h: step " *
                       replace(ROOT * "/in\$ put/a.txt", ':' => "\$:"), m)
        @test occursin("  cmd = echo \$\$HOME > x", m)
        bad = GG.GeneratorPlan(BLD, String[], String[], String[],
                               [GG.GeneratorStep([bp("a|b.h")], "x", String[], String[])],
                               GG.NeededTarget[], String[])
        @test_throws ErrorException GG.generator_manifest(bad)
    end

    @testset "parsers read what ninja 1.13 prints" begin
        # `ninja -t query gen.h tool_out.h source.c` on cmake 4.4's build.ninja,
        # with Windows' "\r\n" line ends
        q = join(["gen.h:", "  input: CUSTOM_COMMAND", "    C:/s/gen.h.in", "    | gen.dep",
                  "    || libbase.dll", "  validations:", "    check.stamp", "  outputs:",
                  "    cmake_object_order_depends_target_gg",
                  "tool_out.h:", "  input: CUSTOM_COMMAND", "    || tool.exe", "  outputs:",
                  "    cmake_object_order_depends_target_gt",
                  "C:/s/source.c:", "  outputs:", "    CMakeFiles/gg.dir/source.c.obj", ""], "\r\n")
        d = GG.parse_query(q)
        @test d["gen.h"] == E("CUSTOM_COMMAND"; ex = ["C:/s/gen.h.in"], im = ["gen.dep"],
                              oo = ["libbase.dll"])
        @test d["tool_out.h"] == E("CUSTOM_COMMAND"; oo = ["tool.exe"])
        @test haskey(d, "C:/s/source.c") && d["C:/s/source.c"] === nothing
        @test length(d) == 3

        t = GG.parse_targets("cmake_object_order_depends_target_base: phony\r\n" *
                             "libbase.dll: C_SHARED_LIBRARY_LINKER__base_\r\n" *
                             "C:/b/gen.h: CUSTOM_COMMAND\r\n")
        @test t == ["cmake_object_order_depends_target_base" => "phony",
                    "libbase.dll" => "C_SHARED_LIBRARY_LINKER__base_",
                    "C:/b/gen.h" => "CUSTOM_COMMAND"]

        dir = mktempdir()
        log = joinpath(dir, ".ninja_log")
        write(log, "# ninja log v7\n0\t85\t8150914242241405\tgen.h\t83873a4395fe8d92\n" *
                   "0\t85\t8150914242241405\tsub/gen.c\t83873a4395fe8d92\n")
        @test GG._logged(log, BLD) == Set(GG._key.([bp("gen.h"), bp("sub/gen.c")]))
        @test isempty(GG._logged(joinpath(dir, "absent"), BLD))
    end

    @testset "build trees it does not read" begin
        # nothing generated: nothing to run, and no build tree needed
        r = GG.run_generators(graph(BASE))
        @test isempty(r.plan.steps) && isempty(r.ran) && r.manifest == ""

        dir = mktempdir()
        @test_throws ErrorException GG.ninja_program(dir)
        write(joinpath(dir, "CMakeCache.txt"),
              "# comment\n//help\nCMAKE_GENERATOR:INTERNAL=Unix Makefiles\n" *
              "CMAKE_MAKE_PROGRAM:FILEPATH=/usr/bin/make\n")
        msg = try GG.ninja_program(dir); "" catch e; sprint(showerror, e) end
        @test occursin("'Unix Makefiles'", msg) && occursin("-G Ninja", msg)
        write(joinpath(dir, "CMakeCache.txt"),
              "CMAKE_GENERATOR:INTERNAL=Ninja\nCMAKE_MAKE_PROGRAM:FILEPATH=C:/tools/ninja.exe\n")
        @test_throws ErrorException GG.ninja_program(dir)      # no build.ninja yet
        write(joinpath(dir, "build.ninja"), "")
        @test GG.ninja_program(dir) == "C:/tools/ninja.exe"
    end
end
