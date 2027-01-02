#!/usr/bin/env julia
# test/test_graph_types_live.jl — the templates, header-only functions and
# header-only classes a graph recipe asks for, per library, in
# [graph.types.<target>]: compiled into that library's first link
# (GraphBuild.type_units), exported from it, described in its metadata and
# callable in its module.
#
# test/graph_types_test/ (copied to a temp dir; see its CMakeLists.txt): box,
# compiled with hidden visibility, so what its table asks for reaches the
# dynamic table only if the link exports it; crate, which links box and uses
# its Box<int>; cside, a C library; part, folded into crate. Checks: each
# library's metadata and dynamic table; crate imports box's type; every case
# is called in a child through the graph module; a changed entry relinks the
# library it is for and those that link it; the refusals that need a
# configured graph, and an entry that does not compile, name the table.
#
# Needs cmake, ninja, clang++, llvm-link and libJLCS. The planning half is
# test_graph_types.jl (unit suite).

using Test
using TOML
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const GTL_FIXTURE = joinpath(@__DIR__, "graph_types_test")

function gtl_said(f)
    mktemp() do path, io
        redirect_stdout(f, io)
        close(io)
        read(path, String)
    end
end

function gtl_toml(proj, tables; targets = ["crate"])
    toml = proj * "/replibuild.toml"
    write(toml, """
        [project]
        name = "gt_fixture"
        root = "."

        [graph]
        source = "."
        targets = $(repr(targets))
        # A class whose constructors nothing emits is defined in the debug
        # information only with this flag, which is clang's: CMake tries it
        # with the compiler it is given.
        options = ["-DCMAKE_CXX_COMPILER=clang++", "-DCMAKE_CXX_FLAGS=-fstandalone-debug"]

        """ * tables)
    return toml
end

gtl_box(instantiate = ["gt::twice<double>", "gt::label<int>", "gt::answer"]) = """
    [graph.types.box]
    template_headers = ["box.h"]
    templates = ["gt::Box<int>", "std::vector<double>"]
    instantiate = $(repr(instantiate))
    records = ["gt::Marker"]
    """
gtl_crate(instantiate = ["gt::crate_scale<double>"]) = """
    [graph.types.crate]
    template_headers = ["crate.h"]
    templates = ["std::vector<double>"]
    instantiate = $(repr(instantiate))
    """

if requires("Graph types (live)", :cmake, :clangxx, :llvm_link, :libJLCS)
if Sys.which("ninja") === nothing
    @testset "Graph types (live) (skipped — not found: ninja)" begin
        @test_skip false
    end
else
@testset "Graph types (live): [graph.types.<target>]" begin
    work = replace(mktempdir(), '\\' => '/')
    withenv("REPLIBUILD_HOME" => work * "/home", "REPLIBUILD_JULIA_ENV" => "none") do

    proj = work * "/gt"
    cp(GTL_FIXTURE, proj)
    toml = gtl_toml(proj, gtl_box() * gtl_crate())
    out = proj * "/julia"
    libfile(n) = out * "/$n/lib/lib$n.so"
    meta(n) = RepliBuild._read_json(out * "/$n/lib/compilation_metadata.json")
    dynamic(n) = something(RepliBuild.Compiler._runtime_defined_names(libfile(n)), Set{String}())
    described(n) = Set{String}(String(f["mangled"]) for f in meta(n)["functions"])

    log = gtl_said(() -> RepliBuild.build(toml))

    box_members = ["_ZNK2gt3BoxIiE3getEv", "_ZN2gt3BoxIiE3setEi", "_ZNK2gt3BoxIiE4setsEv"]
    twice = "_ZN2gt5twiceIdEET_S1_"
    answer = "_ZN2gt6answerEv"
    spare = "_ZN2gt5spareEi"
    scale = "_ZN2gt11crate_scaleIdEET_S1_"

    @testset "each library has what its table asks for" begin
        checked = 0
        for s in vcat(box_members, twice, answer)
            @test (s, s in dynamic("box"), s in described("box")) == (s, true, true)
            checked += 1
        end
        @test checked == 5
        @test any(s -> startswith(s, "_ZN2gt5labelIiE"), described("box"))
        @test !(spare in dynamic("box"))                     # not asked for
        @test scale in dynamic("crate") && scale in described("crate") && !(scale in dynamic("box"))
        m = meta("box")
        @test haskey(m["struct_definitions"], "Box<int>") && haskey(m["struct_definitions"], "Marker")
        @test any(f -> f["class"] == "Marker" && f["emitted"] == true, m["inline_constructors"]["forced"])
        @test haskey(m["stl_methods"], "std::vector<double>")
        # crate, whose debug information describes Box<int> too, leaves its
        # constructor to box.
        @test any(r -> r["class"] == "Box<int>" && r["library"] == "libbox.so",
                  get(meta("crate")["inline_constructors"], "linked", Any[]))
        units(n) = basename.(get(TOML.parsefile(out * "/$n/graph_target.toml"), "generated_units", String[]))
        @test units("box")[1:3] == ["replibuild_templates.cpp", "replibuild_records.cpp", "replibuild_instantiate.cpp"]
        @test "replibuild_ctors.cpp" in units("box")
        @test units("crate")[1:2] == ["replibuild_templates.cpp", "replibuild_instantiate.cpp"]
        @test isempty(units("cside"))
        @test occursin("3 function(s) [graph.types.box] instantiate names", log)
    end

    graph_file = RepliBuild.wrap(toml)

    @testset "one Julia type, and every case called from a child" begin
        crate = read(out * "/crate/lib/Crate.jl", String)
        @test occursin("const Box_int = Base.parentmodule(@__MODULE__).RBox.Box_int", crate)
        @test !occursin("struct Box_int", crate)
        r = run_isolated(`$(GTL_FIXTURE * "/probe.jl") $graph_file`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["class_template", "function_templates", "inline_function", "record", "second_library",
                 "one_type", "containers"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
    end

    @testset "a changed entry relinks its library and those that link it" begin
        libs = ("box", "crate", "cside")
        stamps() = Dict(n => (mtime(libfile(n)), mtime(out * "/$n/lib/compilation_metadata.json")) for n in libs)
        s0 = stamps()
        said = gtl_said(() -> RepliBuild.build(toml))
        @test stamps() == s0 && occursin("metadata: 3 cached", said)

        # crate's: crate alone. An entry box has too stays box's to call.
        gtl_toml(proj, gtl_box() * gtl_crate(["gt::crate_scale<double>", "gt::answer"]))
        said = gtl_said(() -> RepliBuild.build(toml))
        s1 = stamps()
        @test occursin("link: 1/3 libraries (2 cached)", said) && occursin("metadata: 1/3 extracted", said)
        @test s1["box"] == s0["box"] && s1["cside"] == s0["cside"] && s1["crate"] != s0["crate"]
        said = gtl_said(() -> RepliBuild.wrap(toml))
        @test occursin("[graph.types.crate] instantiate: 1 entry is not called by the wrapper, RBox, a library " *
                       "wrapped before this one, has the function too: call it there: `gt::answer`", said)

        # box's: box, and crate, which links it; not cside.
        gtl_toml(proj, gtl_box(["gt::twice<double>", "gt::label<int>", "gt::answer", "gt::spare"]) * gtl_crate())
        said = gtl_said(() -> RepliBuild.build(toml))
        s2 = stamps()
        @test occursin("link: 2/3 libraries (1 cached)", said)
        @test s2["box"] != s1["box"] && s2["cside"] == s0["cside"]
        @test spare in dynamic("box") && spare in described("box")

        # The tables gone, so is everything they made.
        gtl_toml(proj, "")
        gtl_said(() -> RepliBuild.build(toml))
        @test isempty(intersect(dynamic("box"), Set(vcat(box_members, twice, answer, spare))))
        @test !(scale in dynamic("crate")) && !haskey(meta("box")["struct_definitions"], "Marker")
        @test !haskey(TOML.parsefile(out * "/box/graph_target.toml"), "generated_units")
    end

    @testset "a C library's records" begin
        write(proj * "/cside/cside.h", "union cside_any { int i; double d[3]; };\n")
        gtl_toml(proj, "[graph.types.cside]\ntemplate_headers = [\"$proj/cside/cside.h\"]\n" *
                       "records = [\"union cside_any\"]\n"; targets = ["cside"])
        gtl_said(() -> RepliBuild.build(toml))
        @test meta("cside")["struct_definitions"]["cside_any"]["kind"] == "union"
        @test basename.(TOML.parsefile(out * "/cside/graph_target.toml")["generated_units"]) == ["replibuild_records.c"]
        gtl_said(() -> RepliBuild.wrap(toml))
        @test occursin("struct cside_any", read(out * "/cside/lib/Cside.jl", String))
    end

    @testset "refusals" begin
        rproj = work * "/refused"
        cp(GTL_FIXTURE, rproj)
        function refused(table; targets = ["crate"])
            t = gtl_toml(rproj, table; targets)
            err = ""
            gtl_said() do
                err = try RepliBuild.build(t); "" catch e; sprint(showerror, e) end
            end
            return err
        end
        one(name) = "[graph.types.$name]\ntemplate_headers = [\"box.h\"]\ninstantiate = [\"gt::answer\"]\n"
        # Before anything is generated or compiled.
        e = refused(one("bax"))
        @test occursin("[graph.types.bax] names no target of", e) &&
              occursin("The libraries this recipe builds: box, crate, cside.", e)
        @test occursin("[graph.types.cside] names cside, a C library", refused(one("cside")))
        @test occursin("[graph.types.part] names part, a static library folded into crate", refused(one("part")))
        @test occursin("[graph.types.lone] names lone, which this recipe does not build", refused(one("lone")))
        # CMake reports no target for a library of headers alone; the message says so.
        e = refused(one("heads"))
        @test occursin("[graph.types.heads] names no target of", e) && occursin("only headers (INTERFACE)", e)
        @test !isdir(rproj * "/julia/box")
        # An entry's own failure, with the compiler's message.
        e = refused("[graph.types.box]\ntemplate_headers = [\"box.h\"]\ninstantiate = [\"gt::answer\", \"gt::nothing_here\"]\n")
        @test occursin("[graph.types.box] instantiate: 1 entry cannot be emitted", e)
        @test occursin("gt::nothing_here: does not compile", e) && !occursin("gt::answer:", e)
        @test occursin("[graph.types.box] template_headers (box.h)", e) && !occursin("[wrap]", e)
        e = refused("[graph.types.box]\ntemplate_headers = [\"box.h\"]\nrecords = [\"gt::Nobody\"]\n")
        @test occursin("[graph.types.box] records: 1 entry does not compile", e) && occursin("gt::Nobody", e)
        e = refused("[graph.types.box]\ntemplate_headers = [\"box.h\"]\ntemplates = [\"gt::Bax<int>\"]\n")
        @test occursin("[graph.types.box]: the unit made from its entries does not compile", e) && occursin("Bax", e)
        # A library with nothing to call: a table that gives it a function
        # makes it one, and one that does not is an error.
        @test occursin("[graph.types.hollow]: hollow has no function or global to call",
                       refused("[graph.types.hollow]\ntemplate_headers = [\"box.h\"]\n"; targets = ["hollow"]))
        @test refused(one("hollow"); targets = ["hollow"]) == ""
        lib = only(TOML.parsefile(rproj * "/julia/graph.toml")["libraries"])
        @test lib["name"] == "hollow" && haskey(lib, "wrapper")
    end

    end # withenv
end
end # ninja
end # requires
