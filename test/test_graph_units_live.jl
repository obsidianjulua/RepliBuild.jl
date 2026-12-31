#!/usr/bin/env julia
# test/test_graph_units_live.jl — a library of a graph gets the units a single
# library's build compiles after its first link (Compiler.run_generated_units!):
# the forced unit (inline constructors and member functions, calls with
# default arguments left out), the ownership unit (objects returned by value
# held and ended, the standard library's strings and vectors) and the
# thread-local accessors, each compiled under the library's unit group
# (GraphBuild.unit_group) and linked in.
#
# test/graph_units_test/ (copied to a temp dir; see its CMakeLists.txt):
# shapes, table (constants and no function), and scene, which links both.
# Checks: the metadata of each library says
# what its units defined; scene leaves to shapes what shapes defines
# (Compiler._left_to_linked) and plans its ownership with shapes' records
# (Compiler._with_linked_records); a header that compiles only after another
# is skipped with the compiler's message, uncoloured; in a child, every case
# is called through the graph module; an unchanged rebuild does nothing, and a
# library whose steps after the link did not finish is linked again from its
# sources and gets its units again.
#
# Needs cmake, ninja, clang++, llvm-link and libJLCS. The planning half is
# test_graph_build.jl and test_graph_mode.jl (unit suite).

using Test
using TOML
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

# A member skipped because its header has no body for it (`Compiler._no_body_reason`):
# the reason names the header and what to do.
_gu_no_body(r; nowhere = false) =
    occursin(Regex("^declared in `[^`]+` with no body there" *
                   (nowhere ? ", and defined nowhere the library loads from" : "") * "; if another header "), r)

const GU_FIXTURE = joinpath(@__DIR__, "graph_units_test")

_gu_posix(p) = replace(String(p), '\\' => '/')

function gu_build(toml)
    mktemp() do path, io
        redirect_stdout(io) do
            RepliBuild.build(toml)
        end
        close(io)
        read(path, String)
    end
end

if requires("Graph units (live)", :cmake, :clangxx, :llvm_link, :libJLCS)
if Sys.which("ninja") === nothing
    @testset "Graph units (live) (skipped — not found: ninja)" begin
        @test_skip false
    end
else
@testset "Graph units (live): a graph library gets the units a single library gets" begin
    work = _gu_posix(mktempdir())
    proj = work * "/gu"
    cp(GU_FIXTURE, proj)
    toml = proj * "/replibuild.toml"
    write(toml, """
        [project]
        name = "gu_fixture"
        root = "."

        [graph]
        source = "."
        targets = ["scene"]
        build_type = "Release"
        """)
    withenv("REPLIBUILD_HOME" => work * "/home", "REPLIBUILD_JULIA_ENV" => "none") do

    log = gu_build(toml)
    out = proj * "/julia"
    meta(name) = RepliBuild._read_json(out * "/$name/lib/compilation_metadata.json")
    dynamic(name) = something(RepliBuild.Compiler._runtime_defined_names(out * "/$name/lib/lib$name.so"),
                              Set{String}())
    sh = meta("shapes")
    sc = meta("scene")
    rect_ctor = ["_ZN2gu4RectC1Eii", "_ZN2gu4RectC2Eii"]
    rect_area = "_ZNK2gu4Rect4areaEv"

    @testset "shapes: its forced unit, ownership unit and accessors" begin
        ctors = sh["inline_constructors"]
        # Hidden's is defined out of line and kept hidden: the unit keeps it,
        # and its link makes the definition exportable.
        # Cell() = default has no symbol of its own: bound through a whole
        # call the unit writes (`inlined`), which scene then leaves to shapes.
        @test sort([(f["class"], f["symbol"], f["emitted"]) for f in ctors["forced"]]) ==
              [("Cell", "_ZN2gu4CellC4El", true), ("Cell", "_ZN2gu4CellC4Ev", false),
               ("Hidden", "_ZN2gu6HiddenC4Ei", true), ("Rect", "_ZN2gu4RectC4Eii", true)]
        @test any(f -> f["symbol"] == "_ZN2gu4CellC4Ev" && get(f, "inlined", false) == true, ctors["forced"])
        methods = sh["inline_methods"]
        @test sort([(f["symbol"], f["emitted"]) for f in methods["forced"]]) ==
              [("_ZNK2gu4Cell3getEv", true), (rect_area, true), ("_ZNK2gu4Rect5widthEv", true),
               ("_ZNK2gu5Gauge4readEv", true)]
        # Made with new: a class that is not plain data (Node, Label), not one
        # that is (Rect); Label has no deleting destructor, so the build's
        # delete is its deleter.
        hc = sh["heap_constructors"]
        @test "Rect" in hc["plain"] && !("Node" in hc["plain"]) && !("Label" in hc["plain"])
        @test any(r -> r["class"] == "Node" && r["emitted"] == true, hc["bound"])
        @test haskey(hc["deleters"], "Label")
        # A member the library defines and keeps hidden is not its API.
        @test _gu_no_body.([String(s["reason"]) for s in methods["skipped"] if s["symbol"] == "_ZNK2gu6Hidden7doubledEv"]) ==
              [true]
        @test !("_ZNK2gu6Hidden7doubledEv" in dynamic("shapes"))
        # twice() calls read_impl(), declared and defined nowhere: its row is
        # skipped before the relink, and nothing else is lost.
        @test [String(s["reason"]) for s in methods["skipped"] if s["symbol"] == "_ZNK2gu5Gauge5twiceEv"] ==
              ["its definition needs gu::Gauge::read_impl() const, which nothing the library loads with defines"]
        bound = sh["default_arguments"]["bound"]
        # The rows that end an object through its virtual destructor share the list and
        # leave no argument out: they are counted apart.
        @test sort([String(f["demangled"]) for f in bound if f["emitted"] == true && !haskey(f, "ends")]) ==
              ["gu::Cell::Cell()", "gu::Node::Node(int)", "gu::Rect::grow(int)", "gu::Rect::scaled(int) const", "gu::Store::count()",
               "gu::Store::open(char const*)"]
        @test unique(sort([String(f["demangled"]) for f in bound if f["emitted"] == true && haskey(f, "ends")])) ==
              ["gu::Node::~Node()", "gu::Tagged::~Tagged()"]
        # A static member's short call takes no object.
        sopen = only(f for f in sh["functions"] if get(get(f, "default_arguments", Dict()), "static", false) == true &&
                                                  occursin("open", String(f["demangled"])))
        @test sopen["has_object_pointer"] == false && length(sopen["parameters"]) == 1
        @test sopen["parameters"][1]["name"] == "path"
        # note.h compiles only after <string>: what only it declares is
        # skipped with the compiler's message, which has no colour codes in
        # it although the library is built with -fdiagnostics-color=always.
        @test _gu_no_body.([String(s["reason"]) for s in ctors["skipped"] if s["symbol"] == "_ZN2gu4RectC4EPKS0_"];
                           nowhere = true) == [true]
        note = [String(s["reason"]) for s in ctors["skipped"] if s["class"] == "Note"]
        @test length(note) == 2
        @test all(r -> startswith(r, "its header does not compile on its own (note.h: "), note)
        @test all(r -> occursin("error: use of undeclared identifier 'std'", r), note)
        @test !any(r -> occursin('\e', r), note)
        # The ownership unit's answers: Label is ended, a vector of int is an array.
        own = sh["ownership"]
        @test get(get(own["types"], "Label", Dict()), "ends", false) == true
        @test any(k -> occursin("vector<int", k), keys(get(own, "arrays", Dict())))
        @test get(sh["globals"]["_ZN2gu8tls_hitsE"], "tls_accessor", nothing) == "replibuild_tls__ZN2gu8tls_hitsE"
        @test any(in(dynamic("shapes")), rect_ctor) && rect_area in dynamic("shapes")
        manifest = TOML.parsefile(out * "/shapes/graph_target.toml")
        @test sort(basename.(manifest["generated_units"])) ==
              ["replibuild_ctors.cpp", "replibuild_own.cpp", "replibuild_tls.cpp"]
        @test occursin(r"ctors: 4 inline constructor\(s\) of 3 class\(es\)", log)
        @test occursin(r"tls: 1 thread-local global\(s\)", log)
    end

    # table exports two constants and no function (Abseil's
    # log_internal_nullguard): the build's guard counts its globals as its
    # surface (Compiler.verify_wrap_surface), and it gets a wrapper of them.
    @testset "table: a library of constants alone" begin
        tb = meta("table")
        @test isempty(tb["functions"])
        @test sort(collect(keys(tb["globals"]))) == ["_ZN2gu10kNullCharsE", "_ZN2gu12kAnswerTableE"]
        @test "_ZN2gu12kAnswerTableE" in dynamic("table")
        @test !occursin("is EMPTY", log)
    end

    @testset "scene: its own rows, and shapes' left to shapes" begin
        ctors = sc["inline_constructors"]
        @test [(f["class"], f["emitted"]) for f in ctors["forced"]] == [("Stage", true)]
        @test [f["class"] for f in sc["inline_methods"]["forced"]] == ["Stage"]
        linked = vcat(get(ctors, "linked", Any[]), get(sc["inline_methods"], "linked", Any[]))
        @test all(r -> r["library"] == "libshapes.so", linked)
        @test "_ZN2gu4RectC4Eii" in [r["symbol"] for r in linked]
        @test rect_area in [r["symbol"] for r in linked]
        # Cell's whole call is shapes': scene, whose debug info describes
        # Cell as well, writes no second one (two strong definitions of one
        # call were Abseil's `int128` refusal in graph types).
        @test "_ZN2gu4CellC4Ev" in [r["symbol"] for r in linked]
        @test !any(n -> startswith(n, "_ZN18replibuild_default") && occursin("4CellE", n), dynamic("scene"))
        @test any(n -> startswith(n, "_ZN18replibuild_default") && occursin("4CellE", n), dynamic("shapes"))
        # The functions each library's unit writes are named by row, and each
        # library of a graph numbers its rows in a range of its own
        # (GraphMode.row_base): shapes' Acc and scene's Abc each have a heap
        # row taking a double, which were both replibuild_new::n0(double), and
        # scene's was then dropped from its wrapper as bound by shapes'.
        rows(n) = Set(filter(s -> any(p -> startswith(s, p), ("_ZN18replibuild_default", "_ZN14replibuild_new",
                                                            "_ZN18replibuild_virtual")), dynamic(n)))
        @test !isempty(rows("shapes")) && !isempty(rows("scene"))
        @test isempty(intersect(rows("shapes"), rows("scene")))
        @test any(h -> h["class"] == "Abc" && h["emitted"] == true, sc["heap_constructors"]["bound"])
        @test !any(in(dynamic("scene")), rect_ctor) && !(rect_area in dynamic("scene"))
        @test "_ZN2gu5StageC2Eii" in dynamic("scene") || "_ZN2gu5StageC1Eii" in dynamic("scene")
        @test occursin("forced unit: left to libshapes.so, which this library links", log)
        # Label is declared only in scene's debug info; the ownership unit
        # asked about it with shapes' records.
        @test !haskey(sc["struct_definitions"], "Label")
        @test get(get(sc["ownership"]["types"], "Label", Dict()), "ends", false) == true
    end

    graph_file = RepliBuild.wrap(toml)
    @test graph_file == out * "/GuFixture.jl"
    scene_text = read(out * "/scene/lib/Scene.jl", String)
    @test !occursin("function gu_Rect_area(", scene_text)
    @test !occursin("nothing ends", scene_text)
    table_text = read(out * "/table/lib/Table.jl", String)
    @test occursin("function gu_kAnswerTable()", table_text)
    @test TOML.parsefile(out * "/graph.toml")["libraries"][findfirst(l -> l["name"] == "table",
        TOML.parsefile(out * "/graph.toml")["libraries"])]["wrapper"] == "table/lib/Table.jl"

    @testset "called through the graph module, from a child" begin
        r = run_isolated(`--threads=2 $(GU_FIXTURE * "/probe.jl") $graph_file`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["inline_constructor_and_members", "default_arguments", "held_and_ended",
                 "hidden_constructor", "member_beside_undefined", "static_defaults", "made_with_new", "strings_and_vectors", "thread_local", "scene_units", "scene_held",
                 "cross_library_by_value", "one_owner", "constants_alone", "whole_call", "rows_apart"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end

    @testset "caches" begin
        files = [out * "/$n/lib/$f" for n in ("shapes", "scene", "table") for f in ("libshapes.so", "libscene.so",
                 "libtable.so", "compilation_metadata.json") if isfile(out * "/$n/lib/$f")]
        stamps = Dict(f => mtime(f) for f in files)
        log2 = gu_build(toml)
        @test all(f -> mtime(f) == stamps[f], files)                 # nothing relinked or re-extracted
        @test occursin("metadata: 3 cached", log2)
        # A library whose steps after the link did not finish is linked again
        # from its own sources, and its units run again; shapes is untouched.
        rm(out * "/scene/metadata.key")
        log3 = gu_build(toml)
        @test occursin("link: 1/3 libraries (2 cached)", log3)
        @test occursin("metadata: scene", log3) && !occursin("metadata: shapes", log3)
        @test mtime(out * "/shapes/lib/libshapes.so") == stamps[out * "/shapes/lib/libshapes.so"]
        @test occursin(r"ctors: 1 inline constructor\(s\) of 1 class\(es\)", log3)
        @test "_ZN2gu5StageC2Eii" in dynamic("scene") || "_ZN2gu5StageC1Eii" in dynamic("scene")
        @test meta("scene")["inline_constructors"]["forced"][1]["emitted"] == true
    end

    end # withenv
end

# The same rules for a library built alone (`compile_project` runs the same
# steps): shapes' sources as an ordinary project.
@testset "Forced unit (live): the same rules for a library built alone" begin
    work = _gu_posix(mktempdir())
    proj = work * "/one"
    mkpath(proj)
    cp(GU_FIXTURE * "/shapes", proj * "/src")
    toml = proj * "/replibuild.toml"
    write(toml, """
        [project]
        name = "shapes"
        root = "$(escape_string(proj))"

        [compile]
        flags = ["-std=c++17", "-fPIC", "-O2"]
        source_files = ["$(escape_string(proj * "/src/shapes.cpp"))"]
        include_dirs = ["$(escape_string(proj * "/src"))"]

        [link]
        enable_lto = false
        optimization_level = "2"

        [binary]
        type = "shared"

        [wrap]
        language = "cpp"
        """)
    withenv("REPLIBUILD_HOME" => work * "/home", "REPLIBUILD_JULIA_ENV" => "none") do
        log = gu_build(toml)
        m = RepliBuild._read_json(proj * "/julia/compilation_metadata.json")
        ctors = m["inline_constructors"]
        methods = m["inline_methods"]
        @test ("_ZNK2gu5Gauge4readEv", true) in [(f["symbol"], f["emitted"]) for f in methods["forced"]]
        @test [String(s["reason"]) for s in methods["skipped"] if s["symbol"] == "_ZNK2gu5Gauge5twiceEv"] ==
              ["its definition needs gu::Gauge::read_impl() const, which nothing the library loads with defines"]
        @test _gu_no_body.([String(s["reason"]) for s in ctors["skipped"] if s["symbol"] == "_ZN2gu4RectC4EPKS0_"];
                           nowhere = true) == [true]
        @test ("Hidden", true) in [(f["class"], f["emitted"]) for f in ctors["forced"]]
        @test !occursin("did not build with RepliBuild's forced unit", log)
        wrapper = RepliBuild.wrap(toml)
        code = """
            const M = include($(repr(wrapper)))
            g = Libc.malloc(M.struct_size(:Gauge)); M.gu_Gauge_Gauge(g, 4)
            h = Libc.malloc(M.struct_size(:Hidden)); M.gu_Hidden_Hidden(h, 6)
            println("PROBE alone: ", (M.gu_Gauge_read(g), M.gu_Hidden_value(h), isdefined(M, :gu_Gauge_twice)) == (4, 6, false) ? "PASS" : "FAIL")
            r = (M.gu_Store_open("abc"), M.gu_Store_open(Ref(M.Handle(Cint(7)))), M.gu_Store_count())
            println("PROBE alone_static: ", r == (32, 7, 105) ? "PASS" : "FAIL \$r")
            println("PROBE_DONE")
            """
        r = run_isolated(`-e $code`; timeout = 600)
        v = probe_verdicts(r.output)
        r.ok || println(stderr, r.output)
        @test get(v, "alone", "no PROBE line") == "PASS"
        @test get(v, "alone_static", "no PROBE line") == "PASS"
        @test any(r -> get(r, "static", false) == true && r["emitted"] == true, m["default_arguments"]["bound"])
    end
end
end # ninja
end # requires
