#!/usr/bin/env julia
# test/test_graph_types.jl — a library of a graph and its own type keys: the
# `[graph.types.<target>]` tables. How they parse and what is refused at load
# (ConfigurationManager), which library a table is for and what is refused once
# the graph is known (GraphBuild.library_types), what the library's config and
# link key take from one, and the messages that name the table. Needs no
# toolchain: graphs are built by hand. test_graph_types_live.jl (devtests)
# builds, wraps and calls a CMake project.

using Test
using TOML
using RepliBuild

const _GT_CM = RepliBuild.ConfigurationManager
const _GT_G = RepliBuild.BuildGraph
const _GT_GB = RepliBuild.GraphBuild
const _GT_GM = RepliBuild.GraphMode
const _GT_C = RepliBuild.Compiler
const _GT_W = RepliBuild.Wrapper

_gt_posix(p) = replace(String(p), '\\' => '/')
_gt_error(f) = try f(); "" catch e; sprint(showerror, e) end

function gt_project(dir::String, body::String)
    mkpath(dir)
    write(joinpath(dir, "replibuild.toml"), "[project]\nname = \"gt_unit\"\nroot = \".\"\n\n" * body)
    return joinpath(dir, "replibuild.toml")
end

gt_target(root, id, kind; name = id, sources = String[], lang = "CXX", deps = String[]) =
    _GT_G.GraphTarget(id, name, kind, [_GT_G.GraphSource(root * "/src/" * s, 1, false) for s in sources],
                      isempty(sources) ? _GT_G.CompileGroup[] :
                          [_GT_G.CompileGroup(lang, String[], String[], _GT_G.IncludeDir[])],
                      deps, String[], String[])

@testset "[graph.types.<target>]" begin

    @testset "the tables parse, survive save_config, and are kept by discover" begin
        mktempdir() do dir
            toml = gt_project(joinpath(dir, "p"), """
                [graph]
                targets = ["status"]

                [graph.types.status]
                template_headers = ["lib/statusor.h"]
                templates = ["ns::StatusOr<int>"]
                instantiate = [" ns::OkStatus() "]
                records = ["ns::Plain"]

                [graph.types."odd.name"]
                records = ["ns::Other"]
                """)
            cfg = _GT_CM.load_config(toml)
            types = cfg.graph.types
            @test sort(collect(keys(types))) == ["odd.name", "status"]
            t = types["status"]
            @test t isa _GT_CM.TypesConfig
            @test t.template_headers == ["lib/statusor.h"] && t.templates == ["ns::StatusOr<int>"]
            @test t.instantiate == ["ns::OkStatus()"] && t.records == ["ns::Plain"]
            @test types["odd.name"].records == ["ns::Other"] && isempty(types["odd.name"].templates)
            @test isempty(cfg.types.templates)              # the recipe's own section stays empty

            _GT_CM.save_config(cfg)
            saved = TOML.parsefile(toml)["graph"]["types"]
            @test saved["status"] == Dict("template_headers" => ["lib/statusor.h"], "templates" => ["ns::StatusOr<int>"],
                                          "instantiate" => ["ns::OkStatus()"], "records" => ["ns::Plain"])
            @test saved["odd.name"] == Dict("records" => ["ns::Other"])
            again = _GT_CM.load_config(toml).graph.types
            @test sort(collect(keys(again))) == ["odd.name", "status"] && again["status"].records == ["ns::Plain"]

            kept = RepliBuild.Discovery._collect_preserved_sections(toml)
            @test kept[("graph", "types")]["status"]["templates"] == ["ns::StatusOr<int>"]
        end
    end

    @testset "a recipe without them is as it was" begin
        mktempdir() do dir
            toml = gt_project(dir, "[graph]\ntargets = [\"a\"]\n")
            cfg = _GT_CM.load_config(toml)
            @test isempty(cfg.graph.types)
            _GT_CM.save_config(cfg)
            @test !haskey(TOML.parsefile(toml)["graph"], "types")
            # What save_config writes for [types] (its settings, no entries) loads.
            @test haskey(TOML.parsefile(toml), "types") && _GT_CM.load_config(toml).graph.targets == ["a"]
        end
    end

    @testset "a malformed table names itself" begin
        mktempdir() do dir
            n = Ref(0)
            load(body) = _gt_error(() -> _GT_CM.load_config(gt_project(joinpath(dir, string(n[] += 1)), body)))
            e = load("[graph]\ntypes = [\"x\"]\n")
            @test occursin("[graph] types must be a table per library", e)
            # The keys written one level too high: the target is missing.
            e = load("[graph.types]\ntemplates = [\"ns::Box<int>\"]\n")
            @test occursin("[graph.types] templates: [graph.types] holds a table per library", e) &&
                  occursin("[graph.types.mylib]", e)
            e = load("[graph.types.a]\ntemplate = [\"x\"]\n")
            @test occursin("[graph.types.a] template: unknown key", e) &&
                  occursin("templates, template_headers, records, instantiate", e)
            e = load("[graph.types.\"a.b\"]\ntemplates = \"x\"\n")
            @test occursin("[graph.types.\"a.b\"] templates must be a list of non-empty strings, got \"x\"", e)
            e = load("[graph.types.a]\ninstantiate = [\"f\", \" \"]\n")
            @test occursin("[graph.types.a] instantiate must be a list of non-empty strings", e)
        end
    end

    @testset "a graph recipe's top-level [types] is refused, whichever key has entries" begin
        mktempdir() do dir
            checked = 0
            for key in ("templates", "template_headers", "records", "instantiate")
                e = _gt_error(() -> _GT_CM.load_config(gt_project(joinpath(dir, key),
                    "[graph]\n[types]\n$key = [\"x\"]\n")))
                @test (key, occursin("[types] $key: a [graph] project is several libraries", e)) == (key, true)
                @test (key, occursin("Write them under [graph.types.<target>]", e)) == (key, true)
                # The same section in a plain recipe is what it always was.
                @test _gt_error(() -> _GT_CM.load_config(gt_project(joinpath(dir, "plain_" * key),
                    "[types]\n$key = [\"x\"]\n"))) == ""
                checked += 1
            end
            @test checked == 4
            e = _gt_error(() -> _GT_CM.load_config(gt_project(joinpath(dir, "two"),
                "[graph]\n[types]\nrecords = [\"x\"]\ntemplates = [\"y<int>\"]\n")))
            @test occursin("[types] templates, records:", e)
            e = _gt_error(() -> _GT_CM.load_config(gt_project(joinpath(dir, "custom"),
                "[graph]\n[types.custom]\nfoo_t = \"Cint\"\n")))
            @test occursin("[types.custom] is not applied in graph mode", e)
            # Empty lists are no entries.
            @test _gt_error(() -> _GT_CM.load_config(gt_project(joinpath(dir, "empty"),
                "[graph]\n[types]\ntemplates = []\n"))) == ""
        end
    end

    root = _gt_posix(mktempdir())
    # app links base and folds zip; capi is C; hdr is headers only; tool a
    # program; other is linked by nothing selected.
    base = gt_target(root, "base::@1", :shared; name = "base", sources = ["base.cpp"])
    zip = gt_target(root, "zip", :static; sources = ["zip.cpp"])
    capi = gt_target(root, "capi", :shared; sources = ["capi.c"], lang = "C")
    hdr = gt_target(root, "hdr", :interface)
    tool = gt_target(root, "tool", :executable; sources = ["tool.cpp"], deps = ["base::@1"])
    other = gt_target(root, "other", :shared; sources = ["other.cpp"])
    app = gt_target(root, "app", :shared; sources = ["app.cpp"], deps = ["base::@1", "zip", "capi", "hdr"])
    g = _GT_G.TargetGraph(root * "/src", root * "/build", [app, base, capi, hdr, other, tool, zip])
    box(entry = "ns::Box<int>") = _GT_CM.parse_types_config(Dict{String,Any}("types" => Dict{String,Any}("templates" => [entry])))
    tables(names...) = Dict{String,_GT_CM.TypesConfig}(n => box() for n in names)
    refused(names...; only = ["app"]) = _gt_error(() -> _GT_GB.library_types(g, tables(names...); only))

    @testset "which library a table is for" begin
        # By name or by File API id, as a [graph] targets entry.
        for name in ("base", "base::@1")
            @test collect(keys(_GT_GB.library_types(g, tables(name); only = ["app"]))) == ["base::@1"]
        end
        @test _GT_GB.find_target(g.targets, "base").id == "base::@1"
        @test _GT_GB.find_target(g.targets, "base::@1").name == "base"
        @test _GT_GB.find_target(g.targets, "nobody") === nothing
        @test isempty(_GT_GB.library_types(g, tables(); only = ["app"]))

        e = refused("bsae")
        @test occursin("[graph.types.bsae] names no target of $(root)/src", e)
        @test occursin("The libraries this recipe builds: app, base, capi.", e)
        e = refused("zip")
        @test occursin("[graph.types.zip] names zip, a static library folded into app", e) &&
              occursin("[graph.types.app]", e)
        e = refused("capi")
        @test occursin("[graph.types.capi] names capi, a C library", e)
        # `records` are C types there as in a single C library.
        c_types = Dict("capi" => _GT_CM.parse_types_config(Dict{String,Any}("types" =>
            Dict{String,Any}("records" => ["struct S"], "template_headers" => ["capi.h"]))))
        @test only(values(_GT_GB.library_types(g, c_types; only = ["app"]))).records == ["struct S"]
        @test occursin("which this recipe does not build: add it to [graph] targets", refused("other"))
        @test refused("other"; only = nothing) == ""         # every library is built then
        for (name, kind) in (("hdr", "interface"), ("tool", "executable"))
            e = refused(name)
            @test occursin("a target of kind $kind, which builds no library", e) && occursin("app, base, capi", e)
        end
        e = refused("base", "base::@1")
        @test occursin("both name the library base", e)
    end

    @testset "the library's config and link key take its table" begin
        out = root * "/out"
        plan = _GT_GB.plan_graph(g, out; only = ["app"], types = tables("base"), windows = false)
        plain = _GT_GB.plan_graph(g, out; only = ["app"], windows = false)
        lib(p, n) = only(filter(l -> l.name == n, p.libraries))
        @test _GT_GB._library_config(lib(plan, "base")).types.templates == ["ns::Box<int>"]
        @test isempty(_GT_GB._library_config(lib(plan, "app")).types.templates)
        @test _GT_GB._has_types(lib(plan, "base")) && !_GT_GB._has_types(lib(plan, "app"))
        @test _gt_error(() -> _GT_GB.plan_graph(g, out; only = ["app"], types = tables("zip"), windows = false)) ==
              refused("zip")

        for l in plan.libraries, tu in l.tus
            mkpath(dirname(tu.ir_file))
            write(tu.ir_file, "; IR of " * tu.source)
        end
        unit = root * "/unit.ll"
        write(unit, "; the unit")
        key(l; kw...) = _GT_GB._link_key(l, Dict("base::@1" => "b", "capi" => "c"); optimization_level = "2",
                                         fallback = false, kw...)
        # No table: the key a library always had, unit or not asked about.
        @test key(lib(plan, "app")) == key(lib(plain, "app"))
        with_unit = key(lib(plan, "base"); unit_ir = [unit])
        @test with_unit != key(lib(plain, "base"))
        write(unit, "; the unit, changed")
        @test key(lib(plan, "base"); unit_ir = [unit]) != with_unit
        write(unit, "; the unit")
        @test key(lib(plan, "base"); unit_ir = [unit]) == with_unit
        # Entries as written: extraction keys its tables by them, so another
        # spelling of the same type (the same unit) is another library.
        respelled = _GT_GB.plan_graph(g, out; only = ["app"], windows = false,
                                      types = Dict{String,_GT_CM.TypesConfig}("base" => box("ns::Box< int >")))
        @test key(lib(respelled, "base"); unit_ir = [unit]) != with_unit
    end

    @testset "messages name the table" begin
        mktempdir() do dir
            cfg = _GT_CM.load_config(gt_project(dir, "[graph]\ntargets = [\"app\"]\n[graph.types.base]\ntemplates = [\"ns::Box<int>\"]\n"))
            plan = _GT_GM.graph_plan(cfg, g)
            names = _GT_GM.module_names(plan, "Graph")
            lib = only(filter(l -> l.name == "base", plan.libraries))
            lc = _GT_GM.library_config(cfg, lib, names)
            @test lc.types.templates == ["ns::Box<int>"]
            @test _GT_C._types_table(lc) == "[graph.types.base]"
            @test _GT_C._type_header_keys(lc) == "[graph.types.base] template_headers"
            plain = _GT_CM.load_config(gt_project(joinpath(dir, "plain"), ""))
            @test _GT_C._types_table(plain) == "[types]"
            @test _GT_C._type_header_keys(plain) == "[wrap] shim_headers and [types] template_headers"
        end
        @test _GT_CM.graph_types_table("a-b_1") == "[graph.types.a-b_1]"
        @test _GT_CM.graph_types_table("a.b") == "[graph.types.\"a.b\"]"
    end

    @testset "a template instance the build made is not local to a source file" begin
        unit = "/p/julia/box/cache/replibuild_templates.cpp"
        @test !_GT_W._tu_local(Dict("decl_files" => [unit]))
        @test _GT_W._tu_local(Dict("decl_files" => [unit, "/p/a.cpp"]))
        @test _GT_W._tu_local(Dict("decl_files" => ["/p/a.cpp"]))
    end

    @testset "an entry an earlier library's wrapper binds says which" begin
        entries = Dict("ns::f" => ["_ZN2ns1fEv"], "ns::g" => ["_ZN2ns1gEv"])
        earlier = [(mod = "RBase", manifest = Dict{String,Any}("bound_symbols" => ["_ZN2ns1fEv"]))]
        said = Dict(_GT_W._uncalled_instances(entries, "", Any[]; earlier))
        @test occursin("RBase, a library wrapped before this one", said["ns::f"])
        @test occursin("metadata has no function for it", said["ns::g"])
    end
end
