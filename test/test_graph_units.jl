#!/usr/bin/env julia
# test/test_graph_units.jl — the planning half of a graph library's generated
# units (Compiler.run_generated_units! in graph mode): the compile group a
# library's units are compiled under (GraphBuild.unit_group) and with what
# (unit_compile_flags, unit_compile, the library's config), the rows a linked
# library defines (Compiler._left_to_linked), the records a linked library
# describes (Compiler._with_linked_records), and the metadata key the units
# are cached under (GraphMode.metadata_key). Needs no toolchain: graphs and
# plans are built by hand. test_graph_units_live.jl (devtests) builds, wraps
# and calls a graph.

using Test
using RepliBuild

const GUB = RepliBuild.BuildGraph
const GUG = RepliBuild.GraphBuild
const GUM = RepliBuild.GraphMode
const GUC = RepliBuild.Compiler

const GU_ROOT = replace(mktempdir(), '\\' => '/')
const GU_OUT = GU_ROOT * "/out"
gusrc(p) = GU_ROOT * "/src/" * p
inc(p; system = false) = GUB.IncludeDir(GU_ROOT * "/" * p, system)
gugroup(lang; flags = String[], defines = String[], includes = GUB.IncludeDir[]) =
    GUB.CompileGroup(lang, flags, defines, includes)
gutarget(id, kind; sources = GUB.GraphSource[], groups = GUB.CompileGroup[], deps = String[],
         artifacts = String[]) =
    GUB.GraphTarget(id, id, kind, sources, groups, deps, String[], artifacts)
gugraph(ts...) = GUB.TargetGraph(GU_ROOT * "/src", GU_ROOT * "/build", collect(ts))
gusource(p, g) = GUB.GraphSource(gusrc(p), g, false)
gulib(plan, n) = only(filter(l -> l.name == n, plan.libraries))

@testset "Graph units: planning" begin

    @testset "the unit group: the library's own C++ group that compiles the most" begin
        g1 = gugroup("CXX"; flags = ["-std=c++20", "-O3"], defines = ["ONE"], includes = [inc("a")])
        g2 = gugroup("CXX"; flags = ["-std=c++20", "-O3"], defines = ["ONE", "USE_PCRE2"],
                     includes = [inc("a"), inc("b")])
        g3 = gugroup("C"; flags = ["-O3"], includes = [inc("c"), inc("sys"; system = true)])
        # The first group compiles two units, the second one, the C group two.
        t = gutarget("lib", :shared; sources = [gusource("x.cxx", 2), gusource("y.cxx", 1),
                                                gusource("z.cxx", 1), gusource("c1.c", 3),
                                                gusource("c2.c", 3)],
                     groups = [g1, g2, g3])
        lib = only(GUG.plan_graph(gugraph(t), GU_OUT; windows = false).libraries)
        ug = lib.unit_group
        @test ug.language == "CXX"
        @test ug.flags == ["-std=c++20", "-O3"] && ug.defines == ["ONE"]   # group 1's, not group 2's
        # Its include path first, then every other directory of the library
        # in the order its units name them, a system one as system.
        @test [(i.path, i.is_system) for i in ug.includes] ==
              [(GU_ROOT * "/a", false), (GU_ROOT * "/b", false), (GU_ROOT * "/c", false),
               (GU_ROOT * "/sys", true)]

        # A tie goes to the first group in the units' order.
        tie = gutarget("tie", :shared; sources = [gusource("p.cxx", 2), gusource("q.cxx", 1)],
                       groups = [g1, g2])
        @test only(GUG.plan_graph(gugraph(tie), GU_OUT; windows = false).libraries).unit_group.defines ==
              ["ONE", "USE_PCRE2"]

        # The library's own group before a folded target's, whatever the counts.
        objg = gugroup("CXX"; defines = ["OBJ"], includes = [inc("obj")])
        obj = gutarget("objs", :object; sources = [gusource("o1.cxx", 1), gusource("o2.cxx", 1),
                                                    gusource("o3.cxx", 1)], groups = [objg])
        own = gutarget("own", :shared; sources = [gusource("own.cxx", 1)], groups = [g1], deps = ["objs"])
        l2 = gulib(GUG.plan_graph(gugraph(obj, own), GU_OUT; windows = false), "own")
        @test l2.folded == ["objs"]
        @test l2.unit_group.defines == ["ONE"]
        @test [i.path for i in l2.unit_group.includes] == [GU_ROOT * "/a", GU_ROOT * "/obj"]

        # ...and a folded target's when the library's own has none in the language.
        conly = gutarget("conly", :shared; sources = [gusource("m.c", 1)], groups = [g3], deps = ["objs"])
        l3 = gulib(GUG.plan_graph(gugraph(obj, conly), GU_OUT; windows = false), "conly")
        @test l3.bucket == :cpp && l3.unit_group.defines == ["OBJ"]

        # A C library's units are C, compiled under its C group.
        clib = gutarget("clib", :shared; sources = [gusource("k.c", 1)], groups = [g3])
        l4 = only(GUG.plan_graph(gugraph(clib), GU_OUT; windows = false).libraries)
        @test l4.bucket == :c && l4.unit_group.language == "C" && l4.unit_group.flags == ["-O3"]
    end

    @testset "what a unit is compiled and probed with" begin
        grp = gugroup("CXX"; flags = ["-fdiagnostics-color=always", "-Wall", "-std=c++20"],
                      defines = ["A=1", "B"], includes = [inc("a"), inc("sys"; system = true)])
        t = gutarget("u", :shared; sources = [gusource("u.cxx", 1)], groups = [grp])
        lib = only(GUG.plan_graph(gugraph(t), GU_OUT; windows = false).libraries)
        flags = GUG.unit_compile_flags(lib.unit_group)
        # Colour off after the group's own request, warnings off and never errors.
        @test findfirst(==("-fdiagnostics-color=always"), flags) < findfirst(==("-fno-diagnostics-color"), flags)
        @test "-w" in flags && "-Wno-error" in flags
        @test flags[findfirst(==("-isystem"), flags) + 1] == GU_ROOT * "/sys"
        @test "-DA=1" in flags && "-DB" in flags

        # The library's config carries them: what Compiler's probes read.
        cfg = GUG._library_config(lib)
        CM = RepliBuild.ConfigurationManager
        # As the units' probes read them, on each host: Windows asks for
        # DWARF 5 on top (ConfigurationManager.dwarf_version_flags).
        @test CM.get_compile_flags(cfg; windows = false) == flags
        @test CM.get_compile_flags(cfg; windows = true) == vcat(flags, "-gdwarf-5")
        @test CM.get_include_dirs(cfg) == [GU_ROOT * "/a"]
        @test isempty(cfg.compile.defines)

        # The unit's own compile: the group's arguments, UNIT_FLAGS, and the
        # forced unit's -fno-inline, into the library's build directory.
        build = lib.dir * "/build"
        forced = GUG.unit_compile(lib, lib.dir * "/cache/replibuild_ctors.cpp", build; windows = false)
        @test forced.compiler == "clang++" && forced.language == "CXX"
        @test forced.ir_file == replace(GUC._ir_output_path(build, lib.dir * "/cache/replibuild_ctors.cpp"), '\\' => '/')
        @test forced.args[end-2:end] == ["-o", forced.ir_file, lib.dir * "/cache/replibuild_ctors.cpp"]
        for f in ("-fno-diagnostics-color", "-w", "-Wno-error", "-fno-inline", "-DA=1", "-DB", "-I" * GU_ROOT * "/a")
            @test (f, f in forced.args) == (f, true)
        end
        @test forced.args[findfirst(==("-x"), forced.args) + 1] == "c++"
        own = GUG.unit_compile(lib, lib.dir * "/cache/replibuild_own.cpp", build; windows = false)
        @test !("-fno-inline" in own.args)             # as a single library's build compiles it

        # The IR of a library's sources: its translation units as compiled,
        # and a generated unit only after them.
        @test GUG.units_ir(lib, [tu.source for tu in lib.tus], build) == [tu.ir_file for tu in lib.tus]
        e = try GUG.units_ir(lib, ["/elsewhere/x.cpp"], build); "" catch err; sprint(showerror, err) end
        @test occursin("do not start with its translation units", e)
    end

    @testset "rows a linked library defines are left to it" begin
        plan = Dict{String,Any}("forced" => Any[
                   Dict{String,Any}("class" => "Rect", "symbol" => "_ZN2gu4RectC4Eii"),
                   Dict{String,Any}("class" => "Stage", "symbol" => "_ZN2gu5StageC4Eii")],
               "skipped" => Any[])
        mplan = Dict{String,Any}("forced" => Any[
                    Dict{String,Any}("class" => "Rect", "symbol" => "_ZNK2gu4Rect4areaEv"),
                    Dict{String,Any}("class" => "Stage", "symbol" => "_ZNK2gu5Stage5countEv")],
                "skipped" => Any[])
        dplan = Dict{String,Any}("candidates" => Any[
                    Dict{String,Any}("class" => "Rect", "symbol" => "_ZNK2gu4Rect6scaledEii", "ctor" => false),
                    Dict{String,Any}("class" => "Rect", "symbol" => "_ZN2gu4RectC4Eii", "ctor" => true),
                    Dict{String,Any}("class" => "Stage", "symbol" => "_ZNK2gu5Stage10total_areaERKNS_4RectEi",
                                     "ctor" => false)])
        # A constructor is provided by any of its variants (here C2).
        provided = Dict("_ZN2gu4RectC2Eii" => "libshapes.so", "_ZNK2gu4Rect4areaEv" => "libshapes.so",
                        "_ZNK2gu4Rect6scaledEii" => "libshapes.so")
        (p, m, d, left) = GUC._left_to_linked(plan, mplan, dplan, provided)
        @test left == 4
        @test [f["class"] for f in p["forced"]] == ["Stage"] && [f["class"] for f in m["forced"]] == ["Stage"]
        @test [f["class"] for f in d["candidates"]] == ["Stage"]
        @test [(r["symbol"], r["library"]) for r in p["linked"]] == [("_ZN2gu4RectC4Eii", "libshapes.so")]
        @test [r["symbol"] for r in m["linked"]] == ["_ZNK2gu4Rect4areaEv"]
        @test sort([r["symbol"] for r in d["linked"]]) == ["_ZN2gu4RectC4Eii", "_ZNK2gu4Rect6scaledEii"]
        @test plan["forced"][1]["class"] == "Rect"      # the inputs are not changed
        # Nothing provided: the plans themselves, untouched (a single library).
        (p0, m0, d0, l0) = GUC._left_to_linked(plan, mplan, dplan, Dict{String,String}())
        @test p0 === plan && m0 === mplan && d0 === dplan && l0 == 0
        # The unit's own plans keep what was left out.
        @test GUC._with_linked(Dict{String,Any}("forced" => Any[]), p)["linked"] == p["linked"]
        unchanged = Dict{String,Any}("forced" => Any[])
        @test GUC._with_linked(unchanged, plan) === unchanged
    end

    # A constructor with no symbol of its own (`Num() = default`, an
    # `always_inline` one) is bound through a whole call the forced unit
    # writes, `replibuild_default::d<id>(T*)`. A library linking the one that
    # wrote it must leave the constructor to it: planned again, the call was a
    # second strong definition (Abseil's `int128()`, which graph types refused).
    # The linked library names it by its C4 key (GraphMode.provided_symbols).
    @testset "a whole call a linked library makes is left to it" begin
        c4 = "_ZN2gu4CellC4Ev"
        plan = Dict{String,Any}("forced" => Any[Dict{String,Any}("class" => "Cell", "symbol" => c4),
                                               Dict{String,Any}("class" => "Stage", "symbol" => "_ZN2gu5StageC4Eii")],
                                "skipped" => Any[])
        empty_m = Dict{String,Any}("forced" => Any[], "skipped" => Any[])
        empty_d = Dict{String,Any}("candidates" => Any[])
        (p, _, _, left) = GUC._left_to_linked(plan, empty_m, empty_d, Dict(c4 => "libshapes.so"))
        @test left == 1 && [f["class"] for f in p["forced"]] == ["Stage"]
        @test [(r["symbol"], r["library"]) for r in p["linked"]] == [(c4, "libshapes.so")]
        # A member's own symbol is asked as before; a C4 key names no member.
        (p2, _, _, l2) = GUC._left_to_linked(plan, empty_m, empty_d, Dict("_ZN2gu4CellC4Ei" => "libshapes.so"))
        @test l2 == 0 && length(p2["forced"]) == 2

        # The linked library's metadata says which constructors it binds so.
        t1 = gutarget("wa", :shared; sources = [gusource("wa.cxx", 1)], groups = [gugroup("CXX")])
        t2 = gutarget("wb", :shared; sources = [gusource("wb.cxx", 1)], groups = [gugroup("CXX")], deps = ["wa"])
        wplan = GUG.plan_graph(gugraph(t1, t2), GU_ROOT * "/whole"; windows = false)
        (wa, wb) = (gulib(wplan, "wa"), gulib(wplan, "wb"))
        mkpath(wa.dir * "/lib")
        write(wa.dir * "/lib/compilation_metadata.json", """{"functions": [
            {"mangled": "_ZN18replibuild_default2d3EPN2gu4CellE",
             "default_arguments": {"of": "$c4", "omitted": 0, "inlined": true}},
            {"mangled": "_ZN18replibuild_default2d4EPN2gu4CellEi",
             "default_arguments": {"of": "_ZN2gu4CellC4Eii", "omitted": 1}}]}""")
        @test GUM._whole_call_constructors(wa) == [c4]
        @test GUM._whole_call_constructors(wb) == String[]       # no metadata yet
    end

    # The functions a forced unit writes are named by row
    # (`replibuild_new::n<id>`), and numbered from 0 in every library two
    # libraries of a graph gave one name to two functions: on Abseil
    # `replibuild_new::n0()` made five different classes in eight libraries,
    # and a later wrapper dropped its own as bound by an earlier one. Each
    # C++ library of a graph numbers its rows in a range of its own.
    @testset "each C++ library of a graph numbers its rows apart" begin
        ts = [gutarget("rb", :shared; sources = [gusource("rb.cxx", 1)], groups = [gugroup("CXX")]),
              gutarget("ra", :shared; sources = [gusource("ra.cxx", 1)], groups = [gugroup("CXX")], deps = ["rb"]),
              gutarget("rc", :shared; sources = [gusource("rc.c", 1)], groups = [gugroup("C")])]
        rplan = GUG.plan_graph(gugraph(ts...), GU_ROOT * "/rows"; windows = false)
        S = GUC.ROW_ID_STRIDE
        bases = Dict(l.name => GUM.row_base(rplan, l) for l in rplan.libraries)
        @test bases == Dict("ra" => 0, "rb" => S, "rc" => 0)          # by id; a C library has no unit
        @test GUM.metadata_key("k"; row_base = 0) == GUM.metadata_key("k")   # a graph's first, and a single library's
        @test GUM.metadata_key("k"; row_base = S) != GUM.metadata_key("k")

        d = Dict{String,Any}("candidates" => Any[Dict{String,Any}("id" => 0, "class" => "A"),
                                                 Dict{String,Any}("id" => 3, "class" => "B")])
        @test GUC._rows_from(d, 0) === d
        moved = GUC._rows_from(d, S)
        @test [f["id"] for f in moved["candidates"]] == [S, S + 3]
        @test [f["id"] for f in d["candidates"]] == [0, 3]             # the input is not changed
        far = Dict{String,Any}("candidates" => Any[Dict{String,Any}("id" => S)])
        @test occursin("ROW_ID_STRIDE", try GUC._rows_from(far, S); "" catch e; sprint(showerror, e) end)
        @test GUC._default_shim_prefix(S + 3) == "_ZN18replibuild_default8d1000003E"
        @test GUC._forced_row_function("_ZN14replibuild_new8n1000000Ed") == ("replibuild_new", 'n', S)

        # The range is part of the metadata key: a library whose range moved
        # is linked again from its own units and extracted again.
        lib = gulib(rplan, "rb")
        mkpath(lib.dir * "/lib")
        write(GUG.link_key_path(lib), "lk")
        write(lib.dir * "/lib/compilation_metadata.json", "{}")
        write(lib.dir * "/metadata.key", GUM.metadata_key("lk"))     # numbered from 0, as before
        @test GUM._metadata_current(lib) && !GUM._metadata_current(lib; row_base = S)
        GUM._forget_unfinished_links(rplan)
        @test !isfile(GUG.link_key_path(lib))
    end

    @testset "records a linked library describes" begin
        here_s = Dict{String,Any}("Stage" => Dict{String,Any}("byte_size" => "4"))
        here_a = Dict{String,Any}("Stage" => Dict{String,Any}("pass" => "value"))
        linked = Dict{String,Any}(
            "struct_definitions" => Dict{String,Any}(
                "Label" => Dict{String,Any}("byte_size" => "32"),
                "Stage" => Dict{String,Any}("byte_size" => "999"),
                "Ctx" => Dict{String,Any}("byte_size" => "8", "conflict" => true)),
            "record_abi" => Dict{String,Any}(
                "Label" => Dict{String,Any}("pass" => "reference"),
                "Ctx" => Dict{String,Any}("pass" => "value"),
                "basic_string<char>" => Dict{String,Any}("pass" => "reference")))
        (s, a) = GUC._with_linked_records(here_s, here_a, linked)
        @test sort(collect(keys(s))) == ["Label", "Stage"]
        @test s["Stage"]["byte_size"] == "4"            # this library's own description wins
        @test a["Label"]["pass"] == "reference" && haskey(a, "basic_string<char>")
        @test !haskey(a, "Ctx") && !haskey(s, "Ctx")    # several types there: not taken
        @test !haskey(here_s, "Label")                  # the inputs are not changed
        (s0, a0) = GUC._with_linked_records(here_s, here_a, Dict{String,Any}())
        @test s0 === here_s && a0 === here_a
    end

    @testset "a held object refused by another library's kind names both" begin
        CO = RepliBuild.CxxObjects
        mine = CO.Kind("Label", 8, 8, true, true, true, "e0", "c0", "m0")
        theirs = CO.Kind("gu::Label", 8, 8, true, true, true, "e3", "c3", "m3")
        mine.library = "/x/scene/lib/libscene.so"
        theirs.library = "/x/shapes/lib/libshapes.so"
        o = CO.live!(CO.Owned{NTuple{8,UInt8}}(mine))
        msg(f) = try f(); "" catch e; sprint(showerror, e) end
        for m in (msg(() -> CO._byvalue(NTuple{8,UInt8}, theirs, o)), msg(() -> CO._lend(NTuple{8,UInt8}, theirs, o)))
            @test occursin("`Label` (libscene.so)", m) && occursin("`gu::Label` (libshapes.so)", m)
            @test occursin("name the C++ type each holds differently", m)
        end
        # Equal names pass, whichever library's kind it is.
        same = CO.Kind("Label", 8, 8, true, true, true, "e3", "c3", "m3")
        same.library = theirs.library
        @test CO._lend(NTuple{8,UInt8}, same, o).arg === o
        # One library, two types: no word about spellings.
        other = CO.Kind("Rect", 8, 8, true, true, true, "e1", "c1", "m1")
        other.library = mine.library
        m = msg(() -> CO._lend(NTuple{8,UInt8}, other, o))
        @test occursin("`Rect` (libscene.so)", m) && !occursin("differently", m)
    end

    @testset "the metadata key and a library's unfinished steps" begin
        @test GUM.metadata_key("abc") == GUM.metadata_key("abc")
        @test GUM.metadata_key("abc") != GUM.metadata_key("abd")
        @test GUM.metadata_key("abc") != "abc"         # a graph from before the units is extracted again
        t = gutarget("k", :shared; sources = [gusource("k.cxx", 1)], groups = [gugroup("CXX")])
        plan = GUG.plan_graph(gugraph(t), GU_ROOT * "/keys"; windows = false)
        lib = only(plan.libraries)
        mkpath(lib.dir * "/lib")
        write(GUG.link_key_path(lib), "linkkey")
        write(lib.dir * "/lib/compilation_metadata.json", "{}")
        write(lib.dir * "/metadata.key", GUM.metadata_key("linkkey"))
        @test GUM._metadata_current(lib)
        GUM._forget_unfinished_links(plan)
        @test isfile(GUG.link_key_path(lib))            # finished: the link stays cached
        write(lib.dir * "/metadata.key", "linkkey")     # what graph mode wrote before
        @test !GUM._metadata_current(lib)
        GUM._forget_unfinished_links(plan)
        @test !isfile(GUG.link_key_path(lib))           # linked again from its own units
    end
end
