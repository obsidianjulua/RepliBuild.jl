# =============================================================================
# Records made visible: `[types] records` (2026-11-15)
#
# A header-only class that no source of the library mentions is in no
# translation unit's debug info, so the wrapper has no type for it and the
# inline-constructor pass no declaration to force (Bullet's
# btDefaultMotionState; the Hub compiled a one-line file to make it appear).
# `[types] records` names such classes and a generated unit uses each once
# (Compiler.generate_visible_records).
#
# Toolchain-free: the key's way through the config (load, save, the default,
# forced re-discovery), the unit's text, the bare name a spelling is looked up
# by, and which entries a metadata does not define.
# test_visible_records_live.jl builds test/visible_record_test.
# =============================================================================

using Test
using RepliBuild
using TOML

const _VR = RepliBuild.Compiler
const _VRC = RepliBuild.ConfigurationManager

@testset "[types] records" begin

    @testset "the key loads, saves, defaults to empty and survives discover(force=true)" begin
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, """
            [project]
            name = "vr"

            [wrap]
            language = "cpp"

            [types]
            records = ["btDefaultMotionState", "ns::Outer::Inner"]
            """)
            cfg = _VRC.load_config(toml)
            @test cfg.types.records == ["btDefaultMotionState", "ns::Outer::Inner"]
            # `save_config` writes the file the config was loaded from.
            _VRC.save_config(cfg)
            @test TOML.parsefile(toml)["types"]["records"] == ["btDefaultMotionState", "ns::Outer::Inner"]
            @test _VRC.load_config(toml).types.records == ["btDefaultMotionState", "ns::Outer::Inner"]
            # Absent: empty, and not written back.
            write(toml, "[project]\nname = \"vr\"\n")
            cfg0 = _VRC.load_config(toml)
            @test cfg0.types.records == String[]
            _VRC.save_config(cfg0)
            @test !haskey(get(TOML.parsefile(toml), "types", Dict()), "records")
        end
        @test ("types", "records") in RepliBuild.Discovery.PRESERVED_TOML_KEYS
    end

    @testset "the unit: the headers, one use per record, each on its own line" begin
        text = _VR._visible_records_unit_text(["btBulletDynamicsCommon.h", "<vector>", "\"quoted.h\""],
                                              ["btDefaultMotionState", "ns::Outer::Inner"])
        @test occursin("#include \"btBulletDynamicsCommon.h\"\n#include <vector>\n#include \"quoted.h\"\n", text)
        # `sizeof` asks for the complete type: a declared-only name is an error.
        @test occursin("namespace replibuild_force { template <class T> void record(T*) { (void)sizeof(T); } }\n", text)
        @test occursin("\ntemplate void replibuild_force::record<btDefaultMotionState>(btDefaultMotionState*);\n", text)
        @test occursin("\ntemplate void replibuild_force::record<ns::Outer::Inner>(ns::Outer::Inner*);\n", text)
        @test count("template void replibuild_force::record<", text) == 2
        # Never a `template class T;`: that is invalid C++ for a class that is
        # not a template, which is why `[types] templates` could not do this.
        @test !occursin("template class", text)
        # A generated force unit like the other two: same flags, same fingerprint.
        @test _VR._is_visible_records_tu("/x/.replibuild_cache/replibuild_records.cpp")
        @test !_VR._is_visible_records_tu("/x/src/records.cpp")
        @test _VR._is_generated_force_tu("/x/.replibuild_cache/replibuild_records.cpp")
        @test _VR._file_compile_fingerprint("abc", "/x/replibuild_records.cpp") ==
              _VR._file_compile_fingerprint("abc", "/x/replibuild_templates.cpp")
    end

    @testset "a spelling is looked up by the bare name DWARF keys records by" begin
        bare = _VR._record_bare_name
        @test bare("btDefaultMotionState") == "btDefaultMotionState"
        @test bare("vr::Unused") == "Unused"
        @test bare("ns::Outer::Inner") == "Inner"
        @test bare("  ns::C  ") == "C"
        # Template arguments keep their own `::`.
        @test bare("ns::Box<std::pair<int, ns::V>>") == "Box<std::pair<int, ns::V>>"
        @test bare("ns::Box<ns::V>::Node") == "Node"
        sd = Dict{String,Any}("Unused" => Dict{String,Any}(), "Inner" => Dict{String,Any}())
        @test _VR._invisible_records(["vr::Unused", "vr::Outer::Inner"], sd) == String[]
        @test _VR._invisible_records(["vr::Unused", "vr::Gone", "Other"], sd) == ["vr::Gone", "Other"]
        @test _VR._invisible_records(String[], sd) == String[]
    end

    # An alias (`using IntB = B<int>`), a template-id spelled otherwise than
    # the debug information spells it (`Out<In<int>>`, `cpp_dec_float<50>`),
    # a bare name two scopes split: each was reported as having no
    # definition while the class was defined and wrapped (boostmultiprecision,
    # eigen, simdjson, 2026-12-11). The entry is now the type the compiler says
    # it names, read off a probe's debug information.
    @testset "the probe's lines: one `spelled<k, T>` per entry, after the unit's own text" begin
        unit = _VR._visible_records_unit_text(["b.hpp"], ["t::IntB", "rn::Out<rn::In<int>>"])
        text = _VR._record_spelling_text(unit, ["t::IntB", "rn::Out<rn::In<int>>"])
        @test startswith(text, unit)                            # the unit as linked, then the probe's lines
        @test occursin("\nnamespace replibuild_force { template <int K, class T> void spelled(T*) {} }\n", text)
        @test occursin("\ntemplate void replibuild_force::spelled<0, t::IntB>(t::IntB*);\n", text)
        @test occursin("\ntemplate void replibuild_force::spelled<1, rn::Out<rn::In<int>>>(rn::Out<rn::In<int>>*);\n", text)
        # The unit that is linked is not changed by any of this.
        @test !occursin("spelled", unit)
    end

    @testset "what each `spelled<k, T>` says T is, read off the IR's debug information" begin
        # Trimmed from clang 23's `-O0 -g -S -emit-llvm` of such a probe.
        ir = raw"""
        define weak_odr dso_local void @_ZN16replibuild_force7spelledILi0EN1t1BIiEEEEvPT0_(ptr noundef %0) #0 comdat !dbg !545 {
        !1 = !DIFile(filename: "b.hpp", directory: "/proj")
        !4 = !DIFile(filename: "/usr/include/c++/16/bits/std_mutex.h", directory: "")
        !11 = !DICompositeType(tag: DW_TAG_enumeration_type, name: "E", scope: !12, file: !1, line: 5, baseType: !13, size: 32, flags: DIFlagEnumClass, elements: !14, identifier: "_ZTSN1t1EE")
        !12 = !DINamespace(name: "t", scope: null)
        !13 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
        !19 = !DINamespace(name: "std", scope: null)
        !69 = distinct !DICompositeType(tag: DW_TAG_class_type, name: "mutex", scope: !19, file: !4, line: 99, size: 320, flags: DIFlagTypePassByReference | DIFlagNonTrivial, elements: !70, identifier: "_ZTSSt5mutex")
        !545 = distinct !DISubprogram(name: "spelled<0, t::B<int> >", linkageName: "_ZN16replibuild_force7spelledILi0EN1t1BIiEEEEvPT0_", scope: !546, file: !1, line: 7, type: !547, spFlags: DISPFlagDefinition, unit: !0, templateParams: !552, retainedNodes: !551)
        !546 = !DINamespace(name: "replibuild_force", scope: null)
        !550 = !DICompositeType(tag: DW_TAG_structure_type, name: "B<int>", scope: !12, file: !1, line: 3, flags: DIFlagFwdDecl | DIFlagNonTrivial, identifier: "_ZTSN1t1BIiEE")
        !552 = !{!553, !554}
        !553 = !DITemplateValueParameter(name: "K", type: !13, value: i32 0)
        !554 = !DITemplateTypeParameter(name: "T", type: !550)
        !558 = distinct !DISubprogram(name: "spelled<1, rn::Out<rn::In<int> > >", linkageName: "_ZN16replibuild_force7spelledILi1EN2rn3OutINS1_2InIiEEEEEEvPT0_", scope: !546, file: !1, line: 7, type: !559, spFlags: DISPFlagDefinition, unit: !0, templateParams: !564, retainedNodes: !551)
        !562 = !DICompositeType(tag: DW_TAG_structure_type, name: "Out<rn::In<int> >", scope: !563, file: !1, line: 6, flags: DIFlagFwdDecl | DIFlagNonTrivial, identifier: "_ZTSN2rn3OutINS_2InIiEEEE")
        !563 = !DINamespace(name: "rn", scope: null)
        !564 = !{!565, !566}
        !565 = !DITemplateValueParameter(name: "K", type: !13, value: i32 1)
        !566 = !DITemplateTypeParameter(name: "T", type: !562)
        !570 = distinct !DISubprogram(name: "spelled<3, t::Outer::Inner>", linkageName: "_ZN16replibuild_force7spelledILi3EN1t5Outer5InnerEEEvPT0_", scope: !546, file: !1, line: 7, type: !571, spFlags: DISPFlagDefinition, unit: !0, templateParams: !576, retainedNodes: !551)
        !574 = !DICompositeType(tag: DW_TAG_structure_type, name: "Inner", scope: !575, file: !1, line: 5, size: 32, flags: DIFlagFwdDecl, identifier: "_ZTSN1t5Outer5InnerE")
        !575 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Outer", scope: !12, file: !1, line: 5, size: 8, flags: DIFlagTypePassByValue, elements: !551, identifier: "_ZTSN1t5OuterE")
        !576 = !{!577, !578}
        !577 = !DITemplateValueParameter(name: "K", type: !13, value: i32 3)
        !578 = !DITemplateTypeParameter(name: "T", type: !574)
        !582 = distinct !DISubprogram(name: "spelled<4, t::E>", linkageName: "_ZN16replibuild_force7spelledILi4EN1t1EEEEvPT0_", scope: !546, file: !1, line: 7, type: !583, spFlags: DISPFlagDefinition, unit: !0, templateParams: !586, retainedNodes: !551)
        !586 = !{!587, !588}
        !587 = !DITemplateValueParameter(name: "K", type: !13, value: i32 4)
        !588 = !DITemplateTypeParameter(name: "T", type: !11)
        !592 = distinct !DISubprogram(name: "spelled<5, std::mutex>", linkageName: "_ZN16replibuild_force7spelledILi5ESt5mutexEEvPT0_", scope: !546, file: !1, line: 7, type: !593, spFlags: DISPFlagDefinition, unit: !0, templateParams: !596, retainedNodes: !551)
        !596 = !{!597, !598}
        !597 = !DITemplateValueParameter(name: "K", type: !13, value: i32 5)
        !598 = !DITemplateTypeParameter(name: "T", type: !69)
        !602 = distinct !DISubprogram(name: "spelled<6, const t::B<int> >", linkageName: "_ZN16replibuild_force7spelledILi6EKN1t1BIiEEEEvPT0_", scope: !546, file: !1, line: 7, type: !603, spFlags: DISPFlagDefinition, unit: !0, templateParams: !607, retainedNodes: !551)
        !606 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !550)
        !607 = !{!608, !609}
        !608 = !DITemplateValueParameter(name: "K", type: !13, value: i32 6)
        !609 = !DITemplateTypeParameter(name: "T", type: !606)
        """
        mktempdir() do dir
            path = joinpath(dir, "probe.ll")
            write(path, replace(ir, r"^ +"m => ""))
            s = _VR._record_spellings(path)
            @test sort!(collect(keys(s))) == [0, 1, 3, 4, 5, 6]    # row 2 (internal linkage) has no subprogram
            @test (s[0]["name"], s[0]["scope"], s[0]["kind"]) == ("B<int>", "t", "record")
            @test s[0]["file"] == joinpath("/proj", "b.hpp")
            # The debug information's own spelling: `> >`, arguments qualified.
            @test (s[1]["name"], s[1]["scope"]) == ("Out<rn::In<int> >", "rn")
            @test (s[3]["name"], s[3]["scope"]) == ("Inner", "t::Outer")
            @test (s[4]["name"], s[4]["kind"]) == ("E", "enum")
            @test (s[5]["name"], s[5]["scope"], s[5]["file"]) == ("mutex", "std", "/usr/include/c++/16/bits/std_mutex.h")
            @test (s[6]["name"], s[6]["scope"]) == ("B<int>", "t")  # through `const`
        end
    end

    @testset "an entry is looked up as the type the compiler says it names" begin
        sd = Dict{String,Any}(
            "B<int>" => Dict{String,Any}("scope" => "t"),
            "Out<rn::In<int> >" => Dict{String,Any}("scope" => "rn"),
            "number<backends::cpp_dec_float<50U, int, void>, (expression_template_option)0>" =>
                Dict{String,Any}("scope" => "boost::multiprecision"),
            # Two classes of one bare name, split by scope (`_scope_shared_names!`).
            "alpha::parser" => Dict{String,Any}("scope" => "", "bare_name" => "parser"),
            "beta::parser" => Dict{String,Any}("scope" => "", "bare_name" => "parser"),
            "Cell" => Dict{String,Any}("scope" => "ints"),
            "__enum__Mode" => Dict{String,Any}("scope" => "t"))
        sp = Dict{String,Any}(
            "t::IntB" => Dict{String,Any}("name" => "B<int>", "scope" => "t", "kind" => "record"),
            "rn::Out<rn::In<int>>" => Dict{String,Any}("name" => "Out<rn::In<int> >", "scope" => "rn", "kind" => "record"),
            "boost::multiprecision::number<backends::cpp_dec_float<50>, et_off>" =>
                Dict{String,Any}("name" => "number<backends::cpp_dec_float<50U, int, void>, (expression_template_option)0>",
                                 "scope" => "boost::multiprecision", "kind" => "record"),
            "alpha::parser" => Dict{String,Any}("name" => "parser", "scope" => "alpha", "kind" => "record"),
            "beta::parser" => Dict{String,Any}("name" => "parser", "scope" => "beta", "kind" => "record"),
            # The bare name is another scope's type: not this one.
            "reals::Cell" => Dict{String,Any}("name" => "Cell", "scope" => "reals", "kind" => "record"),
            "t::Mode" => Dict{String,Any}("name" => "Mode", "scope" => "t", "kind" => "enum"),
            # A class the debug information only declares (constructor homing).
            "t::Homed" => Dict{String,Any}("name" => "Homed", "scope" => "t", "kind" => "record"))
        entries = collect(keys(sp))
        @test sort(_VR._invisible_records(entries, sd; spellings = sp)) == ["reals::Cell", "t::Homed"]
        # The old reading, by the entry's own text, for comparison: every alias
        # and respelled template-id and both split names were "missing".
        @test length(_VR._invisible_records(entries, sd)) == 7
        # An entry the compiler gave no answer for is read as before.
        @test _VR._invisible_records(["vr::Gone", "t::IntB"], sd; spellings = Dict{String,Any}()) == ["vr::Gone", "t::IntB"]
        @test _VR._invisible_records(["B<int>"], sd; spellings = Dict{String,Any}()) == String[]
        # A bare key with no stated scope is taken.
        @test _VR._record_defined(Dict{String,Any}("X" => Dict{String,Any}()),
                                  Dict{String,Any}("name" => "X", "scope" => "q"))
    end

    @testset "nothing listed, or a C project: no unit" begin
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, "[project]\nname = \"vr\"\nroot = \"$(escape_string(dir))\"\n\n[wrap]\nlanguage = \"cpp\"\n")
            files = ["/x/a.cpp"]
            @test _VR.generate_visible_records(_VRC.load_config(toml), files) === files
            write(toml, "[project]\nname = \"vr\"\nroot = \"$(escape_string(dir))\"\n\n[wrap]\nlanguage = \"c\"\n\n" *
                        "[types]\nrecords = [\"S\"]\n")
            # A C project with no entry has no unit either (one with some: below).
            write(toml, replace(read(toml, String), "[\"S\"]" => "[]"))
            cfg = _VRC.load_config(toml)
            @test _VR.generate_visible_records(cfg, files) === files
            @test _VR._report_invisible_records(cfg, joinpath(dir, "no_metadata.json")) == String[]
        end
    end

    # libuv's `union uv_any_handle` (2026-12-31): a C recipe's entries did nothing.
    @testset "a C library: the unit, and what an entry names in the metadata" begin
        text = _VR._visible_c_records_unit_text(["include/uv.h", "<sys/socket.h>"],
                                                ["uv_any_handle", "struct sockaddr_storage"])
        @test occursin("#include \"include/uv.h\"\n#include <sys/socket.h>\n", text)
        # One line an entry, which asks for the complete type and defines
        # nothing another unit could see.
        rows = filter(contains("replibuild_record_"), split(text, '\n'))
        @test length(rows) == 2 && all(startswith("static "), rows)
        @test occursin("struct sockaddr_storage *const", rows[2]) && occursin("sizeof(struct sockaddr_storage)", rows[2])
        @test !_VR._is_generated_force_tu("/x/replibuild_records.c")      # a plain C source of the build

        @test _VR._c_record_name(" union  any_req ") == "any_req" && _VR._c_record_name("any_req_t") == "any_req_t"
        @test _VR._c_record_name("structure") == "structure"
        md = Dict{String,Any}(
            "struct_definitions" => Dict{String,Any}("any_req" => Dict{String,Any}(), "__enum__mode" => Dict{String,Any}()),
            "type_typedefs" => Dict{String,Any}("any_req_t" => Any["any_req"], "mode_t_" => Any["mode"], "gone_t" => Any["gone"],
                "port" => Any[Dict{String,Any}("c_type" => "unsigned short", "julia_type" => "Cushort")]))
        keys_of(e) = _VR._c_record_keys(md, e)
        @test keys_of("any_req") == keys_of("union any_req") == keys_of("any_req_t") == ["any_req"]
        @test keys_of("enum mode") == keys_of("mode_t_") == ["__enum__mode"]
        @test keys_of("port") == String[]                     # a number has no definition, and is described
        @test all(e -> keys_of(e) === nothing, ["gone_t", "int", "struct any_req_t"])
    end

    @testset "a C type of a system header keeps its name and is laid out when asked for" begin
        refs = Dict{String,Any}(
            "1" => Dict{String,Any}("kind" => "struct", "name" => "_G_fpos_t", "decl_file_path" => "/usr/include/a.h"),
            "2" => Dict{String,Any}("kind" => "typedef", "name" => "fpos_t", "target" => "1", "scope_parent" => nothing,
                                    "decl_file_path" => "/usr/include/a.h"))
        @test isempty(_VR._type_typedefs(refs))
        @test _VR._type_typedefs(refs; named = Set(["fpos_t"])) == Dict("fpos_t" => ["_G_fpos_t"])
        @test _VR._named_type_targets(Set(["fpos_t"]), ["1", "2"], refs) == ["_G_fpos_t", "fpos_t"]
        @test _VR._named_type_targets(Set{String}(), ["1", "2"], refs) == String[]
    end

    @testset "refused where no unit is compiled: a [rust] project, an [ingest] one" begin
        mktempdir() do dir
            refused(text) = (t = joinpath(dir, "replibuild.toml"); write(t, "[project]\nname = \"vr\"\n" * text);
                             try _VRC.load_config(t); "" catch e; sprint(showerror, e) end)
            records = "[types]\nrecords = [\"S\"]\n"
            rust = "[rust]\nmanifest = \"Cargo.toml\"\n"
            ingest = "[wrap]\nlanguage = \"c\"\n[ingest]\nlibrary = \"libvr.so\"\nheaders = []\n"
            @test occursin("[types] records names C and C++ types", refused(rust * records))
            @test occursin("[ingest] project builds nothing", refused(ingest * records))
            @test !occursin("[types] records", refused(rust)) && !occursin("[types] records", refused(ingest))
            @test refused("[wrap]\nlanguage = \"c\"\n" * records) == ""
        end
    end

    @testset "surface_types_only keeps a named type and what it holds" begin
        md() = Dict{String,Any}("functions" => Any[], "struct_definitions" => Dict{String,Any}(
            "any_req" => Dict{String,Any}("members" => Any[Dict{String,Any}("name" => "a", "c_type" => "a_req")]),
            "a_req" => Dict{String,Any}("members" => Any[]), "other" => Dict{String,Any}("members" => Any[])))
        kept(; kw...) = (m = md(); RepliBuild.Wrapper._apply_surface_type_filter!(m, String[]; kw...);
                         sort!(collect(keys(m["struct_definitions"]))))
        @test kept() == String[]
        @test kept(named = ["any_req"]) == ["a_req", "any_req"]
    end
end
