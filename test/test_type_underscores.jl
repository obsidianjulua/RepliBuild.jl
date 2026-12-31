#!/usr/bin/env julia
# test/test_type_underscores.jl — types and enumerators whose names differ only
# in underscores keep their own (2026-12-31, the Hub's libuv).
#
# `_sanitize_c_type_name` and `_sanitize_cpp_type_name` collapse a run of
# underscores and strip trailing ones, so `pt_s` and `pt__s` were one Julia
# struct with the larger one's fields, and `EV_READ` and `EV__READ` one
# enumerator name. `_type_name_plan` finds such names, and both sanitizers read
# its answer; a name with no such sibling is what it always was.
#
# No toolchain: the plan and the sanitizers on synthetic metadata, then both
# generators' text for it, the C one loaded.
#
# Negative check: make `_type_name_plan` return empty groups and "the plan",
# "C++ spellings", "constants of unnamed enums" and both generator testsets
# fail; "no sibling" and "enumerator aliases" (a plan written here) pass.

using Test
using Libdl
using RepliBuild

const _TU_W = RepliBuild.Wrapper

_tu_member(name, ct, jt, off, size) = Dict{String,Any}(
    "name" => name, "c_type" => ct, "julia_type" => jt, "offset" => string("0x", string(off; base = 16)), "size" => size)
_tu_record(size, members...; kind = "struct") = Dict{String,Any}(
    "kind" => kind, "byte_size" => string("0x", string(size; base = 16)), "scope" => "", "scopes" => Any[""],
    "members" => Any[members...])
_tu_enum(pairs...) = Dict{String,Any}(
    "kind" => "enum", "julia_type" => "Cuint", "underlying_type" => "unsigned int", "byte_size" => "0x4",
    "scopes" => Any[""], "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in pairs])
_tu_fn(name, params, ret) = Dict{String,Any}(
    "name" => name, "mangled" => name, "demangled" => name, "class" => "",
    "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true,
    "has_object_pointer" => false,
    "parameters" => Any[Dict{String,Any}("name" => p[1], "c_type" => p[2], "julia_type" => p[3]) for p in params],
    "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))

_tu_metadata() = Dict{String,Any}(
    "functions" => Any[
        _tu_fn("pt_get", [("p", "pt_s", "pt_s")], ("double", "Cdouble")),
        _tu_fn("pt_get_in", [("p", "pt__s", "pt__s")], ("int", "Cint")),
        _tu_fn("op_kind", [("h", "op__q*", "Ptr{op__q}"), ("e", "md__e", "md__e")], ("md_e", "md_e")),
    ],
    "struct_definitions" => Dict{String,Any}(
        "pt_s" => _tu_record(8, _tu_member("d", "double", "Cdouble", 0, 8)),
        "pt__s" => _tu_record(12, _tu_member("i", "int", "Cint", 0, 4), _tu_member("j", "int", "Cint", 4, 4),
                              _tu_member("k", "int", "Cint", 8, 4)),
        "op_q" => _tu_record(8, _tu_member("d", "double", "Cdouble", 0, 8)),      # `op__q` is only declared
        "mix_s" => _tu_record(8, _tu_member("d", "double", "Cdouble", 0, 8)),     # beside an enum
        "__enum__mix__s" => _tu_enum("MIX_A" => 2, "MIX_B" => 90),
        "tie__a" => _tu_record(4, _tu_member("i", "int", "Cint", 0, 4)),
        "tie_a_" => _tu_record(8, _tu_member("d", "double", "Cdouble", 0, 8)),
        "lone__s" => _tu_record(4, _tu_member("v", "int", "Cint", 0, 4)),
        "__enum__md_e" => _tu_enum("MD_LOW" => 1, "MD_TOP" => 9),
        "__enum__md__e" => _tu_enum("MD_IN" => 100, "MD_OUT" => 300),
        "__enum__ev" => _tu_enum("EV_READ" => 3, "EV_STOP" => 8),
        "__enum__ev_in" => _tu_enum("EV__READ" => 100, "EV_HALT" => 230),
        "__enum__one" => _tu_enum("ONE__X" => 5, "ONE_X" => 1),
        "__enum__solo__e" => _tu_enum("SOLO__A" => 4, "SOLO_B_" => 7),
    ),
    "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}())

function _tu_config(language)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "typeunder"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$language"
    [cache]
    enabled = false
    """)
    return RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end

_tu_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

@testset "types that differ only in underscores" begin
    plan(names; language = :c, kw...) = _TU_W._type_name_plan(
        merge(Dict{String,Any}("struct_definitions" => Dict{String,Any}(n => Dict{String,Any}() for n in names)),
              Dict{String,Any}(String(k) => v for (k, v) in kw)), language)
    named(names; language = :c, kw...) = _TU_W.with_type_names(plan(names; language, kw...)) do
        s = _TU_W._type_sanitizer(language)
        Dict(n => s(n) for n in names)
    end

    @testset "with no plan, both sanitizers are what they were" begin
        for s in (_TU_W._sanitize_c_type_name, _TU_W._sanitize_cpp_type_name)
            @test s.(["pt__s", "tie_a_", "__x", "_", "__", "end", "end_", "9a", "a b"]) ==
                  ["pt_s", "tie_a", "_x", "c__", "c__", "c_end", "c_end", "_9a", "a_b"]
        end
        @test _TU_W._sanitize_cpp_type_name("ns::Box<ns::_T, 2>") == "ns_Box_ns_T_2"
        @test _TU_W._sanitize_cpp_type_name("Type_") == "c_Type"
        @test _TU_W._TYPE_NAMES[] === nothing
    end

    @testset "the plan" begin
        for language in (:c, :cpp)
            n = named(["pt_s", "pt__s", "pt_s_", "tie__a", "tie_a_", "lone__s", "__x", "_x", "_", "__", "end", "end_"];
                      language)
            @test (n["pt_s"], n["pt__s"], n["pt_s_"]) == ("pt_s", "pt__s", "pt_s_")
            @test (n["tie__a"], n["tie_a_"]) == ("tie__a", "tie_a_")       # neither is `tie_a`
            @test n["lone__s"] == "lone_s"                                  # no sibling
            @test (n["_x"], n["__x"]) == ("_x", "__x")
            @test (n["_"], n["__"]) == ("c__", "c___")                      # `_` alone names nothing in Julia
            @test (n["end"], n["end_"]) == ("c_end", "end_")
            @test allunique(values(n))
            @test all(Base.isidentifier, values(n))
            # A name it gave is sanitized again on its way into the text.
            p = plan(collect(keys(n)); language)
            s = _TU_W._type_sanitizer(language)
            @test _TU_W.with_type_names(() -> all(v -> s(v) == v, values(n)), p)
        end
        # Records and enums are one kind of name in Julia; enumerators another.
        n = _TU_W.with_type_names(plan(["pt__s", "__enum__pt_s"])) do
            (_TU_W._sanitize_c_type_name("pt__s"), _TU_W._sanitize_enumerator(:c, "pt__s"))
        end
        @test n == ("pt__s", "pt_s")
        # Every place a type is named counts: a parameter's handle, an array of
        # pointers in a record, a global, an enum of a header.
        @test haskey(plan(["op_q"]; functions = Any[_tu_fn("f", [("h", "op__q*", "Ptr{op__q}")], ("void", "Cvoid"))]).split[:type], "op_q")
        @test haskey(plan(["op_q"]; globals = Dict{String,Any}("g" => Dict{String,Any}("julia_type" => "NTuple{4, Ptr{op__q}}"))).split[:type], "op_q")
        @test haskey(plan(["op_q"]; header_enums = Dict{String,Any}("op__q" => ["A" => 1])).split[:type], "op_q")
        # A C scalar's spelling is no type of the library.
        @test isempty(plan(["Cint_"]; functions = Any[_tu_fn("f", [("h", "int", "Cint")], ("int", "Cint"))]).split[:type])
    end

    @testset "unnamed aggregates of two C records" begin
        n = named(["in_s", "in__s", "in_s::in_s_v", "in__s::in_s_v"])
        @test (n["in_s::in_s_v"], n["in__s::in_s_v"]) == ("in_s_in_s_v", "in__s_in_s_v")
        # Each record holds its own, defined first (`struct { … } v;` in both).
        defs = Dict{String,Any}()
        for (r, jt, ct) in (("in_s", "Cint", "int"), ("in__s", "Cfloat", "float"))
            defs[r] = _tu_record(4, _tu_member("v", "$r::in_s_v", "$r::in_s_v", 0, 4))
            defs["$r::in_s_v"] = _tu_record(4, _tu_member("a", ct, jt, 0, 4))
        end
        cfg = _tu_config("c")
        code = _TU_W.generate_introspective_module_c(
            cfg, _tu_libref(), Dict{String,Any}("functions" => Any[], "struct_definitions" => defs), "TypeUnderIn",
            _TU_W.create_type_registry(cfg), true; abi = :sysv)
        @test occursin("\nstruct in_s\n    v::in_s_in_s_v\nend", code)
        @test occursin("\nstruct in__s\n    v::in__s_in_s_v\nend", code)
        @test occursin("\nstruct in__s_in_s_v\n    a::Cfloat\nend", code)
    end

    @testset "C++ spellings" begin
        n = named(["Box<pt_s>", "Box<pt__s>", "ns::_Tag", "ns::Tag", "ns_Tag"]; language = :cpp)
        @test (n["Box<pt_s>"], n["Box<pt__s>"]) == ("Box_pt_s", "Box_pt__s")
        @test (n["ns::_Tag"], n["ns::Tag"]) == ("ns__Tag", "ns_Tag")
        # One template at two nesting depths is one type, as before.
        m = plan(["Matrix<double, -1, -1> >", "Matrix<double, -1, -1> > >"]; language = :cpp)
        @test isempty(m.split[:type])
        # The receiver's class is spelled as its struct is.
        recv(cls) = _TU_W.with_type_names(() -> _TU_W._cpp_this_param(cls, "get", ["Cell", "Cell_"])["julia_type"],
                                          plan(["Cell", "Cell_"]; language = :cpp))
        @test (recv("tw::Cell"), recv("tw::Cell_")) == ("Ptr{Cell}", "Ptr{Cell_}")
    end

    @testset "no sibling: nothing is planned" begin
        md = Dict{String,Any}("struct_definitions" => Dict{String,Any}(
            "lone__s" => _tu_record(4, _tu_member("v", "node_*", "Ptr{node_}", 0, 8)), "node_" => _tu_record(4),
            "__enum__solo__e" => _tu_enum("SOLO__A" => 4, "SOLO_B_" => 7)))
        for language in (:c, :cpp)
            @test all(isempty, values(_TU_W._type_name_plan(md, language).split))
        end
        @test all(isempty, values(_TU_W._type_name_plan(Dict{String,Any}(), :c).split))
    end

    @testset "enumerator aliases" begin
        E(name, ms...) = _TU_W._PendingEnum(name, "", "Cuint", Pair{String,Any}[ms...])
        function al(chunks, taken = String[])
            p = _TU_W._TypeNamePlan(Dict(:type => Dict{String,Vector{String}}(),
                                         :enumerator => Dict("A_X" => ["A_X", "A__X"], "T_Y" => ["T_Y_", "T__Y"])))
            return _TU_W.with_type_names(p) do
                finals = last(_TU_W._render_enum_chunks(chunks, Dict{String,Symbol}(t => :function for t in taken)))
                _TU_W._underscore_enumerator_aliases(chunks, finals, taken, :c)
            end
        end
        @test al([E("a", "A_X" => 1), E("b", "A__X" => 2)]) == ["a_A_X" => "A_X", "b_A_X" => "A__X"]
        # In one enum nothing was prefixed.
        @test isempty(al([E("a", "A_X" => 1, "A__X" => 2)]))
        # A function has the shared name: it was prefixed, and one still is.
        @test al([E("a", "A__X" => 2)], ["A_X"]) == ["a_A_X" => "A__X"]
        # Two members of one enum had the old name: the one spelled so, or none.
        @test al([E("a", "A__X" => 2, "A_X" => 1), E("b", "A__X" => 3)]) == ["a_A_X" => "A_X", "b_A_X" => "b_A__X"]
        @test isempty(al([E("a", "T__Y" => 2, "T_Y_" => 1)]))
        # A name something else has is that thing's.
        @test al([E("a", "A_X" => 1), E("b", "A__X" => 2)], ["b_A_X"]) == ["a_A_X" => "A_X"]
    end

    @testset "constants of unnamed enums in classes" begin
        # `A::kA_` was `A_kA`; with a `kA` in another class it is `A_kA_` too.
        defs = Dict{String,Any}(
            "A" => Dict{String,Any}("anon_enum_constants" => Any[Any["kA_", "Cint", "1"], Any["lone_", "Cint", "7"]]),
            "B" => Dict{String,Any}("anon_enum_constants" => Any[Any["kA", "Cint", "2"]]),
            "C" => Dict{String,Any}("anon_enum_constants" => Any[Any["kA", "Cint", "2"], Any["kA_", "Cint", "3"]]))
        md = Dict{String,Any}("struct_definitions" => defs)
        text = _TU_W.with_type_names(md, :cpp) do
            _TU_W._anon_enum_constants_chunk(_TU_W._class_anon_enum_constants(defs), Dict{String,Symbol}(), Any[],
                                             Dict{String,Vector{String}}(), _TU_W._sanitize_cpp_type_name;
                                             enumerator = n -> _TU_W._sanitize_enumerator(:cpp, n))
        end
        for l in ("A_kA_ = Cint(1)", "A_kA = A_kA_", "B_kA = Cint(2)", "C_kA = Cint(2)", "C_kA_ = Cint(3)",
                  "kA = Cint(2)", "A_lone = Cint(7)", "lone = Cint(7)")
            @test (l, count(Regex("^const \\Q$l\\E\$", "m"), text)) == (l, 1)
        end
        @test count(r"^const "m, text) == 8                 # `kA_` has two values: bound under its classes alone
    end

    @testset "the C generator" begin
        cfg = _tu_config("c")
        code = @test_logs (:info, r"5 set\(s\) of type names.*nothing is `tie_a`") (:info, r"2 set\(s\) of enumerator names") match_mode = :any begin
            _TU_W.generate_introspective_module_c(cfg, _tu_libref(), _tu_metadata(), "TypeUnder",
                                                  _TU_W.create_type_registry(cfg), true; abi = :sysv)
        end
        @test _TU_W._assert_wrapper_loadable(code, "TypeUnder") === nothing
        ex = Meta.parseall(code)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), ex.args)
        mod = Core.eval(Main, first(e for e in ex.args if e isa Expr && e.head === :module))
        g(n) = Base.invokelatest(getglobal, mod, n)
        has(n) = Base.invokelatest(isdefined, mod, n)
        @test fieldnames(g(:pt_s)) == (:d,)
        @test fieldnames(g(:pt__s)) == (:i, :j, :k)
        @test (Base.invokelatest(g(:struct_size), :pt_s), Base.invokelatest(g(:struct_size), :pt__s)) == (8, 12)
        @test Base.invokelatest(g(:member_offset), :pt__s, :k) == 8
        @test occursin("ccall((:pt_get, LIBRARY_PATH), Cdouble, (pt_s,)", code)
        @test occursin("ccall((:pt_get_in, LIBRARY_PATH), Cint, (pt__s,)", code)
        @test occursin("(Ptr{op__q}, md__e,)", code)
        @test fieldcount(g(:op__q)) == 0 && fieldnames(g(:op_q)) == (:d,)
        @test !has(:tie_a) && has(:tie__a) && has(:tie_a_)
        @test Int(g(:EV_READ)) == 3 && Int(g(:EV__READ)) == 100
        @test Int(g(:ONE_X)) == 1 && Int(g(:ONE__X)) == 5
        @test g(:ev_EV_READ) === g(:EV_READ) && g(:ev_in_EV_READ) === g(:EV__READ)
        # With an enum in the set, the name screen had moved both off the name.
        @test g(:c_md_e) === g(:md__e) && g(:c_c_md_e) === g(:md_e)
        @test g(:c_mix_s) === g(:mix__s) && g(:c_c_mix_s) === g(:mix_s)
        @test Base.invokelatest(g(:struct_size), :c_c_mix_s) == 8
        @test !has(:c_pt_s) && !has(:c_tie_a)                  # two records were one struct
        # No sibling: the names every wrapper had.
        @test has(:lone_s) && !has(:lone__s) && has(:SOLO_A) && !has(:SOLO__A) && has(:SOLO_B)
        @test g(:solo__e) === g(:solo_e)                       # the alias `_legacy_enum_type_aliases` keeps
    end

    @testset "the C++ generator" begin
        cfg = _tu_config("cpp")
        out = _TU_W.generate_introspective_module_cpp(cfg, _tu_libref(), _tu_metadata(), "TypeUnderCpp",
                                                      _TU_W.create_type_registry(cfg), true)
        code = first(out)
        for n in ("pt_s", "pt__s", "op_q", "op__q", "tie__a", "tie_a_", "lone_s")
            # Declared once, whatever follows the name: fields, `end`, or the supertype of a
            # class the library only declares.
            @test (n, count(Regex("^struct \\Q$n\\E(?:\$| end\$| <: )", "m"), code)) == (n, 1)
        end
        for n in ("md_e", "md__e", "solo_e")
            @test (n, count(Regex("^primitive type \\Q$n\\E <:", "m"), code)) == (n, 1)
        end
        @test occursin(r"^    :pt_s => 8,$"m, code) && occursin(r"^    :pt__s => 12,$"m, code)
        @test occursin(r"^const EV__READ = ev_in\(100\)$"m, code)
        @test occursin(r"^const ev_in_EV_READ = EV__READ$"m, code)
        @test occursin(r"^const c_md_e = md__e$"m, code) && occursin(r"^const c_c_mix_s = mix_s$"m, code)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), Meta.parseall(code).args)
    end
end
