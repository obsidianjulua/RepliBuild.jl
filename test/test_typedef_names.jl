#!/usr/bin/env julia
# test/test_typedef_names.jl — a library's types also answer to its typedef
# names (2026-12-31, the Hub's libuv).
#
# DWARF names a struct by its tag, and the wrapper bound that alone:
# `uv_loop_s`, where every C program says `uv_loop_t`. `Compiler._type_typedefs`
# says which typedef names name a record or an enum, every target of each, and
# `Wrapper._typedef_aliases` binds the ones that are free and name one type.
#
# No toolchain: the build's table on synthetic type DIEs and a synthetic dump,
# the aliases on synthetic metadata, then both generators' text for it, the C
# one loaded. The live twin is test_typedef_names_live.jl.
#
# Negative check: make `_type_typedefs` return an empty Dict and "the build's
# table" and "read from a dump" fail; make `_typedef_aliases` return two empty
# lists and the aliases' and both generators' testsets fail.

using Test
using Libdl
using RepliBuild

const _TD_C = RepliBuild.Compiler
const _TD_W = RepliBuild.Wrapper

_td_record(size, members...; kind = "struct", kw...) = merge(Dict{String,Any}(
    "kind" => kind, "byte_size" => string("0x", string(size; base = 16)), "scope" => "", "scopes" => Any[""],
    "members" => Any[Dict{String,Any}("name" => n, "c_type" => ct, "julia_type" => jt, "size" => sz,
                                      "offset" => string("0x", string(off; base = 16)))
                     for (n, ct, jt, off, sz) in members]),
    Dict{String,Any}(String(k) => v for (k, v) in kw))
_td_enum(pairs...) = Dict{String,Any}(
    "kind" => "enum", "julia_type" => "Cuint", "underlying_type" => "unsigned int", "byte_size" => "0x4",
    "scopes" => Any[""], "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in pairs])
_td_fn(name, params, ret) = Dict{String,Any}(
    "name" => name, "mangled" => name, "demangled" => name, "class" => "",
    "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true,
    "has_object_pointer" => false,
    "parameters" => Any[Dict{String,Any}("name" => p[1], "c_type" => p[2], "julia_type" => p[3]) for p in params],
    "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2], "size" => 4))

_td_metadata() = Dict{String,Any}(
    "functions" => Any[
        _td_fn("tick_sum", [("t", "tick_s*", "Ptr{tick_s}")], ("int", "Cint")),
        _td_fn("ghost_is", [("g", "ghost_s*", "Ptr{ghost_s}")], ("int", "Cint")),
        _td_fn("taken", [("x", "int", "Cint")], ("int", "Cint")),
    ],
    "struct_definitions" => Dict{String,Any}(
        "tick_s" => _td_record(8, ("a", "int", "Cint", 0, 4), ("type", "int", "Cint", 4, 4)),
        "taken_s" => _td_record(4, ("t", "int", "Cint", 0, 4)),
        "node_" => _td_record(4, ("n", "int", "Cint", 0, 4)),            # is `node` in Julia
        "Float64" => _td_record(12, ("a", "int", "Cint", 0, 4), ("b", "int", "Cint", 4, 4), ("c", "int", "Cint", 8, 4)),
        "twice" => _td_record(4, ("v", "int", "Cint", 0, 4); conflict = true),
        "__enum__mode_e" => _td_enum("MODE_LOW" => 1, "MODE_TOP" => 9)),
    "type_typedefs" => Dict{String,Any}(
        "tick_t" => Any["tick_s"], "clock_tick" => Any["tick_s"], "ghost_t" => Any["ghost_s"],
        "mode_kind" => Any["mode_e"], "node" => Any["node_"], "Dict" => Any["tick_s"],
        "taken" => Any["taken_s"], "MODE_LOW" => Any["tick_s"],
        "side_t" => Any["taken_s", "tick_s"], "some_t" => Any["", "tick_s"], "twice_t" => Any["twice"],
        "absent_t" => Any["absent_s"], "Vec<int>" => Any["tick_s"]),
    "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}())

function _td_config(language)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "tdnames"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$language"
    [cache]
    enabled = false
    """)
    return RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end

_td_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

@testset "typedef names of types" begin
    @testset "the build's table" begin
        td(name, target; scope = nothing, kw...) = Dict{String,Any}(
            "kind" => "typedef", "name" => name, "target" => target, "scope_parent" => scope,
            (String(k) => v for (k, v) in kw)...)
        q(kind, target) = Dict{String,Any}("kind" => kind, "target" => target)
        refs = Dict{String,Any}(
            "int" => "int",
            "S" => Dict{String,Any}("kind" => "struct", "name" => "s_s", "scope_parent" => nothing),
            "U" => Dict{String,Any}("kind" => "union", "name" => "u_u", "scope_parent" => nothing),
            "E" => Dict{String,Any}("kind" => "enum", "name" => "e_e", "scope_parent" => nothing),
            "A" => Dict{String,Any}("kind" => "struct", "name" => "unknown_struct", "scope_parent" => nothing),
            "ns" => Dict{String,Any}("kind" => "namespace", "name" => "ns", "scope_parent" => nothing),
            "own" => Dict{String,Any}("kind" => "namespace", "name" => "replibuild_force", "scope_parent" => nothing),
            "pS" => q("pointer", "S"), "cS" => q("const", "S"), "vcS" => q("volatile", "cS"),
            "aS" => Dict{String,Any}("kind" => "array", "element_type" => "S", "dimensions" => [1]),
            "t1" => td("s_t", "S"), "t2" => td("chain", "t1"), "t3" => td("cv", "vcS"),
            "t4" => td("u_t", "U"), "t5" => td("e_t", "E"), "t6" => td("in_ns", "S"; scope = "ns"),
            "t7" => td("s_s", "S"),                                   # `typedef struct s_s s_s;`
            "t8" => td("ptr", "pS"), "t9" => td("arr", "aS"), "t10" => td("num", "int"), "t11" => td("nothing", nothing),
            "t12" => td("anon", "A"),
            "t13" => td("in_class", "S"; scope = "S"), "t14" => td("in_function", "S"; scope = missing),
            "t15" => td("ours", "S"; scope = "own"),
            "t16" => td("system", "S"; decl_file_path = "/usr/include/stdio.h"),
            "t17" => td("two", "S"), "t18" => td("two", "U"), "t19" => td("two", "S"),
            "t20" => td("mixed", "S"), "t21" => td("mixed", "int"))
        @test _TD_C._type_typedefs(refs) == Dict(
            "s_t" => ["s_s"], "chain" => ["s_s"], "cv" => ["s_s"], "u_t" => ["u_u"], "e_t" => ["e_e"],
            "in_ns" => ["s_s"], "two" => ["s_s", "u_u"], "mixed" => ["", "s_s"])
    end

    @testset "read from a dump" begin
        dump = """
        Contents of the .debug_info section:

          Compilation Unit @ offset 0:
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_name        : a.c
         <1><20>: Abbrev Number: 2 (DW_TAG_typedef)
            <21>   DW_AT_type        : <0x30>
            <25>   DW_AT_name        : tick_t
         <1><30>: Abbrev Number: 3 (DW_TAG_structure_type)
            <31>   DW_AT_name        : tick_s
            <35>   DW_AT_byte_size   : 4
         <2><40>: Abbrev Number: 4 (DW_TAG_member)
            <41>   DW_AT_name        : a
            <45>   DW_AT_type        : <0x50>
            <49>   DW_AT_data_member_location: 0
         <2><4f>: Abbrev Number: 0
         <1><50>: Abbrev Number: 5 (DW_TAG_base_type)
            <51>   DW_AT_name        : int
            <55>   DW_AT_byte_size   : 4
         <1><60>: Abbrev Number: 6 (DW_TAG_subprogram)
            <61>   DW_AT_name        : f
         <2><70>: Abbrev Number: 2 (DW_TAG_typedef)
            <71>   DW_AT_type        : <0x30>
            <75>   DW_AT_name        : local_t
         <2><7f>: Abbrev Number: 0
         <1><8f>: Abbrev Number: 0
        """
        @test _TD_C.parse_dwarf_dump(dump)[7] == Dict("tick_t" => ["tick_s"])
    end

    @testset "which names are bound" begin
        san = _TD_W._sanitize_c_type_name
        md = _td_metadata()
        emitted = Set(["tick_s", "ghost_s", "mode_e", "node", "taken_s", "twice"])
        taken = union(emitted, ["taken", "MODE_LOW", "old_t"])
        (al, no) = _TD_W._typedef_aliases(md, emitted, taken, Pair{String,String}[], san)
        @test al == ["clock_tick" => "tick_s", "ghost_t" => "ghost_s", "mode_kind" => "mode_e", "tick_t" => "tick_s"]
        why = Dict(no)
        # `node` is the type's own name, `absent_t` names no type here: neither is said.
        @test sort!(collect(keys(why))) == ["Dict", "MODE_LOW", "side_t", "some_t", "taken", "twice_t"]
        @test occursin("something else of that name", why["taken"]) && occursin("`taken_s`", why["taken"])
        @test occursin("Julia's own", why["Dict"])
        @test occursin("`taken_s`, `tick_s`", why["side_t"])
        @test occursin("no struct, union or enum", why["some_t"])
        @test occursin("several different types named `twice`", why["twice_t"])
        # An alias another rule already made is not one more, and not refused.
        md["type_typedefs"] = Dict{String,Any}("old_t" => Any["tick_s"])
        @test _TD_W._typedef_aliases(md, emitted, taken, ["old_t" => "tick_s"], san) == ([], [])
        @test first.(last(_TD_W._typedef_aliases(md, emitted, taken, ["old_t" => "node"], san))) == ["old_t"]
        # Metadata from before the table: `typedef_table` alone binds nothing.
        delete!(md, "type_typedefs")
        md["typedef_table"] = Dict{String,Any}("tick_t" => "tick_s")
        @test _TD_W._typedef_aliases(md, emitted, taken, Pair{String,String}[], san) == ([], [])
        @test _TD_W._typedef_alias_chunk(Pair{String,String}[], "") == ""
    end

    @testset "a type the name screen moves" begin
        md = _td_metadata()
        md["type_typedefs"] = Dict{String,Any}("real_box" => Any["Float64"], "tick_t" => Any["tick_s"])
        _TD_W._rename_record!(md, "Float64", "c_Float64")
        @test md["type_typedefs"] == Dict("real_box" => ["c_Float64"], "tick_t" => ["tick_s"])
    end

    @testset "the C generator" begin
        cfg = _td_config("c")
        md = _td_metadata()
        gen(m) = _TD_W.generate_introspective_module_c(cfg, _td_libref(), m, "TypedefNames",
                                                       _TD_W.create_type_registry(cfg), true; abi = :sysv)
        delete!(md["struct_definitions"], "Float64")                 # the screen's, not the generator's
        code = @test_logs (:info, r"6 typedef name\(s\) of a type are not bound: ") match_mode = :any gen(md)
        @test _TD_W._assert_wrapper_loadable(code, "TypedefNames") === nothing
        ex = Meta.parseall(code)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), ex.args)
        mod = Core.eval(Main, first(e for e in ex.args if e isa Expr && e.head === :module))
        g(n) = Base.invokelatest(getglobal, mod, n)
        has(n) = Base.invokelatest(isdefined, mod, n)
        @test g(:tick_t) === g(:tick_s) && g(:clock_tick) === g(:tick_s)
        @test g(:ghost_t) === g(:ghost_s) && g(:mode_kind) === g(:mode_e)
        @test :tick_t in names(mod) && :ghost_t in names(mod)
        # Everything else keeps its name and its meaning.
        @test g(:taken) isa Function && g(:MODE_LOW) isa g(:mode_e)
        @test g(:Dict) === Base.Dict
        @test !has(:side_t) && !has(:some_t) && !has(:twice_t) && !has(:absent_t)
        # The layout tables answer to both names.
        @test Base.invokelatest(g(:struct_size), :tick_t) == 8
        @test Base.invokelatest(g(:member_offset), :tick_t, :type_) == 4
        @test g(:STRUCT_MEMBER_C_NAMES)[:tick_t] == g(:STRUCT_MEMBER_C_NAMES)[:tick_s]
        @test !haskey(g(:STRUCT_SIZES), :ghost_t)
        # Without the table the text says nothing of typedefs.
        delete!(md, "type_typedefs")
        @test !occursin("typedef", gen(md))
    end

    @testset "the C++ generator" begin
        cfg = _td_config("cpp")
        md = _td_metadata()
        delete!(md["struct_definitions"], "Float64")
        code = first(_TD_W.generate_introspective_module_cpp(cfg, _td_libref(), md, "TypedefNamesCpp",
                                                             _TD_W.create_type_registry(cfg), true))
        for (n, t) in ("tick_t" => "tick_s", "clock_tick" => "tick_s", "ghost_t" => "ghost_s", "mode_kind" => "mode_e")
            @test (n, count(Regex("^const \\Q$n\\E = \\Q$t\\E\$", "m"), code)) == (n, 1)
        end
        for n in ("taken", "side_t", "some_t", "twice_t", "Dict", "node", "absent_t")
            @test (n, occursin(Regex("^const \\Q$n\\E = ", "m"), code)) == (n, false)
        end
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), Meta.parseall(code).args)
    end
end
