#!/usr/bin/env julia
# test/test_typedef_values.jl — a library's typedef names of numbers and
# pointers (2026-12-31, the Hub's libuv: `uv_thread_t`, `uv_file`).
#
# `Compiler._type_typedefs` states every target of a typedef name, one that is
# no record or enum as the C and Julia type of a parameter of it, and
# `Wrapper._typedef_aliases` binds the name to the type the generator's own
# `ccall`s declare (`_typedef_value_type`). The names of records and enums are
# test_typedef_names.jl's.
#
# No toolchain: the build's table on synthetic DIEs and a synthetic dump, the
# decision on synthetic metadata, then both generators' text, the C one loaded.
# The live twin is test_typedef_values_live.jl.
#
# Negative check: make `_typedef_value_type` return `nothing` and all but the
# build's testsets fail; drop the `other` argument in `parse_dwarf_dump` and
# "read from a dump" fails.

using Test
using Libdl
using RepliBuild

const _TV_C = RepliBuild.Compiler
const _TV_W = RepliBuild.Wrapper

_tv(c, j) = Dict{String,Any}("c_type" => c, "julia_type" => j)
_tv_record(; kw...) = merge(Dict{String,Any}(
    "kind" => "struct", "byte_size" => "0x4", "scope" => "", "scopes" => Any[""],
    "members" => Any[Dict{String,Any}("name" => "a", "c_type" => "int", "julia_type" => "Cint", "size" => 4,
                                      "offset" => "0x0")]), Dict{String,Any}(String(k) => v for (k, v) in kw))
_tv_fn(name, params) = Dict{String,Any}(
    "name" => name, "mangled" => name, "demangled" => name, "class" => "",
    "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true,
    "has_object_pointer" => false,
    "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
    "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))

const _TV_BOUND = ["any_t" => "Ptr{Cvoid}", "byte_t" => "UInt8", "char_t" => "Cchar", "file_t" => "Cint",
                   "flag_t" => "Bool", "gone_ptr" => "Ptr{Cvoid}", "node_ptr" => "Ptr{node}",
                   "node_ptrs" => "Ptr{Ptr{node}}", "real_t" => "Cdouble",
                   "text_t" => "Ptr{UInt8}", "thread_t" => "Culong"]
_tv_table() = Dict{String,Any}(
    "thread_t" => Any[_tv("unsigned long", "Culong")], "file_t" => Any[_tv("const int", "Cint")],
    "real_t" => Any[_tv("double", "Cdouble")], "flag_t" => Any[_tv("_Bool", "Bool")],
    "char_t" => Any[_tv("char", "UInt8")], "byte_t" => Any[_tv("unsigned char", "UInt8")],
    "node_ptr" => Any[_tv("node*", "Ptr{node}")], "node_ptrs" => Any[_tv("node**", "Ptr{Ptr{node}}")],
    "gone_ptr" => Any[_tv("gone*", "Ptr{gone}")],
    "any_t" => Any[_tv("void*", "Ptr{Cvoid}")], "text_t" => Any[_tv("const char*", "Ptr{UInt8}")],
    # No number and no pointer to data.
    "call_t" => Any[_tv("function_ptr(int; int)*", "Ptr{Cvoid}")], "fn_t" => Any[_tv("function_ptr(int; int)", "Ptr{Cvoid}")],
    "arr_t" => Any[_tv("int[4]", "NTuple{4, Cint}")], "nothing_t" => Any[_tv("void", "Cvoid")],
    "ld_t" => Any[_tv("long double", "Any")], "cld_t" => Any[_tv("complex long double", "ComplexF64")],
    "ref_t" => Any[_tv("int&", "Ref{Cint}")],
    # Names something else has, and Julia's.
    "taken" => Any[_tv("int", "Cint")], "Dict" => Any[_tv("int", "Cint")], "Float64" => Any[_tv("double", "Cdouble")],
    "Float32" => Any[_tv("double", "Cdouble")],
    # Several targets.
    "two_t" => Any[_tv("double", "Cdouble"), _tv("int", "Cint")], "mixed_t" => Any["node", _tv("int", "Cint")],
    "half_t" => Any[_tv("int", "Cint"), _tv("int[4]", "NTuple{4, Cint}")], "odd_t" => Any["", _tv("int", "Cint")],
    "either_ptr" => Any[_tv("gone*", "Ptr{gone}"), _tv("lost*", "Ptr{lost}")],
    # A record's own name, a number in another file: the record has it.
    "node" => Any["node", _tv("int", "Cint")])
const _TV_REFUSED = ["Dict", "Float32", "either_ptr", "half_t", "mixed_t", "odd_t", "taken", "two_t"]

_tv_metadata() = Dict{String,Any}(
    "functions" => Any[_tv_fn("node_open", [("t", "unsigned long*", "Ptr{Culong}"), ("n", "node*", "Ptr{node}")]),
                       _tv_fn("taken", [("x", "int", "Cint")])],
    "struct_definitions" => Dict{String,Any}("node" => _tv_record()),
    "type_typedefs" => _tv_table(), "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}())

function _tv_config(language)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "tdvalues"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$language"
    [cache]
    enabled = false
    """)
    return RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end

_tv_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

@testset "typedef names of numbers and pointers" begin
    @testset "the build's table" begin
        td(name, target; kw...) = Dict{String,Any}("kind" => "typedef", "name" => name, "target" => target,
                                                   "scope_parent" => nothing, (String(k) => v for (k, v) in kw)...)
        refs = Dict{String,Any}(
            "int" => "int", "S" => Dict{String,Any}("kind" => "struct", "name" => "s_s", "scope_parent" => nothing),
            "t1" => td("file_t", "int"), "t2" => td("both", "int"), "t3" => td("both", "S"),
            "t4" => td("system", "int"; decl_file_path = "/usr/include/stdio.h"),
            "t5" => td("in_class", "int"; scope_parent = "S"), "t6" => td("uint32_t", "int"), "t7" => td("odd", nothing))
        other(off) = off == "t6" ? ("uint32_t", "UInt32") : off == "t7" ? nothing : ("int", "Cint")
        @test _TV_C._type_typedefs(refs, other) == Dict(
            "file_t" => [_tv("int", "Cint")], "both" => ["s_s", _tv("int", "Cint")])
    end

    @testset "read from a dump" begin
        dump = """
        Contents of the .debug_info section:

          Compilation Unit @ offset 0:
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_name        : a.c
         <1><20>: Abbrev Number: 2 (DW_TAG_typedef)
            <21>   DW_AT_type        : <0x50>
            <25>   DW_AT_name        : file_t
         <1><28>: Abbrev Number: 2 (DW_TAG_typedef)
            <29>   DW_AT_type        : <0x20>
            <2d>   DW_AT_name        : other_file_t
         <1><30>: Abbrev Number: 2 (DW_TAG_typedef)
            <31>   DW_AT_type        : <0x40>
            <35>   DW_AT_name        : file_ptr
         <1><40>: Abbrev Number: 3 (DW_TAG_pointer_type)
            <41>   DW_AT_type        : <0x50>
         <1><50>: Abbrev Number: 5 (DW_TAG_base_type)
            <51>   DW_AT_name        : int
            <55>   DW_AT_byte_size   : 4
         <1><5f>: Abbrev Number: 0
        """
        @test _TV_C.parse_dwarf_dump(dump)[7] == Dict(
            "file_t" => [_tv("int", "Cint")], "other_file_t" => [_tv("int", "Cint")],
            "file_ptr" => [_tv("int*", "Ptr{Cint}")])
    end

    @testset "which names are bound" begin
        md = _tv_metadata()
        pt(j, c) = _TV_W._char_param_ctype(j, c)
        decide(m) = _TV_W._typedef_aliases(m, Set(["node"]), Set(["node", "taken"]), Pair{String,String}[],
                                           _TV_W._sanitize_c_type_name, pt)
        (al, no) = decide(md)
        @test al == _TV_BOUND
        why = Dict(no)
        @test sort!(collect(keys(why))) == _TV_REFUSED
        @test occursin("`double`, `int`", why["two_t"]) && occursin("`node`, `int`", why["mixed_t"])
        @test occursin("something else of that name", why["taken"]) && occursin("`Cint`", why["taken"])
        @test occursin("Julia's own", why["Dict"]) && occursin("Julia's own", why["Float32"])
        # Two C types that are one Julia type here are no two meanings.
        md["type_typedefs"] = Dict{String,Any}("off_t2" => Any[_tv("long", "Clong"), _tv("long long", "Clonglong")])
        (al, no) = decide(md)
        @test Clong === Clonglong ? (al, no) == (["off_t2" => "Clong"], []) : (isempty(al) && length(no) == 1)
    end

    @testset "a type the name screen moves" begin
        md = _tv_metadata()
        md["struct_definitions"]["Cint"] = _tv_record()
        md["type_typedefs"] = Dict{String,Any}("box_ptr" => Any[_tv("Cint*", "Ptr{Cint}")], "file_ptr" => Any[_tv("int*", "Ptr{Cint}")])
        _TV_W._rename_record!(md, "Cint", "c_Cint")
        @test md["type_typedefs"] == Dict("box_ptr" => [_tv("c_Cint*", "Ptr{c_Cint}")], "file_ptr" => [_tv("int*", "Ptr{Cint}")])
    end

    @testset "the C generator" begin
        cfg = _tv_config("c")
        md = _tv_metadata()
        gen(m) = _TV_W.generate_introspective_module_c(cfg, _tv_libref(), m, "TypedefValues",
                                                       _TV_W.create_type_registry(cfg), true; abi = :sysv)
        code = gen(md)
        @test _TV_W._assert_wrapper_loadable(code, "TypedefValues") === nothing
        ex = Meta.parseall(code)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), ex.args)
        mod = Core.eval(Main, first(e for e in ex.args if e isa Expr && e.head === :module))
        g(n) = Base.invokelatest(getglobal, mod, n)
        for (n, t) in _TV_BOUND
            @test (n, g(Symbol(n)) === Core.eval(mod, Meta.parse(t))) == (n, true)
            @test (n, Symbol(n) in names(mod)) == (n, true)
        end
        for n in setdiff(keys(_tv_table()), first.(_TV_BOUND), ("Dict", "Float32", "Float64", "taken", "node"))
            @test (n, Base.invokelatest(isdefined, mod, Symbol(n))) == (n, false)
        end
        @test g(:taken) isa Function && g(:Dict) === Base.Dict && g(:Float32) === Base.Float32
        # Numbers have no layout: the tables are not asked for one.
        @test !haskey(g(:STRUCT_SIZES), :file_t)
        delete!(md, "type_typedefs")
        @test !occursin("typedef", gen(md))
    end

    @testset "the C++ generator" begin
        cfg = _tv_config("cpp")
        code = first(_TV_W.generate_introspective_module_cpp(cfg, _tv_libref(), _tv_metadata(), "TypedefValuesCpp",
                                                             _TV_W.create_type_registry(cfg), true))
        for (n, t) in _TV_BOUND
            @test (n, count(Regex("^const \\Q$n\\E = \\Q$t\\E\$", "m"), code)) == (n, 1)
        end
        for n in setdiff(keys(_tv_table()), first.(_TV_BOUND))
            @test (n, occursin(Regex("^const \\Q$n\\E = ", "m"), code)) == (n, false)
        end
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), Meta.parseall(code).args)
    end
end
