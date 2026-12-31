#!/usr/bin/env julia
# test/test_closure_names.jl — no Julia name holds the directory of the build
# (2026-12-31, the Hub's llama.cpp).
#
# clang spells a type with no name by its place, `(lambda at <file>:<line>:<col>)`,
# and a record is keyed by that spelling: a closure called by the first typedef
# that names it, a class template over one, the closure such a template holds.
# `_drop_unnamed_type_records!` takes the ones nothing exported reaches, and both
# type sanitizers spell the rest without the directory (`_planned_name`,
# `_place_files`). test_closure_names_live.jl builds a library in two places.
#
# Negative check: `_without_directories(name, …) = String(name)` fails "without
# the directory", "two files of one name" and "the build's name";
# `_drop_unnamed_type_records!(…) = 0` fails "what nothing reaches".

using Test
using RepliBuild

const _CN = RepliBuild
const _CN_W = RepliBuild.Wrapper

_cn_rec(members...; extra...) = Dict{String,Any}("kind" => "class", "byte_size" => "0x4",
    "members" => Any[Dict{String,Any}("name" => n, "c_type" => ct, "julia_type" => ct, "offset" => "0x0", "size" => 4)
                     for (n, ct) in members], (string(k) => v for (k, v) in extra)...)
_cn_fn(name, ct) = Dict{String,Any}("name" => name, "mangled" => name, "demangled" => name, "class" => "",
    "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"),
    "parameters" => Any[Dict{String,Any}("name" => "g", "c_type" => ct, "julia_type" => ct)])

@testset "A Julia name does not hold the directory of the build" begin
    at(file, l = 3) = "(lambda at $file:$l:7)"

    @testset "without the directory" begin
        for s in (_CN_W._sanitize_cpp_type_name, _CN_W._sanitize_c_type_name)
            @test s("Guard<$(at("/home/a/x.cpp"))>") == s("Guard<$(at("/srv/b c (2)/x.cpp"))>")
            @test !occursin("home", s("P<$(at("/home/a/x.cpp")), $(at("/home/a/y.h", 9)) &>"))
            @test s("Holder<(unnamed struct at /home/a/x.cpp:1:2)>") == s("Holder<(unnamed struct at x.cpp:1:2)>")
        end
        @test _CN_W._sanitize_cpp_type_name("Guard<$(at("/home/a/x.cpp"))>") == "Guard_lambda_at_x_cpp_3_7"
        # Lambdas told apart by line stay apart; a name with no place is untouched.
        @test _CN_W._sanitize_cpp_type_name(at("/a/x.cpp", 3)) != _CN_W._sanitize_cpp_type_name(at("/a/x.cpp", 4))
        @test _CN._without_directories("std::vector<ns::A *>") == "std::vector<ns::A *>"
        @test !_CN._names_unnamed_type("(lambda in f)") && !_CN._names_unnamed_type("lambda_at")
    end

    @testset "two files of one name" begin
        planned(root) = begin
            ks = ["G<$(at("$root/src/util.cpp"))>", "G<$(at("$root/src/sub/util.cpp"))>", "G<$(at("$root/src/one.cpp"))>"]
            md = Dict{String,Any}("struct_definitions" => Dict{String,Any}(k => _cn_rec("f" => "int") for k in ks))
            _CN_W.with_type_names(() -> _CN_W._sanitize_cpp_type_name.(ks), md, :cpp)
        end
        ns = planned("/home/a")
        @test allunique(ns)
        @test ns == planned("/srv/elsewhere/b")
        @test ns[3] == "G_lambda_at_one_cpp_3_7"
        @test isempty(_CN._place_files([at("/a/x.cpp"), at("/a/x.cpp", 9), at("/a/y.cpp"), "int"]))
    end

    @testset "what nothing reaches" begin
        closure = "type<$(at("/r/x.cpp")), $(at("/r/x.cpp")) &>"
        dead, live = "Guard<$(at("/r/x.cpp", 20))>", "Guard<$(at("/r/x.h", 30))>"
        md = Dict{String,Any}("functions" => Any[_cn_fn("run", live)], "struct_definitions" => Dict{String,Any}(
            closure => _cn_rec(),
            dead => _cn_rec("f" => "Guard_lambda_at_x_cpp_20_7_f"; base_classes = Any[Dict{String,Any}("type" => "Base")]),
            "Guard_lambda_at_x_cpp_20_7_f" => _cn_rec("k" => "int"; anonymous = true),
            live => _cn_rec("f" => "Guard_lambda_at_x_h_30_7_f"),
            "Guard_lambda_at_x_h_30_7_f" => _cn_rec("k" => "int"; anonymous = true),
            # Reached by nothing, and not of this kind.
            "Base" => _cn_rec("n" => "int"), "Plain" => _cn_rec("n" => "int"),
            "my_lambda_at_home" => _cn_rec("n" => "int"),
            "__enum__Id<(unnamed enum at /r/x.h:1:1)>" => Dict{String,Any}("enumerators" => Any[])))
        @test _CN_W._drop_unnamed_type_records!(md) == 3
        sd = md["struct_definitions"]
        @test !haskey(sd, closure) && !haskey(sd, dead) && !haskey(sd, "Guard_lambda_at_x_cpp_20_7_f")
        @test haskey(sd, live) && haskey(sd, "Guard_lambda_at_x_h_30_7_f")
        @test all(k -> haskey(sd, k), ("Base", "Plain", "my_lambda_at_home", "__enum__Id<(unnamed enum at /r/x.h:1:1)>"))
        # What may delete a Base still knows that a class derives from it.
        @test "Base" in md["graph_subclassed"]
        @test _CN_W._drop_unnamed_type_records!(md) == 0
        @test _CN_W._drop_unnamed_type_records!(Dict{String,Any}()) == 0
    end

    @testset "the build's name for the closure a template holds" begin
        dump(dir) = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_name        : x.cpp
         <1><20>: Abbrev Number: 2 (DW_TAG_base_type)
            <21>   DW_AT_name        : int
            <22>   DW_AT_encoding    : 5\t(signed)
            <23>   DW_AT_byte_size   : 4
         <1><30>: Abbrev Number: 3 (DW_TAG_structure_type)
            <31>   DW_AT_name        : Guard<(lambda at $dir/x.cpp:3:7)>
            <32>   DW_AT_byte_size   : 4
         <2><38>: Abbrev Number: 4 (DW_TAG_member)
            <39>   DW_AT_name        : f
            <3a>   DW_AT_type        : <0x50>
            <3b>   DW_AT_data_member_location: 0
         <2><3f>: Abbrev Number: 0
         <1><50>: Abbrev Number: 5 (DW_TAG_class_type)
            <51>   DW_AT_byte_size   : 4
         <2><58>: Abbrev Number: 4 (DW_TAG_member)
            <59>   DW_AT_name        : k
            <5a>   DW_AT_type        : <0x20>
            <5b>   DW_AT_data_member_location: 0
         <2><5f>: Abbrev Number: 0
         <1><60>: Abbrev Number: 0
        """
        for dir in ("/home/a", "/srv/b")
            sd = _CN.Compiler.parse_dwarf_dump(dump(dir))[2]
            @test haskey(sd, "Guard<(lambda at $dir/x.cpp:3:7)>")
            @test haskey(sd, "Guard_lambda_at_x_cpp_3_7_f")
        end
    end
end
