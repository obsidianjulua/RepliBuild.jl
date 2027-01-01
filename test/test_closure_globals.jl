#!/usr/bin/env julia
# test/test_closure_globals.jl — the accessor of a variable over a type with no
# name does not hold the directory of the build (2026-12-31, the Hub's
# concurrencpp: `callable_vtable<(lambda at /…/bind.h:29:16)>::s_vtable`).
#
# test_closure_names.jl is the same for types. test_closure_globals_live.jl
# builds a library in two places.
#
# Negative check: `_drop_unnamed_type_globals!(…) = String[]` fails "which
# variables are API"; `_without_build_directory(name, …) = String(name)` fails
# "names" and "the accessors"; `_names_holding_directory(…) = String[]` fails
# "the write-time check".

using Test
using RepliBuild

const _CG_W = RepliBuild.Wrapper

_cg_at(dir, l, file = "t.h") = "(lambda at $dir/$file:$l:7)"
_cg_global(sym, scope; name = "count", ct = "int", jt = "Cint") = sym => Dict{String,Any}(
    "symbol" => sym, "name" => name, "scope" => scope, "c_type" => ct, "julia_type" => jt, "record_member" => true)
_cg_fn(mangled, dem, ct; ret = "int") = Dict{String,Any}("name" => mangled, "mangled" => mangled, "demangled" => dem,
    "class" => "", "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => "Cint"),
    "parameters" => Any[Dict{String,Any}("name" => "t", "c_type" => ct, "julia_type" => ct)])

# What clang writes for test/closure_global_test, built in `dir`.
const _CG_NAMED, _CG_RETURNED = "_ZN2ty5TallyINS_5twiceMUliE_EE5countE", "_ZN2ty5TallyIZNS_5adderEiEUliE_E5countE"
const _CG_HIDDEN = "_ZN2ty5TallyIZNS_6hiddenEiEUliE_E5countE"
const _CG_SAME = ("_ZN2ty5TallyIZNS_9hidden_inIcEEiT_EUliE_E5countE", "_ZN2ty5TallyIZNS_9hidden_inIiEEiT_EUliE_E5countE")
_cg_metadata(dir) = Dict{String,Any}(
    "struct_definitions" => Dict{String,Any}(),
    "globals" => Dict{String,Any}(
        _cg_global(_CG_NAMED, "ty::Tally<ty::$(_cg_at(dir, 31))>"),
        _cg_global(_CG_RETURNED, "ty::Tally<$(_cg_at(dir, 35))>"),
        _cg_global(_CG_HIDDEN, "ty::Tally<$(_cg_at(dir, 41))>"),
        (_cg_global(s, "ty::Tally<$(_cg_at(dir, 47))>") for s in _CG_SAME)...,
        _cg_global("_ZN3cfg5depthE", "cfg"; name = "depth")),
    "functions" => Any[
        _cg_fn("_ZN2ty9use_adderERNS_5TallyIZNS_5adderEiEUliE_EEi",
               "ty::use_adder(ty::Tally<ty::adder(int)::{lambda(int)#1}>&, int)", "Tally<$(_cg_at(dir, 35))>&"),
        # A member of the class nobody can name takes that class: no evidence.
        _cg_fn("_ZN2ty5TallyIZNS_6hiddenEiEUliE_E4callEi",
               "ty::Tally<ty::hidden(int)::{lambda(int)#1}>::call(int)", "Tally<$(_cg_at(dir, 41))>*")])

@testset "An accessor's name does not hold the directory of the build" begin
    @testset "a type local to a function" begin
        islocal = _CG_W._names_local_type
        @test !islocal("ty::Tally<ty::twice::{lambda(int)#1}>::count")
        @test !islocal("H<S::{unnamed type#1}>::count") && !islocal("ty::use(int)") && !islocal("cfg::depth")
        @test islocal("ty::Tally<ty::hidden(int)::{lambda(int)#1}>::count")
        @test islocal("H<S::f() const::{unnamed type#1}>::count")
        @test islocal("H<x::{lambda(int)#1}::operator()(int) const::{lambda()#1}>::count")
        @test islocal("H<f(int)::{default arg#1}::{lambda()#1}>::count")
        @test islocal("H<x::{lambda()#1}, f()::{lambda()#1}>::count") && islocal("H<x::\$_0>::count")
    end

    @testset "which variables are API" begin
        md = _cg_metadata("/home/a")
        names = _CG_W._drop_unnamed_type_globals!(md)
        @test Set(keys(md["globals"])) == Set([_CG_NAMED, _CG_RETURNED, "_ZN3cfg5depthE"])
        @test length(names) == 3 && all(n -> occursin("(lambda at t.h:", n) && !occursin("home", n), names)
        @test _CG_W._drop_unnamed_type_globals!(md) == String[]
        @test _CG_W._drop_unnamed_type_globals!(Dict{String,Any}()) == String[]

        # A record that function takes holds it: a user has it in hand.
        md = _cg_metadata("/home/a")
        md["struct_definitions"]["Box"] = Dict{String,Any}("kind" => "class", "byte_size" => "0x4", "members" => Any[
            Dict{String,Any}("name" => "t", "c_type" => "Tally<$(_cg_at("/home/a", 41))>", "julia_type" => "Any",
                             "offset" => "0x0", "size" => 4)])
        push!(md["functions"], _cg_fn("_Z4takeR3Box", "take(Box&)", "Box&"))
        _CG_W._drop_unnamed_type_globals!(md)
        @test haskey(md["globals"], _CG_HIDDEN)

        # One spelling for two variables, both in hand: neither, never one of them.
        md = _cg_metadata("/home/a")
        push!(md["functions"], _cg_fn("_Z4bothv", "both()", "int"; ret = "Tally<$(_cg_at("/home/a", 47))>"))
        @test length(_CG_W._drop_unnamed_type_globals!(md)) == 3
        @test !any(s -> haskey(md["globals"], s), _CG_SAME)
    end

    @testset "names" begin
        for f in (_CG_W._julia_function_name, _CG_W._sanitize_cpp_type_name)
            @test f("run<$(_cg_at("/home/a", 3))>") == f("run<$(_cg_at("/srv/b-c", 3))>")
            @test !occursin("home", f("run<$(_cg_at("/home/a", 3))>"))
        end
        # Two files of one name, met only in the scopes of variables.
        named(root) = begin
            scopes = ["T<$(_cg_at("$root/x", 3))>", "T<$(_cg_at("$root/y", 3))>"]
            md = Dict{String,Any}("globals" => Dict{String,Any}(_cg_global("s$i", s) for (i, s) in enumerate(scopes)))
            _CG_W.with_type_names(() -> _CG_W._without_build_directory.(scopes), md, :cpp)
        end
        @test named("/home/a") == named("/srv/b") == ["T<(lambda at x/t.h:3:7)>", "T<(lambda at y/t.h:3:7)>"]
    end

    @testset "the accessors" begin
        accessors(dir) = begin
            md = _cg_metadata(dir)
            _CG_W._drop_unnamed_type_globals!(md)
            md["functions"] = Any[]
            root = mktempdir()
            toml = joinpath(root, "replibuild.toml")
            write(toml, """
            [project]
            name = "cg"
            root = "$(escape_string(root))"
            [wrap]
            language = "cpp"
            """)
            cfg = RepliBuild.ConfigurationManager.load_config(toml)
            text = first(_CG_W.generate_introspective_module_cpp(cfg, joinpath(root, "libcg.so"), md, "Cg",
                                                                 _CG_W.create_type_registry(cfg), true, ""))
            @test !occursin(dir, text)
            sort!([n for n in _CG_W._defined_names(text) if occursin(r"_count|_depth", n)])
        end
        names = accessors("/home/a")
        @test names == accessors("/srv/elsewhere/b")
        @test names == ["cfg_depth", "cfg_depth_ptr",
                        "ty_Tally_lambda_at_t_h_35_7_count", "ty_Tally_lambda_at_t_h_35_7_count_ptr",
                        "ty_Tally_ty_lambda_at_t_h_31_7_count", "ty_Tally_ty_lambda_at_t_h_31_7_count_ptr"]
    end

    @testset "the write-time check" begin
        held(body, dirs...) = _CG_W._names_holding_directory("module X\n$body\nend\n", dirs)
        dir = "/home/a-b/lib.d"
        # As a type's, a global's and a function's derivation spells the directory.
        for spelled in (_CG_W._curated_cpp_type_name, _CG_W.make_cpp_identifier, s -> _CG_W._curated_function_name(s, ""))
            n = "T_" * strip(spelled("lambda at $dir/x.cpp:3:7"), '_')
            @test held("$n() = 1", dir) == [n]
        end
        n = "T_lambda_at_home_ab_deps_x_h"
        @test held("struct $n end\nconst ok = 1", "/home/ab/", "/home/ab/deps") == [n]
        # The path as text, a local, another word, a directory of one component.
        @test held("const P = \"/home/ab/x\"\nf(home_ab) = home_ab\nmy_home_abc() = 1", "/home/ab") == String[]
        @test held("src_open() = 1", "/src", "src") == String[]
        @test held("f() = 1") == String[]
    end
end
