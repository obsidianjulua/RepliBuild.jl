#!/usr/bin/env julia
# test/test_type_renames_live.jl — `[wrap.rename_types]` on a library of each
# language: a type of each kind a recipe can name, built, wrapped and called
# under the name the recipe chose (2026-12-31).
#
# type_rename_test/src has a plain record, a class made with `new` and one
# derived from it, a class template's instance, a scoped enum, two
# `std::function` types the wrapper gives one name, a struct named `Int16`, and
# in C a struct, an enum, a union and a struct only declared. The wrapper is
# written twice from one build: without the table, where every older name is
# there, and with it, where none is. test_type_renames.jl has the rules and the
# errors.
#
# Negative check: make `_planned_name` call `_own_planned_name` always: the
# wrap is then refused, since no chosen name is defined.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
haskey(ENV, "REPLIBUILD_JULIA_ENV") || (ENV["REPLIBUILD_JULIA_ENV"] = "none")

const TRL_DIR = joinpath(@__DIR__, "type_rename_test")

# The names the wrapper's text binds, without and with the table.
function trl_wrap(language, source, flags, table)
    dir = mktempdir()
    cp(joinpath(TRL_DIR, "src"), joinpath(dir, "src"))
    toml_path = joinpath(dir, "replibuild.toml")
    recipe = """
    [project]
    name = "renames"
    root = "$(escape_string(dir))"

    [compile]
    flags = $flags
    include_dirs = ["src"]
    source_files = ["src/$source"]

    [binary]
    type = "shared"

    [wrap]
    language = "$language"
    """
    write(toml_path, recipe)
    RepliBuild.build(toml_path)
    before = RepliBuild.Wrapper._defined_names(read(RepliBuild.wrap(toml_path), String))
    write(toml_path, recipe * "\n[wrap.rename_types]\n" * table)
    wrapper = RepliBuild.wrap(toml_path)                      # no rebuild
    return (before, RepliBuild.Wrapper._defined_names(read(wrapper, String)), wrapper)
end

function trl_probe(wrapper, language, cases)
    r = run_isolated(`$(joinpath(TRL_DIR, "probe_type_renames.jl")) $wrapper $language`; timeout = 900)
    v = probe_verdicts(r.output)
    (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
    for c in cases
        @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
    end
    @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
end

@testset "types under the recipe's names, in C" begin
    (before, after, wrapper) = trl_wrap("c", "rc.c", "[\"-O1\", \"-fPIC\"]", """
    rc_loop_s = "Loop"
    rc_kind   = "Kind"
    "rc_an?"  = "AnyValue"
    rc_handle = "Handle"
    rc_node   = "Node"
    """)
    for (old, new) in ("rc_loop_s" => "Loop", "rc_kind" => "Kind", "rc_any" => "AnyValue", "rc_handle" => "Handle",
                       "rc_node" => "Node")
        @test (old, old in before, new in before, old in after, new in after) == (old, true, false, false, true)
    end
    @test "rc_loop_t" in after && "rc_holder" in after                # a typedef's name, and a type with no entry
    trl_probe(wrapper, "c", ["by_value", "enum", "union", "handle", "pointers", "held"])
end

if requires("types under the recipe's names, in C++", :libJLCS, :clangxx)
@testset "types under the recipe's names, in C++" begin
    (before, after, wrapper) = trl_wrap("cpp", "rn.cpp", "[\"-std=c++17\", \"-O1\", \"-fPIC\", \"-fstandalone-debug\"]", """
    "rn::Point"                     = "Pt"
    "rn::Engine"                    = "Motor"
    "Grid<int, 4>"                  = "Board"
    Mode                            = "Speed"
    "function<void (rn::Item&&)>"   = "TakeItem"
    "function<void (rn::Item&)>"    = "VisitItem"
    "rn::Int16"                     = "Span"
    "rn::Link"                      = "Chain"
    Hidden                          = "Secret"
    """)
    moved = ["Point" => "Pt", "Engine" => "Motor", "Grid_int_4" => "Board", "Mode" => "Speed", "c_Int16" => "Span",
             "Link" => "Chain", "Hidden" => "Secret",
             "function_void_rn_Item" => "TakeItem", "function_void_rn_Item" => "VisitItem",
             "ManagedEngine" => "ManagedMotor", "Turbo_as_Engine" => "Turbo_as_Motor", "std_vector_rn_Point" => "std_vector_Pt",
             # Members, static members, constants, operators, constructors and destructors.
             "rn_Point_sum" => "Pt_sum", "rn_Point_dims" => "Pt_dims", "rn_Point_made" => "Pt_made", "Point_kSides" => "Pt_kSides",
             "rn_Point_operatorplus" => "Pt_operatorplus", "rn_Engine_power" => "Motor_power",
             "rn_Engine_Engine" => "Motor_Motor", "rn_Engine_destroy_Engine" => "Motor_destroy_Motor",
             "rn_Grid_int_4_at" => "Board_at", "rn_Grid_int_4_Grid" => "Board_Board", "rn_c_Int16_spread" => "Span_spread"]
    for (old, new) in moved
        @test (old, new, old in before, new in before, old in after, new in after) == (old, new, true, false, false, true)
    end
    # Another class's, a free function's and a nested class's names stay.
    for n in ("Turbo", "rn_Turbo_power", "rn_total", "Part", "rn_Engine_Part", "rn_Engine_Part_twice")
        @test (n, n in before, n in after) == (n, true, true)
    end
    trl_probe(wrapper, "cpp", ["record", "vector_maker", "statics", "made_with_new", "derived", "template", "enum", "functions",
                               "pointers", "named_like_julias", "tables"])
end
end # requires
