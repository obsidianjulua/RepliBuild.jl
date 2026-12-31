# =============================================================================
# What a struct of fields takes and gives, live (2026-12-31)
#
#     struct custom { unsigned int id; ... };       custom(OP_ADD, ...)
#     struct rename { unsigned id; const char *name; };   rename(3, p)
#     struct insn { char mnemonic[32]; ... };       RepliBuild.text(i.mnemonic)
#
# An enumerator was a MethodError in an integer member, which C converts and
# the wrapper's own arguments take; a padded struct's constructor asked for the
# padding bytes; and nothing read the text of a `char[N]` member (the Hub's
# capstone and libuv). Builds test/struct_values_test as C and as C++ and lets
# C check each value. The library-free half is test_struct_values.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const STRUCT_VALUES_DIR = joinpath(@__DIR__, "struct_values_test")

function struct_values_check(lang)
    root = mktempdir()
    for f in ("values.h", "values.c", "values.cpp")
        cp(joinpath(STRUCT_VALUES_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "structvalues$lang"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O1"]
    source_files = ["$(escape_string(joinpath(root, "values.$lang")))"]
    include_dirs = ["$(escape_string(root))"]

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    wrapper = joinpath(root, "julia", "Structvalues$lang.jl")
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(STRUCT_VALUES_DIR, "probe.jl")) $wrapper $lang`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = ["an_enumerator_into_an_integer_field", "members_alone_make_a_padded_struct",
             "every_field_padding_included_as_before", "members_named_like_padding", "the_text_in_a_char_array"]
    lang == "c" && push!(cases, "a_function_of_the_structs_name_keeps_its_calls")
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
end

@testset "What a struct of fields takes and gives, live" begin
    @testset "C" begin
        struct_values_check("c")
    end
    if requires("What a struct of fields takes and gives, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            struct_values_check("cpp")
        end
    end
end
