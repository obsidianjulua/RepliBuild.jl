#!/usr/bin/env julia
# test/test_type_underscores_live.jl — records, unions, enums and enumerators
# whose names differ only in underscores, built, wrapped and called, as C and as
# C++ (2026-12-31, the Hub's libuv).
#
# Both type sanitizers drop a doubled and a trailing underscore. C names an
# internal twin of a public name by doubling one (`uv__io_s`), so `struct pt_s`
# and `struct pt__s` were one Julia type with the larger one's fields:
# `pt_make(3.5)` gave three integers and `pt_get` of them a wrong number, with
# no error anywhere. The rule is `_type_name_plan`'s (Wrapper/Utils/TypeNames.jl).
#
# The fixture's `twins.h` has a pair of every kind (by value, by pointer, held,
# in an array, only declared, with an unnamed member), a pair neither of which
# is spelled the shared name, and names with no twin, which keep the name they
# always had. Every expectation is what the C code returns, `sizeof` and
# `offsetof` included.
#
# Negative check: make `_type_name_plan` return empty groups and wrap again: the
# text checks and every probe case but `no_twin_keeps_its_name` fail, in both
# languages.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
haskey(ENV, "REPLIBUILD_JULIA_ENV") || (ENV["REPLIBUILD_JULIA_ENV"] = "none")

const TUL_DIR = joinpath(@__DIR__, "type_underscore_test")

function tul_wrap(language)
    dir = mktempdir()
    cp(joinpath(TUL_DIR, "src"), joinpath(dir, "src"))
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "twins"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-O1", "-fPIC"]
    include_dirs = ["src"]
    source_files = ["src/twins.$language"]

    [binary]
    type = "shared"

    [wrap]
    language = "$language"

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    return RepliBuild.wrap(toml_path)
end

function tul_check(language)
    wrapper = tul_wrap(language)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "each name is defined once, under its own spelling" begin
        for n in ("pt_s", "pt__s", "tie__a", "tie_a_", "un_v", "un__v", "op_q", "op__q", "in_s", "in__s", "hold",
                  "lone_s", "node")
            @test (n, count(Regex("^(?:mutable )?struct \\Q$n\\E\$", "m"), code)) == (n, 1)
        end
        for n in ("md_e", "md__e", "ev", "ev_in", "one", "solo_e")
            @test (n, count(Regex("^primitive type \\Q$n\\E <:", "m"), code)) == (n, 1)
        end
        @test !occursin(r"^(?:mutable )?struct tie_a$"m, code)
    end

    @testset "the older names are exported" begin
        exports = strip.(split(match(r"^export (.*)$"m, code).captures[1], ","))
        for n in ("pt_s", "pt__s", "EV_READ", "EV__READ", "ONE__X", "ev_EV_READ", "ev_in_EV_READ", "SOLO_A")
            @test (n, n in exports) == (n, true)
        end
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(TUL_DIR, "probe_type_underscores.jl")) $wrapper $language`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["sizes_and_offsets", "by_value", "no_name_is_the_shared_one", "unions", "handle_and_record",
                 "enum_types", "enumerators", "earlier_enumerator_names", "unnamed_members",
                 "no_twin_keeps_its_name", "held"]
        language == "cpp" && append!(cases, ["classes", "templates", "scoped_enumerators"])
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end

@testset "types that differ only in underscores, as C" begin
    tul_check("c")
end

if requires("types that differ only in underscores, as C++", :libJLCS, :clangxx)
@testset "types that differ only in underscores, as C++" begin
    tul_check("cpp")
end
end # requires
