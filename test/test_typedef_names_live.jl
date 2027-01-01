#!/usr/bin/env julia
# test/test_typedef_names_live.jl — a library's types under its typedef names,
# built, wrapped and called, as C and as C++ (2026-12-31, the Hub's libuv).
#
# DWARF names a struct by its tag, and the wrapper bound that alone: libuv's
# `uv_loop_s`, where the header, the manual and every program say `uv_loop_t`,
# an `UndefVarError`. The build now records which typedef names name a record or
# an enum (`Compiler._type_typedefs`) and both generators bind them
# (`Wrapper._typedef_aliases`).
#
# The fixture has a struct, a union, an enum, a type only declared, one the name
# screen moved, a typedef of a typedef, and what must not be bound to it: a
# pointer to the struct (bound as the pointer) and an array of it, a name of two types in two files, a function's
# name and one of Julia's.
#
# Negative check: make `_typedef_aliases` return two empty lists; "each typedef
# name is bound once" and every probe case but `not_names_of_the_type` and
# `names_with_two_meanings` fail, in both languages.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
haskey(ENV, "REPLIBUILD_JULIA_ENV") || (ENV["REPLIBUILD_JULIA_ENV"] = "none")

const TNL_DIR = joinpath(@__DIR__, "typedef_name_test")

function tnl_wrap(language)
    dir = mktempdir()
    mkpath(joinpath(dir, "src"))
    cp(joinpath(TNL_DIR, "src", "names.h"), joinpath(dir, "src", "names.h"))
    sources = ["src/one.$language", "src/two.$language"]
    for s in ("one", "two")
        cp(joinpath(TNL_DIR, "src", "$s.c"), joinpath(dir, "src", "$s.$language"))
    end
    if language == "cpp"
        cp(joinpath(TNL_DIR, "src", "extra.cpp"), joinpath(dir, "src", "extra.cpp"))
        push!(sources, "src/extra.cpp")
    end
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "typedefnames"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-O1", "-fPIC"]
    include_dirs = ["src"]
    source_files = $(repr(sources))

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

function tnl_check(language)
    wrapper = @test_logs (:info, r"typedef name\(s\) of a type are not bound: .*`Dict` .*`side_t` .*`taken` "s) match_mode = :any tnl_wrap(language)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "each typedef name is bound once, and exported" begin
        exports = strip.(split(match(r"^export (.*)$"m, code).captures[1], ","))
        for (n, t) in ("tick_t" => "tick_s", "clock_tick" => "tick_s", "val_t" => "val_u", "mode_kind" => "mode_e",
                       "ghost_t" => "ghost_s", "real_box" => "c_Float64")
            @test (n, count(Regex("^const \\Q$n\\E = \\Q$t\\E\$", "m"), code)) == (n, 1)
            @test (n, n in exports) == (n, true)
        end
        # `typedef struct {…} pair_t, couple_t;`: the type has whichever name the
        # compiler wrote first, and the other is bound to it.
        @test count(r"^const (?:couple_t = pair_t|pair_t = couple_t)$"m, code) == 1
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(TNL_DIR, "probe_typedef_names.jl")) $wrapper $language`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["struct", "chain_and_const", "union_and_enum", "no_tag", "only_declared", "renamed_type",
                 "sizes_and_offsets", "not_names_of_the_type", "names_with_two_meanings"]
        language == "cpp" && push!(cases, "cpp_namespace")
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end

@testset "typedef names, as C" begin
    tnl_check("c")
end

if requires("typedef names, as C++", :libJLCS, :clangxx)
@testset "typedef names, as C++" begin
    tnl_check("cpp")
end
end # requires
