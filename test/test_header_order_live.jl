# =============================================================================
# A header that compiles only after another one, live (2026-12-31)
#
# concurrencpp's errors.h uses a macro of a header it does not include. The
# rows that end an object through its virtual destructor named it, it sorted
# first in the forced unit's include block, and the build's answer was to drop
# every header that fails when compiled by itself: errors.h, and result.h with
# it, so `result<bool>` lost the constructors and the `Managed` type it had, and
# no class with an implicit constructor was made. The ownership unit did the
# same for the rows of the classes the library throws.
#
# Builds test/header_order_test, which has that shape and one header the unit
# can include nowhere, and calls the wrapper in a child. The rules themselves
# are test_header_order.jl's. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const HOL_PROBES = ["made_with_its_constructor", "made_with_an_implicit_constructor", "returned_by_value",
                    "ended_by_its_own_destructor", "a_class_of_the_header_left_out"]

if requires("a header that compiles only after another, live", :libJLCS, :clangxx)
@testset "A header that compiles only after another, live" begin
    dir = joinpath(mktempdir(), "hdrorder")
    cp(joinpath(@__DIR__, "header_order_test"), dir)
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "hdrorder"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++17", "-O2", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(dir, "lib.cpp")))"]
    include_dirs = ["$(escape_string(dir))"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true
    """)
    log = joinpath(dir, "build.log")
    withenv("REPLIBUILD_JULIA_ENV" => "none") do
        open(log, "w") do io
            redirect_stdout(io) do
                RepliBuild.build(toml_path)
                RepliBuild.wrap(toml_path)
            end
        end
    end
    out = read(log, String)
    md = RepliBuild._read_json(joinpath(dir, "julia", "compilation_metadata.json"))
    # Where a generated unit includes each of the library's headers, 0 for nowhere.
    function places(unit)
        incs = String[m.captures[1] for m in eachmatch(r"#include \"[^\"]*/([^/\"]+)\"", read(joinpath(dir, ".replibuild_cache", unit), String))]
        return Dict(h => something(findfirst(==(h), incs), 0) for h in ("err.h", "exec.h", "lock.h", "res.h", "stray.h"))
    end

    @testset "the forced unit keeps every header that can be in it" begin
        at = places("replibuild_ctors.cpp")
        @test 0 < at["exec.h"] < at["res.h"]
        @test at["err.h"] > at["exec.h"]
        @test at["lock.h"] > 0
        @test at["stray.h"] == 0
        made = Set{String}(String(r["class"]) for r in md["heap_constructors"]["bound"])
        for c in ("Res", "Lock")
            @test (c, c in made) == (c, true)
        end
        ends = Set{String}(String(r["class"]) for r in md["default_arguments"]["bound"] if haskey(r, "ends"))
        @test "base_error" in ends && "late_error" in ends
    end

    @testset "so does the ownership unit, for the classes thrown" begin
        at = places("replibuild_own.cpp")
        @test 0 < at["exec.h"] < at["res.h"]
        @test at["err.h"] > at["exec.h"]
        types = md["ownership"]["types"]
        @test [get(get(types, c, Dict()), "ends", false) for c in ("Exec", "Res")] == [true, true]
        @test sort(collect(keys(get(md["ownership"], "exceptions", Dict())))) == ["base_error", "late_error"]
    end

    @testset "what is left out is said, by header and class" begin
        @test occursin(r"forced unit: left out 1 header\(s\) [^\n]*: stray\.h \(", out)
        @test occursin(r"wrap: 1 class\(es\) with an inline constructor left undefined, [^\n]*stray\.h[^\n]*: Stray\n", out)
        @test occursin(r"wrap: 1 class\(es\) the build could not make an object of [^\n]*stray\.h[^\n]*: Stray\n", out)
        @test !occursin(r"left out [^\n]*(err|res|lock)\.h", out)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(dir, "probe.jl")) $(joinpath(dir, "julia", "Hdrorder.jl"))`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in HOL_PROBES
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(HOL_PROBES)
    end
end
end # requires
