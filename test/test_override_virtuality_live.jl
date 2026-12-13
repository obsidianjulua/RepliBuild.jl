# =============================================================================
# An override whose declaration carries no DW_AT_virtuality, live (2026-12-12)
#
# test_pure_virtual_methods.jl (unit) checks `_mark_abstract_records!` on
# hand-made rows. This builds test/override_virtuality_test at -O2, where
# clang leaves `DW_AT_virtuality` off `Manual::stopped() const`'s declaration
# (a `final` class's member defined at global scope through a
# using-declaration: concurrencpp's `manual_executor`), wraps it, and calls it
# from a child: `Manual` overrides every pure virtual of `Executor`, so it is
# not abstract, its constructor builds an object in place and its overrides
# run, directly and through the base's vtable. `Hider` declares
# `scaled(long) const`, which only hides `scaled(int) const`: it stays
# abstract and its constructor stays a refusal.
# Before the fix `Manual`'s constructor was an ABI Safety Trap.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
ENV["REPLIBUILD_JULIA_ENV"] = "none"

const OVERRIDE_DIR = joinpath(@__DIR__, "override_virtuality_test")

if requires("overrides without DW_AT_virtuality, live", :libJLCS, :clangxx)
@testset "Overrides without DW_AT_virtuality, live" begin
    for name in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(OVERRIDE_DIR, name)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(OVERRIDE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "overridevirt"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(OVERRIDE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(OVERRIDE_DIR, "src", "ov.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(OVERRIDE_DIR, "include")))"]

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

    [cache]
    enabled = false
    """)

    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    ra = md["record_abi"]

    @testset "the build calls Manual concrete and Hider abstract" begin
        # The shape the fixture is for: on a compiler that writes the
        # attribute after all, the test still holds and says so.
        rows = Dict(String(r["symbol"]) => r for r in ra["Manual"]["methods"])
        @test haskey(rows, "_ZNK2ov6Manual7stoppedEv")
        get(get(rows, "_ZNK2ov6Manual7stoppedEv", Dict()), "virtual", true) == true &&
            @info "override_virtuality_test: this compiler wrote DW_AT_virtuality on Manual::stopped; the case is not exercised"
        @test !haskey(ra["Manual"], "pure_virtuals")
        @test get(ra["Hider"], "pure_virtuals", nothing) == ["ov::Executor::scaled(int) const"]
        @test get(ra["Executor"], "pure_virtuals", nothing) ==
              ["ov::Executor::scaled(int) const", "ov::Executor::stopped() const", "ov::Executor::work()"]
    end

    @testset "called through the wrapper, from a child, against C++" begin
        r = run_isolated(`$(joinpath(OVERRIDE_DIR, "probe_override.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["concrete_class_built_in_place", "overrides_run", "overrides_through_the_base",
                 "made_with_new", "hiding_class_is_not_constructed"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
    end
end
end # requires
