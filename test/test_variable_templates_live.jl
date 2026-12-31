# =============================================================================
# The instances of a variable template, live (2026-12-31)
#
# Builds and wraps test/variable_template_test and, from a child, compares
# every accessor with what C++ reads, and writes through two of them. Before,
# one accessor stood for all the instances of a template and read an arbitrary
# one. The fixture also has a thread-local template beside a plain
# thread-local variable, whose accessor has to survive it.
# test_variable_templates.jl (unit) holds the names. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VARIABLE_TEMPLATE_DIR = joinpath(@__DIR__, "variable_template_test")

if requires("the instances of a variable template, live", :libJLCS, :clangxx)
@testset "the instances of a variable template, live" begin
    toml_path = joinpath(VARIABLE_TEMPLATE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "vartempl"
    root = "$(escape_string(VARIABLE_TEMPLATE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(VARIABLE_TEMPLATE_DIR, "src", "variable_template.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(VARIABLE_TEMPLATE_DIR, "include")))"]

    [wrap]
    language = "cpp"

    [cache]
    enabled = false
    """)
    out = mktemp() do path, io
        redirect_stdout(io) do
            RepliBuild.build(toml_path)
            RepliBuild.wrap(toml_path)
        end
        close(io)
        read(path, String)
    end
    @test occursin("vt::clash<vt::in::T>", out) && occursin("vt::clash<vt::in_T>", out)
    wrapper = joinpath(VARIABLE_TEMPLATE_DIR, "julia", "Vartempl.jl")
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(VARIABLE_TEMPLATE_DIR, "probe_variable_templates.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = ["values", "writes", "pointer_only", "shared_name_gone", "clashes", "thread_local"]
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
end
end # requires
