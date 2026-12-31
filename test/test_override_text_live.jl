# =============================================================================
# Text between C++ and the Julia functions it calls, live (2026-12-31)
#
# override_text_test is built and wrapped, and its probe (probe.jl) gives the
# library Julia functions, as virtual functions and as `std::function`s, in a
# child:
#
#   * a `const char*` a Julia function gives back is a Julia string, good for
#     as long as C++ holds the function;
#   * a `std::string` a Julia function is given to fill is read and written
#     through the module's `std_string(address)`, and stays C++'s;
#   * a class whose virtual function takes a `va_list` can be implemented,
#     and an inline member that takes one is wrapped.
#
# Needs clang++ and libJLCS. test_override_text.jl holds the rules.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const OTL_DIR = joinpath(@__DIR__, "override_text_test")

if requires("text between C++ and Julia functions, live", :libJLCS, :clangxx)
@testset "Text between C++ and Julia functions, live" begin
    toml_path = joinpath(OTL_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "ot"
    root = "$(escape_string(OTL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(OTL_DIR, "src", "ot.cpp")))"]

    [link]
    optimization_level = "0"
    libraries = ["pthread"]

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    r = run_isolated(`-t4 $(joinpath(OTL_DIR, "probe.jl")) $wrapper`; timeout = 600)
    verdicts = probe_verdicts(r.output)
    @test r.ok && haskey(verdicts, "PROBE_DONE")
    delete!(verdicts, "PROBE_DONE")
    for name in sort!(collect(keys(verdicts)))
        @test (name, verdicts[name]) == (name, "PASS")
    end
    @test length(verdicts) == count("\nprobe(\"", read(joinpath(OTL_DIR, "probe.jl"), String)) > 26
end
end # requires
