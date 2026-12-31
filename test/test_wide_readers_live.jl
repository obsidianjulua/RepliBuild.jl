# =============================================================================
# Every member of a record with 200 member types, read and set, live (2026-12-31)
#
# GLM's vec4 with its swizzles is an anonymous union of a thousand structs with a
# member type each. Its one `getproperty` could return them all, and from 128 on
# Julia returns another type's value or ends the process: `p._anon1` was a swizzle,
# and a loop over the names died with signal 11 (the Hub's glm). gen.jl writes
# four such records; the probe reads every name three ways, in a process of its
# own, and C checks what is set. The library-free half is test_wide_readers.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const WIDE_READERS_DIR = joinpath(@__DIR__, "wide_readers_test")
const WIDE_MEMBERS = 200
include(joinpath(WIDE_READERS_DIR, "gen.jl"))

function wide_readers_check(lang)
    root = mktempdir()
    write_wide_library(root, WIDE_MEMBERS)
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "wide$lang"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O1"]
    source_files = ["$(escape_string(joinpath(root, "wide.$lang")))"]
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
    wrapper = joinpath(root, "julia", "Wide$lang.jl")
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(WIDE_READERS_DIR, "probe.jl")) $wrapper $WIDE_MEMBERS`; timeout = 240)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = [n * c for n in ("Few", "Many") for c in ("_computed_names", "_written_names", "_at_top_level", "_its_own_members")]
    append!(cases, ["Wide_computed_names", "Packed_computed_names", "Packed_set"])
    lang == "cpp" && push!(cases, "Wide_set")
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
end

@testset "Records with more member types than a function may return, live" begin
    @testset "C" begin
        wide_readers_check("c")
    end
    if requires("Records with more member types than a function may return, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            wide_readers_check("cpp")
        end
    end
end
