# =============================================================================
# What only a C header has reaches a C wrapper, live
#
# test/c_header_walk_test is a C library whose header is not C++ (`_Bool`,
# `restrict`, a member called `class`), as libvterm's is. The header walk read it
# as C++, got nothing, and said nothing: the constants of its unnamed enum and the
# enum no function uses were missing. A second header does not parse by itself; it
# is named in a `wrap:` line. The unit half is test_c_header_walk.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
haskey(ENV, "REPLIBUILD_JULIA_ENV") || (ENV["REPLIBUILD_JULIA_ENV"] = "none")

const CHWL_DIR = joinpath(@__DIR__, "c_header_walk_test")

@testset "what only a C header has reaches the wrapper" begin
    root = mktempdir()
    for f in ("api.h", "needs_config.h", "chw.c")
        cp(joinpath(CHWL_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "cheaderwalk"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O1"]
    source_files = ["chw.c"]
    include_dirs = ["$(escape_string(root))"]

    [binary]
    type = "shared"

    [wrap]
    language = "c"
    headers = ["api.h", "needs_config.h"]

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml)
    local wrapper
    logs = Test.collect_test_logs(() -> (wrapper = RepliBuild.wrap(toml)))[1]
    @test isfile(wrapper)
    said = filter(m -> occursin("could not be read by themselves", m), [string(l.message) for l in logs])
    @test length(said) == 1
    @test any(occursin("define CHW_CONFIGURED first", m) for m in said)
    @test !any(occursin("api.h", m) for m in said)

    r = run_isolated(`$(joinpath(CHWL_DIR, "probe_c_header_walk.jl")) $wrapper`; timeout = 900)
    v = probe_verdicts(r.output)
    (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
    cases = ["constants_of_an_unnamed_enum", "an_enum_only_the_header_has", "the_record_of_that_header"]
    for c in cases
        @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
    end
    @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
end
