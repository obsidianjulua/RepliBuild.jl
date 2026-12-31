# =============================================================================
# The accessors of a record that has a bitfield, live (2026-12-30)
#
# Two gaps the Hub's tree-sitter found:
#   * a `bool` bitfield's setter kept the low bit of its value, so 2, 4 and 256
#     were stored as `false` where C stores `true`, with no error;
#   * the members that are not bitfields had a getter and no setter (`with` was
#     refused), and an array member had neither.
#
# Builds a C and a C++ library, wraps them, and calls each from a child. What a
# setter stored is read back by the library's own functions. The unit twin is
# test_bitfield_members.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
ENV["REPLIBUILD_JULIA_ENV"] = "none"

const BM_C_DIR = joinpath(@__DIR__, "bitfield_members_c_test")
const BM_CPP_DIR = joinpath(@__DIR__, "bitfield_members_cpp_test")

function _bm_run(dir, name, lang, src, flags, probe, cases)
    # Regenerated each run: it holds absolute, machine-local paths.
    toml = joinpath(dir, "replibuild.toml")
    write(toml, """
    [project]
    name = "$name"
    root = "$(escape_string(dir))"

    [compile]
    flags = [$(join(repr.(flags), ", "))]
    source_files = ["$(escape_string(joinpath(dir, src)))"]
    include_dirs = ["$(escape_string(dir))"]

    [link]
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
    end
    wrapper = RepliBuild.wrap(toml)
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(dir, probe)) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test length(v) == length(cases) + 1
end

@testset "bitfield records' accessors: C, live" begin
    _bm_run(BM_C_DIR, "bitmembersc", "c", "bm.c", ["-std=c11", "-fPIC", "-O2"],
            "probe_bitfield_members_c.jl",
            ["bool_bitfield_stores_what_c_stores", "members_read", "members_write",
             "properties_and_with", "a_library_function_keeps_its_name"])
end

if requires("bitfield records' accessors through C++, live", :libJLCS, :clangxx)
@testset "bitfield records' accessors: C++, live" begin
    _bm_run(BM_CPP_DIR, "bitmemberscpp", "cpp", "bmx.cpp",
            ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"],
            "probe_bitfield_members_cpp.jl",
            ["bool_bitfield_stores_what_cpp_stores", "members_read", "members_write",
             "not_the_objects_bytes"])
end
end # requires
