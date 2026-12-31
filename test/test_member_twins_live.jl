# =============================================================================
# Two members one Julia field name would hold, live
#
# oneDNN's nGEN names a record's padding `_` and `__`. The generators' field
# namers collapse runs of underscores, so both were the field `_`; `wrap` wrote
# the struct and the module did not load ("duplicate field name"). The same held
# for `a_b` beside `a__b`, and for `end` beside `end_`. Each member has a field of
# its own now (`_twin_member_fields`), and a record with no such pair is named as
# it was.
#
# test/member_twins_test is built and wrapped as C and as C++; the module is
# loaded in a child, and every member read, written and compared with C. The unit
# half is test_member_twins.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
haskey(ENV, "REPLIBUILD_JULIA_ENV") || (ENV["REPLIBUILD_JULIA_ENV"] = "none")

const MTL_DIR = joinpath(@__DIR__, "member_twins_test")

function mtl_check(language)
    dir = mktempdir()
    cp(joinpath(MTL_DIR, "src"), joinpath(dir, "src"))
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "membertwins"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-O1", "-fPIC"]
    include_dirs = ["src"]
    source_files = ["src/um.$language"]

    [binary]
    type = "shared"

    [wrap]
    language = "$language"

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    r = run_isolated(`$(joinpath(MTL_DIR, "probe_member_twins.jl")) $wrapper $language`; timeout = 900)
    v = probe_verdicts(r.output)
    (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
    cases = ["underscores_alone", "inside_an_unnamed_union", "one_apart", "a_word_and_its_field_name", "offsets",
             "bitfields_and_unions", "no_twin_keeps_its_fields"]
    language == "cpp" && push!(cases, "inherited")
    for c in cases
        @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
    end
    @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "members one field name would hold, live" begin
    @testset "C" begin
        mtl_check("c")
    end
    if requires("members one field name would hold, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            mtl_check("cpp")
        end
    end # requires
end
