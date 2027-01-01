# =============================================================================
# `Vec3(1, 2, 3)` for structs whose members are behind an anonymous union, live
# (2026-12-31)
#
# The Hub's glm: `vec3` is three unions `{ T x, r, s; }`, so Julia's constructor
# took three unions and `vec3(1, 2, 3)` was a MethodError. Builds
# test/scalar_constructor_test as C and as C++ and lets C check each value. The
# library-free half is test_scalar_constructors.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SCALAR_CONSTRUCTOR_DIR = joinpath(@__DIR__, "scalar_constructor_test")

function scalar_constructor_check(lang)
    root = mktempdir()
    for f in ("vecs.h", "vecs.$lang")
        cp(joinpath(SCALAR_CONSTRUCTOR_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "scalars$lang"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O1"]
    source_files = ["$(escape_string(joinpath(root, "vecs.$lang")))"]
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
    wrapper = joinpath(root, "julia", "Scalars$lang.jl")
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(SCALAR_CONSTRUCTOR_DIR, "probe.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = ["a_union_for_each_component", "one_union_of_whole_structs", "members_of_several_types", "a_packed_struct",
             "nothing_where_it_is_unclear", "a_function_of_the_structs_name_keeps_its_calls", "a_plain_struct_as_before"]
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
end

@testset "Structs from the members behind an anonymous union, live" begin
    @testset "C" begin
        scalar_constructor_check("c")
    end
    if requires("Structs from the members behind an anonymous union, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            scalar_constructor_check("cpp")
        end
    end
end
