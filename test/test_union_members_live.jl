# =============================================================================
# What a union answers for its members, and a record for an anonymous one's,
# live (2026-12-31; the Hub's tree-sitter, capstone and glm)
#
#     union val { int i; enum shade k; float v[2]; struct pt two[2]; union num n; … };
#     struct op { int type; union { int reg; long long imm; struct { float r, g, b; }; … }; int size; };
#
# A union's enum and array members had no accessor, a scalar's setter took the
# exact type alone, and a union in a union was read as an object reference. The
# names of `op`'s anonymous union could be read in C and not set, located or
# listed, and in C++ `op.imm` was a FieldError.
#
# This builds test/union_members_test as C and as C++ (one source) in a
# temporary copy, wraps it, and in a child reads what C wrote and has C check
# what Julia wrote. The library-free half is test_union_members.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const UNION_MEMBERS_DIR = joinpath(@__DIR__, "union_members_test")

function union_members_check(lang)
    root = mktempdir()
    for f in ("u.h", "u.c", "u.cpp")
        cp(joinpath(UNION_MEMBERS_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "unions$lang"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "u.c" : "u.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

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
        RepliBuild.wrap(toml)
    end
    wrapper = joinpath(root, "julia", lang == "c" ? "Unionsc.jl" : "Unionscpp.jl")
    @test isfile(wrapper)
    text = isfile(wrapper) ? read(wrapper, String) : ""
    # Lines, not the text: a failure prints what it compared.
    @test filter(l -> occursin("Left out, no accessor", l), split(text, '\n')) == []
    r = run_isolated(`$(joinpath(UNION_MEMBERS_DIR, "probe.jl")) $wrapper $lang`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = ["read_what_c_wrote", "a_union_in_a_union", "c_reads_what_julia_wrote", "the_exact_type_still_works",
             "anonymous_names_read", "anonymous_names_set", "anonymous_names_located_and_listed"]
    lang == "cpp" && append!(cases, ["a_base_with_an_anonymous_union", "an_object_c++_owns"])
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), cases) == length(cases)
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "a union's members, live" begin
    @testset "C" begin
        union_members_check("c")
    end
    if requires("a union's members, live: C++", :clangxx)
        @testset "C++" begin
            union_members_check("cpp")
        end
    end
end
