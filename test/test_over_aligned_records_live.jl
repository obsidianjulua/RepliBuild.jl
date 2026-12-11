# =============================================================================
# A record C aligns above 16 bytes is never handed to C misplaced, live
# (2026-12-10)
#
#     typedef struct State { _Alignas(64) uint64_t acc[8]; uint64_t total; uint32_t calls; } State;
#
# xxHash's `XXH3_state_s` is aligned to 64 like this, and no storage Julia
# makes is aligned past 16: a caller's struct holding the state put it 8 bytes
# past a multiple of 16, and the library's aligned stores faulted (the Hub's
# xxhash, 2026-12-10). The wrapper now declares such a record
# (`RepliBuild.AlignedRecords.@over_aligned`): `Ref(x)` is storage at 64, and
# an address that is not a multiple of 64 is refused before the library runs,
# on a plain call and through a thunk. `V16` (two `double`s, `_Alignas(16)`) is
# the same class at 16, as Jolt's `Vec3` and box2d3's `b2Vec2W` are: its Julia
# struct is aligned 8, Julia's own storage of it is at 16, and a caller's
# struct can put it 8 bytes past 16; it is declared with the checks alone.
#
# This builds test/over_aligned_test as C and as C++ (one source) in a
# temporary copy, wraps it and drives it from a child (probe.jl), whose last
# case faults on x86-64 without the fix. The library counts every misplaced
# State it is handed, so the check holds on hosts where the stores do not
# fault. The library-free half is test_over_aligned_records.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const OVER_ALIGNED_DIR = joinpath(@__DIR__, "over_aligned_test")

function over_aligned_build(lang)
    root = mktempdir()
    for f in ("s.h", "s.c", "s.cpp")
        cp(joinpath(OVER_ALIGNED_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "overaligned$lang"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "s.c" : "s.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    return joinpath(root, "julia", lang == "c" ? "Overalignedc.jl" : "Overalignedcpp.jl")
end

const OVER_ALIGNED_CASES = ["declared", "ref_is_storage_at_64", "library_pointer", "by_value_return",
                            "library_holder", "user_holder_refused", "arrays_aligned_or_refused",
                            "thunk_call", "declared_16", "julia_storage_16", "user_holder_16_refused",
                            "aligned_stores_never_misplaced"]

function over_aligned_check(lang)
    wrapper = over_aligned_build(lang)
    @test isfile(wrapper)
    @testset "the text" begin
        text = isfile(wrapper) ? read(wrapper, String) : ""
        @test occursin("\nRepliBuild.AlignedRecords.@over_aligned State 64\n", text)
        @test occursin("\nRepliBuild.AlignedRecords.@over_aligned Holder 64\n", text)
        @test occursin("\nRepliBuild.AlignedRecords.@over_aligned Pair16 16\n", text)
        @test occursin("\nRepliBuild.AlignedRecords.@over_aligned V16 16\n", text)
    end
    @testset "driven from a child" begin
        r = run_isolated(`$(joinpath(OVER_ALIGNED_DIR, "probe.jl")) $wrapper $lang`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in OVER_ALIGNED_CASES
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), OVER_ALIGNED_CASES) == length(OVER_ALIGNED_CASES)
    end
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "a record aligned to 16 bytes or more is never handed to C misplaced, live" begin
    @testset "C" begin
        over_aligned_check("c")
    end
    # The C++ build calls `state_touch` and the by-value `state_make` through thunks.
    if requires("over-aligned records, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            over_aligned_check("cpp")
        end
    end
end
