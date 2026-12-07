# =============================================================================
# A bitmask enum parameter and an anonymous enum's constants, live (2026-12-06)
#
# Two things libvterm's wrapper lost (the Hub's 4.6.1 audit of it):
#
#   * `typedef enum { MOD_NONE = 0, MOD_SHIFT = 1, … } Modifier;` is emitted as
#     an integer alias, and a C wrapper typed `key_press(int, Modifier)`'s
#     second parameter as the alias, exactly `UInt32`: `key_press(1, 0)` was a
#     `MethodError`. It takes any integer now, range-checked
#     (`_bitflag_enum_type_bases`).
#   * `enum { UL_OFF, UL_SINGLE, … };` has no name, and its constants were
#     bound nowhere. They are bound now, each of the integer type the compiler
#     gives the enum, and a struct tag of one's name keeps its type
#     (`_anon_enum_constants_chunk`).
#
# This builds test/header_enums_test as C and as C++ (one source) in a
# temporary copy, wraps it and asks from a child. The library-free halves are
# test_bitflag_enum_params.jl and test_anon_enum_constants.jl. The C++
# functions are `noexcept`, so both wrappers are `ccall`s.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const HEADER_ENUMS_DIR = joinpath(@__DIR__, "header_enums_test")

function header_enums_build(lang)
    root = mktempdir()
    for f in ("s.h", "s.c", "s.cpp")
        cp(joinpath(HEADER_ENUMS_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "headerenums$lang"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O0"]
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "s.c" : "s.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"
    headers = ["s.h"]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
    end
    local wrapper
    logs = Test.collect_test_logs() do
        wrapper = redirect_stdout(() -> RepliBuild.wrap(toml), devnull)
    end
    said = join((string(l.message) for l in logs[1]), "\n")
    return (joinpath(root, "julia", lang == "c" ? "Headerenumsc.jl" : "Headerenumscpp.jl"), said)
end

function header_enums_check(lang)
    (wrapper, said) = header_enums_build(lang)
    @test isfile(wrapper)
    @testset "the text and the report" begin
        text = isfile(wrapper) ? read(wrapper, String) : ""
        @test occursin(r"^const UL_CURLY = Cuint\(3\)$"m, text)
        @test occursin(r"^const SHAPE_BAR = Cuint\(3\)$"m, text)
        @test !occursin(r"^const tag ="m, text)
        @test occursin("`tag` is left out: a struct this module defines has the name", said)
        lang == "c" && @test occursin(r"^function key_press\(key::Union\{Integer, Base\.Enum\}, mods::Union\{Integer, Base\.Enum\}\)"m, text)
    end
    @testset "asked from a child" begin
        r = run_isolated(`$(joinpath(HEADER_ENUMS_DIR, "probe.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        cases = ["bitmask_parameter_takes_integers", "bitmask_value_that_does_not_fit_is_refused",
                 "anonymous_constants_bound", "struct_tag_keeps_its_name"]
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
    end
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "A bitmask enum parameter and anonymous enum constants, live" begin
    @testset "C" begin
        header_enums_check("c")
    end
    if requires("A bitmask enum parameter and anonymous enum constants, live: C++", :clangxx)
        @testset "C++" begin
            header_enums_check("cpp")
        end
    end
end
