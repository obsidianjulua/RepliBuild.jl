# =============================================================================
# `member_offset` takes the name the struct gives a member, live (2026-12-06)
#
#     struct S { int type; double end; char function; int plain; };
#
# The C and C++ wrappers name those fields `type_`, `end_` and `function_`,
# and the layout table keyed the C spelling: the Hub's cjson refused
# `member_offset(:cJSON, :type_)` for the field `fieldnames(cJSON)` shows,
# and listed `type` in its error. The table now keys the field's name, keeps
# the C spelling as a second key of the same offset, and lists the struct's
# own names when it refuses one. A union is read at the C spelling and keeps
# it.
#
# This builds test/member_names_test as C and as C++ (one source) in a
# temporary copy, wraps it and asks from a child. The library-free half is
# test_member_offset_names.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const MEMBER_NAMES_DIR = joinpath(@__DIR__, "member_names_test")

function member_names_build(lang)
    root = mktempdir()
    for f in ("s.h", "s.c", "s.cpp")
        cp(joinpath(MEMBER_NAMES_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "membernames$lang"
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
    return joinpath(root, "julia", lang == "c" ? "Membernamesc.jl" : "Membernamescpp.jl")
end

function member_names_check(lang)
    wrapper = member_names_build(lang)
    @test isfile(wrapper)
    @testset "the text" begin
        text = isfile(wrapper) ? read(wrapper, String) : ""
        @test occursin(r"^    type_::Cint$"m, text)
        @test occursin(":S => Dict{Symbol,Int}(:type_ => 0,", text)
        @test occursin(":S => Dict{Symbol,Symbol}(:type => :type_, :end => :end_, :function => :function_)", text)
    end
    @testset "asked from a child" begin
        r = run_isolated(`$(joinpath(MEMBER_NAMES_DIR, "probe.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        cases = ["field_names_give_field_offsets", "c_spellings_still_answer", "error_lists_the_fields",
                 "read_through_a_pointer", "union_keeps_its_c_spelling"]
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
    end
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "member_offset takes the struct's field names, live" begin
    @testset "C" begin
        member_names_check("c")
    end
    if requires("member_offset takes the struct's field names, live: C++", :clangxx)
        @testset "C++" begin
            member_names_check("cpp")
        end
    end
end
