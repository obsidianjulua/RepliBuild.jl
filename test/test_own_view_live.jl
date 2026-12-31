# =============================================================================
# The members of a library's own view of characters, live (2026-12-31)
#
# The rules of test_own_view.jl, on a library: own_view_test is built and wrapped, and
# called from Julia in a child, through the JIT and through thunks compiled ahead of time.
#
#   * `data()`, `begin()`, `end()` and `c_str()` of a view give the characters up to the
#     view's own end, a NUL among them, never up to a NUL that is somebody else's; the
#     addresses are under `<name>_ptr`; a member that returns other text is a C string;
#   * a constructor and an assignment, which keep the address of the string they are given,
#     refuse a Julia string and keep a lasting `std_string(text)`; from a pointer and a
#     count a `String`'s characters are the caller's own, and a copy of any is refused;
#   * where a function takes the view, or a member of it only reads a string, and for a class
#     that owns its characters, a Julia string passes as before.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const OVL_DIR = joinpath(@__DIR__, "own_view_test")
const OVL_PROBES = ["data_is_size_characters", "a_member_that_gives_other_text", "a_julia_string_is_not_kept",
                    "a_lasting_string_is_kept", "the_callers_own_characters", "the_librarys_own_string_class",
                    "strings_still_pass_everywhere_else", "what_only_looks_like_one"]

# Regenerated each run: it holds absolute, machine-local paths.
function ovl_toml(aot::Bool)
    path = joinpath(OVL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "ov"
    root = "$(escape_string(OVL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(OVL_DIR, "src", "view.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(OVL_DIR, "src")))"]
    aot_thunks = $(aot)

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    return path
end

function ovl_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("the members of a library's own view of characters, live", :libJLCS, :clangxx)
@testset "The members of a library's own view of characters, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(OVL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = ovl_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "the compiler says which classes are views" begin
        own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]
        @test issubset(["Slice", "Look"], keys(own["views"])) && !haskey(own["views"], "Text") && !haskey(own["views"], "Str")
    end

    @testset "called from Julia, through the JIT" begin
        ovl_check_probe(run_isolated(`$(joinpath(OVL_DIR, "probe_own_view.jl")) $wrapper jit`; timeout = 900), OVL_PROBES)
    end

    @testset "negative check: read as C strings and with nothing refused, the probe is red" begin
        script = joinpath(mktempdir(), "neutered.jl")
        write(script, """
        using RepliBuild
        const SS = RepliBuild.StdStrings
        SS.view_characters(p::Cstring, view, lib::AbstractString, symbol::AbstractString, fname::AbstractString)::String = unsafe_string(p)
        SS.kept_by_view(x::AbstractString, fname, maker, view) = x
        SS.kept_characters(x::AbstractString, fname, view) = x
        include($(repr(joinpath(OVL_DIR, "probe_own_view.jl"))))
        """)
        v = probe_verdicts(run_isolated(`$script $wrapper jit`; timeout = 900).output)
        for n in ("data_is_size_characters", "a_julia_string_is_not_kept", "the_callers_own_characters", "the_librarys_own_string_class")
            @test startswith(get(v, n, "no PROBE line"), "FAIL")
        end
        @test get(v, "a_member_that_gives_other_text", "") == "PASS"
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(ovl_toml(true))
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        ovl_check_probe(run_isolated(`$(joinpath(OVL_DIR, "probe_own_view.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], OVL_PROBES))
    end
end
end # requires
