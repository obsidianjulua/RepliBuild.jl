# =============================================================================
# A view of characters C++ hands to Julia is text, live (2026-12-23)
#
# The rules of test_text_views.jl's second half, on a library: text_views_back_test
# is built and wrapped, and called from Julia in a child, through the JIT and through
# thunks compiled ahead of time.
#
#   * a function that returns a view, the standard one or the library's own, by value or
#     by `const&`, gives a `String`: a copy, every byte of it, read before anything the
#     call was given ends; what it gave before is `<name>_struct` or `<name>_ptr`;
#   * a view an object holds reads as a `String` where the object is, by a path and
#     through the pointer a Julia callback is given, and is not written from Julia;
#   * a record of a pointer and a number, a class that owns its characters, a view of
#     bytes that are no `char` and one of wide characters are what they were.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const TVB_DIR = joinpath(@__DIR__, "text_views_back_test")
const TVB_PROBES = ["returned_by_value", "returned_by_reference", "over_what_it_was_given", "overloads_and_names",
                    "member_functions", "members_of_an_object", "a_member_is_not_written", "in_a_callback",
                    "what_only_looks_like_one"]

# Regenerated each run: it holds absolute, machine-local paths.
function tvb_toml(aot::Bool)
    path = joinpath(TVB_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "tvb"
    root = "$(escape_string(TVB_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(TVB_DIR, "src", "back.cpp")))"]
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

function tvb_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("views of characters handed to Julia, live", :libJLCS, :clangxx)
@testset "Views of characters handed to Julia, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(TVB_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = tvb_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]

    @testset "the compiler says which types are views" begin
        views = own["views"]
        std_view = only(k for k in keys(views) if startswith(k, "basic_string_view<char"))
        @test sort!(collect(keys(views))) == sort(["Slice", std_view])
        for (k, v) in views
            @test v["version"] == RepliBuild.StdStrings.VIEW_CONVENTION
            @test startswith(v["read_symbol"], "replibuild_own_viewread_")
            @test own["members"]["types"][k]["how"] == "view"
        end
        # Asked by its declarations and refused; returned, and still no text.
        @test any(s -> s["key"] == "Bytes" && occursin("named no view of characters", s["reason"]), own["skipped"])
    end

    @testset "the wrapper: which functions give a String" begin
        given = Set(String(m.captures[1]) for m in eachmatch(r"\nfunction tvb_(\w+)\([^\n]*\)::String\n", code))
        @test issubset(["word", "nothing", "word_quiet", "kept", "kept_quiet", "slice", "kept_slice", "trimmed", "after_space",
                        "own_tail", "label", "title", "Node_kind", "Node_name", "Node_tag", "Leaf_kind"], given)
        @test isempty(intersect(["entry", "owner", "bytes", "wide", "words"], given))
        @test !occursin("function tvb_title_struct()::", code) && length(collect(eachmatch(r"\nfunction tvb_title_struct\(", code))) == 1
    end

    @testset "called from Julia, through the JIT" begin
        tvb_check_probe(run_isolated(`$(joinpath(TVB_DIR, "probe_back.jl")) $wrapper jit`; timeout = 900), TVB_PROBES)
    end

    @testset "negative check: with the reader neutered the probe is red" begin
        script = joinpath(mktempdir(), "neutered.jl")
        write(script, """
        using RepliBuild
        RepliBuild.StdStrings.read_view(p::Ptr, reader::Ptr{Cvoid}, fname)::String = "neutered"
        include($(repr(joinpath(TVB_DIR, "probe_back.jl"))))
        """)
        v = probe_verdicts(run_isolated(`$script $wrapper jit`; timeout = 900).output)
        @test haskey(v, "PROBE_DONE")
        for n in ("returned_by_value", "returned_by_reference", "over_what_it_was_given", "members_of_an_object", "in_a_callback")
            @test startswith(get(v, n, "no PROBE line"), "FAIL")
        end
        @test get(v, "what_only_looks_like_one", "") == "PASS"
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(tvb_toml(true))
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        tvb_check_probe(run_isolated(`$(joinpath(TVB_DIR, "probe_back.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], TVB_PROBES))
    end
end
end # requires
