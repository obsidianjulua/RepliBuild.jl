# =============================================================================
# Headers compiled as a unit of their own, live (2026-12-02)
#
# test_header_sources.jl (unit) checks the key, what load refuses and the
# unit's text. This builds test/header_sources_test, whose `hu/api.h` DEFINES
# functions with external linkage, uses `hu/point.h` without including it,
# and is included by none of the library's sources: not listed (its
# functions are not in the library, as before), listed as C and as C++ (one
# definition each, called through the wrapper in a child; in C++ the forced
# unit leaves the header out and says why), and listed wrongly (a build
# error naming the header).
# Needs clang, clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const HEADER_SOURCES_DIR = joinpath(@__DIR__, "header_sources_test")

if requires("[compile] header_sources, live", :libJLCS, :clangxx)
@testset "[compile] header_sources, live" begin
    toml_path = joinpath(HEADER_SOURCES_DIR, "replibuild.toml")
    src = joinpath(HEADER_SOURCES_DIR, "src", "lib.c")
    inc = joinpath(HEADER_SOURCES_DIR, "include")
    md_path() = joinpath(built_output(toml_path), "compilation_metadata.json")
    lib_path() = joinpath(built_output(toml_path), "libheadersources." * Base.Libc.Libdl.dlext)
    wrapper = joinpath(HEADER_SOURCES_DIR, "julia", "Headersources.jl")
    cache = joinpath(HEADER_SOURCES_DIR, ".replibuild_cache")
    api_functions = ["hu_sum", "hu_scaled"]

    # Regenerated per build: it holds absolute, machine-local paths.
    function write_toml(; language::String, units::Vector{String}, shim_headers::Vector{String} = String[])
        flags = language == "cpp" ? ["-O2", "-fPIC", "-std=c++17", "-fstandalone-debug"] : ["-O2", "-fPIC"]
        write(toml_path, """
        [project]
        name = "headersources"
        # escape_string on every interpolated path: TOML basic strings take escapes.
        root = "$(escape_string(HEADER_SOURCES_DIR))"

        [compile]
        flags = [$(join(repr.(flags), ", "))]
        source_files = ["$(escape_string(src))"]
        include_dirs = ["$(escape_string(inc))"]
        header_sources = [$(join(repr.(units), ", "))]

        [link]
        enable_lto = false
        optimization_level = "2"

        [binary]
        type = "shared"

        [wrap]
        language = "$language"
        shim_headers = [$(join(repr.(escape_string.(shim_headers)), ", "))]

        [cache]
        enabled = false
        """)
    end
    function build_logged()
        mktemp() do path, io
            redirect_stdout(io) do
                RepliBuild.build(toml_path)
            end
            close(io)
            read(path, String)
        end
    end
    function build_error()
        try
            redirect_stdout(devnull) do
                RepliBuild.build(toml_path)
            end
            nothing
        catch e
            sprint(showerror, e)
        end
    end
    exported() = RepliBuild.Compiler._runtime_defined_names(lib_path())
    function probe(language)
        r = run_isolated(`$(joinpath(HEADER_SOURCES_DIR, "probe_header_sources.jl")) $wrapper $language`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["library_source_function", "header_source_functions"]
        language == "cpp" && push!(names, "header_source_class")
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end

    @testset "not listed: the header's functions are not in the library, as before" begin
        write_toml(language = "c", units = String[])
        log = build_logged()
        @test !occursin("header sources:", log)
        @test !isfile(joinpath(cache, "replibuild_header_sources.c"))
        dyn = exported()
        @test dyn !== nothing && "hu_norm1" in dyn
        @test dyn !== nothing && !any(in(dyn), api_functions)
    end

    @testset "listed, C: compiled once, in the order listed, and callable" begin
        write_toml(language = "c", units = ["hu/point.h", "hu/api.h"])
        log = build_logged()
        @test occursin("header sources: 2 header(s) compiled once, as a unit of their own", log)
        unit = joinpath(cache, "replibuild_header_sources.c")
        @test isfile(unit)
        @test occursin("#include \"hu/point.h\"\n#include \"hu/api.h\"\n", read(unit, String))
        dyn = exported()
        @test dyn !== nothing && all(in(dyn), vcat(api_functions, ["hu_norm1"]))
        md = RepliBuild._read_json(md_path())
        @test issubset(api_functions, Set(String(f["mangled"]) for f in md["functions"]))
        RepliBuild.wrap(toml_path)
        probe("c")
    end

    @testset "listed, C++: no other unit includes the header, and the forced unit says so" begin
        write_toml(language = "cpp", units = ["hu/point.h", "hu/api.h"])
        log = build_logged()
        @test occursin("header sources: 2 header(s) compiled once", log)
        @test isfile(joinpath(cache, "replibuild_header_sources.cpp"))
        @test !isfile(joinpath(cache, "replibuild_header_sources.c"))     # the C build's unit is gone
        @test !occursin("multiple definition", log)
        md = RepliBuild._read_json(md_path())
        # HuBox is declared in the header source; its inline constructor is
        # declared and defined nowhere, and the unit that would define it may
        # not include the header. Known up front, with that reason, never
        # found after the fact as a header that defines functions.
        skipped = [s for s in md["inline_constructors"]["skipped"] if s["class"] == "HuBox"]
        @test length(skipped) == 1
        if length(skipped) == 1
            @test occursin("its header is in [compile] header_sources (api.h)", skipped[1]["reason"])
        end
        @test !any(s -> occursin("defines functions the library's own unit defines", String(s["reason"])),
                   md["inline_constructors"]["skipped"])
        @test isempty(md["inline_constructors"]["forced"])
        dyn = exported()
        @test dyn !== nothing && all(in(dyn), vcat(api_functions, ["hu_box_area", "hu_norm1"]))
        RepliBuild.wrap(toml_path)
        probe("cpp")
    end

    @testset "a header that does not compile in its place is a build error naming it" begin
        # hu/api.h uses hu/point.h without including it.
        write_toml(language = "c", units = ["hu/api.h"])
        err = build_error()
        @test err !== nothing
        if err !== nothing
            @test occursin("[compile] header_sources: `hu/api.h` does not compile:", err)
            @test occursin("list first a header that declares what a later one uses", err)
        end
        write_toml(language = "c", units = ["hu/point.h", "hu/nosuch.h"])
        err = build_error()
        @test err !== nothing
        if err !== nothing
            @test occursin("`hu/nosuch.h` does not compile after `hu/point.h`", err)
            @test occursin("not found", err)
        end
    end

    @testset "the same header in [wrap] shim_headers under another spelling is a build error" begin
        write_toml(language = "cpp", units = ["hu/point.h", "hu/api.h"],
                   shim_headers = [joinpath(inc, "hu", "api.h")])
        err = build_error()
        @test err !== nothing
        if err !== nothing
            @test occursin("[compile] header_sources: $(joinpath(inc, "hu", "api.h")) is also included by every generated unit", err)
        end
    end
end
end # requires
