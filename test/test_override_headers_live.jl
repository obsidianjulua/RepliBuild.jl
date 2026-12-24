# =============================================================================
# The headers of the override unit are judged where it includes them, live
#
# The unit that derives from a library's classes (`OverrideUnit`) includes
# their headers, as the forced and the ownership unit do, and a header can be
# one the library compiles once (pool-inl.h: a second inclusion defines
# `meter::read` twice). That one leaves the unit. The others stay, though
# pool.h compiles only after front.h: asked by itself it does not compile, and
# `meter` was refused for it ("its header does not compile on its own").
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

if requires("the override unit's headers, live", :libJLCS, :clangxx)
@testset "The override unit's headers are judged where it includes them, live" begin
    dir = joinpath(mktempdir(), "overheader")
    cp(joinpath(@__DIR__, "override_header_test"), dir)
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "overheader"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++17", "-O2", "-fPIC"]
    source_files = ["$(escape_string(joinpath(dir, "lib.cpp")))"]
    include_dirs = ["$(escape_string(dir))"]

    [link]
    enable_lto = false

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [cache]
    enabled = false
    """)
    withenv("REPLIBUILD_JULIA_ENV" => "none") do
        RepliBuild.build(toml_path)
        RepliBuild.wrap(toml_path)
    end
    md = RepliBuild._read_json(joinpath(dir, "julia", "compilation_metadata.json"))

    @testset "the fixture has the shape" begin
        @test basename.(md["struct_definitions"]["meter"]["member_definition_files"]) == ["pool-inl.h"]
    end

    @testset "both classes have a subclass, and the defining header is in no unit" begin
        over = md["overrides"]
        @test sort!(String[c["class"] for c in over["classes"]]) == ["meter", "sink"]
        @test isempty(over["skipped"])
        text = read(RepliBuild.OverrideUnit.unit_path(RepliBuild.ConfigurationManager.load_config(toml_path)), String)
        @test !occursin("pool-inl.h", text)
        @test occursin("front.h", text) && occursin("pool.h", text)
    end

    @testset "the library calls the Julia functions" begin
        r = withenv("REPLIBUILD_JULIA_ENV" => "none") do
            run_isolated(`-e $("""
            using RepliBuild
            include($(repr(joinpath(dir, "julia", "Overheader.jl"))))
            const O = Overheader
            probe(name, f) = (v = try f() catch e; sprint(showerror, e) end;
                              println("PROBE ", name, ": ", v === true ? "PASS" : "FAIL " * string(v)); flush(stdout))
            probe("meter", () -> O.oh_metered(O.Managedmeter(; read = p -> 41)) == 41)
            probe("sink", () -> O.oh_feed(O.Managedsink(; put = v -> 10v), 4) == 40)
            println("PROBE_DONE")
            """)`; timeout = 600)
        end
        v = probe_verdicts(r.output)
        @test r.ok && haskey(v, "PROBE_DONE")
        for name in ("meter", "sink")
            @test (name, get(v, name, "no PROBE line")) == (name, "PASS")
        end
    end
end
end # requires
