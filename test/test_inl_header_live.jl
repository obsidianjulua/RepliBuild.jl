# =============================================================================
# A header that defines functions and compiles only after another one, live
# (2026-12-23)
#
# A compiled library keeps its classes' out-of-class members in a header one
# of its sources includes (spdlog's `details/thread_pool-inl.h`). The build
# finds that header from the DWARF and includes it in the forced and the
# ownership unit, where it defines the library's functions a second time. The
# check for such headers compiles each after its class's header alone; where
# the class's header needs another one first, that compile failed, the header
# was taken to define nothing, and each unit was refused whole (spdlog: no
# returned `shared_ptr` was ended). It is now judged in the unit's own include
# block (`Compiler._defining_headers_in_block`).
#
# test/inl_header_test: pool.h uses an enum front.h declares, pool-inl.h
# defines pool's members. The control, -DRP_SELF_CONTAINED, has a pool.h that
# compiles by itself.
#
# Needs libJLCS and clang++.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const INL_SRC = joinpath(@__DIR__, "inl_header_test")

# Builds and wraps a copy of the fixture: `(dir, metadata, build log)`.
function inl_build(define::String)
    dir = joinpath(mktempdir(), "inlheader")
    cp(INL_SRC, dir)
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "inlheader"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++17", "-O2", "-fPIC"$(isempty(define) ? "" : ", \"-D$define\"")]
    source_files = ["$(escape_string(joinpath(dir, "lib.cpp")))"]
    include_dirs = ["$(escape_string(dir))"]

    [link]
    enable_lto = false
    optimization_level = "2"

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
    log = mktemp() do path, io
        withenv("REPLIBUILD_JULIA_ENV" => "none") do
            redirect_stdout(io) do
                RepliBuild.build(toml_path)
                RepliBuild.wrap(toml_path)
            end
        end
        close(io)
        read(path, String)
    end
    return (dir, RepliBuild._read_json(joinpath(dir, "julia", "compilation_metadata.json")), log)
end

if requires("a defining header that compiles only after another, live", :libJLCS, :clangxx)
@testset "A defining header that compiles only after another, live" begin
    (dir, md, log) = inl_build("")
    (_, cmd, clog) = inl_build("RP_SELF_CONTAINED")
    syms(m, key) = sort!(String[String(f["symbol"]) for f in m["inline_methods"][key]])

    @testset "the fixture has the shape" begin
        for m in (md, cmd)
            @test basename.(m["struct_definitions"]["pool"]["member_definition_files"]) == ["pool-inl.h"]
        end
    end

    @testset "the header is left out of both units, and named" begin
        @test occursin(r"forced unit: left out 1 header\(s\) .*: pool-inl\.h", log)
        @test occursin(r"ownership unit: left out 1 header\(s\) .*: pool-inl\.h", log)
        for unit in ("replibuild_ctors.cpp", "replibuild_own.cpp")
            text = read(joinpath(dir, ".replibuild_cache", unit), String)
            @test !occursin("pool-inl.h", text)
            @test occursin("pool.h", text) && occursin("front.h", text)
        end
        @test occursin(r"forced unit: left out 1 header\(s\) .*: pool-inl\.h", clog)
    end

    @testset "every row is kept, as in the control" begin
        @test "_ZNK2rp7counter5valueEv" in syms(md, "forced")
        @test syms(md, "forced") == syms(cmd, "forced")
        @test isempty(syms(md, "skipped")) && isempty(syms(cmd, "skipped"))
        types(m) = Set{String}(keys(m["ownership"]["types"]))
        @test "front" in types(md)
        @test types(md) == types(cmd)
        @test isempty(md["ownership"]["skipped"]) && isempty(cmd["ownership"]["skipped"])
    end

    @testset "the wrapper calls them, and holds what C++ has to end" begin
        r = withenv("REPLIBUILD_JULIA_ENV" => "none") do
            run_isolated(`-e $("""
            using RepliBuild
            include($(repr(joinpath(dir, "julia", "Inlheader.jl"))))
            const I = Inlheader
            probe(name, ok, detail = "") = (println("PROBE ", name, ": ", ok ? "PASS" : "FAIL " * string(detail)); flush(stdout))
            c = Ref(I.rp_make_counter(7))
            v = GC.@preserve c I.rp_counter_value(Base.unsafe_convert(Ptr{I.counter}, c))
            probe("counter", v == 7, v)
            f = I.rp_make_front("a name long enough to be on the heap")
            probe("front_held", f isa RepliBuild.CxxObjects.Owned, typeof(f))
            n = I.rp_front_submit(f, 5, I.policy(0))       # through pool::post, the library's own
            probe("front_submit", n == 1, n)
            p = I.rp_make_pool(3)
            probe("pool_held", p isa RepliBuild.CxxObjects.Owned, typeof(p))
            RepliBuild.release!(f); RepliBuild.release!(p)
            println("PROBE_DONE")
            """)`; timeout = 600)
        end
        v = probe_verdicts(r.output)
        @test r.ok && haskey(v, "PROBE_DONE")
        for name in ("counter", "front_held", "front_submit", "pool_held")
            @test (name, startswith(get(v, name, "no PROBE line"), "PASS")) == (name, true)
        end
    end
end
end # requires
