# =============================================================================
# A class an amalgamated source declares, live (2026-12-23)
#
# An amalgamated library is one source file with every header pasted into it
# (simdjson.cpp), so the debug info declares its classes in no header, and a
# unit cannot include the source without defining the library twice. Such a
# library ships a header with the same declarations: named in `[wrap]
# shim_headers`, it is what the forced unit includes for a class it declares
# with the same size. test/amalgam_test has one such class, one the header
# declares with another layout, and one in no header, which stay refused, with
# what to do. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
get!(ENV, "REPLIBUILD_JULIA_ENV", "none")

if requires("a class declared in the library's source, live", :libJLCS, :clangxx)
@testset "a class declared in the library's source, live" begin
    dir = joinpath(mktempdir(), "amalgam_test")
    cp(joinpath(@__DIR__, "amalgam_test"), dir)
    toml_path = joinpath(dir, "replibuild.toml")
    write_toml(shims) = write(toml_path, """
        [project]
        name = "amalgam"
        root = "$(escape_string(dir))"

        [compile]
        flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
        source_files = ["src/amal.cpp"]
        include_dirs = ["include"]

        [link]
        enable_lto = false
        optimization_level = "2"

        [binary]
        type = "shared"

        [wrap]
        language = "cpp"
        shim_headers = [$(join(repr.(shims), ", "))]

        [cache]
        enabled = false
        """)
    quiet(f) = redirect_stdout(f, devnull)
    function forced_and_skipped()
        md = RepliBuild._read_json(joinpath(built_output(toml_path), "compilation_metadata.json"))
        plans = (md["inline_constructors"], md["inline_methods"])
        (Set(String(r["symbol"]) for p in plans for r in p["forced"]),
         Dict(String(r["symbol"]) => String(r["reason"]) for p in plans for r in p["skipped"]))
    end

    @testset "the shipped header declares it: its inline functions are compiled and callable" begin
        write_toml(["amal.h"])
        quiet(() -> RepliBuild.build(toml_path))
        (forced, skipped) = forced_and_skipped()
        for s in ("_ZN4amal7Counter4bumpEv", "_ZNK4amal7Counter3getEv")
            @test (s, s in forced) == (s, true)
        end
        # Another layout in the header, and no header at all: not adopted.
        for s in ("_ZNK4amal6Shared5firstEv", "_ZNK4amal6Kernel3runEv")
            @test (s, s in forced) == (s, false)
            @test occursin("declared in no header the unit can include", get(skipped, s, "")) &&
                  occursin("name that header in [wrap] shim_headers", get(skipped, s, ""))
        end
        wrapper = quiet(() -> RepliBuild.wrap(toml_path))
        r = run_isolated(`$(joinpath(@__DIR__, "amalgam_test", "probe.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in ("library_function", "inline_members_of_a_class_the_source_declares")
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
    end

    @testset "no header named: refused, and the reason says what to add" begin
        write_toml(String[])
        quiet(() -> RepliBuild.build(toml_path))
        (forced, skipped) = forced_and_skipped()
        @test !("_ZN4amal7Counter4bumpEv" in forced)
        @test occursin("name that header in [wrap] shim_headers", get(skipped, "_ZN4amal7Counter4bumpEv", ""))
    end
end
end # requires
