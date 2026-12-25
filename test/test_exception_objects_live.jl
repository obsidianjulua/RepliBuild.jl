# =============================================================================
# The C++ exception object, live (2026-12-23)
#
# What a library says about an error is often in the exception object and not in
# its what() (Poco::Exception, toml::parse_error, simdjson_error). Until this,
# only the what() text crossed. exception_object_test is built and wrapped, and
# its wrapper is called from Julia in a child, once with its thunks compiled by
# the JIT and once with a compiled thunks library
# (and once more with that library linked against another dialect's libJLCS,
# which the wrapper serves through the JIT: `JITManager.open_thunks_library`)
#
#   * the Julia exception names the object's class, whatever was thrown;
#   * the object is seen as its class or a base of it, at the address C++ gives
#     that part, and is the thrown object itself, never a copy;
#   * it lives as long as Julia holds the exception or the object, across any
#     number of calls and collections, and is destroyed exactly once;
#   * a Julia error that crossed C++ is still the error it was.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

if requires("C++ exception objects, live", :libJLCS, :clangxx)
@testset "C++ exception objects, live" begin
    dir = joinpath(mktempdir(), "exception_object_test")
    cp(joinpath(@__DIR__, "exception_object_test"), dir)
    toml_path = joinpath(dir, "replibuild.toml")

    # Compiled thunks last: the wrapper file is one, written again.
    for aot in (false, true)
        write(toml_path, """
        [project]
        name = "eolib"
        root = "$(escape_string(dir))"

        [compile]
        flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
        include_dirs = ["include"]
        source_files = ["src/exc.cpp"]
        aot_thunks = $aot

        [link]
        enable_lto = false
        optimization_level = "0"

        [binary]
        type = "shared"

        [wrap]
        language = "cpp"
        """)
        RepliBuild.build(toml_path)
        wrapper = RepliBuild.wrap(toml_path)
        code = read(wrapper, String)
        own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]

        @testset "the build's rows (aot_thunks = $aot)" begin
            rows = own["exceptions"]
            @test sort!(collect(keys(rows))) ==
                  ["Error", "Exception", "FileError", "Located", "Reason", "Refusal", "SyntaxError", "Unrelated"]
            # Which are a std::exception is the compiler's answer; the others
            # are there because the library throws them or a class derived from them.
            @test sort!([k for (k, r) in rows if !r["std"]]) == ["Located", "Reason", "Refusal"]
            @test rows["Error"]["name"] == "eo::Error"
            @test collect(keys(own["not_exceptions"])) == ["Hidden"]
            # No other row changed its section, and no helper is API.
            @test !any(k -> startswith(k, "exception:"), keys(own["types"]))
            @test !any(s -> startswith(s["key"], "exception:"), own["skipped"])
            exported = RepliBuild.Compiler._runtime_defined_names(joinpath(dirname(wrapper), "libeolib." * Base.Libc.Libdl.dlext))
            @test all(r -> r["symbol"] in exported, values(rows))
            @test !occursin(r"function \w*excas", code)
            @test !occursin("exception_ptr", code)
            @test count("RepliBuild.CxxExceptions.class_row(", code) == 9
        end

        stale = aot && Sys.islinux() ? (false, true) : (false,)
        @testset "called from Julia (aot_thunks = $aot, another dialect's = $other)" for other in stale
            other && restamp_thunks!(joinpath(dirname(wrapper), "libeolib_thunks.so"))
            @test occursin("invoke_aot", code) == aot
            r = run_isolated(`-t 4 $(joinpath(dir, "probe.jl")) $wrapper`; timeout = 900)
            v = probe_verdicts(r.output)
            for line in eachline(IOBuffer(r.output))
                startswith(line, "LEAK") && @info "exception objects (aot_thunks = $aot, another dialect's = $other): $line"
            end
            @test r.ok
            @test occursin("this RepliBuild speaks dialect", r.output) == other
            @test haskey(v, "PROBE_DONE")
            names = [m.captures[1] for m in eachmatch(r"^probe\(\"(\w+)\"\)"m, read(joinpath(dir, "probe.jl"), String))]
            @test length(names) == 13
            for name in names
                verdict = get(v, name, "no PROBE line")
                @test (name, startswith(verdict, "PASS") ? "PASS" : verdict) == (name, "PASS")
            end
        end
    end
end
end # requires
