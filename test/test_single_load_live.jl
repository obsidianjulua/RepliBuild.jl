# =============================================================================
# The build does not load the library it built, live (2026-12-02)
#
# A library's static initializers run each time its file is loaded into a
# process, and a library may refuse a second time. llama.cpp's ggml does: it
# installs a terminate handler and asserts the handler was not there already.
# From #174 the build asked "does a wrapper find the constructor a std::string
# is built with" by OPENING the library at every metadata extraction, right
# after `create_library`'s own check had opened and closed the same file, and
# every build of the Hub's llama.cpp ended in `abort()`. No fixture had such
# an initializer, so 12 CI cells and a full Windows run were green.
#
# And the check itself was a load in the building process, so a session that
# built a library and then loaded its wrapper loaded the final file twice
# (4.6.0 and before). The build now loads nothing: the check runs in a
# process of its own, and the questions are read from symbol tables.
#
# test/single_load_test/once.cpp ends the process that loads one file of it
# twice. It takes and returns std::string, so the build records the string's
# constructor (the question that was asked by loading) and links more than
# once. The build runs in a child, since the failure is a dead process; a
# second child wraps the library and calls it; a third builds, wraps and
# calls in one process, as a session at the REPL does.
#
# Needs the C++ toolchain and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SL_DIR = joinpath(@__DIR__, "single_load_test")

function sl_toml()
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(SL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(SL_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "single_load"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(SL_DIR))"

    [compile]
    flags = ["-std=c++17", "-O1", "-fPIC"]
    source_files = ["$(escape_string(joinpath(SL_DIR, "once.cpp")))"]
    include_dirs = ["$(escape_string(SL_DIR))"]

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
    return toml_path
end

if requires("the build does not load the library it built, live", :libJLCS, :clangxx)
@testset "The build does not load the library it built, live" begin
    toml = sl_toml()
    # The children must not inherit a record of loads from this process.
    env = ("REPLIBUILD_JULIA_ENV" => "none", "REPLIBUILD_ONCE_LOADED" => nothing)

    built = withenv(env...) do
        run_isolated(`$(joinpath(SL_DIR, "build.jl")) $toml`; timeout = 900)
    end
    bv = probe_verdicts(built.output)
    @testset "the build survives a library that refuses a second load" begin
        @test built.ok
        @test !occursin("loaded twice in one process", built.output)
        @test get(bv, "build", "no PROBE line") == "PASS"
        @test haskey(bv, "PROBE_DONE")
    end

    @testset "and it was the build this is about" begin
        # The library was linked more than once, and the building process
        # loaded none of those files: the fixture counts its loads in the
        # process's environment, the build prints a line per link.
        links = count(l -> occursin(r"^\s*link: .*single_load", l), split(built.output, '\n'))
        loads = tryparse(Int, get(bv, "loads", ""))
        @test links >= 2
        @test loads == 0
        # The question was asked: the string's constructor is recorded, with
        # an answer. Without one the old build would have opened nothing and
        # this file would prove nothing.
        md_path = joinpath(SL_DIR, "julia", "compilation_metadata.json")
        @test isfile(md_path)
        ra = isfile(md_path) ? get(RepliBuild._read_json(md_path), "record_abi", Dict()) : Dict()
        asked = [get(e["string_layout"], "constructor_bound", missing)
                 for e in values(ra) if e isa AbstractDict && haskey(e, "string_layout") &&
                 haskey(e["string_layout"], "constructor")]
        @test !isempty(asked)
        @test all(a -> a isa Bool, asked)
    end

    @testset "the wrapper builds, takes and returns the strings" begin
        r = withenv(env...) do
            run_isolated(`$(joinpath(SL_DIR, "probe.jl")) $toml`; timeout = 600)
        end
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for name in ("guarded", "string_parameter_and_return", "string_built_by_the_library", "string_parameter")
            @test (name, get(v, name, "no PROBE line")) == (name, "PASS")
        end
    end

    @testset "one session builds the library, then loads its wrapper and calls it" begin
        toml2 = sl_toml()                      # from nothing again: this session links
        r = withenv(env...) do
            run_isolated(`$(joinpath(SL_DIR, "session.jl")) $toml2`; timeout = 900)
        end
        v = probe_verdicts(r.output)
        @test r.ok
        @test !occursin("loaded twice in one process", r.output)
        @test haskey(v, "PROBE_DONE")
        @test count(l -> occursin(r"^\s*link: .*single_load", l), split(r.output, '\n')) >= 2
        @test get(v, "built", "no PROBE line") == "PASS"
        @test get(v, "called", "no PROBE line") == "PASS"
        # The wrapper's own load is the session's only one.
        @test get(v, "loads_before_wrapper", "") == "0"
        @test get(v, "loads", "") == "1"
    end
end
end # requires
