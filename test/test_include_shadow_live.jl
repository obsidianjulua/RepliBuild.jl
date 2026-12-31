# =============================================================================
# A dependency with headers named like the C library's, live (2026-12-31)
#
# test_include_shadow.jl (unit) holds the include path. This builds
# test/include_shadow_test/lib (`src/features.h`, `src/time.h`) as a git and a
# local dependency, in C and C++, wraps it and
# calls it in a child: the system's `<time.h>` and `<features.h>` where the
# library writes angle brackets, its own where it writes quotes, from `src/`
# and from another folder, and its own `<own.h>`, which the system lacks. Then
# the same tree as a project `discover` scans where it is.
# The git repository is made here: no network.
# Needs git, clang++ (for C++) and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const INCLUDE_SHADOW_LIB = joinpath(@__DIR__, "include_shadow_test", "lib")

function _include_shadow_repo()
    repo = realpath(mktempdir())
    cp(INCLUDE_SHADOW_LIB, repo; force = true)
    withenv("GIT_CONFIG_GLOBAL" => "/dev/null", "GIT_CONFIG_NOSYSTEM" => "1",
            "GIT_AUTHOR_NAME" => "t", "GIT_AUTHOR_EMAIL" => "t@example.invalid",
            "GIT_COMMITTER_NAME" => "t", "GIT_COMMITTER_EMAIL" => "t@example.invalid") do
        for a in (`init -q`, `add -A`, `commit -q -m lib`, `tag v1`)
            run(pipeline(RepliBuild.Tools.tool_cmd(`git -C $repo $a`); stdout = devnull))
        end
    end
    bare = joinpath(realpath(mktempdir()), "lib.git")
    run(RepliBuild.Tools.tool_cmd(`git clone -q --bare $repo $bare`))
    return repo, bare
end

const INCLUDE_SHADOW_PROBE = raw"""
    using RepliBuild
    M = include(ARGS[1])
    call(f, a...) = Base.invokelatest(getfield(M, f), a...)
    check(name, got, want) = println("PROBE ", name, ": ", got == want ? "PASS" : "FAIL got $got")
    check("own_features", call(:is_features), 3)
    check("own_time", call(:is_ticks), 60)
    check("system_time", (call(:is_leap_day, 2024), call(:is_leap_day, 2023)), (1, 0))
    check("from_another_folder", call(:is_far), 27)
    # The wrap's own walk of the headers has the build's include path too.
    check("header_constants", (Int(M.kFeature_A), Int(M.kFeature_B)), (1, 2))
    println("PROBE_DONE")
    """

if requires("headers named like the C library's, live", :libJLCS, :clangxx)
@testset "headers named like the C library's, live" begin
    repo, bare = _include_shadow_repo()
    ran = 0
    for language in ("c", "cpp"), (kind, dep) in ("git" => "url = $(repr("file://" * bare))\ntag = \"v1\"",
                                                  "local" => "path = $(repr(repo))")
        @testset "$language, $kind dependency" begin
            proj = realpath(mktempdir())
            toml = joinpath(proj, "replibuild.toml")
            write(toml, """
                [project]
                name = "shadow_$(language)_$kind"
                root = "."

                [dependencies.lib]
                type = "$kind"
                $dep

                [compile]
                flags = ["-O2", "-fPIC"]

                [binary]
                type = "shared"

                [wrap]
                language = "$language"
                """)
            if language == "cpp"
                # C++'s own headers include <time.h> and <features.h> as well.
                mkpath(joinpath(proj, "extra"))
                write(joinpath(proj, "extra", "more.cpp"), """
                    #include <ctime>
                    #include <string>
                    #include "features.h"
                    extern "C" int is_more(void) noexcept { std::time_t t = 0; return int(std::string(3, 'x').size() + t) + kFeature_A; }
                    """)
                write(toml, replace(read(toml, String), "[compile]" => "[compile]\nsource_files = [\"extra/more.cpp\"]"))
            end
            RepliBuild.build(toml)
            wrapper = RepliBuild.wrap(toml)
            script = joinpath(proj, "probe.jl")
            write(script, INCLUDE_SHADOW_PROBE)
            r = run_isolated(`$script $wrapper`)
            v = probe_verdicts(r.output)
            @test r.ok
            @test pop!(v, "PROBE_DONE", nothing) == ""
            @test length(v) == 5
            for (name, verdict) in sort!(collect(v))
                @test (name, verdict) == (name, "PASS")
            end
            ran += 1
        end
    end
    @testset "a project scanned in place" begin
        proj = joinpath(realpath(mktempdir()), "shadow_scanned")
        cp(INCLUDE_SHADOW_LIB, proj)
        toml = RepliBuild.discover(proj)
        RepliBuild.build(toml)
        wrapper = RepliBuild.wrap(toml)
        script = joinpath(proj, "probe.jl")
        write(script, INCLUDE_SHADOW_PROBE)
        r = run_isolated(`$script $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test pop!(v, "PROBE_DONE", nothing) == ""
        @test length(v) == 5
        for (name, verdict) in sort!(collect(v))
            @test (name, verdict) == (name, "PASS")
        end
        ran += 1
    end
    @test ran == 5
end
end # requires
