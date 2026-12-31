# =============================================================================
# The accessor of a variable over a lambda's type, live (2026-12-31)
#
#     template <class F> struct Tally { static int count; };
#     inline auto twice = [](int x) { return 2 * x; };       // Tally<Twice>::count
#
# clang spells the class `Tally<(lambda at /…/tally.h:27:21)>`, and the accessor
# of its static member was named by that: two functions under the path of the
# build, other ones in another checkout (concurrencpp's `callable_vtable<…>::
# s_vtable`). A member C++ code can name keeps its accessor, without the
# directory; one over a closure local to a function has none.
#
# This builds test/closure_global_test in two directories, compares the names the
# two modules bind, and calls both from children. The library-free half is
# test_closure_globals.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CLOSURE_GLOBAL_DIR = joinpath(@__DIR__, "closure_global_test")

if requires("a variable over a closure, live", :libJLCS, :clangxx)
@testset "An accessor's name does not hold the build's directory, live" begin
    function built(dir)
        root = joinpath(mktempdir(), dir)
        mkpath(root)
        for f in ("tally.h", "tally.cpp")
            cp(joinpath(CLOSURE_GLOBAL_DIR, f), joinpath(root, f))
        end
        toml = joinpath(root, "replibuild.toml")
        write(toml, """
        [project]
        name = "tally"
        root = "$(escape_string(root))"

        [compile]
        source_files = ["$(escape_string(joinpath(root, "tally.cpp")))"]
        include_dirs = ["$(escape_string(root))"]
        flags = ["-std=c++20", "-fPIC", "-g"]

        [link]
        optimization_level = "2"

        [binary]
        type = "shared"

        [wrap]
        language = "cpp"

        [cache]
        enabled = false
        """)
        out = mktemp() do path, io
            redirect_stdout(io) do
                RepliBuild.build(toml)
                RepliBuild.wrap(toml)
            end
            flush(io)
            read(path, String)
        end
        return (; root, out, wrapper = joinpath(root, "julia", "Tally.jl"))
    end

    cases = ["named_closure", "enum_member", "returned_closure", "upcast", "hidden"]
    names_of = map(("first_place", "another_place")) do dir
        b = built(dir)
        @test occursin(r"wrap: 3 global\(s\) of a lambda or another type with no name", b.out)
        @test RepliBuild.Wrapper._names_holding_directory(read(b.wrapper, String), [b.root]) == String[]
        r = run_isolated(`$(joinpath(CLOSURE_GLOBAL_DIR, "probe.jl")) $(b.wrapper)`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        ns = [String(l[6:end]) for l in split(r.output, '\n') if startswith(l, "NAME ")]
        @test filter(n -> occursin(dir, n), ns) == String[]
        # `mode` and `count` over the named closure, `count` over the returned one.
        @test count(n -> occursin(r"^ty_Tally_.*lambda_at_tally_h_\d+_\d+_(count|mode)(_ptr)?$", n), ns) == 6
        ns
    end
    @test names_of[1] == names_of[2]
end
end # requires
