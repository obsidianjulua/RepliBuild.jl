# =============================================================================
# A wrapper's names do not hold the directory it was built in, live (2026-12-31)
#
#     std::all_of(p, p + n, [](float x) { return x == 0.0f; });
#
# DWARF gives a closure's class no name, and the build called it by the first
# typedef that names it: a member of a libstdc++ template, `type<(lambda at
# /home/…/a.cpp:14:34), …>`. The wrapper exported a struct, and a function making
# a zeroed one, under that path (five on llama.cpp), so one library built in two
# directories gave two modules. A class template of the library's over a closure
# (`cl::Guard<(lambda at …)>`) is the same.
#
# This builds test/closure_name_test in two directories, compares the names the
# two modules bind, and calls both from children. The library-free half is
# test_closure_names.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CLOSURE_NAME_DIR = joinpath(@__DIR__, "closure_name_test")

if requires("a closure's name, live", :libJLCS, :clangxx)
@testset "A wrapper's names do not hold the build's directory, live" begin
    function built(dir)
        root = joinpath(mktempdir(), dir)
        mkpath(root)
        for f in ("closures.h", "closures.cpp")
            cp(joinpath(CLOSURE_NAME_DIR, f), joinpath(root, f))
        end
        toml = joinpath(root, "replibuild.toml")
        write(toml, """
        [project]
        name = "closures"
        root = "$(escape_string(root))"

        [compile]
        source_files = ["$(escape_string(joinpath(root, "closures.cpp")))"]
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
        return (; root, out, wrapper = joinpath(root, "julia", "Closures.jl"))
    end

    cases = ["count_front", "all_zero", "guarded", "from_header", "named_closure", "exported_instance"]
    names_of = map(("first_place", "another_place")) do dir
        b = built(dir)
        @test occursin(r"wrap: \d+ record\(s\) of a lambda or another type with no name", b.out)
        r = run_isolated(`$(joinpath(CLOSURE_NAME_DIR, "probe.jl")) $(b.wrapper)`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        ns = [String(l[6:end]) for l in split(r.output, '\n') if startswith(l, "NAME ")]
        @test "count_front" in ns && "Row" in ns && "Twice" in ns
        @test filter(n -> occursin(dir, n), ns) == String[]
        # The closures of the source file reach nothing exported.
        @test filter(n -> occursin("closures_cpp", n) || startswith(n, "type_"), ns) == String[]
        ns
    end
    @test names_of[1] == names_of[2]
end
end # requires
