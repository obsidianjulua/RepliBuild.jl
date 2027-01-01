# =============================================================================
# A class whose source declares no constructor, made from Julia, live (2026-12-31)
#
# C++ gives such a class an implicit default constructor (`Lock l;`,
# `new Lock()`), and the debug information says nothing of it until the
# library's own code makes one. So concurrencpp's `async_lock` had its
# functions wrapped and no way to make the object they are called on. The
# build now tries `new T()` for each such class and keeps what compiles.
#
# Beside it: `Clip()` is the zeroed record, whose vtable pointer is null, and a
# virtual call on it ended the process. It is an ArgumentError now.
#
# Builds test/implicit_ctor_test and calls the wrapper in a child. The rules
# themselves are test_implicit_ctor.jl's. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const ICL_SRC = joinpath(@__DIR__, "implicit_ctor_test")
const ICL_PROBES = ["a_class_that_cannot_be_copied", "a_virtual_destructor_alone", "a_class_with_virtual_functions",
                    "a_class_delete_through_a_pointer_may_be_wrong_for",
                    "an_aggregate_that_owns_memory", "what_cpp_does_not_make", "a_virtual_call_on_a_zeroed_record",
                    "a_record_a_constructor_ran_on"]

if requires("a class whose source declares no constructor, live", :libJLCS, :clangxx)
@testset "A class whose source declares no constructor, live" begin
    dir = joinpath(mktempdir(), "implctor")
    cp(ICL_SRC, dir)
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "implctor"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++17", "-O2", "-fPIC"]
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
    withenv("REPLIBUILD_JULIA_ENV" => "none") do
        redirect_stdout(devnull) do
            RepliBuild.build(toml_path)
            RepliBuild.wrap(toml_path)
        end
    end
    md = RepliBuild._read_json(joinpath(dir, "julia", "compilation_metadata.json"))
    heap = md["heap_constructors"]
    implicit = Set{String}(String(r["class"]) for r in heap["bound"] if get(r, "implicit", false) == true)

    @testset "the compiler decides which classes have one" begin
        for c in ("Lock", "Named", "Clip", "Knob", "Options", "Box<int>")
            @test (c, c in implicit, haskey(heap["deleters"], c)) == (c, true, true)
        end
        # (`Loose`: the build cannot include its header, which costs the others nothing.)
        for c in ("Plain", "Bound", "Shape", "Fixed", "Tally", "Loose")
            @test (c, haskey(md["struct_definitions"], c), c in implicit) == (c, true, false)
        end
        # Those left out are no gap of the library, and are not reported as one.
        @test !any(f -> f["class"] in ("Plain", "Bound", "Shape"), heap["skipped"])
        # `Loose` the compiler was never asked about, and the wrap says so.
        @test [get(f, "unasked", false) for f in heap["skipped"] if f["class"] == "Loose"] == [true]
        @test !("Plain" in heap["plain"])
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(dir, "probe.jl")) $(joinpath(dir, "julia", "Implctor.jl"))`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in ICL_PROBES
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(ICL_PROBES)
    end
end
end # requires
