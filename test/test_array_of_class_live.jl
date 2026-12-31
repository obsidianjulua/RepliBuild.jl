# =============================================================================
# A std::array of a class that has `[0]` and no size(), live (2026-12-31)
#
# The build asks its compiler whether an array's ELEMENT is a fixed array too
# (`OwnershipUnit.FIXED_PREAMBLE`). A class like glm::vec answers one question
# (its `[0]` is its own first bytes) and has no answer to the next (it has
# length(), not size()). That was a compile error, and the array around it lost
# its tuple with nothing said. test/array_of_class_test is such a library:
#
#   * the array is a Julia tuple of the class's structs, in every position;
#   * an element that has both is still one more level;
#   * an array the compiler cannot answer for is named by the wrap, with why.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const AOC_DIR = joinpath(@__DIR__, "array_of_class_test")
const AOC_PROBES = ["plain_struct_as_before", "returned", "taken", "written", "class_of_classes", "size_that_is_no_count",
                    "element_that_is_an_array", "vector_of_arrays", "not_asked_keeps_its_struct"]

if requires("a std::array of a class, live", :libJLCS, :clangxx)
@testset "a std::array of a class with [0] and no size(), live" begin
    @testset "the C++ questions: no answer is a no, never a compile error" begin
        src = joinpath(mktempdir(), "guard.cpp")
        guard(block) = (write(src, """
            #include <array>
            #include <type_traits>
            $(block)
            #include "$(joinpath(AOC_DIR, "src", "aoc.hpp"))"
            namespace replibuild_force {
            static_assert(!fixed_is<aoc::Vec>::value && !fixed_is<aoc::Mat>::value, "no size()");
            static_assert(!fixed_is<aoc::Named>::value, "a size() that is no count");
            static_assert(!fixed_is<aoc::Odd>::value && !fixed_is<std::array<aoc::Odd, 2>>::value, "no T{}");
            static_assert(fixed_is<aoc::Pair>::value, "an array of its own");
            static_assert(fixed_is<std::array<aoc::Vec, 3>>::value && fixed_is<std::array<aoc::Vec, 3>>::count == 3, "array");
            static_assert(std::is_same<fixed_desc<std::array<aoc::Vec, 3>>::leaf, aoc::Vec>::value, "leaf");
            static_assert(std::is_same<fixed_desc<std::array<aoc::Pair, 2>>::leaf, int>::value, "two levels");
            }
            """);
            success(pipeline(`clang++ -std=c++17 -fsyntax-only $src`; stdout = devnull, stderr = devnull)))
        block = RepliBuild.OwnershipUnit.FIXED_PREAMBLE
        @test guard(block)
        # Neutered: `size()`, or `T{}`, asked in the body alone.
        for (now, before) in ("decltype(static_cast<std::size_t>(T{}.size())) fixed_count" => "std::size_t fixed_count",
                              "decltype(static_cast<void>(T{}), true) fixed_first" => "bool fixed_first")
            @test occursin(now, block)
            @test !guard(replace(block, now => before))
        end
    end

    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(AOC_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml = joinpath(AOC_DIR, "replibuild.toml")
    write(toml, """
    [project]
    name = "aoc"
    root = "$(escape_string(AOC_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(AOC_DIR, "src", "aoc.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [cache]
    enabled = false
    """)
    log = joinpath(mktempdir(), "wrap.log")
    wrapper = open(log, "w") do io
        redirect_stdout(io) do
            RepliBuild.build(toml)
            RepliBuild.wrap(toml)
        end
    end
    @test isfile(wrapper)
    own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]
    fixed(name) = only(v for (k, v) in own["fixed_arrays"] if occursin("aoc::$name,", k))
    @test (fixed("Vec")["counts"], fixed("Vec")["elem"]["type"]) == ([3], "aoc::Vec")
    @test (fixed("Mat")["counts"], fixed("Mat")["elem"]["type"]) == ([2], "aoc::Mat")
    @test fixed("Pair")["counts"] == [2, 2]

    @testset "an array with no tuple is named, with why" begin
        lines = filter(l -> occursin("no Julia tuple", l), readlines(log))
        @test count(l -> occursin("aoc::Hidden", l) && occursin("could not ask its compiler", l), lines) == 1
        @test count(l -> occursin("aoc::Odd", l), lines) == 1
        @test !any(l -> occursin(r"aoc::(Vec|Mat|Named|Pair|Plain),", l), lines)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(AOC_DIR, "probe_array_of_class.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in AOC_PROBES
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(AOC_PROBES)
    end
end
end # requires
