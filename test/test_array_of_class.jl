# test/test_array_of_class.jl — a `std::array` whose element is a class that has
# `[0]` and no size() (2026-12-31). Toolchain-free: the unit's text, and what the
# wrap says of an array the build has no answer for.
#
# The live calls are devtests' test_array_of_class_live.jl.

using Test
using RepliBuild

const _AOC_W = RepliBuild.Wrapper

@testset "what a question's body needs of the type stands in its declaration" begin
    block = RepliBuild.OwnershipUnit.FIXED_PREAMBLE
    declared(f) = String(only(eachmatch(Regex("template <class T> constexpr (.*) $f\\(\\)"), block)).captures[1])
    @test occursin("decltype(", declared("fixed_count")) && occursin("T{}.size()", declared("fixed_count"))
    for f in ("fixed_first_by_data", "fixed_first_by_index")
        @test occursin("decltype(", declared(f)) && occursin("T{}", declared(f))
    end
end

@testset "an array the build has no answer for is named, with its reason" begin
    fn(ret, params...) = Dict{String,Any}("return_type" => Dict{String,Any}("c_type" => ret),
                                          "parameters" => Any[Dict{String,Any}("c_type" => p) for p in params])
    functions = Any[fn("array<ns::B, 2UL>", "int"), fn("void", "const array<ns::A, 3UL>&", "array<ns::B, 2UL>&"),
                    fn("array<int, 4UL>"), fn("array<ns::None, 2UL>"), fn("vector<int>", "array<ns::C, 1UL>")]
    own_fixed = Dict{String,Any}("array<int, 4UL>" => Dict{String,Any}())
    skipped = Dict("array<ns::A, 3UL>" => "does not compile: a", "array<ns::B, 2UL>" => "no header declares it",
                   "array<int, 4UL>" => "described after all", "array<ns::None, 2UL>" => "no fixed array",
                   "vector<int>" => "another kind", "array<ns::Uncalled, 2UL>" => "no function names it")
    got = _AOC_W._unanswered_fixed(functions, own_fixed, skipped, Set(["array<ns::None, 2UL>"]))
    # Sorted, once each; not one the build described, one its compiler said is
    # none (named already), one the build never spoke of, or one no function names.
    @test got == ["array<ns::A, 3UL>" => "does not compile: a", "array<ns::B, 2UL>" => "no header declares it"]
    @test isempty(_AOC_W._unanswered_fixed(functions, own_fixed, Dict{String,String}(), Set{String}()))

    said(unanswered...) = mktemp() do path, io
        redirect_stdout(() -> _AOC_W._report_fixed(Dict{String,Any}(), Dict{String,String}(), Any[], unanswered...), io)
        close(io)
        readlines(path)
    end
    lines = said(got)
    @test length(lines) == 2 && all(l -> startswith(l, "  wrap: ") && occursin("no Julia tuple", l), lines)
    @test occursin("array<ns::A, 3UL>", lines[1]) && occursin("does not compile: a", lines[1])
    @test isempty(said())
end
