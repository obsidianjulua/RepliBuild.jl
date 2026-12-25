#!/usr/bin/env julia
# test/test_container_overloads_live.jl — overloads of one name that take containers of
# different elements, built, wrapped and called (2026-12-24).
#
# The shape of tinygltf's `Value`: constructors from `const std::vector<Value>&`,
# `std::vector<unsigned char>&&` and `const std::map<std::string, Value>&`. Each C++
# function returns a number that says which one ran, and the probe calls every set with
# every kind of argument a caller has.
#
#   * A vector of objects (a container) beside a `std::vector` of plain data (an array)
#     was never told from it: `Value(items)` called neither. The element types pick, and
#     a vector whose element type picks neither (`Any[]`) is a refusal naming both.
#   * An object of a type that owns one (`Managed<X>`) was no element at a position told
#     apart by elements: `Value(Dict("a" => ManagedValue(1)))` found no function.
#   * An object Julia holds goes to the overload of the C++ type it was built as, though
#     every `std::vector` is 24 bytes to Julia. An address or bare bytes call neither.
#
# Negative checks (2026-12-24), each undone:
#   * `Wrapper._container_beside` made to answer `true` for an array beside a sequence:
#     "a_vector_by_its_elements" fails;
#   * `_ContainerContext.owners` made to answer nothing: "a_dictionary" and
#     "a_vector_by_its_elements" fail (the `Managed` elements);
#   * `Wrapper._undecided_vectors` made to answer nothing: "elements_that_pick_neither" fails;
#   * `CxxObjects.overload` made to answer 0: "an_object_by_what_it_is" fails.
#
# Needs clang++ and libJLCS.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const COL_DIR = joinpath(@__DIR__, "container_overloads_test")

if requires("overloads on containers, live", :libJLCS, :clangxx)
@testset "overloads on containers, live" begin
    # Regenerated each run: it holds absolute, machine-local paths.
    toml_path = joinpath(COL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "co"
    root = "$(escape_string(COL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O1", "-fstandalone-debug"]
    include_dirs = ["$(escape_string(joinpath(COL_DIR, "src")))"]
    source_files = ["$(escape_string(joinpath(COL_DIR, "src", "co.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "1"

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
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    heads(name) = [String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)]

    @testset "one method per C++ function, and the refusals" begin
        @test allunique(RepliBuild.Wrapper._method_sig_keys(code))
        # The `&&` twin of a `const&` is not emitted; beside another type's it is.
        bound(sym) = occursin("- Mangled symbol: `$sym`", code)
        @test !bound("_ZN2co3allEOSt6vectorIhSaIhEE") && bound("_ZN2co3allERKSt6vectorIhSaIhEE")
        @test bound("_ZN2co3twoEOSt6vectorIhSaIhEE")
        two = heads("co_two")
        @test count(contains("AbstractVector{UInt8}"), two) == 1
        @test count(h -> occursin("AbstractVector{<:Union{", h) && occursin("ManagedCell", h), two) == 1
        # Beside a `const char*` the bytes are its own, and the vector takes its objects.
        text = heads("co_text")
        @test count(contains("AbstractVector{UInt8}"), text) == 1
        @test any(h -> startswith(h, "b::Union{Ptr{Cvoid}, ") && occursin("Owned{NTuple{24, UInt8}}", h), text)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(COL_DIR, "probe_container_overloads.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["a_vector_by_its_elements", "elements_that_pick_neither", "a_dictionary", "an_object_by_what_it_is", "a_pointer_and_bytes",
                 "what_is_no_container", "an_owned_object_as_an_element", "every_object_ended_once"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(!=("PROBE_DONE"), collect(keys(v))) == length(cases)
    end
end
end # requires
