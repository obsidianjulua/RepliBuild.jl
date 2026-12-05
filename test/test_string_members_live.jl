# =============================================================================
# A std::string that is a member of a record, live (2026-12-04)
#
# The rules of test_string_members.jl, on a library: string_members_test is
# built and wrapped, and its records are read from Julia in a child.
#
#   * a record returned by value is held where C++ built it, and its
#     `std::string` member reads as a `String`: short (the characters inside
#     the object), long (on the heap), empty, not UTF-8;
#   * a record the library owns is read through its pointer, where it is, and
#     again after the library changed the string;
#   * a string in a record held inside another record, at two levels;
#   * a string with its own allocator is read the same way; a wide string, an
#     array of strings and a pointer to a string are not text;
#   * a `std::pair` holding a string.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SML_DIR = joinpath(@__DIR__, "string_members_test")

if requires("std::string members, live", :libJLCS, :clangxx)
@testset "std::string members, live" begin
    toml_path = joinpath(SML_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "ppl"
    root = "$(escape_string(SML_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(SML_DIR, "src", "people.cpp")))"]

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
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))

    @testset "the wrapper says which members are text" begin
        # One method per struct that has a string member, naming the fields.
        # No C++ runtime's answer is written here: how a string is read comes
        # from the layout the build recorded, whatever it is.
        said = Dict(String(m.captures[1]) => [String(f.captures[1]) for f in eachmatch(r"\(:(\w+), RepliBuild\.StdStrings\.Reader\(", m.match)]
                    for m in eachmatch(r"^RepliBuild\.CxxObjects\.text_members\(::Core\.Type\{(\w+)\}\) = [^\n]*$"m, code))
        @test said["Person"] == ["name"]
        @test said["Tagged"] == ["label", "note"]
        # Its own allocator is text; the wide string, the array and the pointer are not.
        @test said["Settings"] == ["title"]
        pairs = [k for k in keys(said) if startswith(k, "pair_")]
        @test length(pairs) == 1 && said[only(pairs)] == ["first"]
        @test length(said) == 4
        # The structs are what they were: the member is a field of bytes of
        # the string's size, which the build's metadata gives.
        strings = Dict(k => parse(Int, v["byte_size"]) for (k, v) in meta["record_abi"]
                       if startswith(k, "basic_string<") && v isa AbstractDict && haskey(v, "string_layout"))
        @test length(strings) == 3                       # char, char with its own allocator, wchar_t
        n = only(unique(values(strings)))
        @test occursin(Regex("struct Person\\n    id::Cint\\n    \\w+::NTuple\\{4, UInt8\\}\\n    name::NTuple\\{$n, UInt8\\}\\n    score::Cdouble\\n"), code)
        @test occursin("    title::NTuple{$n, UInt8}\n    wide::NTuple{$n, UInt8}\n    linked::Ptr{Cvoid}\n    tags::NTuple{$(2n), UInt8}\n", code)
        # Each method is defined after its struct.
        for name in keys(said)
            @test (name, findfirst("struct $name\n", code).start < findfirst("text_members(::Core.Type{$name})", code).start) == (name, true)
        end
    end

    @testset "read from Julia" begin
        r = run_isolated(`$(joinpath(SML_DIR, "probe_members.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["a_held_object", "through_a_pointer", "inside_another_record", "which_members_are_text",
                 "a_pair_holding_one"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
