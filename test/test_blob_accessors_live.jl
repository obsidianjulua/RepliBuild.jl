# =============================================================================
# What a record held as bytes gives for its members, and which records are,
# live (2026-12-31; the Hub's capstone and tree-sitter)
#
#     struct op { int type; enum color regs[2]; … };          an array of an enum
#     #pragma pack: struct line { char tag; struct pt p[2]; const struct pt *best; … };
#
# The C generator had no layout for an array of an enum, so `op` and every record
# holding one were bytes, and the array had no accessor. In a record that is
# bytes for a good reason, an array of records had none either, a pointer lost
# its type (`unsafe_load` of it was `nothing`), and C's member `type` was `type`
# there and `type_` on a struct of fields.
#
# This builds test/blob_accessors_test as C and as C++ (one source) in a
# temporary copy, wraps it, and in a child reads what C wrote and has C check
# what Julia wrote. The library-free half is test_blob_accessors.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const BLOB_ACCESSORS_DIR = joinpath(@__DIR__, "blob_accessors_test")

function blob_accessors_check(lang)
    root = mktempdir()
    for f in ("b.h", "b.c", "b.cpp")
        cp(joinpath(BLOB_ACCESSORS_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "blobs$lang"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "b.c" : "b.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

    [link]
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    wrapper = joinpath(root, "julia", lang == "c" ? "Blobsc.jl" : "Blobscpp.jl")
    @test isfile(wrapper)
    text = isfile(wrapper) ? read(wrapper, String) : ""
    # Lines, not the text: a failure prints what it compared.
    @test filter(l -> occursin("Left out, no accessor", l) || occursin("@pointee", l), split(text, '\n')) == []
    r = run_isolated(`$(joinpath(BLOB_ACCESSORS_DIR, "probe.jl")) $wrapper $lang`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = ["which_records_are_bytes", "array_of_an_enum", "by_value", "arrays_in_bytes",
             "from_a_compiled_function", "pointers_are_typed", "both_names", "written_through",
             "what_the_bytes_had"]
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), cases) == length(cases)
    ns = match(r"^READ_NS (.+)$"m, r.output)
    ns === nothing || @info "an array of records in a byte-held record, one read from a compiled function" lang ns = ns[1]
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "members of records held as bytes, live" begin
    @testset "C" begin
        blob_accessors_check("c")
    end
    if requires("members of records held as bytes, live: C++", :clangxx)
        @testset "C++" begin
            blob_accessors_check("cpp")
        end
    end
end
