# =============================================================================
# A byte blob with a vtable pointer reads and writes, live (2026-12-12)
#
#     struct Base { virtual ~Base(); virtual int kind() const; };
#     struct __attribute__((packed)) Poly : Base { char flag; int n; };
#
# Julia fields cannot lay out `Poly`, so the wrapper emits it as a byte blob
# with a `getproperty` branch per member, and DWARF names the vtable pointer
# `_vptr$Base`. The branch was `if s === :_vptr$Base`, a call of `$`, and it is
# the first comparison every read and write makes: every member of such a
# blob was `UndefVarError: $` (concurrencpp's `manual_executor`). The branches
# now answer `_vptr_Base`, as the struct of fields and `STRUCT_OFFSETS` do. A
# polymorphic class with a bitfield is a bitfield record, whose getter's
# docstring named `_vptr$Bits` and so interpolated `Bits`. The C half: clang
# takes `$` in an identifier (`int x$y;`) and a packed struct is a C blob too.
#
# This builds test/vptr_blob_test as C++ and as C in a temporary copy, wraps
# it, and reads and writes through the library's pointers from a child. The
# library-free half is test_blob_member_names.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VPTR_BLOB_DIR = joinpath(@__DIR__, "vptr_blob_test")

function vptr_blob_build(lang)
    root = mktempdir()
    for f in ("vb.hpp", "vb.cpp", "vb.c")
        cp(joinpath(VPTR_BLOB_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "vptrblob$lang"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O1"$(lang == "cpp" ? ", \"-std=c++17\"" : "")]
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "vb.c" : "vb.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

    [link]
    enable_lto = false
    optimization_level = "1"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    return joinpath(root, "julia", lang == "c" ? "Vptrblobc.jl" : "Vptrblobcpp.jl")
end

function vptr_blob_check(lang, cases)
    wrapper = vptr_blob_build(lang)
    @test isfile(wrapper)
    @testset "the text" begin
        text = isfile(wrapper) ? read(wrapper, String) : ""
        # No `$` outside a string: the wrap refuses one (`_assert_wrapper_parses`).
        @test !occursin(r":[A-Za-z_]+\$", text)
        lang == "cpp" && @test occursin("if s === :_vptr_Base", text)
        lang == "c" && @test occursin("if s === :x_y", text)
    end
    @testset "asked from a child" begin
        r = run_isolated(`$(joinpath(VPTR_BLOB_DIR, "probe.jl")) $wrapper $lang`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
    end
end

# One top-level testset, so a red half does not hide the other.
@testset "A byte blob with a vtable pointer reads and writes, live" begin
    if requires("a byte blob with a vtable pointer, live: C++", :clangxx)
        @testset "C++" begin
            vptr_blob_check("cpp", ["blob_is_a_blob", "blob_members_read", "blob_members_write_back",
                                    "layout_table_names_the_vptr_as_the_blob_does",
                                    "bitfield_record_with_a_vptr"])
        end
    end
    @testset "C" begin
        vptr_blob_check("c", ["blob_is_a_blob", "blob_members_read", "blob_members_write_back"])
    end
end
