# =============================================================================
# Enums, enumerators, records and members with names Julia or the wrapper has
# a use for, live (2026-11-28)
#
# test/identifier_names_test is one small library, ordinary C and C++:
#
#     typedef enum { KIND_PLAIN, ccall, cglobal, Union } Kind;
#     enum quote { … };   typedef enum { … } macro;   enum __ { … };
#     struct Tuple { int a; int b; };
#     struct _check_build_identity { int v; };     struct cglobal { int n; };
#     struct padded { char _pad_0; int _pad_tail; char baremodule; };
#     union x_ { int i; float f; };   struct keeps { int n; union x_ zero; };
#     struct anon { long _anon1[2]; struct { float a; unsigned short b : 8; }; };
#     struct NTuple {…}; enum Ptr {…};
#     struct boxes { struct NTuple one; enum Ptr p; struct NTuple two[2]; … };
#     struct Cint { long long v; int w; }; struct pair_of { struct Cint two[2]; };
#
# What abi_fuzz's identifier mode still found after parameter names were
# fixed (2026-11-28; registered 4.6.0 the same). Each gave a module that did
# not load, a wrap that was refused, or an accessor that threw:
#
#   * `ccall` and `cglobal`: Julia lets no module bind them;
#   * `Tuple` and `Union`: a docstring on a method names them in the module it
#     is in, so with one bound to a library type every documented function
#     failed at load;
#   * `quote`, `macro`, `__` as a C enum's name: the type was declared under
#     the library's spelling and used under the sanitizer's;
#   * `_check_build_identity`: the struct's zero-initializer was the wrapper's
#     own function again;
#   * `_pad_0`, `_pad_tail`: two fields of one name; `baremodule`: a field
#     that does not parse;
#   * `x_`: declared `x`, and read as the accessor's own argument `x`;
#   * `_anon1`: the made-up name of the nameless member beside it.
#
# And what identifier seeds 61 to 120 found in the C++ wrapper (2026-11-29):
#
#   * `NTuple`, `Ptr` as a member's type: the struct loop read the member's
#     spelling as Julia's own type, a field of another size;
#   * `Cint` as an array member's element: the thunk read it as C's `int`,
#     and `pair_of` crossed with the wrong bytes after its first eight.
#
# And identifier seed 38 as C, run on Windows (2026-11-30):
#
#   * `struct Float64`, an untagged `UInt32`, `enum Int16`: kept under those
#     names, since the wrapper's text uses none of them, and every member of
#     such a type was measured as Julia's. `struct twice { struct Float64
#     two[2]; }` was 32 bytes for C's 24.
#
# This builds it as C and as C++ (one source) in a temporary copy, wraps it,
# and loads and uses each wrapper in a child. The library-free half is
# test_identifier_names.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const IDENTIFIER_NAMES_DIR = joinpath(@__DIR__, "identifier_names_test")

function identifier_names_build(lang)
    root = mktempdir()
    for f in ("names.h", "names.c", "names.cpp")
        cp(joinpath(IDENTIFIER_NAMES_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "idnames$lang"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = $(lang == "c" ? "[\"-fPIC\", \"-O0\"]" : "[\"-std=c++17\", \"-fPIC\", \"-O0\"]")
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "names.c" : "names.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

    [link]
    enable_lto = false
    optimization_level = "0"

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
    end
    said = mktemp() do path, io
        redirect_stdout(() -> RepliBuild.wrap(toml), io)
        close(io)
        read(path, String)
    end
    return (joinpath(root, "julia", lang == "c" ? "Idnamesc.jl" : "Idnamescpp.jl"), said)
end

function identifier_names_check(lang)
    (wrapper, said) = identifier_names_build(lang)
    @test isfile(wrapper)
    text = isfile(wrapper) ? read(wrapper, String) : ""

    @testset "the wrap says what it moved, and why" begin
        reported = [strip(l) for l in split(said, '\n') if occursin(" is bound as ", l)]
        @test issorted(reported)
        for line in ("enumerator `ccall` is bound as `Kind_ccall`: Julia lets no module bind the name `ccall`",
                     "enumerator `cglobal` is bound as `Kind_cglobal`: Julia lets no module bind the name `cglobal`",
                     "type `cglobal` is bound as `c_cglobal`: Julia lets no module bind the name `cglobal`",
                     "type `_check_build_identity` is bound as `c_check_build_identity`: the wrapper itself " *
                     "binds `_check_build_identity`")
            @test line in reported
        end
        if lang == "c"
            # The C++ sanitizer has its own names for these two; the screen's are C's.
            @test "enumerator `Union` is bound as `Kind_Union`: the wrapper's own text uses `Union`" in reported
            @test "type `Tuple` is bound as `c_Tuple`: the wrapper's own text uses `Tuple`" in reported
            @test "type `x_` is bound as `c_x`: the wrapper's own text uses `x`" in reported
        end
        # A type named like one Julia spells C scalars with moves whatever the
        # text says (the reason is the screen's own words: only the move is pinned).
        for n in ("Float64", "Int16", "UInt32")
            @test count(startswith("type `$n` is bound as `c_$n`: "), reported) == 1
        end
        # Nothing else of the library moved.
        @test !any(l -> occursin(r"`(Kind|padded|holder|keeps|anon|twice|scalars|KIND_PLAIN|QUOTE_A|MODE_READ|I16_LOW)` is bound", l), reported)
    end

    @testset "the text" begin
        modname = lang == "c" ? "Idnamesc" : "Idnamescpp"
        @test RepliBuild.Wrapper._assert_wrapper_loadable(text, modname) === nothing
        # Each enum is declared once, under the name its uses have.
        for n in ("c_quote", "c__")
            @test count(Regex("^primitive type \\Q$n\\E <:", "m"), text) == 1
        end
        @test count(r"^const c_macro = "m, text) == 1
        @test !occursin(r"^(primitive type|struct|mutable struct|const) (quote|macro|__|ccall|cglobal|Tuple|Union)\b"m, text)
        # ...nor one under the name of a Julia type the text spells C scalars with.
        @test !occursin(r"^(primitive type|struct|mutable struct|const) (Float64|UInt32|Int16)\b"m, text)
        # No empty stand-in for a type the module declares.
        @test !occursin(r"^(mutable )?struct (c_quote|c_macro|c__) (end|<:)"m, text)
        # No function of the text has a local where it writes a type.
        @test isempty(RepliBuild.Wrapper._local_type_shadows(text))
    end

    @testset "used from a child" begin
        r = run_isolated(`$(joinpath(IDENTIFIER_NAMES_DIR, "probe.jl")) $wrapper $lang`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        cases = ["enumerators_julia_will_not_bind", "docstrings_keep_tuple_and_union", "enum_types_julia_refuses",
                 "records_named_like_the_wrappers_own", "members_named_like_the_wrappers_fields",
                 "member_types_as_declared", "a_member_called_anon1", "member_types_named_like_julias",
                 "types_named_like_julias_numbers"]
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
    end
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "Names Julia or the wrapper has a use for, live" begin
    @testset "C" begin
        identifier_names_check("c")
    end
    if requires("Names Julia or the wrapper has a use for, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            identifier_names_check("cpp")
        end
    end
end
