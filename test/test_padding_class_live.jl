# =============================================================================
# A small record whose padding decides how C passes it, live (2026-11-28)
#
#     struct fd { float a; double b; };
#     struct fd give_fd(float a, double b);
#     double take_fd(struct fd r);
#
# On x86-64 SysV a record of 16 bytes or less travels in registers its
# members pick, one per eight bytes, and padding picks none: `fd` goes in
# XMM0 and XMM1. The C generator's struct for it is
# `a::Cfloat; _pad_0::NTuple{4, UInt8}; b::Cdouble`, and Julia's `ccall`
# classes an eightbyte from every field in it, the padding bytes included:
# INTEGER. So `take_fd` was sent the float in RDI and read XMM0, and
# `give_fd(1.5, 2.5)` came back as garbage, with no error (found 2026-11-28 by
# abi_fuzz's identifier mode on seeds 61 to 120; registered 4.6.0 the same).
# A record whose last eight bytes no member is in (`int : 7` at its end) is
# the same case: C passes one register fewer.
#
# Such a struct now leaves its padding fields out where Julia's own alignment
# makes the same gaps (`_c_padding_fields_dropped`: `fd` is `a::Cfloat;
# b::Cdouble`), and the call is made and right; where it cannot (the
# twelve-byte record, a union), the call is a refusal that says so
# (`_c_padding_misstated`). This builds test/padding_class_test as C and as
# C++ in a temporary copy, wraps it, and calls every function from a child:
# each gives the right value or, through the C wrapper on SysV and for those
# shapes alone, the refusal. The C++ wrapper carries the calls through
# thunks, which state the record's classes, and is right about all of them.
# The library-free half is test_padding_class.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const PADDING_CLASS_DIR = joinpath(@__DIR__, "padding_class_test")

function padding_class_build(lang)
    root = mktempdir()
    for f in ("pads.h", "pads.c", "pads.cpp")
        cp(joinpath(PADDING_CLASS_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "padclass$lang"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = $(lang == "c" ? "[\"-fPIC\", \"-O0\"]" : "[\"-std=c++17\", \"-fPIC\", \"-O0\"]")
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "pads.c" : "pads.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [wrap.varargs]
    take_fd_and = [["Cint"]]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    # The `[wrap.varargs]` entry has no `proven_at`, which `wrap` warns about.
    Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        redirect_stdout(devnull) do
            RepliBuild.build(toml)
            RepliBuild.wrap(toml)
        end
    end
    return joinpath(root, "julia", lang == "c" ? "Padclassc.jl" : "Padclasscpp.jl")
end

# The library's functions whose body is a refusal: the padding one, or (a
# union) the byte blob's.
function padding_class_refused(text)
    out = String[]
    for m in eachmatch(r"^function ((?:give|take)_\w+)\([^\n]*\n    Base\.error\(\"ABI Safety Trap: cannot call [^\n]*(its padding in none|byte-blob struct by value)"m, text)
        push!(out, String(m.captures[1]))
    end
    return sort!(unique!(out))
end

function padding_class_check(lang)
    wrapper = padding_class_build(lang)
    @test isfile(wrapper)
    text = isfile(wrapper) ? read(wrapper, String) : ""

    @testset "the text" begin
        @test RepliBuild.Wrapper._assert_wrapper_loadable(text, lang == "c" ? "Padclassc" : "Padclasscpp") === nothing
        refused = padding_class_refused(text)
        if lang == "c" && RepliBuild.host_record_abi() === :sysv
            # Exactly the functions that cross by value the record whose
            # padding Julia's alignment does not make, or a union with a
            # float in an eightbyte of its own.
            @test refused == ["give_fu", "take_fu", "take_mixed", "take_tail"]
        else
            # Win64 passes a record by size and AAPCS64 one that is no
            # homogeneous floating aggregate by size: Julia's struct is passed
            # as C's. A C++ wrapper's thunk states the classes.
            @test refused == String[]
        end
        if lang == "c"
            # On every host: the padding Julia's alignment makes is no field,
            # and the padding it does not make is one.
            @test occursin("struct fd\n    a::Cfloat\n    b::Cdouble\nend", text)
            @test occursin("struct outer\n    inner::fd\nend", text)
            @test occursin(r"struct tail\n    a::Cint\n    b::NTuple\{3, UInt8\}\n    c::UInt8\n    _pad_tail::NTuple\{4, UInt8\}\nend", text)
        else
            @test occursin("struct fd\n    a::Cfloat\n    _pad_0::NTuple{4, UInt8}\n    b::Cdouble\nend", text)
        end
    end

    @testset "called from a child" begin
        r = run_isolated(`$(joinpath(PADDING_CLASS_DIR, "probe.jl")) $wrapper $lang`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        cases = ["padding_beside_a_float", "padding_no_member_is_in", "a_union_with_a_float_of_its_own",
                 "through_a_pointer_it_is_right", "records_julia_and_c_agree_on"]
        lang == "c" && push!(cases, "the_variadic_path_takes_the_same_verdict", "the_struct_is_its_members")
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
    end
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "A small record whose padding decides how C passes it, live" begin
    @testset "C" begin
        padding_class_check("c")
    end
    if requires("A small record whose padding decides how C passes it, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            padding_class_check("cpp")
        end
    end
end
