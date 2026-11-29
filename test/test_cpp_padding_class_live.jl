# =============================================================================
# A noexcept C++ function and a small record with padding, live (2026-11-29)
#
#     struct fd { float a; double b; };
#     double take_fd_nx(struct fd r) noexcept;          // compiled as C++
#
# A C++ function that cannot throw is a plain `ccall` when the records it
# crosses allow one (`is_ccall_safe`). GeneratorCpp emits `fd` as
# `a::Cfloat; _pad_0::NTuple{4, UInt8}; b::Cdouble`, `ccall` classes the
# padding's eightbyte INTEGER, and C reads the float from XMM0: the gate did
# not ask about padding, and `take_fd_nx(fd(1.5, 2.5))` returned 0.0, with no
# error. It now asks what the C generator asks (`_c_padding_misstated`) of the
# padding the emitted struct holds (`emitted_pad_ranges`), and such a function
# takes its thunk, which lays the record out from DWARF.
#
# This builds test/padding_class_test as C++ (pads.cpp, and noexcept.cpp,
# which only this test compiles) in a temporary copy, wraps it, reads which
# tier each `noexcept` function took, and calls every one from a child: each
# value must be right. The library-free half is test_cpp_padding_class.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CPP_PADDING_DIR = joinpath(@__DIR__, "padding_class_test")

function cpp_padding_build()
    root = mktempdir()
    for f in ("pads.h", "pads.c", "pads.cpp", "noexcept.cpp")
        cp(joinpath(CPP_PADDING_DIR, f), joinpath(root, f))
    end
    sources = join(("\"$(escape_string(joinpath(root, f)))\"" for f in ("pads.cpp", "noexcept.cpp")), ", ")
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "cpppadding"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O0"]
    source_files = [$sources]
    include_dirs = ["$(escape_string(root))"]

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
    Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        redirect_stdout(devnull) do
            RepliBuild.build(toml)
            RepliBuild.wrap(toml)
        end
    end
    return joinpath(root, "julia", "Cpppadding.jl")
end

if requires("A noexcept C++ function and a small record with padding, live", :libJLCS, :clangxx)
@testset "A noexcept C++ function and a small record with padding, live" begin
    wrapper = cpp_padding_build()
    @test isfile(wrapper)
    text = isfile(wrapper) ? read(wrapper, String) : ""

    @testset "the tier each takes" begin
        @test RepliBuild.Wrapper._assert_wrapper_loadable(text, "Cpppadding") === nothing
        # The struct is what it was: only the tier moves.
        @test occursin("struct fd\n    a::Cfloat\n    _pad_0::NTuple{4, UInt8}\n    b::Cdouble\nend", text)
        tiers = Dict(String(m.captures[1]) => Symbol(m.captures[2])
                     for m in eachmatch(r"\n\s+:(\w+_nx) => :(tier\d)", text))
        # SysV passes these in registers their members pick: the thunk. Win64
        # and AAPCS64 pass them by size, as the Julia struct is passed.
        padded = ["give_fd_nx", "give_outer_nx", "take_df_nx", "take_fd_in_array_nx", "take_fd_nx",
                  "take_fp_nx", "take_outer_nx"]
        # A union, and `tail`, whose DWARF size is more than its members lay
        # out (the unnamed bitfield): the thunk on every host, as before.
        thunk = ["give_fu_nx", "give_tail_nx", "take_fu_nx", "take_holds_fu_nx", "take_iu_nx",
                 "take_mixed_nx", "take_tail_nx"]
        # Records with padding only beside integers, or none, or too large for
        # registers.
        agree = ["give_big_nx", "give_di_nx", "give_ff_nx", "give_id_nx",
                 "take_big_nx", "take_di_nx", "take_ff_nx", "take_id_nx"]
        sysv = RepliBuild.host_record_abi() === :sysv
        checked = 0
        for (fs, want) in ((padded, sysv ? :tier2 : :tier3), (thunk, :tier2), (agree, :tier3)), f in fs
            @test (f, get(tiers, f, :missing)) == (f, want)
            checked += 1
        end
        @test checked == length(padded) + length(thunk) + length(agree) == length(tiers)
    end

    @testset "called from a child" begin
        r = run_isolated(`$(joinpath(CPP_PADDING_DIR, "probe_cpp_noexcept.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        cases = ["padding_beside_a_float", "a_record_holding_one", "padding_no_member_is_in", "unions",
                 "records_julia_and_c_agree_on"]
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
    end
end
end # requires
