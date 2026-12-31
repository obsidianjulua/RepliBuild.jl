# =============================================================================
# Shorter calls the header has no default for, live (2026-12-11)
#
# The forced unit makes one function per call that leaves trailing arguments
# out, and a call the header has no defaults for used to be dropped only when
# it did not compile. It compiles when another overload takes it through an
# implicit conversion: the Hub's Imath bound `half(FromBitsTag, unsigned
# short)` less one, which ran `half(float)`, and tinygltf bound
# `Value(const unsigned char*, size_t)` less one, which ran `Value(bool)` and
# then displaced `Value(const char*)` in the wrapper. A row is now kept only
# when the unit's IR shows the call is its member's
# (Compiler._row_selects_its_member). test/default_overload_test has both
# shapes, as a constructor, a heap row, a member, a virtual member and a
# static member, beside members whose defaults are real (one a conversion,
# after a reference, an rvalue reference and a record by value) and two
# overloads that share a prefix. The calls run in a child and are checked
# against the numbers the C++ functions return. Needs clang++ and libJLCS.
# test_default_arg_overloads.jl is the toolchain-free half.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const DEFAULT_OVERLOAD_DIR = joinpath(@__DIR__, "default_overload_test")

if requires("Shorter calls the header has no default for, live", :libJLCS, :clangxx)
@testset "Shorter calls the header has no default for, live" begin
    toml_path = joinpath(DEFAULT_OVERLOAD_DIR, "replibuild.toml")
    src = joinpath(DEFAULT_OVERLOAD_DIR, "src", "default_overload.cpp")
    inc = joinpath(DEFAULT_OVERLOAD_DIR, "include")

    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "defaultoverload"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(DEFAULT_OVERLOAD_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(src))"]
    include_dirs = ["$(escape_string(inc))"]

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
    RepliBuild.build(toml_path)
    RepliBuild.wrap(toml_path)
    wrapper = joinpath(DEFAULT_OVERLOAD_DIR, "julia", "Defaultoverload.jl")
    @test isfile(wrapper)
    md = RepliBuild._read_json(joinpath(DEFAULT_OVERLOAD_DIR, "julia", "compilation_metadata.json"))
    unit = read(joinpath(DEFAULT_OVERLOAD_DIR, ".replibuild_cache", "replibuild_ctors.cpp"), String)

    # (member, symbol of the member called, arguments left out): the shorter
    # calls the header has defaults for, each under the member that has them.
    want = sort([("dov::Calc::Calc(int)", "_ZN3dov4CalcC4Eid", 1),
                 ("dov::Calc::add(int)", "_ZN3dov4Calc3addEii", 1),
                 ("dov::Calc::vadd(int)", "_ZN3dov4Calc4vaddEii", 1),
                 ("dov::Calc::sadd(int)", "_ZN3dov4Calc4saddEii", 1),
                 ("dov::Calc::refd(dov::Big const&) const", "_ZNK3dov4Calc4refdERKNS_3BigEi", 1),
                 ("dov::Calc::rref(dov::Big&&)", "_ZN3dov4Calc4rrefEONS_3BigEi", 1),
                 ("dov::Calc::byval(dov::Big)", "_ZN3dov4Calc5byvalENS_3BigEi", 1),
                 ("dov::Calc::sh(int)", "_ZN3dov4Calc2shEid", 1)])

    @testset "the unit keeps exactly the calls whose member has the defaults" begin
        bound = [r for r in md["default_arguments"]["bound"] if !haskey(r, "ends")]     # less the destructors' rows
        got = sort([(String(r["demangled"]), String(r["symbol"]), Int(r["omitted"])) for r in bound])
        @test got == want
        @test all(r -> r["emitted"] == true, bound)
        rows = sort([String(m.captures[1]) for m in eachmatch(r"\nnamespace replibuild_default \{ .*// (\S+ less \d+)", unit)])
        @test rows == sort(["$(s) less $(n)" for (_, s, n) in want])
        # None of the calls that compiled only as another overload.
        for gone in ("_ZN3dov1HC4ENS0_3TagEt less 1", "_ZN3dov3BoxC4EPKhm less 1",
                     "_ZN3dov4CalcC4ENS0_4KindEi less 1", "_ZN3dov4CalcC4Eii less 1",
                     "_ZN3dov4Calc3tagENS0_4KindEi less 1", "_ZN3dov4Calc4vtagENS0_4KindEi less 1",
                     "_ZN3dov4Calc4stagENS0_4KindEi less 1", "_ZN3dov4Calc2shEii less 1")
            @test (gone, occursin(gone, unit)) == (gone, false)
        end
        # The qualified twins are the probe's, never the library's.
        @test !occursin("replibuild_check", unit)
    end

    @testset "the heap rows: every constructor, and the one real shorter call" begin
        hb = md["heap_constructors"]["bound"]
        short = sort([(String(r["symbol"]), Int(r["omitted"])) for r in hb if Int(r["omitted"]) > 0])
        @test short == [("_ZN3dov4CalcC4Eid", 1)]
        full = sort([String(r["symbol"]) for r in hb if Int(r["omitted"]) == 0])
        @test full == sort(["_ZN3dov3BoxC4EPKc", "_ZN3dov3BoxC4EPKhm", "_ZN3dov3BoxC4Eb", "_ZN3dov4CalcC4ENS0_4KindEi",
                            "_ZN3dov4CalcC4Ef", "_ZN3dov4CalcC4Eid", "_ZN3dov4CalcC4Eii"])
    end

    @testset "the calls, from a child" begin
        r = run_isolated(`$(joinpath(DEFAULT_OVERLOAD_DIR, "probe_default_overload.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["tag_constructor_no_default", "pointer_constructor_no_default", "constructor_defaults",
                 "member_defaults", "reference_and_record_defaults", "shared_prefix"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end
end
end # requires
