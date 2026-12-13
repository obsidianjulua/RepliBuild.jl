# =============================================================================
# always_inline header constructors, live (2026-12-12)
#
# test_inline_constructors.jl (unit) checks `_inlined_constructor_rows` on a
# hand-written IR file. This builds test/always_inline_test, whose
# constructors are `inline __attribute__((always_inline))` (reactphysics3d's
# RP3D_FORCE_INLINE): the forced unit's helper inlines them whatever
# `-fno-inline` says, so no C1/C2 comes out. The build gives each a whole call
# of its own in the unit (`replibuild_default::d<id>`), which takes the
# constructor's name; this wraps the fixture and, from a child, builds the
# objects through the wrapper and compares them with the ones the library
# builds in C++. The plain `inline` control keeps its C2, and the abstract
# class gets no constructor. Before the fix none of the always_inline
# constructors had a wrapper.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
ENV["REPLIBUILD_JULIA_ENV"] = "none"

const ALWAYS_INLINE_DIR = joinpath(@__DIR__, "always_inline_test")

if requires("always_inline header constructors, live", :libJLCS, :clangxx)
@testset "always_inline header constructors, live" begin
    for name in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(ALWAYS_INLINE_DIR, name)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(ALWAYS_INLINE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "alwaysinline"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(ALWAYS_INLINE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(ALWAYS_INLINE_DIR, "src", "ai.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(ALWAYS_INLINE_DIR, "include")))"]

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

    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    forced = Dict(String(f["symbol"]) => f for f in md["inline_constructors"]["forced"])
    bound = Dict(String(r["symbol"]) => r for r in md["default_arguments"]["bound"] if get(r, "inlined", false) == true)

    @testset "each always_inline constructor is made by a function of the unit" begin
        inlined = ["_ZN2ai1VC4Ev", "_ZN2ai1VC4Efff", "_ZN2ai1QC4ERKNS_1VEf", "_ZN2ai1QC4Ef",
                   "_ZN2ai7CountedC4ERKS0_"]
        for s in inlined
            @test (s, haskey(forced, s)) == (s, true)
            haskey(forced, s) || continue
            # No C1/C2 came out of the unit, and the row says why.
            @test (s, forced[s]["emitted"], get(forced[s], "inlined", false)) == (s, false, true)
            @test (s, haskey(bound, s) && bound[s]["emitted"] == true) == (s, true)
        end
        @test sort!(collect(keys(bound))) == sort(inlined)
        # Each is bound under the constructor's own name, through its function.
        @test count("\nfunction ai_V_V(", code) == 2
        @test count("\nfunction ai_Q_Q(", code) == 2
        @test all(r -> startswith(String(r["shim"]), "_ZN18replibuild_default"), values(bound))
        # The plain `inline` control is emitted as before, with no such row.
        @test forced["_ZN2ai1WC4Eff"]["emitted"] == true && !haskey(forced["_ZN2ai1WC4Eff"], "inlined")
        @test !haskey(bound, "_ZN2ai1WC4Eff")
        @test occursin("\nfunction ai_W_W(", code)
        # The abstract class's constructor: declined by the unit's guard, and
        # given no whole call.
        @test forced["_ZN2ai3AbsC4Ei"]["emitted"] == false && !haskey(forced["_ZN2ai3AbsC4Ei"], "inlined")
        @test !occursin("\nfunction ai_Abs_Abs(", code)
        # The always_inline member: its address is taken, so it is emitted.
        @test "_ZNK2ai1V3sumEv" in Set(String(f["symbol"]) for f in md["inline_methods"]["forced"] if f["emitted"] == true)
    end

    @testset "a by-value temporary is made by the whole call only where the copy is not its bytes" begin
        raii = RepliBuild.JLCSIRGenerator._collect_class_raii(md)
        whole = String(bound["_ZN2ai7CountedC4ERKS0_"]["shim"])
        @test (raii["Counted"][:temp], get(raii["Counted"], :ctor, "")) == ("copy", whole)
        @test raii["Counted"][:copy_ctor_of] == "_ZN2ai7CountedC4ERKS0_"
    end

    @testset "called through the wrapper, from a child, against C++" begin
        r = run_isolated(`$(joinpath(ALWAYS_INLINE_DIR, "probe_always_inline.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["vector_from_three_floats", "vector_default", "quaternion_from_axis_and_angle",
                 "quaternion_from_scalar", "control_and_member", "by_value_through_the_always_inline_copy"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
    end
end
end # requires
