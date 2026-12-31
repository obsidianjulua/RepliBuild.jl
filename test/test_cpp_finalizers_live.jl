# =============================================================================
# What a C++ finalizer frees, live (2026-10-26)
#
# test_cpp_finalizers.jl (runtests) checks what the generator emits from
# synthetic metadata. This builds the same shapes from C++ (finalizer_test) and
# counts what the finalizers free: the classes with a deleting destructor give
# back their storage through a class-specific operator delete that counts, and
# `destroy_widget` and the static `Pooled::DeletePooled` count their own calls.
# Before the fix, the struct `make_rect` makes ran `Rect`'s non-deleting
# destructor: 20 destructor bodies ran and nothing was freed. Needs clang++ and
# libJLCS (the method proxy is a Tier 2 thunk).
# =============================================================================

using Test
using Libdl
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const FINALIZER_DIR = joinpath(@__DIR__, "finalizer_test")
const FINALIZER_PROBE = joinpath(FINALIZER_DIR, "probe_finalizers.jl")

if requires("C++ finalizers, live", :libJLCS, :clangxx)
@testset "C++ finalizers free what they own, live" begin
    toml_path = joinpath(FINALIZER_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "finalizers"
    root = "$(escape_string(FINALIZER_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(FINALIZER_DIR, "src", "finalizers.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(FINALIZER_DIR, "include")))"]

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
    # The build's function that calls a virtual destructor through the vtable,
    # which is what the wrapper calls for `D0` and `D1` (test_delete_base_live.jl).
    ends = Dict{String,String}(String(f["virtual_dispatch"]["of"]) => String(f["mangled"])
                               for f in RepliBuild._read_json(joinpath(FINALIZER_DIR, "julia", "compilation_metadata.json"))["functions"]
                               if haskey(f, "virtual_dispatch"))

    @testset "what each finalizer calls" begin
        rect = (m = match(r"mutable struct Rect\n(.*?)\n# Allow passing a Rect"s, code);
                m === nothing ? "" : String(m.captures[1]))
        @test occursin("ccall((:$(ends["_ZN4RectD0Ev"]), LIBRARY_PATH), Cvoid, (Ptr{Cvoid},), o.handle)", rect)
        @test occursin("ccall((:_Z14destroy_widgetP6Widget, LIBRARY_PATH), Cvoid, (Ptr{Cvoid},), o.handle)", code)
        @test occursin("ccall((:$(ends["_ZN4NodeD0Ev"]), LIBRARY_PATH), Cvoid, (Ptr{Node},), x.handle)", code)
        @test occursin("ccall((:$(ends["_ZN4LeafD0Ev"]), LIBRARY_PATH), Cvoid, (Ptr{Leaf},), x.handle)", code)
        @test occursin("ccall((:_ZN6Pooled12DeletePooledEPS_, LIBRARY_PATH), Cvoid, (Ptr{Pooled},), x.handle)", code)
        @test !occursin("ccall((:_ZN4Node10FreeMemoryEv, LIBRARY_PATH), Cvoid, (Ptr{Node},), x.handle)", code)
        # The method proxy keeps the `Rect` alive across the Tier 2 call: the
        # probe's `area(Rect(2, 3))` otherwise races its own finalizer.
        @test occursin("area(obj::Rect) = GC.@preserve obj Rect_area(obj.handle)", code)
    end

    @testset "an aliased destructor keeps its own name (-O2: Twig's D2 is Leaf's)" begin
        so = joinpath(FINALIZER_DIR, "julia", "libfinalizers." * Libdl.dlext)
        nm = read(`nm -gp --defined-only $so`, String)
        addr(sym) = (m = match(Regex("^(\\S+) [TW] " * sym * "\$", "m"), nm); m === nothing ? "" : m.captures[1])
        # The shape the fixture is built for: the two D2s share one address.
        @test addr("_ZN4TwigD2Ev") != "" && addr("_ZN4TwigD2Ev") == addr("_ZN4LeafD2Ev")
        md = RepliBuild._read_json(joinpath(FINALIZER_DIR, "julia", "compilation_metadata.json"))
        fns = md["functions"]
        twig = [f for f in fns if f["class"] == "Twig"]
        @test Set(f["mangled"] for f in twig if occursin(r"D[0-2]Ev$", f["mangled"])) ==
              Set(["_ZN4TwigD0Ev", "_ZN4TwigD1Ev", "_ZN4TwigD2Ev"])
        @test !any(f -> startswith(f["mangled"], "_ZN4Leaf") && f["class"] != "Leaf", fns)
        @test !any(f -> f["mangled"] == "_ZN4LeafD2Ev" && f["demangled"] != "Leaf::~Leaf()", fns)
        destroy = (m = match(r"function Twig_destroy_Twig\(.*?\nend"s, code); m === nothing ? "" : m.match)
        @test occursin(ends["_ZN4TwigD1Ev"], destroy) && !occursin("4Leaf", destroy)
        @test occursin("ccall((:$(ends["_ZN4TwigD0Ev"]), LIBRARY_PATH), Cvoid, (Ptr{Twig},), x.handle)", code)
    end

    @testset "a class whose only destructor is D0 binds delete_, which frees (-O2: Sprout)" begin
        so = joinpath(FINALIZER_DIR, "julia", "libfinalizers." * Libdl.dlext)
        nm = read(`nm -gp --defined-only $so`, String)
        # The shape the fixture is built for: Sprout has a D0 and no D1/D2.
        @test occursin(r"^\S+ [TW] _ZN6SproutD0Ev$"m, nm)
        @test !occursin("_ZN6SproutD1Ev", nm) && !occursin("_ZN6SproutD2Ev", nm)
        @test occursin(ends["_ZN6SproutD0Ev"], (m = match(r"function Sprout_delete_Sprout\(.*?\nend"s, code); m === nothing ? "" : m.match))
        @test !occursin("function Sprout_destroy_Sprout(", code)   # the docstring names it as absent
        @test occursin("**The deleting destructor.**", code)
        # Every variant: `destroy_` is D1, the complete-object destructor (D2,
        # the base-object one, is not emitted beside it), `delete_` is D0.
        @test occursin(ends["_ZN4LeafD1Ev"], (m = match(r"function Leaf_destroy_Leaf\(.*?\nend"s, code); m === nothing ? "" : m.match))
        @test !occursin("_mlir_ciface__ZN4LeafD2Ev_thunk", code)
        @test occursin(ends["_ZN4LeafD0Ev"], (m = match(r"function Leaf_delete_Leaf\(.*?\nend"s, code); m === nothing ? "" : m.match))
    end

    @testset "collected objects are freed" begin
        names = ["rect_finalizer_deletes", "widget_finalizer_calls_destroy_widget", "managed_leaf_deletes",
                 "managed_node_deletes", "managed_pooled_calls_its_static_deleter", "nothing_owns_a_plain",
                 "no_invented_class", "managed_twig_deletes_through_its_own_destructor",
                 "d0_only_class_binds_delete_which_frees_once", "destroy_and_delete_are_two_bindings"]
        r = run_isolated(`$FINALIZER_PROBE $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end
end
end # requires
