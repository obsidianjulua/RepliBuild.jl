# =============================================================================
# Virtual calls a vtable call in a thunk does not carry, live (2026-12-12)
#
# `jlcs.vcall` carries scalars and pointers only, so a virtual member that
# takes or returns a record by value had a thunk calling its symbol,
# `p->Shape::name()`: through a `Shape*` to a Square it ran Shape's version
# and returned its answer, with no error (simdjson's
# `get_active_implementation()->name()`). The build's forced unit now has one
# function per such member, `replibuild_virtual::v<id>(const Shape* self) {
# return self->name(); }`, a call C++ makes through the vtable, and the
# wrapper binds the member's name to it (Compiler._virtual_dispatch_plan).
#
# This builds test/virtual_record_test, wraps it, and calls it from a child
# (once through the JIT, once with AOT thunks): a `std::string`, a 16-byte
# record and a 32-byte record returned, a record taken, a pure virtual
# returning a `std::string`, an override that throws, each checked against
# the library's own C++ call of the same function; a scalar virtual and a
# member that is not virtual as before; a class template's member stays a
# call by symbol, and the wrap and its docstring say so.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild
import Libdl

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VREC_DIR = joinpath(@__DIR__, "virtual_record_test")

# The members a function of the forced unit calls through the vtable: the
# base's, and the overrides', since a `Square*` may point at a class derived
# from Square.
const VREC_DISPATCHED = ["_ZNK2vr5Shape4nameB5cxx11Ev", "_ZNK2vr5Shape6boundsEv", "_ZNK2vr5Shape7cornersEv",
                         "_ZNK2vr5Shape6scaledENS_4PairEd", "_ZNK2vr5Shape5riskyB5cxx11Ei",
                         "_ZNK2vr5Shape4kindB5cxx11Ev",
                         "_ZNK2vr6Square4nameB5cxx11Ev", "_ZNK2vr6Square6boundsEv", "_ZNK2vr6Square7cornersEv",
                         "_ZNK2vr6Square6scaledENS_4PairEd", "_ZNK2vr6Square5riskyB5cxx11Ei",
                         "_ZNK2vr6Square4kindB5cxx11Ev",
                         "_ZNK2vr6Circle4nameB5cxx11Ev", "_ZNK2vr6Circle6boundsEv",
                         "_ZNK2vr6Circle6scaledENS_4PairEd", "_ZNK2vr6Circle4kindB5cxx11Ev",
                         "_ZNK2vr10PairHolder3getEv"]
const VREC_PURE = "_ZNK2vr5Shape4kindB5cxx11Ev"
const VREC_SCALAR = "_ZNK2vr5Shape5sidesEv"
const VREC_TEMPLATE_MEMBER = "_ZNK2vr6HolderINS_4PairEE3getEv"

const VREC_PROBES = ["class_return_through_the_base", "small_record_return_through_the_base",
                     "hidden_pointer_return_through_the_base", "record_argument_through_the_base",
                     "pure_virtual_class_return", "exception_from_the_override", "scalar_virtual_unchanged",
                     "non_virtual_member_unchanged", "override_wrappers_unchanged",
                     "class_template_member_stays_static"]

function vrec_toml(path; aot::Bool)
    # Regenerated each run: it holds absolute, machine-local paths.
    write(path, """
    [project]
    name = "vrec"
    root = "$(escape_string(VREC_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(VREC_DIR, "src", "vr.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(VREC_DIR, "include")))"]
    aot_thunks = $(aot)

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
    return path
end

function vrec_child(wrapper, mode, probes)
    r = run_isolated(`$(joinpath(VREC_DIR, "probe_virtual_records.jl")) $wrapper $mode`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in probes
        @test (mode, n, get(v, n, "no PROBE line")) == (mode, n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(probes)
    return r.output
end

if requires("virtual calls a vtable call does not carry, live", :libJLCS, :clangxx)
@testset "Virtual calls a vtable call does not carry, live" begin
    for name in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(VREC_DIR, name)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = vrec_toml(joinpath(VREC_DIR, "replibuild.toml"); aot = false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    report = mktemp() do path, io
        redirect_stdout(io) do
            RepliBuild.wrap(toml_path)
        end
        close(io)
        read(path, String)
    end
    wrapper = joinpath(VREC_DIR, "julia", "Vrec.jl")
    @test isfile(wrapper)
    code = read(wrapper, String)
    out = dirname(wrapper)
    md = RepliBuild._read_json(joinpath(out, "compilation_metadata.json"))
    thunks = Set{String}(String.(RepliBuild._read_json(joinpath(out, "thunk_manifest.json"))["function_thunks"]))
    unit = read(joinpath(VREC_DIR, ".replibuild_cache", "replibuild_ctors.cpp"), String)

    @testset "the build: a function per member, standing for it" begin
        # (The destructors have functions of the same kind: test_delete_base_live.jl.)
        dispatchers = Dict{String,Any}(String(f["virtual_dispatch"]["of"]) => f for f in md["functions"]
                                       if haskey(f, "virtual_dispatch") && !haskey(f["virtual_dispatch"], "ends"))
        @test sort!(collect(keys(dispatchers))) == sort(VREC_DISPATCHED)
        checked = 0
        for sym in VREC_DISPATCHED
            f = get(dispatchers, sym, nothing)
            f === nothing && continue
            @test (sym, startswith(String(f["mangled"]), "_ZN18replibuild_virtual")) == (sym, true)
            @test (sym, String(f["parameters"][1]["name"]), f["has_object_pointer"]) == (sym, "this", true)
            @test (sym, haskey(f, "default_arguments")) == (sym, false)
            # It is the library's API, in its dynamic table.
            @test (sym, String(f["mangled"]) in thunks) == (sym, true)
            # ...and the member's own row is not called.
            @test (sym, sym in thunks) == (sym, false)
            checked += 1
        end
        @test checked == length(VREC_DISPATCHED)
        # One line each in the unit, a call on the object.
        @test count("\nnamespace replibuild_virtual { auto ", unit) == length(VREC_DISPATCHED)
        @test occursin("{ return self->name(); } }", unit)
        @test occursin("// $(VREC_PURE) through the vtable", unit)
        # Not for a scalar virtual (a vtable call already), nor a class
        # template's member, nor a member that is not virtual.
        @test !haskey(dispatchers, VREC_SCALAR) && VREC_SCALAR in thunks
        @test !haskey(dispatchers, VREC_TEMPLATE_MEMBER)
        @test !occursin("::label()", unit)
    end

    @testset "the wrap: bound under the member's name, and the one left says so" begin
        @test occursin("virtual member function(s) whose call a vtable call in a thunk does not carry", report)
        m = match(r"wrap: (\d+) virtual member function\(s\) are called by symbol[^\n]*", report)
        @test m !== nothing
        m === nothing || @test occursin("vr::Holder<vr::Pair>::get() const", m.match)
        m === nothing || @test !occursin("vr::Shape::", m.match)
        body(name) = (r = match(Regex("\"\"\"\\n    $name\\(.*?^end", "ms"), code); r === nothing ? "" : String(r.match))
        @test occursin("**Virtual.** Called through the vtable", body("vr_Shape_name_abi_cxx11"))
        @test occursin("_ZN18replibuild_virtual", body("vr_Shape_name_abi_cxx11"))
        @test occursin("**Virtual, called statically.**", body("vr_Holder_vr_Pair_get"))
        @test !occursin("called statically", body("vr_Shape_sides"))
        # The pure virtual is a call now, not a refusal.
        @test !occursin("ABI Safety Trap", body("vr_Shape_kind_abi_cxx11"))
    end

    @testset "from a child, through the JIT" begin
        vrec_child(wrapper, "jit", vcat(["jit_engine_initialized"], VREC_PROBES))
    end

    @testset "with AOT thunks" begin
        vrec_toml(toml_path; aot = true)
        aot_wrapper = redirect_stdout(devnull) do
            RepliBuild.wrap(toml_path)
        end
        @test isfile(joinpath(out, "libvrec_thunks." * Libdl.dlext))
        vrec_child(aot_wrapper, "aot", vcat(["aot_thunks_resolved"], VREC_PROBES))
    end
end
end # requires
