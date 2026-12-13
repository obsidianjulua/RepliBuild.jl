# =============================================================================
# A class by value whose copy constructor the library never emitted, live (2026-12-12)
#
# `struct Cb { std::function<int(int)> f; Counted c; }; int run_cb(Cb, int);`
# built at -O2: nothing in the library copies a `Cb`, so its implicit copy
# constructor has no symbol (tinygltf's `URICallbacks`, whose
# `SetURICallbacks` was a trap while `SetFsCallbacks` worked only because the
# library happened to copy an `FsCallbacks`). A missing symbol never means
# trivial, so the thunk could make no temporary and the call was refused,
# though the build's ownership unit had compiled the type's own copy, move and
# end. Now the wrapper makes the temporary with them (`CxxObjects.byvalue`),
# the thunk passes its address, and the temporary is ended after the call.
#
# Built and wrapped here; a child (probe_made_temp.jl) calls through the JIT,
# a second wraps with `aot_thunks` and calls through the thunks library, and
# both count every object the library constructs and destroys.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using Libdl
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const MT_LIVE_DIR = joinpath(@__DIR__, "made_temp_test")
const MT_PROBE = joinpath(MT_LIVE_DIR, "probe_made_temp.jl")
const MT_PROBES = ["thunks_loaded", "an_object_is_copied_for_the_call", "a_string_member_is_copied",
                   "a_plain_value_is_copied", "what_the_callee_keeps_is_a_real_copy", "a_moved_object_is_taken",
                   "every_object_is_ended_once"]

# Regenerated each run: it holds absolute, machine-local paths.
function made_temp_toml(aot::Bool)
    path = joinpath(MT_LIVE_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "made_temp"
    root = "$(escape_string(MT_LIVE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(MT_LIVE_DIR, "src", "mt.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(MT_LIVE_DIR, "include")))"]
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

function made_temp_check_probe(r)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in MT_PROBES
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(MT_PROBES)
end

if requires("A class by value whose copy constructor the library never emitted, live", :libJLCS, :clangxx)
@testset "A class by value whose copy constructor the library never emitted, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(MT_LIVE_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = made_temp_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    out = dirname(wrapper)
    lib = joinpath(out, "libmade_temp." * Libdl.dlext)
    code = read(wrapper, String)
    md = RepliBuild._read_json(joinpath(out, "compilation_metadata.json"))

    @testset "the library has no copy constructor, the build has one, and the wrapper makes the temporary" begin
        dyn = something(RepliBuild.Compiler._runtime_symbol_names(lib), Set{String}())
        for (cls, mangled) in (("Cb", "_ZN2mt2Cb"), ("Label", "_ZN2mt5Label"))
            # The case: a destructor, no copy constructor.
            @test (cls, any(s -> startswith(s, mangled * "D"), dyn)) == (cls, true)
            @test (cls, any(s -> startswith(s, mangled * "C1ERK") || startswith(s, mangled * "C2ERK"), dyn)) == (cls, false)
            f = md["ownership"]["types"][cls]
            @test (cls, f["ends"], f["copy"]) == (cls, true, true)
        end
        raii = RepliBuild.JLCSIRGenerator._collect_class_raii(md)
        @test (raii["Cb"][:temp], raii["Label"][:temp]) == ("caller", "caller")
        body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                      m === nothing ? "no function $name" : String(m.captures[1]))
        for (name, cls) in (("mt_run_cb", "Cb"), ("mt_label_sum", "Label"), ("mt_keep_cb", "Cb"))
            b = body(name)
            @test (name, occursin("ABI Safety Trap", b)) == (name, false)
            @test occursin("RepliBuild.CxxObjects.byvalue($cls, _RB_OWN_", b)
            @test occursin("RepliBuild.CxxObjects.settle!(_rb_v1)", b)
        end
    end

    @testset "through the JIT, from a child: each temporary made once and ended once" begin
        made_temp_check_probe(run_isolated(`$MT_PROBE $wrapper jit`; timeout = 900))
    end

    @testset "the same through AOT thunks" begin
        aot_toml = made_temp_toml(true)
        made_temp_check_probe(run_isolated(`$MT_PROBE $aot_toml aot`; timeout = 1200))
        @test isfile(joinpath(out, "libmade_temp_thunks." * Libdl.dlext))
        @test occursin("JITManager.invoke_aot_ptr(", read(wrapper, String))
    end
end
end # requires
