# =============================================================================
# The members a [types] templates entry instantiates, under hidden
# visibility, live (2026-12-13)
#
# test/template_hidden_test: a header of class templates (`th::Acc<T>`, which
# the library's source names as a type and calls nothing of; `th::Box<T>`,
# which no source names at all, with a destructor and default arguments) and
# a function template a member calls (`th::add_self<T>`). The recipe lists
# `th::Acc<double>` and `th::Box<double>` under `[types] templates`, with
# `[compile] visibility = "hidden"`.
#
# Before: the templates unit's explicit instantiations defined every member,
# and the compile hid them all, so none reached the dynamic table or the
# wrapper; and `Box<double>`, declared by the DWARF in the templates unit
# alone, had no header for the forced unit, so nothing made one with `new`.
# Now the unit's `weak_odr hidden` definitions are made exportable at link
# (Compiler.record_template_instance_symbols!), and every generated unit
# names such a record under `[types] template_headers`
# (Compiler._record_unit_headers).
#
# Built (hidden, then default visibility), wrapped, the dynamic table read,
# and the members called from Julia in a child (probe_template_hidden.jl)
# against what C++ gives for the same calls (expect.cpp).
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const TH_LIVE_DIR = joinpath(@__DIR__, "template_hidden_test")

# Every member the two explicit instantiations define, by symbol (a
# constructor's and destructor's two variants: C1 is an alias of C2).
const TH_MEMBERS = [
    "_ZN2th3AccIdEC1Ed", "_ZN2th3AccIdEC2Ed",
    "_ZNK2th3AccIdE3getEv", "_ZNK2th3AccIdE5twiceEv", "_ZNK2th3AccIdE6scaledEd",
    "_ZN2th3BoxIdEC1Edd", "_ZN2th3BoxIdEC2Edd", "_ZN2th3BoxIdED1Ev", "_ZN2th3BoxIdED2Ev",
    "_ZNK2th3BoxIdE5widthEv", "_ZNK2th3BoxIdE5clampEdd",
]
# What the templates unit instantiates only implicitly, and its own helper.
const TH_LOCAL = ["_ZN2th8add_selfIdEET_S1_", "_ZN16replibuild_force3tagIN2th3AccIdEELi0EEEvPT_"]

function th_build(visibility::Union{Nothing,String})
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(TH_LIVE_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(TH_LIVE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "template_hidden"
    root = "$(escape_string(TH_LIVE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(TH_LIVE_DIR, "src", "th.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(TH_LIVE_DIR, "include")))"]
    $(visibility === nothing ? "" : "visibility = \"$visibility\"")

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
    template_headers = ["th/th.hpp"]
    templates = ["th::Acc<double>", "th::Box<double>"]

    [cache]
    enabled = false
    """)
    lib = redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    return (toml_path, lib, wrapper)
end

if requires("[types] templates members under hidden visibility, live", :libJLCS, :clangxx)
@testset "[types] templates members under hidden visibility, live" begin
    (toml_path, lib, wrapper) = th_build("hidden")
    @test isfile(lib) && isfile(wrapper)
    code = read(wrapper, String)
    md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    sidecar = joinpath(TH_LIVE_DIR, ".replibuild_cache", "replibuild_templates.json")

    @testset "the members are exported; what the unit only instantiated implicitly is not" begin
        dyn = RepliBuild.Compiler._runtime_defined_names(lib)
        @test dyn !== nothing
        for s in TH_MEMBERS
            @test (s, s in dyn) == (s, true)
        end
        for s in TH_LOCAL
            @test (s, s in dyn) == (s, false)
        end
        # The library's own export is as it was.
        @test "_Z7th_readPKN2th3AccIdEE" in dyn
        # The sidecar holds exactly the members, read off the unit's IR.
        @test sort!(String.(RepliBuild._read_json(sidecar))) == sort(TH_MEMBERS)
    end

    @testset "the wrapper binds them, and Box<double> is made with new" begin
        for f in ("th_Acc_double_get", "th_Acc_double_twice", "th_Acc_double_scaled",
                  "th_Box_double_width", "th_Box_double_clamp")
            @test (f, occursin("function $f(", code)) == (f, true)
        end
        # Declared, by the DWARF, in the templates unit alone: the case
        # `[types] template_headers` names the headers for.
        box = md["struct_definitions"]["Box<double>"]
        @test all(f -> basename(String(f)) == "replibuild_templates.cpp", box["decl_files"])
        @test !any(s -> occursin("declared in no header", String(s["reason"])),
                   vcat(md["inline_constructors"]["skipped"], md["inline_methods"]["skipped"]))
        heap = md["heap_constructors"]
        @test sort!([Int(r["omitted"]) for r in heap["bound"] if r["class"] == "Box<double>"]) == [0, 1]
        @test haskey(heap["deleters"], "Box<double>")
        @test occursin("mutable struct ManagedBox_double", code)
        # No member is reported as one to list in [types] templates.
        @test !any(s -> occursin("list the specialization in [types] templates", String(s["reason"])),
                   md["inline_methods"]["skipped"])
    end

    @testset "called from Julia: the values C++ gives" begin
        exe = joinpath(TH_LIVE_DIR, "build", "expect")
        run(`clang++ -std=c++17 -O2 -I$(joinpath(TH_LIVE_DIR, "include")) $(joinpath(TH_LIVE_DIR, "expect.cpp")) -o $exe`)
        expected = joinpath(TH_LIVE_DIR, "build", "expect.txt")
        write(expected, read(`$exe`, String))
        r = run_isolated(`$(joinpath(TH_LIVE_DIR, "probe_template_hidden.jl")) $wrapper $expected`; timeout = 600)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["acc_get", "acc_twice", "acc_scaled", "box_width", "box_clamp_low", "box_clamp_high",
                 "box_default_width"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end

    @testset "default visibility: nothing hidden, nothing to make exportable" begin
        (_, lib2, _) = th_build(nothing)
        @test RepliBuild._read_json(sidecar) == Any[]
        dyn = RepliBuild.Compiler._runtime_defined_names(lib2)
        @test all(in(dyn), TH_MEMBERS)
    end
end
end # requires
