# =============================================================================
# [wrap] exclude_symbols naming members only the forced unit defines, live
# (2026-12-12)
#
# test_exclude_symbols.jl (unit) checks that `_apply_symbol_filter!` counts a
# pattern that matched what the build left out. This builds
# test/exclude_inline_test with patterns for an out-of-line member, two
# members defined in the class body (one with a default argument) and a
# class whose constructor is inline: the build leaves the inline ones out of
# its forced unit, so they are in neither the library nor the metadata, and
# wrap must still count their patterns as matched (tomlplusplus's
# `path::begin*`, which wrap refused as "matched nothing"). A pattern that
# matches nothing at any stage stays an error.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
ENV["REPLIBUILD_JULIA_ENV"] = "none"

const EXCLUDE_INLINE_DIR = joinpath(@__DIR__, "exclude_inline_test")

function exclude_inline_toml(path, patterns)
    # Regenerated each run: it holds absolute, machine-local paths.
    write(path, """
    [project]
    name = "excludeinline"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(EXCLUDE_INLINE_DIR))"

    [compile]
    # -fstandalone-debug: `Pt`'s definition is in the DWARF only with it
    # (constructor homing), and with no definition no row is planned.
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(EXCLUDE_INLINE_DIR, "src", "ex.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(EXCLUDE_INLINE_DIR, "include")))"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    exclude_symbols = [$(join(["\"$p\"" for p in patterns], ", "))]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    return path
end

if requires("exclude_symbols on members only the forced unit defines, live", :libJLCS, :clangxx)
@testset "exclude_symbols on members only the forced unit defines, live" begin
    for name in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(EXCLUDE_INLINE_DIR, name)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    patterns = ["ex::Bag::count*", "ex::Bag::first*", "ex::Bag::scaled*", "ex::Pt::Pt*"]
    toml_path = exclude_inline_toml(joinpath(EXCLUDE_INLINE_DIR, "replibuild.toml"), patterns)

    library = redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    mangled = Set(String(f["mangled"]) for f in md["functions"])
    exported = Set(RepliBuild.Compiler._nm_dynamic_names(
        read(RepliBuild.Tools.tool_cmd(`nm -D --defined-only $library`), String)))

    @testset "the build left the inline members out, and says which pattern did" begin
        # The out-of-line member is the library's: wrap drops it.
        @test "_ZNK2ex3Bag5countEv" in exported && "_ZNK2ex3Bag5countEv" in mangled
        # The excluded inline members and constructor were never compiled.
        for s in ("_ZNK2ex3Bag5firstEv", "_ZNK2ex3Bag6scaledEi", "_ZN2ex2PtC1Eii", "_ZN2ex2PtC2Eii")
            @test (s, s in exported, s in mangled) == (s, false, false)
        end
        # ...and no default-argument or `new` row stands in for them.
        @test !any(f -> occursin("scaled", String(get(f, "demangled", ""))) ||
                        occursin("ex::Pt::Pt", String(get(f, "demangled", ""))) ||
                        occursin("_rb_new_Pt", String(get(f, "demangled", ""))), md["functions"])
        # The kept inline member was forced as before.
        @test "_ZNK2ex3Bag4lastEv" in exported && "_ZNK2ex3Bag4lastEv" in mangled
        dropped = vcat([s for s in md["inline_methods"]["skipped"] if haskey(s, "excluded")],
                       [s for s in md["inline_constructors"]["skipped"] if haskey(s, "excluded")])
        @test sort!([String(s["symbol"]) for s in dropped]) ==
              ["_ZN2ex2PtC4Eii", "_ZNK2ex3Bag5firstEv", "_ZNK2ex3Bag6scaledEi"]
        @test all(s -> s["reason"] == "dropped by [wrap] exclude_symbols", dropped)
    end

    @testset "called through the wrapper, from a child" begin
        r = run_isolated(`$(joinpath(EXCLUDE_INLINE_DIR, "probe_exclude_inline.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["excluded_members_are_not_bound", "kept_members_are_called"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
    end

    @testset "a pattern that matches nothing at any stage is still an error" begin
        # Wrap alone reads the new list: no rebuild.
        exclude_inline_toml(toml_path, vcat(patterns, ["ex::Bag::nowhere*"]))
        err = try
            redirect_stdout(devnull) do
                RepliBuild.wrap(toml_path)
            end
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing && occursin("1 pattern(s) matched nothing", err) &&
              occursin("ex::Bag::nowhere*", err) && !occursin("ex::Bag::first*", err)
        exclude_inline_toml(toml_path, patterns)
    end
end
end # requires
