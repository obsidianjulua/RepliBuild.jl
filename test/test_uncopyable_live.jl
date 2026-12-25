# =============================================================================
# Types C++ can end and move and cannot copy, live
#
# uncopyable_test is built and wrapped, and called from a child. Its types say they can be
# copied (`std::is_copy_constructible`) and compiling the copy is an error: a std::vector,
# a list and a map of what is only moved, and every class that holds one. The compiler's
# diagnostics are what says so, which is why this runs on every toolchain.
#
#   * each is held where C++ built it and ended once, collected or released;
#   * its elements are read in place, from the held object, a member and a reference;
#   * a by-value parameter takes the object, and nothing is copied by its bytes;
#   * a type whose own functions (building an array) do not compile is held all the same.
#
# Needs clang++ and libJLCS.
#
# Negative check: `OwnershipUnit.lose_parts!` made to answer `false` (a row whose copy does
# not compile is dropped): "what the build found" fails for every type and all five probes
# fail.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const UNC_DIR = joinpath(@__DIR__, "uncopyable_test")
const UNC_PROBES = ["ended_once", "read_in_place", "a_member", "passed", "no_julia_value"]

if requires("uncopyable types, live", :libJLCS, :clangxx)
@testset "C++ objects that cannot be copied, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(UNC_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(UNC_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "unc"
    root = "$(escape_string(UNC_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(UNC_DIR, "src", "uncopyable.cpp")))"]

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
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
        RepliBuild.wrap(toml_path)
    end
    wrapper = joinpath(UNC_DIR, "julia", "Unc.jl")
    @test isfile(wrapper)
    code = read(wrapper, String)
    own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]

    @testset "what the build found" begin
        facts(t) = sort!(unique((e["ends"], e["copy"], e["move"]) for (k, e) in own["types"] if startswith(k, t)))
        for t in ("vector<std::unique_ptr<", "vector<std::vector<", "vector<std::pair<", "vector<un::Once", "list<", "map<", "Crew",
                  ("Box$i" for i in 1:6)...)
            @test (t, facts(t)) == (t, [(true, false, true)])
        end
        @test facts("Pinned") == [(true, false, false)]
        @test isempty(own["skipped"])
        @test isempty(own["members"]["skipped"])
        # The array of what no constructor copies is an object, and no array.
        @test !any(startswith("vector<un::Once"), keys(get(own, "arrays", Dict())))
    end

    @testset "what the wrapper says" begin
        # No Julia value, so no `_held` twin and no maker.
        @test occursin("function un_things_make(", code) && !occursin("un_things_make_held", code)
        @test !occursin(r"CxxElements\.lasting\(", code)
        @test !occursin("nothing ends it", code)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(UNC_DIR, "probe_uncopyable.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in UNC_PROBES
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(UNC_PROBES)
    end
end
end # requires
