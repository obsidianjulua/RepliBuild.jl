# =============================================================================
# Containers a library fills through a pointer, live (2026-12-31; the Hub's re2)
#
# `void words(std::vector<std::string>* out)` takes an object only C++ can make. Where
# nothing else named the type the wrapper had nothing to make one with. Built twice from
# one source, thunks compiled at load and ahead of time, and called in a child each:
#
#   * a maker for a type a pointer alone names: filled, read, kept, ended once;
#   * a pointer position takes what it took: no Julia vector, no object of another type;
#   * a `std::optional` behind a pointer is refused as a value of no size and filled in a
#     buffer of `struct_size`;
#   * `create_std_…` (`[types] templates`) works in a wrapper with ahead-of-time thunks,
#     where it raised "JIT not initialized", and starts no JIT there.
#
# Needs clang++ and libJLCS.
#
# Negative checks (2026-12-31), each undone:
#   * the loop over `behind` in `OwnershipUnit.plan` made empty: 3 cases fail in each mode
#     (no `std_vector_std_string`, no `std_vector_int`);
#   * the call of `_aot_lookup` taken out of `_lookup_cached`: "the_factories" fails, in
#     the wrapper with ahead-of-time thunks alone.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const PCL_DIR = joinpath(@__DIR__, "pointed_containers_test")
const PCL_PROBES = ["thunks_from", "filled_through_a_pointer", "kept_and_ended_once", "what_is_refused",
                    "named_by_a_reference_too", "an_optional_by_pointer", "the_factories"]

if requires("containers behind a pointer, live", :libJLCS, :clangxx)
@testset "Containers behind a pointer, live" begin
@testset "thunks: $mode" for mode in ("jit", "aot")
    dir = joinpath(PCL_DIR, "build", mode)           # (`build/` is not tracked)
    ispath(dir) && RepliBuild._rm_tree(dir)
    mkpath(dir)
    toml_path = joinpath(dir, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "pct_$mode"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(PCL_DIR, "src", "pointed.cpp")))"]
    aot_thunks = $(mode == "aot")

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    templates = ["std::vector<int>", "std::string", "std::map<int, int>"]

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
        RepliBuild.wrap(toml_path)
    end
    wrapper = only(filter(endswith(".jl"), readdir(joinpath(dir, "julia"); join = true)))
    @test isfile(joinpath(dir, "julia", "libpct_$(mode)_thunks.so")) == (mode == "aot")
    r = run_isolated(`$(joinpath(PCL_DIR, "probe_pointed.jl")) $wrapper $mode`; timeout = 900)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in PCL_PROBES
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(PCL_PROBES)
end
end
end # requires
