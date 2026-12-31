# =============================================================================
# A smart pointer to a derived class where C++ takes one to its base, live (2026-12-31)
#
# concurrencpp's `runtime` hands out a `std::shared_ptr<manual_executor>` and its timers
# take a `std::shared_ptr<executor>`: in C++ the one is made from the other, and from
# Julia the call was refused, since a held object passed by value only at its own type.
# smart_upcast_test has that shape, with the base away from the start of the object, a
# virtual one, and one that cannot delete what derives from it.
#
#   * the build compiles one function per pair of smart pointers whose classes derive,
#     and its compiler says which pairs convert;
#   * by value and by `const&` or `&&`, the call gets the one C++ makes, which shares the
#     object (or takes it, for a `std::unique_ptr`), and which is ended after the call;
#   * any other class is refused as before.
#
# Built and wrapped here, and called from Julia in a child (probe_upcast.jl), against the
# values C++ gives for the same calls.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SUP_LIVE_DIR = joinpath(@__DIR__, "smart_upcast_test")

if requires("A smart pointer to a derived class where C++ takes one to its base, live", :libJLCS, :clangxx)
@testset "A smart pointer to a derived class where C++ takes one to its base, live" begin
    toml_path = joinpath(SUP_LIVE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "smart_upcast"
    root = "$(escape_string(SUP_LIVE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(SUP_LIVE_DIR, "src", "upcast.cpp")))"]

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
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "the build's compiler said which pairs convert" begin
        own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]
        conv = get(own, "conversions", Dict{String,Any}())
        from(k) = Dict(String(f["type"]) => (f["copy"], f["move"]) for f in get(get(conv, k, Dict()), "from", []))
        base = from("shared_ptr<up::Base>")
        # A pair per class that derives from it, by whether the source stays its owner's.
        @test get(base, "shared_ptr<up::Derived>", nothing) == (true, true)
        @test get(base, "shared_ptr<up::Virtual>", nothing) == (true, true)
        @test only(v for (k, v) in base if startswith(k, "unique_ptr<up::Derived,")) == (false, true)
        # One no function takes by value or returns is described there alone.
        @test keys(from("shared_ptr<up::Seen>")) == Set(["shared_ptr<up::SeenDerived>"]) && !haskey(own["types"], "shared_ptr<up::Seen>")
        # Nothing for a class that derives from no other here, and none asked about.
        @test !haskey(conv, "shared_ptr<up::Other>")
        @test !any(k -> occursin("Other", k), keys(base))
        # A base whose destructor is not virtual was asked about, and is none.
        @test !any(k -> occursin("Plain", k), keys(conv))
        @test any(n -> occursin("PlainDerived", n["key"]) && occursin("virtual", n["reason"]), get(own, "not_conversions", []))
        # The rows are not types a wrapper holds.
        @test !any(k -> startswith(k, "conversion:") || startswith(k, "converted:"), keys(own["types"]))
        @test !any(s -> startswith(s["key"], "conversion:") || startswith(s["key"], "converted:"), own["skipped"])
        @test occursin(r"(?m)^RepliBuild\.CxxObjects\.converts_from!\(_RB_OWN_\d+, \"shared_ptr<up::Derived>\"", code)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(SUP_LIVE_DIR, "probe_upcast.jl")) $wrapper`; timeout = 600)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["a_shared_ptr_by_value",
                 "a_virtual_base",
                 "an_empty_one_stays_empty",
                 "by_reference",
                 "a_base_taken_only_by_reference",
                 "the_library_keeps_it",
                 "move_gives_it_away",
                 "a_call_that_throws_ends_the_temporary",
                 "a_unique_ptr_is_taken",
                 "a_base_that_cannot_delete_it",
                 "one_inside_a_container",
                 "a_constructor_and_a_method",
                 "another_class_is_refused"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
