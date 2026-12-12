# =============================================================================
# A held smart pointer where C++ wants the object it points at, live (2026-12-12)
#
# The rules of test_cxx_objects.jl ("a held object at a pointer position of
# another type"), on a library: smart_pointee_test hands a class out behind
# `std::shared_ptr` and `std::unique_ptr`, as spdlog hands out its loggers and
# concurrencpp its executors. Given to the class's methods as `this`, or to a
# function taking a `Box*`, the held smart pointer was read as a `Box` (the
# Hub's concurrencpp: a wrong value, a hang, a crash). Now:
#
#   * the build's compiler says what each smart pointer points at, and the
#     wrapper writes it after its structs (`points_at!`);
#   * a held one passes as that object, as `sp->f()` does, through a thunk and
#     through a plain call, and at the base the class begins with;
#   * `RepliBuild.pointee(x)` is the object's address;
#   * at another class (a second base included) it is an `ArgumentError`
#     naming both, and one that points at nothing is refused before any call.
#
# Built and wrapped here, and called from Julia in a child (probe_pointee.jl),
# against the values C++ gives for the same calls.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SPT_LIVE_DIR = joinpath(@__DIR__, "smart_pointee_test")

if requires("A held smart pointer where C++ wants the object, live", :libJLCS, :clangxx)
@testset "A held smart pointer where C++ wants the object, live" begin
    toml_path = joinpath(SPT_LIVE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "smart_pointee"
    root = "$(escape_string(SPT_LIVE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(SPT_LIVE_DIR, "src", "pointee.cpp")))"]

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

    @testset "the build's compiler said what each smart pointer points at" begin
        own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]["types"]
        smart = sort!([k for k in keys(own) if occursin(r"^(shared|unique)_ptr<sp::Box", k)])
        @test length(smart) == 2
        for k in smart
            pt = get(own[k], "pointee", nothing)
            @test (k, pt isa AbstractDict) == (k, true)
            pt isa AbstractDict || continue
            @test (k, pt["type"], pt["via"]) == (k, "sp::Box", "operator->")
            @test startswith(pt["symbol"], "replibuild_own_ptr_")
        end
        # A class held as itself is no smart pointer, and neither is a class
        # with no such member.
        @test !haskey(own["Box"], "pointee")
        # One line per smart pointer kind, after the structs, naming the
        # struct and the base it begins with; the second base is not one.
        lines = [String(m.match) for m in eachmatch(r"(?m)^RepliBuild\.CxxObjects\.points_at!\(.*$", code)]
        @test length(lines) == 2
        @test all(l -> occursin(r", \"sp::Box\", \"replibuild_own_ptr_\d+\", Box, \(c_Base,\)\)$", l), lines)
        @test all(l -> findfirst(l, code)[1] > findfirst(r"(?m)^struct Box$", code)[1], lines)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(SPT_LIVE_DIR, "probe_pointee.jl")) $wrapper`; timeout = 600)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["a_held_object_at_its_own_type", "the_smart_pointer_by_reference",
                 "a_managed_object_and_a_typed_pointer", "a_smart_pointer_is_the_object_it_points_at",
                 "pointee_is_the_objects_address", "another_class_is_refused", "an_empty_one_is_refused",
                 "the_holder_lives_across_the_call"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
