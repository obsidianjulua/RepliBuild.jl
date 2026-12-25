# =============================================================================
# What a reference takes beside its own class's objects, live (2026-12-25)
#
# test_taken_refs.jl's rules on a library (taken_refs_test), built and wrapped
# here and called from Julia in a child (probe_taken_refs.jl):
#
#   * a held smart pointer goes where C++ takes `T&` or `const T&`, as it went
#     at `T*`: the object it points at, through a thunk and a plain call, at a
#     base the class holds elsewhere too. It was a `MethodError`;
#   * a stream from the module's `std_ostringstream()` or `std_istringstream(x)`
#     goes where C++ takes that class itself, and so does a Julia `IO`: the
#     build's compiler gives the address (`strm<std::ostringstream>`);
#   * among overloads a call that worked goes where it went.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const TR_LIVE_DIR = joinpath(@__DIR__, "taken_refs_test")

if requires("What a reference takes beside its class's objects, live", :libJLCS, :clangxx)
@testset "What a reference takes beside its class's objects, live" begin
    toml_path = joinpath(TR_LIVE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "taken_refs"
    root = "$(escape_string(TR_LIVE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(TR_LIVE_DIR, "src", "refs.cpp")))"]

    [link]
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "the build's compiler said which streams" begin
        own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]
        @test sort!(collect(keys(own["streams"]))) ==
              ["std::istream", "std::istringstream", "std::ostream", "std::ostringstream"]
        @test Dict(k => s["input"] for (k, s) in own["streams"]) ==
              Dict("std::istream" => true, "std::istringstream" => true, "std::ostream" => false, "std::ostringstream" => false)
        @test isempty(get(own, "not_streams", Any[]))
    end
    @testset "a plain call stays one" begin
        for f in ("read_quick", "bump_quick", "read_name_quick", "put_quick", "put_base_quick")
            m = match(Regex("\nfunction tr_$f\\([^\n]*\n(.*?)\nend\n", "s"), code)
            @test (f, m !== nothing && occursin("ccall(", m.captures[1])) == (f, true)
        end
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(TR_LIVE_DIR, "probe_taken_refs.jl")) $wrapper`; timeout = 600)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["a_smart_pointer_at_a_reference", "a_plain_call", "a_base_of_the_object", "another_class_and_none",
                 "what_passed_still_passes", "beside_overloads", "the_holder_lives_across_the_call",
                 "a_lasting_stream_at_its_own_class", "a_lasting_stream_at_a_pointer", "an_io_at_a_string_stream",
                 "streams_beside_overloads", "a_constructor_keeps_it"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
