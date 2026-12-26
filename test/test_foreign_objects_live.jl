# =============================================================================
# An object of one class where C++ takes another, live (2026-12-24)
#
# simdjson's `parser.iterate(padded_string)` reached the overload
# `iterate(std::string&)`: the position was `::Any`, an owning object converts
# to an untyped pointer, and the function called `reserve()` on the
# `padded_string`. Every pointer, every reference to a type with no struct and
# the object of every method took any object of any class the same way, and an
# object given to a method of its SECOND base was read at its first.
#
# This builds foreign_ref_test, whose functions answer the words of what they
# are handed, and calls them from a child with objects made with `new`, held,
# made by a factory function and `Ref`s: refused where C++ refuses them, and what
# belongs there passes, a raw pointer of any element type included. The rule is
# `test_foreign_objects.jl`'s. Needs clang++ and libJLCS.
#
# Negative checks (each made, seen to fail, restored): `CxxClasses.relation`
# answering `:unknown` (every refusal case, with 4242 and its neighbours);
# `_class_table_chunk` answering "" (the same); `_string_object_twins!`
# answering nothing (the overload set: a string object goes to the const one).
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const FOL_DIR = joinpath(@__DIR__, "foreign_ref_test")
const FOL_PROBES = ["the_fixture_reads_what_it_is_given", "a_string_position_refuses_every_other_class",
                    "a_raw_pointer_is_the_callers_word",
                    "containers_streams_and_smart_pointers", "a_class_position_and_a_method_refuse_another_class",
                    "what_belongs_there_still_passes", "a_derived_object_passes_at_its_base",
                    "the_overload_set_of_the_report"]

if requires("an object of one class where C++ takes another, live", :libJLCS, :clangxx)
@testset "An object of one class where C++ takes another, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(FOL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    # Regenerated each run: it holds absolute, machine-local paths.
    toml_path = joinpath(FOL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "fr"
    root = "$(escape_string(FOL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(FOL_DIR, "src", "foreign.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(FOL_DIR, "src")))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    shim_headers = ["foreign.h"]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "the wrapper says what each class and each position is" begin
        line(c) = "RepliBuild.CxxClasses.class!(_RB_CLASSES, $c"
        @test occursin(line("Padded, \"fr::Padded\")"), code)
        @test occursin(r"class!\(_RB_CLASSES, Multi, \"fr::Multi\"; bases = \(\(c_Base, 0\), \(Second, \d+\),\)\)", code)
        @test occursin(line("Failure, \"fr::Failure\"; unnamed = ((\"std::exception\", 0),))"), code)
        body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                      m === nothing ? "no function $name" : String(m.captures[1]))
        for f in ("fr_string_ref", "fr_string_ptr", "fr_string_ref_plain", "fr_string_ptr_plain")
            @test occursin("pointer_arg(Ptr{RepliBuild.JITManager.Declared{:var\"basic_string<char", body(f))
        end
        @test occursin("ccall(", body("fr_string_ptr_plain"))           # the plain path asks too
        @test !occursin("JITManager.Opaque}", code)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(FOL_DIR, "probe_foreign.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in FOL_PROBES
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(FOL_PROBES)
    end
end
end # requires
