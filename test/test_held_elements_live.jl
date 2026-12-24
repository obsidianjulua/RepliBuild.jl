# =============================================================================
# C++ containers read where they are, and containers that last, live (2026-12-23)
#
# The rules of test_held_elements.jl, on a library: held_elements_test is built and
# wrapped, and its containers read in place in a child.
#
#   * arrays, nested arrays, objects, strings, sets, maps, lists and a library's own
#     array, from a held object, a member and a pointer the library returned;
#   * the library grows, shrinks and empties a container the caller has a view of, between
#     two reads and in the middle of a loop: what is read is what is there, or an error;
#   * a `const` array, one whose class hands its elements out as `const`, a released and a
#     moved object, and what is no container: refused, each with its reason;
#   * a container a maker made goes to every position of its type, a function that keeps
#     its address reads it after a collection, and each of 3,000 is ended once.
#
# Needs clang++ and libJLCS.
#
# Negative checks (2026-12-23), each undone:
#   * `CxxElements._where` made to remember its first answer for an object: a count read
#     from freed memory asks for more memory than there is ("the_library_resizes_it"),
#     and three more cases read what the container was;
#   * an entry's part taken from the address it was made with: the value and the node the
#     library took out are read ("the_library_resizes_it");
#   * `CxxElements.lasting` made to end the object it built: "one_that_lasts" fails.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const HEL_DIR = joinpath(@__DIR__, "held_elements_test")
const HEL_PROBES = ["an_array_in_place", "the_library_resizes_it", "elements_of_every_kind", "sets_maps_and_lists", "a_library_s_own",
                    "through_a_pointer", "what_is_refused", "a_view_keeps_its_owner", "one_that_lasts", "ended_once"]

if requires("held elements, live", :libJLCS, :clangxx)
@testset "The elements of a C++ container where they are, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(HEL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(HEL_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "het"
    root = "$(escape_string(HEL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(HEL_DIR, "src", "held.cpp")))"]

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
    wrapper = joinpath(HEL_DIR, "julia", "Het.jl")
    @test isfile(wrapper)
    code = read(wrapper, String)
    own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]

    @testset "the compiler says which are one block, may be written, and are found by a key" begin
        all_of = merge(own["containers"], own["members"]["types"])
        fact(t) = [(e["block"], e["writes"], e["finds"]) for (k, e) in all_of if startswith(k, t) && haskey(e, "form")]
        @test fact("Bag") == [(true, true, false)]
        @test fact("Sealed") == [(true, false, false)]
        @test fact("Split") == [(true, false, false)]    # what its type says; the object says otherwise
        @test !isempty(fact("vector<")) && all(==((true, true, false)), fact("vector<"))
        @test !isempty(fact("map<")) && all(==((false, false, true)), vcat(fact("map<"), fact("set<"), fact("unordered_map<")))
        @test all(==((false, false, false)), vcat(fact("list<"), fact("deque<"), fact("optional<")))
    end

    @testset "what the wrapper says" begin
        made = [String(m.captures[1]) for m in eachmatch(r"^(\w+)\(x = \(\)\) = RepliBuild\.CxxElements\.lasting\("m, code)]
        @test allunique(made) && issubset(["std_vector_int", "std_map_std_string_int", "std_set_std_string", "std_set_std_string_held_NoCase",
                                           "std_vector_std_vector_int", "std_list_std_vector_int", "std_vector_held_Part", "make_Bag"], made)
        @test occursin(r"held_Model_numbers_ref\(this::Any\) -> Ptr\{_RB_AT_\d+\{true\}\}", code)
        # The unit's own functions are none of the library's.
        @test !occursin("function replibuild_", code)
    end

    @testset "read from Julia" begin
        r = run_isolated(`$(joinpath(HEL_DIR, "probe_held.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in HEL_PROBES
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(HEL_PROBES)
    end
end
end # requires
