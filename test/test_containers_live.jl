# =============================================================================
# A Julia collection where C++ takes or returns a container, live (2026-12-23)
#
# The rules of test_containers.jl, on a library: containers_test is built and
# wrapped, and called from Julia in a child, through the JIT and through thunks
# compiled ahead of time. Its functions write down what they received and return
# known values, so what is compared is values, both ways:
#
#   * maps, sets, their `multi` and unordered forms, a deque, lists, optionals and a
#     variant, the library's own map, set and optional; by value, `const&`, `&&`, by a
#     reference the function writes, and returned; inside each other three deep;
#   * a vector of a class whose constructions and destructions are counted: each
#     element is a copy of its own, ended once, after a return, after a throw, and
#     when a later element cannot be made;
#   * an enum element, in a map and in a vector; pairs and tuples inside a list, and
#     in a list of initial values;
#   * a container and a stream in one call: made in that order, both written back only
#     when the call returned, both ended;
#   * overloads beside a vector, a string, a number, a pointer and each other;
#   * what only looks like a container is none, and says so.
#
# Needs clang++ and libJLCS.
#
# Negative checks (2026-12-23), each undone:
#   * `CONTAINER_PREAMBLE`'s count after a build not asked: "equal_to_the_library"
#     fails (a set of two elements the library holds equal is passed with one);
#   * `CxxContainers._end!` made to end nothing: "objects", "every_object_ended_once"
#     and "optionals" fail;
#   * `written!` made to run in the `finally`: "maps_written" fails (a call that threw
#     changed the caller's Dict).
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CTL_DIR = joinpath(@__DIR__, "containers_test")
const CTL_PROBES = ["maps_returned", "maps_given", "maps_written", "sets", "equal_to_the_library", "sequences", "enum_elements_of_a_vector",
                    "objects", "every_object_ended_once", "optionals", "variants", "pairs_in_a_list", "overloads", "beside_a_stream", "a_throw",
                    "assigned_over_one", "look_alikes", "large_and_often"]

# Regenerated each run: it holds absolute, machine-local paths.
function ctl_toml(aot::Bool)
    path = joinpath(CTL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "ct"
    root = "$(escape_string(CTL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(CTL_DIR, "src", "containers.cpp")))"]
    aot_thunks = $(aot)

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
    return path
end

function ctl_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

# `f`'s value, and what it printed.
function ctl_captured(f)
    out = tempname()
    value = open(io -> redirect_stdout(f, io), out, "w")
    return (value, read(out, String))
end

if requires("containers, live", :libJLCS, :clangxx)
@testset "A Julia collection where C++ takes or returns a container, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(CTL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = ctl_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    (wrapper, said) = ctl_captured(() -> RepliBuild.wrap(toml_path))
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own = meta["ownership"]

    @testset "the compiler says which types are containers, and of what" begin
        all_of = vcat(collect(values(own["containers"])), collect(values(own["parts"])))
        plain(t) = replace(t, "std::__cxx11::" => "std::")
        form(t) = (e = [e for e in all_of if get(e, "type", nothing) !== nothing && startswith(plain(e["type"]), t)]; isempty(e) ? "none" : first(e)["form"])
        @test [form("std::" * t) for t in ("map<", "unordered_map<", "set<", "unordered_set<", "multiset<", "multimap<", "deque<", "list<",
                                            "forward_list<", "vector<lib::Tag", "optional<", "variant<", "pair<", "tuple<")] ==
              ["map", "map", "set", "set", "multiset", "multimap", "range", "range", "range", "range", "optional", "variant", "pair", "tuple"]
        @test (form("lib::Table<"), form("lib::IdSet"), form("lib::Maybe<")) == ("map", "set", "optional")
        @test all(e -> !haskey(e, "form") || e["version"] == RepliBuild.OwnershipUnit.CONTAINER_VERSION, all_of)
        # What is inside is described once per type: an array, a container, a class.
        parts = own["parts"]
        @test haskey(parts, "lib::Tag") && parts["lib::Tag"]["copy"] && parts["lib::Tag"]["ends"]
        @test any(k -> startswith(k, "std::vector<int"), keys(parts))
        @test count(k -> k == "lib::Tag", keys(parts)) == 1
        # Named like one, or with one's functions, and none.
        @test "Once" in [n["key"] for n in own["not_containers"]]
        @test !any(k -> occursin("NoEnd", k) || startswith(k, "stack<"), keys(own["containers"]))
        # The functions are in the library and are not part of what it offers.
        @test !any(f -> occursin("replibuild_own_", String(get(f, "mangled", ""))) || occursin("replibuild_force", String(get(f, "mangled", ""))),
                   meta["functions"])
    end

    @testset "the wrapper says what changed, and what it does not make" begin
        @test occursin("C++ `Scene` takes no Julia value and is not read into one: it is a class of the library's that cannot be built", said)
        @test occursin("1 type(s) that look like a container are none a Julia value stands for (the build's compiler says so): Once", said)
        changed = only(m.match for m in eachmatch(r"wrap: \d+ function\(s\) return a Julia value where they returned the C\+\+ container[^\n]*",
                                                  last(split(said, "generating again"))))
        for (f, t) in (("lib_make_ages_abi_cxx11", "Dict{String, Int32}"), ("lib_make_queue", "Vector{Int32}"), ("lib_maybe_int", "Union{Nothing, Int32}"))
            @test occursin("$f -> $t", changed)
        end
        for f in ("lib_make_ages_abi_cxx11_held", "lib_kept_ages_abi_cxx11_ptr", "lib_maybe_int_held", "lib_make_tags_held")
            @test occursin("\nfunction $f(", code)
        end
        # Each constant is defined, and what it is made of ahead of it.
        named = Set(m.match for m in eachmatch(r"_RB_CTR_\d+", code))
        bound = [m.captures[1] for m in eachmatch(r"\nconst (_RB_CTR_\d+) = ", code)]
        @test length(bound) >= 30 && named == Set(bound) && allunique(bound)
    end

    @testset "called from Julia, through the JIT" begin
        ctl_check_probe(run_isolated(`$(joinpath(CTL_DIR, "probe_containers.jl")) $wrapper jit`; timeout = 900), CTL_PROBES)
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(ctl_toml(true))
        @test isfile(aot_wrapper)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        ctl_check_probe(run_isolated(`$(joinpath(CTL_DIR, "probe_containers.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], CTL_PROBES))
    end
end
end # requires
