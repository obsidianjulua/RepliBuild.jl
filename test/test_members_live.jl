# =============================================================================
# The members of a live C++ object, read and written from Julia, live (2026-12-23)
#
# The rules of test_members.jl, on a library: members_test is built and wrapped, and its
# objects read and written in a child. C++ writes down what each member holds, so a read
# is compared with what C++ set and a write with what C++ then has.
#
#   * every kind of member: containers of plain data, of a class and of each other, a
#     string, an optional, a variant, smart pointers empty and set, atomics, the library's
#     own of each, scalars, an enum, arrays, a plain struct;
#   * from an object a call returned (`member` and its properties), a `Managed` object, a
#     factory class's object and a pointer; three records deep; a base class's members; a
#     packed record and one with bitfields, which have no fields in Julia;
#   * a wrong value, one that does not fit, an element whose copy throws, a store that
#     throws: an error, and the member as it was;
#   * a `const` member, a reference, a smart pointer, what C++ does not copy, a copied
#     struct: refused, each with its reason;
#   * a class whose constructions and destructions are counted, over 10,000 writes.
#
# Needs clang++ and libJLCS.
#
# Negative checks (2026-12-23), each undone:
#   * `CxxContainers.assign!` made to copy the new object's bytes over the member and end
#     it: "paths" ends the process (a container pointing at freed memory);
#   * `CxxObjects._member` made to read from a copy of the struct: "read_a_held_object"
#     does not return (a `std::map`'s end is in the object, and the copy's walk passes it).
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const MEL_DIR = joinpath(@__DIR__, "members_test")
const MEL_PROBES = ["read_a_held_object", "read_through_a_pointer", "paths", "in_place", "write_each_kind", "a_wrong_value_changes_nothing",
                    "atomics_and_pointers", "what_nobody_may_write", "types_held_as_bytes", "plain_data_alone", "the_address_of_a_member", "ended_once", "no_growth"]

if requires("members, live", :libJLCS, :clangxx)
@testset "The members of a live C++ object, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(MEL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(MEL_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "mt"
    root = "$(escape_string(MEL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(MEL_DIR, "src", "members.cpp")))"]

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
    wrapper = joinpath(MEL_DIR, "julia", "Mt.jl")
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    members = meta["ownership"]["members"]

    @testset "the compiler says what each member type is" begin
        how(t) = sort!(unique(String[e["how"] for (k, e) in members["types"] if startswith(k, t)]))
        @test [how(t) for t in ("vector<int", "vector<lib::Part", "map<", "unordered_map<", "set<", "list<", "optional<", "variant<", "Bag")] ==
              vcat([["array"]], fill(["container"], 8))
        @test (how("basic_string<char,"), how("atomic<"), how("Gauge"), how("shared_ptr<"), how("unique_ptr<"), how("Handle<")) ==
              (["text"], ["cell"], ["cell"], ["pointer"], ["pointer"], ["pointer"])
        # One answer a type, however many members have it, and none for a call to be decided by.
        @test members["version"] == RepliBuild.OwnershipUnit.MEMBER_VERSION
        @test all(k -> !haskey(get(meta["ownership"], k, Dict()), "atomic<int>"), ("types", "containers", "arrays"))
        # Bits have no address: a container that gives values.
        @test how("vector<bool") == ["container"] && isempty(members["skipped"])
        @test !any(f -> occursin("replibuild_own_", String(get(f, "mangled", ""))) || occursin("replibuild_force", String(get(f, "mangled", ""))),
                   meta["functions"])
        # Each record's method once, for the records that need one.
        said = [String(m.captures[1]) for m in eachmatch(r"^RepliBuild\.CxxObjects\.members\(::Core\.Type\{(\w+)\}\) = "m, code)]
        @test allunique(said) && issubset(["Record", "Special", "Job", "Fixed", "Packed", "Bits", "Widget"], said) && !("Plain" in said) && !("Vec3" in said)
    end

    @testset "read and written from Julia" begin
        r = run_isolated(`$(joinpath(MEL_DIR, "probe_members.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in MEL_PROBES
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(MEL_PROBES)
    end

    # Two source files, each with a `struct` of one name in its own header. The header a
    # call's types need compiles, the one the members bring does too, and not both.
    @testset "a member costs no call its row" begin
        dir = mktempdir()
        write(joinpath(dir, "calls.hpp"), "#pragma once\n#include <map>\nstruct Clash { int a; };\n" *
              "struct Maker { std::map<int, int> made(int n) const; int unused; };\n")
        write(joinpath(dir, "holds.hpp"), "#pragma once\n#include <vector>\nstruct Clash { double b; char c; };\nstruct Holds { std::vector<int> v; };\n")
        write(joinpath(dir, "calls.cpp"), "#include \"calls.hpp\"\nstd::map<int, int> Maker::made(int n) const { return {{n, 2 * n}}; }\n")
        write(joinpath(dir, "holds.cpp"), "#include \"holds.hpp\"\nint held(const Holds* h) { return int(h->v.size()); }\n")
        toml = joinpath(dir, "replibuild.toml")
        text = read(toml_path, String)
        text = replace(text, "name = \"mt\"" => "name = \"clash\"", escape_string(MEL_DIR) => escape_string(dir), r"source_files = [^\n]*" =>
                       "source_files = [\"$(escape_string(joinpath(dir, "calls.cpp")))\", \"$(escape_string(joinpath(dir, "holds.cpp")))\"]")
        write(toml, text)
        redirect_stdout(devnull) do
            RepliBuild.build(toml)
        end
        own = RepliBuild._read_json(joinpath(dir, "julia", "compilation_metadata.json"))["ownership"]
        @test any(startswith("map<int, int"), keys(get(own, "containers", Dict())))
        # The member's header leaves the unit (`Compiler._settle_include_block`), and
        # the type, which needs none of it, is described all the same.
        @test any(startswith("vector<int"), keys(own["members"]["types"])) && isempty(own["members"]["skipped"])
    end
end
end # requires
