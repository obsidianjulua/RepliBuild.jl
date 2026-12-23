# =============================================================================
# A Julia vector or tuple where C++ takes a list of initial values, live
# (2026-12-23)
#
# The rules of test_init_list.jl, on a library: init_list_test is built and
# wrapped, and called from Julia in a child, through the JIT and through
# thunks compiled ahead of time. Its functions write down what they received,
# so what is compared is values.
#
#   * the compiler says which types are lists of initial values, and of what: a
#     library's own `initializer_list` of a pointer and a count is not one, and
#     another that has everything one has is, its count in front;
#   * lists of plain data, by value, by `const&` and by `&&`; the wrapper's own
#     struct of a list still passes;
#   * lists of strings, of `std::shared_ptr`s and of a class with a copy
#     constructor: each element is a copy, ended once, after a call that
#     returned, after one that threw, and when a later element cannot be made;
#   * lists of lists, to any depth and ragged, and of a class nothing returns or
#     takes by value: its constructions and destructions are counted;
#   * a constructor written for `{1, 2, 3}`; overloads beside a `std::vector`, a
#     `std::array`, a pointer, text and another list;
#   * what is not made says why, and keeps what it took.
#
# Needs clang++ and libJLCS.
#
# Negative checks (2026-12-23), each a rebuild of the fixture:
#   * `LIST_PREAMBLE`'s `from` made to write the words in the other order
#     without asking the object: the child reads through a count and dies in
#     its first case (26 of 83 checks failed);
#   * `CxxArrays._end_elements!` made to end nothing: "strings",
#     "shared_pointers", "a_class_with_a_copy_constructor" and "overloads" fail.
#   * the lists inside a list not ended (`_end_elements!`, `list_end!`):
#     "a_class_only_lists_hold" and "lists_of_lists" fail;
#   * `FunctionGen.list_class_element` made to name nothing: `take_parts` takes
#     no vector, and "a_class_only_lists_hold" fails.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const ILL_DIR = joinpath(@__DIR__, "init_list_test")
const ILL_PROBES = ["plain_by_value", "plain_by_reference", "the_count_first", "the_struct_still_passes", "strings", "shared_pointers",
                    "a_class_with_a_copy_constructor", "a_class_only_lists_hold", "lists_of_lists", "a_constructor", "overloads", "a_throw", "not_made"]

# Regenerated each run: it holds absolute, machine-local paths.
function ill_toml(aot::Bool)
    path = joinpath(ILL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "il"
    root = "$(escape_string(ILL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(ILL_DIR, "src", "lists.cpp")))"]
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

function ill_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

# `f`'s value, and what it printed.
function ill_captured(f)
    out = tempname()
    value = open(io -> redirect_stdout(f, io), out, "w")
    return (value, read(out, String))
end

if requires("lists of initial values, live", :libJLCS, :clangxx)
@testset "A Julia vector or tuple where C++ takes a list of initial values, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(ILL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = ill_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    (wrapper, said) = ill_captured(() -> RepliBuild.wrap(toml_path))
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own = meta["ownership"]
    W = sizeof(Ptr)
    il(e) = endswith(e, ">") ? "initializer_list<$e >" : "initializer_list<$e>"

    @testset "the compiler says which types are lists, and of what" begin
        lists = own["lists"]
        said_of(e) = (x = lists[il(e)]["elem"]; (x["size"], x["kind"], x["plain"], x["copy"], x["ends"], x["text"], x["list"]))
        @test said_of("int") == (4, 2, true, true, false, false, false)
        @test said_of("double") == (8, 4, true, true, false, false, false)
        @test said_of("bool") == (1, 1, true, true, false, false, false)
        @test said_of("il::Color") == (4, 8, true, true, false, false, false)
        @test said_of("il::Pt") == (16, 12, true, true, false, false, false)
        @test said_of("short") == (2, 2, true, true, false, false, false)     # the library's own, the count first
        @test said_of("const il::Pt *") == (W, 5, true, true, false, false, false)
        @test said_of("il::Tag") == (16, 12, false, true, true, false, false)
        @test said_of("std::shared_ptr<il::Box>") == (2W, 12, false, true, true, false, false)
        @test said_of("std::initializer_list<int>") == (2W, 12, true, true, false, false, true)
        texts = [k for k in keys(lists) if lists[k]["elem"]["text"]]
        @test length(texts) == 2 && all(k -> occursin("basic_string<char", k), texts)
        owners = only(k for k in keys(lists) if startswith(k, "initializer_list<std::unique_ptr<"))
        @test !lists[owners]["elem"]["copy"]
        for l in values(lists)
            @test (l["version"], l["size"], l["align"]) == (RepliBuild.OwnershipUnit.LIST_VERSION, 2W, W)
            @test startswith(l["symbol"], "replibuild_own_listmake_")
        end
        # Named like one, a pointer and a count, and no list.
        @test [n["key"] for n in own["not_lists"]] == [il("long")]
        @test !haskey(lists, il("long"))
        # A list is its bytes: nothing about one is held or ended. The string
        # it holds has a row, with the function that builds one.
        @test !any(k -> startswith(k, "initializer_list<"), keys(own["types"]))
        # A class only lists hold is described apart; plain data is not, nor
        # what C++ cannot copy.
        @test sort(collect(keys(own["elements"]))) == ["Part", "Slab<unsigned int>"]
        @test all(e -> e["copy"] && e["ends"], values(own["elements"]))
        @test isempty(intersect(keys(own["types"]), keys(own["elements"])))
        @test count(t -> haskey(t, "string_symbol"), values(own["types"])) == 2
        # The functions are in the library and are not part of what it offers.
        @test !any(f -> startswith(String(get(f, "mangled", "")), "replibuild_own_"), meta["functions"])
    end

    @testset "the wrapper says what it does not make, and why" begin
        line(e) = (m = match(Regex("wrap: C\\+\\+ `\\Q" * e * "\\E[^`]*` takes no Julia vector or tuple: ([^\n]*)"), said);
                   m === nothing ? "nothing about $e" : String(m.captures[1]))
        in_place = "are built in place by C++ from each initializer, and cannot be copied; a wrapper can only copy"
        @test occursin(in_place, line("initializer_list<std::unique_ptr<"))
        @test occursin(in_place, line(il("il::Seat"))) && occursin(in_place, line(il("std::initializer_list<il::Seat>")))
        # (A list of pairs is made since containers are: test_containers_live.jl.)
        @test startswith(line("initializer_list<std::pair<"), "nothing about ")
        @test occursin("a private or protected member of a class", line("initializer_list<il::Vault::Secret>"))
        @test occursin("a 16-byte floating-point value", line(il("long double"))) || Sys.ARCH !== :x86_64
        @test occursin("1 type(s) named like a std::initializer_list take no Julia vector or tuple", said)
        # Each constant is named by a call, and each call's constant is there.
        named = Set(m.match for m in eachmatch(r"_RB_LIST_\d+(?=, )", code))
        bound = Set(m.captures[1] for m in eachmatch(r"\nconst (_RB_LIST_\d+) = ", code))
        # (A compiler that spells one two ways adds a row.) A list of lists
        # names the inner one's constant, which need not be a call's own.
        called = Set(m.captures[1] for m in eachmatch(r"list_arg\([^\n]*?, (_RB_LIST_\d+), ", code))
        @test length(called) >= 23 && named == bound && called ⊆ bound
        @test occursin("$(length(called)) C++ list type(s) of initial values (std::initializer_list) take a Julia vector or tuple", said)
    end

    @testset "called from Julia, through the JIT" begin
        ill_check_probe(run_isolated(`$(joinpath(ILL_DIR, "probe_lists.jl")) $wrapper jit`; timeout = 900), ILL_PROBES)
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(ill_toml(true))
        @test isfile(aot_wrapper)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        ill_check_probe(run_isolated(`$(joinpath(ILL_DIR, "probe_lists.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], ILL_PROBES))
    end
end
end # requires
