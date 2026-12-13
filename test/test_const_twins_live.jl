#!/usr/bin/env julia
# test/test_const_twins_live.jl — a member function with a form for a const
# object and a form for one that is not, built, wrapped and called
# (2026-12-07).
#
# Both forms are one Julia signature. The wrapper kept the const one, so
# `t.at(5)` from Julia never added row 5, and a write through what it returned
# went into the one cell every const lookup of a missing key shares (the Hub's
# jsoncpp: `root["key"]` never added a member). C++ calls the form that is not
# const on an object that is not const, which is what a Julia caller holds, and
# `_const_shadowed` now leaves the const form out beside it, except where the
# const form is the one that gives Julia a value.
#
# The fixture's `tw::Table` has each kind of pair; the probe calls them from
# compiled functions in a child.
#
# Three more shapes (2026-12-12), whose symbols are not one `K` apart: a pair
# of member function templates (`slot<int>`, `value<int>`, instantiated by
# `[types] instantiate`; yaml-cpp's `Node::operator[]<Key>`), a string by value
# beside by `const&` (`named`; nlohmann/json's `operator[](key_type)`), and two
# different records returned (`begin`: an iterator beside a const iterator).
# Beside them the pair that keeps its const form: `bool flag(int) const`
# beside `Bit flag(int)`, a scalar beside a proxy record (Julia gets the Bool).
#
# Negative check: make `Wrapper._const_shadowed` return an empty set, wrap the
# fixture again and run the probe: `a_missing_key_is_added`,
# `a_write_goes_to_the_row`, `operator_index` and `a_default_argument` fail,
# and the three testsets on the text below fail with them. Keying the twin on
# the symbol with its `K` dropped again fails `a_member_function_template`,
# `a_parameter_by_value_beside_by_const_ref`, `two_records_returned` and
# "the pairs a symbol did not pair".

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CTL_DIR = joinpath(@__DIR__, "const_twin_test")

if requires("const and non-const member pairs, live", :libJLCS, :clangxx)
@testset "const and non-const member pairs, live" begin
    toml_path = joinpath(CTL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "tw"
    root = "$(escape_string(CTL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(CTL_DIR, "src", "table.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(CTL_DIR, "src")))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    shim_headers = ["table.hpp"]

    [types]
    strictness = "warn"
    allow_unknown_structs = true
    instantiate = [
        "tw::Table::slot<int>(const int&)",
        "tw::Table::slot<int>(const int&) const",
        "tw::Table::value<int>(const int&)",
        "tw::Table::value<int>(const int&) const",
    ]

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    symbols = Set{String}(String(f["mangled"]) for f in meta["functions"])
    # The thunks a function of the wrapper calls, by the C++ symbol each is for.
    called(name) = begin
        m = match(Regex("^function " * name * "\\([^\\n]*\\n(.*?)^end", "ms"), code)
        m === nothing ? String[] :
            String[String(t.captures[1]) for t in eachmatch(r"_mlir_ciface_(\w+?)_thunk", m.captures[1])]
    end
    bodies(name) = length(collect(eachmatch(Regex("^function " * name * "\\(", "m"), code)))

    @testset "the library has both forms of each pair" begin
        for stem in ("2atEi", "ixEi", "5firstEv", "4growEil", "4peekEi", "4keysEv", "5beginEv", "4flagEi")
            @test (stem, "_ZN2tw5Table" * stem in symbols, "_ZNK2tw5Table" * stem in symbols) == (stem, true, true)
        end
        # ...and the pairs whose symbols are not one `K` apart: a template's
        # return type, a parameter by value beside by const&.
        for (plain, constant) in (("_ZN2tw5Table4slotIiEENS_4SlotERKT_", "_ZNK2tw5Table4slotIiEEKNS_4SlotERKT_"),
                                  ("_ZN2tw5Table5valueIiEERlRKT_", "_ZNK2tw5Table5valueIiEERKlRKT_"))
            @test (plain, plain in symbols, constant in symbols) == (plain, true, true)
        end
        named = [s for s in symbols if occursin("5Table5named", s)]
        @test length(named) == 2
        @test count(s -> startswith(s, "_ZNK"), named) == 1
    end

    @testset "the pairs a symbol did not pair" begin
        named = [s for s in symbols if occursin("5Table5named", s)]
        @test called("tw_Table_slot_int") == ["_ZN2tw5Table4slotIiEENS_4SlotERKT_"]
        @test called("tw_Table_value_int") == ["_ZN2tw5Table5valueIiEERlRKT_"]
        @test called("tw_Table_begin") == ["_ZN2tw5Table5beginEv"]
        @test only(unique(called("tw_Table_named"))) == only(filter(s -> !startswith(s, "_ZNK"), named))
        for s in ("_ZNK2tw5Table4slotIiEEKNS_4SlotERKT_", "_ZNK2tw5Table5valueIiEERKlRKT_", "_ZNK2tw5Table5beginEv",
                  only(filter(s -> startswith(s, "_ZNK"), named)))
            @test (s, occursin(s * "_thunk", code)) == (s, false)
        end
    end

    @testset "the form that is not const is the one called" begin
        @test called("tw_Table_at") == ["_ZN2tw5Table2atEi"]
        @test called("tw_Table_operatorindex") == ["_ZN2tw5TableixEi"]
        @test called("tw_Table_operator") == ["_ZN2tw5TableixEi"]
        @test called("tw_Table_first") == ["_ZN2tw5Table5firstEv"]
        @test "_ZN2tw5Table4growEil" in called("tw_Table_grow") || bodies("tw_Table_grow") == 2
        # ...and its const twin is in no body at all.
        for stem in ("2atEi", "ixEi", "5firstEv", "4growEil")
            @test (stem, occursin("_ZNK2tw5Table" * stem * "_thunk", code)) == (stem, false)
        end
        # The short call of `grow` is the entry point that takes a table that is not const.
        short = [String(m.captures[1]) for m in eachmatch(r"_mlir_ciface_(_ZN18replibuild_default\w+?)_thunk", code)]
        @test length(unique(short)) == 1
        @test occursin("EPN2tw5TableEi", only(unique(short)))
    end

    @testset "the const form stays where it gives the value" begin
        @test called("tw_Table_peek") == ["_ZNK2tw5Table4peekEi"]
        @test called("tw_Table_keys") == ["_ZNK2tw5Table4keysEv"]
        @test called("tw_Table_count") == ["_ZNK2tw5Table5countEv"]
        # a scalar beside a proxy record: the scalar
        @test called("tw_Table_flag") == ["_ZNK2tw5Table4flagEi"]
        @test occursin(r"^function tw_Table_flag\(this::Any, key::\w+\)::Bool$"m, code) ||
              occursin("_ZNK2tw5Table4flagEi_thunk\", Bool", code)
        @test occursin(r"^function tw_Table_keys\(this::Any\)::Vector\{Int32\}$"m, code)
        title = [m.match for m in eachmatch(r"^function tw_Table_title\w*\(this::Any\)::String$"m, code)]
        @test length(title) == 1
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(CTL_DIR, "probe_twins.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["a_missing_key_is_added", "a_write_goes_to_the_row", "operator_index", "a_default_argument",
                 "a_pair_that_differs_only_in_const", "the_const_form_still_gives_a_value",
                 "a_member_function_template", "a_parameter_by_value_beside_by_const_ref",
                 "two_records_returned", "a_scalar_beside_a_proxy", "many_calls_with_collections"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
