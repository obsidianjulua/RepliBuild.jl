#!/usr/bin/env julia
# test/test_scoped_names_live.jl — types that share a bare name in different
# scopes, built, wrapped and called (2026-12-10).
#
# DWARF names a type by its bare name, and the build keyed every type by it:
# `sn::Directory::Context` and `sn::Pad::Context` were one entry, the one
# definition `_canonical_definition` kept, so a by-value crossing of either was
# refused, a reference to either was typed with the kept one's layout, and of
# the two `Status` enums one's enumerators were bound nowhere. ROOT has seven
# such names in Core and RIO (`TDirectory::TContext`, `TVirtualPad::TContext`,
# an `EStatusBits` in many classes). Since `Compiler._scope_shared_names!`
# each is a type of its own under its scoped name.
#
# The fixture also has two `Cell`s of one size and member name, an `int` and a
# `float`, held by two `Row`s: only a member's type tells the Cells apart and
# only the Cell tells the Rows apart, so one Julia type passed one of them in
# the other's registers (the probe's `only_a_member_type_differs`). The bare
# names stay bound to the types the old rule gave them
# (`_shared_name_aliases`). The classes' unnamed enums give constants
# (`Compiler._collect_class_anon_enum!`), as ROOT's `TObject` does.
#
# Negative check: make `_scope_shared_names!` return at once and build again:
# the by-value cases are refused, one `Mode`'s enumerators are missing and
# `int_row` returns garbage. Make `_split_new_enum_names` return an empty set:
# `a_split_takes_no_bare_name` fails, `kCanDelete` bound nowhere (ROOT's Core
# lost it and six more that way, 2026-12-10).

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SNL_DIR = joinpath(@__DIR__, "scoped_names_test")

if requires("types that share a bare name, live", :libJLCS, :clangxx)
@testset "types that share a bare name, live" begin
    toml_path = joinpath(SNL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "sn"
    root = "$(escape_string(SNL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(SNL_DIR, "src", "sn.cpp")))"]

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
    sd = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["struct_definitions"]

    @testset "one entry per scope, none conflicted" begin
        split = ["sn::Directory::Context", "sn::Pad::Context", "__enum__sn::Directory::Status",
                 "__enum__sn::Pad::Status", "__enum__sn::Directory::Mode", "__enum__sn::Pad::Mode",
                 "sn::ints::Cell", "sn::reals::Cell", "sn::ints::Row", "sn::reals::Row"]
        for k in split
            @test (k, haskey(sd, k)) == (k, true)
            @test (k, get(get(sd, k, Dict()), "conflict", false)) == (k, false)
        end
        @test count(k -> haskey(sd, k), split) == length(split)
        for bare in ("Context", "Cell", "Row", "__enum__Status", "__enum__Mode")
            @test (bare, haskey(sd, bare)) == (bare, false)
        end
        @test sd["sn::Pad::Context"]["bare_name"] == "Context"
        # The entries the old rule kept (`_legacy_picks`): the ones 4.6 emitted
        # under the bare names.
        kept = sort!([k for k in keys(sd) if haskey(sd[k], "legacy_name")])
        @test filter(k -> !occursin("Walker", k), kept) ==
              ["__enum__sn::Directory::EStatusBits", "__enum__sn::Pad::Mode", "__enum__sn::Pad::Status",
               "sn::Pad::Context", "sn::reals::Cell", "sn::reals::Row"]
        @test count(k -> occursin("Walker", k), kept) == 1
        # Directory and Pad are one type each, and keep their names.
        @test haskey(sd, "Directory") && !haskey(sd["Directory"], "bare_name")
        # Their unnamed enums' constants, from the debug information.
        @test sort([r[1] for r in sd["Directory"]["anon_enum_constants"]]) == ["kLimit", "kMaxDepth", "kOnHeap"]
        @test Any["kBig", "Cuint", "2147483648"] in sd["Pad"]["anon_enum_constants"]
    end

    @testset "the wrapper" begin
        @test occursin("\nstruct sn_Directory_Context\n", code)
        @test occursin("\nstruct sn_Pad_Context\n", code)
        @test occursin("function sn_dir_context(d::Any)", code)
        @test !occursin("ABI Safety Trap", code)
        for line in ("const Context = sn_Pad_Context", "const Status = sn_Pad_Status",
                     "const Mode = sn_Pad_Mode", "const Cell = sn_reals_Cell", "const Row = sn_reals_Row",
                     "const kCanDelete = EObjBits(1)", "const sn_Pad_EStatusBits_kCanDelete = sn_Pad_EStatusBits(1)",
                     "const EStatusBits = sn_Directory_EStatusBits", "const Mode_kShared = sn_Pad_Mode_kShared")
            @test (line, occursin("\n" * line * "\n", code)) == (line, true)
        end
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(SNL_DIR, "probe_scoped_names.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["two_classes_two_types", "returned_by_value", "taken_by_reference", "methods_of_each",
                 "two_enums_every_enumerator", "an_enumerator_both_enums_have", "a_split_takes_no_bare_name",
                 "an_old_prefixed_name",
                 "only_a_member_type_differs",
                 "unnamed_enums_in_classes", "virtual_calls", "old_names_name_what_they_named"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end
end # requires
