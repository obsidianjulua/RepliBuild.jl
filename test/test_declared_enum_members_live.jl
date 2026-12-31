# =============================================================================
# Records holding an enum the library only declares, by value, live
# (2026-12-12)
#
# Abseil's `FormatConversionSpecImpl` holds an `enum class FormatConversionChar
# : uint8_t` whose definition no source of the library includes: clang writes
# a declaration with DW_AT_byte_size and no enumerator. Such an enum had no
# entry in the metadata, the member's type was a name that is neither a scalar
# nor a record, and 45 functions taking the record by value were ABI Safety
# Traps. The build now spells such a member as the integer of the enum's size
# (`Compiler._declared_enum_member!`, `declared_enum` on the member), so the
# layout, the classifier, the thunk's body and the Julia struct read an
# integer. Build-side: a package gets it on a rebuild.
#
# declared_enum_test's records cross by value both ways, through thunks: a
# byte enum beside an int (INTEGER), an 8-byte enum beside a double (INTEGER,
# SSE), an array of a 2-byte enum beside a float (INTEGER, SSE); the probe
# checks every value against what the C++ callee computed. Needs clang++ and
# libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const DECLARED_ENUM_DIR = joinpath(@__DIR__, "declared_enum_test")

if requires("Records holding an enum only declared, by value, live", :libJLCS, :clangxx)
@testset "Records holding an enum only declared, by value, live" begin
    toml_path = joinpath(DECLARED_ENUM_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "declared_enum"
    root = "$(escape_string(DECLARED_ENUM_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(DECLARED_ENUM_DIR, "src", "spec.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(DECLARED_ENUM_DIR, "src")))"]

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

    # The DWARF has only declarations of the three enums (no entry), and each
    # member holding one is spelled as an integer of the enum's size, with the
    # enum's name beside it.
    md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    sd = md["struct_definitions"]
    for e in ("Conv", "Wide", "Small")
        @test (e, haskey(sd, "__enum__" * e)) == (e, false)
    end
    member(rec, name) = only(m for m in sd[rec]["members"] if m["name"] == name)
    for (rec, name, enum, c_type, size) in (("Spec", "conv", "Conv", "unsigned char", 1),
                                            ("WideSpec", "w", "Wide", "unsigned long long", 8),
                                            ("Packs", "s", "Small", "unsigned short[3]", 6))
        m = member(rec, name)
        @test (rec, get(m, "declared_enum", nothing), m["c_type"], m["size"]) == (rec, enum, c_type, size)
    end
    code = read(wrapper, String)
    @test !occursin("ABI Safety Trap", code)
    @test !occursin(r"struct (Conv|Wide|Small) (end|<:)", code)
    fns = ["de_width_of", "de_conv_of", "de_make_spec", "de_bump_spec", "de_wide_of", "de_scale_of",
           "de_make_wide", "de_packs_sum", "de_make_packs"]
    for f in fns
        body = match(Regex("function $f\\(.*?\\nend", "s"), code)
        @test (f, body !== nothing && occursin("JITManager.invoke(", body.match)) == (f, true)
    end

    r = run_isolated(`$(joinpath(DECLARED_ENUM_DIR, "probe.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    names = ["fields_are_integers", "spec_return", "spec_by_value", "wide_return", "wide_by_value",
             "packs_return", "packs_by_value"]
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), names) == length(names)
end
end # requires
