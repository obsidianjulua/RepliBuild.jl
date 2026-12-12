# =============================================================================
# A name several types share: told apart by scope, else never by value, live
# (2026-10-23; rewritten 2026-12-10 for scoped names)
#
# DWARF names a type by its bare name. Two fixtures give one name to distinct
# types, built from source:
#
#   * conflict_trap_test: two C++ units. Each has an `impl`, a `Mode` and a
#     `Kind` in its own namespace (alpha, beta): the scope tells them apart
#     (`Compiler._scope_shared_names!`), so each is a type of its own and every
#     function that passes one is called and must return what C++ computed.
#     Each unit also defines its own `ct_state`, `ct_level` and `ct_tone` in
#     an anonymous namespace, `(anonymous namespace)` to DWARF in both: one
#     scope, nothing tells them apart, and the build keeps one definition per
#     name, marked `conflict`. `ct_tone` is 4 bytes in both;
#     `ct_level` is 1 byte in one and 4 in the other.
#   * conflict_trap_c_test: two C files, each with its own `struct state`.
#
# The real DWARF must give every same-scope definition's size
# (`conflict_sizes`). Each function a conflicted name crosses by value,
# directly or inside a record, must be a trap with no tier row and no thunk,
# saying why; the rest keep their tiers. A child process then calls
# everything: the traps raise, and every other function returns the right value.
#
# The C half needs only the C bucket; the C++ half needs clang++ and libJLCS
# (several functions are thunks).
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const CONFLICT_TRAP_DIR = joinpath(@__DIR__, "conflict_trap_test")
const CONFLICT_TRAP_C_DIR = joinpath(@__DIR__, "conflict_trap_c_test")
const CONFLICT_TRAP_PROBE = joinpath(CONFLICT_TRAP_DIR, "probe_conflicts.jl")

# A generated function's body, from its `function` line to the next top-level `end`.
_ct_body(code, f) = (m = match(Regex("\\nfunction $f\\(.*?\\n(.*?)\\nend\\n", "s"), code);
                     m === nothing ? "" : String(m.captures[1]))

function _ct_toml(dir, name, lang, sources; extra = "")
    toml_path = joinpath(dir, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "$name"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(dir))"

    [compile]
    flags = $(lang == "cpp" ? "[\"-std=c++17\", \"-fPIC\"]" : "[\"-O0\", \"-fPIC\"]")
    source_files = [$(join(["\"$(escape_string(joinpath(dir, "src", s)))\"" for s in sources], ", "))]
    $extra

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    return toml_path
end

function _ct_live(wrapper, lang, names)
    r = run_isolated(`$CONFLICT_TRAP_PROBE $wrapper $lang`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), names) == length(names)
end

@testset "A name several types share in one scope never crosses by value: C, live" begin
    toml_path = _ct_toml(CONFLICT_TRAP_C_DIR, "conflict_trap_c", "c", ["one.c", "two.c"])
    RepliBuild.build(toml_path)
    RepliBuild.wrap(toml_path)
    jdir = joinpath(CONFLICT_TRAP_C_DIR, "julia")
    sd = RepliBuild.Compiler._read_json(joinpath(jdir, "compilation_metadata.json"))["struct_definitions"]
    wrapper = joinpath(jdir, "ConflictTrapC.jl")
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "the metadata keeps every definition's size" begin
        @test get(sd["state"], "conflict", false) == true
        @test sd["state"]["conflict_sizes"] == [8]       # one size, two layouts: still a trap
        @test !haskey(sd["pt"], "conflict")
    end

    @testset "a trap for each function that passes `state`" begin
        for f in ("st_one", "st_two")
            b = _ct_body(code, f)
            @test (f, occursin("Base.error(\"ABI Safety Trap: cannot call '$f'", b)) == (f, true)
            @test (f, occursin("ccall", b)) == (f, false)
        end
        @test occursin("distinct records in this library are named `state` (all 8 bytes)", _ct_body(code, "st_one"))
        @test occursin("ccall((:pt_sum, LIBRARY_PATH)", _ct_body(code, "pt_sum"))
    end

    @testset "every function, live" begin
        _ct_live(wrapper, "c", ["pt_sum", "st_one", "st_two"])
    end
end

if requires("conflicted names, C++", :libJLCS, :clangxx)
@testset "A name several types share: C++, live" begin
    toml_path = _ct_toml(CONFLICT_TRAP_DIR, "conflict_trap", "cpp", ["alpha.cpp", "beta.cpp"];
                         extra = "include_dirs = [\"$(escape_string(joinpath(CONFLICT_TRAP_DIR, "include")))\"]")
    RepliBuild.build(toml_path)
    RepliBuild.wrap(toml_path)
    jdir = joinpath(CONFLICT_TRAP_DIR, "julia")
    sd = RepliBuild.Compiler._read_json(joinpath(jdir, "compilation_metadata.json"))["struct_definitions"]
    wrapper = joinpath(jdir, "ConflictTrap.jl")
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "across scopes: one entry each, none conflicted" begin
        for k in ("alpha::impl", "beta::impl", "__enum__alpha::Mode", "__enum__beta::Mode",
                  "__enum__alpha::Kind", "__enum__beta::Kind", "Duo", "Holder")
            @test (k, haskey(sd, k) && !haskey(sd[k], "conflict")) == (k, true)
        end
        for k in ("impl", "__enum__Mode", "__enum__Kind")
            @test (k, haskey(sd, k)) == (k, false)
        end
        @test sd["alpha::impl"]["bare_name"] == "impl"
        @test sd["Holder"]["members"][1]["c_type"] == "alpha::impl"
        # The wrapper keeps the old names bound to what they named
        # (`_shared_name_aliases`): the old rule kept beta's `impl` and `Mode`.
        @test sort!([k for k in keys(sd) if haskey(sd[k], "legacy_name")]) ==
              ["__enum__alpha::Kind", "__enum__beta::Mode", "beta::impl"]
        for line in ("const impl = beta_impl", "const Mode = beta_Mode", "const Kind = alpha_Kind")
            @test (line, occursin("\n" * line * "\n", code)) == (line, true)
        end
        # One enum per scope: the header walk's bare `Mode` is not a third.
        @test !occursin("primitive type Mode ", code) && !occursin("\nconst Mode_", code)
    end

    @testset "in one scope: the metadata keeps every definition's size" begin
        @test sd["ct_state"]["conflict"] == true
        @test sd["ct_state"]["conflict_sizes"] == [8, 16]
        @test sd["__enum__ct_tone"]["conflict_sizes"] == [4]
        @test sd["__enum__ct_level"]["conflict_sizes"] == [1, 4]
    end

    trapped = ["ct_state_one", "ct_statebox_sum", "ct_level_a", "ct_state_two", "ct_state_score", "ct_level_b"]

    @testset "traps have no tier and no thunk; the rest keep theirs" begin
        tiers = Dict(String(m.captures[1]) => Symbol(m.captures[2])
                     for m in eachmatch(r"\n\s+:(\w+) => :(tier\d)", code))
        want = Dict("ct_duo_sum" => :tier3, "ct_mode_value" => :tier3, "ct_impl_ptr_sum" => :tier3,
                    "ct_impl_sum" => :tier3, "ct_holder_sum" => :tier3, "ct_alpha_kind" => :tier3,
                    "ct_tone_value" => :tier3, "ct_tone_twice" => :tier3,
                    "ct_duo_twice" => :tier2, "ct_beta_mode" => :tier2, "ct_vocab_score" => :tier2,
                    "ct_kind" => :tier2)
        checked = 0
        for (f, t) in sort(collect(want); by = first)
            @test (f, get(tiers, f, :missing)) == (f, t)
            checked += 1
        end
        @test checked == length(want)
        manifest = read(joinpath(jdir, "thunk_manifest.json"), String)
        for f in trapped
            @test (f, get(tiers, f, :none)) == (f, :none)
            @test (f, occursin("Base.error(\"ABI Safety Trap: cannot call '$f'", _ct_body(code, f))) == (f, true)
            @test (f, occursin(f, manifest)) == (f, false)
        end
        @test occursin("ct_duo_twice", manifest) && occursin("ct_vocab_score", manifest)
        @test occursin("which holds `ct_state` by value", _ct_body(code, "ct_statebox_sum"))
        @test occursin("distinct records in this library are named `ct_state` (8 and 16 bytes)",
                       _ct_body(code, "ct_state_one"))
        @test occursin("enums of different widths in this library are named `ct_level` (1 and 4 bytes)",
                       _ct_body(code, "ct_level_b"))
        @test occursin("share their name and their scope", _ct_body(code, "ct_state_score"))
    end

    @testset "every function, live" begin
        _ct_live(wrapper, "cpp", ["ct_duo_sum", "ct_mode_value", "ct_impl_ptr_sum", "ct_duo_twice",
                                  "ct_beta_mode", "ct_impl_sum", "ct_holder_sum", "ct_alpha_kind",
                                  "ct_vocab_score", "ct_kind", "ct_tone_value", trapped...])
    end
end
end # requires
