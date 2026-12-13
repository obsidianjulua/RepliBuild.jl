# =============================================================================
# A class template specialised on a value that is not a plain `int`, live
# (2026-12-12)
#
# The demangler writes an enumerator, a `short`, a `char` ... template argument
# as a cast: `eta::Paint<(eta::Color)1>`, `eta::Notch<(short)-16382>`. The
# forced unit's spellers refused every `(` in a class name, so such a class's
# inline constructors were "cannot be spelled in C++" and its members "cannot
# be named": Boost.Multiprecision's `number<…, (expression_template_option)0>`
# had no constructor from Julia. The cast is C++ the unit writes as printed
# (`Compiler._class_spellable`). This builds test/enum_template_arg_test, whose
# header has a class template over an enum, an enum class, a `short`, a `bool`
# and an `unsigned`, with constructors and members written in the class:
# specialisations listed in [types] records get their constructors from the
# forced unit (and, not plain data, `new` and a Managed type), those listed in
# [types] templates their members from explicit instantiation. It checks that
# each spelling the unit wrote names the source's own specialization (the
# build's compiler, `static_assert(std::is_same<…>)`, and the symbols the
# library now defines), and calls everything from a child against what C++
# gives for the same calls (expect.cpp). test_inline_constructors.jl and
# test_inline_methods.jl hold the spellings and the plans toolchain-free.
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const ETA_DIR = joinpath(@__DIR__, "enum_template_arg_test")

# The plan's class key => (the spelling the unit writes, the source's spelling,
# the constructor symbols the forced unit defines).
const ETA_RECORDS = [
    "Paint<(eta::Color)1>" => ("eta::Paint<(eta::Color)1>", "eta::Paint<eta::green>",
                               ["_ZN3eta5PaintILNS_5ColorE1EEC4Ev", "_ZN3eta5PaintILNS_5ColorE1EEC4Ei"]),
    "Gear<(eta::Mode)-3>" => ("eta::Gear<(eta::Mode)-3>", "eta::Gear<eta::Mode::slow>",
                              ["_ZN3eta4GearILNS_4ModeEn3EEC4Ev", "_ZN3eta4GearILNS_4ModeEn3EEC4Eii"]),
    "Notch<(short)-16382>" => ("eta::Notch<(short)-16382>", "eta::Notch<-16382>",
                               ["_ZN3eta5NotchILsn16382EEC4Ev", "_ZN3eta5NotchILsn16382EEC4Ei"]),
    "Flag<true>" => ("eta::Flag<true>", "eta::Flag<true>", ["_ZN3eta4FlagILb1EEC4Ev"]),
    "Count<7U>" => ("eta::Count<7u>", "eta::Count<7u>", ["_ZN3eta5CountILj7EEC4Ev"]),
    "Holder<eta::Notch<(short)-2>, (eta::Color)2>" =>
        ("eta::Holder<eta::Notch<(short)-2>, (eta::Color)2>", "eta::Holder<eta::Notch<-2>, eta::blue>",
         ["_ZN3eta6HolderINS_5NotchILsn2EEELNS_5ColorE2EEC4Ev"]),
]

if requires("class templates specialised on an enum, short, bool or unsigned value, live", :libJLCS, :clangxx)
@testset "class templates specialised on an enum, short, bool or unsigned value, live" begin
    toml_path = joinpath(ETA_DIR, "replibuild.toml")
    inc = joinpath(ETA_DIR, "include")
    # Regenerated per build: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "enum_template_arg"
    root = "$(escape_string(ETA_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(ETA_DIR, "src", "eta.cpp")))"]
    include_dirs = ["$(escape_string(inc))"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    template_headers = ["eta/eta.hpp"]
    records = [$(join(repr.(getindex.(last.(ETA_RECORDS), 2)), ", "))]
    templates = ["eta::Paint<eta::blue>", "eta::Gear<eta::Mode::fast>", "eta::Notch<-2>"]

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    RepliBuild.wrap(toml_path)
    md = RepliBuild._read_json(joinpath(ETA_DIR, "julia", "compilation_metadata.json"))
    wrapper = joinpath(ETA_DIR, "julia", "EnumTemplateArg.jl")
    code = read(wrapper, String)

    @testset "every listed specialization's constructors are forced, spelled as the demangler printed them" begin
        plan = md["inline_constructors"]
        forced = Dict(String(f["symbol"]) => f for f in plan["forced"])
        n = 0
        for (cls, (spelled, _, syms)) in ETA_RECORDS, s in syms
            f = get(forced, s, nothing)
            @test (s, f === nothing ? nothing : (f["class"], f["type"], f["emitted"])) == (s, (cls, spelled, true))
            n += 1
        end
        @test n == 9 && length(plan["forced"]) == 9
        @test isempty(plan["skipped"])
        # The library defines the very symbols the DWARF declared: the
        # specialization the spelling named is the one the library has.
        mangled = Set(String(f["mangled"]) for f in md["functions"])
        for (_, (_, _, syms)) in ETA_RECORDS, s in syms
            c2 = replace(s, "C4E" => "C2E")
            @test (c2, c2 in mangled) == (c2, true)
        end
    end

    @testset "each spelling names the source's own specialization, by the build's compiler" begin
        cfg = RepliBuild.ConfigurationManager.load_config(toml_path)
        mktempdir() do dir
            lines = ["#include \"eta/eta.hpp\"", "#include <type_traits>"]
            for (_, (spelled, source, _)) in ETA_RECORDS
                push!(lines, "static_assert(std::is_same<$spelled, $source>::value, \"$spelled\");")
            end
            # ...and never another one: a cast keeps the value and its type.
            push!(lines, "static_assert(!std::is_same<eta::Paint<(eta::Color)1>, eta::Paint<eta::blue>>::value, \"\");")
            push!(lines, "static_assert(!std::is_same<eta::Notch<(short)-16382>, eta::Notch<-2>>::value, \"\");")
            (ok, err) = RepliBuild.Compiler._unit_probe(cfg, joinpath(dir, "same.cpp"), join(lines, "\n") * "\n")
            @test (ok, err) == (true, "")
        end
    end

    @testset "members: the template rule for a records specialization, instantiated for a templates one" begin
        mplan = md["inline_methods"]
        @test isempty(mplan["forced"])
        reasons = unique(String(s["reason"]) for s in mplan["skipped"])
        @test reasons == [RepliBuild.Compiler._TEMPLATE_MEMBER_SKIP]
        # A constructor is no member that "cannot be named": the constructor plan's.
        @test !any(s -> occursin(r"C4E", String(s["symbol"])), mplan["skipped"])
        mangled = Set(String(f["mangled"]) for f in md["functions"])
        for s in ("_ZNK3eta5PaintILNS_5ColorE2EE3getEv", "_ZNK3eta5PaintILNS_5ColorE2EE4plusEi",
                  "_ZNK3eta4GearILNS_4ModeE2EE3getEv", "_ZNK3eta5NotchILsn2EE3getEv")
            @test (s, s in mangled) == (s, true)
        end
    end

    @testset "not plain data: made with new, deleted by the build's del<T>" begin
        heap = md["heap_constructors"]
        # The specializations [types] templates lists are declared, by the
        # DWARF, in the templates unit alone; they take `template_headers`
        # (`Compiler._record_unit_headers`) and get their `new` rows too:
        # `Gear<fast>` beside `Gear<(Mode)-3>`, and `Notch<-2>` and
        # `Paint<blue>` among the plain ones.
        @test sort(unique([String(h["class"]) for h in heap["bound"]])) == ["Gear<(eta::Mode)-3>", "Gear<(eta::Mode)2>"]
        @test sort([length(h["parameters"]) for h in heap["bound"]]) == [0, 0, 1, 1, 2, 2]   # (5) is the header's default
        @test haskey(heap["deleters"], "Gear<(eta::Mode)-3>")
        @test haskey(heap["deleters"], "Gear<(eta::Mode)2>")
        @test sort(collect(String, heap["plain"])) ==
              sort(["Count<7U>", "Flag<true>", "Holder<eta::Notch<(short)-2>, (eta::Color)2>",
                    "Notch<(short)-16382>", "Notch<(short)-2>", "Paint<(eta::Color)1>", "Paint<(eta::Color)2>"])
        @test occursin("\nmutable struct ManagedGear_eta_Mode_minus_3\n", code)
    end

    @testset "the wrapper binds them" begin
        for f in ("eta_Paint_eta_Color1_Paint(this::Any)", "eta_Paint_eta_Color1_Paint(this::Any, k::Integer)",
                  "eta_Notch_shortminus16382_Notch(this::Any, k::Integer)", "eta_Flag_true_Flag(this::Any)",
                  "eta_Count_7u_Count(this::Any)", "eta_Holder_eta_Notch_shortminus2_eta_Color2_Holder(this::Any)",
                  "eta_Gear_eta_Modeminus3_Gear(this::Any, k::Integer, scale::Integer)",
                  "eta_Paint_eta_Color2_plus(this::Any, d::Integer)", "eta_Gear_eta_Mode2_get(this::Any)")
            @test (f, occursin("\nfunction $f\n", code)) == (f, true)
        end
    end

    @testset "called from a child: what C++ gives" begin
        expected = mktempdir() do dir
            exe = joinpath(dir, "expect")
            run(`clang++ -std=c++17 -I$inc $(joinpath(ETA_DIR, "expect.cpp")) -o $exe`)
            read(`$exe`, String)
        end
        exp_path = tempname()
        write(exp_path, expected)
        cases = [String(first(split(l))) for l in split(expected, '\n') if !isempty(strip(l))]
        @test length(cases) == 14
        r = run_isolated(`$(joinpath(ETA_DIR, "probe_eta.jl")) $wrapper $exp_path`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
        rm(exp_path; force = true)
    end
end
end # requires
