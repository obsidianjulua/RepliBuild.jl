# =============================================================================
# Standard records that hold an empty record, by value, live (2026-12-25)
#
# The rules of test_variant_layout.jl, on a library: variant_value_test is built
# and wrapped, and called from Julia in a child, through the JIT and through
# thunks compiled ahead of time.
#
#   * every alternative of eight variants, returned and taken: in two general
#     registers, in one of each kind, in one, in memory;
#   * beside other arguments, where one register is left and two are wanted;
#   * inside the library's own records, in an optional, from a member function;
#   * a span of exactly three elements, chrono's durations, a pair with a
#     monostate, and std::expected where the standard library has it;
#   * the registers the build states for each are the ones in the `define` line
#     this compiler writes;
#   * a variant that is not plain data has no layout here and crosses by its
#     address, in C++17, where an older libstdc++ describes it another way
#     (src/owned.cpp, a project of its own).
#
# Needs clang++ and libJLCS.
#
# Negative check (2026-12-25): on the tree before the change, 13 of the 14 checks on
# the layouts, the comparison with the compiler and every probe but
# "refused_values" fail, through the JIT and compiled ahead of time.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VVL_DIR = joinpath(@__DIR__, "variant_value_test")
const VVL_SRC = joinpath(VVL_DIR, "src", "variants.cpp")
const VVL_FLAGS = ["-std=c++23", "-fPIC", "-fstandalone-debug"]
const VVL_PROBES = ["every_alternative", "the_object_itself", "from_a_compiled_function", "beside_other_arguments",
                    "in_a_record", "a_member_function", "refused_values", "a_view_of_three", "other_records"]

# Regenerated each run: it holds absolute, machine-local paths.
function vvl_toml(aot::Bool; name = "vv", root = VVL_DIR, src = VVL_SRC, flags = VVL_FLAGS, include = joinpath(VVL_DIR, "include"))
    path = joinpath(root, "replibuild.toml")
    write(path, """
    [project]
    name = "$name"
    root = "$(escape_string(root))"

    [compile]
    flags = $(repr(flags))
    source_files = ["$(escape_string(src))"]
    include_dirs = ["$(escape_string(include))"]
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

# The SysV class of each eightbyte of a type as clang spells it in a signature.
function vvl_classes(t::AbstractString)
    parts = strip.(split(strip(t, ['{', '}', ' ']), ','))
    return [occursin(r"^(?:i\d+|ptr)$", x) ? :int : :sse for x in parts]
end

# Of each `make_`/`take_` function in the IR, how its record crosses: `:memory`,
# or the class of each register.
function vvl_from_ir(ir::AbstractString)
    out = Dict{String,Any}()
    for l in split(ir, '\n')
        m = match(r"^define (.*?) ?@_ZN2vv\d+((make|take)_[a-z]+)E?[^(]*\((.*)\)", l)
        m === nothing && continue
        (ret, name, how, args) = m.captures
        words(s) = replace(s, r"\b(?:dso_local|noundef|signext|zeroext)\b ?" => "", r" %\d+" => "")
        out[name] = how == "make" ? (occursin("sret(", args) ? :memory : vvl_classes(words(ret))) :
                    occursin("byval(", args) ? :memory : vvl_classes(words(args))
    end
    return out
end

function vvl_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("standard records that hold an empty record, live", :libJLCS, :clangxx)
@testset "A standard record that holds an empty record, by value, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(VVL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = vvl_toml(false)
    wrapper = redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
        RepliBuild.wrap(toml_path)
    end
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    sd = meta["struct_definitions"]

    @testset "each has a layout, and nothing is refused" begin
        for k in ("variant<int, double>", "variant<float, double>", "variant<int, float, char>", "variant<bool, char>",
                  "variant<vv::Point, int>", "variant<vv::Dot, int>", "variant<std::monostate, int>", "variant<vv::Mode, long>",
                  "optional<std::variant<int, double> >", "span<const int, 3UL>", "span<double, 2UL>", "pair<int, std::monostate>")
            @test (k, get(get(sd, k, Dict()), "toolchain", false)) == (k, true)
        end
        @test !any(f -> haskey(f, "layout_stopped"), values(meta["record_abi"]))
        @test !occursin("ABI Safety Trap", code)
    end

    @testset "the registers stated are the compiler's" begin
        ir = read(`clang++ $VVL_FLAGS -O0 -S -emit-llvm -I$(joinpath(VVL_DIR, "include")) $VVL_SRC -o -`, String)
        stated = Dict{String,Any}()
        for f in meta["functions"]
            m = match(r"^_ZN2vv\d+((make|take)_[a-z]+)E?", String(f["mangled"]))
            m === nothing && continue
            t = m.captures[2] == "make" ? f["return_type"]["c_type"] : f["parameters"][1]["c_type"]
            k = RepliBuild.JLCSIRGenerator.FunctionGen._sysv_record_of(String(t), sd)
            k === nothing && continue
            v = RepliBuild.JLCSIRGenerator.FunctionGen.sysv_record_abi(k, sd)
            stated[m.captures[1]] = v.kind === :regs ? v.classes : v.kind
        end
        @test length(stated) >= 21
        compiler = vvl_from_ir(ir)
        @test stated == Dict(k => compiler[k] for k in keys(stated))
        @test stated["take_id"] == [:int, :int] && stated["take_fd"] == [:sse, :int] && stated["take_pi"] == :memory
    end

    @testset "called from Julia, thunks compiled at load" begin
        vvl_check_probe(run_isolated(`$(joinpath(VVL_DIR, "probe_variants.jl")) $wrapper jit`; timeout = 900), VVL_PROBES)
    end

    @testset "called from Julia, thunks compiled ahead of time" begin
        wrapper = redirect_stdout(devnull) do
            RepliBuild.wrap(vvl_toml(true))
        end
        vvl_check_probe(run_isolated(`$(joinpath(VVL_DIR, "probe_variants.jl")) $wrapper aot`; timeout = 900),
                        ["aot_thunks_resolved"; VVL_PROBES])
    end

    @testset "one that is not plain data has no layout, and crosses by its address" begin
        dir = mktempdir()
        src = cp(joinpath(VVL_DIR, "src", "owned.cpp"), joinpath(dir, "owned.cpp"))
        toml_path = vvl_toml(false; name = "vo", root = dir, src, flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"])
        wrapper = redirect_stdout(devnull) do
            RepliBuild.build(toml_path)
            RepliBuild.wrap(toml_path)
        end
        meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
        (sd, abi) = (meta["struct_definitions"], meta["record_abi"])
        num, own = "variant<int, double>", "variant<int, vo::Owner>"
        for (k, laid_out, pass) in ((num, true, "value"), ("optional<std::$num >", true, "value"), ("pair<int, std::$num >", true, "value"),
                                    (own, false, "reference"), ("optional<std::$own >", false, "reference"),
                                    ("pair<int, std::$own >", false, "reference"), ("pair<std::$num, vo::Owner>", false, "reference"))
            @test (k, haskey(sd, k), abi[k]["pass"]) == (k, laid_out, pass)
        end
        # The wrapper has a struct with bytes for the one and a name for the other.
        T(k) = RepliBuild.Wrapper._sanitize_cpp_type_name(k)
        code = read(wrapper, String)
        @test occursin(Regex("\\nstruct $(T(num))\\n\\s+\\w+::"), code)
        @test !occursin(Regex("\\nstruct $(T(own))\\n"), code) && !occursin("STRUCT_SIZES[:$(T(own))]", code)
        vvl_check_probe(run_isolated(`$(joinpath(VVL_DIR, "probe_owned.jl")) $wrapper`; timeout = 900),
                        ["not_plain_data", "held_by_its_bytes", "plain_data_beside_it"])
    end
end
end # requires
