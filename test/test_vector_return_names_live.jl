# =============================================================================
# Function templates returning a vector type: name and class, live (2026-12-12)
#
# Itanium mangles a function template's return type and the demangler prints
# it first; a GCC/clang vector type prints with a paren group
# (`double __vector(2) vx::splat<double __vector(2)>(double)`), and the build
# cut the name at that paren. Every such function was name `__vector` with no
# class, one Julia function `_vector`, and the dedup kept one per signature
# (Hub eigen: 228 rows, 29 methods). `_param_list_paren` steps over the token
# now (`Compiler._vector_token_end`); test_local_entity_names.jl holds the
# spellings. This builds test/vector_return_test, wraps it, and calls each
# function from a child. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const VECTOR_RETURN_DIR = joinpath(@__DIR__, "vector_return_test")

if requires("function templates returning a vector type, live", :libJLCS, :clangxx)
@testset "Function templates returning a vector type, live" begin
    toml_path = joinpath(VECTOR_RETURN_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "vecret"
    root = "$(escape_string(VECTOR_RETURN_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(VECTOR_RETURN_DIR, "src", "vr.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(VECTOR_RETURN_DIR, "include")))"]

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
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    fns = Dict{String,Any}(String(f["mangled"]) => f for f in md["functions"])

    @testset "each row has the function's own name and class" begin
        want = (("_ZN2vx5splatIDv2_dEET_d", "splat<double __vector(2)>"),
                ("_ZN2vx5twiceIDv2_dEET_RKS2_", "twice<double __vector(2)>"),
                ("_ZN2vx2atIDv2_dEEPT_S3_i", "at<double __vector(2)>"),
                ("_ZN2vx2atIDv4_fEEPT_S3_i", "at<float __vector(4)>"),
                ("_ZN2vx4pickIDv2_dEERT_S3_S3_i", "pick<double __vector(2)>"),
                ("_ZN2vx5firstERKDv2_d", "first"))
        checked = 0
        for (sym, name) in want
            f = get(fns, sym, nothing)
            @test (sym, f === nothing ? nothing : (f["class"], f["name"])) == (sym, ("vx", name))
            checked += 1
        end
        @test checked == length(want)
        @test !any(f -> f["name"] == "__vector", md["functions"])
    end

    @testset "the wrapper has one Julia function per C++ function" begin
        for name in ("vx_splat_double_vector_2", "vx_twice_double_vector_2", "vx_at_double_vector_2",
                     "vx_at_float_vector_4", "vx_pick_double_vector_2", "vx_first")
            @test (name, count(Regex("^function $name\\(", "m"), code)) == (name, 1)
        end
        @test !occursin(r"^function _vector\("m, code)
    end

    @testset "from a child: each called under its own name" begin
        r = run_isolated(`$(joinpath(VECTOR_RETURN_DIR, "probe_vector_return.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["pointer_return_v2d", "pointer_return_v4f", "reference_return_v2d",
                 "by_value_returns_are_refused_by_name"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end
end
end # requires
