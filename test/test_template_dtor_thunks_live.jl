#!/usr/bin/env julia
# test/test_template_dtor_thunks_live.jl — a library class template listed in
# [types] templates, built, wrapped and called through the JIT and through
# the thunks library wrap compiles (2026-12-11).
#
# `tb::Box<int>` (test/template_dtor_test) is returned by value, so its
# destructor is a function the wrapper binds, and its `count()` and `size()`
# are named like members the STL table knows. The STL table took the entry
# for a container, the STL pass thunked those members a second time beside
# the function-thunk pass, and MLIR refused the module ("redefinition of
# symbol named '_ZN2tb3BoxIiED1Ev'"): no thunk of the library worked, through
# the JIT or ahead of time. concurrencpp, spdlog and yaml-cpp all hit it.
# `std::vector<int>` is listed beside it and keeps its table and factory.
#
# Negative check: with `_is_stl_table_entry(t) || continue` dropped from
# `_stl_methods_from_nm` AND the `declared` skip dropped from
# `generate_stl_thunks`, the wrap's AOT stage fails, the JIT probe's calls
# raise "JIT not initialized" and the metadata testset fails. With only the
# first dropped, the metadata testset fails and the calls still work (the
# second part alone keeps the module whole); with only the second dropped,
# the stale-metadata testset fails.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const TDL_DIR = joinpath(@__DIR__, "template_dtor_test")
const TDL_DTOR = "_ZN2tb3BoxIiED1Ev"

function tdl_write_toml(aot::Bool)
    toml_path = joinpath(TDL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "tdt"
    root = "$(escape_string(TDL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O1"]
    source_files = ["$(escape_string(joinpath(TDL_DIR, "src", "box.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(TDL_DIR, "src")))"]
    aot_thunks = $aot

    [link]
    enable_lto = false
    optimization_level = "1"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true
    template_headers = ["box.hpp"]
    templates = ["tb::Box<int>", "std::vector<int>"]

    [cache]
    enabled = false
    """)
    return toml_path
end

tdl_mlir_files(dir) = isdir(dir) ? [joinpath(dir, f) for f in readdir(dir) if endswith(f, ".mlir")] : String[]

if requires("a [types] templates class's members, live", :libJLCS, :clangxx)
@testset "a [types] templates class's members, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        rm(joinpath(TDL_DIR, d); recursive = true, force = true)
    end

    for (mode, aot) in (("jit", false), ("aot", true))
        @testset "$mode" begin
            toml_path = tdl_write_toml(aot)
            lib = RepliBuild.build(toml_path)
            mlir_dir = joinpath(RepliBuild.MLIRNative.debug_dir_for(lib), "mlir")
            rm(mlir_dir; recursive = true, force = true)   # named by content: start empty
            wrapper = RepliBuild.wrap(toml_path)
            @test isfile(wrapper)
            thunks = replace(lib, r"\.(so|dll)$" => s"_thunks.\1")
            @test isfile(thunks) == aot

            meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
            @testset "only the container has an STL table" begin
                @test sort!(collect(keys(meta["stl_methods"]))) == ["std::vector<int>"]
                @test TDL_DTOR in Set(String(f["mangled"]) for f in meta["functions"])
            end

            @testset "called from Julia" begin
                r = run_isolated(`$(joinpath(TDL_DIR, "probe_template_dtor.jl")) $wrapper`; timeout = 900)
                v = probe_verdicts(r.output)
                (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
                @test get(v, "thunks_from", "no PROBE line") == "PASS $mode"
                cases = ["returned_by_value", "members_named_like_container_methods", "destructor",
                         "container_beside_it"]
                for c in cases
                    @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
                end
                @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases) + 1
            end

            @testset "the module it ran defines each symbol once" begin
                files = tdl_mlir_files(mlir_dir)
                @test length(files) == 1
                for f in files
                    ir = read(f, String)
                    @test RepliBuild.JLCSIRGenerator.duplicate_symbols(ir) == String[]
                    @test occursin("func.func @$(TDL_DTOR)_thunk(", ir)
                end
            end

            if mode == "jit"
                @testset "metadata from before the fix still gives one module" begin
                    # The table a build before the fix wrote: the class
                    # template's destructor and `count()` as container methods.
                    stale = deepcopy(meta)
                    rows = [Dict{String,Any}("mangled" => String(f["mangled"]), "is_const" => false,
                                             "method" => m)
                            for (m, name) in (("destructor", "~Box"), ("count", "count"), ("size", "size"))
                            for f in meta["functions"]
                            if get(f, "class", "") == "tb::Box<int>" && f["name"] == name &&
                               !occursin("D2E", String(f["mangled"]))]
                    @test length(rows) == 3
                    stale["stl_methods"]["tb::Box<int>"] = rows
                    manifest = Set{String}(RepliBuild._read_json(
                        joinpath(dirname(wrapper), "thunk_manifest.json"))["function_thunks"])
                    @test TDL_DTOR in manifest
                    ir = RepliBuild.JLCSIRGenerator.generate_jlcs_ir(
                        RepliBuild.DWARFParser.parse_vtables(lib), stale; needed_symbols = manifest)
                    @test RepliBuild.JLCSIRGenerator.duplicate_symbols(ir) == String[]
                    ctx = RepliBuild.MLIRNative.create_context()
                    try
                        mod = RepliBuild.MLIRNative.parse_module(ctx, ir; source_name = "stale.mlir")
                        @test mod != C_NULL
                    finally
                        RepliBuild.MLIRNative.destroy_context(ctx)
                    end
                end
            end
        end
    end
end
end # requires
