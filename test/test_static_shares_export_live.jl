# =============================================================================
# An exported function and a `static` one of its name in another file, live
#
# A C function's DWARF entry has no linkage name, so `double half(double)`
# (exported, a.c) and `static int half(int)` (b.c) were one entry of the
# parser's table, and the file linked last decided which signature the
# exported symbol was called with: `half(3)` returned garbage with no error
# (found wrapping capstone, 2026-12-30).
#
# test/static_name_test (C) exports one name from the first of three files,
# one from the middle and one from the last, each with a static of another
# type in the other files, so both orders and two different statics are in one
# library; it is built with its files in both orders. test/static_name_cpp_test
# is a C++ library with the same pair in two `.c` files, and the C++ forms: a
# static, one in an anonymous namespace, one with C linkage and a member of a
# type local to a function, beside exports of the same name. The pieces: test_static_shares_export.jl.
# =============================================================================

using Test
using Libdl
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const STATIC_NAME_DIR = joinpath(@__DIR__, "static_name_test")
const STATIC_NAME_CPP_DIR = joinpath(@__DIR__, "static_name_cpp_test")

function _static_name_build(dir, name, lang, sources)
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(dir, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(dir, "replibuild.toml")
    files = join(("\"$(escape_string(joinpath(dir, s)))\"" for s in sources), ", ")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "$name"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-O1", "-fPIC"]
    source_files = [$files]

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
        RepliBuild.wrap(toml_path)
    end
    jdir = joinpath(dir, "julia")
    meta = RepliBuild._read_json(joinpath(jdir, "compilation_metadata.json"))
    return (jdir, Dict(String(f["mangled"]) => f for f in meta["functions"]))
end

_static_name_signature(f) = (String(f["return_type"]["c_type"]), String[p["c_type"] for p in f["parameters"]])

function _static_name_live(wrapper, kind, names)
    r = run_isolated(`$(joinpath(STATIC_NAME_DIR, "probe_static_names.jl")) $wrapper $kind`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
end

const _STATIC_NAME_C = Dict(
    "sn_first" => ("double", ["double", "int", "double"]),
    "sn_middle" => ("double", ["double"]),
    "sn_last" => ("double", ["double", "double"]),
    "sn_store" => ("void", ["double*", "double"]),
    "sn_count" => ("int", ["int", "int"]),
    "sn_use_first" => ("long", ["const char*", "long"]),
    "sn_use_second" => ("int", ["int"]),
    "sn_use_third" => ("long", ["const char*", "float"]))

@testset "A static of an exported C function's name, files $(join(order, ", "))" for order in
        (["first.c", "second.c", "third.c"], ["third.c", "second.c", "first.c"])
    logs = Test.TestLogger(min_level = Base.CoreLogging.Warn)
    (jdir, fns) = Base.CoreLogging.with_logger(logs) do
        _static_name_build(STATIC_NAME_DIR, "staticname", "c", order)
    end
    # The arity check compared one function's parameters with another's count.
    @test !any(r -> occursin("dropped parameters", string(r.message)), logs.logs)
    @test sort(collect(keys(fns))) == sort(collect(keys(_STATIC_NAME_C)))
    for (f, sig) in sort(collect(_STATIC_NAME_C))
        @test (f, _static_name_signature(fns[f])) == (f, sig)
    end
    # The other reader of the same DWARF gives the same table.
    if RepliBuild.LibDW.available()
        lib = joinpath(jdir, "libstaticname." * Libdl.dlext)
        tables = [withenv(() -> RepliBuild.Compiler.extract_dwarf_return_types(lib)[1], "REPLIBUILD_DWARF" => r)
                  for r in ("readelf", "libdw")]
        @test tables[1] == tables[2]
        @test sort(collect(keys(tables[2]))) == sort(collect(keys(_STATIC_NAME_C)))
    end
    _static_name_live(joinpath(jdir, "Staticname.jl"), "c",
                      ["exported_first", "exported_middle", "exported_last", "exported_returns_nothing",
                       "static_returns_nothing", "callers_of_the_statics"])
end

if requires("a static of an exported function's name, C++", :libJLCS, :clangxx)
@testset "A file-local function of an exported C++ function's name" begin
    (jdir, fns) = _static_name_build(STATIC_NAME_CPP_DIR, "staticnamex", "cpp",
                                     ["api.cpp", "other.cpp", "scale.c", "tail.c"])
    for (f, sig) in ("sx_scale" => ("double", ["double", "int", "double"]),
                     "sx_linked" => ("double", ["double"]),
                     "sx_member" => ("double", ["double"]),
                     "_Z7sx_halfd" => ("double", ["double"]),
                     "_Z10sx_quarterd" => ("double", ["double"]))
        @test (f, _static_name_signature(fns[f])) == (f, sig)
    end
    @test !any(f -> startswith(f, "_ZL") || occursin("_GLOBAL__N_1", f), keys(fns))
    _static_name_live(joinpath(jdir, "Staticnamex.jl"), "cpp",
                      ["c_file_exported", "c_linkage_beside_a_static",
                       "c_linkage_beside_a_local_types_member", "cpp_beside_a_static",
                       "cpp_beside_an_anonymous_namespace"])
end
end # requires
