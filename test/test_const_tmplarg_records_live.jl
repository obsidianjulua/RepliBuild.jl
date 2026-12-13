# =============================================================================
# Records whose base or member is a template instantiated on a `const` type,
# by value, live (2026-12-12)
#
# Eigen's expression types (`Transpose<const M>`, `TriangularView<const M,
# Mode>`, `CwiseUnaryOp<op, const V>`) derive from a base whose template
# arguments hold `const M`, and 35 of its functions were ABI Safety Traps. The
# SysV classifier cut every qualifier out of a member's or base's spelling,
# the ones inside template arguments too, so `Ptr<const double>` was looked up
# as `Ptr< double>`, no record of the metadata, and the record holding it had
# "no SysV class". The qualifier inside `<…>` is part of the name
# (`FunctionGen._sysv_norm`). A wrap-side reading: a re-wrap is enough.
#
# const_tmplarg_test's records cross by value both ways, through thunks, with
# classes a wrong reading would get wrong (INTEGER, INTEGER; SSE, SSE with the
# base holding the first double; SSE, INTEGER), and the probe checks every
# value against what the C++ callee computed. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const CONST_TMPLARG_DIR = joinpath(@__DIR__, "const_tmplarg_test")

if requires("Records templated on a const type, by value, live", :libJLCS, :clangxx)
@testset "Records templated on a const type, by value, live" begin
    toml_path = joinpath(CONST_TMPLARG_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "const_tmplarg"
    root = "$(escape_string(CONST_TMPLARG_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(CONST_TMPLARG_DIR, "src", "records.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(CONST_TMPLARG_DIR, "src")))"]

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

    # The records are in the metadata under the names DWARF gives them, `const`
    # inside the template arguments included, and every function crossing one
    # is a thunk call, not a refusal.
    md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    sd = md["struct_definitions"]
    for k in ("Ptr<const double>", "Head<const double>", "Pair2<const float>", "View<double>", "Tagged<double>", "Mixed")
        @test (k, haskey(sd, k)) == (k, true)
    end
    code = read(wrapper, String)
    @test !occursin("ABI Safety Trap", code)
    fns = ["ct_make_view", "ct_view_size", "ct_view_first", "ct_view_advance", "ct_make_tagged",
           "ct_tagged_diff", "ct_tagged_swap", "ct_make_mixed", "ct_mixed_sum", "ct_mixed_bump"]
    for f in fns
        body = match(Regex("function $f\\(.*?\\nend", "s"), code)
        @test (f, body !== nothing && occursin("JITManager.invoke(", body.match)) == (f, true)
    end

    r = run_isolated(`$(joinpath(CONST_TMPLARG_DIR, "probe.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    names = ["view_return", "view_by_value", "view_in_and_out", "tagged_return", "tagged_by_value",
             "mixed_return", "mixed_by_value"]
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), names) == length(names)
end
end # requires
