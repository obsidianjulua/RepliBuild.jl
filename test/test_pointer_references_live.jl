# =============================================================================
# A reference to a pointer is the address of a pointer, live (2026-12-12)
#
# `X*&`, `X* const&` and `const X* const&` were typed wrong two ways:
#
#   * with a record as the pointee the build typed them `Ref{X}`, one pointer
#     level short: the position took the object, C++ read its bytes as a
#     pointer (0 on one run, a crash on another), and `Ref(ptr)`, what C++
#     wants, was a `MethodError`;
#   * with a pointee named by its scope (two nested classes sharing a short
#     name, `A::V` and `B::V`) the wrapper sanitized `Ptr{pr::A::V}` whole
#     into `Ptr_pr_A_V`, which nothing defines, and the module did not load
#     (ReactPhysics3D's `Pair<const QHHalfEdgeStructure::Vertex*, …>::Pair`).
#
# pointer_ref_test is built and wrapped here, and its functions called from a
# child (`probe_ptrref.jl`): through thunks and plain calls, reading and
# writing through the reference, the object refused, an overload beside a
# plain pointer, and the forced constructor of a template on such pointers.
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
const PTRREF_DIR = joinpath(@__DIR__, "pointer_ref_test")

if requires("A reference to a pointer is the address of a pointer, live", :libJLCS, :clangxx)
@testset "A reference to a pointer is the address of a pointer, live" begin
    toml_path = joinpath(PTRREF_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "pointer_refs"
    root = "$(escape_string(PTRREF_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(PTRREF_DIR, "src", "ptrref.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(PTRREF_DIR, "include")))"]

    [link]
    enable_lto = false

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    shim_headers = ["ptrref.h"]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    # The build: the metadata types each reference to a pointer as one.
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    jt = Dict{String,Vector{String}}()
    for f in meta["functions"]
        jt[String(f["mangled"])] = String[String(q["julia_type"]) for q in f["parameters"]]
    end
    for (sym, want) in ("_ZN2pr8read_refERKPNS_3TopE" => ["Ref{Ptr{Top}}"],
                        "_ZN2pr7set_outERPNS_3TopES1_" => ["Ref{Ptr{Top}}", "Ptr{Top}"],
                        "_ZN2pr9read_crefERKPKNS_3TopE" => ["Ref{Ptr{Top}}"],
                        "_ZN2pr11read_ref_nxERKPNS_3TopE" => ["Ref{Ptr{Top}}"],
                        "_ZN2pr11read_scopedERKPKNS_1A1VE" => ["Ref{Ptr{pr::A::V}}"])
        @test (sym, get(jt, sym, nothing)) == (sym, want)
    end

    # The wrapper: the same spelling on both paths, and the scoped pointee by
    # the name the module emits it under.
    code = read(wrapper, String)
    head(f) = [m.match for m in eachmatch(Regex("(?m)^function $f\\(.*\$"), code)]
    body(f) = join([m.match for m in eachmatch(Regex("\\nfunction $f\\(.*?\\nend", "s"), code)], "\n")
    @test head("pr_read_ref") == ["function pr_read_ref(p::Ref{Ptr{Top}})"]
    @test occursin("pointer_arg(Ptr{Ptr{Top}}, p)", body("pr_read_ref"))
    @test occursin("pointer_arg(Ptr{Ptr{Top}}, out)", body("pr_set_out"))
    @test occursin("(Ref{Ptr{Top}},), p)", body("pr_read_ref_nx"))
    @test occursin("(Ref{Ptr{Top}}, Ptr{Top},), out, to)", body("pr_set_out_nx"))
    @test head("pr_read_scoped") == ["function pr_read_scoped(p::Ref{Ptr{pr_A_V}})"]
    @test occursin("pointer_arg(Ptr{Ptr{pr_A_V}}, p)", body("pr_read_scoped"))
    @test !occursin(r"\bPtr_pr_A_V\b", code)
    @test sort(head("pr_pick")) == ["function pr_pick(p::Any)", "function pr_pick(p::Ref{Ptr{Top}})"]

    r = run_isolated(`$(joinpath(PTRREF_DIR, "probe_ptrref.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = ["wrapper_loads", "reads_through_reference_to_pointer", "writes_through_reference_to_pointer",
             "object_is_refused", "overload_pointer_and_reference_to_pointer", "scoped_nested_class",
             "template_constructor_of_pointers"]
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), cases) == length(cases)
end
end # requires
