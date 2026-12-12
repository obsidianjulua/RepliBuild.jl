#!/usr/bin/env julia
# test/test_pointer_references.jl — a reference to a pointer is the address of
# a pointer (2026-12-12).
#
# `X*&`, `X* const&` (DWARF: `const X*&`) and `const X* const&` (DWARF:
# `const const X*&`):
#
#   * `Compiler.cpp_to_julia_type` typed the first two `Ref{X}` when `X` is a
#     record: it counted only the stars at the end of the spelling, and a
#     reference ends in `&`. C++ then read the object's bytes as a pointer.
#   * GeneratorCpp sanitized the one argument of `Ref{…}` whole, so
#     `Ref{Ptr{ns::Outer::X}}` (a record the build named by its scope) became
#     `Ref{Ptr_ns_Outer_X}`, which nothing defines: the module did not load.
#
# The generator also corrects metadata built before the first fix, from the
# parameter's C spelling, so a re-wrap fixes a wrapper. No toolchain:
# synthetic metadata through the mapper and the C++ generator.
# test_pointer_references_live.jl builds a fixture and calls it.

using Test
using RepliBuild
using Libdl

const _PR_C = RepliBuild.Compiler
const _PR_W = RepliBuild.Wrapper

_pr_param(name, c, jl) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => jl)
_pr_fn(name, mangled, demangled, ret_c, ret_jl, params...; noexcept = false) = Dict{String,Any}(
    "name" => name, "mangled" => mangled, "demangled" => demangled,
    "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => noexcept,
    "exported" => true, "has_object_pointer" => nothing,
    "parameters" => Any[p for p in params],
    "return_type" => Dict{String,Any}("c_type" => ret_c, "julia_type" => ret_jl, "size" => 0))
_pr_rec(size, members...; extra...) = merge!(Dict{String,Any}("kind" => "struct", "byte_size" => "0x$(string(size; base = 16))",
    "members" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "offset" => o, "size" => s)
                     for (n, c, j, o, s) in members]), Dict{String,Any}(String(k) => v for (k, v) in extra))

function _pr_config()
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "pr"
    root = "$(escape_string(dir))"
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end
_pr_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
_pr_heads(code, name) = [String(m.match) for m in eachmatch(Regex("(?m)^function $(name)\\(.*\$"), code)]
_pr_body(code, name) = join([String(m.match) for m in eachmatch(Regex("(?ms)^function $(name)\\(.*?^end\$"), code)], "\n")

@testset "A reference to a pointer is the address of a pointer" begin

@testset "the mapper" begin
    structs = Set(["Top", "sc::Outer::Inner"]); enums = Set{String}()
    m(t) = _PR_C.cpp_to_julia_type(t, structs, enums)
    for (c, want) in [("Top*&", "Ref{Ptr{Top}}"), ("const Top*&", "Ref{Ptr{Top}}"),
                      ("const const Top*&", "Ref{Ptr{Top}}"), ("Top*&&", "Ref{Ptr{Top}}"),
                      ("Top**&", "Ref{Ptr{Ptr{Top}}}"), ("Top *&", "Ref{Ptr{Top}}"),
                      ("const const sc::Outer::Inner*&", "Ref{Ptr{sc::Outer::Inner}}"),
                      ("sc::Outer::Inner*&", "Ref{Ptr{sc::Outer::Inner}}"),
                      # what did not move
                      ("Top&", "Ref{Top}"), ("const Top&", "Ref{Top}"), ("Top&&", "Ref{Top}"),
                      ("Top*", "Ptr{Top}"), ("Top**", "Ptr{Ptr{Top}}"), ("Top", "Top"),
                      ("int*&", "Ref{Ptr{Cint}}"), ("Mystery*&", "Ref{Ptr{Cvoid}}")]
        @test (c, m(c)) == (c, want)
    end
end

@testset "old metadata is corrected from the C spelling" begin
    f = _PR_W._reference_to_pointer_type
    @test f("Ref{Top}", "Top*&") == "Ref{Ptr{Top}}"
    @test f("Ref{Top}", "const Top*&") == "Ref{Ptr{Top}}"
    @test f("Ref{Top}", "Top* const &") == "Ref{Ptr{Top}}"
    @test f("Ref{Top}", "Top**&") == "Ref{Ptr{Ptr{Top}}}"
    @test f("Ref{Ptr{Top}}", "const const Top*&") == "Ref{Ptr{Top}}"     # already right
    @test f("Ref{Top}", "Top&") == "Ref{Top}"
    @test f("Ref{vector_int}", "std::vector<int*>&") == "Ref{vector_int}"  # a `*` inside template arguments
    @test f("Ptr{Top}", "Top*") == "Ptr{Top}"
    @test _PR_W._is_pointer_reference("const Top*&") && _PR_W._is_pointer_reference("Top* const &")
    @test !_PR_W._is_pointer_reference("Top&") && !_PR_W._is_pointer_reference("Top*")
    @test _PR_W._innermost_pointee("Ref{Ptr{sc::Outer::Inner}}") == "sc::Outer::Inner"
end

@testset "the C++ generator" begin
    cfg = _pr_config()
    meta = Dict{String,Any}(
        "functions" => Any[
            # Metadata from a build before the mapper fix (`Ref{Top}`) and after.
            _pr_fn("read_ref", "_ZN2lv8read_refERKPNS_3TopE", "lv::read_ref(lv::Top* const&)", "int", "Cint",
                   _pr_param("p", "const Top*&", "Ref{Top}")),
            _pr_fn("set_out", "_ZN2lv7set_outERPNS_3TopES1_", "lv::set_out(lv::Top*&, lv::Top*)", "void", "Cvoid",
                   _pr_param("out", "Top*&", "Ref{Ptr{Top}}"), _pr_param("to", "Top*", "Ptr{Top}")),
            # The plain-call path.
            _pr_fn("set_out_nx", "_ZN2lv10set_out_nxERPNS_3TopES1_", "lv::set_out_nx(lv::Top*&, lv::Top*)", "void", "Cvoid",
                   _pr_param("out", "Top*&", "Ref{Top}"), _pr_param("to", "Top*", "Ptr{Top}"); noexcept = true),
            # A pointee the build named by its scope.
            _pr_fn("read_cref", "_ZN2sc9read_crefERKPKNS_5Outer5InnerE", "sc::read_cref(sc::Outer::Inner const* const&)",
                   "int", "Cint", _pr_param("p", "const const sc::Outer::Inner*&", "Ref{Ptr{sc::Outer::Inner}}")),
            # One name: a pointer, and a reference to a pointer.
            _pr_fn("pick", "_ZN2lv4pickEPNS_3TopE", "lv::pick(lv::Top*)", "int", "Cint",
                   _pr_param("p", "Top*", "Ptr{Top}")),
            _pr_fn("pick", "_ZN2lv4pickERKPNS_3TopE", "lv::pick(lv::Top* const&)", "int", "Cint",
                   _pr_param("p", "const Top*&", "Ref{Top}"))],
        "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "Top" => _pr_rec(4, ("v", "int", "Cint", "0x0", 4); scope = "lv", scopes = ["lv"]),
            "sc::Outer::Inner" => _pr_rec(4, ("v", "int", "Cint", "0x0", 4); bare_name = "Inner", scope = "", scopes = [""]),
            "sc::Other::Inner" => _pr_rec(8, ("w", "double", "Cdouble", "0x0", 8); bare_name = "Inner", scope = "", scopes = [""])),
        "record_abi" => Dict{String,Any}())
    res = _PR_W.generate_introspective_module_cpp(cfg, _pr_libref(), meta, "PrCpp",
                                                  _PR_W.create_type_registry(cfg), false)
    code = res isa Tuple ? res[1] : res

    @test _pr_heads(code, "read_ref") == ["function read_ref(p::Ref{Ptr{Top}})"]
    @test occursin("pointer_arg(Ptr{Ptr{Top}}, p)", _pr_body(code, "read_ref"))
    @test _pr_heads(code, "set_out") == ["function set_out(out::Ref{Ptr{Top}}, to::Any)"]
    @test occursin("pointer_arg(Ptr{Ptr{Top}}, out)", _pr_body(code, "set_out"))
    @test occursin("(Ref{Ptr{Top}}, Ptr{Top},), out, to)", _pr_body(code, "set_out_nx"))
    # The scoped pointee is spelled as the module emits it, inside both levels.
    @test _pr_heads(code, "read_cref") == ["function read_cref(p::Ref{Ptr{sc_Outer_Inner}})"]
    @test occursin("pointer_arg(Ptr{Ptr{sc_Outer_Inner}}, p)", _pr_body(code, "read_cref"))
    @test !occursin(r"\bPtr_sc_Outer_Inner\b", code)
    # The loop and the overload prediction spell the reference alike: two methods.
    @test sort(_pr_heads(code, "pick")) == ["function pick(p::Any)", "function pick(p::Ref{Ptr{Top}})"]
    @test occursin("pointer_arg(Ptr{Ptr{Top}}, p)", _pr_body(code, "pick"))

    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)
    _PR_W._assert_wrapper_loadable(code, "PrCpp")
    # It loads: every type a signature names is defined.
    m = Module(:PrLoad)
    Core.eval(m, :(using RepliBuild))
    @test (Base.include_string(m, code); true)
end

end
