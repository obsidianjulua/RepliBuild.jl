#!/usr/bin/env julia
# A plain-call return whose record has a `*` in its template arguments
# (2026-12-11). toml++'s `path::begin() noexcept` returns
# `std::vector<path_component>::iterator`, which libstdc++ spells
# `__normal_iterator<path_component *, …>`: an 8-byte record the metadata lays
# out (a toolchain record). Its return is `Any` in the metadata, as every
# record return is; the C++ generator's plain-call path decided "is this a
# record by value" with `contains(c_type, "*")` over the whole spelling, so it
# took the return for a pointer: neither the struct return nor the trap for an
# unnameable record fired, the call declared `Any` as its return, and
# `_assert_no_any_ccall_return` refused the whole wrapper. The declarator test
# now reads `_outside_template_args` (`Wrapper._aggregate_return_spelling`),
# as the Tier 2 path and `by_value_crossing` already did.
#
# Wrap-time facts about the generated text, so no toolchain is needed.
# Negative check: restore the whole-spelling test in `is_struct_return` and
# `begin` is `ccall(…, Any, …)` again, `held` is too, and the guard refuses.
# The live twin is test_iterator_returns_live.jl.

using Test
using RepliBuild
using Libdl

const ITR_W = RepliBuild.Wrapper

_itr_fn(name, mangled, demangled, ret_c; ret_jl = "Any", noexcept = true, params = Any[]) = Dict{String,Any}(
    "name" => name, "mangled" => mangled, "demangled" => demangled,
    "class" => "", "is_method" => false, "is_vararg" => false,
    "is_noexcept" => noexcept, "nounwind" => noexcept,
    "exported" => true, "has_object_pointer" => nothing,
    "parameters" => params,
    "return_type" => Dict{String,Any}("c_type" => ret_c, "julia_type" => ret_jl, "size" => 0))

@testset "A record with a pointer in its template arguments, returned by a plain call" begin
    @testset "the declarator test reads outside the template arguments" begin
        @test ITR_W._aggregate_return_spelling("__normal_iterator<ns::Item *, std::vector<ns::Item> >")
        @test ITR_W._aggregate_return_spelling("Holder<void>")
        @test ITR_W._aggregate_return_spelling("Plain")
        @test !ITR_W._aggregate_return_spelling("Item *")
        @test !ITR_W._aggregate_return_spelling("Box<int> *")
        @test !ITR_W._aggregate_return_spelling("void")
        @test !ITR_W._aggregate_return_spelling("void (*)(int)")
    end

    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "itersynth"
    root = "$(escape_string(dir))"
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

    it_key = "__normal_iterator<ns::Item *, std::vector<ns::Item, std::allocator<ns::Item> > >"
    structs = Dict{String,Any}(
        "Item" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "scope" => "ns",
            "members" => Any[
                Dict{String,Any}("name" => "a", "julia_type" => "Cint", "c_type" => "int", "offset" => "0x0", "size" => 4),
                Dict{String,Any}("name" => "b", "julia_type" => "Cdouble", "c_type" => "double", "offset" => "0x8", "size" => 8)]),
        it_key => Dict{String,Any}("kind" => "class", "byte_size" => "0x8", "scope" => "__gnu_cxx",
            "toolchain" => true,
            "members" => Any[Dict{String,Any}("name" => "_M_current", "julia_type" => "Ptr{Item}",
                                             "c_type" => "Item*", "offset" => "0x0", "size" => 8)]))
    record_abi = Dict{String,Any}(it_key => Dict{String,Any}(
        "byte_size" => "0x8", "empty" => false, "pass" => "value", "scope" => "__gnu_cxx"))
    meta = Dict{String,Any}(
        "functions" => Any[
            # the iterator, laid out: a plain call returning the record
            _itr_fn("ns::first_item", "_ZN2ns10first_itemEv", "ns::first_item()", it_key),
            # passed back by value to a plain call (the build spells a
            # record parameter's julia_type as its C spelling)
            _itr_fn("ns::read_a", "_ZN2ns6read_aEN9__gnu_cxx17__normal_iteratorIPNS_4ItemESt6vectorIS2_SaIS2_EEEE",
                    "ns::read_a(__gnu_cxx::__normal_iterator<ns::Item*, std::vector<ns::Item, std::allocator<ns::Item> > >)",
                    "int"; ret_jl = "Cint", params = Any[Dict{String,Any}("name" => "it", "c_type" => it_key, "julia_type" => it_key)]),
            # a record of the same shape the metadata has no layout for: a
            # trap at the call site, never `Any` and never a refused module
            _itr_fn("ns::held", "_ZN2ns4heldEv", "ns::held()", "Holder<int *, Item *>")],
        "globals" => Dict{String,Any}(),
        "struct_definitions" => structs,
        "record_abi" => record_abi)
    res = ITR_W.generate_introspective_module_cpp(cfg, libref, meta, "IterSynth",
                                                  ITR_W.create_type_registry(cfg), true)
    out = res isa Tuple ? res[1] : res
    body(name) = begin
        m = match(Regex("^function \\w*$(name)\\(.*?^end\$", "ms"), out)
        m === nothing ? "" : m.match
    end
    it_jl = "_normal_iterator_ns_Item_star_std_vector_ns_Item_std_allocator_ns_Item"
    @test count(r"^function \w*(first_item|read_a|held)\("m, out) == 3

    @testset "a laid-out record returns as itself" begin
        f = body("first_item")
        @test occursin("ccall((:_ZN2ns10first_itemEv, LIBRARY_PATH), $it_jl, ()", f)
        @test occursin(Regex("^struct $it_jl\\n", "m"), out)
        @test !occursin("Safety Trap", f)
    end

    @testset "and is passed back as itself" begin
        r = body("read_a")
        @test occursin("$it_jl,", r) && occursin("ccall((:_ZN2ns6read_a", r)
    end

    @testset "a record nothing lays out is a trap at its call site" begin
        h = body("held")
        @test occursin("FFI Safety Trap", h)
        @test occursin("Holder<int *, Item *>", h)
        @test !occursin("ccall((:_ZN2ns4heldEv", h)
    end

    # The module-wide guard has nothing left to refuse, and the text parses.
    @test !occursin(r"ccall\(\([^)]*\)\s*,\s*Any\s*,", out)
    @test ITR_W._assert_no_any_ccall_return(out, "IterSynth") === nothing
    bad(x) = x isa Expr && (x.head in (:incomplete, :error) || any(bad, x.args))
    @test !bad(Meta.parseall(out))
end
