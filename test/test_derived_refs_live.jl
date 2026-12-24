#!/usr/bin/env julia
# test/test_derived_refs_live.jl — a reference to a base class takes an object
# of a derived class, and an upcast helper takes a held object; built,
# wrapped and called (2026-12-12).
#
# A `const Base&` parameter was typed `Ref{Base}`, so a `Ptr{Derived}`, a
# `Ref` of a derived struct, a held or a `Managed` derived object were each a
# `MethodError`, and a caller converted the pointer by hand, which is right
# only where the base is at offset 0 (the Hub's jsoncpp `writeString`, eigen,
# poco, tomlplusplus). And `<Derived>_as_<Base>` read `obj.handle`, which an
# object a by-value return gives (`Owned`) has not (yaml-cpp's
# `iterator_value_as_pair…(*it)`).
#
# The fixture's `dr::Shape` has two derived classes and a factory class
# (`Gizmo`); `dr::Item : Named, Counted` has its `Counted` 32 bytes in and is
# returned by value; `dr::Left` has `VBase` as a virtual base; `dr::Both` has
# two `Counted`s. Functions take `const Shape&` (a thunk, and a `noexcept`
# one), `Shape&`, `const Counted&` (a thunk and a plain call), `const VBase&`, an
# overload pair on the reference (`kind`) and a reference beside a pointer to
# a derived class (`touch`). The probe calls them in a child with each kind of
# object a caller holds, values against C++, and checks the refusals.
#
# Negative check: make `_class_ref` in GeneratorCpp answer `nothing` and wrap
# again: `read_id` is `s::Ref{Shape}` again and the probe's derived cases are
# `MethodError`s. Make `JITManager._as_base` ignore the offset and
# "a_second_base_at_its_offset" reads the `std::string`'s bytes as the count.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const DRL_DIR = joinpath(@__DIR__, "derived_refs_test")

if requires("a reference to a base class takes a derived object, live", :libJLCS, :clangxx)
@testset "a reference to a base class takes a derived object, live" begin
    toml_path = joinpath(DRL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "dr"
    root = "$(escape_string(DRL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(DRL_DIR, "src", "derived.cpp")))"]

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
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    code = read(wrapper, String)
    heads(name) = sort!([String(m.captures[1]) for m in
                         eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])

    @testset "the signatures" begin
        # relaxed where no overload set disagrees, as a pointer position is
        for f in ("dr_read_id", "dr_read_id_fast", "dr_get_tag", "dr_count_of", "dr_count_of_fast", "dr_vvalue")
            @test (f, length(heads(f)), all(h -> startswith(h, r"[a-z]+::Any"), heads(f))) == (f, 1, true)
        end
        @test heads("dr_set_tag") == ["s::Any, t::Integer"]
        # the thunk and the plain call both check with `ClassRef`
        @test occursin("JITManager.pointer_arg(RepliBuild.JITManager.ClassRef{Shape}, s)", code)
        @test occursin(r"function dr_count_of_fast\(c::Any\)::Cint\n\s*c_c = RepliBuild\.JITManager\.pointer_arg\(RepliBuild\.JITManager\.ClassRef\{Counted\}, c\)\n\s*return ccall\(", code)
        # a `noexcept` function given an object whose virtual functions can be
        # Julia's is a thunk call that keeps an error C++ could not throw out of it
        @test occursin(r"function dr_read_id_fast\(s::Any\)\n(?:\s*#[^\n]*\n)?\s*_rb_k = RepliBuild\.CxxOverrides\.NoThrow\(\)\n[^\n]*JITManager\.pointer_arg\(RepliBuild\.JITManager\.ClassRef\{Shape\}, s\)\) finally RepliBuild\.CxxOverrides\.settle!\(_rb_k\) end\)\n", code)
        # the overload pair: each its class and the classes derived from it at a static offset
        k = heads("dr_kind")
        @test length(k) == 2
        ks = only(filter(h -> startswith(h, "arg0::Union{Ref{Shape}"), k))
        @test occursin("Ref{Circle}", ks) && occursin("Ref{Square}", ks) && occursin("Gizmo", ks) && occursin("ManagedCircle", ks)
        kc = only(filter(h -> startswith(h, "arg0::Union{Ref{Counted}"), k))
        @test occursin("Ref{Item}", kc) && occursin("RepliBuild.CxxObjects.Owned{Item}", kc) && !occursin("Both", kc)
        # beside a pointer to a derived class the reference takes the class
        # itself, its owning type included, and no derived class
        @test heads("dr_touch") == ["arg0::Any", "arg0::Union{Ref{Shape}, ManagedShape}"]
        # where each base is, for the text's references
        @test occursin("RepliBuild.JITManager.base_offset(::Type{Counted}, ::Type{Item}) = 32\n", code)
        @test occursin("RepliBuild.JITManager.base_offset(::Type{Shape}, ::Type{Circle}) = 0\n", code)
        @test occursin("RepliBuild.JITManager.base_offset(::Type{VBase}, ::Type{Left}) = RepliBuild.JITManager.NotStatic(:virtual, :Left_as_VBase)\n", code)
        # the upcast helpers take what a caller holds and return the typed pointer
        @test occursin(r"function Item_as_Counted\(obj\)::Ptr\{Counted\}\n\s*p = RepliBuild\.JITManager\.object_address\(Item, obj\)", code)
        @test allunique(RepliBuild.Wrapper._method_sig_keys(code))
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(DRL_DIR, "probe_derived_refs.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["a_typed_pointer_to_a_derived_class", "a_ref_of_a_derived_struct", "a_managed_derived_object",
                 "a_factory_object", "a_held_smart_pointer", "the_plain_call", "a_reference_that_is_not_const",
                 "a_second_base_at_its_offset", "the_upcast_helper", "an_overload_set_on_the_reference",
                 "a_virtual_base_is_the_helpers", "an_ambiguous_base_is_refused", "an_unrelated_object_is_refused"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end
end # requires
