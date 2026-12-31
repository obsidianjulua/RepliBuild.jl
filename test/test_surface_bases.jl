#!/usr/bin/env julia
# test/test_surface_bases.jl — what `[wrap] surface_types_only` keeps for a type
# it keeps: its base classes, and the types inside a spelling that is no key
# (2026-12-31).
#
# The walk from the wrapped signatures followed each record's members and never
# its base classes. `struct Item : Weight { long n; }` kept `Item` and dropped
# `Weight`: the struct's inherited fields became padding, and the 16-byte class
# by value became an ABI trap naming a base "neither a scalar the classifier
# knows nor a record in the metadata".
#
# Library-free: synthetic metadata, no toolchain. Live: test_surface_bases_live.jl.
#
# Negative check: delete the `base_classes` loop of `_surface_type_keys_impl`;
# make `_surface_inner_spellings` return `String[]`; do not set
# `graph_subclassed` in `_apply_surface_type_filter!`.

using Test
using RepliBuild
using Libdl

const _SB_W = RepliBuild.Wrapper

_sb_mem(name, t, off, size; jt = t) = Dict{String,Any}("name" => name, "c_type" => t, "julia_type" => jt,
                                                       "offset" => "0x" * string(off; base = 16), "size" => size)
_sb_rec(size, members...; bases = Any[], more...) =
    Dict{String,Any}("kind" => "struct", "byte_size" => "0x" * string(size; base = 16), "members" => Any[members...],
                     "base_classes" => Any[bases...], (String(k) => v for (k, v) in more)...)
_sb_base(t, off = 0; more...) = Dict{String,Any}("type" => t, "offset" => off, (String(k) => v for (k, v) in more)...)
_sb_md(structs; ret = "void", params = String[]) = Dict{String,Any}(
    "functions" => Any[Dict{String,Any}("name" => "f", "mangled" => "f", "class" => "",
        "return_type" => Dict{String,Any}("julia_type" => "Any", "c_type" => ret),
        "parameters" => Any[Dict{String,Any}("name" => "p", "julia_type" => "Any", "c_type" => t) for t in params])],
    "globals" => Dict{String,Any}(), "struct_definitions" => structs)

function _sb_kept(structs, extra = String[]; kw...)
    md = _sb_md(structs; kw...)
    r = _SB_W._apply_surface_type_filter!(md, extra; runtime_defined = Set(["f"]))
    return (Set(keys(md["struct_definitions"])), r, md)
end

@testset "surface_types_only keeps the bases of what it keeps" begin
    @testset "a base no signature names, at any depth" begin
        structs = Dict{String,Any}(
            "Item"   => _sb_rec(16, _sb_mem("n", "long", 8, 8); bases = [_sb_base("Weight")]),
            "Weight" => _sb_rec(8, _sb_mem("w", "double", 0, 8)),
            "Node"   => _sb_rec(24, _sb_mem("id", "long", 16, 8); bases = [_sb_base("class Mid<2>")]),
            "Mid<2>" => _sb_rec(12, _sb_mem("m", "Held", 4, 4); bases = [_sb_base("Root")]),
            "Root"   => _sb_rec(4, _sb_mem("r", "int", 0, 4)),
            "Held"   => _sb_rec(4),              # a base's member
            "Noise"  => _sb_rec(4; bases = [_sb_base("Root")]))
        (kept, r, _) = _sb_kept(structs; ret = "Item", params = ["const ns::Node&"])
        @test kept == Set(["Item", "Weight", "Node", "Mid<2>", "Root", "Held"])
        @test r.dropped == 1
    end

    @testset "a virtual base is kept too" begin
        structs = Dict{String,Any}(
            "D" => _sb_rec(16; bases = [_sb_base("V", 0; virtual = true)]),
            "V" => _sb_rec(4, _sb_mem("v", "int", 0, 4)))
        @test _sb_kept(structs; params = ["D*"])[1] == Set(["D", "V"])
    end

    @testset "a base is found as the generator finds it, never by its bare name alone" begin
        # `mini::exception : std::exception`: the base's bare name is the class's
        # own key. `mini::derived : other::exception`: it is another type's key.
        structs = Dict{String,Any}(
            "derived"   => _sb_rec(8; bases = [_sb_base("exception"; scope = "other")], scope = "mini"),
            "exception" => _sb_rec(8, _sb_mem("t", "Tail", 0, 8); bases = [_sb_base("exception"; scope = "std")],
                                   scope = "mini"),
            "Tail"      => _sb_rec(8))
        @test _sb_kept(deepcopy(structs); params = ["derived*"])[1] == Set(["derived"])
        @test _sb_kept(deepcopy(structs); params = ["exception*"])[1] == Set(["exception", "Tail"])
        names = _SB_W._RecordNames(_SB_W._struct_type_names(structs))
        own = structs["exception"]["base_classes"][1]
        @test _SB_W._base_struct_key(names, own, "exception", structs) == (key = nothing, other = "std::exception")
        @test _SB_W._base_struct_key(names, _sb_base("exception"; scope = "mini"), "derived", structs) ==
              (key = "exception", other = nothing)
        # Two spellings of one template: the sanitizer's name finds the key.
        t = _SB_W._RecordNames(Set(["Box<int *>"]))
        @test _SB_W._base_struct_key(t, _sb_base("Box<int*>"), "D", Dict{String,Any}()).key ==
              (_SB_W._sanitize_cpp_type_name("Box<int*>") == _SB_W._sanitize_cpp_type_name("Box<int *>") ? "Box<int *>" : nothing)
    end

    @testset "a keep-pattern the walk made redundant still matches" begin
        # A recipe that worked around the dropped base carries this pattern.
        structs = Dict{String,Any}(
            "Item"   => _sb_rec(16, _sb_mem("n", "long", 8, 8); bases = [_sb_base("Weight")]),
            "Weight" => _sb_rec(8, _sb_mem("w", "double", 0, 8)))
        (kept, r, _) = _sb_kept(structs, ["Weight"]; ret = "Item")
        @test isempty(r.unmatched)
        @test kept == Set(["Item", "Weight"])
    end
end

@testset "surface_types_only reads the types inside a spelling that is no key" begin
    structs() = Dict{String,Any}("Pt<long>" => _sb_rec(16), "Only" => _sb_rec(4), "Arg" => _sb_rec(16),
                                 "Noise" => _sb_rec(4))
    cases = [
        "std::vector<ns::Pt<long>, std::allocator<ns::Pt<long> > >"      => Set(["Pt<long>"]),
        "const std::vector<ns::Only, std::allocator<ns::Only> >&"        => Set(["Only"]),
        "std::map<int, std::vector<ns::Only>, std::less<int> >"          => Set(["Only"]),
        "std::shared_ptr<ns::Only>"                                      => Set(["Only"]),
        "std::function<ns::Only (const ns::Arg &, ns::Pt<long>)>"        => Set(["Only", "Arg", "Pt<long>"]),
        "function_ptr(double; const Pt<long>*, int)"                     => Set(["Pt<long>"]),
        "function_ptr(double; const Pt<long>*, int)*"                    => Set(["Pt<long>"]),
        "std::vector<int, std::allocator<int> >"                         => Set{String}(),
    ]
    for (t, want) in cases
        @test (t, _sb_kept(structs(); params = [t])[1]) == (t, want)
        # ...and as a member of a kept record.
        md = merge(structs(), Dict{String,Any}("Box" => _sb_rec(64, _sb_mem("m", t, 0, 24; jt = "Any"))))
        @test (t, _sb_kept(md; params = ["Box*"])[1]) == (t, union(want, ["Box"]))
    end
    # A template that is a key is read through its members, and its arguments
    # (a policy, a tag) are not pulled in for being named.
    md = Dict{String,Any}("dist<double, ns::policy<ns::tag> >" => _sb_rec(8, _sb_mem("m", "double", 0, 8)),
                          "policy<ns::tag>" => _sb_rec(1), "tag" => _sb_rec(1))
    @test _sb_kept(md; params = ["const ns::dist<double, ns::policy<ns::tag> >&"])[1] ==
          Set(["dist<double, ns::policy<ns::tag> >"])
end

@testset "a dropped subclass still says its base has one" begin
    # `Shape* make_shape()` may hand out a `Rect` no signature names. Deleted by
    # `~Shape`'s deleting destructor, called directly, it would skip `~Rect`; so
    # a class with a subclass gets no owning type, and dropping `Rect` must not
    # hide that it has one.
    row(mangled, demangled, params, ret, hop) = merge(
        only(RepliBuild.Compiler.parse_function_signatures([Dict{String,Any}("mangled" => mangled, "demangled" => demangled)])),
        Dict{String,Any}("parameters" => params, "is_noexcept" => true, "is_vararg" => false, "has_object_pointer" => hop,
                         "return_type" => ret))
    this = Any[Dict{String,Any}("name" => "this", "julia_type" => "Ptr{Shape}", "c_type" => "Shape*")]
    void = Dict{String,Any}("c_type" => "void", "julia_type" => "Cvoid", "size" => 0)
    vptr = _sb_mem("_vptr\$Shape", "function_ptr(int)**", 0, 8; jt = "Ptr{Cvoid}")
    metadata(subclass) = Dict{String,Any}(
        "functions" => Any[row("_ZN5ShapeD0Ev", "Shape::~Shape()", this, void, true),
                           row("_ZN5ShapeD1Ev", "Shape::~Shape()", this, void, true),
                           row("_Z10make_shapev", "make_shape()", Any[],
                               Dict{String,Any}("c_type" => "Shape*", "julia_type" => "Ptr{Cvoid}", "size" => 8), false)],
        "globals" => Dict{String,Any}(),
        "struct_definitions" => merge(
            Dict{String,Any}("Shape" => _sb_rec(16, vptr, _sb_mem("id", "int", 8, 4; jt = "Cint"))),
            subclass ? Dict{String,Any}("Rect" => _sb_rec(24, _sb_mem("w", "double", 16, 8; jt = "Cdouble"); bases = [_sb_base("Shape")])) :
                       Dict{String,Any}()))
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "subclassed"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "cpp"
    surface_types_only = true
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    function text(md)
        r = _SB_W.generate_introspective_module_cpp(cfg, lib, md, "Subclassed", _SB_W.create_type_registry(cfg), true)
        return r isa Tuple ? String(first(r)) : String(r)
    end
    owning(code) = occursin("mutable struct Shape\n", code)
    @test owning(text(metadata(false)))                 # no subclass: owned, deleted by D0
    @test !owning(text(metadata(true)))
    md = metadata(true)
    r = _SB_W._apply_surface_type_filter!(md, String[]; runtime_defined = nothing)
    @test r.dropped == 1 && !haskey(md["struct_definitions"], "Rect")
    @test md["graph_subclassed"] == ["Shape"]
    @test !owning(text(md))
end
