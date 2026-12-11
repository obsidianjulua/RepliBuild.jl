#!/usr/bin/env julia
# Types that share a bare name in different scopes get their scoped names
# (2026-12-10). Synthetic DWARF, text output, no toolchain.
#
# DWARF names a type by its bare name, and the build keyed every type by it:
# two `Context`s nested in two classes were one entry, the definition
# `_canonical_definition` kept, marked `conflict`. `Compiler._scope_shared_names!`
# renames every record and enum whose bare name is defined differently in two
# known scopes to `<scope>::<name>` before anything reads a name. What one
# Julia type standing for them would have to be decides "differently"
# (`_die_shape`: members' names, places and TYPES, bases, an enum's integer type
# and enumerators), to a fixed point, so a record holding a split type is split
# too. What is left: two shapes in ONE scope (C's two `struct state`s), a type
# whose scope is not known, and the toolchain's types. The entry the old rule
# kept carries `legacy_name`, which the wrapper binds the bare name to
# (`Wrapper._shared_name_aliases`).
#
# The live twin is test_scoped_names_live.jl.
#
# Negative check: make `_scope_shared_names!` return an empty Dict at once; the
# split testsets fail, the "left alone" ones pass.

using Test
using RepliBuild

const _SN_C = RepliBuild.Compiler
const _SN_W = RepliBuild.Wrapper

# ── A tiny DIE tree writer in GNU readelf's format ───────────────────────────
#
# A node is `(tag, attrs, children)`; `attrs` are `name => value` pairs, a
# value `Symbol` refers to the node of that id (`:id => :x` names a node).
# Offsets are assigned in a first pass, so references may point forward.

N(tag, attrs...; kids = Any[]) = (tag, Any[attrs...], Any[kids...])

function _sn_dump(units)
    offs = Dict{Symbol,Int}()
    next = Ref(0x100)
    function assign(n)
        (tag, attrs, kids) = n
        o = next[]
        next[] += 0x10
        for (k, v) in attrs
            k === :id && (offs[v] = o)
        end
        foreach(assign, kids)
        next[] += 0x10                               # the null DIE closing the children
    end
    foreach(u -> foreach(assign, u), units)
    io = IOBuffer()
    println(io, "Contents of the .debug_info section:\n")
    next[] = 0x100
    function render(n, depth)
        (tag, attrs, kids) = n
        o = next[]
        next[] += 0x10
        println(io, " <$depth><$(string(o; base = 16))>: Abbrev Number: 1 (DW_TAG_$tag)")
        a = o + 1
        for (k, v) in attrs
            k === :id && continue
            val = v isa Symbol ? "<0x$(string(offs[v]; base = 16))>" :
                  k === :name ? "(indirect string, offset: 0x0): $v" : string(v)
            println(io, "    <$(string(a; base = 16))>   DW_AT_$(rpad(String(k), 16)): $val")
            a += 1
        end
        for kid in kids
            render(kid, depth + 1)
        end
        println(io, " <$(depth + 1)><$(string(next[]; base = 16))>: Abbrev Number: 0")
        next[] += 0x10
    end
    for (i, u) in enumerate(units)
        println(io, "  Compilation Unit @ offset 0x$(string(i * 0x10000; base = 16)):")
        println(io, " <0><$(string(i * 0x10000; base = 16))>: Abbrev Number: 1 (DW_TAG_compile_unit)")
        println(io, "    <1>   DW_AT_producer    : (indirect string, offset: 0x0): clang version 23.1.3")
        println(io, "    <2>   DW_AT_language    : 33\t(C++14)")
        println(io, "    <3>   DW_AT_name        : (indirect string, offset: 0x0): u$i.cpp")
        foreach(n -> render(n, 1), u)
    end
    return String(take!(io))
end

base(id, name, size) = N("base_type", :id => id, :name => name, :byte_size => size,
                         :encoding => name == "float" ? "4\t(float)" : "5\t(signed)")
mem(name, type, off) = N("member", :name => name, :type => type, :data_member_location => off)
rec(id, name, size, members...; tag = "structure_type", file = nothing) =
    N(tag, :id => id, :name => name, :byte_size => size,
      (file === nothing ? () : (:decl_file => file,))...; kids = Any[members...])
ns(name, kids...) = N("namespace", :name => name; kids = Any[kids...])
enm(id, name, under, pairs...) =
    N("enumeration_type", :id => id, :type => under, :name => name, :byte_size => 4;
      kids = Any[N("enumerator", :name => n, :const_value => v) for (n, v) in pairs])
fn(name, mangled, ret, params...) =
    N("subprogram", :low_pc => "0x1000", :high_pc => "0x10", :linkage_name => "(indirect string, offset: 0x0): $mangled",
      :name => name, :type => ret, :external => 1;
      kids = Any[N("formal_parameter", :name => "p$i", :type => t) for (i, t) in enumerate(params)])

parse_units(units...; file_tables = Vector{Dict{Int,String}}()) =
    _SN_C.parse_dwarf_dump(_sn_dump(collect(units)); file_tables)

@testset "types that share a bare name get their scoped names" begin

    @testset "two namespaces, two layouts: two entries" begin
        u1 = Any[base(:int, "int", 4), base(:dbl, "double", 8),
                 ns("alpha", rec(:ai, "impl", 8, mem("n_layer", :int, 0), mem("n_head", :int, 4))),
                 fn("take_a", "_Z6take_aN5alpha4implE", :int, :ai)]
        u2 = Any[base(:int2, "int", 4), base(:dbl2, "double", 8),
                 ns("beta", rec(:bi, "impl", 16, mem("scores", :dbl2, 0), mem("n_vocab", :int2, 8))),
                 fn("take_b", "_Z6take_bN4beta4implE", :dbl2, :bi)]
        rt, sd, _, _, ra = parse_units(u1, u2)
        @test haskey(sd, "alpha::impl") && haskey(sd, "beta::impl") && !haskey(sd, "impl")
        @test !haskey(sd["alpha::impl"], "conflict") && !haskey(sd["beta::impl"], "conflict")
        @test sd["alpha::impl"]["bare_name"] == "impl"
        @test sd["alpha::impl"]["scope"] == ""                  # scope and name spell the type joined
        # The parameter is spelled by the scoped name, so it reaches its own layout.
        @test rt["_Z6take_bN4beta4implE"]["parameters"][1]["c_type"] == "beta::impl"
        @test haskey(ra, "beta::impl")
        # The old rule kept the definition whose text sorts first: 16 bytes ("0x10" < "0x8").
        @test get(sd["beta::impl"], "legacy_name", nothing) == "impl"
        @test !haskey(sd["alpha::impl"], "legacy_name")
    end

    @testset "only a member's type differs, and the records holding them" begin
        u1 = Any[base(:int, "int", 4),
                 ns("ints", rec(:ic, "Cell", 4, mem("v", :int, 0)),
                            rec(:ir, "Row", 8, mem("c", :ic, 0), mem("n", :int, 4)))]
        u2 = Any[base(:int2, "int", 4), base(:flt, "float", 4),
                 ns("reals", rec(:rc, "Cell", 4, mem("v", :flt, 0)),
                             rec(:rr, "Row", 8, mem("c", :rc, 0), mem("n", :int2, 4)))]
        _, sd, _, _, _ = parse_units(u1, u2)
        for k in ("ints::Cell", "reals::Cell", "ints::Row", "reals::Row")
            @test (k, haskey(sd, k)) == (k, true)
        end
        @test [m["c_type"] for m in sd["reals::Row"]["members"]] == ["reals::Cell", "int"]
        # Before, the two `Cell`s were one type with one member type (no
        # conflict: the layouts agree), and an `int` crossed where a `float` was read.
        @test !haskey(sd, "Cell") && !haskey(sd, "Row")
        # The old `Row` held the old `Cell`: the aliases agree (`_legacy_picks`).
        legacy = Dict(String(v["legacy_name"]) => k for (k, v) in sd if haskey(v, "legacy_name"))
        cell = legacy["Cell"]
        @test legacy["Row"] == (cell == "ints::Cell" ? "ints::Row" : "reals::Row")
    end

    @testset "one shape in two scopes is one type" begin
        u1 = Any[base(:int, "int", 4), ns("v1", rec(:p1, "Point", 8, mem("x", :int, 0), mem("y", :int, 4)))]
        u2 = Any[base(:int2, "int", 4), ns("v2", rec(:p2, "Point", 8, mem("x", :int2, 0), mem("y", :int2, 4)))]
        _, sd, _, _, _ = parse_units(u1, u2)
        @test haskey(sd, "Point") && !haskey(sd["Point"], "conflict") && !haskey(sd["Point"], "bare_name")
        @test !haskey(sd, "v1::Point")
    end

    @testset "the global one keeps the bare name" begin
        u1 = Any[base(:int, "int", 4), rec(:g, "Node", 4, mem("v", :int, 0))]
        u2 = Any[base(:dbl, "double", 8), ns("tree", rec(:t, "Node", 8, mem("w", :dbl, 0)))]
        _, sd, _, _, _ = parse_units(u1, u2)
        @test haskey(sd, "Node") && haskey(sd, "tree::Node")
        @test !haskey(sd["Node"], "conflict") && !haskey(sd["Node"], "bare_name")
        @test sd["Node"]["byte_size"] in ("0x4", "4", 4)
    end

    @testset "class-nested types and enums, a declaration among them" begin
        u1 = Any[base(:int, "int", 4), base(:uint, "unsigned int", 4), base(:b, "bool", 1),
                 ns("sn", rec(:dir, "Directory", 4, mem("id", :int, 0),
                              rec(:dc, "Context", 16, mem("dir", :dirp, 0), mem("active", :b, 8)),
                              enm(:ds, "Status", :uint, "kOpen" => 1, "kClosed" => 2);
                              tag = "class_type"),
                          rec(:pad, "Pad", 4, mem("n", :int, 0),
                              rec(:pc, "Context", 8, mem("fInteractive", :b, 0)),
                              enm(:ps, "Status", :uint, "kDrawn" => 16, "kHidden" => 32);
                              tag = "class_type"),
                          N("class_type", :name => "Context", :declaration => 1)),   # sn::Context, declared
                 N("pointer_type", :id => :dirp, :type => :dir),
                 fn("status_code", "_ZN2sn11status_codeENS_9Directory6StatusE", :int, :ds)]
        rt, sd, _, _, _ = parse_units(u1)
        for k in ("sn::Directory::Context", "sn::Pad::Context", "__enum__sn::Directory::Status",
                  "__enum__sn::Pad::Status")
            @test (k, haskey(sd, k) && !haskey(sd[k], "conflict")) == (k, true)
        end
        # Every enumerator of both, where one enum's were bound nowhere before.
        @test [e["name"] for e in sd["__enum__sn::Directory::Status"]["enumerators"]] == ["kOpen", "kClosed"]
        @test [e["name"] for e in sd["__enum__sn::Pad::Status"]["enumerators"]] == ["kDrawn", "kHidden"]
        @test rt["_ZN2sn11status_codeENS_9Directory6StatusE"]["parameters"][1]["c_type"] == "sn::Directory::Status"
        # The classes holding them keep their names: each is one type.
        @test haskey(sd, "Directory") && sd["Directory"]["scope"] == "sn"
    end

    @testset "an unnamed enum inside a class gives the class constants" begin
        u = Any[base(:int, "int", 4), base(:uint, "unsigned int", 4),
                rec(:obj, "TObject", 4, mem("fBits", :uint, 0),
                    N("enumeration_type", :type => :uint, :byte_size => 4;
                      kids = Any[N("enumerator", :name => "kIsOnHeap", :const_value => "0x1000000"),
                                 N("enumerator", :name => "kZombie", :const_value => "0x4000000")]),
                    N("enumeration_type", :type => :uint, :byte_size => 4;
                      kids = Any[N("enumerator", :name => "kHuge", :const_value => "0x80000000")]);
                    tag = "class_type"),
                N("enumeration_type", :type => :int, :byte_size => 4;          # at namespace scope: the header walk's
                  kids = Any[N("enumerator", :name => "kFree", :const_value => 1)])]
        _, sd, _, _, _ = parse_units(u, u)                                    # two units: each name once
        @test sd["TObject"]["anon_enum_constants"] ==
              Any[Any["kIsOnHeap", "Cint", "16777216"], Any["kZombie", "Cint", "67108864"],
                  Any["kHuge", "Cuint", "2147483648"]]
        @test !any(v -> v isa AbstractDict && any(r -> r[1] == "kFree", get(v, "anon_enum_constants", ())), values(sd))
    end

    @testset "a split type inside a split type" begin
        u1 = Any[base(:int, "int", 4),
                 ns("a", rec(:ax, "X", 4, mem("v", :int, 0), rec(:axy, "Y", 4, mem("y", :int, 0))))]
        u2 = Any[base(:dbl, "double", 8),
                 ns("b", rec(:bx, "X", 8, mem("w", :dbl, 0), rec(:bxy, "Y", 8, mem("z", :dbl, 0))))]
        _, sd, _, _, _ = parse_units(u1, u2)
        @test haskey(sd, "a::X::Y") && haskey(sd, "b::X::Y")      # the scope reads X's own name
        @test haskey(sd, "a::X") && haskey(sd, "b::X")
    end

    @testset "left as one conflicted entry" begin
        # One scope, two shapes: two units' anonymous namespaces, as two C files' `struct state`.
        u1 = Any[base(:int, "int", 4), N("namespace"; kids = Any[rec(:s1, "state", 8, mem("a", :int, 0), mem("b", :int, 4))])]
        u2 = Any[base(:dbl, "double", 8), N("namespace"; kids = Any[rec(:s2, "state", 8, mem("v", :dbl, 0))])]
        _, sd, _, _, _ = parse_units(u1, u2)
        @test sd["state"]["conflict"] == true && sd["state"]["scope"] == "(anonymous namespace)"
        @test !haskey(sd, "(anonymous namespace)::state")

        # Scope not known: a class local to a function keeps its name.
        u3 = Any[base(:int, "int", 4), ns("a", rec(:la, "Local", 4, mem("v", :int, 0))),
                 N("subprogram", :name => "f", :low_pc => "0x2000", :high_pc => "0x10";
                   kids = Any[rec(:lf, "Local", 8, mem("v", :int, 0), mem("w", :int, 4))])]
        u4 = Any[base(:int2, "int", 4), ns("b", rec(:lb, "Local", 12, mem("q", :int2, 0)))]
        _, sd2, _, _, _ = parse_units(u3, u4)
        @test haskey(sd2, "a::Local") && haskey(sd2, "b::Local")
        # The local one takes no part in the split and does not take the bare
        # name: it is `(local)::Local`, and `Local` stays the old pick's.
        @test haskey(sd2, "(local)::Local") && sd2["(local)::Local"]["bare_name"] == "Local"
        @test !haskey(sd2, "Local")
        @test count(k -> get(sd2[k], "legacy_name", nothing) == "Local", ("a::Local", "b::Local", "(local)::Local")) == 1
        # Not split, a local type keeps its name.
        _, sd2b, _, _, _ = parse_units(Any[base(:int, "int", 4),
                                           N("subprogram", :name => "g", :low_pc => "0x3000", :high_pc => "0x10";
                                             kids = Any[rec(:lone, "Lone", 4, mem("v", :int, 0))])])
        @test haskey(sd2b, "Lone")

        # The toolchain's types are not the library's to split.
        sys = Dict(1 => "/usr/include/c++/15/bits/stl_vector.h")
        u5 = Any[base(:int, "int", 4), ns("std", rec(:v1, "_Vector_impl", 8, mem("p", :int, 0); file = 1))]
        u6 = Any[base(:dbl, "double", 8), ns("other", rec(:v2, "_Vector_impl", 16, mem("q", :dbl, 0); file = 1))]
        _, sd3, _, _, _ = parse_units(u5, u6; file_tables = [sys, sys])
        @test !haskey(sd3, "std::_Vector_impl") && !haskey(sd3, "other::_Vector_impl")
    end

    @testset "_unscope_rewriter" begin
        shared = Dict(("record", "impl") => ["alpha::impl", "beta::impl"],
                      ("record", "Y") => ["a::X::Y"])
        (re, bare_of) = _SN_C._unscope_rewriter(shared)
        f(t) = replace(t, re => m -> bare_of[m])
        @test f("Ptr{alpha::impl}, beta::impl*") == "Ptr{impl}, impl*"
        @test f("xalpha::impl, alpha::impl2, z::alpha::impl") == "xalpha::impl, alpha::impl2, z::alpha::impl"
        @test f("a::X::Y") == "Y"
    end
end

@testset "the old names, in the wrapper" begin
    sd = Dict{String,Any}(
        "sn::Pad::Context" => Dict{String,Any}("legacy_name" => "Context", "bare_name" => "Context"),
        "sn::Directory::Context" => Dict{String,Any}("bare_name" => "Context"),
        "__enum__sn::Pad::Status" => Dict{String,Any}("legacy_name" => "Status"),
        "__enum__q::Tuple" => Dict{String,Any}("legacy_name" => "Tuple"),       # declared `c_Tuple` before too
        "a::Taken" => Dict{String,Any}("legacy_name" => "Taken"),
        "a::Gone" => Dict{String,Any}("legacy_name" => "Gone"))
    emitted = Set(["sn_Pad_Context", "sn_Directory_Context", "sn_Pad_Status", "q_Tuple", "a_Taken"])
    aliases = _SN_W._shared_name_aliases(sd, emitted, _SN_W._sanitize_cpp_type_name, Set(["Taken"]))
    # The old name is the one the old wrapper declared: the sanitizer's reading
    # of the bare name, as it was then.
    @test aliases == ["Context" => "sn_Pad_Context", "Status" => "sn_Pad_Status", "c_Tuple" => "q_Tuple"]
    @test occursin("\nconst Context = sn_Pad_Context\n", _SN_W._shared_name_alias_chunk(aliases))
    @test _SN_W._shared_name_alias_chunk(Pair{String,String}[]) == ""

    # Which enums the split newly emits: a split entry the old rule did not
    # keep, and a bare entry kept beside a split one the old rule kept.
    sd2 = Dict{String,Any}(
        "__enum__sn::Pad::Mode" => Dict{String,Any}("bare_name" => "Mode", "legacy_name" => "Mode"),
        "__enum__sn::Directory::Mode" => Dict{String,Any}("bare_name" => "Mode"),
        "__enum__ELogLevel" => Dict{String,Any}(),                                    # the global one
        "__enum__ROOT::ELogLevel" => Dict{String,Any}("bare_name" => "ELogLevel", "legacy_name" => "ELogLevel"),
        "__enum__EObjBits" => Dict{String,Any}(),                                     # never split
        "Rec" => Dict{String,Any}())
    @test _SN_W._split_new_enum_names(sd2, _SN_W._sanitize_cpp_type_name) == Set(["sn_Directory_Mode", "ELogLevel"])

    # The cases `_shared_enumerator_aliases` was written for, under the rule
    # that replaced it. Both `Mode`s have `kNone`; Pad's is the old pick.
    pad = _SN_W._PendingEnum("sn_Pad_Mode", "C++ enum", "Cuint", ["kEdit" => 4, "kNone" => 9])
    dir = _SN_W._PendingEnum("sn_Directory_Mode", "C++ enum", "Cuint", ["kNone" => 0, "kRead" => 1])
    fresh2 = _SN_W._split_new_enum_names(sd2, _SN_W._sanitize_cpp_type_name)
    (_, fm) = _SN_W._render_enum_chunks(Any[pad, dir], Dict{String,Symbol}(); fresh = fresh2)
    @test fm["sn_Pad_Mode"] == ["kEdit", "kNone"]                      # the alias's target, bound bare
    @test fm["sn_Directory_Mode"] == ["sn_Directory_Mode_kNone", "kRead"]
    # `kNone` taken by something else: both move, as the old wrapper moved
    # Pad's, and its old name `Mode_kNone` is kept (`_legacy_enumerator_aliases`).
    (_, ft) = _SN_W._render_enum_chunks(Any[pad, dir], Dict{String,Symbol}("kNone" => :function); fresh = fresh2)
    @test ft["sn_Pad_Mode"] == ["kEdit", "sn_Pad_Mode_kNone"]
    @test _SN_W._legacy_enumerator_aliases([("sn_Pad_Mode", "Mode", ["kEdit", "kNone"], ft["sn_Pad_Mode"])],
                                           Set(["kNone", "kEdit", "sn_Pad_Mode_kNone"])) == ["Mode_kNone" => "sn_Pad_Mode_kNone"]
    # What the generator names after a split type keeps its old name: the old
    # pick's `Managed` type, and an upcast whose class or base was spelled bare.
    sd3 = Dict{String,Any}(
        "sn::Pad::Walker" => Dict{String,Any}("bare_name" => "Walker", "legacy_name" => "Walker"),
        "sn::Directory::Walker" => Dict{String,Any}("bare_name" => "Walker"),
        "JPH::Constraint" => Dict{String,Any}("bare_name" => "Constraint", "legacy_name" => "Constraint"),
        "JPH::CharacterVirtual::Constraint" => Dict{String,Any}("bare_name" => "Constraint"),
        "sn::Pad::Context" => Dict{String,Any}("bare_name" => "Context", "legacy_name" => "Context"),
        "ConeConstraint" => Dict{String,Any}(), "Combo" => Dict{String,Any}())
    ups = [("ConeConstraint_as_JPH_Constraint", "ConeConstraint", "JPH::Constraint"),
           ("JPH_Constraint_as_NonCopyable", "JPH::Constraint", "NonCopyable"),           # the old pick's own
           ("JPH_CharacterVirtual_Constraint_as_X", "JPH::CharacterVirtual::Constraint", "X"),   # not the old pick: none
           ("Combo_as_sn_Pad_Context", "Combo", "sn::Pad::Context")]
    da = _SN_W._legacy_derived_aliases(sd3, _SN_W._sanitize_cpp_type_name, ups,
                                       Set(["Managedsn_Pad_Walker", "Managedsn_Directory_Walker", "ManagedJPH_Constraint"]))
    @test da == ["Combo_as_Context" => "Combo_as_sn_Pad_Context",
                 "ConeConstraint_as_Constraint" => "ConeConstraint_as_JPH_Constraint",
                 "Constraint_as_NonCopyable" => "JPH_Constraint_as_NonCopyable",
                 "ManagedConstraint" => "ManagedJPH_Constraint", "ManagedWalker" => "Managedsn_Pad_Walker"]
    # A class nested in a split one keeps the name its functions carry.
    sd4 = Dict{String,Any}("llama_model::impl" => Dict{String,Any}("kind" => "struct", "bare_name" => "impl"),
                           "layer_dev" => Dict{String,Any}("kind" => "struct", "scopes" => ["llama_model::impl"]))
    @test _SN_W._nested_type_aliases(sd4, Set(["layer_dev", "llama_model_impl"]), _SN_W._sanitize_cpp_type_name,
                                     Set{String}()) == ["llama_model_impl_layer_dev" => "layer_dev"]

    # The old pick marked where the bare name stays its own entry gets no type alias.
    @test isempty(_SN_W._shared_name_aliases(sd2, Set(["ROOT_ELogLevel", "ELogLevel"]), _SN_W._sanitize_cpp_type_name,
                                             Set{String}()))

    # ROOT's shape: `EObjBits` had `kCanDelete` before the split; the newly
    # emitted `TObject_EStatusBits` repeats it. The old one keeps it bare.
    obj = _SN_W._PendingEnum("EObjBits", "C++ enum: EObjBits", "Cuint", ["kCanDelete" => 1, "kMustCleanup" => 8])
    tob = _SN_W._PendingEnum("TObject_EStatusBits", "C++ enum", "Cuint",
                             ["kCanDelete" => 1, "kMustCleanup" => 8, "kHasUUID" => 32])
    tcl = _SN_W._PendingEnum("TClass_EStatusBits", "C++ enum", "Cuint", ["kHasUUID" => 32, "kOwn" => 64])
    taken = Dict{String,Symbol}()
    (_, finals) = _SN_W._render_enum_chunks(Any[obj, tob], taken; fresh = Set(["TObject_EStatusBits"]))
    @test finals["EObjBits"] == ["kCanDelete", "kMustCleanup"]
    @test finals["TObject_EStatusBits"] == ["TObject_EStatusBits_kCanDelete", "TObject_EStatusBits_kMustCleanup", "kHasUUID"]
    # Negative: with nothing fresh, both move, as before the rule.
    (_, f0) = _SN_W._render_enum_chunks(Any[obj, tob], taken)
    @test f0["EObjBits"] == ["EObjBits_kCanDelete", "EObjBits_kMustCleanup"]
    # Owners all fresh: both move; one old among them keeps it.
    (_, f1) = _SN_W._render_enum_chunks(Any[tob, tcl], taken; fresh = Set(["TObject_EStatusBits", "TClass_EStatusBits"]))
    @test f1["TObject_EStatusBits"][3] == "TObject_EStatusBits_kHasUUID" && f1["TClass_EStatusBits"][1] == "TClass_EStatusBits_kHasUUID"
    (_, f2) = _SN_W._render_enum_chunks(Any[obj, tob, tcl], taken; fresh = Set(["TObject_EStatusBits"]))
    @test f2["TClass_EStatusBits"] == ["kHasUUID", "kOwn"] && f2["TObject_EStatusBits"][3] == "TObject_EStatusBits_kHasUUID"
    # Two old owners still move, as they did before the split; a taken name too.
    old2 = _SN_W._PendingEnum("EOld", "C++ enum", "Cuint", ["kCanDelete" => 1])
    (_, f3) = _SN_W._render_enum_chunks(Any[obj, old2, tcl], Dict{String,Symbol}("kOwn" => :function);
                                        fresh = Set(["TObject_EStatusBits"]))
    @test f3["EObjBits"] == ["EObjBits_kCanDelete", "kMustCleanup"] && f3["EOld"] == ["EOld_kCanDelete"]
    @test f3["TClass_EStatusBits"] == ["kHasUUID", "TClass_EStatusBits_kOwn"]

    # A kept enum's member that is prefixed now, and was then under the old name.
    la = _SN_W._legacy_enumerator_aliases(
        [("ROOT_ELogLevel", "ELogLevel", ["kUnset", "kInfo"], ["ROOT_ELogLevel_kUnset", "kInfo"]),
         ("sn_Pad_Mode", "sn_Pad_Mode", ["kShared"], ["sn_Pad_Mode_kShared"])],     # same name: nothing
        Set(["ROOT_ELogLevel_kUnset", "kInfo"]))
    @test la == ["ELogLevel_kUnset" => "ROOT_ELogLevel_kUnset"]
    @test isempty(_SN_W._legacy_enumerator_aliases([("A_E", "E", ["k"], ["A_E_k"])], Set(["E_k"])))
end
