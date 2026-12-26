#!/usr/bin/env julia
# test/test_variant_layout.jl — a standard record holding an empty record keeps
# its layout by value (2026-12-25).
#
# `std::variant<int, double>` by value and `std::span<const int, 3>` by value
# were refused as records whose layout is not in the DWARF, though it is. One
# part of each stopped the whole: the union with no member that ends variant's
# chain of unions (`_Variadic_union<true>`), which was not counted as empty for
# being a union, and the extent of a fixed-extent span, an empty record that is
# a member of a struct, where only a union's were left out. The same member
# stopped `std::pair<int, std::monostate>`, and in a library's own record
# (`struct { int x; std::monostate m; }`) the SysV classifier.
#
# Where a layout still cannot be assembled the build says which part stopped it
# and the refusal repeats that, with no advice to build with a flag that changes
# nothing.
#
# The DWARF is of two kinds. The test writes the shape clang 23 gives for
# libstdc++ 16 (bases through typedefs, the index a typedef), in GNU readelf's
# format. fixtures/variant_owned.gcc10.readelf.txt is clang's own, for the C++17
# mode of an older libstdc++ (14 and before), where the union inside a variant
# that is not plain data is plain itself: read as the union's question and not
# the variant's, `variant<int, Owner>` got a layout there and nowhere else
# (test/tools/gen_variant_dwarf_fixture.jl).
# No toolchain needed. test_variant_value_live.jl calls the real thing.
#
# Negative checks (2026-12-25), each undone:
#   * a union never counted as empty (`record_facts`): every variant loses its layout;
#   * `holds_nothing` true in a union alone: the span, the pair, `emptyfirst` and
#     the variant of a monostate lose theirs;
#   * the question asked of the record holding the union instead of the one laid
#     out: only the vendored dump's testsets fail, in both orders;
#   * not asked at all: `variant<int, Owner>` gets a layout in every one, and in
#     test_containers_live.jl a held `variant<int, std::string, Tag>` is refused by value;
#   * no `empty` mark on a library record's member: `Marked` is refused.

using Test
using RepliBuild

const _VL_C  = RepliBuild.Compiler
const _VL_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _VL_W  = RepliBuild.Wrapper

# ── DIEs in readelf's format ─────────────────────────────────────────────────
# A node is `(tag, attrs, children)`; a value `Symbol` refers to the node whose
# `:id` it is, wherever that is in the dump.
_vl_node(tag, attrs...; kids = Any[]) = (tag, Any[attrs...], Any[kids...])

function _vl_dump(nodes)
    offs = Dict{Symbol,Int}()
    next = Ref(0x100)
    function assign((tag, attrs, kids))
        for (k, v) in attrs
            k === :id && (offs[v] = next[])
        end
        next[] += 0x10
        foreach(assign, kids)
        next[] += 0x10
    end
    foreach(assign, nodes)
    io = IOBuffer()
    println(io, "Contents of the .debug_info section:\n")
    println(io, "  Compilation Unit @ offset 0:")
    println(io, " <0><c>: Abbrev Number: 1 (DW_TAG_compile_unit)")
    println(io, "    <d>   DW_AT_producer    : (indirect string, offset: 0x0): clang version 23.1.5")
    println(io, "    <e>   DW_AT_language    : 33\t(C++14)")
    next[] = 0x100
    function render((tag, attrs, kids), depth)
        o = next[]
        next[] += 0x10
        println(io, " <$depth><$(string(o; base = 16))>: Abbrev Number: 1 (DW_TAG_$tag)")
        for (i, (k, v)) in enumerate(filter(a -> first(a) !== :id, attrs))
            val = v isa Symbol ? "<0x$(string(offs[v]; base = 16))>" :
                  k === :name ? "(indirect string, offset: 0x0): $v" : string(v)
            println(io, "    <$(string(o + i; base = 16))>   DW_AT_$(rpad(String(k), 16)): $val")
        end
        foreach(k -> render(k, depth + 1), kids)
        println(io, " <$(depth + 1)><$(string(next[]; base = 16))>: Abbrev Number: 0")
        next[] += 0x10
    end
    foreach(n -> render(n, 1), nodes)
    return String(take!(io))
end

const _VL_FILES = [Dict(1 => "/usr/include/c++/16/variant", 2 => "/work/lib.cpp")]
_vl_base(id, name, size, enc = "5\t(signed)") = _vl_node("base_type", :id => id, :name => name, :byte_size => size, :encoding => enc)
_vl_mem(name, type, off) = _vl_node("member", :name => name, :type => type, :data_member_location => off)
_vl_inh(type, off = 0; virtual = false) =
    _vl_node("inheritance", :type => type, :data_member_location => off, (virtual ? (:virtuality => "1\t(virtual)",) : ())...)
_vl_alias(id, name, type) = _vl_node("typedef", :id => id, :name => name, :type => type)
const _VL_BYVAL, _VL_BYREF = "5\t(pass by value)", "4\t(pass by reference)"
_vl_rec(id, name, size, parts...; tag = "structure_type", file = 1, pass = _VL_BYVAL) =
    _vl_node(tag, :id => id, :calling_convention => pass, :name => name, :byte_size => size, :decl_file => file;
             kids = Any[parts...])
_vl_fn(name, mangled, ret, params...) =
    _vl_node("subprogram", :low_pc => "0x1000", :high_pc => "0x10", :linkage_name => "(indirect string, offset: 0x0): $mangled",
             :name => name, :type => ret, :decl_file => 2, :external => 1;
             kids = Any[_vl_node("formal_parameter", :name => "p$i", :type => t) for (i, t) in enumerate(params)])

const _VL_U = "union_type"
# `std::variant<A, B>` as libstdc++ writes it, `last` being the union that ends the chain.
_vl_variant(id, (a, an, as), (b, bn, bs), size, index_at, pre; pass = _VL_BYVAL, last = _vl_rec(Symbol(pre, :end), "_Variadic_union<true>", 1; tag = _VL_U)) = Any[
    _vl_rec(id, "variant<$an, $bn>", size, _vl_inh(Symbol(pre, :vb)), _vl_inh(Symbol(pre, :ecm)); tag = "class_type", pass),
    _vl_rec(Symbol(pre, :ecm), "_Enable_copy_move<true, true, true, true, std::variant<$an, $bn> >", 1),
    _vl_rec(Symbol(pre, :vb), "_Variant_base<$an, $bn>", size, _vl_inh(Symbol(pre, :alias)); pass),
    _vl_alias(Symbol(pre, :alias), "_Move_assign_alias<$an, $bn>", Symbol(pre, :vs)),
    _vl_rec(Symbol(pre, :vs), "_Variant_storage<true, $an, $bn>", size,
            _vl_mem("_M_u", Symbol(pre, :u1), 0), _vl_mem("_M_index", Symbol(pre, :idx), index_at); pass),
    _vl_alias(Symbol(pre, :idx), "__index_type", :uchar),
    _vl_rec(Symbol(pre, :u1), "_Variadic_union<true, $an, $bn>", index_at,
            _vl_mem("_M_first", Symbol(pre, :ua), 0), _vl_mem("_M_rest", Symbol(pre, :u2), 0); tag = _VL_U, pass),
    _vl_rec(Symbol(pre, :u2), "_Variadic_union<true, $bn>", bs,
            _vl_mem("_M_first", Symbol(pre, :ub), 0), _vl_mem("_M_rest", Symbol(pre, :end), 0); tag = _VL_U, pass),
    last,
    _vl_rec(Symbol(pre, :ua), "_Uninitialized<$an, true>", as, _vl_mem("_M_storage", a, 0)),
    _vl_rec(Symbol(pre, :ub), "_Uninitialized<$bn, true>", bs, _vl_mem("_M_storage", b, 0)),
]

const _VL_SCALARS = Any[_vl_base(:int, "int", 4), _vl_base(:dbl, "double", 8, "4\t(float)"), _vl_base(:flt, "float", 4, "4\t(float)"),
                        _vl_base(:uchar, "unsigned char", 1, "8\t(unsigned char)")]
const _VL_STD = Any[
    _vl_variant(:id_t, (:int, "int", 4), (:dbl, "double", 8), 16, 8, :a_)...,
    _vl_variant(:fd_t, (:flt, "float", 4), (:dbl, "double", 8), 16, 8, :b_)...,
    _vl_variant(:mi_t, (:mono, "std::monostate", 1), (:int, "int", 4), 8, 4, :c_)...,
    # Not plain data: C++ passes it by its address.
    _vl_variant(:is_t, (:int, "int", 4), (:own, "Owner", 8), 16, 8, :d_; pass = _VL_BYREF)...,
    _vl_rec(:mono, "monostate", 1),
    _vl_rec(:span3, "span<int, 3UL>", 8, _vl_mem("_M_ptr", :intp, 0), _vl_mem("_M_extent", :ext, 0); tag = "class_type"),
    _vl_rec(:ext, "__extent_storage<3UL>", 1),
    _vl_rec(:pim, "pair<int, std::monostate>", 8, _vl_mem("first", :int, 0), _vl_mem("second", :mono, 4)),
    _vl_rec(:pif, "pair<int, Flag>", 8, _vl_mem("first", :int, 0), _vl_mem("second", :flag, 4)),
    _vl_rec(:mixed, "emptyfirst<double>", 16, _vl_mem("none", :mono, 0), _vl_mem("val", :dbl, 8)),
    # What still has no layout, and why: a virtual base, two deep.
    _vl_rec(:held, "outer<int>", 24, _vl_mem("n", :int, 0), _vl_mem("inner", :virt, 8)),
    _vl_rec(:virt, "inner<int>", 16, _vl_inh(:vroot; virtual = true), _vl_mem("k", :int, 8)),
    _vl_rec(:vroot, "vroot", 4, _vl_mem("r", :int, 0)),
    _vl_rec(:gone, "holder<int>", 8, _vl_mem("part", :decl, 0)),
    _vl_rec(:fnlike, "method_box<int>", 16, _vl_mem("_M_member_pointer", :ptm, 0)),
    _vl_node("structure_type", :id => :decl, :name => "only_declared", :declaration => 1),
]
const _VL_LIB = Any[
    _vl_node("pointer_type", :id => :intp, :type => :int),
    _vl_node("ptr_to_member_type", :id => :ptm, :type => :int, :containing_type => :flag),
    _vl_rec(:flag, "Flag", 1; file = 2),
    _vl_rec(:own, "Owner", 8, _vl_mem("p", :intp, 0); file = 2, pass = _VL_BYREF),
    _vl_rec(:marked, "Marked", 8, _vl_mem("x", :int, 0), _vl_mem("m", :mono, 4); file = 2),
    _vl_rec(:cell, "Cell", 24, _vl_mem("v", :id_t, 0), _vl_mem("tag", :int, 16); file = 2),
    (_vl_fn("take_$t", "_Z6take_$t", :int, t) for t in (:id_t, :fd_t, :mi_t, :is_t, :span3, :pim, :pif, :mixed, :held, :gone, :fnlike, :marked, :cell))...,
]

# In the order clang wrote it, and with every definition after what names it reversed.
_vl_parse(nodes) = _VL_C.parse_dwarf_dump(_vl_dump(nodes); file_tables = _VL_FILES)
_vl_orders() = (("in order", _vl_parse(Any[_VL_SCALARS; _vl_node("namespace", :name => "std"; kids = _VL_STD); _VL_LIB])),
                ("reversed", _vl_parse(Any[reverse(_VL_LIB); _vl_node("namespace", :name => "std"; kids = reverse(_VL_STD)); reverse(_VL_SCALARS)])))

_vl_layout(d) = [(m["name"], m["c_type"], m["offset"]) for m in d["members"]]
_vl_crossing(ctype, sd, abi) = _VL_FG.thunk_crossings(
    Dict{String,Any}("parameters" => Any[Dict{String,Any}("name" => "p", "c_type" => ctype, "julia_type" => "Any")],
                     "return_type" => Dict{String,Any}("c_type" => "void")), sd, abi; abi = :sysv)

@testset "A standard record that holds an empty record keeps its layout" begin
    for (order, parsed) in _vl_orders()
        (_, sd, _, _, abi) = parsed
        classes(k) = (v = _VL_FG.sysv_record_abi(k, sd); (v.kind, v.classes))
        @testset "$order" begin
            # ── variant: through its bases and the unions, the last of which is empty
            @test _vl_layout(sd["variant<int, double>"]) ==
                  [("_M_u", "_Variadic_union<true, int, double>", "0x0"), ("_M_index", "unsigned char", "0x8")]
            @test sd["variant<int, double>"]["toolchain"] == true
            @test _vl_layout(sd["_Variadic_union<true, double>"]) == [("_M_first", "_Uninitialized<double, true>", "0x0")]
            @test !haskey(sd, "_Variadic_union<true>")
            # clang: (i64, i8), (double, i8), and one i64.
            @test classes("variant<int, double>") == (:regs, [:int, :int])
            @test classes("variant<float, double>") == (:regs, [:sse, :int])
            @test classes("variant<std::monostate, int>") == (:regs, [:int])
            @test _vl_layout(sd["_Uninitialized<std::monostate, true>"]) == []

            # One that is not plain data stays C++'s own: no layout, by its address.
            @test !haskey(sd, "variant<int, Owner>")
            @test _vl_crossing("variant<int, Owner>", sd, abi).params[1][1] === :indirect
            @test _VL_FG.returned_std_function_bytes("variant<int, Owner>", abi) == 16

            # ── an empty record in a struct: over another member, after one, before one
            @test _vl_layout(sd["span<int, 3UL>"]) == [("_M_ptr", "int*", "0x0")]
            @test classes("span<int, 3UL>") == (:regs, [:int])
            @test _vl_layout(sd["pair<int, std::monostate>"]) == [("first", "int", "0x0")]
            @test classes("pair<int, std::monostate>") == (:regs, [:int])
            @test classes("emptyfirst<double>") == (:regs, [:none, :sse])
            # The library's own empty record keeps its name in a pair, as it did.
            @test _vl_layout(sd["pair<int, Flag>"]) == [("first", "int", "0x0"), ("second", "Flag", "0x4")]
            @test classes("pair<int, Flag>") == (:regs, [:int])

            # ── the library's records that hold them
            @test [get(m, "empty", false) for m in sd["Marked"]["members"]] == [false, true]
            @test classes("Marked") == (:regs, [:int])
            @test classes("Cell") == (:memory, Symbol[])
            for t in ("variant<int, double>", "variant<float, double>", "variant<std::monostate, int>", "span<int, 3UL>",
                      "pair<int, std::monostate>", "emptyfirst<double>", "Marked", "Cell")
                c = _vl_crossing(t, sd, abi)
                @test (t, c.trap, c.params[1][1]) == (t, nothing, :layout)
            end

            # ── what still has none says which part
            @test !haskey(sd, "outer<int>") && !haskey(sd, "holder<int>")
            @test abi["outer<int>"]["layout_stopped"] ==
                  "its member `inner` is a `inner<int>`, and of that `vroot` is a virtual base of it"
            @test abi["holder<int>"]["layout_stopped"] ==
                  "its member `part` is a `only_declared`, which this library's DWARF does not define"
            @test abi["method_box<int>"]["layout_stopped"] ==
                  "its member `_M_member_pointer` has a type RepliBuild does not read (a pointer to a member is one)"
            @test count(f -> haskey(f, "layout_stopped"), values(abi)) == 4      # and `variant<int, Owner>`
        end
    end
end

# The dump with every definition after what names it: the children of the unit and
# of each namespace, in reverse.
function _vl_reversed(text)
    lines = split(chomp(text), '\n')
    first_die = findfirst(l -> startswith(l, " <0>"), lines)
    head = r"^ <(\d+)><[0-9a-f]+>: Abbrev Number: (\d+)(?: \(DW_TAG_(\w+)\))?"
    # A block is a DIE with its attributes: (depth, tag or nothing, lines).
    blocks = Tuple{Int,Union{Nothing,String},Vector{String}}[]
    for l in lines[first_die:end]
        m = match(head, l)
        m === nothing ? push!(last(blocks)[3], l) :
            push!(blocks, (parse(Int, m.captures[1]), m.captures[3] === nothing ? nothing : String(m.captures[3]), String[l]))
    end
    out = String[]
    function put(i)                      # the DIE at `i` and its children; the index after them
        (depth, tag, ls) = blocks[i]
        append!(out, ls)
        groups, i = Vector{String}[], i + 1
        while i <= length(blocks) && blocks[i][1] > depth && blocks[i][2] !== nothing
            at = length(out)
            i = put(i)
            push!(groups, splice!(out, at+1:length(out)))
        end
        tag in ("compile_unit", "namespace") && reverse!(groups)
        foreach(g -> append!(out, g), groups)
        if i <= length(blocks) && blocks[i][2] === nothing && blocks[i][1] == depth + 1
            append!(out, blocks[i][3])
            i += 1
        end
        return i
    end
    @assert put(1) == length(blocks) + 1
    return join([lines[1:first_die-1]; out], '\n') * "\n"
end

@testset "whether it is plain data is the record's own answer, whatever its union is" begin
    dump = read(joinpath(@__DIR__, "fixtures", "variant_owned.gcc10.readelf.txt"), String)
    turned = _vl_reversed(dump)
    @test turned != dump && sort(split(turned, '\n')) == sort(split(dump, '\n'))
    files = [Dict(1 => "/usr/include/c++/10/variant", 2 => "/work/owned.cpp")]
    for (order, text) in (("in order", dump), ("reversed", turned))
        @testset "$order" begin
            (_, sd, _, _, abi) = _VL_C.parse_dwarf_dump(text; file_tables = files)
            # The shape the dump is here for: no `bool` on the union, and the one
            # inside a variant that is not plain is passed by value.
            @test occursin("_Variadic_union<int, vo::Owner>", text) && !occursin("_Variadic_union<false", text)
            num, own = "variant<int, double>", "variant<int, vo::Owner>"
            both = "pair<std::variant<int, double>, vo::Owner>"
            for k in (num, "optional<std::$num >", "pair<int, std::$num >")
                @test (k, get(get(sd, k, Dict()), "toolchain", false)) == (k, true)
                @test (k, _vl_crossing(k, sd, abi).trap) == (k, nothing)
            end
            @test _VL_FG.sysv_record_abi(num, sd).classes == [:int, :int]
            @test _vl_layout(sd[num])[1][2] == "_Variadic_union<int, double>"
            # Not plain data: no layout, for it or for a standard record around it,
            # nor for one passed by its address around a plain one.
            for k in (own, "optional<std::$own >", "pair<int, std::$own >", both)
                @test (k, haskey(sd, k), abi[k]["pass"]) == (k, false, "reference")
                @test (k, _vl_crossing(k, sd, abi).params[1][1]) == (k, :indirect)
                @test haskey(abi[k], "layout_stopped")
            end
            @test !any(k -> occursin("vo::Owner", k), keys(sd))
            @test _VL_FG.returned_std_function_bytes(own, abi) == 8
            @test abi[both]["layout_stopped"] == "C++ passes it by its address, and a part of it is an empty record"
            # A library's own record has its entry either way.
            @test _vl_layout(sd["HoldsOwn"]) == [("v", own, "0x0"), ("tag", "int", "0x8")]
            @test _vl_layout(sd["HoldsNum"]) == [("v", num, "0x0"), ("tag", "int", "0x10")]
        end
    end
end

@testset "the refusal names the part, and advises no flag that changes nothing" begin
    (_, sd, _, _, abi) = first(_vl_orders())[2]
    c = _vl_crossing("std::outer<int>", sd, abi)
    @test c.layout_trap === nothing && c.abi_trap === nothing
    @test c.unlaid_trap == "takes `std::outer<int>` by value, and its member `inner` is a `inner<int>`, " *
                           "and of that `vroot` is a virtual base of it"
    @test c.trap == c.unlaid_trap
    msg = _VL_W._thunk_trap_msg("take_held", "take_held(std::outer<int>)", c)
    @test occursin("cannot call 'take_held'", msg) && occursin(c.unlaid_trap, msg)
    @test !occursin("standalone-debug", msg) && !occursin("ctor-homing", msg)
    # One the DWARF does not define keeps the advice, which is right there.
    d = _vl_crossing("only_declared", sd, abi)
    @test d.unlaid_trap === nothing && d.layout_trap == "takes `only_declared` by value"
    @test occursin("-fstandalone-debug", _VL_W._thunk_trap_msg("f", "f(only_declared)", d))
    # A return through a hidden pointer says it the same way.
    ind = Dict{String,Any}("outer<int>" => merge(abi["outer<int>"], Dict{String,Any}("pass" => "reference")))
    r = _VL_FG.thunk_crossings(Dict{String,Any}("parameters" => Any[], "return_type" => Dict{String,Any}("c_type" => "outer<int>")),
                               sd, ind; abi = :sysv)
    @test r.layout_trap === nothing && occursin("its member `inner`", r.unlaid_trap)
end
