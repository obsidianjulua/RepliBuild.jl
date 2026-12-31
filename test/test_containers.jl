#!/usr/bin/env julia
# test/test_containers.jl — a Julia collection where C++ takes or returns a
# container that is no array of plain data (2026-12-23).
#
#   * which types MAY be one is a name, or a library class's own declarations
#     (`FunctionGen.container_key`); whether a type is one, which kind and of what,
#     is the build's compiler's answer (`OwnershipUnit.CONTAINER_PREAMBLE`), read off
#     the unit's IR and filed in the metadata's `ownership`, `containers` and `parts`;
#   * what is inside one gets a row once the compiler has named it (`add_parts!`),
#     and a `std::vector` of objects is asked again as a container;
#   * the tree: the Julia type, its constants, what is not carried and why;
#   * Julia's own dispatch before and after, over every kind of argument: no call
#     that worked before reaches another C++ function or has two to choose from;
#   * the runtime (`CxxContainers`), with C functions made here: reading, building,
#     every element object ended once, writing back only after a return;
#   * with no `containers` in the metadata the wrapper is what it was.
#
# No toolchain. The live calls are devtests' test_containers_live.jl.
#
# Negative checks (2026-12-23), each undone:
#   * `_container_overload_positions` made to answer nothing (every position
#     `:free`): "Julia's dispatch, before and after" fails in 15 places;
#   * `_container_beside` made to answer `true` for an array beside a sequence,
#     `_ContainerContext.owners` and `_undecided_vectors` to answer nothing, and
#     `CxxObjects.overload` to answer 0: test_container_overloads_live.jl;
#   * `_construct!` made not to end its blocks: "objects are ended once" fails.

using Test
using RepliBuild

const _CT_W = RepliBuild.Wrapper
const _CT_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _CT_OU = RepliBuild.OwnershipUnit
const _CT_CC = RepliBuild.CxxContainers
const _CT_CO = RepliBuild.CxxObjects
const _CT_CA = RepliBuild.CxxArrays

const _CT_STR = "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >"

_ct_fn(mangled, dem, params; name = "f", ret = ("int", "Cint")) = Dict{String,Any}(
    "name" => name, "mangled" => mangled, "demangled" => dem, "class" => "", "is_method" => false,
    "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]),
    "parameters" => Any[Dict{String,Any}("name" => "a$i", "c_type" => c, "julia_type" => j) for (i, (c, j)) in enumerate(params)])

@testset "which types may be a container" begin
    key(c, abi = Dict{String,Any}()) = _CT_FG.container_key(c, abi)
    m = "map<int, int, std::less<int>, std::allocator<std::pair<const int, int> > >"
    @test key(m) == key("const $m&") == key("$m&&") == key("std::$m &") !== nothing || key("std::$m &") == "std::$m"
    for n in ("unordered_map<int, int>", "multimap<int, int>", "set<int>", "unordered_multiset<int>", "deque<int>", "list<int>",
              "forward_list<int>", "optional<int>", "variant<int, double>")
        @test key(n) == n
    end
    # A pointer, an array, text, a view, a list of initial values, a smart pointer, and
    # a pair or a tuple standing alone.
    for n in ("$m*", "$m**", "vector<int>", "array<int, 2>", "span<int>", "basic_string<char>", "initializer_list<int>",
              "shared_ptr<int>", "pair<int, int>", "tuple<int>", "int", "my_map<int>")
        @test key(n) === nothing
    end
    # A class of the library's, by what it declares.
    row(s; acc = "public") = Dict{String,Any}("symbol" => s, "accessibility" => acc)
    with(rows...) = Dict{String,Any}("Bag" => Dict{String,Any}("methods" => Any[rows...]),
                                     "One<int>" => Dict{String,Any}("methods" => Any[rows...]))
    b, e = row("_ZNK3lib3Bag5beginEv"), row("_ZNK3lib3Bag3endEv")
    @test key("const Bag&", with(b, e)) == "Bag"
    @test key("Bag", with(b)) === nothing                          # no end
    @test key("Bag", with(b, row("_ZNK3lib3Bag3endEv"; acc = "private"))) === nothing
    @test key("Bag", with(row("_ZNK3lib3Bag9has_valueEv"), row("_ZNKR3lib3Bag5valueEv"))) == "Bag"
    @test key("Bag", with(row("_ZNK3lib3Bag9has_valueEv"), row("_ZNK3lib3BagdeEv"))) == "Bag"
    @test key("Bag", with(row("_ZNK3lib3Bag9has_valueEv"))) === nothing
    # `index()` is asked of a template's instance alone.
    @test key("Bag", with(row("_ZNK3lib3Bag5indexEv"))) === nothing
    @test key("One<int>", with(row("_ZNK3lib3OneIiE5indexEv"))) == "One<int>"
    @test _CT_FG.list_tuple_element("initializer_list<std::pair<int, int> >") == "pair<int, int>"
    @test _CT_FG.list_tuple_element("initializer_list<int>") === nothing
end

@testset "the plan: a row per type" begin
    m = "map<int, int>"
    fns = Any[_ct_fn("_Zf1", "lib::f(std::map<int, int> const&)", [("const $m&", "Ref{Any}")]),
              _ct_fn("_Zf2", "lib::g(std::map<int, int>&)", [("$m&", "Ref{Any}")]),
              _ct_fn("_Zf3", "lib::p(std::deque<int>*)", [("deque<int>*", "Ptr{Cvoid}")]),
              _ct_fn("_Zf4", "lib::l(std::initializer_list<std::pair<int, int> >)", [("initializer_list<std::pair<int, int> >", "Any")])]
    c = _CT_OU.plan(fns, Dict{String,Any}(), Dict{String,Any}(); demangle = _ -> nothing)["candidates"]
    maps = [r for r in c if r["key"] == m]
    @test !isempty(maps) && all(r -> r["container"] && r["container_only"] && r["container_key"] == m, maps)
    @test any(r -> r["expr"] == "std::map<int, int>" && "<map>" in r["headers"], maps)
    @test all(r -> _CT_OU.row_kind(r) === :container && !("<memory>" in r["headers"]), maps)
    # One a pointer alone names is asked about, for its maker (test_pointed_containers.jl).
    @test Set(r["expr"] for r in c if r["key"] == "deque<int>") == Set(["std::deque<int>"])
    pairs = [r for r in c if r["key"] == "pair<int, int>"]
    @test !isempty(pairs) && all(r -> r["container"] && r["container_only"], pairs)
    @test _CT_OU.row_helpers(maps[1]) == ("end", "copy", "move", "ctrwhere", "ctrmake", "ctrassign", "ctrdata", "ctrfind")
end

_ct_row(id, expr; kw...) = merge(Dict{String,Any}("id" => id, "key" => expr, "expr" => "std::" * expr, "headers" => String[],
                                                  "from" => "parameter 1 of f", "container" => true, "container_only" => true,
                                                  "container_key" => expr, "c_type" => expr, "ret" => false, "bytes" => nothing),
                                 Dict{String,Any}(String(k) => v for (k, v) in kw))

@testset "the unit's text" begin
    text = _CT_OU.unit_text(["<map>"], [_ct_row(3, "map<int, int>")])
    @test occursin("\nRB_OWN_CTR_ROW(3, std::map<int, int>)", text)
    @test occursin("ctr_facts<n, $(_CT_OU.CONTAINER_VERSION), ", text)
    @test collect(values(_CT_OU.row_of_line(text))) == [3]
    @test [m.match for m in eachmatch(r"#include <[^>]*>", _CT_OU.CONTAINER_PREAMBLE)] == ["#include <cstddef>", "#include <iterator>"]
    # Only a unit with such a row has the block, and nothing of it is outside the
    # namespace the extraction keeps out of the library's functions.
    @test !occursin("ctr_", _CT_OU.unit_text(String[], [Dict{String,Any}("id" => 0, "expr" => "T", "from" => "x")]))
    @test [m.captures[1] for m in eachmatch(r"^namespace (\w+)"m, _CT_OU.CONTAINER_PREAMBLE)] == ["replibuild_force", "ctr_get"]
    @test _CT_OU.CONTAINER_VERSION == _CT_CC.CONVENTION && _CT_OU.CONTAINER_VERSION in _CT_CC.SERVED
end

# The IR a compiled unit states its rows' facts with, as clang writes it: per row
# (id, kind, flags, parts as (class, size, align, kind), the mangled types).
function _ct_ir(rows; arrays = [])
    io = IOBuffer()
    l(n) = "Ly$(n)E"
    head(id, helpers) = begin
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9own_factsI$(l(id))$(l(48))$(l(8))$(l(7))EEvv() {")
        foreach(h -> println(io, "define dso_local i32 @replibuild_own_$(h)_$(id)(ptr %0) {"), helpers)
    end
    for (id, kind, flags, parts, types) in rows
        head(id, _CT_OU.row_helpers(Dict{String,Any}("container" => true)))
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9ctr_factsI$(l(id))$(l(_CT_OU.CONTAINER_VERSION))NS_9ctr_codesIJ",
                l(kind), l(flags), (l(x) for p in parts for x in p)..., "EEEEEvv() {")
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9ctr_typesI$(l(id))NS_8ctr_listIJ$(join(types))EEEEEvv() {")
    end
    for (id, flags, codes, leaf) in arrays
        head(id, ("end", "copy", "move", "arrmake", "arrdata"))
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9arr_factsI$(l(id))$(l(1))$(l(flags))NS_9arr_codesIJ", l.(codes)..., "EEEEEvv() {")
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force8arr_leafI$(l(id))$(leaf)EEvv() {")
    end
    path = tempname() * ".ll"
    write(path, String(take!(io)))
    return path
end

@testset "what the compiler said, read back, and rows for what is inside" begin
    # A map from int to a class of the library's, and one of vectors of ints.
    ir = _ct_ir([(1, 3, 3, [(1, 4, 4, 2), (5, 16, 8, 12)], ["N3lib1ME", "i", "N3lib3TagE"]),
                 (2, 1, 1, [(3, 24, 8, 12)], ["N3lib1QE", "N3lib1VE"]),
                 (3, 0, 0, [], [])];
                arrays = [(4, 0x03, [1, 16, 8, 12], "N3lib3TagE"), (5, 0x13, [1, 4, 4, 2], "i")])
    f = _CT_OU.ctr_facts(ir)
    @test (f[1].version, f[1].kind, f[1].flags) == (_CT_OU.CONTAINER_VERSION, 3, 3) && f[3].kind == 0
    @test f[1].parts == [(class = 1, size = 4, align = 4, kind = 2), (class = 5, size = 16, align = 8, kind = 12)]
    @test _CT_OU.ctr_types(ir) == Dict(1 => ["lib::M", "int", "lib::Tag"], 2 => ["lib::Q", "lib::V"])
    vec(id, name) = Dict{String,Any}("id" => id, "key" => name, "expr" => "std::$name", "headers" => String[], "from" => "x", "c_type" => name,
                                     "array" => true, "array_only" => true, "array_key" => name, "ret" => false, "bytes" => nothing)
    rows = Dict{String,Any}[_ct_row(1, "map<int, lib::Tag>"), _ct_row(2, "list<lib::V>"), _ct_row(3, "stack<int>"),
                            vec(4, "vector<lib::Tag>"), vec(5, "vector<int>")]
    @test _CT_OU.add_parts!(rows, ir)
    # The vector of objects is a container; the one of ints stays an array.
    @test _CT_OU.row_kind(rows[4]) === :container && rows[4]["container_key"] == "vector<lib::Tag>" && rows[4]["container_only"]
    @test _CT_OU.row_kind(rows[5]) === :array
    more = rows[6:end]
    @test [(r["id"], r["part_name"], _CT_OU.row_kind(r)) for r in more] == [(6, "lib::Tag", :plain), (7, "lib::V", :array)]
    @test more[1]["expr"] == "typename replibuild_force::ctr_part<2, std::map<int, lib::Tag>>::type"
    # Asked again of the same answers there is nothing to add: a type has one row.
    @test !_CT_OU.add_parts!(rows, ir)
    # A row that does not compile as a container is tried as an object where one
    # crosses by value or is inside another, and not where it was asked alone.
    three = Dict{String,Any}[_ct_row(1, "A"; container_only = false), _ct_row(2, "B"), _ct_row(3, "C"; part_name = "C")]
    @test _CT_OU.demote_containers!(three, Dict(1 => "no", 2 => "no", 3 => "no"))
    @test _CT_OU.row_kind.(three) == [:plain, :container, :plain]
    @test !_CT_OU.demote_containers!(three, Dict(2 => "no"))
    # A unit with no such row is never compiled twice for this.
    @test !_CT_OU.add_parts!(Dict{String,Any}[Dict{String,Any}("id" => 1, "key" => "T")], ir)

    plan = _CT_OU.checked!(Dict{String,Any}("rows" => Any[_ct_row(1, "map<int, lib::Tag>"), _ct_row(3, "stack<int>")],
                                            "skipped" => Dict{String,Any}[]), ir)
    @test [r["id"] for r in plan["rows"]] == [1]
    part = Dict{String,Any}("id" => 6, "key" => "p", "part_name" => "lib::Tag", "size" => 16, "align" => 8, "flags" => 7, "from" => "x")
    push!(plan["rows"], part)
    meta = _CT_OU.metadata(plan, Dict{String,Any}(), Dict{String,Any}())
    m = meta["containers"]["map<int, lib::Tag>"]
    @test (m["form"], m["builds"], m["assigns"], m["type"], m["size"]) == ("map", true, true, "lib::M", 48)
    @test (m["where_symbol"], m["make_symbol"], m["assign_symbol"]) ==
          ("replibuild_own_ctrwhere_1", "replibuild_own_ctrmake_1", "replibuild_own_ctrassign_1")
    @test [p["type"] for p in m["parts"]] == ["int", "lib::Tag"]
    @test meta["parts"]["lib::Tag"]["copy_symbol"] == "replibuild_own_copy_6" && isempty(meta["types"])
    @test only(meta["not_containers"]) == Dict("key" => "stack<int>", "reason" => _CT_OU.NOT_A_CONTAINER)
    none = _CT_OU.metadata(Dict{String,Any}("rows" => Any[], "skipped" => Any[]), Dict{String,Any}(), Dict{String,Any}())
    @test !any(k -> haskey(none, k), ("containers", "parts", "not_containers"))
    rm(ir)
end

# ── What the metadata says of one ────────────────────────────────────────────
_ct_kind(id; size = 48, align = 8, ends = true, copy = true) = Dict{String,Any}(
    "size" => size, "align" => align, "ends" => ends, "copy" => copy, "move" => true, "bitwise" => false, "from" => "x",
    "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id", "move_symbol" => "replibuild_own_move_$id")
_ct_part(class, type; size = 4, align = 4, kind = 2) =
    Dict{String,Any}("class" => class, "size" => size, "align" => align, "kind" => kind, "type" => type)
const _CT_INT = _ct_part(1, "int")
const _CT_DBL = _ct_part(1, "double"; size = 8, align = 8, kind = 4)
const _CT_TXT = _ct_part(2, _CT_STR; size = 32, align = 8, kind = 12)
_ct_entry(id, form, type, parts...; builds = true, version = 1, kw...) = merge!(_ct_kind(id; kw...), Dict{String,Any}(
    "version" => version, "form" => form, "builds" => builds, "assigns" => true, "type" => type, "parts" => Any[parts...],
    "where_symbol" => "replibuild_own_ctrwhere_$id", "make_symbol" => "replibuild_own_ctrmake_$id", "assign_symbol" => "replibuild_own_ctrassign_$id"))
_ct_array(id; leaf = _ct_part(0, "int")) = merge!(_ct_kind(id; size = 24), Dict{String,Any}(
    "version" => 1, "make_symbol" => "replibuild_own_arrmake_$id", "data_symbol" => "replibuild_own_arrdata_$id", "builds" => true,
    "view" => false, "text" => false, "plain" => true, "writes" => false, "depth" => 1, "strides" => Any[], "leaf" => leaf))

function _ct_ctx(containers; parts = Dict{String,Any}(), types = Dict{String,Any}(), skipped = Dict{String,String}(),
                 structs = Dict{String,Any}(), value_struct = _ -> false, enum_name = (_, _) -> nothing)
    _CT_W._ContainerContext(containers, parts, types, skipped, structs, value_struct, enum_name, Dict{Int,Any}(), Dict{Int,Any}())
end

@testset "the tree: what a type is in Julia, and why one is nothing" begin
    plan(e; kw...) = _CT_W._container_plan("k", _ct_ctx(Dict{String,Any}("k" => e); kw...))
    types(e; kw...) = (p = plan(e; kw...); (p.jtype, p.rtype, p.vector))
    @test types(_ct_entry(1, "map", "std::map<S, int>", _CT_TXT, _CT_INT)) ==
          ("Dict{String, Int32}", "Dict{String, Int32}", "AbstractDict{<:AbstractString, Int32}")
    @test types(_ct_entry(1, "set", "std::set<int>", _CT_INT)) == ("Set{Int32}", "Set{Int32}", "AbstractSet{Int32}")
    @test types(_ct_entry(1, "multimap", "std::multimap<int, double>", _CT_INT, _CT_DBL))[1] == "Vector{Pair{Int32, Cdouble}}"
    @test types(_ct_entry(1, "optional", "std::optional<int>", _CT_INT)) ==
          ("RepliBuild.CxxContainers.Opt{Int32}", "Union{Nothing, Int32}", "Union{Nothing, Int32}")
    @test types(_ct_entry(1, "variant", "std::variant<int, S>", _CT_INT, _CT_TXT))[1:2] ==
          ("RepliBuild.CxxContainers.OneOf{Tuple{Int32, String}}", "Union{Int32, String}")
    empty = _ct_part(1, "std::monostate"; size = 1, align = 1, kind = 11)
    @test types(_ct_entry(1, "variant", "std::variant<E, int>", empty, _CT_INT))[2] == "Union{Nothing, Int32}"
    # What is inside: an array, a container, an object, an enum.
    inner = _ct_entry(2, "map", "std::map<int, V>", _CT_INT, _ct_part(3, "std::vector<int>"; size = 24, align = 8, kind = 12))
    outer = _ct_entry(1, "optional", "std::optional<M>", _ct_part(4, "std::map<int, V>"; size = 48, align = 8, kind = 12))
    ctx = _ct_ctx(Dict{String,Any}("k" => outer); parts = Dict{String,Any}("std::map<int, V>" => inner, "std::vector<int>" => _ct_array(3)))
    p = _CT_W._container_plan("k", ctx)
    @test p.jtype == "RepliBuild.CxxContainers.Opt{Dict{Int32, Vector{Int32}}}" && p.builds
    text = _CT_W._container_chunk("f(_RB_CTR_1)", ctx.nodes)
    @test [parse(Int, m.captures[1]) for m in eachmatch(r"\nconst _RB_CTR_(\d+) = ", text)] == [2, 1]       # what is inside comes first
    @test occursin("Shape(_RB_OWN_2, 1, :map, (RepliBuild.CxxContainers.Plain(4), _RB_ARR_3)", text)
    @test occursin("Shape(_RB_OWN_1, 1, :optional, (_RB_CTR_2,)", text)
    @test _CT_W._container_chunk("nothing", ctx.nodes) == ""
    @test sort([k.id for k in p.node.kinds]) == [1, 2, 3] && haskey(ctx.arrays, 3)
    tag = _ct_part(5, "lib::Tag"; size = 16, align = 8, kind = 12)
    tags = _ct_entry(1, "range", "std::vector<lib::Tag>", tag)
    @test types(tags; parts = Dict{String,Any}("lib::Tag" => _ct_kind(4; size = 16)))[1] == "Vector{RepliBuild.CxxObjects.Owned{NTuple{16, UInt8}}}"
    structs = Dict{String,Any}("Tag" => Dict{String,Any}("byte_size" => "0x10"))
    # ...with the kind the type has where a function returns it by value.
    q = plan(tags; parts = Dict{String,Any}("lib::Tag" => _ct_kind(4; size = 16)), types = Dict{String,Any}("Tag" => _ct_kind(9; size = 16)),
             structs, value_struct = ==("Tag"))
    @test q.jtype == "Vector{RepliBuild.CxxObjects.Owned{Tag}}" && 9 in [k.id for k in q.node.kinds] && !(4 in [k.id for k in q.node.kinds])
    color = _ct_part(1, "lib::Color"; kind = 8)
    @test types(_ct_entry(1, "set", "std::set<C>", color); enum_name = (t, n) -> t == "lib::Color" && n == 4 ? "Color" : nothing)[1] == "Set{Color}"
    @test types(_ct_entry(1, "set", "std::set<C>", color))[1] == "Set{Int32}"

    why(e; kw...) = (p = plan(e; kw...); p isa String ? p : "nothing refused")
    @test occursin("which C++ cannot copy", why(tags; parts = Dict{String,Any}("lib::Tag" => _ct_kind(4; size = 16, copy = false))))
    @test occursin("which the build has no functions for: does not compile", why(tags;
        skipped = Dict(_CT_OU._part_key("lib::Tag") => "does not compile")))
    @test occursin("cannot be built from its elements", why(_ct_entry(1, "range", "lib::Scene", _CT_INT; builds = false)))
    @test plan(_ct_entry(1, "range", "lib::Bag", _CT_INT)) isa NamedTuple                    # the library's own, built from them
    @test plan(_ct_entry(1, "range", "std::X", _CT_INT; builds = false)).builds === false     # read, never built
    @test occursin("follow convention 7", why(_ct_entry(1, "set", "std::set<int>", _CT_INT; version = 7)))
    @test occursin("alignment above 16", why(_ct_entry(1, "set", "std::set<A>", _ct_part(1, "A"; size = 32, align = 32, kind = 12))))
    @test occursin("no Julia type is", why(_ct_entry(1, "set", "std::set<long double>", _ct_part(1, "long double"; size = 16, align = 16, kind = 4))))
    @test _CT_W._container_plan("other", _ct_ctx(Dict{String,Any}())) === nothing
    # A container of itself is what it holds by value: a held copy.
    self = _ct_entry(1, "map", "lib::J", _CT_TXT, _ct_part(4, "lib::J"; size = 48, align = 8, kind = 12))
    @test types(self; parts = Dict{String,Any}("lib::J" => self))[1] == "Dict{String, RepliBuild.CxxObjects.Owned{NTuple{48, UInt8}}}"
end

# ── Overloads ────────────────────────────────────────────────────────────────

const _CT_VEC = "vector<int, std::allocator<int> >"
_ct_ref(t) = ("const $t&", "Ref{$t}")
const _CT_IS = "basic_istream<char, std::char_traits<char> >"
const _CT_P = Dict(
    :mapi => _ct_ref("map<S, int>"), :mapd => _ct_ref("map<S, double>"), :mapw => ("map<S, int>&", "Ref{map<S, int>}"),
    :set => _ct_ref("set<int>"), :deque => _ct_ref("deque<int>"), :dequed => _ct_ref("deque<double>"),
    :opti => _ct_ref("optional<int>"), :opts => _ct_ref("optional<S>"), :optd => _ct_ref("optional<double>"), :var => _ct_ref("variant<int, S>"),
    :vec => _ct_ref(_CT_VEC), :intp => ("const int*", "Ptr{Cint}"), :void => ("const void*", "Ptr{Cvoid}"), :text => ("const char*", "Ptr{UInt8}"),
    :int => ("int", "Cint"), :double => ("double", "Cdouble"),
    :bytes => _ct_ref("deque<char>"), :ubytes => _ct_ref("vector<unsigned char, std::allocator<unsigned char> >"),
    :in => ("$_CT_IS&", "Ref{$_CT_IS}"))
const _CT_CONTAINERS = (:mapi, :mapd, :mapw, :set, :deque, :dequed, :opti, :opts, :optd, :var, :bytes)
const _CT_SETS = [
    "alone" => [[:mapi]], "maps" => [[:mapi], [:mapd]], "forms" => [[:mapi], [:set], [:deque]], "seqs" => [[:deque], [:dequed]],
    "vector" => [[:deque], [:vec]], "setvec" => [[:set], [:vec]], "intp" => [[:deque], [:intp]], "dintp" => [[:dequed], [:intp]],
    "void" => [[:deque], [:void]], "mapvoid" => [[:mapi], [:void]], "optint" => [[:opti], [:int]], "opttext" => [[:opts], [:text]],
    "optother" => [[:opti], [:text]], "opts" => [[:opti], [:optd]], "varint" => [[:var], [:int]], "second" => [[:mapi, :int], [:mapi, :double]],
    "stream" => [[:bytes], [:in]], "ustream" => [[:ubytes], [:in]], "streamopt" => [[:opts], [:in]], "streammap" => [[:mapi], [:in]],
    "crossed" => [[:mapi, :vec], [:vec, :mapi]], "both" => [[:mapi, :intp], [:set, :intp]],
    # A sequence beside a `std::vector` of other elements, alone, with a `const char*`
    # that has the vector's bytes, and with a map; and two arrays.
    "dvec" => [[:dequed], [:vec]], "dbytes" => [[:dequed], [:ubytes], [:text]], "dall" => [[:dequed], [:vec], [:ubytes], [:mapi], [:int]],
    "arrays" => [[:vec], [:ubytes]]]
# An address says nothing of which container it is of, and calls neither: beside a map, a
# set or a deque it went to the array's function, whose position was the narrower one.
const _CT_NOW_REFUSED = [("dvec", "Ptr{Cvoid}"), ("vector", "Ptr{Cvoid}"), ("setvec", "Ptr{Cvoid}")]

function _ct_wrapper(containers::Bool)
    fns = Any[]
    for (name, members) in _CT_SETS, (i, ps) in enumerate(members)
        push!(fns, _ct_fn("_Z$(length(name))$(name)_$(i)_$(join(ps, '_'))", "$(name)($(join((p === :in ? "std::istream&" : _CT_P[p][1] for p in ps), ", ")))",
                          [_CT_P[p] for p in ps]; name = String(name)))
    end
    byref(n) = Dict{String,Any}("byte_size" => n, "pass" => "reference", "scope" => "std")
    entries = Dict{String,Any}(
        "map<S, int>" => _ct_entry(1, "map", "std::map<S, int>", _CT_TXT, _CT_INT), "map<S, double>" => _ct_entry(2, "map", "std::map<S, double>", _CT_TXT, _CT_DBL),
        "set<int>" => _ct_entry(3, "set", "std::set<int>", _CT_INT), "deque<int>" => _ct_entry(4, "range", "std::deque<int>", _CT_INT; size = 80),
        "deque<double>" => _ct_entry(5, "range", "std::deque<double>", _CT_DBL; size = 80),
        "optional<int>" => _ct_entry(6, "optional", "std::optional<int>", _CT_INT; size = 8), "optional<S>" => _ct_entry(7, "optional", "std::optional<S>", _CT_TXT; size = 40),
        "optional<double>" => _ct_entry(8, "optional", "std::optional<double>", _CT_DBL; size = 16),
        "deque<char>" => _ct_entry(10, "range", "std::deque<char>", _ct_part(1, "char"; size = 1, align = 1, kind = 13); size = 80),
        "variant<int, S>" => _ct_entry(9, "variant", "std::variant<int, S>", _CT_INT, _CT_TXT; size = 40))
    abi = Dict{String,Any}(k => byref(string("0x", string(e["size"]; base = 16))) for (k, e) in entries)
    abi[_CT_VEC] = abi[_CT_P[:ubytes][1][7:end-1]] = byref("0x18")
    own = Dict{String,Any}("skipped" => Any[], "types" => Dict{String,Any}(), "arrays" => Dict{String,Any}(_CT_VEC => _ct_array(20),
        _CT_P[:ubytes][1][7:end-1] => _ct_array(21; leaf = _ct_part(0, "unsigned char"; size = 1, align = 1, kind = 3))))
    if containers
        own["containers"] = entries
        # ...and the stream a Julia `IO` is taken for (test_streams.jl).
        own["streams"] = Dict{String,Any}("std::istream" => merge!(Dict{String,Any}("id" => 30, "version" => 1, "input" => true),
            Dict{String,Any}("$(k)_symbol" => "replibuild_own_strm$(k)_30" for k in ("new", "base", "data", "clear", "end"))))
    end
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "ct"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))
    meta = Dict{String,Any}("functions" => fns, "globals" => Dict{String,Any}(), "struct_definitions" => Dict{String,Any}(), "record_abi" => abi,
                            "ownership" => own)
    res = redirect_stdout(devnull) do
        _CT_W.generate_introspective_module_cpp(cfg, lib, meta, "Ct", _CT_W.create_type_registry(cfg), true)
    end
    return res isa Tuple ? String(first(res)) : String(res)
end

# Every overload of the wrapper as a method that says which one ran.
function _ct_methods(code)
    mod = Module()
    Core.eval(mod, :(const RepliBuild = $RepliBuild))
    tags = Dict{Method,Symbol}()
    sigs = Dict{String,String}()
    for m in eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\nfunction (\w+)\(([^\n]*)\)(?:::[^\n]+)?\n", code)
        (sym, name, sig) = String.(m.captures)
        for t in eachmatch(r"\b(?:map|set|deque|optional|variant|vector|basic_istream)_\w+", sig)
            isdefined(mod, Symbol(t.match)) || Core.eval(mod, :(struct $(Symbol(t.match)) end))
        end
        f = Core.eval(mod, Meta.parse("$name($sig) = nothing"))
        foreach(d -> get!(tags, d, Symbol(sym)), Base.invokelatest(methods, f))
        sigs[sym] = sig
    end
    # ...and the refusals of what two of them would both take.
    for m in eachmatch(r"\(`_dedup_method_chunks`\)\.\nfunction (\w+)\(([^\n]*)\)\n", code)
        n = Symbol(m.captures[1])
        before = isdefined(mod, n) ? Set(Base.invokelatest(methods, Base.invokelatest(getfield, mod, n))) : Set{Method}()
        f = Core.eval(mod, Meta.parse("$n($(m.captures[2])) = nothing"))
        foreach(d -> d in before || get!(tags, d, :REFUSED), Base.invokelatest(methods, f))
    end
    return (mod, sigs, tags)
end
function _ct_call(tags, @nospecialize(f), args::Vector{Any})
    f === nothing && return :NONE                     # every overload refused: one signature for all
    T = Tuple{Any[typeof(x) for x in args]...}
    m = try Base.invokelatest(which, f, T) catch; nothing end
    m === nothing || return tags[m]
    return any(d -> Tuple{typeof(f),fieldtypes(T)...} <: d.sig, Base.invokelatest(methods, f)) ? :AMBIGUOUS : :NONE
end
function _ct_values()
    held(n) = _CT_CO.born!(_CT_CO.Owned{NTuple{n,UInt8}}(_CT_CO.Kind("T", n, 8, false, true, true, "e", "c", "m")))
    Pair{String,Any}["Dict{String,Cint}" => Dict{String,Cint}("a" => 1), "Dict{String,Int}" => Dict("a" => 1), "Dict{String,Cdouble}" => Dict("a" => 1.5),
        "Set{Cint}" => Set(Cint[1]), "Set{Int}" => Set([1]), "Vector{Cint}" => Cint[1], "Vector{Int}" => [1], "Vector{Cdouble}" => [1.5],
        "Vector{UInt8}" => UInt8[1, 0], "a range" => 1:2, "a tuple" => (1, 2), "pairs" => ["a" => 1], "a string" => "abc", "Int" => 3, "Cint" => Cint(3),
        "Cdouble" => 2.5, "nothing" => nothing, "Ptr{Cvoid}" => Ptr{Cvoid}(8), "Ptr{Cint}" => Ptr{Cint}(8), "Ref{Cint}" => Ref(Cint(1)),
        "a held map" => held(48), "a held deque" => held(80), "a held vector" => held(24), "a Ref of a held map" => Ref(held(48)), "an IO" => IOBuffer(), "Vector{Cchar}" => Cchar[1],
        "Any[]" => Any[], "Union{}[]" => Union{}[], "Vector{Real}" => Real[1]]
end
# Whether what a position did before took `x`, asked of the runtime itself.
function _ct_took(p::Symbol, x)
    ok(f) = try f(); true catch; false end
    ptr(P) = ok(() -> RepliBuild.JITManager.pointer_arg(P, x))
    if p === :dequed
        # (As its body asks, which names the type: a number's `Ref` is none, and an
        # object of another size is another type's.)
        o = x isa Base.RefValue{<:_CT_CO.Owned} ? x[] : x
        o isa _CT_CO.Owned && sizeof(typeof(o).parameters[1]) != 80 && return false
        return ptr(Ptr{RepliBuild.JITManager.Declared{Symbol("deque<double>")}})
    end
    return p === :ubytes ? (x isa AbstractVector ? ok(() -> _CT_CA._converted(UInt8, x)) : ptr(Ptr{RepliBuild.JITManager.Opaque})) :
           p === :vec ? (x isa AbstractVector ? ok(() -> _CT_CA._converted(Cint, x)) : ptr(Ptr{RepliBuild.JITManager.Opaque})) :
           p === :intp ? ptr(Ptr{Cint}) : p === :void ? ptr(Ptr{Cvoid}) : p === :text ? ptr(Cstring) : p === :int ? x isa Integer :
           p === :double ? x isa Cdouble : ptr(Ptr{RepliBuild.JITManager.Opaque})
end

@testset "Julia's dispatch, before and after" begin
    (before, bsigs, btags) = _ct_methods(_ct_wrapper(false))
    (after, asigs, atags) = _ct_methods(_ct_wrapper(true))
    @test length(asigs) >= length(bsigs) >= 25
    params = Dict("_Z$(length(n))$(n)_$(i)_$(join(ps, '_'))" => ps for (n, ms) in _CT_SETS for (i, ps) in enumerate(ms))
    vs = _ct_values()
    table = Dict{Tuple{String,String},Symbol}()
    (calls, kept, gained) = (0, 0, 0)
    for (name, members) in _CT_SETS
        arity = length(members[1])
        found(m) = Base.invokelatest(() -> isdefined(m, Symbol(name)) ? getfield(m, Symbol(name)) : nothing)
        (fb, fa) = (found(before), found(after))
        for idx in Iterators.product(ntuple(_ -> eachindex(vs), arity)...)
            calls += 1
            args = Any[vs[i].second for i in idx]
            what = join((vs[i].first for i in idx), ", ")
            (b, a) = (_ct_call(btags, fb, args), _ct_call(atags, fa, args))
            table[(name, what)] = a
            # A call that reached a function which took what it was given reaches the
            # same one, and never two.
            if haskey(params, String(b)) && haskey(bsigs, String(b)) && all(k -> _ct_took(params[String(b)][k], args[k]), 1:arity)
                (name, what) in _CT_NOW_REFUSED && (@test a === :REFUSED; continue)
                kept += 1
                a === b || @test (name, what, b) == (name, what, a)
            end
            a !== b && !(a in (:AMBIGUOUS, :NONE, :REFUSED)) && (gained += 1)
        end
    end
    println("  dispatch: $calls calls asked, $kept worked before and go where they went, $gained reach a function they did not")
    @test calls == sum(length(vs)^length(ms[1]) for (_, ms) in _CT_SETS)
    @test (kept, gained) > (100, 0) && gained > 40
    tag(name, i) = i isa Symbol ? i : Symbol(only(k for k in keys(params) if startswith(k, "_Z$(length(name))$(name)_$(i)_")))
    for (name, what, to) in (
            ("alone", "Dict{String,Int}", 1), ("alone", "pairs", 1),
            ("maps", "Dict{String,Cint}", 1), ("maps", "Dict{String,Cdouble}", 2),
            ("forms", "Dict{String,Cint}", 1), ("forms", "Set{Cint}", 2), ("forms", "Vector{Cint}", 3),
            ("seqs", "Vector{Cint}", 1), ("seqs", "Vector{Cdouble}", 2),
            ("vector", "Vector{Cint}", 2), ("vector", "a held vector", 2),
            ("setvec", "Set{Cint}", 1), ("setvec", "Vector{Cint}", 2),
            ("intp", "Vector{Cint}", 2), ("intp", "Ptr{Cint}", 2), ("dintp", "Vector{Cint}", 2), ("dintp", "Vector{Cdouble}", 1),
            ("void", "Vector{Cint}", 2), ("mapvoid", "Dict{String,Cint}", 2), ("mapvoid", "Ptr{Cvoid}", 2),
            ("optint", "Int", 2), ("optint", "Cint", 2), ("opttext", "a string", 2), ("optother", "a string", 2), ("optother", "Cint", 1),
            ("optother", "nothing", 1), ("opts", "Cint", 1), ("opts", "Cdouble", 2), ("opts", "nothing", :REFUSED), ("varint", "Int", 2),
            # Beside an input stream: bytes and text are the container's, an IO the stream's.
            ("stream", "Vector{UInt8}", 1), ("stream", "Vector{Cchar}", 1), ("stream", "an IO", 2),
            ("ustream", "Vector{UInt8}", 1), ("ustream", "an IO", 2),
            ("streamopt", "a string", 1), ("streamopt", "nothing", 1), ("streamopt", "an IO", 2),
            ("streammap", "Dict{String,Cint}", 1), ("streammap", "an IO", 2),
            ("second", "Dict{String,Cint}, Int", 1), ("second", "Dict{String,Int}, Cdouble", 2),
            ("crossed", "Dict{String,Cint}, Vector{Cint}", 1), ("crossed", "Vector{Cint}, Dict{String,Cint}", 2),
            ("both", "Dict{String,Cint}, Ptr{Cint}", 1), ("both", "Set{Cint}, Ptr{Cint}", 2),
            # What says nothing of which container it is calls neither, and never
            # the one Julia would take for the more specific: an untyped pointer,
            # and an object held as bytes of a size two of them have.
            ("maps", "Ptr{Cvoid}", :REFUSED), ("maps", "a held map", :REFUSED), ("maps", "a Ref of a held map", :REFUSED),
            ("forms", "Ptr{Cvoid}", :REFUSED), ("forms", "a held map", :REFUSED), ("forms", "a held deque", 3),
            ("dvec", "Vector{Cdouble}", 1), ("dvec", "Vector{Cint}", 2), ("dvec", "Vector{Int}", :NONE), ("dvec", "Ptr{Cvoid}", :REFUSED),
            ("dvec", "Ptr{Cint}", 1), ("dvec", "a held deque", 1), ("dvec", "a held vector", 2),
            ("vector", "Ptr{Cvoid}", :REFUSED), ("setvec", "Ptr{Cvoid}", :REFUSED),
            # An element type that picks neither of two sequences; with one there is nothing to pick.
            ("dvec", "Any[]", :REFUSED), ("dvec", "Union{}[]", :REFUSED), ("dvec", "Vector{Real}", :REFUSED),
            ("dbytes", "Any[]", :REFUSED), ("dall", "Any[]", :REFUSED), ("dall", "Vector{Real}", :REFUSED), ("arrays", "Any[]", :REFUSED),
            ("seqs", "Any[]", :REFUSED), ("alone", "Any[]", 1), ("setvec", "Any[]", 1),
            # (The bytes are the `const char*`'s, as they were; the array keeps its own objects.)
            ("dbytes", "Vector{Cdouble}", 1), ("dbytes", "Vector{UInt8}", 3), ("dbytes", "a string", 3), ("dbytes", "a held vector", 2),
            ("dbytes", "a held deque", 1), ("dbytes", "Ptr{Cvoid}", :REFUSED), ("dbytes", "Vector{Cint}", :NONE),
            ("dall", "Vector{Cdouble}", 1), ("dall", "Vector{Cint}", 2), ("dall", "Vector{UInt8}", 3), ("dall", "Dict{String,Cint}", 4),
            ("dall", "Int", 5), ("dall", "a held vector", :REFUSED), ("dall", "Ptr{Cvoid}", :REFUSED),
            ("arrays", "Vector{Cint}", 1), ("arrays", "Vector{UInt8}", 2), ("arrays", "a held vector", :REFUSED), ("arrays", "Ptr{Cvoid}", :REFUSED),
            ("setvec", "a held vector", 2), ("seqs", "a held deque", :REFUSED),
            ("crossed", "Ptr{Cvoid}, Ptr{Cvoid}", :REFUSED), ("both", "Ptr{Cvoid}, Ptr{Cint}", :REFUSED))
        @test (name, what, table[(name, what)]) == (name, what, tag(name, to))
    end
end

@testset "whether a value may be of both types" begin
    meet = _CT_W._types_meet
    held = "RepliBuild.CxxObjects.Owned{Cell}"
    for (a, b, want) in (("AbstractVector{Cint}", "AbstractVector{Int32}", true), ("AbstractVector{Int32}", "AbstractVector{UInt8}", false),
                         ("AbstractVector{<:Union{$held, Cell}}", "AbstractVector{UInt8}", false),
                         ("AbstractVector{<:Union{$held, Cell}}", "AbstractVector{Cell}", true),
                         ("AbstractVector{<:Union{Nothing, Int32}}", "AbstractVector{Int32}", true),
                         ("AbstractVector{<:AbstractVector{Int32}}", "AbstractVector{<:AbstractVector{Int32}}", true),
                         ("AbstractVector{<:AbstractDict{<:AbstractString, Int32}}", "AbstractVector{<:AbstractDict{<:AbstractString, Float64}}", false),
                         ("AbstractVector{<:AbstractString}", "AbstractVector{<:AbstractString}", true), ("AbstractSet{Int32}", "AbstractVector{Int32}", false))
        @test (a, b, meet(a, b)) == (a, b, want) && meet(b, a) == want
    end
end

@testset "a held object says which function it is for" begin
    kind(n) = _CT_CO.Kind(n, 24, 8, false, true, true, "e", "c", "m")
    held(n) = _CT_CO.born!(_CT_CO.Owned{NTuple{24,UInt8}}(kind(n)))
    (ints, cells) = ("vector<int, std::allocator<int> >", "vector<co::Cell, std::allocator<co::Cell> >")
    to(x, takes...) = _CT_CO.overload((x,), map(t -> (t,), takes))
    @test (to(held(ints), cells, ints), to(held(cells), cells, ints)) == (2, 1)
    @test to(held("std::vector<int>"), cells, ints) == 2                       # one type, spelled another way
    @test (to(Ref(held(cells)), cells, ints), to(_CT_CO.move(held(cells)), cells, ints)) == (1, 1)
    @test to(held("vector<double, std::allocator<double> >"), cells, ints) == 0
    @test to(held(ints), ints, ints) == 0                                      # two it fits: neither
    @test all(x -> to(x, cells, ints) == 0, (C_NULL, ntuple(_ -> 0x00, 24), Ref(ntuple(_ -> 0x00, 24)), [1]))
    @test _CT_CO.overload((held(ints), held(cells)), ((ints, ints), (ints, cells))) == 2
    @test _CT_CO.overload((held(ints), C_NULL), ((ints, ints), (ints, cells))) == 0
end

@testset "the wrapper's text" begin
    (old, new) = (_ct_wrapper(false), _ct_wrapper(true))
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(new).args)
    @test !occursin("CxxContainers", old)
    body(code, sym) = String(match(Regex("- Mangled symbol: `$sym`\n\"\"\"\n(function .*?\nend\n)", "s"), code).captures[1])
    b = body(new, "_Z5alone_1_mapi")
    @test startswith(b, "function alone(a1::Any)")
    @test !occursin("given(", b)                                              # it took anything before
    @test occursin("_rb_c1 = RepliBuild.CxxContainers.container_arg(Dict{String, Int32}, NTuple{48, UInt8}, _RB_CTR_1, ", b)
    @test occursin("GC.@preserve _rb_c1 ", b) && occursin(" finally RepliBuild.CxxObjects.settle!(_rb_c1) end)", b)
    # A position that takes no Julia value is what it was, to the byte.
    @test body(new, "_Z6vector_1_deque") == body(old, "_Z6vector_1_deque")
    @test body(new, "_Z6vector_2_vec") == body(old, "_Z6vector_2_vec")
    @test occursin("const _RB_CTR_1 = RepliBuild.CxxContainers.Shape(_RB_OWN_1, 1, :map, (RepliBuild.CxxContainers.Text(), RepliBuild.CxxContainers.Plain(4)), ", new)
    @test !occursin("_RB_CTR_7", body(new, "_Z7opttext_1_opts"))              # text goes to `const char*`
    # Beside a stream's overload each has its own body.
    @test occursin("_RB_CTR_10", body(new, "_Z6stream_1_bytes")) && occursin("CxxStreams.stream_arg(", body(new, "_Z6stream_2_in"))
end

# ── The runtime ──────────────────────────────────────────────────────────────

# Standing in for the build's functions. A "container" is one word: the number of
# an entry here that holds each element's parts, as C++ would, and their addresses.
# An object is two words, a value and its own address.
mutable struct _CTObject; words::Vector{Vector{UInt}}; memory::Vector{Any}; which::Int; end
const _CT_ALL = Dict{Int,_CTObject}()
const _CT_NEXT = Ref(0)
const _CT_LIVE = Set{Ptr{Cvoid}}()
const _CT_LOG = Tuple{Symbol,Int}[]
const _CT_TEXTS = Ref{Vector{Bool}}([false])          # which parts are text
const _CT_SIZES = Ref{Vector{Int}}([4])               # the others' sizes
const _CT_LOSE = Ref(false)                           # the container that forgets an element
function _ct_make(d::Ptr{Cvoid}, cols::Ptr{_CT_CC.Column}, n::Csize_t, which::Csize_t)::Cint
    o = _CTObject([], [], Int(which))
    for i in 0:Int(n)-1
        ws = UInt[]
        for (k, text) in enumerate(_CT_TEXTS[])
            c = unsafe_load(cols, k)
            p = c.p + i * c.stride
            if text
                cell = unsafe_load(Ptr{_CT_CA.In}(p))
                s = copy(unsafe_wrap(Array, Ptr{UInt8}(cell.p), Int(cell.n)))
                push!(o.memory, s)
                append!(ws, UInt[UInt(pointer(s)), length(s)])
            else
                s = copy(unsafe_wrap(Array, Ptr{UInt8}(p), _CT_SIZES[][k]))
                push!(o.memory, s)
                push!(ws, UInt(pointer(s)))
            end
        end
        push!(o.words, ws)
    end
    _CT_LOSE[] && return Cint(3)
    _CT_ALL[_CT_NEXT[] += 1] = o
    unsafe_store!(Ptr{Int}(d), _CT_NEXT[])
    return Cint(0)
end
function _ct_where(o::Ptr{Cvoid}, out::Ptr{UInt}, cap::Csize_t)::Clonglong
    x = _CT_ALL[unsafe_load(Ptr{Int}(o))]
    at = 0
    for w in Iterators.flatten(x.words)
        at < cap && unsafe_store!(out, w, at + 1)
        at += 1
    end
    return x.which > 0 ? Clonglong(x.which) : Clonglong(length(x.words))
end
_ct_end(p::Ptr{Cvoid})::Cvoid = (push!(_CT_LOG, (:gone, unsafe_load(Ptr{Int}(p)))); delete!(_CT_ALL, unsafe_load(Ptr{Int}(p))); nothing)
_ct_objcopy(d::Ptr{Cvoid}, s::Ptr{Cvoid})::Cint =
    (v = unsafe_load(Ptr{Int}(s)); v < 0 && return Cint(1); unsafe_store!(Ptr{Int}(d), v); push!(_CT_LIVE, d); push!(_CT_LOG, (:copy, v)); Cint(0))
_ct_objend(p::Ptr{Cvoid})::Cvoid = (push!(_CT_LOG, (p in _CT_LIVE ? :end : :twice, unsafe_load(Ptr{Int}(p)))); delete!(_CT_LIVE, p); nothing)

function _ct_shape(form, parts...; texts, sizes)
    k = _CT_CO.Kind("T", 8, 8, true, true, true, "e", "c", "m")
    k.ender = @cfunction(_ct_end, Cvoid, (Ptr{Cvoid},))
    k.process = _CT_CO._PROCESS[]
    s = _CT_CC.Shape(k, 1, form, parts, "w", "m", "a", "lib")
    s.finder = @cfunction(_ct_where, Clonglong, (Ptr{Cvoid}, Ptr{UInt}, Csize_t))
    s.maker = @cfunction(_ct_make, Cint, (Ptr{Cvoid}, Ptr{_CT_CC.Column}, Csize_t, Csize_t))
    s.process = _CT_CO._PROCESS[]
    (_CT_TEXTS[], _CT_SIZES[]) = (texts, sizes)
    return s
end
const _CT_B = NTuple{8,UInt8}
_ct_arg(J, s, x) = _CT_CC.container_arg(J, _CT_B, s, Ptr{RepliBuild.JITManager.Opaque}, false, x)
# What a call given `x` finds, read back as the return of one is.
function _ct_through(J, s, x)
    a = _ct_arg(J, s, x)
    r = GC.@preserve a _CT_CC.read(J, s, a.ptr)
    _CT_CO.settle!(a)
    return r
end

@testset "the runtime: values both ways" begin
    (P, T) = (_CT_CC.Plain, _CT_CC.Text)
    m = _ct_shape(:map, T(), P(4); texts = [true, false], sizes = [0, 4])
    D = Dict{String,Int32}
    @test _ct_through(D, m, Dict("a" => 1, "" => 2)) == D("a" => 1, "" => 2)
    @test _ct_through(D, m, D()) == D()
    @test _ct_through(D, m, ["a" => 1, ("b", 2), "a" => 3]) == D("a" => 3, "b" => 2)        # what `Dict` makes of them
    big = Dict(string(i) => i for i in 1:500)
    @test _ct_through(D, m, big) == big                                                        # more than the first buffer holds
    @test _ct_through(D, m, Ref(Dict("a" => 1))) == D("a" => 1)
    @test_throws InexactError _ct_arg(D, m, Dict("a" => 2^40))
    @test_throws ArgumentError _ct_arg(D, m, Dict(1 => 1))
    @test_throws ArgumentError _ct_arg(D, m, [1, 2])
    @test isempty(_CT_ALL)
    s = _ct_shape(:set, P(4); texts = [false], sizes = [4])
    @test _ct_through(Set{Int32}, s, [3, 1, 3]) == Set(Int32[1, 3])
    r = _ct_shape(:range, P(8); texts = [false], sizes = [8])
    @test _ct_through(Vector{Float64}, r, (i / 2 for i in 1:3)) == [0.5, 1.0, 1.5]
    mm = _ct_shape(:multimap, P(4), P(8); texts = [false, false], sizes = [4, 8])
    @test _ct_through(Vector{Pair{Int32,Float64}}, mm, [2 => 1, 1 => 2, 2 => 1]) == Pair{Int32,Float64}[2 => 1.0, 1 => 2.0, 2 => 1.0]
    o = _ct_shape(:optional, T(); texts = [true], sizes = [0])
    O = _CT_CC.Opt{String}
    @test _ct_through(O, o, "x") == "x" && _ct_through(O, o, nothing) === nothing && _ct_through(O, o, Some("y")) == "y"
    @test _CT_CC.valuetype(Dict{String,_CT_CC.Opt{_CT_CC.OneOf{Tuple{Int32,String}}}}) == Dict{String,Union{Nothing,Int32,String}}
    # The wrapper and the library disagree: an error, not a wrong read.
    @test_throws ErrorException _ct_arg(Dict{String,Int64}, m, Dict("a" => 1))
    @test_throws ErrorException _ct_arg(Vector{Int32}, m, [1])
    @test_throws ArgumentError _CT_CC.read(D, m, C_NULL)
    # An object the position took before goes as it did.
    @test _ct_arg(D, m, Ptr{Cvoid}(16)).ptr == Ptr{Cvoid}(16)
    @test _ct_arg(D, m, Ptr{Cvoid}(16)).temp === nothing
    # The object is asked what it holds: one that lost an element was not passed.
    _CT_LOSE[] = true
    (_CT_TEXTS[], _CT_SIZES[]) = ([true, false], [0, 4])
    e = try _ct_arg(D, m, Dict("a" => 1)); nothing catch err; err end
    @test e isa ArgumentError && occursin("two of them are equal to C++", e.msg)
    (_CT_TEXTS[], _CT_SIZES[]) = ([false], [8])
    e = try _ct_arg(Vector{Float64}, r, [1.0]); nothing catch err; err end
    @test e isa ErrorException && occursin("does not hold them", e.msg)
    _CT_LOSE[] = false
    @test isempty(_CT_ALL)
end

@testset "the runtime: which alternative" begin
    v(T, x) = _CT_CC._alternative(T, _CT_CC.Shape(_CT_CO.Kind("V", 8, 8, true, true, true, "e", "c", "m"), 1, :variant,
        Any[t === String ? _CT_CC.Text() : _CT_CC.Plain(max(sizeof(t), 1)) for t in fieldtypes(T)], "w", "m", "a", "lib"), x)
    T = Tuple{Nothing,Int32,Float64,String,Bool}
    @test [v(T, x) for x in (nothing, 1, Int32(1), 1.5, 1.5f0, "s", true)] == [1, 2, 2, 3, 3, 4, 5]
    @test v(Tuple{Int32,Int64}, 1) == 2                              # exactly one
    @test v(Tuple{Float64}, 1) == 1                                   # an integer where only a float is
    @test_throws ArgumentError v(Tuple{Int32,Int64}, 0x1)             # C++ would not choose either
    @test_throws ArgumentError v(Tuple{Int32,String}, 1.5)
end

@testset "the runtime: objects are ended once" begin
    k = _CT_CO.Kind("lib::Tag", 16, 8, true, true, true, "e", "c", "m")
    k.ender = @cfunction(_ct_objend, Cvoid, (Ptr{Cvoid},))
    k.copier = @cfunction(_ct_objcopy, Cint, (Ptr{Cvoid}, Ptr{Cvoid}))
    k.process = _CT_CO._PROCESS[]
    T2 = Tuple{Int,Int}
    tag(v) = (o = _CT_CO.Owned{T2}(k); GC.@preserve o unsafe_store!(Ptr{Int}(pointer_from_objref(o)), v);
              push!(_CT_LIVE, pointer_from_objref(o)); _CT_CO.live!(o))
    s = _ct_shape(:range, _CT_CC.Held(k); texts = [false], sizes = [16])
    J = Vector{_CT_CO.Owned{T2}}
    (a, b, bad) = (tag(1), tag(2), tag(-1))
    empty!(_CT_LOG)
    arg = _ct_arg(J, s, [a, b])
    @test _CT_LOG == [(:copy, 1), (:copy, 2), (:end, 2), (:end, 1)]     # copied in, moved from, ended, last first
    @test length(_CT_LIVE) == 3
    empty!(_CT_LOG)
    got = GC.@preserve arg _CT_CC.read(J, s, arg.ptr)
    @test got isa J && [unsafe_load(Ptr{Int}(_CT_CO.address(o))) for o in got] == [1, 2]
    @test length(_CT_LIVE) == 5
    foreach(_CT_CO.release!, got)
    foreach(_CT_CO.release!, got)
    @test count(==((:end, 1)), _CT_LOG) == 1 && !any(x -> x[1] === :twice, _CT_LOG)
    _CT_CO.settle!(arg)
    # An element that cannot be made: the ones before it are ended, no object is left.
    empty!(_CT_LOG)
    @test_throws ErrorException _ct_arg(J, s, [a, b, bad])
    @test _CT_LOG == [(:copy, 1), (:copy, 2), (:end, 2), (:end, 1)] && isempty(_CT_ALL)
    # A later copy that throws while reading ends the copies before it.
    ids = _CTObject([UInt[UInt(_CT_CO.address(x))] for x in (a, b, bad)], [], 0)
    _CT_ALL[_CT_NEXT[] += 1] = ids
    empty!(_CT_LOG)
    r = Ref(_CT_NEXT[])
    @test_throws ErrorException GC.@preserve r _CT_CC.read(J, s, Base.unsafe_convert(Ptr{Int}, r))
    @test _CT_LOG == [(:copy, 1), (:copy, 2), (:end, 2), (:end, 1)] && length(_CT_LIVE) == 3
    delete!(_CT_ALL, r[])
    foreach(_CT_CO.release!, (a, b, bad))
    @test isempty(_CT_LIVE)
end

@testset "the runtime: what the library writes" begin
    s = _ct_shape(:map, _CT_CC.Text(), _CT_CC.Plain(4); texts = [true, false], sizes = [0, 4])
    J = Dict{String,Int32}
    inout(x) = _CT_CC.container_inout(J, _CT_B, s, Ptr{RepliBuild.JITManager.Opaque}, x)
    # The call: another object where the one it was given is.
    function write_there(a, new)
        b = _ct_arg(J, s, new)
        GC.@preserve a b begin
            (i, j) = (unsafe_load(Ptr{Int}(a.ptr)), unsafe_load(Ptr{Int}(b.ptr)))
            (_CT_ALL[i], _CT_ALL[j]) = (_CT_ALL[j], _CT_ALL[i])
        end
        _CT_CO.settle!(b)
        return :result
    end
    for d in (J("a" => 1), Dict{String,Int}("a" => 1), Dict{String,Any}("a" => 1))
        a = inout(d)
        @test d["a"] == 1
        @test _CT_CC.written!(a, write_there(a, Dict("b" => 2))) === :result
        _CT_CC.settle!(a)
        @test d == Dict("b" => 2)
    end
    # A call that throws writes nothing back, and what was built is ended.
    d = J("a" => 1)
    a = inout(d)
    @test_throws ErrorException try _CT_CC.written!(a, (write_there(a, Dict("b" => 2)); error("thrown"))) finally _CT_CC.settle!(a) end
    @test d == J("a" => 1) && isempty(_CT_ALL)
    # A result that does not fit the caller's own types leaves it as it was.
    d = Dict{String,Int8}("a" => 1)
    a = inout(d)
    @test_throws InexactError _CT_CC.written!(a, write_there(a, Dict("b" => 1000)))
    _CT_CC.settle!(a)
    @test d == Dict{String,Int8}("a" => 1)
    e = try inout(["a" => 1]); nothing catch err; err end
    @test e isa ArgumentError && occursin("has to be a `Dict`", e.msg)
    @test inout(Ptr{Cvoid}(16)).target === nothing
    # A position that named its type refuses what it had no method for, now that it is
    # `::Any`: an address of something else would be read as the container.
    o = _ct_shape(:optional, _CT_CC.Plain(4); texts = [false], sizes = [4])
    given(x) = _CT_CC.given(Ref{Tuple{Int32,Bool}}, _CT_CC.Opt{Int32}, _CT_B, o, x)
    for x in (5, nothing, Some(5), Ref(Cint(5)), Ref{Union{Nothing,Int32}}(nothing), Ref((Int32(1), true)), Ptr{Tuple{Int32,Bool}}(8))
        @test given(x) === x
    end
    for x in (Ref(2.5), Ptr{Cvoid}(8), Ptr{Cdouble}(8), Ref("x"))
        @test_throws ArgumentError given(x)
    end
    # Beside other functions of its name a map takes a dictionary, and nothing else
    # that could be made into one.
    @test _CT_CC.formed(s, d) === d && _CT_CC.formed(s, Ptr{Cvoid}(16)) == Ptr{Cvoid}(16)
    @test_throws ArgumentError _CT_CC.formed(s, ["a" => 1])
    d = J()
    @test_throws ArgumentError _CT_CC.distinct_outputs(d, d)
    @test_throws ArgumentError _CT_CC.distinct_outputs(Ref(d), [1], d)
    @test _CT_CC.distinct_outputs(d, J(), Int[], Int[]) === nothing
    @test isempty(_CT_ALL)
end

@testset "an enum element of a contiguous array" begin
    a = _ct_array(1; leaf = _ct_part(0, "lib::Color"; kind = 8))
    plan(enum_name) = _CT_W._array_plan("vector<lib::Color>", Dict{String,Any}("vector<lib::Color>" => a), Dict{String,Any}(); enum_name)
    with = plan((t, n) -> t == "lib::Color" && n == 4 ? "Color" : nothing)
    @test (with.jtype, with.vector, with.integers) == ("Vector{Color}", "AbstractVector{Color}", "AbstractVector{Int32}")
    without = plan((_, _) -> nothing)
    @test (without.jtype, without.vector, without.integers) == ("Vector{Int32}", "AbstractVector{Int32}", nothing)
    # A strict position still takes the integers, but where another overload has them.
    @test occursin("AbstractVector{Color}, AbstractVector{Int32}, ", _CT_W._array_strict(with, "Ptr{Cvoid}"))
    @test !occursin("Int32", _CT_W._array_strict(with, "Ptr{Cvoid}"; integers = false))
    emitted = Dict("Color" => "Cint", "Small" => "UInt8")
    structs = Dict{String,Any}("__enum__Color" => Dict{String,Any}(), "__enum__Two" => Dict{String,Any}("conflict" => true))
    name(t, n) = _CT_W._enum_julia_name(t, n, structs, j -> get(emitted, j, nothing))
    @test name("lib::Color", 4) == "Color" && name("lib::Color", 1) === nothing
    @test name("lib::Two", 4) === name("lib::Other", 4) === name(nothing, 4) === nothing
end
