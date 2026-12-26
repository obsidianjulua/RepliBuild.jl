#!/usr/bin/env julia
# test/test_members.jl — the members of a live C++ object, read and written as Julia
# values (2026-12-23).
#
#   * what a member's type says about writing it is read off its DIE chain
#     (`Compiler._member_type_facts`), and never decides which definition is kept;
#   * which member types are asked about (`OwnershipUnit.member_kind`), one row per type:
#     a type a function names keeps its row and gets one function more, any other has a row
#     filed apart, so that no call changes for a member (`_add_member_rows!`, `metadata`);
#   * the unit's text and the facts of a cell, read back;
#   * the wrapper's lines: a form per member type, where each member is, what is refused
#     and why, and nothing for metadata from before;
#   * the runtime, with C functions made here: each form read and written, a wrong value or
#     a failed assignment leaving the member, every temporary ended once, a copied struct
#     refused.
#
# No toolchain. The live calls are devtests' test_members_live.jl.

using Test
using RepliBuild

const _MB_W = RepliBuild.Wrapper
const _MB_C = RepliBuild.Compiler
const _MB_OU = RepliBuild.OwnershipUnit
const _MB_CM = RepliBuild.CxxMembers
const _MB_CO = RepliBuild.CxxObjects
const _MB_CA = RepliBuild.CxxArrays
const _MB_CC = RepliBuild.CxxContainers
const _MB_SS = RepliBuild.StdStrings

const _MB_STR = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _MB_VEC = "vector<int, std::allocator<int> >"
const _MB_LAYOUT = Dict{String,Any}("char_type" => "char", "constructor" => "_ZC4", "constructor_bound" => true, "destructor" => "_ZD4Ev",
    "leaves" => Any[Dict{String,Any}("path" => "_M_dataplus._M_p", "offset" => 0, "size" => 8, "c_type" => "char*"),
                    Dict{String,Any}("path" => "_M_string_length", "offset" => 8, "size" => 8, "c_type" => "size_t")])
_mb_abi() = Dict{String,Any}(_MB_STR => Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "scope" => "std::__cxx11",
                                                         "string_layout" => deepcopy(_MB_LAYOUT)))
_mb_m(name, c, off, size; j = "Any", kw...) = merge!(Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j, "size" => size,
    "offset" => "0x" * string(off; base = 16)), Dict{String,Any}(String(k) => v for (k, v) in kw))
_mb_rec(size, members...; kw...) = merge!(Dict{String,Any}("kind" => "struct", "byte_size" => "0x" * string(size; base = 16), "scope" => "lib",
    "decl_files" => Any["/lib/lib.hpp"], "members" => Any[members...]), Dict{String,Any}(String(k) => v for (k, v) in kw))
_mb_std(name, c, off, size; kw...) = _mb_m(name, c, off, size; nontrivial = true, type_scope = "std", kw...)
_mb_text(name, off) = _mb_m(name, _MB_STR, off, 32; nontrivial = true, type_scope = "std::__cxx11")

@testset "what a member's type says about writing it" begin
    refs = Dict{String,Any}(
        "int" => Dict{String,Any}("kind" => "base", "name" => "int"),
        "cint" => Dict{String,Any}("kind" => "const", "target" => "int"),
        "td" => Dict{String,Any}("kind" => "typedef", "name" => "fixed_t", "target" => "cint"),
        "arr" => Dict{String,Any}("kind" => "array", "element_type" => "cint"),
        "ptr" => Dict{String,Any}("kind" => "pointer", "target" => "cint"),
        "cptr" => Dict{String,Any}("kind" => "const", "target" => "ptr"),
        "ref" => Dict{String,Any}("kind" => "reference", "target" => "int"),
        "ns" => Dict{String,Any}("kind" => "namespace", "name" => "std", "scope_parent" => nothing),
        "vec" => Dict{String,Any}("kind" => "class", "name" => "vector<int>", "byte_size" => "0x18", "calling_convention" => 4, "scope_parent" => "ns"),
        "vecs" => Dict{String,Any}("kind" => "array", "element_type" => "vec"),
        "pod" => Dict{String,Any}("kind" => "struct", "name" => "Pod", "byte_size" => "0x4", "calling_convention" => 5, "scope_parent" => nothing),
        "c_pod" => Dict{String,Any}("kind" => "struct", "name" => "Cpod", "byte_size" => "0x4", "scope_parent" => nothing),
        "decl" => Dict{String,Any}("kind" => "class", "name" => "Later", "declaration" => true, "scope_parent" => nothing))
    facts(r) = _MB_C._member_type_facts(r, refs)
    @test facts("int") == facts("ptr") == facts("pod") == facts("c_pod") == Dict{String,Any}()
    @test facts("cint") == facts("td") == facts("arr") == facts("cptr") == Dict{String,Any}("readonly" => "const")
    @test facts("ref") == Dict{String,Any}("readonly" => "reference")
    @test facts("vec") == facts("vecs") == Dict{String,Any}("nontrivial" => true, "type_scope" => "std")
    @test facts("decl") == Dict{String,Any}("nontrivial" => true)
    # They take no part in which of several definitions is kept.
    plain = _mb_m("a", "int", 0, 4)
    @test _MB_C._canonical_text(merge(plain, facts("vec"), facts("cint"))) == _MB_C._canonical_text(plain)
    @test _MB_C._canonical_text(merge(plain, Dict{String,Any}("alignment" => 8))) != _MB_C._canonical_text(plain)
end

@testset "which member types are asked about" begin
    row(s; acc = "public") = Dict{String,Any}("symbol" => s, "accessibility" => acc)
    cls(syms...) = Dict{String,Any}("methods" => Any[row(s) for s in syms])
    abi = merge!(_mb_abi(), Dict{String,Any}(
        "Bag" => cls("_ZNK3lib3Bag5beginEv", "_ZNK3lib3Bag3endEv"),
        "Gauge" => cls("_ZNK3lib5Gauge4loadEv", "_ZN3lib5Gauge5storeEd"),
        "Loads" => cls("_ZNK3lib5Loads4loadEv"),
        "Handle" => cls("_ZNK3lib6HandleptEv"),
        "Iter" => cls("_ZNK3lib4IterptEv", "_ZN3lib4IterppEv")))
    demangled = Dict("_ZNK3lib6HandleptEv" => "lib::Handle::operator->() const", "_ZNK3lib4IterptEv" => "lib::Iter::operator->() const")
    kind(c; kw...) = _MB_OU.member_kind(c, abi; demangle = s -> get(demangled, s, nothing), kw...)
    @test kind(_MB_STR) == kind("const $_MB_STR") == (:text, _MB_STR)
    @test kind("basic_string<char, T, A>") === nothing                      # no layout recorded
    @test kind("basic_string<wchar_t, std::char_traits<wchar_t>, std::allocator<wchar_t> >")[1] === :chars    # text of another kind
    @test kind(_MB_VEC) == (:array, _MB_VEC)
    @test kind("atomic<int>") == (:cell, "atomic<int>") && kind("Gauge") == (:cell, "Gauge") && kind("Loads") === nothing
    @test kind("map<int, int>") == (:container, "map<int, int>") && kind("Bag") == (:container, "Bag")
    @test kind("optional<int>"; nontrivial = false) == (:container, "optional<int>")
    @test kind("shared_ptr<lib::X>") == (:pointer, "shared_ptr<lib::X>") && kind("Handle") == (:pointer, "Handle")
    # An iterator has an `operator->` too: asked at the end of a range it may end the process.
    @test kind("Iter") === nothing && kind("Handle"; nontrivial = false) === nothing
    for c in ("int", "$_MB_VEC*", "$_MB_VEC&", "$(_MB_VEC)[2]", "Pod", "function<int (int)>", "")
        @test kind(c) === nothing
    end
end

_mb_structs() = Dict{String,Any}(
    "Model" => _mb_rec(0x100, _mb_m("id", "int", 0, 4; j = "Cint"), _mb_std("nums", _MB_VEC, 8, 24), _mb_std("table", "map<int, int>", 32, 48),
                       _mb_text("name", 80), _mb_std("count", "atomic<int>", 112, 4), _mb_std("owner", "shared_ptr<lib::X>", 120, 16),
                       _mb_m("other", "$_MB_VEC&", 136, 8; readonly = "reference"), _mb_std("again", _MB_VEC, 144, 24)),
    "Holder" => _mb_rec(24, _mb_std("nums", _MB_VEC, 0, 24); decl_files = Any["/lib/holder.hpp"]),
    "Own" => _mb_rec(24, _mb_m("v", _MB_VEC, 0, 24; nontrivial = true, type_scope = "lib")),
    "Lost" => _mb_rec(48, _mb_m("m", "set<int>", 0, 48; nontrivial = true)),
    "Local" => _mb_rec(48, _mb_std("m", "set<(anonymous namespace)::K>", 0, 48)),
    "Either" => _mb_rec(48, _mb_std("m", "list<int>", 0, 24); kind = "union"),
    "Theirs" => _mb_rec(48, _mb_std("m", "deque<int>", 0, 48)),
    "Impl" => _mb_rec(48, _mb_std("m", "multiset<int>", 0, 48); toolchain = true))

@testset "a row per type, and none for a call" begin
    plan(fns; kw...) = _MB_OU.plan(fns, _mb_structs(), _mb_abi(); demangle = _ -> nothing, kw...)
    p = plan(Any[]; elsewhere = Dict{String,Any}("Theirs" => Dict{String,Any}()))
    rows = Dict(r["member_key"] => r for r in p["candidates"])
    @test sort!(collect(keys(rows))) == sort!([_MB_VEC, "map<int, int>", _MB_STR, "atomic<int>", "shared_ptr<lib::X>"])
    @test all(r -> r["member_only"] && startswith(r["key"], "member "), values(rows))
    @test [r["id"] for r in p["candidates"]] == 0:4
    v = rows[_MB_VEC]
    # Named under the scope the member was read in, with the headers of the records that hold it alone.
    @test (v["expr"], v["bytes"], v["member_scope"]) == ("std::$_MB_VEC", 24, "std")
    @test "/lib/lib.hpp" in v["headers"] && "/lib/holder.hpp" in v["headers"] && !any(startswith("<"), v["headers"])
    @test rows[_MB_STR]["expr"] == "std::__cxx11::$_MB_STR"
    @test Dict(k => _MB_OU.row_kind(r) for (k, r) in rows) ==
          Dict(_MB_VEC => :array, "map<int, int>" => :container, _MB_STR => :seen, "atomic<int>" => :cell, "shared_ptr<lib::X>" => :pointer)
    @test _MB_OU.row_helpers(v) == ("end", "copy", "move", "arrmake", "arrdata", "setobj")
    @test _MB_OU.row_helpers(rows["map<int, int>"]) == ("end", "copy", "move", "ctrwhere", "ctrmake", "ctrassign", "ctrdata", "ctrfind")
    @test _MB_OU.row_helpers(rows[_MB_STR]) == ("settext",)
    @test _MB_OU.row_helpers(rows["atomic<int>"]) == ("cellload", "cellstore")
    @test _MB_OU.row_helpers(rows["shared_ptr<lib::X>"]) == ("ptr",)
    why = Dict(s["key"] => s["reason"] for s in p["skipped"])
    @test occursin("several C++ types", why["member $_MB_VEC"]) && occursin("`lib`", why["member $_MB_VEC"])
    @test occursin("scope its definition was read in is not known", why["member set<int>"])
    @test occursin("cannot be written", why["member set<(anonymous namespace)::K>"])
    @test length(why) == 3
    # A type a function takes keeps its candidates, marked; its kind and number are what they were.
    fn = Dict{String,Any}("name" => "f", "mangled" => "_Zf", "demangled" => "lib::f(std::$_MB_VEC const&)", "class" => "",
                          "return_type" => Dict{String,Any}("c_type" => "int"), "parameters" => Any[Dict{String,Any}("name" => "a", "c_type" => "const $_MB_VEC&")])
    q = plan(Any[fn])
    before = _MB_OU.plan(Any[fn], Dict{String,Any}(), _mb_abi(); demangle = _ -> nothing)["candidates"]
    mine = [r for r in q["candidates"] if r["key"] == _MB_VEC]
    strip_marks(r) = filter(kv -> !(first(kv) in ("member", "member_key", "member_scope", "headers")), r)
    @test !isempty(mine) && strip_marks.(mine) == strip_marks.(before) && all(r -> r["member"], mine)
    @test !any(r -> get(r, "member_only", false) == true && r["member_key"] == _MB_VEC, q["candidates"])
    # What a member adds is dropped first when the row does not compile.
    r = deepcopy(mine[1])
    @test _MB_OU.row_sets(r) === :object && _MB_OU.demote_containers!(Dict{String,Any}[r], Dict(Int(r["id"]) => "no")) && _MB_OU.row_sets(r) === nothing
    # ...and what the calls ask alone is the plan with nothing of a member's in it.
    bare = _MB_OU.without_members(q, "two headers clash")
    @test strip_marks.(bare["candidates"]) == strip_marks.(before) && !any(r -> haskey(r, "member"), bare["candidates"])
    @test all(k -> any(s -> s["key"] == "member $k" && occursin("two headers clash", s["reason"]), bare["skipped"]), ("map<int, int>", "atomic<int>"))
    # A library whose records hold none: nothing is asked.
    @test isempty(_MB_OU.plan(Any[], Dict{String,Any}("P" => _mb_rec(8, _mb_m("a", "int", 0, 4))), Dict{String,Any}(); demangle = _ -> nothing)["candidates"])
end

@testset "the unit's text, and what it states read back" begin
    rows = _MB_OU.plan(Any[], _mb_structs(), _mb_abi(); demangle = _ -> nothing, elsewhere = Dict{String,Any}("Theirs" => 1))["candidates"]
    text = _MB_OU.unit_text(["/lib/lib.hpp"], rows)
    id = Dict(r["member_key"] => Int(r["id"]) for r in rows)
    lines = split(text, '\n')
    for (macro_, key) in (("RB_OWN_ARRAY_ROW", _MB_VEC), ("RB_OWN_SETOBJ_ROW", _MB_VEC), ("RB_OWN_CTR_ROW", "map<int, int>"), ("RB_OWN_SEEN_ROW", _MB_STR),
                          ("RB_OWN_SETTEXT_ROW", _MB_STR), ("RB_OWN_CELL_ROW", "atomic<int>"), ("RB_OWN_PTR_SEEN_ROW", "shared_ptr<lib::X>"))
        @test count(startswith("$macro_($(id[key]), std::"), lines) == 1
    end
    at = _MB_OU.row_of_line(text)
    @test sort!(collect(values(at))) == sort!(vcat(collect(values(id)), id[_MB_VEC], id[_MB_STR]))       # a line of its own, the same row
    # Only a unit with a member's row has the block, and the runtime serves its convention.
    @test !occursin("cell_facts", _MB_OU.unit_text(String[], [Dict{String,Any}("id" => 0, "expr" => "T", "from" => "x", "container" => true)]))
    @test [m.match for m in eachmatch(r"#include <[^>]*>", _MB_OU.MEMBER_PREAMBLE)] == ["#include <cstddef>"]
    @test occursin("cell_facts<n, $(_MB_OU.MEMBER_VERSION), ", _MB_OU.MEMBER_PREAMBLE)
    @test _MB_OU.MEMBER_VERSION == _MB_CM.CONVENTION && _MB_CM.CONVENTION in _MB_CM.SERVED

    # What a compiled unit defines, as clang writes it.
    l(n) = "Ly$(n)E"
    io = IOBuffer()
    size = Dict(_MB_VEC => 24, "map<int, int>" => 48, _MB_STR => 32, "atomic<int>" => 4, "shared_ptr<lib::X>" => 16)
    for r in rows
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9own_factsI$(l(r["id"]))$(l(size[r["member_key"]]))$(l(8))$(l(7))EEvv() {")
        foreach(h -> println(io, "define dso_local i32 @$(_MB_OU.helper(h, r["id"]))(ptr %0) {"), _MB_OU.row_helpers(r))
    end
    n = id
    println(io, "define weak_odr dso_local void @_ZN16replibuild_force9arr_factsI$(l(n[_MB_VEC]))$(l(1))$(l(0x13))NS_9arr_codesIJ$(l(1))$(l(4))$(l(4))$(l(2))EEEEEvv() {")
    println(io, "define weak_odr dso_local void @_ZN16replibuild_force10cell_factsI$(l(n["atomic<int>"]))$(l(1))$(l(4))$(l(4))$(l(2))EEvv() {")
    println(io, "define weak_odr dso_local void @_ZN16replibuild_force9cell_typeI$(l(n["atomic<int>"]))iEEvv() {")
    println(io, "define weak_odr dso_local void @_ZN16replibuild_force9ptr_factsI$(l(n["shared_ptr<lib::X>"]))$(l(0))EEvv() {")
    ir = tempname() * ".ll"
    write(ir, String(take!(io)))
    @test _MB_OU.cell_facts(ir) == Dict(n["atomic<int>"] => (version = 1, size = 4, align = 4, kind = 2))
    @test _MB_OU.cell_types(ir) == Dict(n["atomic<int>"] => "int")
    plan = Dict{String,Any}("rows" => rows, "skipped" => Any[])
    own = _MB_OU.metadata(_MB_OU.checked!(plan, ir), _mb_structs(), _mb_abi())
    # Filed for the members alone: nothing a call is decided by.
    @test sort!(collect(keys(own))) == ["members", "skipped", "types"] && isempty(own["types"]) && isempty(own["skipped"])
    t = own["members"]["types"]
    @test own["members"]["version"] == 1 && Dict(k => e["how"] for (k, e) in t) == Dict(_MB_VEC => "array", _MB_STR => "text", "atomic<int>" => "cell")
    @test t[_MB_VEC]["set_symbol"] == "replibuild_own_setobj_$(n[_MB_VEC])" && t[_MB_VEC]["make_symbol"] == "replibuild_own_arrmake_$(n[_MB_VEC])"
    @test t[_MB_VEC]["scope"] == "std" && t[_MB_STR]["set_symbol"] == "replibuild_own_settext_$(n[_MB_STR])"
    @test t["atomic<int>"]["value"] == Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int")
    why = Dict(s["key"] => s["reason"] for s in own["members"]["skipped"])
    @test sort!(collect(keys(why))) == ["map<int, int>", "shared_ptr<lib::X>"] && occursin("points at no object", why["shared_ptr<lib::X>"])
end

# ── The wrapper ──────────────────────────────────────────────────────────────

const _MB_ENTRY = Dict{String,Any}("ends" => true, "copy" => true, "move" => true, "bitwise" => false)
_mb_entry(id, how, size; kw...) = merge!(Dict{String,Any}("how" => how, "scope" => "std", "size" => size, "align" => 8,
    "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id", "move_symbol" => "replibuild_own_move_$id"),
    _MB_ENTRY, Dict{String,Any}(String(k) => v for (k, v) in kw))
_mb_members() = Dict{String,Any}("version" => 1, "skipped" => Any[Dict{String,Any}("key" => "set<int>", "reason" => "it does not compile")],
    "types" => Dict{String,Any}(
        _MB_VEC => _mb_entry(1, "array", 24; version = 1, make_symbol = "replibuild_own_arrmake_1", data_symbol = "replibuild_own_arrdata_1",
                             set_symbol = "replibuild_own_setobj_1", builds = true, view = false, text = false, plain = true, writes = false, depth = 1,
                             strides = Any[], leaf = Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int")),
        "map<int, int>" => _mb_entry(2, "container", 48; version = 1, form = "map", builds = true, assigns = true, type = "std::map<int, int>",
                                     parts = Any[Dict{String,Any}("class" => 1, "size" => 4, "align" => 4, "kind" => 2, "type" => "int") for _ in 1:2],
                                     where_symbol = "replibuild_own_ctrwhere_2", make_symbol = "replibuild_own_ctrmake_2", assign_symbol = "replibuild_own_ctrassign_2"),
        _MB_STR => Dict{String,Any}("how" => "text", "scope" => "std::__cxx11", "size" => 32, "align" => 8, "set_symbol" => "replibuild_own_settext_3"),
        "atomic<int>" => Dict{String,Any}("how" => "cell", "scope" => "std", "size" => 4, "align" => 4, "load_symbol" => "replibuild_own_cellload_4",
                                          "set_symbol" => "replibuild_own_cellstore_4", "value" => Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int")),
        "shared_ptr<lib::X>" => Dict{String,Any}("how" => "pointer", "scope" => "std", "size" => 16, "align" => 8,
                                                 "pointee" => Dict{String,Any}("type" => "lib::X", "symbol" => "replibuild_own_ptr_5", "via" => "operator->", "const" => false))))

function _mb_wrap(structs, members)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "mb"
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
    fns = Any[Dict{String,Any}("name" => "use_$i", "mangled" => "_Zuse$i", "demangled" => "use_$i($k const&)", "class" => "", "is_method" => false,
                               "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => nothing,
                               "parameters" => Any[Dict{String,Any}("name" => "p", "c_type" => "const $k&", "julia_type" => "Ref{$k}")],
                               "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))
              for (i, k) in enumerate(sort!(collect(keys(structs))))]
    own = Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[])
    members === nothing || (own["members"] = members)
    meta = Dict{String,Any}("functions" => fns, "globals" => Dict{String,Any}(), "struct_definitions" => deepcopy(structs), "record_abi" => _mb_abi(), "ownership" => own)
    out = tempname()
    res = open(out, "w") do io
        redirect_stdout(io) do
            Base.invokelatest(_MB_W.generate_introspective_module_cpp, cfg, lib, meta, "Mb", _MB_W.create_type_registry(cfg), true)
        end
    end
    text = res isa Tuple ? String(first(res)) : String(res)
    return (replace(text, r"^# Generated: [^\n]*$"m => "", r"\"generated_at\" => \"[^\"]*\"" => ""), read(out, String))
end

@testset "the wrapper's lines" begin
    plain = _mb_rec(24, _mb_m("a", "int", 0, 4; j = "Cint"), _mb_m("v", "P3", 4, 12; j = "P3"), _mb_m("tag", "char[4]", 16, 4; j = "NTuple{4, UInt8}"))
    structs = Dict{String,Any}(
        "X" => _mb_rec(4, _mb_m("n", "int", 0, 4; j = "Cint")),
        "P3" => _mb_rec(12, (_mb_m(n, "float", 4(i - 1), 4; j = "Cfloat") for (i, n) in enumerate(("x", "y", "z")))...),
        "Plain" => plain,
        "Pinned" => _mb_rec(8, _mb_m("a", "const int", 0, 4; j = "Cint", readonly = "const"), _mb_m("b", "int", 4, 4; j = "Cint")),
        "Model" => _mb_rec(0x100, _mb_m("id", "int", 0, 4; j = "Cint"), _mb_std("nums", _MB_VEC, 8, 24), _mb_std("table", "map<int, int>", 32, 48),
                           _mb_text("name", 80), _mb_std("count", "atomic<int>", 112, 4), _mb_std("owner", "shared_ptr<lib::X>", 120, 16),
                           _mb_m("target", "int&", 136, 8; j = "Ref{Cint}", readonly = "reference"),
                           _mb_std("codes", "const $_MB_VEC", 144, 24; readonly = "const"), _mb_m("pin", "Pinned", 168, 8; j = "Pinned"),
                           _mb_m("tag", "char[4]", 176, 4; j = "NTuple{4, UInt8}"), _mb_std("ids", "set<int>", 184, 48),
                           _mb_m("mine", _MB_VEC, 232, 24; nontrivial = true, type_scope = "lib")))
    (text, said) = _mb_wrap(structs, _mb_members())
    parsed = Meta.parseall(text)
    @test !any(e -> e isa Expr && e.head in (:incomplete, :error), parsed.args)
    lines(T) = (m = match(Regex("^RepliBuild\\.CxxObjects\\.members\\(::Core\\.Type\\{$T\\}\\) = [^\\n]*\\n(.*?)^\\)\\)\$", "ms"), text);
                m === nothing ? nothing : Dict(String(x.captures[3]) => (parse(Int, x.captures[1]), String(x.captures[2]))
                                               for x in eachmatch(r"^    \((\d+), (.*)\),   # (\w+)$"m, m.captures[1])))
    model = lines("Model")
    @test Dict(k => v for (k, v) in model if startswith(v[2], "_RB_MEM_")) ==
          Dict("nums" => (8, "_RB_MEM_1"), "table" => (32, "_RB_MEM_2"), "name" => (80, "_RB_MEM_3"), "count" => (112, "_RB_MEM_4"), "owner" => (120, "_RB_MEM_5"))
    F = "RepliBuild.CxxMembers"
    @test model["codes"] == (144, "$F.ReadOnly(_RB_MEM_1, \"C++ declares it `const`\")")
    @test startswith(model["target"][2], "$F.ReadOnly($F.Field{") && occursin("it is a C++ reference", model["target"][2])
    @test model["pin"] == (168, "$F.Object{Pinned}(\"C++ cannot assign it: it holds a `const` member or a reference\")")
    @test model["tag"] == (176, "$F.Field{NTuple{4, UInt8}}()")
    @test startswith(model["ids"][2], "$F.Object{NTuple{48, UInt8}}(") && occursin("it does not compile", model["ids"][2])
    # The library's own `vector<int, …>`, one name with the standard one, is not read with its functions.
    @test startswith(model["mine"][2], "$F.Object{NTuple{24, UInt8}}(") && occursin("another C++ type of this library has the same name", model["mine"][2])
    @test !haskey(model, "id") && length(model) == 11
    # What `memberptr` types a member by where its field does not say: the reference,
    # and no class for the ones the module has no name for, nor for a string.
    classes = match(r"^RepliBuild\.CxxObjects\.member_classes\(::Core\.Type\{Model\}\) = Core\.NamedTuple\{\((.*?),\)\}\(\((.*?),\)\)$"m, text)
    @test classes !== nothing && (classes.captures[1], classes.captures[2]) == (":target", "RepliBuild.CxxObjects.Refers{Cint}")
    @test !occursin("member_classes(::Core.Type{Plain})", text)
    @test lines("Pinned") == Dict("a" => (0, "$F.ReadOnly($F.Field{Cint}(), \"C++ declares it `const`\")"))
    # Plain data alone: nothing is said of it.
    @test lines("Plain") === nothing && lines("P3") === nothing && lines("X") === nothing
    for (n, want) in ((1, "$F.Elements{Vector{Int32}}(_RB_ARR_1, $F.Routine(\"replibuild_own_setobj_1\", LIBRARY_PATH))"),
                      (2, "$F.Container{Dict{Int32, Int32}}(_RB_CTR_2)"),
                      (3, "$F.Text(RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, -1, -1, -1, 0), $F.Routine(\"replibuild_own_settext_3\", LIBRARY_PATH))"),
                      (4, "$F.Cell{Int32}(\"atomic<int>\", $F.Routine(\"replibuild_own_cellload_4\", LIBRARY_PATH), $F.Routine(\"replibuild_own_cellstore_4\", LIBRARY_PATH))"),
                      (5, "$F.Pointer{X}(\"lib::X\", $F.Routine(\"replibuild_own_ptr_5\", LIBRARY_PATH))"))
        @test occursin("\nconst _RB_MEM_$n = $want\n", text)
    end
    # The shapes they name, and those shapes' kinds, are defined once and ahead of them.
    for c in ("_RB_ARR_1", "_RB_CTR_2", "_RB_OWN_1", "_RB_OWN_2")
        @test count("\nconst $c = ", text) == 1 && findfirst("\nconst $c = ", text).start < findfirst("\nconst _RB_MEM_1 = ", text).start
    end
    @test occursin("2 type(s) have members read and written where the object is", said) && occursin("stay bytes", said)
    # The struct is what it was, and so is every function.
    @test occursin("    nums::NTuple{24, UInt8}\n    table::NTuple{48, UInt8}\n    name::NTuple{32, UInt8}\n", text)

    # A library whose records are plain data has nothing of this, whatever the build asked.
    (a, _) = _mb_wrap(Dict{String,Any}(k => structs[k] for k in ("X", "P3", "Plain")), _mb_members())
    (b, _) = _mb_wrap(Dict{String,Any}(k => structs[k] for k in ("X", "P3", "Plain")), nothing)
    @test a == b && !occursin("CxxMembers", a)
    # Metadata from before: no member is marked, and nothing is said.
    old = deepcopy(structs)
    for d in values(old), m in d["members"], k in ("readonly", "nontrivial", "type_scope")
        delete!(m, k)
    end
    (c, _) = _mb_wrap(old, nothing)
    @test !occursin("CxxMembers", c) && !occursin("CxxObjects.members", c)
    # A convention this runtime does not serve is refused by name.
    later = _mb_members()
    later["version"] = 99
    (d, _) = _mb_wrap(structs, later)
    @test occursin("follow convention 99, and this one serves 1 to 1", d) && !occursin("_RB_MEM_", d)
end

# ── The runtime ──────────────────────────────────────────────────────────────

# An "array" here is (count, first element); a "string" (address, count).
struct _MBModel
    id::Cint
    flag::Bool
    _pad_0::NTuple{3,UInt8}
    nums::NTuple{16,UInt8}
    name::NTuple{16,UInt8}
    count::NTuple{4,UInt8}
    at::NTuple{3,Cfloat}
    owner::NTuple{8,UInt8}
    raw::NTuple{4,UInt8}
    where_::Ptr{Cint}
end
struct _MBOuter; k::Cint; inner::_MBModel; end
mutable struct _MBManaged; handle::Ptr{_MBModel}; end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, m::_MBManaged) = Ptr{Cvoid}(m.handle)

const _MB_ENDED = Ref(0)
const _MB_FAIL = Ref(Cint(0))
const _MB_TEXTS = Vector{UInt8}[]
_mb_end(p) = (_MB_ENDED[] += 1; nothing)
_mb_copy(d, s) = (unsafe_copyto!(Ptr{UInt8}(d), Ptr{UInt8}(s), 16); Cint(0))
_mb_make(d, p, n) = (q = Ptr{Int}(d); unsafe_store!(q, n, 1); unsafe_store!(q, n == 0 ? 0 : unsafe_load(Ptr{Cint}(p)), 2); Cint(0))
_mb_assign(to, from) = (_MB_FAIL[] == 0 && unsafe_copyto!(Ptr{UInt8}(to), Ptr{UInt8}(from), 16); _MB_FAIL[])
function _mb_settext(o, p, n)
    _MB_FAIL[] == 0 || return _MB_FAIL[]
    push!(_MB_TEXTS, unsafe_wrap(Array, Ptr{UInt8}(p), n) |> copy)
    unsafe_store!(Ptr{Ptr{UInt8}}(o), pointer(last(_MB_TEXTS)))
    unsafe_store!(Ptr{Csize_t}(o + 8), n)
    return Cint(0)
end
_mb_load(o, out) = (unsafe_store!(Ptr{Cint}(out), unsafe_load(Ptr{Cint}(o))); Cint(0))
_mb_store(o, in) = (_MB_FAIL[] == 0 && unsafe_store!(Ptr{Cint}(o), unsafe_load(Ptr{Cint}(in))); _MB_FAIL[])
_mb_ptr(o) = unsafe_load(Ptr{Ptr{Cvoid}}(o))

_mb_routine(p) = (r = _MB_CM.Routine("s", "lib"); r.pointer = p; r.process = _MB_CO._PROCESS[]; r)
const _MB_KIND = let k = _MB_CO.Kind("std::vector<int>", 16, 8, true, true, true, "e", "c", "m")
    k
end
const _MB_SHAPE = _MB_CA.Shape(_MB_KIND, 1, 1, (), false, 4, "a", "d", "lib")
const _MB_FORMS = Ref{Any}()
const _MB_P = Ptr{Cvoid}
_MB_CO.members(::Type{_MBModel}) = _MB_FORMS[]

@testset "read and written where the object is" begin
    k = _MB_KIND
    k.ender = @cfunction(_mb_end, Cvoid, (_MB_P,))
    k.copier = @cfunction(_mb_copy, Cint, (_MB_P, _MB_P))
    k.process = _MB_SHAPE.process = _MB_CO._PROCESS[]
    _MB_SHAPE.maker = @cfunction(_mb_make, Cint, (_MB_P, _MB_P, Csize_t))
    off(n) = Int(fieldoffset(_MBModel, Base.fieldindex(_MBModel, n)))
    _MB_FORMS[] = (
        nums = (off(:nums), _MB_CM.Elements{Vector{Cint}}(_MB_SHAPE, _mb_routine(@cfunction(_mb_assign, Cint, (_MB_P, _MB_P))))),
        name = (off(:name), _MB_CM.Text(_MB_SS.Reader(:pointer_length, 0, 8, -1, -1, -1, 0), _mb_routine(@cfunction(_mb_settext, Cint, (_MB_P, _MB_P, Csize_t))))),
        count = (off(:count), _MB_CM.Cell{Cint}("atomic<int>", _mb_routine(@cfunction(_mb_load, Cint, (_MB_P, _MB_P))), _mb_routine(@cfunction(_mb_store, Cint, (_MB_P, _MB_P))))),
        owner = (off(:owner), _MB_CM.Pointer{Cint}("int", _mb_routine(@cfunction(_mb_ptr, _MB_P, (_MB_P,))))),
        raw = (off(:raw), _MB_CM.Object{NTuple{4,UInt8}}("C++ does not copy one as its bytes")),
        id = (off(:id), _MB_CM.ReadOnly(_MB_CM.Field{Cint}(), "C++ declares it `const`")))
    mem = Ref(_MBOuter(Cint(1), _MBModel(Cint(7), true, (0, 0, 0), ntuple(_ -> 0x00, 16), ntuple(_ -> 0x00, 16), (5, 0, 0, 0), (1, 2, 3),
                                         ntuple(_ -> 0x00, 8), (1, 2, 3, 4), Ptr{Cint}(0))))
    member, setmember! = RepliBuild.member, RepliBuild.setmember!
    err(f) = try f(); nothing catch e; e end
    refused(f, says) = (e = err(f); (e isa ArgumentError && occursin(says, e.msg)) ? "refused" : e)
    GC.@preserve mem begin
        q = Base.unsafe_convert(Ptr{_MBOuter}, mem)
        p = Ptr{_MBModel}(Ptr{Cvoid}(q) + fieldoffset(_MBOuter, 2))
        @test setmember!(p, :name, "ab\0c") === p && member(p, :name) == "ab\0c"
        @test (member(p, :count), member(p, :id), member(p, :owner), member(p, :at), member(p, :raw)) == (Cint(5), Cint(7), nothing, (1, 2, 3), (1, 2, 3, 4))
        setmember!(p, :count, 6)
        setmember!(p, :flag, false)
        setmember!(p, :at, [4, 5, 6])
        setmember!(p, :where_, Ptr{Cvoid}(16))
        setmember!(p, :nums, 11:13)
        v = unsafe_load(p)
        @test (v.count, v.flag, v.at, v.where_) == ((6, 0, 0, 0), false, (4, 5, 6), Ptr{Cint}(16))
        @test reinterpret(NTuple{2,Int}, v.nums) == (3, 11) && _MB_ENDED[] == 1       # the one built for it is ended
        # By a path, and through each holder of an object.
        setmember!(q, :inner, :count, 9)
        @test member(q, :inner, :count) == 9 && member(q, :inner, :name) == "ab\0c"
        m = _MBManaged(p)
        @test setmember!(m, :count, 10) === m && member(m, :count) == 10
        o = _MB_CO.born!(_MB_CO.Owned{NTuple{16,UInt8}}(k))
        ended = _MB_ENDED[]
        setmember!(p, :nums, o)                                                        # a copy of a held one
        @test _MB_ENDED[] == ended + 1 && RepliBuild.isalive(o)
        # Refused, each saying why, and nothing changed.
        was = unsafe_load(p)
        for (n, x, says) in ((:id, 1, "C++ declares it `const`"), (:raw, (1, 1, 1, 1), "does not copy one as its bytes"), (:owner, C_NULL, "it is a smart pointer"),
                             (:name, 5, "takes a string"), (:nums, 5, "takes a vector"), (:count, "5", "takes a `Int32`"), (:at, (1, 2), "takes 3 values"),
                             (:where_, 3, "takes a pointer"), (:_pad_0, (1, 1, 1), "does not say what its bytes are"), (:nope, 1, "no field of that name"))
            @test (n, refused(() -> setmember!(p, n, x), says)) == (n, "refused")
        end
        @test err(() -> setmember!(p, :count, 2^40)) isa InexactError && err(() -> setmember!(p, :nums, [2^40])) isa InexactError
        ended = _MB_ENDED[]
        _MB_FAIL[] = Cint(1)
        @test err(() -> setmember!(p, :nums, [1])) isa ErrorException && err(() -> setmember!(p, :name, "x")) isa ErrorException &&
              err(() -> setmember!(p, :count, 1)) isa ErrorException
        _MB_FAIL[] = Cint(2)
        @test refused(() -> setmember!(p, :nums, [1]), "cannot be assigned") == "refused"
        _MB_FAIL[] = Cint(0)
        @test _MB_ENDED[] == ended + 2                                                 # what was built is ended when the assignment fails
        @test unsafe_load(p) === was
        # A copied struct is not the object.
        for f in (() -> member(was, :nums), () -> member(Ref(was), :nums), () -> setmember!(was, :nums, [1]), () -> member(5, :x))
            @test refused(f, "is a copy of a C++ object's bytes") == "refused"
        end
        @test refused(() -> member(p, :nums, :x), "only through a record") == "refused"
        @test refused(() -> setmember!(p, :count), "name the member to write") == "refused"
        @test refused(() -> member(_MBManaged(Ptr{_MBModel}(0)), :count), "holds no object") == "refused"
        @test refused(() -> setmember!(Ptr{_MBModel}(0), :count, 1), "null") == "refused"
        # An object whose members the wrapper says nothing of being plain: the whole record is refused.
        @test refused(() -> setmember!(q, :inner, was), "does not say what its bytes are") == "refused"
    end
    # A held object's properties are its members.
    h = _MB_CO.born!(_MB_CO.Owned{_MBModel}(_MB_CO.Kind("Model", sizeof(_MBModel), 8, false, true, true, "e", "c", "m")))
    setmember!(h, :name, "held"); setmember!(h, :count, 3)
    @test (h.name, h.count) == ("held", Cint(3)) && propertynames(h) == fieldnames(_MBModel)
    @test _MB_CO.members(Int) === NamedTuple()
end

# `RepliBuild.memberptr`: C++'s `&x.a.b`, typed by the field, or by what the wrapper
# says of a member held as bytes.
struct _MBCell; x::Cint; y::Cint; end
struct _MBHolder
    k::Cint
    _pad_0::NTuple{4,UInt8}
    cell::_MBCell
    bytes::NTuple{8,UInt8}
    refers::NTuple{8,UInt8}
    grid::NTuple{3,Cint}
    tag::NTuple{4,UInt8}
end
_MB_CO.member_classes(::Type{_MBHolder}) = (bytes = _MBCell, refers = _MB_CO.Refers{Cint})
@testset "the address of a member" begin
    memberptr = RepliBuild.memberptr
    says(f, text) = (e = try f(); nothing catch e; e end; e isa ArgumentError && occursin(text, e.msg))
    target = Ref(Cint(9))
    GC.@preserve target begin
        at = Base.unsafe_convert(Ptr{Cint}, target)
        mem = Ref(_MBHolder(1, ntuple(_ -> 0x00, 4), _MBCell(2, 3), reinterpret(NTuple{8,UInt8}, _MBCell(4, 5)),
                            reinterpret(NTuple{8,UInt8}, UInt(at)), (6, 7, 8), ntuple(_ -> 0x00, 4)))
        GC.@preserve mem begin
            p = Base.unsafe_convert(Ptr{_MBHolder}, mem)
            off(n) = Ptr{Cvoid}(p) + fieldoffset(_MBHolder, Base.fieldindex(_MBHolder, n))
            @test memberptr(p, :k) === Ptr{Cint}(off(:k)) && memberptr(p, :cell) === Ptr{_MBCell}(off(:cell))
            @test memberptr(p, :cell, :y) === Ptr{Cint}(off(:cell) + 4)
            @test memberptr(p, :bytes) === Ptr{_MBCell}(off(:bytes)) && unsafe_load(memberptr(p, :bytes, :y)) == 5
            @test memberptr(p, :refers) === at                                    # what it refers to
            @test memberptr(p, :grid) === Ptr{Cint}(off(:grid)) && memberptr(p, :tag) === Ptr{Cvoid}(off(:tag))
            @test says(() -> memberptr(p, :refers, :x), "only through a record") && says(() -> memberptr(p, :grid, :x), "only through a record")
            @test says(() -> memberptr(p, :low), "a bitfield") && says(() -> memberptr(p), "name the member")
            @test says(() -> memberptr(mem[], :k), "is a copy") && says(() -> memberptr(mem, :k), "is a copy")
            @test says(() -> memberptr(Ptr{_MBHolder}(0), :k), "null")
        end
    end
    # A member with a form is where the form says, held or not as its class.
    o = _MB_CO.born!(_MB_CO.Owned{_MBModel}(_MB_CO.Kind("Model", sizeof(_MBModel), 8, false, true, true, "e", "c", "m")))
    GC.@preserve o begin
        base = Ptr{Cvoid}(pointer_from_objref(o))
        @test memberptr(o, :count) === Ptr{Cvoid}(base + fieldoffset(_MBModel, Base.fieldindex(_MBModel, :count)))
        @test memberptr(Ref(o), :id) === Ptr{Cint}(base + fieldoffset(_MBModel, Base.fieldindex(_MBModel, :id)))
    end
    RepliBuild.release!(o)
    @test says(() -> memberptr(o, :id), "was released")
end
