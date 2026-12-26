# test/test_tuples.jl — a Julia Pair or Tuple where C++ takes a std::pair or a std::tuple of
# plain data (2026-12-25). Toolchain-free: metadata and IR shaped like clang 23's.
#
#   * A name nominates (`OwnershipUnit.tuple_key`), and the compiler says what each element
#     is and where (`TUPLE_PREAMBLE`): a row of facts beside whatever row the type has.
#   * The two values are made of each other element by element (`CxxTuples`), never by a
#     field's name, and never by their bytes.
#   * A position that newly takes a Julia value is told apart from every sibling overload:
#     "Julia's dispatch, before and after" calls every combination.
#
# The live calls are devtests' test_tuples_live.jl.

using Test
using RepliBuild

const _TU_OU = RepliBuild.OwnershipUnit
const _TU_W = RepliBuild.Wrapper
const _TU_T = RepliBuild.CxxTuples
const _TU_A = RepliBuild.CxxArrays
const _TU_M = RepliBuild.CxxMembers
const _TU_JIT = RepliBuild.JITManager

const _TU_ID = "pair<int, double>"
const _TU_II = "pair<int, int>"
const _TU_DD = "pair<double, double>"
const _TU_TD = "tuple<int, double>"
const _TU_T3 = "tuple<int, double, char>"
const _TU_A2 = "array<double, 2UL>"

_tu_field(name, c, j, off, size; kw...) = merge!(Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j, "offset" => "0x$(string(off; base = 16))", "size" => size),
                                                 Dict{String,Any}(String(k) => v for (k, v) in kw))
_tu_rec(size, ms...; scope = "tp", kw...) = merge!(Dict{String,Any}("kind" => "struct", "byte_size" => "0x$(string(size; base = 16))", "scope" => scope,
    "scopes" => Any[scope], "members" => Any[ms...], "decl_files" => Any["/tp/tp.hpp"]), Dict{String,Any}(String(k) => v for (k, v) in kw))
_tu_std(size, ms...) = _tu_rec(size, ms...; scope = "std", toolchain = true)
_tu_structs() = Dict{String,Any}(
    _TU_ID => _tu_std(16, _tu_field("first", "int", "Cint", 0, 4), _tu_field("second", "double", "Cdouble", 8, 8)),
    _TU_II => _tu_std(8, _tu_field("first", "int", "Cint", 0, 4), _tu_field("second", "int", "Cint", 4, 4)),
    _TU_DD => _tu_std(16, _tu_field("first", "double", "Cdouble", 0, 8), _tu_field("second", "double", "Cdouble", 8, 8)),
    # The library's order, last element first.
    _TU_TD => _tu_std(16, _tu_field("_M_head_impl", "double", "Cdouble", 0, 8), _tu_field("_M_head_impl_1", "int", "Cint", 8, 4)),
    _TU_T3 => _tu_std(24, _tu_field("_M_head_impl", "char", "UInt8", 0, 1), _tu_field("_M_head_impl_1", "double", "Cdouble", 8, 8), _tu_field("_M_head_impl_2", "int", "Cint", 16, 4)),
    _TU_A2 => _tu_std(16, _tu_field("_M_elems", "double[2]", "NTuple{2, Cdouble}", 0, 16)),
    "Pt" => _tu_rec(16, _tu_field("x", "long long", "Clonglong", 0, 8), _tu_field("y", "double", "Cdouble", 8, 8)),
    "initializer_list<double>" => _tu_std(16, _tu_field("p", "const double*", "Ptr{Cdouble}", 0, 8), _tu_field("n", "size_t", "Csize_t", 8, 8)),
    "Rec" => _tu_rec(64, _tu_field("pr", _TU_ID, _TU_ID, 0, 16; type_scope = "std"), _tu_field("only", "pair<short, char>", "pair<short, char>", 16, 4; type_scope = "std"),
                     _tu_field("look", "pair<short, short>", "pair<short, short>", 20, 6; type_scope = "tp"),
                     _tu_field("named", "pair<std::string, int>", "pair<std::string, int>", 24, 40; type_scope = "std", nontrivial = true)))

_tu_e(off, size, kind, type) = Dict{String,Any}("offset" => off, "size" => size, "align" => size, "kind" => kind, "type" => type)
_tu_described(id, form, size, align, es...) = Dict{String,Any}("version" => 1, "id" => id, "form" => form, "size" => size, "align" => align, "elems" => Any[es...], "from" => "x", "type" => "x")
_tu_tuples() = Dict{String,Any}(
    _TU_ID => _tu_described(1, "pair", 16, 8, _tu_e(0, 4, 2, "int"), _tu_e(8, 8, 4, "double")),
    _TU_II => _tu_described(2, "pair", 8, 4, _tu_e(0, 4, 2, "int"), _tu_e(4, 4, 2, "int")),
    _TU_DD => _tu_described(3, "pair", 16, 8, _tu_e(0, 8, 4, "double"), _tu_e(8, 8, 4, "double")),
    _TU_TD => _tu_described(4, "tuple", 16, 8, _tu_e(8, 4, 2, "int"), _tu_e(0, 8, 4, "double")),
    _TU_T3 => _tu_described(5, "tuple", 24, 8, _tu_e(16, 4, 2, "int"), _tu_e(8, 8, 4, "double"), _tu_e(0, 1, 13, "char")))

_tu_fn(name, mangled, demangled, ps...; ret = "int") = Dict{String,Any}("name" => name, "mangled" => mangled, "demangled" => demangled, "class" => "",
    "is_method" => false, "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => false, "parameters_source" => "dwarf", "return_type_source" => "dwarf",
    "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => ret == "int" ? "Cint" : ret),
    "parameters" => Any[Dict{String,Any}("name" => "a$k", "c_type" => c, "julia_type" => j, "position" => k - 1) for (k, (c, j)) in enumerate(ps)])

@testset "which types are asked about" begin
    k = _TU_OU.tuple_key
    @test k(_TU_ID) == k("const $_TU_ID&") == k("$_TU_ID&&") == k("$_TU_ID&") == _TU_ID
    @test k("std::tuple<int, double>") == "std::tuple<int, double>"
    @test all(c -> k(c) === nothing, ("$_TU_ID*", "$_TU_ID*&", "vector<pair<int, int>, x>", "optional<pair<int, int> >", "int", "pair_like<int>", "repair<int>", "void"))
    # (Nothing else in the pipeline took one at a position of its own, and still nothing does.)
    @test RepliBuild.JLCSIRGenerator.FunctionGen.container_key(_TU_ID, Dict{String,Any}()) === nothing

    fns = Any[_tu_fn("f", "_Z1fSt4pairIidE", "f(std::pair<int, double>)", (_TU_ID, _TU_ID)),
              _tu_fn("g", "_Z1gRK", "g(lib::pair<char, char> const&, std::pair<short, char>)", ("const pair<char, char>&", "Ref{x}"), ("pair<short, char>", "x")),
              _tu_fn("h", "_Z1h1", "h(lib::tuple<int> const&)", ("const tuple<int>&", "Ref{x}")), _tu_fn("h", "_Z1h2", "h(std::tuple<int> const&)", ("const tuple<int>&", "Ref{x}")),
              _tu_fn("m", "_Z1mv", "m()"; ret = "pair<std::pair<int, char>, long>"),
              _tu_fn("p", "_Z1pv", "p()"; ret = "pair<bool, bool>*")]
    plan = _TU_OU.plan(fns, _tu_structs(), Dict{String,Any}(); demangle = _ -> nothing)
    rows = Dict(r["tuple_key"] => r for r in plan["candidates"] if _TU_OU.row_kind(r) === :tuple)
    @test sort!(collect(keys(rows))) == sort!([_TU_ID, "pair<char, char>", "pair<short, char>", "pair<std::pair<int, char>, long>", "pair<int, char>", "pair<short, short>", "pair<std::string, int>"])
    # Each in its own scope, and a name of two scopes in neither.
    @test (rows["pair<char, char>"]["expr"], rows["pair<short, short>"]["expr"], rows[_TU_ID]["expr"]) == ("lib::pair<char, char>", "tp::pair<short, short>", "std::$_TU_ID")
    @test any(s -> s["key"] == "tuple tuple<int>" && occursin("several C++ types", s["reason"]), plan["skipped"])
    # One only a member has is a member's: it costs no call its row. (Whether C++ copies one as its
    # bytes is the compiler's to say: libstdc++'s std::tuple has a move of its own and is.)
    @test sort!([k for (k, r) in rows if get(r, "member_only", false) == true]) == ["pair<short, short>", "pair<std::string, int>"]
    @test rows["pair<short, short>"]["key"] == "member tuple pair<short, short>"
    @test all(r -> _TU_OU.row_helpers(r) == (), values(rows))                      # facts, and no function
    @test (rows[_TU_ID]["bytes"], rows["pair<short, char>"]["bytes"]) == (16, nothing)
    # The type's own row, where something crosses it by value, is what it was.
    without = [r for r in plan["candidates"] if _TU_OU.row_kind(r) !== :tuple]
    @test !any(r -> haskey(r, "tuple"), without)
end

# What a compiled unit states, as clang writes it.
_tu_l(n) = "Ly$(n)E"
function _tu_ir(rows)
    ir = tempname() * ".ll"
    open(ir, "w") do io
        for (r, size, align, codes) in rows
            println(io, "define weak_odr void @_ZN16replibuild_force9own_factsI$(_tu_l(r["id"]))$(_tu_l(size))$(_tu_l(align))$(_tu_l(6))EEvv() {")
            println(io, "define weak_odr void @_ZN16replibuild_force9tup_factsI$(_tu_l(r["id"]))$(_tu_l(1))NS_9tup_codesIJ$(join(_tu_l.(codes)))EEEEEvv() {")
        end
    end
    return ir
end
@testset "what the compiler says of one" begin
    plan = _TU_OU.plan(Any[_tu_fn("f", "_Z1f", "f(std::tuple<int, double, char>, std::pair<int, double>, std::pair<int, int>)", (_TU_T3, _TU_T3), (_TU_ID, _TU_ID), (_TU_II, _TU_II))],
                       filter(kv -> first(kv) != "Rec", _tu_structs()), Dict{String,Any}(); demangle = _ -> nothing)
    text = _TU_OU.unit_text(["/tp/tp.hpp"], plan["candidates"])
    @test count(_TU_OU.TUPLE_PREAMBLE, text) == 1
    row = Dict(r["tuple_key"] => r for r in plan["candidates"] if haskey(r, "tuple_key"))
    @test occursin("\nRB_OWN_TUPLE_ROW($(row[_TU_T3]["id"]), std::$_TU_T3)   // ", text)
    @test Set(values(_TU_OU.row_of_line(text))) == Set(Int(r["id"]) for r in plan["candidates"])
    # A unit with no such row is what it was, and the block includes no header of the standard library's types.
    @test !occursin("tup_", _TU_OU.unit_text(["/tp/tp.hpp"], [r for r in plan["candidates"] if !haskey(r, "tuple_key")]))
    @test [m.captures[1] for m in eachmatch(r"#include (\S+)", _TU_OU.TUPLE_PREAMBLE)] == ["<cstddef>"]
    ask(codes...) = _TU_OU.metadata(_TU_OU.checked!(Dict{String,Any}("rows" => [r for r in _TU_OU.winners(plan["candidates"]) if haskey(r, "tuple_key")], "skipped" => Any[]),
        _tu_ir([(row[_TU_T3], 24, 8, (2, 16, 4, 4, 2, 8, 8, 8, 4, 0, 1, 1, 13)), (row[_TU_ID], 16, 8, (1, 0, 4, 4, 2, 8, 8, 8, 4)), (row[_TU_II], codes...)])), _tu_structs(), Dict{String,Any}())
    own = ask(8, 4, (1, 0, 4, 4, 2, 4, 4, 4, 2))
    t = own["tuples"]
    @test sort!(collect(keys(t))) == sort!([_TU_ID, _TU_II, _TU_T3]) && !haskey(own, "not_tuples")
    @test (t[_TU_T3]["form"], t[_TU_T3]["size"], t[_TU_T3]["version"], [e["offset"] for e in t[_TU_T3]["elems"]]) == ("tuple", 24, _TU_OU.TUPLE_VERSION, [16, 8, 0])
    @test (t[_TU_ID]["form"], [(e["size"], e["kind"]) for e in t[_TU_ID]["elems"]]) == ("pair", [(4, 2), (8, 4)])
    # Nothing a call is decided by moved.
    @test isempty(own["types"]) && isempty(own["skipped"]) && !haskey(own, "members")
    # What is none, and why: the compiler said so; one more member than its elements; a size the library's is not.
    for (codes, why) in (((8, 4, (0,)), _TU_OU.NOT_A_TUPLE), ((8, 4, (1, 0, 4, 4, 2, 2, 4, 4, 2)), "share bytes"), ((8, 4, (1, 0, 2, 2, 2, 2, 2, 2, 2)), "beside its elements"),
                         ((12, 4, (1, 0, 4, 4, 2, 4, 8, 4, 12)), "the compiler's type is 12 bytes"))
        o = ask(codes...)
        @test !haskey(o["tuples"], _TU_II) && occursin(why, only(o["not_tuples"])["reason"]) && only(o["not_tuples"])["key"] == _TU_II && isempty(o["skipped"])
    end
    @test _TU_OU.TUPLE_VERSION == _TU_T.CONVENTION && _TU_T.CONVENTION in _TU_T.SERVED && occursin("tup_facts<n, $(_TU_OU.TUPLE_VERSION), ", _TU_OU.TUPLE_PREAMBLE)
end

@testset "the plan" begin
    ss = _tu_structs()
    plan(d; kw...) = _TU_W._tuple_plan("k", Dict{String,Any}("k" => d), ss; value_struct = in(("Pt", "pair_int_double")), kw...)
    p = _TU_W._tuple_plan(_TU_ID, _tu_tuples(), ss; value_struct = ==("pair_int_double"))
    @test (p.pair, p.count, p.jpair, p.jtuple, p.struct_name) == (true, 2, "Base.Pair{Int32, Cdouble}", "Core.Tuple{Int32, Cdouble}", "pair_int_double")
    @test p.layout == "RepliBuild.CxxTuples.Layout{Core.Tuple{Int32, Cdouble}, (0, 8), 16, true}"
    q = plan(_tu_described(9, "tuple", 80, 16, _tu_e(64, 1, 9, "tp::Mode"), _tu_e(48, 16, 12, "tp::Pt"), _tu_e(32, 16, 12, "std::complex<double>"), _tu_e(24, 8, 5, "int*"), _tu_e(0, 1, 1, "bool"));
             enum_name = (t, n) -> t == "tp::Mode" && n == 1 ? "Mode" : nothing)
    @test (q.jtuple, q.pair, q.struct_name) == ("Core.Tuple{Mode, Pt, Base.ComplexF64, Ptr{Cvoid}, Bool}", false, nothing)
    @test occursin("Layout{Core.Tuple{Int32}, (0,), 4, false}", plan(_tu_described(1, "tuple", 4, 4, _tu_e(0, 4, 2, "int"))).layout)
    for (d, why) in ((_tu_described(1, "tuple", 4, 4, _tu_e(0, 1, 11, "tp::Tag")), "empty class"), (_tu_described(1, "tuple", 16, 16, _tu_e(0, 16, 4, "long double")), "no Julia type"),
                     (_tu_described(1, "tuple", 16, 8, _tu_e(0, 16, 12, "tp::Hidden")), "tp::Hidden"), (_tu_described(1, "tuple", 32, 32, _tu_e(0, 4, 2, "int")), "aligned to 32"),
                     (merge(_tu_described(1, "tuple", 4, 4, _tu_e(0, 4, 2, "int")), Dict("version" => 9)), "Run RepliBuild.build again"))
        @test plan(d) isa String && occursin(why, plan(d))
    end
    # Another type of the name, or of another size, is not its struct.
    @test _TU_W._tuple_plan(_TU_ID, _tu_tuples(), Dict{String,Any}(_TU_ID => _tu_std(24)); value_struct = _ -> true).struct_name === nothing
    @test _TU_W._tuple_plan("tuple<nothing>", _tu_tuples(), ss) === nothing
    t = _TU_W._takes_pair_or_tuple
    @test (t("Any"), t("Base.Pair{Cint, Cint}"), t("NTuple{3, Any}"), t("Base.RefValue{<:NTuple{2, Any}}"), t("Core.Tuple{Any, Any}"), t("Ref{Tuple{Cint, Cint, Cint}}"), t("Tuple{Vararg{Cint}}"),
           t("Integer"), t("Pt"), t("Ref{pair_int_double}"), t("AbstractVector{Pair{Cint, Cint}}")) ==
          ((true, -1), (true, nothing), (false, 3), (false, 2), (false, 2), (false, 3), (false, -1), (false, nothing), (false, nothing), (false, nothing), (false, nothing))
end

# ── The wrapper, and Julia's dispatch over it ────────────────────────────────

_tu_cref(t) = ("const $t&", "Ref{$t}")
const _TU_MAP = "map<int, double, std::less<int>, std::allocator<std::pair<const int, double> > >"
const _TU_OPT = "optional<std::pair<int, double> >"
# kind => (C type, Julia type in the metadata, the demangler's spelling)
const _TU_P = Dict{Symbol,NTuple{3,String}}(
    :p => (_TU_ID, _TU_ID, "std::$_TU_ID"), :pr => (_tu_cref(_TU_ID)..., "std::$_TU_ID const&"), :pw => ("$_TU_ID&", "Ref{$_TU_ID}", "std::$_TU_ID&"),
    :pm => ("$_TU_ID&&", "Ref{$_TU_ID}", "std::$_TU_ID&&"), :q => (_TU_II, _TU_II, "std::$_TU_II"), :qr => (_tu_cref(_TU_II)..., "std::$_TU_II const&"),
    :dd => (_TU_DD, _TU_DD, "std::$_TU_DD"), :t => (_TU_TD, _TU_TD, "std::$_TU_TD"), :tr => (_tu_cref(_TU_TD)..., "std::$_TU_TD const&"),
    :t3 => (_TU_T3, _TU_T3, "std::$_TU_T3"), :t3r => (_tu_cref(_TU_T3)..., "std::$_TU_T3 const&"),
    :a => (_TU_A2, _TU_A2, "std::array<double, 2ul>"), :l => ("initializer_list<double>", "initializer_list<double>", "std::initializer_list<double>"),
    :map => (_tu_cref(_TU_MAP)..., "std::$_TU_MAP const&"), :opt => (_tu_cref(_TU_OPT)..., "std::$_TU_OPT const&"),
    :ptr => ("const $_TU_ID*", "Ptr{$_TU_ID}", "std::$_TU_ID const*"), :any => ("const void*", "Ptr{Cvoid}", "void const*"),
    :i => ("int", "Cint", "int"), :d => ("double", "Cdouble", "double"), :pt => ("Pt", "Pt", "tp::Pt"), :ptr2 => (_tu_cref("Pt")..., "tp::Pt const&"))
const _TU_SETS = [
    "alone" => [[:p]], "aloner" => [[:pr]], "alonew" => [[:pw]], "alonem" => [[:pm]], "tup" => [[:t]], "tup3" => [[:t3]], "tup3r" => [[:t3r]],
    "pq" => [[:p], [:q]], "pqr" => [[:pr], [:qr]], "pt" => [[:p], [:t]], "ptr" => [[:pr], [:tr]], "pt3" => [[:p], [:t3]], "qt" => [[:q], [:t]], "pqt" => [[:p], [:q], [:t]],
    "pa" => [[:p], [:a]], "ta" => [[:t], [:a]], "t3a" => [[:t3], [:a]], "dda" => [[:dd], [:a]], "pl" => [[:p], [:l]], "tl" => [[:t3], [:l]], "plr" => [[:pr], [:l]],
    "pmap" => [[:p], [:map]], "tmap" => [[:tr], [:map]], "popt" => [[:p], [:opt]], "topt" => [[:t], [:opt]],
    "pptr" => [[:pr], [:ptr]], "ppv" => [[:p], [:ptr]], "pany" => [[:pr], [:any]], "tany" => [[:t3], [:any]],
    "pi" => [[:p], [:i]], "pd" => [[:pr], [:d]], "ppt" => [[:p], [:pt]], "pptref" => [[:pr], [:ptr2]], "mixed" => [[:p], [:pr]], "twins" => [[:pr], [:pw]],
    "second" => [[:p, :i], [:p, :d]], "crossed" => [[:p, :d], [:d, :p]], "other" => [[:p, :any], [:q, :i]], "apart" => [[:p, :q], [:q, :p]], "wide" => [[:t3, :pt], [:t3, :i]]]
const _TU_CTRS = Dict(_TU_MAP => ("map", 48), _TU_OPT => ("optional", 24))

_tu_sym(name, i, ps) = "_Z$(ncodeunits(name))$(name)_$(i)_$(join(ps, '_'))"
_tu_name(name) = Symbol(name)
_tu_kinds(id; size, ends = true) = Dict{String,Any}("size" => size, "align" => 8, "ends" => ends, "copy" => true, "move" => true, "bitwise" => !ends,
    "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id", "move_symbol" => "replibuild_own_move_$id")
_tu_part(size, kind, type; class = _TU_OU.PART_PLAIN) = Dict{String,Any}("class" => class, "size" => size, "align" => size, "kind" => kind, "type" => type)
_tu_ctr(id, form, size, parts...) = merge!(_tu_kinds(id; size, ends = form == "map"), Dict{String,Any}("version" => 1, "form" => form, "type" => "std::x$id", "builds" => true, "assigns" => true,
    "parts" => Any[parts...], "where_symbol" => "replibuild_own_ctrwhere_$id", "make_symbol" => "replibuild_own_ctrmake_$id", "assign_symbol" => "replibuild_own_ctrassign_$id"))
function _tu_metadata(; sets = _TU_SETS, tuples = _tu_tuples())
    fns = Any[]
    for (name, members) in sets, (i, ps) in enumerate(members)
        n = String(_tu_name(name))
        push!(fns, _tu_fn(n, _tu_sym(name, i, ps), "$n($(join((_TU_P[p][3] for p in ps), ", ")))", ((_TU_P[p][1], _TU_P[p][2]) for p in ps)...))
    end
    abi = Dict{String,Any}(_TU_MAP => Dict{String,Any}("byte_size" => "0x30", "pass" => "reference", "scope" => "std"),
                           _TU_OPT => Dict{String,Any}("byte_size" => "0x18", "pass" => "value", "scope" => "std"))
    own = Dict{String,Any}("skipped" => Any[], "types" => Dict{String,Any}(),
        "fixed_arrays" => Dict{String,Any}(_TU_A2 => Dict{String,Any}("version" => 1, "size" => 16, "align" => 8, "counts" => Any[2],
            "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double"))),
        "lists" => Dict{String,Any}("initializer_list<double>" => Dict{String,Any}("version" => 1, "size" => 16, "align" => 8, "symbol" => "replibuild_own_listmake_9", "from" => "x",
            "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double", "plain" => true, "copy" => true, "ends" => false, "text" => false, "list" => false))),
        "containers" => Dict{String,Any}(_TU_MAP => _tu_ctr(10, "map", 48, _tu_part(4, 2, "int"), _tu_part(8, 4, "double")),
                                         _TU_OPT => _tu_ctr(11, "optional", 24, _tu_part(16, 12, "std::$_TU_ID"; class = _TU_OU.PART_CONTAINER))),
        "parts" => Dict{String,Any}("std::$_TU_ID" => _tu_ctr(12, "pair", 16, _tu_part(4, 2, "int"), _tu_part(8, 4, "double"))))
    isempty(tuples) || (own["tuples"] = tuples)
    return Dict{String,Any}("functions" => fns, "globals" => Dict{String,Any}(), "struct_definitions" => _tu_structs(), "record_abi" => abi, "ownership" => own)
end
function _tu_wrapper(meta = _tu_metadata())
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "tp"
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
    res = redirect_stdout(devnull) do
        Base.invokelatest(_TU_W.generate_introspective_module_cpp, cfg, lib, meta, "Tp", _TU_W.create_type_registry(cfg), true)
    end
    return res isa Tuple ? String(first(res)) : String(res)
end

# The generator with one function's source changed, for the length of `f`, and put back.
function _tu_neutered(f, name, from, to)
    src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "TuplesCpp.jl"), String)
    text = String(match(Regex("\\nfunction $name\\(.*?\\nend\\n", "s"), src).match)
    @assert occursin(from, text) "$name has no `$from`"
    Base.include_string(_TU_W, replace(text, from => to))
    try
        return Base.invokelatest(f)
    finally
        Base.include_string(_TU_W, text)
    end
end
_tu_before(f) = _tu_neutered(f, "_tuple_plan", "e isa AbstractDict || return nothing", "return nothing")

const _TU_STRUCTS = (:pair_int_double, :pair_int_int, :pair_double_double, :tuple_int_double, :tuple_int_double_char, :array_double_2UL, :Pt)
# Every overload of the wrapper as a method that says which one ran, in a module that has
# the types the signatures name, and the conversions the wrapper has.
function _tu_methods(code)
    mod = Module()
    Core.eval(mod, :(const RepliBuild = $RepliBuild))
    Core.eval(mod, :(struct pair_int_double; first::Cint; _pad_0::NTuple{4,UInt8}; second::Cdouble; end))
    Core.eval(mod, :(struct pair_int_int; first::Cint; second::Cint; end))
    Core.eval(mod, :(struct pair_double_double; first::Cdouble; second::Cdouble; end))
    Core.eval(mod, :(struct tuple_int_double; a::Cdouble; b::Cint; _pad_tail::NTuple{4,UInt8}; end))
    Core.eval(mod, :(struct tuple_int_double_char; a::Cchar; _pad_0::NTuple{7,UInt8}; b::Cdouble; c::Cint; _pad_tail::NTuple{4,UInt8}; end))
    Core.eval(mod, :(struct array_double_2UL; _M_elems::NTuple{2,Cdouble}; end))
    Core.eval(mod, :(struct Pt; x::Clonglong; y::Cdouble; end))
    for l in split(code, '\n')
        startswith(l, r"const _RB_TUP_|Base\.convert\(::Core\.Type|RepliBuild\.CxxTuples\.layout\(") && Base.include_string(mod, String(l))
    end
    (sigs, tags) = (Dict{String,String}(), Dict{Method,Symbol}())
    for m in eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\nfunction (\w+)\(([^\n]*)\)(?:::[^\n]+)?\n", code)
        (sym, name, sig) = String.(m.captures)
        for t in eachmatch(r"\b(?:initializer_list|map|optional)_\w+", sig)
            n = Symbol(t.match)
            isdefined(mod, n) || Core.eval(mod, :(struct $n; p::Ptr{Cvoid}; n::Csize_t; end))
        end
        f = Core.eval(mod, Meta.parse("$name($sig) = nothing"))
        foreach(d -> get!(tags, d, Symbol(sym)), Base.invokelatest(methods, f))
        sigs[sym] = sig
    end
    return (mod, sigs, tags)
end
function _tu_call(tags, @nospecialize(f), args::Vector{Any})
    types = Any[typeof(x) for x in args]
    S = Tuple{typeof(f),types...}
    m = Base.invokelatest(Base._which, S; raise = false)
    m === nothing || return tags[m.method]
    for d in Base.invokelatest(methods, f)
        S <: d.sig && return :AMBIGUOUS
    end
    return :NONE
end
_tu_values(mod) = Base.invokelatest() do
    s = Dict(n => Ref{getfield(mod, n)}()[] for n in _TU_STRUCTS)
    P = mod.pair_int_double
    (i, d) = (Cint(1), 2.0)
    Pair{String,Any}["1 => 2.0" => (1 => 2.0), "Cint => Cdouble" => (i => d), "Cint => Cint" => (i => i), "Cdouble => Cdouble" => (d => d),
        "(1, 2.0)" => (1, 2.0), "(Cint, Cdouble)" => (i, d), "(Cint, Cint)" => (i, i), "(Cdouble, Cdouble)" => (d, d), "(1, 2.0, 3)" => (1, 2.0, 3), "(Cint, Cdouble, Cchar)" => (i, d, Cchar(3)),
        "(1.0,)" => (1.0,), "()" => (), "Ref(1 => 2.0)" => Ref(1 => 2.0), "Ref(Cint => Cdouble)" => Ref(i => d), "Ref((Cint, Cdouble))" => Ref((i, d)), "Ref((1, 2.0, 3))" => Ref((1, 2.0, 3)),
        "Ref((Cdouble, Cdouble))" => Ref((d, d)), ("$n" => s[n] for n in _TU_STRUCTS)..., ("Ref{$n}" => Ref(s[n]) for n in _TU_STRUCTS)...,
        "Ptr{pair_int_double}" => Ptr{P}(8), "Ptr{Cvoid}" => Ptr{Cvoid}(8), "[pair_int_double]" => [s[:pair_int_double]], "[1.0]" => [1.0], "[1 => 2.0]" => [1 => 2.0],
        "Dict(1 => 2.0)" => Dict(1 => 2.0), "Dict{Cint,Cdouble}" => Dict(i => d), "3" => 3, "2.5" => 2.5, "nothing" => nothing, "a string" => "abc"]
end
# Whether a position takes `x`: what its body does with it, asked of the runtime itself.
# `made`: whether the body makes a Julia value into something there.
function _tu_takes(mod, p::Symbol, x, layouts, made::Bool)
    ok(f) = try f(); true catch; false end
    ptr(P) = ok(() -> _TU_JIT.pointer_arg(P, x))
    is(n) = x isa getfield(mod, n)
    byval(n) = is(n) || (made && x isa Union{Pair,Tuple} && ok(() -> _TU_T.value(getfield(mod, n), layouts[n], x)) && (x isa Tuple || startswith(String(n), "pair")))
    ref(n, f) = made ? ok(() -> f(layouts[n], Ptr{getfield(mod, n)}, x)) : ptr(Ptr{getfield(mod, n)})
    iter(T) = (x isa AbstractVector || x isa Tuple) && ok(() -> foreach(e -> _TU_A._element(T, e), x))
    Base.invokelatest() do
        p === :p ? byval(:pair_int_double) : p === :q ? byval(:pair_int_int) : p === :dd ? byval(:pair_double_double) :
        p === :t ? byval(:tuple_int_double) : p === :t3 ? byval(:tuple_int_double_char) :
        p in (:pr, :pm) ? ref(:pair_int_double, _TU_T.tuple_arg) : p === :pw ? ref(:pair_int_double, _TU_T.tuple_out) : p === :qr ? ref(:pair_int_int, _TU_T.tuple_arg) :
        p === :tr ? ref(:tuple_int_double, _TU_T.tuple_arg) : p === :t3r ? ref(:tuple_int_double_char, _TU_T.tuple_arg) :
        p === :a ? is(:array_double_2UL) || (x isa Union{Tuple,Base.RefValue{<:Tuple}} && ok(() -> _TU_A.fixed_value(NTuple{2,Cdouble}, x) isa Tuple || error())) :
        p === :l ? iter(Cdouble) : p === :map ? x isa AbstractDict : p === :opt ? x === nothing || x isa Pair :
        p === :ptr ? ptr(Ptr{getfield(mod, :pair_int_double)}) : p === :any ? ptr(Ptr{Cvoid}) :
        p === :i ? x isa Integer : p === :d ? x isa Real : p === :pt ? is(:Pt) : ptr(Ptr{mod.Pt})
    end
end

@testset "Julia's dispatch, before and after" begin
    before_code = _tu_before(_tu_wrapper)
    after_code = _tu_wrapper()
    # A wrap of metadata from before says exactly what the generator did before.
    strip_time(t) = join((l for l in split(t, '\n') if !occursin(r"generated_at|^# Generated|Tp_\d|LIBRARY_PATH = |jl_\w{6}", l)), '\n')
    @test strip_time(_tu_wrapper(_tu_metadata(; tuples = Dict{String,Any}()))) == strip_time(before_code)
    (before, bsigs, btags) = _tu_methods(before_code)
    (after, asigs, atags) = _tu_methods(after_code)
    params = Dict(_tu_sym(n, i, ps) => ps for (n, ms) in _TU_SETS for (i, ps) in enumerate(ms))
    # The two reference twins are one Julia signature, before as after.
    @test keys(bsigs) == keys(asigs) && length(asigs) >= length(params) - 1
    @test !any(s -> occursin(r"Base\.Pair|Core\.Tuple", s), values(bsigs))
    # What a function returns did not move.
    layouts = Dict{Symbol,Any}(n => Base.invokelatest(_TU_T.layout, getfield(after, n)) for n in _TU_STRUCTS)
    @test count(!isnothing, values(layouts)) == 5
    (vb, va) = (_tu_values(before), _tu_values(after))
    makes(code) = Dict(String(m.captures[1]) => Set(parse(Int, k.captures[1]) for k in eachmatch(r"RepliBuild\.CxxTuples\.tuple_\w+\([^\n]*\ba(\d+)\)", m.captures[2]))
                       for m in eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\n(function .*?)\nend\n"s, code))
    made = Dict(:before => makes(before_code), :after => makes(after_code))
    @test all(isempty, values(made[:before]))
    taken = Dict{Tuple{Symbol,Symbol,Bool,Int},Bool}()
    takes(w, p, mk, i) = get!(() -> _tu_takes(w === :before ? before : after, p, (w === :before ? vb : va)[i].second, layouts, mk), taken, (w, p, mk, i))
    reached(w, s, idx) = haskey(params, String(s)) && all(k -> takes(w, params[String(s)][k], k in made[w][String(s)], idx[k]), eachindex(idx))
    table = Dict{Tuple{String,String},Tuple{Symbol,Symbol}}()
    (calls, kept, gained) = (0, 0, 0)
    # (Of two arguments, the kinds the positions of those sets tell apart.)
    paired = [i for i in eachindex(vb) if vb[i].first in ("1 => 2.0", "Cint => Cdouble", "Cint => Cint", "(1, 2.0)", "(Cint, Cdouble)", "(1, 2.0, 3)", "Ref(1 => 2.0)", "pair_int_double",
              "pair_int_int", "tuple_int_double_char", "Pt", "Ref{pair_int_double}", "Ptr{Cvoid}", "3", "2.5", "[1.0]")]
    @test length(paired) == 16
    for (name, members) in _TU_SETS
        arity = length(members[1])
        (fb, fa) = Base.invokelatest(() -> (getfield(before, _tu_name(name)), getfield(after, _tu_name(name))))
        for idx in Iterators.product(ntuple(_ -> arity == 1 ? eachindex(vb) : paired, arity)...)
            calls += 1
            b = _tu_call(btags, fb, Any[vb[i].second for i in idx])
            a = _tu_call(atags, fa, Any[va[i].second for i in idx])
            what = join((vb[i].first for i in idx), ", ")
            table[(name, what)] = (b, a)
            # A call that reached a function which took what it was given reaches the same one.
            if reached(:before, b, idx)
                kept += 1
                a === b || @test (name, what, b) == (name, what, a)
                reached(:after, a, idx) || @test (name, what, "no longer taken") === nothing
            elseif reached(:after, a, idx)
                gained += 1                                                       # ...and what moved was an error
            end
            (a === :AMBIGUOUS && b !== :AMBIGUOUS) && @test (name, what, b) === (name, what, a)
        end
    end
    @info "dispatch: $calls calls, $kept that worked go where they went, $gained that were errors are taken"
    @test calls == sum(length(ms[1]) == 1 ? length(vb) : length(paired)^length(ms[1]) for (_, ms) in _TU_SETS)
    @test kept > 150 && gained > 150
    tag(name, i) = Symbol(only(k for k in keys(params) if startswith(k, "_Z$(ncodeunits(name))$(_tu_name(name))_$(i)_")))
    # The table a reader of the manual can rely on: (set, argument, before, after); 0 is a MethodError.
    for (name, what, was, to) in (
            ("alone", "1 => 2.0", 0, 1), ("alone", "(1, 2.0)", 0, 1), ("alone", "(1, 2.0, 3)", 0, 0), ("alone", "pair_int_double", 1, 1), ("alone", "Ref(1 => 2.0)", 0, 0),
            ("aloner", "1 => 2.0", 0, 1), ("aloner", "Ref(1 => 2.0)", 0, 1), ("aloner", "Ref{pair_int_double}", 1, 1), ("aloner", "Ptr{pair_int_double}", 1, 1), ("alonew", "Ref(1 => 2.0)", 0, 1),
            ("alonem", "(1, 2.0)", 0, 1), ("tup", "(1, 2.0)", 0, 1), ("tup", "1 => 2.0", 0, 0), ("tup3", "(1, 2.0, 3)", 0, 1), ("tup3r", "Ref((1, 2.0, 3))", 0, 1),
            # Two pairs, each of exactly its own types; the numbers a user writes are neither's.
            ("pq", "Cint => Cdouble", 0, 1), ("pq", "Cint => Cint", 0, 2), ("pq", "1 => 2.0", 0, 0), ("pq", "(Cint, Cint)", 0, 2), ("pqr", "Ref(Cint => Cdouble)", 0, 1),
            # A tuple of two is the pair's as much as the tuple's; a `Pair` is the pair's alone.
            ("pt", "1 => 2.0", 0, 1), ("pt", "(Cint, Cdouble)", 0, 0), ("pt", "(1, 2.0)", 0, 0), ("ptr", "Ref((Cint, Cdouble))", 0, 0), ("pt3", "(1, 2.0)", 0, 1), ("pt3", "(1, 2.0, 3)", 0, 2),
            ("qt", "(Cint, Cint)", 0, 1), ("qt", "(Cint, Cdouble)", 0, 2), ("qt", "1 => 2.0", 0, 1), ("pqt", "(Cint, Cint)", 0, 2), ("pqt", "(Cint, Cdouble)", 0, 0), ("pqt", "Cint => Cdouble", 0, 1),
            # Beside what takes a tuple already, the tuple goes on going there.
            ("pa", "(1, 2.0)", 2, 2), ("pa", "1 => 2.0", 0, 1), ("ta", "(1, 2.0)", 2, 2), ("ta", "(Cint, Cdouble)", 2, 2), ("t3a", "(1, 2.0, 3)", 0, 1), ("t3a", "(1, 2.0)", 2, 2),
            ("pl", "(1, 2.0)", 2, 2), ("pl", "1 => 2.0", 0, 1), ("tl", "(1, 2.0, 3)", 2, 2), ("plr", "1 => 2.0", 0, 1),
            ("pmap", "1 => 2.0", 2, 2), ("pmap", "pair_int_double", 1, 1), ("pmap", "Dict{Cint,Cdouble}", 2, 2), ("popt", "Cint => Cdouble", 2, 2), ("popt", "(1, 2.0)", 0, 1), ("popt", "nothing", 2, 2), ("topt", "(1, 2.0)", 0, 1),
            # Beside anything untyped, nothing.
            ("pany", "Ref(1 => 2.0)", 2, 2), ("ppv", "Ref{pair_int_double}", 2, 2), ("tany", "(1, 2.0, 3)", 2, 2),
            ("pi", "1 => 2.0", 0, 1), ("pi", "3", 2, 2), ("pd", "2.5", 2, 2), ("ppt", "(1, 2.0)", 0, 1), ("ppt", "Pt", 2, 2), ("pptref", "Ref{Pt}", 2, 2), ("pptref", "1 => 2.0", 0, 1),
            ("mixed", "1 => 2.0", 0, 0), ("mixed", "pair_int_double", 1, 1), ("mixed", "Ref{pair_int_double}", 2, 2),
            ("second", "1 => 2.0, 3", 0, 1), ("second", "(1, 2.0), 2.5", 0, 2), ("crossed", "2.5, 1 => 2.0", 0, 2), ("apart", "Cint => Cdouble, Cint => Cint", 0, 1), ("wide", "(1, 2.0, 3), 3", 0, 2))
        at(i) = i == 0 ? :NONE : tag(name, i)
        @test (name, what, table[(name, what)]) == (name, what, (at(was), at(to)))
    end
end

@testset "negative check: without the overload rule, a value is left between two" begin
    sets = ["pt" => [[:p], [:t]], "pq" => [[:p], [:q]], "pa" => [[:p], [:a]]]
    loose = _tu_neutered(() -> _tu_wrapper(_tu_metadata(; sets)), "_tuple_positions", "forms = _tuple_forms(plan, byref, pair, tuple)", "forms = _tuple_forms(plan, byref, :any, :any)")
    (mod, _, tags) = _tu_methods(loose)
    @test Base.invokelatest(() -> _tu_call(tags, mod.pt, Any[(1, 2.0)])) === :AMBIGUOUS
    @test Base.invokelatest(() -> _tu_call(tags, mod.pq, Any[1 => 2.0])) === :AMBIGUOUS
    @test Base.invokelatest(() -> _tu_call(tags, mod.pa, Any[(1, 2.0)])) === :AMBIGUOUS
    # (Put back: "the wrapper's text", next, is written by the rule again.)
end

@testset "the wrapper's text" begin
    meta = _tu_metadata(; sets = ["f" => [[:p]], "g" => [[:pr]], "h" => [[:pw, :pw]], "k" => [[:t3]], "pt" => [[:p], [:t]]])
    push!(meta["functions"], _tu_fn("made", "_Z4madev", "made()"; ret = _TU_ID))
    code = _tu_wrapper(meta)
    @test occursin("\n    _rb_x1 = RepliBuild.CxxTuples.tuple_value(pair_int_double, _RB_TUP_1, a1)\n", code)
    @test occursin("\n    _rb_x1 = RepliBuild.CxxTuples.tuple_arg(_RB_TUP_1, Ptr{pair_int_double}, a1)\n", code)
    @test occursin("RepliBuild.CxxTuples.distinct_outputs(a1, a2)\n", code) && occursin("RepliBuild.CxxArrays.written!(_rb_x2, ", code)
    @test occursin("_Z4madev_thunk\", pair_int_double)", code)
    @test occursin("\nfunction pt(a1::Union{Base.Pair, pair_int_double})\n", code) && occursin("\nfunction pt(a1::tuple_int_double)\n", code)
    # One constant per description the text names, ahead of what names it; a type no text names has none.
    @test occursin("\nconst _RB_TUP_5 = RepliBuild.CxxTuples.Layout{Core.Tuple{Int32, Cdouble, Cchar}, (16, 8, 0), 24, false}\n", code)
    @test first(findfirst("const _RB_TUP_1 = ", code)) < first(findfirst("CxxTuples.layout(::Core.Type{pair_int_double})", code))
    @test isempty(_TU_W._tuple_convert_chunk("\nstruct Other\n", Any[_TU_W._tuple_plan(_TU_ID, _tu_tuples(), _tu_structs(); value_struct = _ -> true)]))
    # A field's name is never written.
    @test !occursin(r"CxxTuples[^\n]*_M_head", code)
end

@testset "the runtime" begin
    mod = Module()
    Core.eval(mod, :(const RepliBuild = $RepliBuild))
    Core.eval(mod, :(struct pair_int_double; first::Cint; _pad_0::NTuple{4,UInt8}; second::Cdouble; end))
    Core.eval(mod, :(struct tuple_int_double_char; a::Cchar; _pad_0::NTuple{7,UInt8}; b::Cdouble; c::Cint; _pad_tail::NTuple{4,UInt8}; end))
    plans = Any[_TU_W._tuple_plan(k, _tu_tuples(), _tu_structs(); value_struct = _ -> true) for k in (_TU_ID, _TU_T3)]
    text = _TU_W._tuple_convert_chunk("\nstruct pair_int_double\nstruct tuple_int_double_char\n", plans)
    Base.include_string(mod, _TU_W._tuple_layout_chunk(text, plans) * text)
    Base.invokelatest() do
        (S, T) = (mod.pair_int_double, mod.tuple_int_double_char)
        (L, K) = (_TU_T.layout(S), _TU_T.layout(T))
        ID = Pair{Cint,Cdouble}
        s = convert(S, 3 => 2.5)
        @test (s.first, s.second, s._pad_0) == (3, 2.5, (0, 0, 0, 0)) && s === convert(S, (3, 2.5))
        t = convert(T, (1, 2.5, 3))
        @test (t.a, t.b, t.c) == (3, 2.5, 1)
        @test convert(ID, s) === ID(3, 2.5) && convert(Pair, s) === ID(3, 2.5) && convert(Pair{Int,Int}, convert(S, 3 => 2.0)) === (3 => 2) && convert(Tuple{Cint,Cdouble}, s) === (Cint(3), 2.5)
        @test convert(Tuple{Cint,Cdouble,Cchar}, t) === (Cint(1), 2.5, Cchar(3)) && convert(Tuple, t) === (Cint(1), 2.5, Cchar(3))
        @test_throws MethodError convert(Pair, t)
        @test_throws MethodError convert(T, 1 => 2.5)
        @test_throws InexactError convert(S, 2^40 => 2.5)
        @test_throws "3 element(s)" convert(S, (1, 2, 3))
        @test _TU_T.layout(Int) === nothing
        # Converted where it is compiled: no call through a type nobody inferred.
        @test Base.return_types(x -> convert(S, x), (Pair{Int,Float64},)) == Any[S] && Base.return_types(x -> convert(ID, x), (S,)) == Any[ID]
        # By value and by reference; what the position took still passes.
        @test _TU_T.tuple_value(S, L, 3 => 2.5) === s && _TU_T.tuple_value(S, L, s) === s
        read_(a) = GC.@preserve a unsafe_load(Ptr{S}(a.ptr))
        @test all(x -> read_(_TU_T.tuple_arg(L, Ptr{S}, x)) === s, (3 => 2.5, (3, 2.5), Ref(3 => 2.5), Ref((3, 2.5)), Ref(s)))
        r = Ref(s)
        @test _TU_T.tuple_arg(L, Ptr{S}, r).ptr == _TU_T.tuple_out(L, Ptr{S}, r).ptr == Base.unsafe_convert(Ptr{Cvoid}, r)
        @test_throws MethodError _TU_T.tuple_arg(K, Ptr{T}, 1 => 2.5)
        # Written: what the function left, as the `Ref`'s own type; and only once the call has returned.
        for x in (Ref(3 => 2.5), Ref(ID(3, 2.5)), Ref((3, 2.5)))
            was = x[]
            o = _TU_T.tuple_out(L, Ptr{S}, x)
            GC.@preserve o unsafe_store!(Ptr{S}(o.ptr), convert(S, 7 => 5.0))
            @test x[] === was
            @test _TU_A.written!(o, :result) === :result && x[] == convert(typeof(was), was isa Pair ? (7 => 5.0) : (7, 5.0))
            _TU_A.settle!(o)
        end
        small = Ref(Int8(3) => 2.5)
        o = _TU_T.tuple_out(L, Ptr{S}, small)
        GC.@preserve o unsafe_store!(Ptr{S}(o.ptr), convert(S, 700 => 5.0))
        @test_throws InexactError _TU_A.written!(o, 1)
        @test small[] === (Int8(3) => 2.5)
        @test_throws "Ref" _TU_T.tuple_out(L, Ptr{S}, 3 => 2.5)
        x = Ref(1 => 2.0)
        @test_throws "two parameters" _TU_T.distinct_outputs(x, x)
        @test _TU_T.distinct_outputs(x, Ref(1 => 2.0), r) === nothing
        # A member: the struct's field takes the pair or the tuple, and so do bytes known to be one.
        buf = zeros(UInt8, 24)
        GC.@preserve buf begin
            p = Ptr{Cvoid}(pointer(buf))
            CO = RepliBuild.CxxObjects
            CO.write_member!(_TU_M.Field{S}(), p, 3 => 2.5, Nothing, :pr)
            @test CO.read_member(_TU_M.Field{S}(), p) === s
            CO.write_field!(Ptr{T}(p), (1, 2.5, 3), Nothing, :tu)
            @test CO.read_member(_TU_M.Field{T}(), p) === t
            @test_throws "Tuple{Int32, Float64, Int8}" CO.write_member!(_TU_M.Field{T}(), p, 1 => 2.5, Nothing, :tu)
            @test_throws "Pair{Int32, Float64}" CO.write_member!(_TU_M.Field{S}(), p, 3, Nothing, :pr)
            @test_throws InexactError CO.write_member!(_TU_M.Field{T}(), p, (1, 2.5, 300), Nothing, :tu)
            @test CO.read_member(_TU_M.Field{T}(), p) === t                         # as it was
            b = _TU_M.Packed{L,NTuple{16,UInt8}}()
            CO.write_member!(b, p, 7 => 1.5, Nothing, :pr)
            was = CO.read_member(b, p)
            @test was isa NTuple{16,UInt8} && reinterpret(S, was) === convert(S, 7 => 1.5)
            CO.write_member!(b, p, (0, 0), Nothing, :pr); CO.write_member!(b, p, was, Nothing, :pr)
            @test CO.read_member(b, p) === was
            @test_throws "Pair{Int32, Float64}" CO.write_member!(b, p, "x", Nothing, :pr)
        end
    end
end
