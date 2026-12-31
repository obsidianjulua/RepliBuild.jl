# =============================================================================
# The accessors of a record that has a bitfield, emitted (2026-12-30)
#
#   * a `bool` bitfield's setter stores `true` for any integer but zero, as C
#     does (`_bitfield_store_prelude`); it kept the low bit, so 2 was `false`;
#   * the members that are not bitfields are read AND written, arrays included.
#     C: the record gets the byte blob's `getproperty`/`setproperty` (what
#     `with` calls), and `get_`/`set_` functions over them
#     (`_bits_member_accessors`). C++: `set_<member>!` on the mutable record
#     (`_bits_member_store_chunk`, `_byte_array_member_type`);
#   * a library function of the same signature keeps its name
#     (`_drop_shadowed_member_accessors!`).
#
# No toolchain: both generators on synthetic metadata, the text evaluated. The
# live twin is test_bitfield_members_live.jl.
# =============================================================================

using Test
using Libdl
using RepliBuild

const _BM_W = RepliBuild.Wrapper

function _bm_config(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "bitmembers$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [cache]
    enabled = false
    """)
    return RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end
_bm_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

_bm_bit(name, c, j, bits, off) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j,
    "bit_size" => bits, "data_bit_offset" => off, "offset" => nothing, "size" => 4)
_bm_mem(name, c, j, off, size; more...) = merge(Dict{String,Any}("name" => name, "c_type" => c,
    "julia_type" => j, "offset" => off, "size" => size), Dict{String,Any}(string(k) => v for (k, v) in more))
_bm_rec(size, members...) = Dict{String,Any}("kind" => "struct", "byte_size" => size, "members" => Any[members...])
_bm_enum(underlying, julia) = Dict{String,Any}("kind" => "enum", "underlying_type" => underlying, "julia_type" => julia,
    "enumerators" => Any[Dict{String,Any}("name" => "$(julia)_A", "value" => 0), Dict{String,Any}("name" => "$(julia)_B", "value" => 1)])

const _BM_REC = _bm_rec("0x28",
    _bm_mem("symbol", "unsigned short", "UInt16", "0x0", 2),
    _bm_mem("ids", "unsigned short[3]", "NTuple{3, UInt16}", "0x2", 6),
    _bm_mem("at", "Pos", "Pos", "0x8", 8),
    _bm_mem("slots", "int*[2]", "NTuple{2, Ptr{Cint}}", "0x10", 16),
    _bm_mem("type", "int", "Cint", "0x20", 4),
    _bm_bit("on", "_Bool", "Bool", 1, 288),
    _bm_bit("depth", "unsigned int", "Cuint", 5, 289))
const _BM_POS = _bm_rec("0x8", _bm_mem("row", "int", "Cint", "0x0", 4), _bm_mem("col", "int", "Cint", "0x4", 4))

@testset "bitfield records' accessors: emitted" begin

@testset "what a bitfield's setter stores" begin
    enums = Dict{String,Any}("__enum__OnOff" => _bm_enum("bool", "Bool"), "__enum__Bool" => _bm_enum("int", "Cint"))
    pre(c, j, bits = 1) = _BM_W._bitfield_store_prelude("set_x", _bm_bit("x", c, j, bits, 0), enums)
    for (c, j) in (("_Bool", "Bool"), ("bool", "Bool"), ("const bool", "Bool"), ("flag_t", "Bool"), ("OnOff", "OnOff"))
        @test (c, pre(c, j)) == (c, "    v = !Base.iszero(v)\n")
    end
    @test pre("unsigned int", "Cuint") == ""
    @test pre("unsigned char", "UInt8") == ""
    @test occursin("InexactError(:set_x, Cint, v)", pre("int", "Cint", 4))
    # A library's own `enum Bool` of int is a signed field, not a `bool`.
    @test occursin("InexactError", pre("Bool", "Bool", 2))
end

@testset "array members" begin
    t = _BM_W._byte_array_member_type
    @test t("NTuple{3, UInt16}") == "NTuple{3, UInt16}"
    @test t("NTuple{2, Ptr{Cint}}") == "NTuple{2, Ptr{Cvoid}}"
    @test t("NTuple{2, Cstring}") == "NTuple{2, Cstring}"
    @test t("NTuple{2, Pos}") === nothing
    @test t("Cint") === nothing
end

@testset "C generator" begin
    cfg = _bm_config("c")
    # `Owned`: the library has a function of the signature `get_cells` would have.
    fn = Dict{String,Any}("name" => "get_cells", "mangled" => "get_cells", "demangled" => "get_cells",
        "class" => "", "is_method" => false, "is_vararg" => false, "exported" => true,
        "parameters" => Any[Dict{String,Any}("name" => "r", "c_type" => "Owned", "julia_type" => "Owned")],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))
    owned = _bm_rec("0xc", _bm_mem("cells", "int[2]", "NTuple{2, Cint}", "0x0", 8), _bm_bit("a", "unsigned int", "Cuint", 3, 64))
    meta = Dict{String,Any}("functions" => Any[fn], "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}("Rec" => _BM_REC, "Pos" => _BM_POS, "Owned" => owned))
    code = _BM_W.generate_introspective_module_c(cfg, _bm_libref(), meta, "BitMembersC",
                                                 _BM_W.create_type_registry(cfg), true; abi = :sysv)
    P = Module(:BitMembersC_eval)
    Base.include_string(P, code)
    M = getfield(P, :BitMembersC)

    r = M.Rec()
    for (v, want) in ((0, 0), (1, 1), (2, 1), (4, 1), (256, 1), (-1, 1), (big(2)^70, 1), (true, 1), (false, 0))
        @test (v, M.get_on(M.set_on(r, v))) == (v, want)
    end
    @test M.get_on(M.set_on(M.set_on(r, 1), 0)) == 0
    @test_throws MethodError M.set_on(r, 0.5)
    @test M.get_depth(M.set_depth(r, 33)) == 1               # unsigned: the low bits, as C

    r2 = M.set_type(M.set_at(M.set_ids(M.set_symbol(M.set_depth(r, 9), 12), (1, 2, 3)), M.Pos(4, 5)), -6)
    @test (M.get_symbol(r2), M.get_ids(r2), M.get_at(r2), M.get_type(r2), M.get_depth(r2), M.get_on(r2)) ===
          (0x000c, (0x0001, 0x0002, 0x0003), M.Pos(4, 5), Cint(-6), UInt32(9), UInt32(0))
    @test getfield(r2, :_data)[1:8] == (0x0c, 0, 1, 0, 2, 0, 3, 0)
    ps = (Ptr{Cvoid}(UInt(16)), Ptr{Cvoid}(UInt(32)))
    @test M.get_slots(M.set_slots(r, ps)) === ps
    @test_throws InexactError M.set_symbol(r, 70000)
    @test (r2.symbol, r2.ids, r2.type, r2.depth) == (12, (1, 2, 3), -6, 9)
    r3 = M.with(r2; symbol = 7, on = 2)
    @test (r3.symbol, r3.on, r3.ids) == (7, 1, (1, 2, 3))
    @test_throws ErrorException M.with(r2; nosuch = 1)
    @test all(n -> n in names(M), (:get_ids, :set_ids, :set_symbol, :set_at, :setproperties))
    @test M.member_offset(:Rec, :type) == 32

    # The library's function keeps the name; the member is still a property.
    @test count("function get_cells(", code) == 1
    @test occursin("ccall((:get_cells", code)
    @test M.set_cells(M.Owned(), (3, 4)).cells == (3, 4)
end

@testset "C++ generator" begin
    cfg = _bm_config("cpp")
    holder = _bm_rec("0x30",
        _bm_mem("ids", "short[3]", "NTuple{3, Int16}", "0x0", 6),
        _bm_mem("plain", "int", "Cint", "0x8", 4),
        _bm_mem("p", "int*", "Ptr{Cint}", "0x10", 8),
        _bm_mem("boxed", "Pos", "Pos", "0x18", 8; nontrivial = true),
        _bm_mem("count", "int", "Cint", nothing, 4),          # a static data member
        _bm_bit("on", "bool", "Bool", 1, 256),
        _bm_bit("wide", "bool", "Bool", 8, 260))              # across two bytes
    meta = Dict{String,Any}("functions" => Any[], "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}("Holder" => holder, "Pos" => _BM_POS))
    res = _BM_W.generate_introspective_module_cpp(cfg, _bm_libref(), meta, "BitMembersCpp",
                                                  _BM_W.create_type_registry(cfg), true)
    code = res isa Tuple ? res[1] : res
    # The record and its accessors only: the module's __init__ needs a JIT.
    fns = collect(eachmatch(r"^function ([gs]et_\w+!?)\(s::Holder.*?^end$"ms, code))
    @test sort!([String(m[1]) for m in fns]) ==
          ["get_boxed", "get_ids", "get_on", "get_p", "get_plain", "get_wide",
           "set_ids!", "set_on!", "set_p!", "set_plain!", "set_wide!"]
    M = Module(:BitMembersCppHolder)
    Base.include_string(M, "mutable struct Holder\n    _data::NTuple{48, UInt8}\nend\n" * join((m.match for m in fns), "\n"))
    h = M.Holder(ntuple(i -> 0x00, 48))
    M.set_ids!(h, (1, -2, 3)); M.set_plain!(h, -9); M.set_p!(h, Ptr{Cint}(UInt(64)))
    for (v, want) in ((2, 1), (0, 0), (256, 1), (-1, 1), (true, 1))
        M.set_on!(h, v); M.set_wide!(h, v)
        @test (v, M.get_on(h), M.get_wide(h)) == (v, want, want)
    end
    @test M.get_ids(h) === (Int16(1), Int16(-2), Int16(3))
    @test M.get_plain(h) === Cint(-9)
    @test M.get_p(h) === Ptr{Cint}(UInt(64))
    @test_throws InexactError M.set_plain!(h, 2^40)
end

end
