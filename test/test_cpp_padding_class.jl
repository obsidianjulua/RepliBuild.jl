# =============================================================================
# A noexcept C++ function and a small record with padding (2026-11-29)
#
#     struct fd { float a; double b; };
#     double take_fd_nx(struct fd r) noexcept;          // compiled as C++
#
# A C++ function that cannot throw is a plain `ccall` when the records it
# crosses allow one (`is_ccall_safe`). GeneratorCpp emits `fd` as
# `a::Cfloat; _pad_0::NTuple{4, UInt8}; b::Cdouble`; `ccall` classes an
# eightbyte from every field in it, and padding written as bytes is INTEGER,
# where C classes it from the members alone: SSE. `take_fd_nx(fd(1.5, 2.5))`
# returned 0.0. The gate now asks the C generator's question
# (`_c_padding_misstated`) of the padding the emitted struct holds
# (`emitted_pad_ranges`, read off the wrapper's own text) against the record's
# SysV eightbyte classes, in `_plain_call_refusal`, so the variadic path asks it
# too. SysV's alone, at 16 bytes or less; Win64 and AAPCS64 pass these by size.
# Only the tier moves: no struct changes. The live half is
# test_cpp_padding_class_live.jl.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _CPC_W = RepliBuild.Wrapper
const _CPC_C = RepliBuild.Compiler
const _CPC_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

_cpc_m(n, jt, ct, off, sz) =
    Dict{String,Any}("name" => n, "julia_type" => jt, "c_type" => ct, "offset" => off, "size" => sz)
_cpc_rec(size, members...; kind = "struct") =
    Dict{String,Any}("kind" => kind, "byte_size" => "0x" * string(size, base = 16),
                     "members" => Any[members...], "base_classes" => Any[])

# test/padding_class_test/pads.h, as the C++ build's DWARF describes it.
const _CPC_STRUCTS = Dict{String,Any}(
    "fd" => _cpc_rec(16, _cpc_m("a", "Cfloat", "float", "0x0", 4), _cpc_m("b", "Cdouble", "double", "0x8", 8)),
    "df" => _cpc_rec(16, _cpc_m("a", "Cdouble", "double", "0x0", 8), _cpc_m("b", "Cfloat", "float", "0x8", 4)),
    "fp" => _cpc_rec(16, _cpc_m("a", "Cfloat", "float", "0x0", 4), _cpc_m("b", "Ptr{Cvoid}", "void*", "0x8", 8)),
    # `int : 7` in the last four bytes: no member there, and a size the
    # members do not lay out to.
    "tail" => _cpc_rec(12, _cpc_m("a", "Cint", "int", "0x0", 4), _cpc_m("b", "NTuple{3, UInt8}", "char[3]", "0x4", 3),
                      _cpc_m("c", "UInt8", "char", "0x7", 1)),
    "outer" => _cpc_rec(16, _cpc_m("inner", "fd", "fd", "0x0", 16)),
    "fd_in_array" => _cpc_rec(16, _cpc_m("v", "NTuple{1, fd}", "fd[1]", "0x0", 16)),
    "id" => _cpc_rec(16, _cpc_m("a", "Cint", "int", "0x0", 4), _cpc_m("b", "Cdouble", "double", "0x8", 8)),
    "di" => _cpc_rec(16, _cpc_m("a", "Cdouble", "double", "0x0", 8), _cpc_m("b", "Cint", "int", "0x8", 4)),
    "ff" => _cpc_rec(8, _cpc_m("a", "Cfloat", "float", "0x0", 4), _cpc_m("b", "Cfloat", "float", "0x4", 4)),
    "big" => _cpc_rec(24, _cpc_m("a", "Cfloat", "float", "0x0", 4), _cpc_m("b", "Cdouble", "double", "0x8", 8),
                     _cpc_m("c", "Cdouble", "double", "0x10", 8)),
    "fu" => _cpc_rec(8, _cpc_m("f", "Cfloat", "float", "0x0", 4), _cpc_m("d", "Cdouble", "double", "0x0", 8);
                    kind = "union"),
    "iu" => _cpc_rec(4, _cpc_m("i", "Cint", "int", "0x0", 4), _cpc_m("f", "Cfloat", "float", "0x0", 4); kind = "union"),
    "holds_fu" => _cpc_rec(8, _cpc_m("u", "fu", "fu", "0x0", 8)),
)
const _CPC_RA = Dict{String,Any}(k => Dict{String,Any}("byte_size" => v["byte_size"], "pass" => "value", "empty" => false)
                                for (k, v) in _CPC_STRUCTS)

_cpc_p(t) = Dict{String,Any}("name" => "r", "julia_type" => t, "c_type" => t)
const _CPC_DBL = Dict{String,Any}("julia_type" => "Cdouble", "c_type" => "double")
const _CPC_INT = Dict{String,Any}("name" => "n", "julia_type" => "Cint", "c_type" => "int")

# `take_<rec>_nx(rec) -> double` and `give_<rec>_nx(int) -> rec`, `noexcept`.
function _cpc_row(name, params, ret)
    sig = join((p["c_type"] for p in params), ", ")
    r = only(_CPC_C.parse_function_signatures([Dict{String,Any}(
        "mangled" => "_Z$(length(name))$(name)v", "demangled" => "$name($sig)")]))
    r["parameters"] = Any[params...]
    r["return_type"] = ret
    r["is_noexcept"] = true
    r["nounwind"] = true
    return r
end
const _CPC_RECORDS = ["fd", "df", "fp", "tail", "outer", "fd_in_array", "id", "di", "ff", "big", "fu", "iu", "holds_fu"]
const _CPC_ROWS = vcat([("take_$(k)_nx", _cpc_row("take_$(k)_nx", [_cpc_p(k)], _CPC_DBL)) for k in _CPC_RECORDS],
                      [("give_$(k)_nx", _cpc_row("give_$(k)_nx", [_CPC_INT], Dict{String,Any}("julia_type" => k, "c_type" => k)))
                       for k in _CPC_RECORDS])

# The name GeneratorCpp emits a record under, as its gate asks.
_cpc_jname(key) = replace(replace(replace(_CPC_W._sanitize_cpp_type_name(String(key)), "*" => "Ptr"), "&" => "Ref"),
                         r"[^a-zA-Z0-9_]" => "_")

function _cpc_generate()
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "cpppadsynth"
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
    md = Dict{String,Any}("functions" => Any[deepcopy(r) for (_, r) in _CPC_ROWS],
                          "struct_definitions" => deepcopy(_CPC_STRUCTS), "record_abi" => deepcopy(_CPC_RA),
                          "globals" => Dict{String,Any}(), "timestamp" => "2026-11-29T00:00:00")
    out = _CPC_W.generate_introspective_module_cpp(cfg, _CPC_LIB, md, "CppPadSynth", _CPC_W.create_type_registry(cfg), false)
    return out isa Tuple ? String(first(out)) : String(out)
end

@testset "A noexcept C++ function and a small record with padding" begin
    code = _cpc_generate()
    pads = _CPC_W.emitted_pad_ranges(code, _CPC_STRUCTS, _cpc_jname)

    @testset "the padding, read off the emitted structs" begin
        # The structs are what they were: the emitter's padding fields.
        @test occursin("struct fd\n    a::Cfloat\n    _pad_0::NTuple{4, UInt8}\n    b::Cdouble\nend", code)
        @test occursin("struct outer\n    inner::fd\nend", code)
        want = Dict("fd" => [4:7], "df" => [12:15], "fp" => [4:7], "tail" => [8:11],
                    # The padding of a record held by value, and in an array.
                    "outer" => [4:7], "fd_in_array" => [4:7],
                    "id" => [4:7], "di" => [12:15], "ff" => UnitRange{Int}[], "big" => [4:7],
                    # A `mutable` union has no struct of fields. A byte blob
                    # (`_data`) is padding throughout unless named in `skip`.
                    "fu" => nothing, "iu" => nothing, "holds_fu" => [0:7])
        checked = 0
        for k in _CPC_RECORDS
            @test (k, pads(k)) == (k, want[k])
            checked += 1
        end
        @test checked == length(_CPC_RECORDS)
        # GeneratorCpp names its byte blobs (`_blob_names`).
        @test occursin("struct holds_fu\n    _data::NTuple{8, UInt8}\nend", code)
        @test _CPC_W.emitted_pad_ranges(code, _CPC_STRUCTS, _cpc_jname; skip = Set(["holds_fu"]))("holds_fu") === nothing
        # What the text holds decides, not the record: with no padding field,
        # `a::Cfloat; b::Cdouble` is laid out by Julia as C lays out `fd`.
        bare = _CPC_W.emitted_pad_ranges("struct fd\n    a::Cfloat\n    b::Cdouble\nend\n", _CPC_STRUCTS, _cpc_jname)
        @test bare("fd") == UnitRange{Int}[]
        # A field that is neither a member nor padding cannot be placed: the
        # whole record is taken as padding.
        odd = _CPC_W.emitted_pad_ranges("struct fd\n    a::Cfloat\n    mystery::NTuple{4, Cchar}\n    b::Cdouble\nend\n",
                                       _CPC_STRUCTS, _cpc_jname)
        @test odd("fd") == [0:15]
        @test bare("df") === nothing
    end

    @testset "the gate, per convention" begin
        gate(name, abi; p = pads) = _CPC_W.is_ccall_safe(_CPC_ROWS[findfirst(r -> r[1] == name, _CPC_ROWS)][2],
                                                        _CPC_STRUCTS; record_abi = _CPC_RA, pad_ranges = p, abi)
        # SysV passes a record of 16 bytes or less in registers its members
        # pick: these take the thunk. Win64 and AAPCS64 pass them by size, as
        # the Julia struct is passed.
        padded = ["take_fd_nx", "give_fd_nx", "take_df_nx", "give_df_nx", "take_fp_nx", "give_fp_nx",
                  "take_outer_nx", "give_outer_nx", "take_fd_in_array_nx", "give_fd_in_array_nx"]
        # Padding beside integers only, none, or a record passed in memory: a
        # plain call, on every convention.
        agree = ["take_id_nx", "give_id_nx", "take_di_nx", "give_di_nx", "take_ff_nx", "give_ff_nx",
                 "take_big_nx", "give_big_nx"]
        # The thunk on every convention, as before: unions, a record holding
        # one, and `tail`, whose size its members do not lay out to.
        thunk = ["take_tail_nx", "give_tail_nx", "take_fu_nx", "give_fu_nx", "take_iu_nx", "give_iu_nx",
                 "take_holds_fu_nx", "give_holds_fu_nx"]
        checked = 0
        for abi in (:sysv, :win64, :aapcs64)
            for f in padded
                @test (f, abi, gate(f, abi)) == (f, abi, abi !== :sysv)
                checked += 1
            end
            for f in agree
                @test (f, abi, gate(f, abi)) == (f, abi, true)
                checked += 1
            end
            for f in thunk
                @test (f, abi, gate(f, abi)) == (f, abi, false)
                checked += 1
            end
            # Asked without the padding (any other caller), the gate answers
            # as it did.
            @test all(f -> gate(f, abi; p = nothing), padded)
        end
        @test checked == 3 * (length(padded) + length(agree) + length(thunk))
        # A struct with no padding field where `fd` has a gap is a plain call.
        bare = _CPC_W.emitted_pad_ranges("struct fd\n    a::Cfloat\n    b::Cdouble\nend\n", _CPC_STRUCTS, _cpc_jname)
        @test gate("take_fd_nx", :sysv; p = bare) && gate("give_fd_nx", :sysv; p = bare)
    end

    @testset "the shared reason, a return and a parameter" begin
        refusal(t, abi; ret = false) = _CPC_W._plain_call_refusal(
            ret ? Dict{String,Any}("julia_type" => t, "c_type" => t) : _cpc_p(t), _CPC_STRUCTS, _CPC_RA;
            abi, ret, pad_ranges = pads)
        phrase = "a record whose padding the Julia struct holds as bytes"
        @test startswith(something(refusal("fd", :sysv), ""), phrase)
        @test startswith(something(refusal("fd", :sysv; ret = true), ""), phrase)
        # Eight bytes no member is in: C passes one register fewer, and a
        # return leaves that register unset, which nobody reads.
        @test startswith(something(refusal("tail", :sysv), ""), phrase)
        @test refusal("tail", :sysv; ret = true) === nothing
        @test refusal("id", :sysv) === nothing && refusal("big", :sysv) === nothing
        @test refusal("fd", :win64) === nothing && refusal("fd", :aapcs64) === nothing
        # The variadic path takes the same reason.
        f = Dict{String,Any}("parameters" => Any[_cpc_p("fd"), _CPC_INT], "return_type" => _CPC_DBL)
        @test only(_CPC_W.vararg_crossing_refusals(f, _CPC_STRUCTS; record_abi = _CPC_RA, abi = :sysv, pad_ranges = pads)) ==
              "takes `fd` by value ($(refusal("fd", :sysv)))"
        @test _CPC_W.vararg_crossing_refusals(f, _CPC_STRUCTS; record_abi = _CPC_RA, abi = :win64, pad_ranges = pads) ==
              ["takes `fd` by value (a record)"]
    end

    @testset "GeneratorCpp routes them (the host's convention)" begin
        tiers = Dict(String(m.captures[1]) => Symbol(m.captures[2])
                     for m in eachmatch(r"\n\s+:(\w+_nx) => :(tier\d)", code))
        sysv = RepliBuild.host_record_abi() === :sysv
        checked = 0
        for (f, _) in _CPC_ROWS
            k = replace(f, r"^(take|give)_" => "", r"_nx$" => "")
            want = k in ("fd", "df", "fp", "outer", "fd_in_array") ? (sysv ? :tier2 : :tier3) :
                   k in ("tail", "fu", "iu", "holds_fu") ? :tier2 : :tier3
            @test (f, get(tiers, f, :missing)) == (f, want)
            checked += 1
        end
        @test checked == length(_CPC_ROWS) == length(tiers)
    end
end
