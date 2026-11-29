# =============================================================================
# A small record whose padding decides how C passes it (2026-11-28, 2026-11-29)
#
# `struct fd { float a; double b; }` is two SSE eightbytes to C on x86-64
# SysV: padding belongs to no class. The C generator's struct for it held
# the four bytes between the members as `_pad_0::NTuple{4, UInt8}`, and
# Julia's `ccall` classes an eightbyte from every field in it, so the first
# one was INTEGER: `take_fd(struct fd)` read XMM0 and was sent RDI, and a
# returned `fd` came back as garbage, with no error. A record whose last
# eight bytes no member is in (`int : 7` at the end) is the same case: C
# passes one register fewer.
#
# Such a struct now leaves its padding fields out where Julia's own alignment
# makes the same gaps (`_c_padding_fields_dropped`: `a::Cfloat; b::Cdouble`),
# and `ccall` classes it as C does. Where it cannot (the twelve-byte record,
# an over-aligned one, a gap no alignment makes), `_c_padding_misstated`
# compares the bytes the emitter wrote as padding with the record's eightbyte
# classes from its DWARF facts, and the call is a refusal that says so, on
# both of GeneratorC's emission paths. The field list is decided by SysV's
# rule on every host: it is the same for every `abi`.
#
# No compiler: the rule, and the generator's text for made-up metadata on
# each convention. test_padding_class_live.jl calls a library.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _PC_W = RepliBuild.Wrapper

_pc_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

function _pc_config()
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "padclass"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "c"
    [wrap.varargs]
    take_fd_and = [["Cint"]]
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    return Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    end
end

_pc_m(name, c, j, off, size) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j, "offset" => off, "size" => size)
_pc_rec(size, members) = Dict{String,Any}("kind" => "struct", "byte_size" => size, "scope" => "", "members" => Any[members...])
_pc_union(size, members) = Dict{String,Any}("kind" => "union", "byte_size" => size, "scope" => "", "members" => Any[members...])
_pc_fn(name, params, ret; vararg = false) = Dict{String,Any}(
    "name" => name, "mangled" => name, "demangled" => name, "class" => "", "is_method" => false,
    "is_vararg" => vararg, "is_noexcept" => true, "nounwind" => true, "exported" => true, "has_object_pointer" => false,
    "byval_params" => Any[],
    "parameters" => Any[[Dict{String,Any}("name" => p[1], "c_type" => p[2], "julia_type" => p[3]) for p in params]...,
                        (vararg ? [Dict{String,Any}("name" => "varargs...", "c_type" => "...", "julia_type" => "Any")] : [])...],
    "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))

function _pc_metadata()
    by(n) = [("r", n, n)]
    return Dict{String,Any}(
        "functions" => Any[
            _pc_fn("give_fd", [("a", "float", "Cfloat"), ("b", "double", "Cdouble")], ("fd", "fd")),
            _pc_fn("take_fd", by("fd"), ("double", "Cdouble")),
            _pc_fn("take_fd_ptr", [("r", "const fd*", "Ptr{fd}")], ("double", "Cdouble")),
            _pc_fn("take_df", by("df"), ("double", "Cdouble")),
            _pc_fn("take_fp", by("fp"), ("double", "Cdouble")),
            _pc_fn("take_tail", [("x", "tail", "tail"), ("y", "tail", "tail")], ("int", "Cint")),
            _pc_fn("take_outer", by("outer"), ("double", "Cdouble")),
            _pc_fn("take_fd_and", [("r", "fd", "fd"), ("n", "int", "Cint")], ("double", "Cdouble"); vararg = true),
            _pc_fn("give_tail", [("a", "int", "Cint"), ("c", "int", "Cint")], ("tail", "tail")),
            _pc_fn("take_fu", by("fu"), ("double", "Cdouble")),
            _pc_fn("give_fu", [("d", "double", "Cdouble")], ("fu", "fu")),
            _pc_fn("take_mixed", by("mixed"), ("double", "Cdouble")),
            _pc_fn("take_iu", by("iu"), ("int", "Cint")),
            _pc_fn("give_iu", [("i", "int", "Cint")], ("iu", "iu")),
            _pc_fn("give_id", [("a", "int", "Cint"), ("b", "double", "Cdouble")], ("id", "id")),
            _pc_fn("take_id", by("id"), ("double", "Cdouble")),
            _pc_fn("take_di", by("di"), ("double", "Cdouble")),
            _pc_fn("take_ff", by("ff"), ("double", "Cdouble")),
            _pc_fn("take_big", by("big"), ("double", "Cdouble")),
            # Records that keep their padding fields: one holding a record
            # that must keep its own, an over-aligned one, and a gap no
            # alignment of Julia's makes.
            _pc_fn("take_ht", by("ht"), ("double", "Cdouble")),
            _pc_fn("take_fda", by("fda"), ("double", "Cdouble")),
            _pc_fn("take_ffa", by("ffa"), ("double", "Cdouble")),
        ],
        "struct_definitions" => Dict{String,Any}(
            "fd" => _pc_rec("0x10", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "double", "Cdouble", "0x8", 8)]),
            "df" => _pc_rec("0x10", [_pc_m("a", "double", "Cdouble", "0x0", 8), _pc_m("b", "float", "Cfloat", "0x8", 4)]),
            "fp" => _pc_rec("0x10", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "void*", "Ptr{Cvoid}", "0x8", 8)]),
            "tail" => _pc_rec("0xc", [_pc_m("a", "int", "Cint", "0x0", 4), _pc_m("b", "char[3]", "NTuple{3, UInt8}", "0x4", 3),
                                      _pc_m("c", "char", "UInt8", "0x7", 1)]),
            "outer" => _pc_rec("0x10", [_pc_m("inner", "fd", "fd", "0x0", 16)]),
            "fu" => _pc_union("0x8", [_pc_m("f", "float", "Cfloat", "0x0", 4), _pc_m("d", "double", "Cdouble", "0x0", 8)]),
            "iu" => _pc_union("0x4", [_pc_m("i", "int", "Cint", "0x0", 4), _pc_m("f", "float", "Cfloat", "0x0", 4)]),
            # `long long`, not `long`: these members are eight bytes, and `long`
            # is four under LLP64, where Julia's `Clong` would not fill them and
            # the struct could not leave its padding out.
            "mixed_s" => _pc_rec("0x10", [_pc_m("a", "long long", "Clonglong", "0x0", 8), _pc_m("b", "float", "Cfloat", "0x8", 4)]),
            "mixed" => _pc_union("0x10", [_pc_m("n", "long long", "Clonglong", "0x0", 8), _pc_m("s", "mixed_s", "mixed_s", "0x0", 16)]),
            "id" => _pc_rec("0x10", [_pc_m("a", "int", "Cint", "0x0", 4), _pc_m("b", "double", "Cdouble", "0x8", 8)]),
            "di" => _pc_rec("0x10", [_pc_m("a", "double", "Cdouble", "0x0", 8), _pc_m("b", "int", "Cint", "0x8", 4)]),
            "ff" => _pc_rec("0x8", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "float", "Cfloat", "0x4", 4)]),
            "big" => _pc_rec("0x18", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "double", "Cdouble", "0x8", 8),
                                      _pc_m("c", "double", "Cdouble", "0x10", 8)]),
            # struct ht { struct tail t; float f; }
            "ht" => _pc_rec("0x10", [_pc_m("t", "tail", "tail", "0x0", 12), _pc_m("f", "float", "Cfloat", "0xc", 4)]),
            # struct __attribute__((aligned(16))) fda { float a; double b; }
            "fda" => merge(_pc_rec("0x10", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "double", "Cdouble", "0x8", 8)]),
                           Dict{String,Any}("alignment" => 16)),
            # struct ffa { float a; _Alignas(8) float b; }
            "ffa" => _pc_rec("0x10", [_pc_m("a", "float", "Cfloat", "0x0", 4),
                                      merge(_pc_m("b", "float", "Cfloat", "0x8", 4), Dict{String,Any}("alignment" => 8))]),
        ),
        "globals" => Dict{String,Any}())
end

# The functions of the text whose body is the padding refusal, and the ones
# that make a call.
function _pc_split(text)
    refused = String[]
    called = String[]
    for m in eachmatch(r"^function ((?:give|take)_\w+)\([^\n]*\n(.*?)^end$"ms, text)      # the library's own
        body = m.captures[2]
        occursin(r"its padding in none|byte-blob struct by value", body) ? push!(refused, String(m.captures[1])) :
        occursin(r"ccall\(|@ccall", body) && push!(called, String(m.captures[1]))
    end
    return (sort!(unique!(refused)), sort!(unique!(called)))
end

# Every struct definition of the text, as written: `name => text`.
_pc_structs(text) = Dict(String(m.captures[1]) => String(m.match)
                         for m in eachmatch(r"^struct (\w+)\n.*?^end$"ms, text))

_pc_wrap(abi) = let cfg = _pc_config()
    _PC_W.generate_introspective_module_c(cfg, _pc_libref(), _pc_metadata(), "PadClass",
                                          _PC_W.create_type_registry(cfg), true; abi = abi)
end

@testset "A small record whose padding decides how C passes it" begin
    @testset "the rule" begin
        mis = _PC_W._c_padding_misstated
        # struct { float a; double b; }: four bytes of padding beside the float.
        @test mis([4:7], [:sse, :sse])
        # struct { double a; float b; }: at the end.
        @test mis([12:15], [:sse, :sse])
        # struct { float a; void *b; }
        @test mis([4:7], [:sse, :int])
        # Twelve bytes, and no member in the last four: one class for two eightbytes.
        @test mis([8:11], [:int])
        # Padding beside an integer member is INTEGER on both views.
        @test !mis([4:7], [:int, :sse])
        @test !mis([12:15], [:sse, :int])
        @test !mis([1:3], [:int])
        # A range over two eightbytes is judged in both.
        @test mis([4:11], [:int, :sse]) && !mis([4:11], [:int, :int])
        # A return: C leaves the register of a padding-only eightbyte unset and
        # nobody reads the padding; a class that differs is still a misstatement.
        @test !mis([8:11], [:int]; ret = true)
        @test mis([4:7], [:sse, :sse]; ret = true)
        # No padding written, or no classes (a MEMORY record, facts that cannot be read).
        @test !mis(UnitRange{Int}[], [:sse, :sse])
        @test !mis([4:7], nothing)
        body = _PC_W._c_padding_trap_body("take_fd", ["takes `fd` by value"])
        @test occursin("ABI Safety Trap: cannot call 'take_fd' through ccall. It takes `fd` by value.", body)
        @test occursin("its padding in none", body) && occursin("through a pointer", body)
        @test Meta.parse(body) isa Expr                       # one statement of a function body
    end

    @testset "the rule: Julia's alignment makes the gap" begin
        nat = _PC_W._c_natural_layout
        # (offset, size, alignment) of each field's Julia type, and the record's size and alignment.
        @test nat([(0, 4, 4), (8, 8, 8)], 16, 8)              # float, double
        @test nat([(0, 8, 8), (8, 4, 4)], 16, 8)              # double, float: the tail too
        @test nat([(0, 4, 4), (4, 4, 4)], 8, 4)               # nothing to make
        # Twelve bytes, of which Julia's layout of the fields makes eight.
        @test !nat([(0, 4, 4), (4, 3, 1), (7, 1, 1)], 12, 4)
        # A member C aligns beyond its type (`_Alignas(8) float b`).
        @test !nat([(0, 4, 4), (8, 4, 4)], 16, 8)
        # A record aligned beyond its fields (`aligned(16)`): Julia's struct is 8.
        @test !nat([(0, 4, 4), (8, 8, 8)], 16, 16)
        # Overlapping fields, and no fields.
        @test !nat([(0, 8, 8), (4, 4, 4)], 8, 8)
        @test !nat(Tuple{Int,Int,Int}[], 8, 8)

        drop = _PC_W._c_padding_fields_dropped
        @test drop([4:7], [:sse, :sse], [(0, 4, 4), (8, 8, 8)], 16, 8)
        @test drop([12:15], [:sse, :sse], [(0, 8, 8), (8, 4, 4)], 16, 8)
        # Padding beside an integer is what C passes too: the struct keeps it.
        @test !drop([4:7], [:int, :sse], [(0, 4, 4), (8, 8, 8)], 16, 8)
        # Misstated, but Julia's layout cannot make the gap: kept, and refused.
        @test !drop([8:11], [:int], [(0, 4, 4), (4, 3, 1), (7, 1, 1)], 12, 4)
        # No padding, or no classes.
        @test !drop(UnitRange{Int}[], [:sse, :sse], [(0, 4, 4), (4, 4, 4)], 8, 4)
        @test !drop([4:7], nothing, [(0, 4, 4), (8, 8, 8)], 16, 8)
    end

    # Through the C wrapper on SysV: padding no alignment of Julia's makes, a
    # record holding one, an over-aligned record, and a union with a float in
    # an eightbyte of its own. Everything else makes the call: the records
    # whose padding the struct leaves out, the pointer variant, padding beside
    # an integer, no padding, a record too large for registers, a union an
    # integer member decides, and a return whose spare eightbyte is padding
    # alone.
    refused_sysv = ["give_fu", "take_fda", "take_ffa", "take_fu", "take_ht", "take_mixed", "take_tail"]
    called_sysv = ["give_fd", "give_id", "give_iu", "give_tail", "take_big", "take_df", "take_di", "take_fd",
                   "take_fd_and", "take_fd_and_Cint", "take_fd_ptr", "take_ff", "take_fp", "take_id", "take_iu",
                   "take_outer"]
    # What every struct is, on every host.
    without_padding = Dict(
        "fd" => "struct fd\n    a::Cfloat\n    b::Cdouble\nend",
        "df" => "struct df\n    a::Cdouble\n    b::Cfloat\nend",
        "fp" => "struct fp\n    a::Cfloat\n    b::Ptr{Cvoid}\nend",
        "mixed_s" => "struct mixed_s\n    a::Clonglong\n    b::Cfloat\nend",
        "outer" => "struct outer\n    inner::fd\nend",
        "ht" => "struct ht\n    t::tail\n    f::Cfloat\nend")
    with_padding = Dict(
        "tail" => "struct tail\n    a::Cint\n    b::NTuple{3, UInt8}\n    c::UInt8\n    _pad_tail::NTuple{4, UInt8}\nend",
        "fda" => "struct fda\n    a::Cfloat\n    _pad_0::NTuple{4, UInt8}\n    b::Cdouble\nend",
        "ffa" => "struct ffa\n    a::Cfloat\n    _pad_0::NTuple{4, UInt8}\n    b::Cfloat\n    _pad_tail::NTuple{4, UInt8}\nend",
        "id" => "struct id\n    a::Cint\n    _pad_0::NTuple{4, UInt8}\n    b::Cdouble\nend",
        "di" => "struct di\n    a::Cdouble\n    b::Cint\n    _pad_tail::NTuple{4, UInt8}\nend",
        "big" => "struct big\n    a::Cfloat\n    _pad_0::NTuple{4, UInt8}\n    b::Cdouble\n    c::Cdouble\nend")

    @testset "the C generator, SysV" begin
        code = _pc_wrap(:sysv)
        (refused, called) = _pc_split(code)
        @test refused == refused_sysv
        @test called == called_sysv
        structs = _pc_structs(code)
        for (name, want) in merge(without_padding, with_padding)
            @test (name, get(structs, name, "missing")) == (name, want)
        end
        @test occursin("# No padding fields: Julia's alignment makes the same gaps", code)
        @test occursin("It takes `tail` by value.", code)
        @test occursin("It takes `ht` by value.", code)        # a record holding one that keeps its padding
        @test !occursin("It takes `outer` by value.", code)    # a record holding one that does not
        @test _PC_W._assert_wrapper_loadable(code, "PadClass") === nothing
    end

    # Win64 passes a record by its size, and AAPCS64 one that is no homogeneous
    # floating aggregate by its size: the struct's bytes go where C's do, with
    # or without padding fields.
    for abi in (:win64, :aapcs64)
        @testset "the C generator, $abi: nothing to refuse" begin
            code = _pc_wrap(abi)
            (refused, called) = _pc_split(code)
            @test refused == String[]
            @test called == sort!(vcat(refused_sysv, called_sysv))
            @test !occursin("its padding in none", code)
        end
    end

    # Consumer code names a struct's fields, so which ones it has is decided
    # by SysV's rule wherever the library is wrapped.
    @testset "the field list is the same on every convention" begin
        by_abi = Dict(abi => _pc_structs(_pc_wrap(abi)) for abi in (:sysv, :win64, :aapcs64))
        compared = 0
        for name in sort!(collect(keys(by_abi[:sysv])))
            @test (name, by_abi[:win64][name]) == (name, by_abi[:sysv][name])
            @test (name, by_abi[:aapcs64][name]) == (name, by_abi[:sysv][name])
            compared += 1
        end
        @test compared == length(by_abi[:sysv]) >= length(without_padding) + length(with_padding)
    end
end
