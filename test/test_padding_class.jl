# =============================================================================
# A small record whose padding decides how C passes it (2026-11-28)
#
# `struct fd { float a; double b; }` is two SSE eightbytes to C on x86-64
# SysV: padding belongs to no class. The C generator's struct for it holds
# the four bytes between the members as `_pad_0::NTuple{4, UInt8}`, and
# Julia's `ccall` classes an eightbyte from every field in it, so the first
# one was INTEGER: `take_fd(struct fd)` read XMM0 and was sent RDI, and a
# returned `fd` came back as garbage, with no error. A record whose last
# eight bytes no member is in (`int : 7` at the end) is the same case: C
# passes one register fewer.
#
# `_c_padding_misstated` compares the bytes the emitter wrote as padding with
# the record's eightbyte classes from its DWARF facts, and such a call is a
# refusal that says so, on both of GeneratorC's emission paths.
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
            _pc_fn("give_id", [("a", "int", "Cint"), ("b", "double", "Cdouble")], ("id", "id")),
            _pc_fn("take_id", by("id"), ("double", "Cdouble")),
            _pc_fn("take_di", by("di"), ("double", "Cdouble")),
            _pc_fn("take_ff", by("ff"), ("double", "Cdouble")),
            _pc_fn("take_big", by("big"), ("double", "Cdouble")),
        ],
        "struct_definitions" => Dict{String,Any}(
            "fd" => _pc_rec("0x10", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "double", "Cdouble", "0x8", 8)]),
            "df" => _pc_rec("0x10", [_pc_m("a", "double", "Cdouble", "0x0", 8), _pc_m("b", "float", "Cfloat", "0x8", 4)]),
            "fp" => _pc_rec("0x10", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "void*", "Ptr{Cvoid}", "0x8", 8)]),
            "tail" => _pc_rec("0xc", [_pc_m("a", "int", "Cint", "0x0", 4), _pc_m("b", "char[3]", "NTuple{3, UInt8}", "0x4", 3),
                                      _pc_m("c", "char", "UInt8", "0x7", 1)]),
            "outer" => _pc_rec("0x10", [_pc_m("inner", "fd", "fd", "0x0", 16)]),
            "id" => _pc_rec("0x10", [_pc_m("a", "int", "Cint", "0x0", 4), _pc_m("b", "double", "Cdouble", "0x8", 8)]),
            "di" => _pc_rec("0x10", [_pc_m("a", "double", "Cdouble", "0x0", 8), _pc_m("b", "int", "Cint", "0x8", 4)]),
            "ff" => _pc_rec("0x8", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "float", "Cfloat", "0x4", 4)]),
            "big" => _pc_rec("0x18", [_pc_m("a", "float", "Cfloat", "0x0", 4), _pc_m("b", "double", "Cdouble", "0x8", 8),
                                      _pc_m("c", "double", "Cdouble", "0x10", 8)]),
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
        occursin("its padding in none", body) ? push!(refused, String(m.captures[1])) :
        occursin(r"ccall\(|@ccall", body) && push!(called, String(m.captures[1]))
    end
    return (sort!(unique!(refused)), sort!(unique!(called)))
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
        # No padding written, or no classes (a MEMORY record, facts that cannot be read).
        @test !mis(UnitRange{Int}[], [:sse, :sse])
        @test !mis([4:7], nothing)
        body = _PC_W._c_padding_trap_body("take_fd", ["takes `fd` by value"])
        @test occursin("ABI Safety Trap: cannot call 'take_fd' through ccall. It takes `fd` by value.", body)
        @test occursin("its padding in none", body) && occursin("through a pointer", body)
        @test Meta.parse(body) isa Expr                       # one statement of a function body
    end

    padded = ["give_fd", "take_df", "take_fd", "take_fd_and", "take_fd_and_Cint", "take_fp", "take_outer", "take_tail"]
    agreed = ["give_id", "take_big", "take_di", "take_fd_ptr", "take_ff", "take_id"]

    @testset "the C generator, SysV" begin
        cfg = _pc_config()
        code = _PC_W.generate_introspective_module_c(cfg, _pc_libref(), _pc_metadata(), "PadClass",
                                                     _PC_W.create_type_registry(cfg), true; abi = :sysv)
        (refused, called) = _pc_split(code)
        @test refused == padded
        @test called == agreed
        # The struct is what it was: the refusal is about the call.
        @test occursin("struct fd\n    a::Cfloat\n    _pad_0::NTuple{4, UInt8}\n    b::Cdouble\nend", code)
        @test occursin("It returns `fd` by value.", code) && occursin("It takes `tail` by value.", code)
        @test occursin("It takes `outer` by value.", code)     # a record holding one
        @test _PC_W._assert_wrapper_loadable(code, "PadClass") === nothing
    end

    # Win64 passes a record by its size, and AAPCS64 one that is no homogeneous
    # floating aggregate by its size: the struct's bytes go where C's do.
    for abi in (:win64, :aapcs64)
        @testset "the C generator, $abi: nothing to refuse" begin
            cfg = _pc_config()
            code = _PC_W.generate_introspective_module_c(cfg, _pc_libref(), _pc_metadata(), "PadClass",
                                                         _PC_W.create_type_registry(cfg), true; abi = abi)
            (refused, _) = _pc_split(code)
            @test refused == String[]
            @test !occursin("its padding in none", code)
        end
    end
end
