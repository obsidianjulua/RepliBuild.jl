#!/usr/bin/env julia
# What a refusal of a `long double` by value says.
#
# A C++ function that takes or returns `long double` (or a binary128 scalar,
# `__float128`) by value is refused: Julia has no type for it, and neither a
# `ccall` nor a thunk carries one. That is right and documented
# (docs/src/calling.md, "long double"). The reason the Tier 2 stub gave was
# not: `FunctionGen.by_value_crossing` answers `:opaque` for the scalar as for
# a record it cannot type, and GeneratorCpp explained every `:opaque` crossing
# as "that record's layout is not in this library's DWARF", with advice to
# build with `-fstandalone-debug`, which cannot change a scalar (imath's
# `Math<long double>::sqrt`, boostmultiprecision's `__float128`, yamlcpp). The
# stub's docstring meanwhile advertised the `NTuple{2, UInt64}` the type map
# spells the return as.
#
# `thunk_crossings` now keeps such a scalar apart (`scalar_trap`, by position:
# the parameter's name, or the return) and `_thunk_trap_msg` explains it as
# itself. A record whose layout is really missing keeps its message byte for
# byte, and is never called a `long double`. A record that is one `long
# double`, returned by value on SysV, says so in the convention's refusal.
#
# Library-free: synthetic metadata through the real generator.
#
# Negative check: give `_thunk_trap_msg` back the old behaviour (the scalar
# phrase in `layout_trap`) and the testsets on the message fail.

using Test
using RepliBuild
using Libdl

const UFT_W = RepliBuild.Wrapper
const UFT_F = RepliBuild.JLCSIRGenerator.FunctionGen

_uft_p(name, ct, jt) = Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => jt)
_uft_fn(name, mangled, demangled, params, ret_c, ret_jl) = Dict{String,Any}(
    "name" => name, "mangled" => mangled, "demangled" => demangled,
    "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => false,
    "exported" => true, "has_object_pointer" => nothing,
    "parameters" => Any[params...],
    "return_type" => Dict{String,Any}("c_type" => ret_c, "julia_type" => ret_jl, "size" => 0))

const _UFT_LAYOUT = "and that record's layout is not in this library's DWARF, so no call could pass it " *
                    "correctly. A type only declared here (header-only, constructor homing) is recovered by " *
                    "building with `-Xclang -fno-use-ctor-homing` or `-fstandalone-debug` in [compile] flags; " *
                    "otherwise keep the function out with [wrap] exclude_symbols."
const _UFT_ADVICE = "Keep the function out with [wrap] exclude_symbols, or wrap a shim that takes and returns " *
                    "`double` (a [wrap.macros] entry of the same name) or passes the value by pointer."

const _UFT_FUNCS = Any[
    _uft_fn("ld_half", "_Z7ld_halfe", "ld_half(long double)",
            [_uft_p("x", "long double", "Any")], "long double", "NTuple{2, UInt64}"),
    # unnamed, and const: still a scalar by value
    _uft_fn("ld_scale", "_Z8ld_scaleKei", "ld_scale(long double, int)",
            [_uft_p("", "const long double", "Any"), _uft_p("n", "int", "Cint")], "int", "Cint"),
    _uft_fn("q_twice", "_Z7q_twiceg", "q_twice(__float128)",
            [_uft_p("v", "__float128", "Any")], "__float128", "Any"),
    # a record that is only declared: its layout is what is missing
    _uft_fn("takes_decl", "_Z10takes_decl4Decl", "takes_decl(Decl)",
            [_uft_p("d", "Decl", "Decl")], "int", "Cint"),
    # both at once: each cause says its own
    _uft_fn("both", "_Z4both4Decle", "both(Decl, long double)",
            [_uft_p("d", "Decl", "Decl"), _uft_p("y", "long double", "Any")], "int", "Cint"),
    # a pointer and a reference to one are addresses
    _uft_fn("ld_ptr", "_Z6ld_ptrPe", "ld_ptr(long double*)",
            [_uft_p("p", "long double*", "Ptr{Cvoid}")], "int", "Cint"),
]

function _uft_generate(funcs; structs = Dict{String,Any}(), record_abi = Dict{String,Any}())
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "uftsynth"
    root = "$(escape_string(dir))"
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    meta = Dict{String,Any}("functions" => funcs, "globals" => Dict{String,Any}(),
                            "struct_definitions" => structs, "record_abi" => record_abi)
    said = Ref("")
    res = mktemp() do path, io
        r = redirect_stdout(io) do
            UFT_W.generate_introspective_module_cpp(cfg, libref, meta, "UftSynth",
                                                    UFT_W.create_type_registry(cfg), true)
        end
        close(io)
        said[] = read(path, String)
        r
    end
    return (res isa Tuple ? res[1] : res, said[])
end

# The function's chunk, its docstring included.
function _uft_chunk(out, name)
    m = match(Regex("\"\"\"\\n    $(name)\\(.*?^end\$", "ms"), out)
    return m === nothing ? "" : m.match
end
_uft_error(out, name) = (m = match(r"Base\.error\((\"(?:[^\"\\]|\\.)*\")\)", _uft_chunk(out, name));
                         m === nothing ? "" : Meta.parse(m.captures[1]))

@testset "a long double by value is refused as itself" begin
    @testset "thunk_crossings keeps the scalar apart" begin
        c = UFT_F.thunk_crossings(_UFT_FUNCS[1], Dict{String,Any}(), Dict{String,Any}())
        @test c.scalar_trap == "takes `long double` x by value and returns `long double` by value"
        @test c.scalar_types == ["long double"]
        @test c.layout_trap === nothing && c.abi_trap === nothing && c.conflict_trap === nothing
        # The combined reason (the .mlir comment, a pure virtual's refusal) says why too.
        @test c.trap == "takes `long double` x by value and returns `long double` by value: Julia has no " *
                        "type for `long double`, and neither a `ccall` nor a thunk carries one by value"
        c2 = UFT_F.thunk_crossings(_UFT_FUNCS[2], Dict{String,Any}(), Dict{String,Any}())
        @test c2.scalar_trap == "takes `long double` by value as parameter 1"
        c3 = UFT_F.thunk_crossings(_UFT_FUNCS[3], Dict{String,Any}(), Dict{String,Any}())
        @test c3.scalar_types == ["__float128"] && c3.layout_trap === nothing
        # A record with no layout is still a layout trap, and nothing else.
        c4 = UFT_F.thunk_crossings(_UFT_FUNCS[4], Dict{String,Any}(), Dict{String,Any}())
        @test c4.scalar_trap === nothing && c4.layout_trap == "takes `Decl` by value"
        @test !occursin("long double", c4.trap)
        # A pointer to one is an address: no trap at all.
        @test UFT_F.thunk_crossings(_UFT_FUNCS[6], Dict{String,Any}(), Dict{String,Any}()).trap === nothing
    end

    (out, said) = _uft_generate(_UFT_FUNCS)

    @testset "the stub's message" begin
        @test _uft_error(out, "ld_half") ==
              "ABI Safety Trap: cannot call 'ld_half' (ld_half(long double)). It takes `long double` x by value " *
              "and returns `long double` by value. Julia has no type for `long double`, and neither a `ccall` " *
              "nor a thunk carries one by value, so no call could pass it. " * _UFT_ADVICE
        @test _uft_error(out, "ld_scale") ==
              "ABI Safety Trap: cannot call 'ld_scale' (ld_scale(long double, int)). It takes `long double` by " *
              "value as parameter 1. Julia has no type for `long double`, and neither a `ccall` nor a thunk " *
              "carries one by value, so no call could pass it. " * _UFT_ADVICE
        @test _uft_error(out, "q_twice") ==
              "ABI Safety Trap: cannot call 'q_twice' (q_twice(__float128)). It takes `__float128` v by value " *
              "and returns `__float128` by value. Julia has no type for `__float128`, and neither a `ccall` " *
              "nor a thunk carries one by value, so no call could pass it. " * _UFT_ADVICE
        # A really missing layout keeps its message byte for byte.
        @test _uft_error(out, "takes_decl") ==
              "ABI Safety Trap: cannot call 'takes_decl' (takes_decl(Decl)). It takes `Decl` by value, " * _UFT_LAYOUT
        # Both: the scalar first, then the record, each with its own advice.
        @test _uft_error(out, "both") ==
              "ABI Safety Trap: cannot call 'both' (both(Decl, long double)). It takes `long double` y by value. " *
              "Julia has no type for `long double`, and neither a `ccall` nor a thunk carries one by value, so " *
              "no call could pass it. " * _UFT_ADVICE * " It takes `Decl` by value, " * _UFT_LAYOUT
        # None of the scalar refusals blames a layout.
        for f in ("ld_half", "ld_scale", "q_twice")
            @test !occursin("layout", _uft_error(out, f))
            @test !occursin("standalone-debug", _uft_error(out, f))
        end
    end

    @testset "the stub's docstring agrees" begin
        ch = _uft_chunk(out, "ld_half")
        @test occursin("\n    ld_half(x::Any)\n", ch)               # no `-> NTuple{2, UInt64}`
        @test !occursin("NTuple{2, UInt64}", ch)
        @test occursin("# Refused\nCalling it raises an `ABI Safety Trap`: it takes `long double` x by value " *
                       "and returns `long double` by value. Julia has no type for `long double`, and neither " *
                       "a `ccall` nor a thunk carries one by value.\n", ch)
        @test !occursin("# Returns", ch)
        # A refusal for another reason keeps its docstring as it was.
        @test occursin("# Returns\n- `Cint`", _uft_chunk(out, "takes_decl"))
        # The module still parses, docstrings included.
        @test Meta.parseall(out).head === :toplevel
    end

    @testset "the wrap line" begin
        @test occursin("  wrap: 4 function(s) take or return `__float128` or `long double` by value and are " *
                       "refusals (Julia has no type for `__float128` or `long double`, and neither a `ccall` " *
                       "nor a thunk carries one by value; a shim taking `double` or a pointer can be wrapped " *
                       "instead): both, ld_half, ld_scale, q_twice", said)
    end

    @testset "the plain-call path's stub (noexcept) says the same in its docstring" begin
        f = _uft_fn("ld_quick", "ld_quick", "ld_quick", [_uft_p("x", "long double", "Any")],
                    "long double", "NTuple{2, UInt64}")
        f["is_noexcept"] = true
        f["nounwind"] = true
        (pout, psaid) = _uft_generate(Any[f])
        ch = _uft_chunk(pout, "ld_quick")
        @test occursin("80-bit x87", ch)                              # the plain path's own body
        @test occursin("\n    ld_quick(x::Any)\n", ch) && !occursin("NTuple{2, UInt64}", ch)
        @test occursin("# Refused\nCalling it raises an `ABI Safety Trap`: it takes `long double` x by value " *
                       "and returns `long double`. Julia has no type for `long double`", ch)
        @test occursin("  wrap: 1 function(s) take or return `long double` by value and are refusals", psaid)
    end

    @testset "a record that is one long double, returned on SysV" begin
        structs = Dict{String,Any}("LD1" => Dict{String,Any}(
            "kind" => "struct", "byte_size" => "0x10",
            "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "long double",
                                              "julia_type" => "NTuple{2, UInt64}", "offset" => "0x0", "size" => 16)]))
        record_abi = Dict{String,Any}("LD1" => Dict{String,Any}("byte_size" => "0x10", "empty" => false,
                                                                 "pass" => "value"))
        ret = _uft_fn("make_ld1", "_Z8make_ld1v", "make_ld1()", Any[], "LD1", "LD1")
        arg = _uft_fn("take_ld1", "_Z8take_ld13LD1", "take_ld1(LD1)", [_uft_p("r", "LD1", "LD1")], "int", "Cint")
        cr = UFT_F.thunk_crossings(ret, structs, record_abi; abi = :sysv)
        @test cr.scalar_trap === nothing && cr.layout_trap === nothing
        @test cr.abi_trap == "returns `LD1` by value, which SysV returns on the x87 stack (st0), where a " *
                             "thunk does not look: the record is one `long double`"
        # As a parameter it is MEMORY class, which a thunk passes.
        @test UFT_F.thunk_crossings(arg, structs, record_abi; abi = :sysv).trap === nothing
    end
end
