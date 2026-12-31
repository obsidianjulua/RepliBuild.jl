# =============================================================================
# SysV record classes from DWARF facts (library-free, CI-safe)
#
# `FunctionGen.sysv_record_abi` classifies a by-value record for x86-64 SysV
# from its metadata (members at their offsets, bitfields by bit range, nested
# records, unions, the scalar kinds, DW_AT_alignment), `sysv_call_fact` spells
# the verdict the thunk generator states on a `jlcs.ffe_call`/`jlcs.try_call`
# (`sysv_args`, `sysv_ret`), and `sysv_trap_reason` names what a SysV host
# refuses. The dialect used to classify from StructGen's emitted body, which
# cannot carry these facts; test_sysv_abi_oracle.jl (devtests) diffs the
# result against LLVM's own classifier and test_sysv_live.jl calls the records.
# This file pins the rules on synthetic metadata, one record per rule, with no
# toolchain, and that the generator states them on the call.
# =============================================================================

using Test
using RepliBuild

const _SRFG = RepliBuild.JLCSIRGenerator.FunctionGen
const _SRSG = RepliBuild.JLCSIRGenerator.StructGen

_srm(name, ct, off, size; jt = "Any", kw...) =
    Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => jt, "offset" => off, "size" => size,
                     (String(k) => v for (k, v) in kw)...)
_srbit(name, ct, bits, at; size = 4) =
    Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => "Cint", "offset" => nothing,
                     "size" => size, "bit_size" => bits, "data_bit_offset" => at)
_srrec(size, members...; kind = "struct", kw...) =
    Dict{String,Any}("kind" => kind, "byte_size" => "0x" * string(size, base = 16),
                     "members" => Any[members...], (String(k) => v for (k, v) in kw)...)
_srfn(name, ret, params...) =
    Dict{String,Any}("name" => name, "mangled" => name,
                     "parameters" => Any[Dict{String,Any}("name" => "p$i", "c_type" => t) for (i, t) in enumerate(params)],
                     "return_type" => Dict{String,Any}("c_type" => ret))

const _SR = Dict{String,Any}(
    # an eightbyte holding a float and padding is SSE
    "c_f_d"    => _srrec(16, _srm("x", "float", "0x0", 4), _srm("y", "double", "0x8", 8)),
    "c_d_f"    => _srrec(16, _srm("d", "double", "0x0", 8), _srm("f", "float", "0x8", 4)),
    "c_p_f"    => _srrec(16, _srm("p", "void*", "0x0", 8), _srm("f", "float", "0x8", 4)),
    "c_ubf_f"  => _srrec(8, _srm("f", "float", "0x4", 4)),                 # { int : 32; float f; }
    "c_al16_f" => _srrec(16, _srm("f", "float", "0x0", 4; alignment = 16)),
    "c_cf"     => _srrec(8, _srm("z", "complex float", "0x0", 8; jt = "ComplexF32")),
    "c_cd"     => _srrec(16, _srm("z", "complex double", "0x0", 16; jt = "ComplexF64")),
    "c_wrap_df" => _srrec(16, _srm("in", "c_d_f", "0x0", 16; jt = "c_d_f")),
    # a low eightbyte of padding is passed nowhere
    "c_ubf_d"  => _srrec(16, _srm("d", "double", "0x8", 8)),               # { long long : 64; double d; }
    # controls
    "c_f_i"    => _srrec(8, _srm("x", "float", "0x0", 4), _srm("i", "int", "0x4", 4)),
    "c_c_d"    => _srrec(16, _srm("c", "char", "0x0", 1), _srm("d", "double", "0x8", 8)),
    "c_fa3"    => _srrec(12, _srm("v", "float[3]", "0x0", 12; jt = "NTuple{3, Cfloat}")),
    "c_d3"     => _srrec(24, _srm("a", "double", "0x0", 8), _srm("b", "double", "0x8", 8), _srm("c", "double", "0x10", 8)),
    # misaligned fields make a record MEMORY, through a nested record or a union
    "c_s_f"    => _srrec(8, _srm("s", "short", "0x0", 2), _srm("f", "float", "0x4", 4)),
    "c_pk_sf"  => _srrec(9, _srm("c", "char", "0x0", 1), _srm("in", "c_s_f", "0x1", 8; jt = "c_s_f")),
    "c_pk_ci"  => _srrec(5, _srm("c", "char", "0x0", 1), _srm("i", "int", "0x1", 4)),
    "c_pk_ii"  => _srrec(8, _srm("a", "int", "0x0", 4), _srm("b", "int", "0x4", 4)),     # packed, but every field aligned
    "c_u_pk"   => _srrec(8, _srm("p", "c_pk_ci", "0x0", 5; jt = "c_pk_ci"), _srm("i", "int", "0x0", 4); kind = "union"),
    "c_al8_c"  => _srrec(8, _srm("x", "char", "0x0", 1); alignment = 8),
    "c_pk_alnest" => _srrec(9, _srm("c", "char", "0x0", 1), _srm("s", "c_al8_c", "0x1", 8; jt = "c_al8_c"); alignment = 1),
    # bitfields classify by their bits, with no alignment check
    "c_pp1_bf" => _srrec(5, _srm("c", "char", "0x0", 1), _srbit("b", "int", 31, 8); alignment = 1),
    "c_bf2_f"  => _srrec(8, _srbit("a", "int", 3, 0), _srbit("b", "int", 5, 3), _srm("f", "float", "0x4", 4)),
    "c_bf_f"   => _srrec(8, _srbit("a", "int", 3, 0), _srm("f", "float", "0x4", 4)),
    # unions merge every member
    "c_u_fi"   => _srrec(4, _srm("f", "float", "0x0", 4), _srm("i", "int", "0x0", 4); kind = "union"),
    "c_u_ff"   => _srrec(4, _srm("f", "float", "0x0", 4), _srm("g", "float", "0x0", 4); kind = "union"),
    "c_u_ld_i" => _srrec(16, _srm("x", "long double", "0x0", 16), _srm("i", "int", "0x0", 4); kind = "union"),
    # x87, __int128, over-alignment
    "c_ld"     => _srrec(16, _srm("x", "long double", "0x0", 16)),
    "c_i128"   => _srrec(16, _srm("x", "__int128", "0x0", 16; jt = "Int128")),
    "c_i128_l" => _srrec(32, _srm("x", "__int128", "0x0", 16; jt = "Int128"), _srm("y", "long long", "0x10", 8)),
    "c_al16_big" => _srrec(32, _srm("a", "long long", "0x0", 8), _srm("b", "long long", "0x8", 8),
                           _srm("c", "long long", "0x10", 8); alignment = 16),
    "c_pk_c_ld" => _srrec(17, _srm("c", "char", "0x0", 1), _srm("x", "long double", "0x1", 16)),
    # padding only, and empty
    "c_pad_only" => _srrec(4),                                              # { int : 32; }
    "c_empty"  => _srrec(0),
    # enums, typedefs and what cannot be read
    "__enum__Kind" => Dict{String,Any}("kind" => "enum", "byte_size" => "0x4", "julia_type" => "Cint",
                                       "underlying_type" => "int", "enumerators" => Any[]),
    "c_e_f"    => _srrec(8, _srm("k", "Kind", "0x0", 4; jt = "Kind"), _srm("f", "float", "0x4", 4)),
    "c_real2"  => _srrec(8, _srm("x", "real", "0x0", 4; jt = "Cfloat"), _srm("y", "real", "0x4", 4; jt = "Cfloat")),
    "c_mystery" => _srrec(8, _srm("m", "mystery_t", "0x0", 8)),
    "c_big_mystery" => _srrec(24, _srm("m", "mystery_t", "0x0", 8), _srm("a", "long long", "0x8", 8),
                              _srm("b", "long long", "0x10", 8)),
    "c_flex"   => _srrec(8, _srm("n", "int", "0x0", 4), _srm("tail", "int[]", "0x4", 0)),
    # a `const` inside template arguments is part of the name (Eigen's
    # `TransposeImpl<const Matrix<…>, Dense>`, `Ref<const …>`)
    "Ptr<const double>"  => _srrec(8, _srm("p", "const double *", "0x0", 8; jt = "Ptr{Cdouble}")),
    "Base<const double>" => _srrec(1),
    "Head<const double>" => _srrec(8, _srm("h", "const double", "0x0", 8; jt = "Cdouble")),
    "Pair2<const float>" => _srrec(8, _srm("a", "const float", "0x0", 4), _srm("b", "const float", "0x4", 4)),
    "View<double>"   => _srrec(16, _srm("data", "Ptr<const double>", "0x0", 8), _srm("n", "long", "0x8", 8);
                               base_classes = Any[Dict{String,Any}("type" => "Base<const double>", "offset" => 0,
                                                                   "empty" => true)]),
    "Tagged<double>" => _srrec(16, _srm("t", "double", "0x8", 8);
                               base_classes = Any[Dict{String,Any}("type" => "Head<const double>", "offset" => 0)]),
    "c_mixed"  => _srrec(12, _srm("f", "const Pair2<const float>", "0x0", 8), _srm("k", "int", "0x8", 4)),
    # an enum only declared, which the build spells as its integer (`declared_enum`)
    "c_decl_e" => _srrec(8, _srm("e", "unsigned char", "0x0", 1; jt = "UInt8", declared_enum = "E"),
                         _srm("w", "int", "0x4", 4)),
)

@testset "SysV record classes from DWARF facts" begin
    abi(k) = _SRFG.sysv_record_abi(k, _SR)
    fact(k) = _SRFG.sysv_call_fact(abi(k))

    @testset "padding never classifies" begin
        for k in ("c_f_d", "c_d_f", "c_cd", "c_wrap_df")
            @test (k, fact(k)) == (k, "regs:sse,sse")
        end
        @test fact("c_p_f") == "regs:int,sse"
        @test fact("c_ubf_f") == "regs:sse"
        @test fact("c_al16_f") == "regs:sse"          # the high eightbyte is padding: dropped
        @test fact("c_cf") == "regs:sse"
        @test fact("c_ubf_d") == "regs:none,sse"      # the low eightbyte is padding: passed nowhere
        @test fact("c_f_i") == "regs:int"
        @test fact("c_c_d") == "regs:int,sse"
        @test fact("c_fa3") == "regs:sse,sse"
        @test fact("c_d3") == "mem:8"
    end

    @testset "a misaligned field anywhere is MEMORY" begin
        @test fact("c_pk_ci") == "mem:8"
        @test fact("c_pk_sf") == "mem:8"              # the float inside the nested record sits at 5
        @test fact("c_u_pk") == "mem:8"               # a union member's member
        @test fact("c_pk_alnest") == "mem:8"          # the nested record's own position, not its one char
        @test fact("c_al8_c") == "regs:int"
        @test fact("c_pk_ii") == "regs:int"           # packed, yet every field is where it would be anyway
        @test abi("c_pk_ci").align == 1               # no DW_AT_alignment: lowered until the layout fits
        @test abi("c_pk_ii").align == 4
    end

    @testset "bitfields classify by bit range" begin
        @test fact("c_pp1_bf") == "regs:int"
        @test fact("c_bf2_f") == "regs:int"           # merged with the float: INTEGER
        @test fact("c_bf_f") == "regs:int"
    end

    @testset "unions merge every member" begin
        @test fact("c_u_fi") == "regs:int"
        @test fact("c_u_ff") == "regs:sse"
        @test fact("c_u_ld_i") == "mem:16"            # X87UP under INTEGER: memory
    end

    @testset "long double, __int128, 16-aligned records" begin
        @test abi("c_ld").kind === :x87
        @test fact("c_ld") == "mem:16"                # as an argument
        @test fact("c_i128") == "regs:int,int"
        @test fact("c_i128_l") == "mem:16"
        @test fact("c_al16_big") == "mem:16"
        @test abi("c_pk_c_ld").align == 1             # 16 does not fit 17 bytes: clang's packed alignment
        @test fact("c_pk_c_ld") == "mem:8"
    end

    @testset "padding only, empty, enums, typedefs" begin
        @test abi("c_pad_only").kind === :ignore
        @test fact("c_pad_only") == "ignore"
        @test abi("c_empty").kind === :ignore
        @test fact("c_e_f") == "regs:int"
        @test fact("c_real2") == "regs:sse"           # a typedef'd float, read through julia_type
    end

    @testset "a const inside template arguments, and an enum only declared" begin
        # Only a qualifier of the type itself is cut.
        norm = _SRFG._sysv_norm
        @test norm("const Ptr<const double>") == "Ptr<const double>"
        @test norm("Foo<const A<volatile B>> const") == "Foo<const A<volatile B>>"
        @test norm("const  unsigned   int") == "unsigned int"
        @test norm("constant_t") == "constant_t"
        @test fact("View<double>") == "regs:int,int"      # a member, and an empty base, named with `const T`
        @test fact("Tagged<double>") == "regs:sse,sse"    # the first double is the base's
        @test fact("c_mixed") == "regs:sse,int"           # `const Pair2<const float>`: both qualifiers
        for k in ("View<double>", "Tagged<double>", "c_mixed")
            @test (k, _SRFG.sysv_trap_reason(k, _SR; ret = true, abi = :sysv)) == (k, nothing)
        end
        @test fact("c_decl_e") == "regs:int"
    end

    @testset "a cast or a declarator inside template arguments" begin
        # `(Tag)1` in `Cell<2, (Tag)1>[2]` was read as a function pointer's
        # paren: the member was no array, the record refused at 16 bytes or
        # less, and stated `mem:8` where a SIMD member aligns it to 16.
        mem(ct, size; jt = "Any", kw...) = _srrec(size, _srm("c", ct, "0x0", size; jt, kw...))
        t = Dict{String,Any}(
            "__enum__Tag" => Dict{String,Any}("kind" => "enum", "byte_size" => 4),
            # { Step f; double w; } named by its argument
            "Slot<int (*)(int)>" => _srrec(16, _srm("f", "function_ptr(int; int)*", "0x0", 8; jt = "Ptr{Cvoid}"),
                                           _srm("w", "double", "0x8", 8)),
            "one_slot" => mem("Slot<int (*)(int)>", 16; jt = "Slot<int (*)(int)>"),
            "Named<(&global)>" => _srrec(8, _srm("d", "double", "0x0", 8)),
            "one_named" => _srrec(16, _srm("n", "Named<(&global)>", "0x0", 8), _srm("i", "long", "0x8", 8)),
            "two_steps" => mem("function_ptr(int; int)*[2]", 16; jt = "NTuple{2, Ptr{Cvoid}}"),
            "array_ptr" => _srrec(16, _srm("p", "int (*)[4]", "0x0", 8), _srm("d", "double", "0x8", 8)))
        args = ["(Tag)1", "(Tag)-1", "(ns::Tag)0", "(short)-3", "(char)65", "1"]     # the last is the control
        for (i, a) in enumerate(args)
            t["Cell<2, $a>"] = _srrec(8, _srm("v", "float[2]", "0x0", 8; jt = "NTuple{2, Cfloat}"))
            t["Word<$a>"] = _srrec(4, _srm("i", "int", "0x0", 4; jt = "Cint"))
            t["Vec<4, $a>"] = _srrec(16, _srm("v", "float[4]", "0x0", 16; jt = "NTuple{4, Cfloat}"),
                                     _srm("data", "float[4]", "0x0", 16; jt = "NTuple{4, Cfloat}",
                                          vector_size = 16, alignment = 16); kind = "union")
            t["small$i"] = mem("Cell<2, $a>[2]", 16)
            t["grid$i"] = mem("Word<$a>[2][2]", 16)
            t["mixed$i"] = _srrec(16, _srm("w", "const Word<$a>[2]", "0x0", 8), _srm("d", "double", "0x8", 8))
            t["mid$i"] = mem("Cell<2, $a>[3]", 24)
            t["big$i"] = mem("Vec<4, $a>[2]", 32)
            t["sub$i"] = Dict{String,Any}("kind" => "struct", "byte_size" => 32, "members" => Any[],
                                          "base_classes" => Any[Dict{String,Any}("type" => "big$i", "offset" => 0)])
        end
        says(k) = (v = _SRFG.sysv_record_abi(k, t);
                   v.kind in (:unknown, :unstated) ? v.reason : _SRFG.sysv_call_fact(v))
        for (i, a) in enumerate(args),
            (k, want) in ("small" => "regs:sse,sse", "grid" => "regs:int,int", "mixed" => "regs:int,sse",
                          "mid" => "mem:8", "big" => "mem:16", "sub" => "mem:16")
            @test (k, a, says("$k$i")) == (k, a, want)
            @test (k, a, _SRFG.sysv_trap_reason("$k$i", t; ret = true, abi = :sysv)) == (k, a, nothing)
        end
        # A declarator inside the arguments is not the member's; outside it is.
        @test says("one_slot") == "regs:int,sse"
        @test says("one_named") == "regs:sse,int"
        @test says("two_steps") == "regs:int,int"         # an array of function pointers was one of them
        @test says("array_ptr") == "regs:int,sse"         # a pointer to an array is one pointer
        @test _SRFG._sysv_array("int (*)[4]") === nothing
        @test _SRFG._sysv_array("Cell<2, (Tag)1>[2][3]") == ("Cell<2, (Tag)1>", [2, 3])
        @test _SRFG._sysv_array("Cell<2, (Tag)1>") === nothing
        # And the body the thunk copies holds both pointers, not one and padding.
        map = RepliBuild.JLCSIRGenerator.map_cpp_type
        @test map("function_ptr(int; int)*[2]") == "!llvm.array<2 x !llvm.ptr>"
        @test map("function_ptr(void; int[4]*)*[2][3]") == "!llvm.array<2 x !llvm.array<3 x !llvm.ptr>>"
        @test map("function_ptr(int; int)*") == map("int (*)[4]") == "!llvm.ptr"
        steps = _SRFG.generate_function_thunks(Any[_srfn("take_steps", "int", "two_steps")], t; abi = :sysv)
        @test occursin("callee = @take_steps, sysv_args = [\"regs:int,int\"]", steps)
        @test !occursin("8 x i8", steps)
        # The generator states the slot's alignment, both ways.
        ir = _SRFG.generate_function_thunks(Any[_srfn("take_big", "float", "long", "big1"),
                                                _srfn("make_big", "big1")], t; abi = :sysv)
        @test occursin("callee = @take_big, sysv_args = [\"\", \"mem:16\"]", ir)
        @test occursin("callee = @make_big, sysv_ret = \"mem:16\"", ir)
    end

    @testset "what cannot be read" begin
        u = abi("c_mystery")
        @test u.kind === :unknown
        @test occursin("mystery_t", u.reason)
        @test_throws ArgumentError _SRFG.sysv_call_fact(u)
        @test fact("c_big_mystery") == "mem:8"        # over 16 bytes the member does not matter
        @test fact("c_flex") == "mem:8"               # a flexible array member
    end

    @testset "what a SysV host refuses, and Win64 does not" begin
        trap(k; ret) = _SRFG.sysv_trap_reason(k, _SR; ret = ret, abi = :sysv)
        @test trap("c_ld"; ret = false) === nothing
        @test occursin("st0", trap("c_ld"; ret = true))
        @test occursin("mystery_t", trap("c_mystery"; ret = false))
        @test trap("c_u_fi"; ret = true) === nothing
        @test trap("c_u_ld_i"; ret = true) === nothing
        @test trap("c_big_mystery"; ret = true) === nothing
        for k in ("c_ld", "c_mystery")
            @test (k, _SRFG.sysv_trap_reason(k, _SR; ret = true, abi = :win64)) == (k, nothing)
        end
        @test_throws ArgumentError _SRFG.sysv_trap_reason("c_ld", _SR; ret = true, abi = :aapcs32)
    end

    @testset "the generator states the class on the call" begin
        funcs = Any[_srfn("take_fd", "double", "c_f_d", "int"), _srfn("make_fd", "c_f_d"),
                    _srfn("take_ubfd", "double", "c_ubf_d"), _srfn("take_pad", "double", "c_pad_only", "int"),
                    _srfn("make_pad", "c_pad_only"), _srfn("take_ld", "double", "c_ld"),
                    _srfn("make_ld", "c_ld"), _srfn("take_mystery", "double", "c_mystery"),
                    _srfn("scalars", "double", "int", "double"), _srfn("take_big", "double", "c_al16_big")]
        # Generated for SysV on every host: an AArch64 host would state
        # AAPCS64's classes (test_aapcs64_record_abi.jl), a Windows one reads
        # none. Both other conventions are asked below by name.
        ir = _SRFG.generate_function_thunks(funcs, _SR; abi = :sysv)
        @test occursin("callee = @take_fd, sysv_args = [\"regs:sse,sse\", \"\"]", ir)
        @test occursin("callee = @make_fd, sysv_ret = \"regs:sse,sse\"", ir)
        @test occursin("callee = @take_ubfd, sysv_args = [\"regs:none,sse\"]", ir)
        @test occursin("callee = @take_pad, sysv_args = [\"ignore\", \"\"]", ir)
        @test occursin("callee = @make_pad, sysv_ret = \"ignore\"", ir)
        @test occursin("callee = @take_ld, sysv_args = [\"mem:16\"]", ir)
        @test occursin("callee = @take_big, sysv_args = [\"mem:16\"]", ir)
        # A call with no record by value states nothing, so its IR is unchanged.
        @test occursin("{ callee = @scalars }", ir)
        # A record whose class cannot be read states nothing either: on SysV it
        # never reaches a call (refused below), on Win64 the statement is not
        # read. Throwing instead took every thunk of a Win64 library with it.
        @test _SRFG.sysv_statement("c_mystery", _SR) == ""
        @test _SRFG.sysv_statement("c_f_d", _SR) == "regs:sse,sse"
        # The refusals, with the convention's own reason, apart from the layout
        # ones. SysV refuses the x87 return and the unreadable class; Win64
        # crosses both by size and reads no statement, so its module keeps the
        # SysV statement on `make_ld` and makes the call. Each convention is
        # asked by name, so this holds on every host.
        c = _SRFG.thunk_crossings(_srfn("make_ld", "c_ld"), _SR, Dict{String,Any}(); abi = :sysv)
        @test occursin("st0", c.abi_trap)
        @test c.layout_trap === nothing
        @test occursin(r"// no thunk for make_ld: returns `c_ld` by value, which SysV returns on the x87 stack", ir)
        @test occursin(r"// no thunk for take_mystery: takes `c_mystery` by value, whose SysV class cannot be read", ir)
        cw = _SRFG.thunk_crossings(_srfn("make_ld", "c_ld"), _SR, Dict{String,Any}(); abi = :win64)
        @test cw.trap === nothing
        irw = _SRFG.generate_function_thunks(funcs, _SR; abi = :win64)
        @test occursin("{ callee = @take_mystery }", irw)
        @test occursin("callee = @make_ld, sysv_ret = \"mem:16\"", irw)
    end

    @testset "StructGen emits long double, _Complex and __int128 at their size" begin
        # `long double` is the host's: x87 `f80` on x86-64, IEEE `f128` on
        # AArch64 (`C_LONG_DOUBLE_MLIR`); 16 bytes either way.
        ld = RepliBuild.C_LONG_DOUBLE_MLIR
        @test ld == (Sys.ARCH === :aarch64 ? "f128" : "f80")
        @test _SRSG.get_struct_definition_string("c_ld", _SR["c_ld"], _SR) ==
              "!jlcs.c_struct<\"c_ld\", [$ld], [[0 : i64]], packed = true>"
        @test _SRSG.get_llvm_equivalent_type_string("c_ld", _SR["c_ld"], _SR) == "!llvm.struct<packed ($ld) >"
        @test _SRSG.get_struct_definition_string("c_cd", _SR["c_cd"], _SR) ==
              "!jlcs.c_struct<\"c_cd\", [!llvm.struct<(f64, f64)>], [[0 : i64]], packed = true>"
        @test _SRSG.get_struct_definition_string("c_i128_l", _SR["c_i128_l"], _SR) ==
              "!llvm.struct<\"c_i128_l\", (i128, i64, !llvm.array<8 x i8>)>"
        # Measured as emitted: 16 bytes each, 16-aligned.
        @test _SRSG._mlir_layout("!llvm.struct<packed ($ld) >", _SR) == (16, 1)
        @test _SRSG._mlir_layout("!llvm.struct<(i128, i64, !llvm.array<8 x i8>)>", _SR) == (32, 16)
        @test _SRSG._mlir_layout("!llvm.struct<(f32, f32)>", _SR) == (8, 4)
    end
end
