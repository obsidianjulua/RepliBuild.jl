#!/usr/bin/env julia
# DWARF DIE attribution — parameter/context boundary tests.
#
# These drive Compiler.parse_dwarf_dump directly with synthetic readelf dumps:
# no compiler, no binary, no fixture build. The parser walks a flat line stream
# and reconstructs the DIE tree from the `<depth><offset>` headers, so every
# context bug in it is a boundary bug — a context that outlives the DIE that
# opened it. Synthetic dumps pin those boundaries exactly, which a built
# fixture cannot: the fixture only fails once the mis-attribution happens to
# land on a function someone calls.
#
# Regression: free_opaque (test/c_abomination_test) came out with a phantom
# second parameter `next::Ptr{SelfReferential}` — the first MEMBER of a struct
# defined after it — and a two-argument ccall against a one-argument C
# function.

using Test
using RepliBuild

const DWARF_COMPILER = RepliBuild.Compiler

dwarf_params_of(rt, key) = [(p["name"], p["c_type"]) for p in get(rt[key], "parameters", [])]

@testset "DWARF DIE attribution" begin

    # ── The c_abomination shape, reduced to its essentials ──────────────────
    #
    # Verbatim structure from readelf --debug-dump=info on the fixture:
    #   * free_opaque is the LAST subprogram in the CU (nothing resets the
    #     parser's function context after it)
    #   * a DW_TAG_subroutine_type with an UNNAMED formal_parameter follows it
    #     (function-pointer typedef — nothing to extract, so the parameter
    #     context stays open)
    #   * then a struct whose first member is a named pointer
    #
    # The member's DW_AT_name + DW_AT_type must land on the struct, never on
    # the subroutine parameter, and never on free_opaque.
    dump_abomination = """
     <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
        <c>   DW_AT_producer    : (indexed string: 0x0): clang version 18.1.7jl
        <d>   DW_AT_language    : 29	(C11)
     <1><153>: Abbrev Number: 14 (DW_TAG_subprogram)
        <154>   DW_AT_low_pc      : (index: 0x6): 0x12f0
        <15b>   DW_AT_name        : (indexed string: 0x26): free_opaque
        <15d>   DW_AT_decl_line   : 53
        <15e>   DW_AT_external    : 1
     <2><15e>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <15f>   DW_AT_location    : 2 byte block: 91 78 	(DW_OP_fbreg: -8)
        <162>   DW_AT_name        : (indexed string: 0x2c): state
        <165>   DW_AT_type        : <0x41>
     <2><169>: Abbrev Number: 0
     <1><2a3>: Abbrev Number: 7 (DW_TAG_pointer_type)
        <2a4>   DW_AT_type        : <0x2a8>
     <1><2a8>: Abbrev Number: 19 (DW_TAG_subroutine_type)
        <2a9>   DW_AT_type        : <0x77>
        <2ad>   DW_AT_prototyped  : 1
     <2><2ad>: Abbrev Number: 20 (DW_TAG_formal_parameter)
        <2ae>   DW_AT_type        : <0x23a>
     <2><2b2>: Abbrev Number: 0
     <1><2b3>: Abbrev Number: 7 (DW_TAG_pointer_type)
        <2b4>   DW_AT_type        : <0x2b8>
     <1><2b8>: Abbrev Number: 21 (DW_TAG_structure_type)
        <2b9>   DW_AT_name        : (indexed string: 0x31): SelfReferential
        <2ba>   DW_AT_byte_size   : 24
     <2><2bd>: Abbrev Number: 10 (DW_TAG_member)
        <2be>   DW_AT_name        : (indexed string: 0x2e): next
        <2bf>   DW_AT_type        : <0x2b3>
        <2c5>   DW_AT_data_member_location: 0
     <2><2c6>: Abbrev Number: 10 (DW_TAG_member)
        <2c7>   DW_AT_name        : (indexed string: 0x2f): process
        <2c8>   DW_AT_type        : <0x2d9>
        <2ce>   DW_AT_data_member_location: 8
     <2><2d8>: Abbrev Number: 0
     <1><30a>: Abbrev Number: 0
    """

    @testset "struct member does not leak onto a preceding subprogram" begin
        rt, structs, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump_abomination)

        @test haskey(rt, "free_opaque")
        # The bug: 2 parameters, the second being SelfReferential's `next` member.
        @test length(rt["free_opaque"]["parameters"]) == 1
        @test dwarf_params_of(rt, "free_opaque")[1][1] == "state"
        @test !any(p["name"] == "next" for p in rt["free_opaque"]["parameters"])

        # And the member still belongs to the struct it was declared in.
        @test haskey(structs, "SelfReferential")
        member_names = [m["name"] for m in structs["SelfReferential"]["members"]]
        @test "next" in member_names
        @test "process" in member_names
    end

    # ── By-value aggregate returns reached through a typedef ────────────────
    #
    # `typedef struct mpack_tag_t mpack_tag_t;` is the ordinary C spelling, so
    # a subprogram's DW_AT_type points at the TYPEDEF, not at the structure.
    # The in-loop return mapping tested the DIE kind of what it pointed at
    # (`kind in ["struct","class"]`), missed, and fell through to the name-only
    # mapper, which answers "Any" with size 0. Downstream the function is
    # dropped rather than wrapped -- an emitted one would trip
    # `_assert_no_any_ccall_return` and refuse the whole wrapper -- so the
    # symbol silently had no binding at all.
    #
    # The asymmetry is what makes it unmistakable, and it is asserted below:
    # the SAME type as a PARAMETER always resolved, because that path runs the
    # struct/enum-aware mapper. Measured on the Hub before the fix: 2724
    # `Any` returns across 21 packages, incl. every libcurl function returning
    # CURLcode and every mpack_tag_* returning mpack_tag_t.
    dump_byval = """
     <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
        <c>   DW_AT_producer    : (indexed string: 0x0): clang version 18.1.7jl
        <d>   DW_AT_language    : 29	(C11)
     <1><100>: Abbrev Number: 21 (DW_TAG_structure_type)
        <101>   DW_AT_name        : (indexed string: 0x1): tag_s
        <102>   DW_AT_byte_size   : 16
     <2><103>: Abbrev Number: 10 (DW_TAG_member)
        <104>   DW_AT_name        : (indexed string: 0x2): kind
        <105>   DW_AT_type        : <0x300>
        <106>   DW_AT_data_member_location: 0
     <2><107>: Abbrev Number: 10 (DW_TAG_member)
        <108>   DW_AT_name        : (indexed string: 0x3): value
        <109>   DW_AT_type        : <0x300>
        <10a>   DW_AT_data_member_location: 8
     <2><10b>: Abbrev Number: 0
     <1><200>: Abbrev Number: 34 (DW_TAG_typedef)
        <201>   DW_AT_name        : (indexed string: 0x4): tag_t
        <202>   DW_AT_type        : <0x100>
     <1><300>: Abbrev Number: 5 (DW_TAG_base_type)
        <301>   DW_AT_name        : (indexed string: 0x5): long int
        <302>   DW_AT_byte_size   : 8
        <303>   DW_AT_encoding    : 5	(signed)
     <1><310>: Abbrev Number: 5 (DW_TAG_base_type)
        <311>   DW_AT_name        : (indexed string: 0x6): char
        <312>   DW_AT_byte_size   : 1
        <313>   DW_AT_encoding    : 6	(signed char)
     <1><320>: Abbrev Number: 7 (DW_TAG_pointer_type)
        <321>   DW_AT_type        : <0x310>
     <1><400>: Abbrev Number: 14 (DW_TAG_subprogram)
        <401>   DW_AT_name        : (indexed string: 0x7): tag_make
        <402>   DW_AT_type        : <0x200>
        <403>   DW_AT_external    : 1
     <1><410>: Abbrev Number: 0
     <1><420>: Abbrev Number: 14 (DW_TAG_subprogram)
        <421>   DW_AT_name        : (indexed string: 0x8): tag_make_direct
        <422>   DW_AT_type        : <0x100>
        <423>   DW_AT_external    : 1
     <1><430>: Abbrev Number: 0
     <1><440>: Abbrev Number: 14 (DW_TAG_subprogram)
        <441>   DW_AT_name        : (indexed string: 0x9): tag_cmp
        <442>   DW_AT_type        : <0x300>
        <443>   DW_AT_external    : 1
     <2><444>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <445>   DW_AT_name        : (indexed string: 0xa): left
        <446>   DW_AT_type        : <0x200>
     <2><447>: Abbrev Number: 0
     <1><450>: Abbrev Number: 14 (DW_TAG_subprogram)
        <451>   DW_AT_name        : (indexed string: 0xb): tag_name
        <452>   DW_AT_type        : <0x320>
        <453>   DW_AT_external    : 1
     <1><460>: Abbrev Number: 0
     <1><470>: Abbrev Number: 0
    """

    @testset "by-value aggregate return through a typedef resolves" begin
        rt, structs, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump_byval)

        @test haskey(structs, "tag_s")

        # THE BUG: return reached through a typedef.
        @test haskey(rt, "tag_make")
        @test rt["tag_make"]["c_type"] == "tag_s"
        @test rt["tag_make"]["julia_type"] != "Any"
        @test rt["tag_make"]["julia_type"] == "tag_s"
        # Size must come from the aggregate's own DIE. It was 0, and a 0-sized
        # by-value struct return is exactly what the generator cannot classify.
        @test rt["tag_make"]["size"] == 16

        # The direct (non-typedef) spelling always worked — pinned so a future
        # rewrite cannot fix one path by breaking the other.
        @test rt["tag_make_direct"]["julia_type"] == "tag_s"
        @test rt["tag_make_direct"]["size"] == 16

        # THE ASYMMETRY that identified the bug: the same type as a PARAMETER
        # resolved correctly the whole time.
        @test rt["tag_cmp"]["julia_type"] == "Clong"
        params = dwarf_params_of(rt, "tag_cmp")
        @test length(params) == 1
        @test params[1][2] == "tag_s"
        @test rt["tag_cmp"]["parameters"][1]["julia_type"] == "tag_s"

        # NEGATIVE CONTROL — the repair must never touch a return that already
        # mapped. `char*` stays Cstring: the whole Cstring return policy
        # (`_assert_cstring_policy`, the `_ptr` siblings, the
        # `Union{String,Nothing}` wrappers) is built on this mapping, and a
        # wholesale swap to the parameter path's mapper would have changed it
        # to Ptr{UInt8} and silently dismantled the policy.
        @test rt["tag_name"]["julia_type"] == "Cstring"
    end

    @testset "parameter context closes at its DIE terminator" begin
        # Two adjacent void functions, the first with a parameter, the second
        # with none. If the parameter context survives its `Abbrev Number: 0`,
        # the second function inherits an argument it does not have.
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : (indexed string: 0x0): clang version 18.1.7jl
         <1><30>: Abbrev Number: 14 (DW_TAG_subprogram)
            <34>   DW_AT_name        : (indexed string: 0x1): takes_one
            <36>   DW_AT_external    : 1
         <2><40>: Abbrev Number: 12 (DW_TAG_formal_parameter)
            <44>   DW_AT_name        : (indexed string: 0x2): only
            <48>   DW_AT_type        : <0x67>
         <2><50>: Abbrev Number: 0
         <1><60>: Abbrev Number: 14 (DW_TAG_subprogram)
            <64>   DW_AT_name        : (indexed string: 0x3): takes_none
            <66>   DW_AT_external    : 1
         <1><70>: Abbrev Number: 0
        """
        rt, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)

        @test length(rt["takes_one"]["parameters"]) == 1
        @test rt["takes_none"]["parameters"] == []
    end

    @testset "recorded parameters are not mutated after the function closes" begin
        # The parameter array used to be stored live in the return_types entry,
        # so anything pushed later retro-mutated an already-finished function.
        # A named parameter under a LATER subprogram must not reach an earlier one.
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : (indexed string: 0x0): clang version 18.1.7jl
         <1><30>: Abbrev Number: 14 (DW_TAG_subprogram)
            <34>   DW_AT_name        : (indexed string: 0x1): first
            <36>   DW_AT_external    : 1
         <2><40>: Abbrev Number: 12 (DW_TAG_formal_parameter)
            <44>   DW_AT_name        : (indexed string: 0x2): a
            <48>   DW_AT_type        : <0x67>
         <2><50>: Abbrev Number: 0
         <1><60>: Abbrev Number: 14 (DW_TAG_subprogram)
            <64>   DW_AT_name        : (indexed string: 0x3): second
            <66>   DW_AT_external    : 1
         <2><70>: Abbrev Number: 12 (DW_TAG_formal_parameter)
            <74>   DW_AT_name        : (indexed string: 0x4): b
            <78>   DW_AT_type        : <0x67>
         <2><80>: Abbrev Number: 0
         <1><90>: Abbrev Number: 0
        """
        rt, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)

        @test [p["name"] for p in rt["first"]["parameters"]] == ["a"]
        @test [p["name"] for p in rt["second"]["parameters"]] == ["b"]
    end

    @testset "function-pointer parameters still resolve" begin
        # The fix tightened parameter attribution to DIRECT children of the
        # subprogram. A parameter whose type is a pointer to a
        # DW_TAG_subroutine_type must still come through — the subroutine's own
        # parameters live outside the function subtree and must not be counted
        # as the function's.
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : (indexed string: 0x0): clang version 18.1.7jl
         <1><30>: Abbrev Number: 14 (DW_TAG_subprogram)
            <32>   DW_AT_type        : <0x67>
            <34>   DW_AT_name        : (indexed string: 0x1): execute_outer
            <36>   DW_AT_external    : 1
         <2><40>: Abbrev Number: 12 (DW_TAG_formal_parameter)
            <44>   DW_AT_name        : (indexed string: 0x2): f
            <48>   DW_AT_type        : <0xa0>
         <2><50>: Abbrev Number: 12 (DW_TAG_formal_parameter)
            <54>   DW_AT_name        : (indexed string: 0x3): a
            <58>   DW_AT_type        : <0x67>
         <2><5a>: Abbrev Number: 0
         <1><67>: Abbrev Number: 2 (DW_TAG_base_type)
            <68>   DW_AT_byte_size   : 4
            <69>   DW_AT_encoding    : 5	(signed)
            <6a>   DW_AT_name        : (indexed string: 0x4): int
         <1><a0>: Abbrev Number: 7 (DW_TAG_pointer_type)
            <a1>   DW_AT_type        : <0xb0>
         <1><b0>: Abbrev Number: 19 (DW_TAG_subroutine_type)
            <b1>   DW_AT_type        : <0x67>
            <b5>   DW_AT_prototyped  : 1
         <2><b6>: Abbrev Number: 20 (DW_TAG_formal_parameter)
            <b7>   DW_AT_type        : <0x67>
         <2><ba>: Abbrev Number: 0
         <1><c0>: Abbrev Number: 0
        """
        rt, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)

        @test [p["name"] for p in rt["execute_outer"]["parameters"]] == ["f", "a"]
        @test rt["execute_outer"]["parameters"][1]["c_type"] == "function_ptr(int; int)*"
    end

    # ── A subroutine type's parameters are its signature ────────────────────
    #
    # Pass 2 read formal parameters only inside an open subprogram, and it
    # never opened a DW_TAG_subroutine_type's context, so no function pointer
    # had a parameter list: llama.cpp's four-argument
    # `ggml_backend_eval_callback` was `function_ptr(bool)*`. Pass 1 now
    # collects them, because clang emits a subroutine type AFTER the first
    # function that takes it: collected in pass 2, a signature resolved before
    # the type was met would have stayed empty. And `resolve_type` shared one
    # cycle guard between a signature's branches, so `int (*)(int, int)` came
    # out `function_ptr(int; unknown, unknown)` once there were parameters.
    #
    # GNU objdump of (clang 23.1.3, -g -O0, MinGW), trimmed to the DIEs and
    # attributes the parser reads; every subroutine type follows its users:
    #   typedef bool (*eval_cb)(void *t, bool ask, void *user_data);
    #   typedef int (*logf_cb)(const char *fmt, ...);
    #   struct hooks { int (*cmp)(int, int); void (*nested)(void (*inner)(int), double); };
    #   int run_eval(eval_cb cb, void *ud);
    #   int run_log(logf_cb f);
    #   int run_hooks(struct hooks *h, int (*raw)(int, int));
    dump_fp = """
     <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
        <c>   DW_AT_producer    : (indirect string, offset: 0): clang version 23.1.3
        <10>   DW_AT_language    : 29	(C11)
        <12>   DW_AT_name        : (indirect string, offset: 0x68): fp.c
     <1><2a>: Abbrev Number: 2 (DW_TAG_base_type)
        <2b>   DW_AT_name        : (indirect string, offset: 0x126): int
        <2f>   DW_AT_encoding    : 5	(signed)
        <30>   DW_AT_byte_size   : 4
     <1><31>: Abbrev Number: 3 (DW_TAG_subprogram)
        <32>   DW_AT_low_pc      : 0
        <3a>   DW_AT_high_pc     : 0x45
        <40>   DW_AT_name        : (indirect string, offset: 0x143): run_eval
        <46>   DW_AT_prototyped  : 1
        <46>   DW_AT_type        : <0x2a>
        <4a>   DW_AT_external    : 1
     <2><4a>: Abbrev Number: 4 (DW_TAG_formal_parameter)
        <4b>   DW_AT_location    : 2 byte block: 91 30 	(DW_OP_fbreg: 48)
        <4e>   DW_AT_name        : (indirect string, offset: 0x15e): cb
        <54>   DW_AT_type        : <0xf0>
     <2><58>: Abbrev Number: 4 (DW_TAG_formal_parameter)
        <59>   DW_AT_location    : 2 byte block: 91 28 	(DW_OP_fbreg: 40)
        <5c>   DW_AT_name        : (indirect string, offset: 0x16f): ud
        <62>   DW_AT_type        : <0x11c>
     <2><66>: Abbrev Number: 0
     <1><67>: Abbrev Number: 3 (DW_TAG_subprogram)
        <68>   DW_AT_low_pc      : 0x50
        <70>   DW_AT_high_pc     : 0x3b
        <76>   DW_AT_name        : (indirect string, offset: 0x14c): run_log
        <7c>   DW_AT_prototyped  : 1
        <7c>   DW_AT_type        : <0x2a>
        <80>   DW_AT_external    : 1
     <2><80>: Abbrev Number: 4 (DW_TAG_formal_parameter)
        <81>   DW_AT_location    : 2 byte block: 91 30 	(DW_OP_fbreg: 48)
        <84>   DW_AT_name        : (indirect string, offset: 0x172): f
        <8a>   DW_AT_type        : <0x11d>
     <2><8e>: Abbrev Number: 0
     <1><8f>: Abbrev Number: 3 (DW_TAG_subprogram)
        <90>   DW_AT_low_pc      : 0x90
        <98>   DW_AT_high_pc     : 0x43
        <9e>   DW_AT_name        : (indirect string, offset: 0x154): run_hooks
        <a4>   DW_AT_prototyped  : 1
        <a4>   DW_AT_type        : <0x2a>
        <a8>   DW_AT_external    : 1
     <2><a8>: Abbrev Number: 4 (DW_TAG_formal_parameter)
        <a9>   DW_AT_location    : 2 byte block: 91 30 	(DW_OP_fbreg: 48)
        <ac>   DW_AT_name        : (indirect string, offset: 0x17c): h
        <b2>   DW_AT_type        : <0x143>
     <2><b6>: Abbrev Number: 4 (DW_TAG_formal_parameter)
        <b7>   DW_AT_location    : 2 byte block: 91 28 	(DW_OP_fbreg: 40)
        <ba>   DW_AT_name        : (indirect string, offset: 0x196): raw
        <c0>   DW_AT_type        : <0x169>
     <2><c4>: Abbrev Number: 0
     <1><e2>: Abbrev Number: 2 (DW_TAG_base_type)
        <e3>   DW_AT_name        : (indirect string, offset: 0x12a): char
        <e7>   DW_AT_encoding    : 6	(signed char)
        <e8>   DW_AT_byte_size   : 1
     <1><f0>: Abbrev Number: 9 (DW_TAG_typedef)
        <f1>   DW_AT_type        : <0xfb>
        <f5>   DW_AT_name        : (indirect string, offset: 0x167): eval_cb
        <f9>   DW_AT_decl_file   : 1
        <fa>   DW_AT_decl_line   : 2
     <1><fb>: Abbrev Number: 10 (DW_TAG_pointer_type)
        <fc>   DW_AT_type        : <0x100>
     <1><100>: Abbrev Number: 11 (DW_TAG_subroutine_type)
        <101>   DW_AT_type        : <0x115>
        <105>   DW_AT_prototyped  : 1
     <2><105>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <106>   DW_AT_type        : <0x11c>
     <2><10a>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <10b>   DW_AT_type        : <0x115>
     <2><10f>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <110>   DW_AT_type        : <0x11c>
     <2><114>: Abbrev Number: 0
     <1><115>: Abbrev Number: 2 (DW_TAG_base_type)
        <116>   DW_AT_name        : (indirect string, offset: 0x161): _Bool
        <11a>   DW_AT_encoding    : 2	(boolean)
        <11b>   DW_AT_byte_size   : 1
     <1><11c>: Abbrev Number: 13 (DW_TAG_pointer_type)
     <1><11d>: Abbrev Number: 9 (DW_TAG_typedef)
        <11e>   DW_AT_type        : <0x128>
        <122>   DW_AT_name        : (indirect string, offset: 0x174): logf_cb
        <126>   DW_AT_decl_file   : 1
        <127>   DW_AT_decl_line   : 3
     <1><128>: Abbrev Number: 10 (DW_TAG_pointer_type)
        <129>   DW_AT_type        : <0x12d>
     <1><12d>: Abbrev Number: 11 (DW_TAG_subroutine_type)
        <12e>   DW_AT_type        : <0x2a>
        <132>   DW_AT_prototyped  : 1
     <2><132>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <133>   DW_AT_type        : <0x139>
     <2><137>: Abbrev Number: 14 (DW_TAG_unspecified_parameters)
     <2><138>: Abbrev Number: 0
     <1><139>: Abbrev Number: 10 (DW_TAG_pointer_type)
        <13a>   DW_AT_type        : <0x13e>
     <1><13e>: Abbrev Number: 15 (DW_TAG_const_type)
        <13f>   DW_AT_type        : <0xe2>
     <1><143>: Abbrev Number: 10 (DW_TAG_pointer_type)
        <144>   DW_AT_type        : <0x148>
     <1><148>: Abbrev Number: 16 (DW_TAG_structure_type)
        <149>   DW_AT_name        : (indirect string, offset: 0x190): hooks
        <14d>   DW_AT_byte_size   : 16
        <14e>   DW_AT_decl_file   : 1
        <14f>   DW_AT_decl_line   : 4
     <2><150>: Abbrev Number: 17 (DW_TAG_member)
        <151>   DW_AT_name        : (indirect string, offset: 0x17e): cmp
        <155>   DW_AT_type        : <0x169>
        <159>   DW_AT_decl_file   : 1
        <15a>   DW_AT_decl_line   : 4
        <15b>   DW_AT_data_member_location: 0
     <2><15c>: Abbrev Number: 17 (DW_TAG_member)
        <15d>   DW_AT_name        : (indirect string, offset: 0x182): nested
        <161>   DW_AT_type        : <0x17e>
        <165>   DW_AT_decl_file   : 1
        <166>   DW_AT_decl_line   : 4
        <167>   DW_AT_data_member_location: 8
     <2><168>: Abbrev Number: 0
     <1><169>: Abbrev Number: 10 (DW_TAG_pointer_type)
        <16a>   DW_AT_type        : <0x16e>
     <1><16e>: Abbrev Number: 11 (DW_TAG_subroutine_type)
        <16f>   DW_AT_type        : <0x2a>
        <173>   DW_AT_prototyped  : 1
     <2><173>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <174>   DW_AT_type        : <0x2a>
     <2><178>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <179>   DW_AT_type        : <0x2a>
     <2><17d>: Abbrev Number: 0
     <1><17e>: Abbrev Number: 10 (DW_TAG_pointer_type)
        <17f>   DW_AT_type        : <0x183>
     <1><183>: Abbrev Number: 18 (DW_TAG_subroutine_type)
        <184>   DW_AT_prototyped  : 1
     <2><184>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <185>   DW_AT_type        : <0x18f>
     <2><189>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <18a>   DW_AT_type        : <0x19b>
     <2><18e>: Abbrev Number: 0
     <1><18f>: Abbrev Number: 10 (DW_TAG_pointer_type)
        <190>   DW_AT_type        : <0x194>
     <1><194>: Abbrev Number: 18 (DW_TAG_subroutine_type)
        <195>   DW_AT_prototyped  : 1
     <2><195>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <196>   DW_AT_type        : <0x2a>
     <2><19a>: Abbrev Number: 0
     <1><19b>: Abbrev Number: 2 (DW_TAG_base_type)
        <19c>   DW_AT_name        : (indirect string, offset: 0x189): double
        <1a0>   DW_AT_encoding    : 4	(float)
        <1a1>   DW_AT_byte_size   : 8
     <1><1a2>: Abbrev Number: 0
    """

    @testset "subroutine types carry their parameters" begin
        rt, structs, _, typedefs = DWARF_COMPILER.parse_dwarf_dump(dump_fp)
        param(fn, name) = only(p for p in rt[fn]["parameters"] if p["name"] == name)

        # In declaration order, each type spelled once per parameter: `void *`
        # twice, around `_Bool`, which is also the return type.
        cb = param("run_eval", "cb")
        @test cb["c_type"] == "function_ptr(_Bool; void*, _Bool, void*)*"
        @test cb["function_pointer_signature"] == cb["c_type"]
        @test cb["function_pointer_typedef"] == "eval_cb"
        @test cb["julia_type"] == "Ptr{Cvoid}"

        # `...` is DW_TAG_unspecified_parameters, the last child.
        @test param("run_log", "f")["c_type"] == "function_ptr(int; const char*, ...)*"

        # No typedef; the return type and both parameters name one DIE, `int`.
        raw = param("run_hooks", "raw")
        @test raw["c_type"] == "function_ptr(int; int, int)*"
        @test !haskey(raw, "function_pointer_typedef")

        # Members, including a function pointer taking a function pointer.
        members = Dict(m["name"] => m for m in structs["hooks"]["members"])
        @test members["cmp"]["c_type"] == "function_ptr(int; int, int)*"
        @test members["nested"]["c_type"] == "function_ptr(void; function_ptr(void; int)*, double)*"
        @test members["nested"]["julia_type"] == "Ptr{Cvoid}"
        @test members["nested"]["size"] == 8

        # A subroutine type's parameters are not its users'.
        @test [p["name"] for p in rt["run_eval"]["parameters"]] == ["cb", "ud"]
        @test [p["name"] for p in rt["run_log"]["parameters"]] == ["f"]
        @test [p["name"] for p in rt["run_hooks"]["parameters"]] == ["h", "raw"]
        @test typedefs["eval_cb"] == "Ptr{Cvoid}"
    end

    @testset "subroutine parameters stay with their own type" begin
        # The other order: one subroutine type before the first subprogram,
        # one after it. Each gets exactly its own parameters, and the struct
        # after the first keeps its member. (Pass 1 used to leave its
        # subroutine context on the dump's last subroutine type, and pass 2
        # started with it, so the first type's parameter DIEs named the last
        # type as their parent. Nothing was pushed, since pass 2 read
        # parameters only inside an open subprogram.)
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : (indexed string: 0x0): clang version 18.1.7jl
         <1><20>: Abbrev Number: 2 (DW_TAG_base_type)
            <21>   DW_AT_byte_size   : 4
            <22>   DW_AT_encoding    : 5	(signed)
            <23>   DW_AT_name        : (indexed string: 0x1): int
         <1><28>: Abbrev Number: 2 (DW_TAG_base_type)
            <29>   DW_AT_byte_size   : 8
            <2a>   DW_AT_encoding    : 4	(float)
            <2b>   DW_AT_name        : (indexed string: 0x2): double
         <1><30>: Abbrev Number: 7 (DW_TAG_pointer_type)
            <31>   DW_AT_type        : <0x38>
         <1><38>: Abbrev Number: 19 (DW_TAG_subroutine_type)
            <39>   DW_AT_type        : <0x20>
            <3d>   DW_AT_prototyped  : 1
         <2><3e>: Abbrev Number: 20 (DW_TAG_formal_parameter)
            <3f>   DW_AT_type        : <0x20>
         <2><43>: Abbrev Number: 20 (DW_TAG_formal_parameter)
            <44>   DW_AT_type        : <0x28>
         <2><48>: Abbrev Number: 0
         <1><50>: Abbrev Number: 21 (DW_TAG_structure_type)
            <51>   DW_AT_name        : (indexed string: 0x6): after
            <52>   DW_AT_byte_size   : 8
         <2><53>: Abbrev Number: 10 (DW_TAG_member)
            <54>   DW_AT_name        : (indexed string: 0x7): field
            <55>   DW_AT_type        : <0x28>
            <56>   DW_AT_data_member_location: 0
         <2><57>: Abbrev Number: 0
         <1><60>: Abbrev Number: 14 (DW_TAG_subprogram)
            <61>   DW_AT_name        : (indexed string: 0x3): takes_two
            <62>   DW_AT_type        : <0x20>
            <63>   DW_AT_external    : 1
         <2><68>: Abbrev Number: 12 (DW_TAG_formal_parameter)
            <69>   DW_AT_name        : (indexed string: 0x4): early
            <6a>   DW_AT_type        : <0x30>
         <2><6e>: Abbrev Number: 12 (DW_TAG_formal_parameter)
            <6f>   DW_AT_name        : (indexed string: 0x5): late
            <70>   DW_AT_type        : <0x80>
         <2><74>: Abbrev Number: 0
         <1><80>: Abbrev Number: 7 (DW_TAG_pointer_type)
            <81>   DW_AT_type        : <0x88>
         <1><88>: Abbrev Number: 19 (DW_TAG_subroutine_type)
            <89>   DW_AT_prototyped  : 1
         <2><8a>: Abbrev Number: 20 (DW_TAG_formal_parameter)
            <8b>   DW_AT_type        : <0x28>
         <2><8f>: Abbrev Number: 0
         <1><90>: Abbrev Number: 0
        """
        rt, structs, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)

        @test dwarf_params_of(rt, "takes_two") == [("early", "function_ptr(int; int, double)*"),
                                                   ("late", "function_ptr(void; double)*")]
        @test [(m["name"], m["c_type"]) for m in structs["after"]["members"]] == [("field", "double")]
    end

    @testset "restrict / volatile / _Atomic resolve through" begin
        # Verbatim readelf of (clang 22, -g -O0, locals dropped):
        #   struct Q { volatile int flag; _Atomic int counter; double d; };
        #   int sum_r(const int *restrict a, unsigned long n);
        #   double qd(const struct Q *q);
        #   int vv(volatile void *p);
        #
        # The qualifier DIEs used to have no `type_refs` entry, so everything
        # behind them resolved to "unknown". For `restrict` that is the parameter
        # itself — `a` came out `Any`, and `Any` in a ccall argument tuple passes
        # a boxed jl_value_t* (Hub cglm: 58 functions returning garbage).
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : (indexed string: 0x0): clang version 22.1.8
         <1><23>: Abbrev Number: 2 (DW_TAG_subprogram)
            <2b>   DW_AT_name        : (indexed string: 0x3): sum_r
            <2e>   DW_AT_type        : <0x9c>
            <2e>   DW_AT_external    : 1
         <2><32>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <36>   DW_AT_name        : (indexed string: 0x8): a
            <39>   DW_AT_type        : <0xa4>
         <2><3d>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <41>   DW_AT_name        : (indexed string: 0x9): n
            <44>   DW_AT_type        : <0xb3>
         <2><65>: Abbrev Number: 0
         <1><66>: Abbrev Number: 2 (DW_TAG_subprogram)
            <6e>   DW_AT_name        : (indexed string: 0x5): qd
            <71>   DW_AT_type        : <0xa0>
            <71>   DW_AT_external    : 1
         <2><75>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <79>   DW_AT_name        : (indexed string: 0xd): q
            <7c>   DW_AT_type        : <0xb7>
         <2><80>: Abbrev Number: 0
         <1><81>: Abbrev Number: 2 (DW_TAG_subprogram)
            <89>   DW_AT_name        : (indexed string: 0x7): vv
            <8c>   DW_AT_type        : <0x9c>
            <8c>   DW_AT_external    : 1
         <2><90>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <94>   DW_AT_name        : (indexed string: 0x12): p
            <97>   DW_AT_type        : <0xec>
         <2><9b>: Abbrev Number: 0
         <1><9c>: Abbrev Number: 6 (DW_TAG_base_type)
            <9d>   DW_AT_name        : (indexed string: 0x4): int
            <9f>   DW_AT_byte_size   : 4
         <1><a0>: Abbrev Number: 6 (DW_TAG_base_type)
            <a1>   DW_AT_name        : (indexed string: 0x6): double
            <a3>   DW_AT_byte_size   : 8
         <1><a4>: Abbrev Number: 7 (DW_TAG_restrict_type)
            <a5>   DW_AT_type        : <0xa9>
         <1><a9>: Abbrev Number: 8 (DW_TAG_pointer_type)
            <aa>   DW_AT_type        : <0xae>
         <1><ae>: Abbrev Number: 9 (DW_TAG_const_type)
            <af>   DW_AT_type        : <0x9c>
         <1><b3>: Abbrev Number: 6 (DW_TAG_base_type)
            <b4>   DW_AT_name        : (indexed string: 0xa): unsigned long
            <b6>   DW_AT_byte_size   : 8
         <1><b7>: Abbrev Number: 8 (DW_TAG_pointer_type)
            <b8>   DW_AT_type        : <0xbc>
         <1><bc>: Abbrev Number: 9 (DW_TAG_const_type)
            <bd>   DW_AT_type        : <0xc1>
         <1><c1>: Abbrev Number: 10 (DW_TAG_structure_type)
            <c2>   DW_AT_name        : (indexed string: 0x11): Q
            <c3>   DW_AT_byte_size   : 16
         <2><c6>: Abbrev Number: 11 (DW_TAG_member)
            <c7>   DW_AT_name        : (indexed string: 0xe): flag
            <c8>   DW_AT_type        : <0xe2>
            <ce>   DW_AT_data_member_location: 0
         <2><cf>: Abbrev Number: 11 (DW_TAG_member)
            <d0>   DW_AT_name        : (indexed string: 0xf): counter
            <d1>   DW_AT_type        : <0xe7>
            <d7>   DW_AT_data_member_location: 4
         <2><d8>: Abbrev Number: 11 (DW_TAG_member)
            <d9>   DW_AT_name        : (indexed string: 0x10): d
            <da>   DW_AT_type        : <0xa0>
            <e0>   DW_AT_data_member_location: 8
         <2><e1>: Abbrev Number: 0
         <1><e2>: Abbrev Number: 12 (DW_TAG_volatile_type)
            <e3>   DW_AT_type        : <0x9c>
         <1><e7>: Abbrev Number: 13 (DW_TAG_atomic_type)
            <e8>   DW_AT_type        : <0x9c>
         <1><ec>: Abbrev Number: 8 (DW_TAG_pointer_type)
            <ed>   DW_AT_type        : <0xf1>
         <1><f1>: Abbrev Number: 14 (DW_TAG_volatile_type)
         <1><f2>: Abbrev Number: 0
        """
        rt, sd, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)
        p(f) = [(x["name"], x["c_type"], x["julia_type"]) for x in rt[f]["parameters"]]

        # restrict on the pointer: the parameter itself.
        @test p("sum_r") == [("a", "const int*", "Ptr{Cint}"), ("n", "unsigned long", "Culong")]
        # A qualifier DIE with no DW_AT_type qualifies void.
        @test p("vv") == [("p", "void*", "Ptr{Cvoid}")]
        @test p("qd") == [("q", "const Q*", "Ptr{Q}")]
        # volatile / _Atomic members: typed, at their DWARF offsets.
        @test [(m["name"], m["c_type"], m["julia_type"], m["offset"]) for m in sd["Q"]["members"]] ==
              [("flag", "int", "Cint", "0x0"), ("counter", "int", "Cint", "0x4"),
               ("d", "double", "Cdouble", "0x8")]
        # Nothing anywhere resolved to the "unknown" sentinel.
        @test !any(x -> occursin("unknown", x[2]), vcat(p("sum_r"), p("vv"), p("qd")))
    end

    @testset "rvalue references are references" begin
        # Verbatim readelf (clang 22, -g -O0) of:
        #   struct W { int n; };  int consume(W&& w);
        # DW_TAG_rvalue_reference_type was unmodelled — every `T&&` parameter
        # (every move constructor) resolved to "unknown" → `Any`. The
        # demangled-string mapper stripped ONE `&` and produced `Ref{Ref{…}}`.
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : (indexed string: 0x0): clang version 22.1.8
         <1><23>: Abbrev Number: 2 (DW_TAG_subprogram)
            <2b>   DW_AT_linkage_name: (indexed string: 0x3): _Z7consumeO1W
            <2c>   DW_AT_name        : (indexed string: 0x4): consume
            <2f>   DW_AT_type        : <0x3f>
         <2><33>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <37>   DW_AT_name        : (indexed string: 0x6): w
            <3a>   DW_AT_type        : <0x43>
         <2><3e>: Abbrev Number: 0
         <1><3f>: Abbrev Number: 4 (DW_TAG_base_type)
            <40>   DW_AT_name        : (indexed string: 0x5): int
            <41>   DW_AT_byte_size   : 4
         <1><43>: Abbrev Number: 5 (DW_TAG_rvalue_reference_type)
            <44>   DW_AT_type        : <0x48>
         <1><48>: Abbrev Number: 6 (DW_TAG_structure_type)
            <4a>   DW_AT_name        : (indexed string: 0x8): W
            <4b>   DW_AT_byte_size   : 4
         <2><4e>: Abbrev Number: 7 (DW_TAG_member)
            <4f>   DW_AT_name        : (indexed string: 0x7): n
            <50>   DW_AT_type        : <0x3f>
            <56>   DW_AT_data_member_location: 0
         <2><57>: Abbrev Number: 0
         <1><58>: Abbrev Number: 0
        """
        rt, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)
        @test [(x["name"], x["c_type"], x["julia_type"]) for x in rt["_Z7consumeO1W"]["parameters"]] ==
              [("w", "W&&", "Ref{W}")]
        # Both string mappers: one reference, never a reference to a reference.
        @test DWARF_COMPILER.cpp_to_julia_type("W&&", Set(["W"])) == "Ref{W}"
        @test DWARF_COMPILER.cpp_to_julia_type("int&&") == "Ref{Cint}"
        @test DWARF_COMPILER.dwarf_type_to_julia("int&&") == "Ref{Cint}"
        @test !occursin("Ref{Ref", DWARF_COMPILER.dwarf_type_to_julia("double&&"))
    end

    @testset "complex widths are not one type" begin
        # DWARF names both `_Complex float` and `_Complex double` `complex`.
        # The byte size is the only difference. Both used to become `Any`,
        # and the wrapper was refused.
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : clang
         <1><20>: Abbrev Number: 2 (DW_TAG_base_type)
            <21>   DW_AT_byte_size   : 8
            <22>   DW_AT_encoding    : 3	(complex float)
            <23>   DW_AT_name        : (indexed string: 0x1): complex
         <1><30>: Abbrev Number: 2 (DW_TAG_base_type)
            <31>   DW_AT_byte_size   : 16
            <32>   DW_AT_encoding    : 3	(complex float)
            <33>   DW_AT_name        : (indexed string: 0x1): complex
         <1><40>: Abbrev Number: 3 (DW_TAG_subprogram)
            <41>   DW_AT_name        : cmul
            <42>   DW_AT_type        : <0x30>
            <43>   DW_AT_low_pc      : 0x0
            <43>   DW_AT_external    : 1
         <2><44>: Abbrev Number: 4 (DW_TAG_formal_parameter)
            <45>   DW_AT_name        : a
            <46>   DW_AT_type        : <0x20>
         <2><47>: Abbrev Number: 0
         <1><50>: Abbrev Number: 0
        """
        rt, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)
        @test rt["cmul"]["c_type"] == "complex double"
        @test rt["cmul"]["julia_type"] == "ComplexF64"
        @test rt["cmul"]["parameters"][1]["c_type"] == "complex float"
        @test rt["cmul"]["parameters"][1]["julia_type"] == "ComplexF32"
    end

    @testset "static members have no object pointer" begin
        # A definition with a body and no DW_AT_object_pointer is static.
        # The declaration of an instance method also lacks the attribute, and
        # that absence must not be recorded — it would strip every `this`.
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : clang
         <1><20>: Abbrev Number: 2 (DW_TAG_subprogram)
            <21>   DW_AT_name        : twice
            <22>   DW_AT_linkage_name: _ZN4Calc5twiceEi
            <23>   DW_AT_low_pc      : 0x1000
            <24>   DW_AT_type        : <0x60>
         <2><30>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <31>   DW_AT_name        : x
            <32>   DW_AT_type        : <0x60>
         <2><33>: Abbrev Number: 0
         <1><40>: Abbrev Number: 2 (DW_TAG_subprogram)
            <41>   DW_AT_name        : scale
            <42>   DW_AT_linkage_name: _ZN4Calc5scaleEi
            <43>   DW_AT_low_pc      : 0x1100
            <44>   DW_AT_object_pointer: <0x50>
            <45>   DW_AT_type        : <0x60>
         <2><50>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <51>   DW_AT_name        : this
            <52>   DW_AT_type        : <0x70>
         <2><53>: Abbrev Number: 0
         <1><58>: Abbrev Number: 2 (DW_TAG_subprogram)
            <59>   DW_AT_name        : decl_only
            <5a>   DW_AT_linkage_name: _ZN4Calc9decl_onlyEv
            <5b>   DW_AT_declaration : 1
         <1><60>: Abbrev Number: 4 (DW_TAG_base_type)
            <61>   DW_AT_name        : int
            <62>   DW_AT_byte_size   : 4
         <1><70>: Abbrev Number: 0
        """
        rt, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)
        @test rt["_ZN4Calc5twiceEi"]["has_object_pointer"] == false
        @test rt["_ZN4Calc5scaleEi"]["has_object_pointer"] == true
        @test !haskey(rt["_ZN4Calc9decl_onlyEv"], "has_object_pointer")

        # Inline static: the abstract DIE has the signature and no
        # object pointer; the concrete copy has the code and only
        # abstract_origin. The concrete copy must not be what we record.
        inline = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : clang
         <1><20>: Abbrev Number: 2 (DW_TAG_subprogram)
            <21>   DW_AT_linkage_name: _ZN7msdfgen6createEii
            <22>   DW_AT_name        : create
            <23>   DW_AT_declaration : 1
         <1><30>: Abbrev Number: 2 (DW_TAG_subprogram)
            <31>   DW_AT_specification: <0x20>
            <32>   DW_AT_inline      : 1
         <2><33>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <34>   DW_AT_name        : p0
            <35>   DW_AT_type        : <0x60>
         <2><36>: Abbrev Number: 0
         <1><40>: Abbrev Number: 2 (DW_TAG_subprogram)
            <41>   DW_AT_low_pc      : 0x2000
            <42>   DW_AT_high_pc     : 0x2010
            <43>   DW_AT_abstract_origin: <0x30>
         <1><50>: Abbrev Number: 2 (DW_TAG_subprogram)
            <51>   DW_AT_linkage_name: _ZN7msdfgen5scaleEi
            <52>   DW_AT_name        : scale
            <53>   DW_AT_declaration : 1
         <1><54>: Abbrev Number: 2 (DW_TAG_subprogram)
            <55>   DW_AT_specification: <0x50>
            <56>   DW_AT_inline      : 1
            <57>   DW_AT_object_pointer: <0x58>
         <2><58>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <59>   DW_AT_name        : this
            <5a>   DW_AT_type        : <0x60>
         <2><5b>: Abbrev Number: 0
         <1><5c>: Abbrev Number: 2 (DW_TAG_subprogram)
            <5d>   DW_AT_low_pc      : 0x2100
            <5e>   DW_AT_abstract_origin: <0x54>
         <1><60>: Abbrev Number: 4 (DW_TAG_base_type)
            <61>   DW_AT_name        : int
            <62>   DW_AT_byte_size   : 4
         <1><70>: Abbrev Number: 0
        """
        irt, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(inline)
        @test irt["_ZN7msdfgen6createEii"]["has_object_pointer"] == false
        @test irt["_ZN7msdfgen5scaleEi"]["has_object_pointer"] == true
    end

    # ── The arity guard ─────────────────────────────────────────────────────

    @testset "array members record their size" begin
        # `float v[3]` has no DW_AT_byte_size of its own: the size is the
        # element's times the subrange counts. It was recorded as 0, which made
        # the return path treat the struct as unsizable and emit an integer byte
        # blob, while the callee returned it in XMM (audit F21, 2026-09-26).
        # Negative-checked: with the fix's hunk removed both sizes read 0.
        #
        # clang 22.1.8, `clang -g -O1 -fPIC -shared -fdebug-compilation-dir=/src`
        # of:
        #   struct Arr { float v[3]; };
        #   struct Grid { int g[2][3]; };
        #   struct Arr mk_Arr(float a);  int grid_sum(struct Grid g);
        dump = """
        Contents of the .debug_info section:

          Compilation Unit @ offset 0:
           Length:        0xa9 (32-bit)
           Version:       5
           Unit Type:     DW_UT_compile (1)
           Abbrev Offset: 0
           Pointer Size:  8
         <0><c>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <d>   DW_AT_producer    : (indexed string: 0): clang version 22.1.8
            <e>   DW_AT_language    : 29	(C11)
            <10>   DW_AT_name        : (indexed string: 0x1): arr.c
            <11>   DW_AT_str_offsets_base: 0x8
            <15>   DW_AT_stmt_list   : 0
            <19>   DW_AT_comp_dir    : (indexed string: 0x2): /src
            <1a>   DW_AT_low_pc      : (index: 0): 0x10f0
            <1b>   DW_AT_high_pc     : 0x29
            <1f>   DW_AT_addr_base   : 0x8
            <23>   DW_AT_loclists_base: 0xc (location list)
         <1><27>: Abbrev Number: 2 (DW_TAG_subprogram)
            <28>   DW_AT_low_pc      : (index: 0): 0x10f0
            <29>   DW_AT_high_pc     : 0x1c
            <2d>   DW_AT_frame_base  : 1 byte block: 57 	(DW_OP_reg7 (rsp))
            <2f>   DW_AT_call_all_calls: 1
            <2f>   DW_AT_name        : (indexed string: 0x3): mk_Arr
            <30>   DW_AT_decl_file   : 0
            <31>   DW_AT_decl_line   : 3
            <32>   DW_AT_prototyped  : 1
            <32>   DW_AT_type        : <0x64>
            <36>   DW_AT_external    : 1
         <2><36>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <37>   DW_AT_location    : (index: 0): 0x14 (location list)
            <38>   DW_AT_name        : (indexed string: 0xa): a
            <39>   DW_AT_decl_file   : 0
            <3a>   DW_AT_decl_line   : 3
            <3b>   DW_AT_type        : <0x7f>
         <2><3f>: Abbrev Number: 4 (DW_TAG_variable)
            <40>   DW_AT_location    : (index: 0x1): 0x22 (location list)
            <41>   DW_AT_name        : (indexed string: 0xb): r
            <42>   DW_AT_decl_file   : 0
            <43>   DW_AT_decl_line   : 3
            <44>   DW_AT_type        : <0x64>
         <2><48>: Abbrev Number: 0
         <1><49>: Abbrev Number: 2 (DW_TAG_subprogram)
            <4a>   DW_AT_low_pc      : (index: 0x1): 0x1110
            <4b>   DW_AT_high_pc     : 0x9
            <4f>   DW_AT_frame_base  : 1 byte block: 57 	(DW_OP_reg7 (rsp))
            <51>   DW_AT_call_all_calls: 1
            <51>   DW_AT_name        : (indexed string: 0x8): grid_sum
            <52>   DW_AT_decl_file   : 0
            <53>   DW_AT_decl_line   : 4
            <54>   DW_AT_prototyped  : 1
            <54>   DW_AT_type        : <0x87>
            <58>   DW_AT_external    : 1
         <2><58>: Abbrev Number: 5 (DW_TAG_formal_parameter)
            <59>   DW_AT_location    : 2 byte block: 91 8 	(DW_OP_fbreg: 8)
            <5c>   DW_AT_name        : (indexed string: 0xc): g
            <5d>   DW_AT_decl_file   : 0
            <5e>   DW_AT_decl_line   : 4
            <5f>   DW_AT_type        : <0x8b>
         <2><63>: Abbrev Number: 0
         <1><64>: Abbrev Number: 6 (DW_TAG_structure_type)
            <65>   DW_AT_name        : (indexed string: 0x7): Arr
            <66>   DW_AT_byte_size   : 12
            <67>   DW_AT_decl_file   : 0
            <68>   DW_AT_decl_line   : 1
         <2><69>: Abbrev Number: 7 (DW_TAG_member)
            <6a>   DW_AT_name        : (indexed string: 0x4): v
            <6b>   DW_AT_type        : <0x73>
            <6f>   DW_AT_decl_file   : 0
            <70>   DW_AT_decl_line   : 1
            <71>   DW_AT_data_member_location: 0
         <2><72>: Abbrev Number: 0
         <1><73>: Abbrev Number: 8 (DW_TAG_array_type)
            <74>   DW_AT_type        : <0x7f>
         <2><78>: Abbrev Number: 9 (DW_TAG_subrange_type)
            <79>   DW_AT_type        : <0x83>
            <7d>   DW_AT_count       : 3
         <2><7e>: Abbrev Number: 0
         <1><7f>: Abbrev Number: 10 (DW_TAG_base_type)
            <80>   DW_AT_name        : (indexed string: 0x5): float
            <81>   DW_AT_encoding    : 4	(float)
            <82>   DW_AT_byte_size   : 4
         <1><83>: Abbrev Number: 11 (DW_TAG_base_type)
            <84>   DW_AT_name        : (indexed string: 0x6): __ARRAY_SIZE_TYPE__
            <85>   DW_AT_byte_size   : 8
            <86>   DW_AT_encoding    : 7	(unsigned)
         <1><87>: Abbrev Number: 10 (DW_TAG_base_type)
            <88>   DW_AT_name        : (indexed string: 0x9): int
            <89>   DW_AT_encoding    : 5	(signed)
            <8a>   DW_AT_byte_size   : 4
         <1><8b>: Abbrev Number: 6 (DW_TAG_structure_type)
            <8c>   DW_AT_name        : (indexed string: 0xd): Grid
            <8d>   DW_AT_byte_size   : 24
            <8e>   DW_AT_decl_file   : 0
            <8f>   DW_AT_decl_line   : 2
         <2><90>: Abbrev Number: 7 (DW_TAG_member)
            <91>   DW_AT_name        : (indexed string: 0xc): g
            <92>   DW_AT_type        : <0x9a>
            <96>   DW_AT_decl_file   : 0
            <97>   DW_AT_decl_line   : 2
            <98>   DW_AT_data_member_location: 0
         <2><99>: Abbrev Number: 0
         <1><9a>: Abbrev Number: 8 (DW_TAG_array_type)
            <9b>   DW_AT_type        : <0x87>
         <2><9f>: Abbrev Number: 9 (DW_TAG_subrange_type)
            <a0>   DW_AT_type        : <0x83>
            <a4>   DW_AT_count       : 2
         <2><a5>: Abbrev Number: 9 (DW_TAG_subrange_type)
            <a6>   DW_AT_type        : <0x83>
            <aa>   DW_AT_count       : 3
         <2><ab>: Abbrev Number: 0
         <1><ac>: Abbrev Number: 0
        """
        _, sd, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)
        arr = only(sd["Arr"]["members"])
        @test (arr["c_type"], arr["julia_type"], arr["size"]) == ("float[3]", "NTuple{3, Cfloat}", 12)
        grid = only(sd["Grid"]["members"])     # every subrange multiplies
        @test (grid["c_type"], grid["julia_type"], grid["size"]) == ("int[2][3]", "NTuple{6, Cint}", 24)
        # The member sizes now account for the whole record.
        @test arr["size"] == parse(Int, sd["Arr"]["byte_size"])
        @test grid["size"] == parse(Int, sd["Grid"]["byte_size"])
    end

    @testset "arity guard rejects phantom parameters" begin
        # A signature claiming more parameters than the DIE tree has is a
        # wrong-argument ccall; the guard must abort rather than emit it.
        rt = Dict{String,Dict{String,Any}}(
            "free_opaque" => Dict{String,Any}("parameters" => [
                Dict("name" => "state"), Dict("name" => "next")
            ])
        )
        err = try
            DWARF_COMPILER.check_param_arity!(rt, Dict("free_opaque" => 1))
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("free_opaque", err.msg)
        @test occursin("phantom", err.msg)
    end

    @testset "arity guard accepts a matching signature" begin
        rt = Dict{String,Dict{String,Any}}(
            "free_opaque" => Dict{String,Any}("parameters" => [Dict("name" => "state")])
        )
        @test DWARF_COMPILER.check_param_arity!(rt, Dict("free_opaque" => 1)) === nothing
    end

    @testset "arity guard warns (does not abort) on unextracted parameters" begin
        # Declaration-only DIEs carry unnamed parameters that nothing can be
        # extracted from; the definition DIE supplies the real list. Loud, but
        # not fatal.
        rt = Dict{String,Dict{String,Any}}(
            "decl_only" => Dict{String,Any}("parameters" => [])
        )
        @test_logs (:warn,) DWARF_COMPILER.check_param_arity!(rt, Dict("decl_only" => 2))
    end

    @testset "arity guard is silent for functions with no subprogram DIE" begin
        rt = Dict{String,Dict{String,Any}}(
            "from_symbol_table" => Dict{String,Any}("parameters" => [])
        )
        @test DWARF_COMPILER.check_param_arity!(rt, Dict{String,Int}()) === nothing
    end

    # ── Template parameters, in both dumper dialects ───────────────────────
    #
    # GNU binutils spells the tags `DW_TAG_template_type_param` and
    # `DW_TAG_template_value_param`; llvm-dwarfdump spells them `…_parameter`.
    # The readelf parser matched the long spelling only, so on every GNU
    # binutils host `template_params` was empty for every instantiation. The
    # match is now the short spelling, a prefix of both. The dump below is
    # readelf's own output for `template<typename T, int N> struct S { T v[N];
    # int n; }; S<int, 3> s;`, trimmed; the second copy rewrites the tags the
    # way llvm-dwarfdump does, and must parse the same.
    dump_tparams_binutils = """
     <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
        <c>   DW_AT_producer    : (indexed string: 0x0): clang version 23.1.3
        <d>   DW_AT_language    : 33	(C++14)
     <1><4a>: Abbrev Number: 5 (DW_TAG_structure_type)
        <4b>   DW_AT_calling_convention: 5	(pass by value)
        <4c>   DW_AT_name        : (indexed string: 0xa): S<int, 3>
        <4d>   DW_AT_byte_size   : 16
        <4e>   DW_AT_decl_file   : 0
        <4f>   DW_AT_decl_line   : 1
     <2><50>: Abbrev Number: 6 (DW_TAG_template_type_param)
        <51>   DW_AT_type        : <0x70>
        <55>   DW_AT_name        : (indexed string: 0x5): T
     <2><56>: Abbrev Number: 7 (DW_TAG_template_value_param)
        <57>   DW_AT_type        : <0x70>
        <5b>   DW_AT_name        : (indexed string: 0x6): N
        <5c>   DW_AT_const_value : 3
     <2><5d>: Abbrev Number: 8 (DW_TAG_member)
        <5e>   DW_AT_name        : (indexed string: 0x7): v
        <5f>   DW_AT_type        : <0x74>
        <63>   DW_AT_decl_file   : 0
        <64>   DW_AT_decl_line   : 1
        <65>   DW_AT_data_member_location: 0
     <2><66>: Abbrev Number: 8 (DW_TAG_member)
        <67>   DW_AT_name        : (indexed string: 0x8): n
        <68>   DW_AT_type        : <0x70>
        <6c>   DW_AT_decl_file   : 0
        <6d>   DW_AT_decl_line   : 1
        <6e>   DW_AT_data_member_location: 12
     <2><6f>: Abbrev Number: 0
     <1><70>: Abbrev Number: 9 (DW_TAG_base_type)
        <71>   DW_AT_name        : (indexed string: 0x9): int
        <72>   DW_AT_encoding    : 5	(signed)
        <73>   DW_AT_byte_size   : 4
     <1><74>: Abbrev Number: 10 (DW_TAG_array_type)
        <75>   DW_AT_type        : <0x70>
     <2><79>: Abbrev Number: 11 (DW_TAG_subrange_type)
        <7a>   DW_AT_type        : <0x7c>
        <7e>   DW_AT_count       : 3
     <2><7f>: Abbrev Number: 0
     <1><7c>: Abbrev Number: 12 (DW_TAG_base_type)
        <7d>   DW_AT_name        : (indexed string: 0xb): __ARRAY_SIZE_TYPE__
        <7e>   DW_AT_byte_size   : 8
        <7f>   DW_AT_encoding    : 7	(unsigned)
    """
    dump_tparams_llvm = replace(dump_tparams_binutils,
        "DW_TAG_template_type_param)" => "DW_TAG_template_type_parameter)",
        "DW_TAG_template_value_param)" => "DW_TAG_template_value_parameter)")
    @test dump_tparams_llvm != dump_tparams_binutils

    @testset "template parameters parse from both dumper spellings" begin
        checked = 0
        for (label, dump) in (("binutils", dump_tparams_binutils), ("llvm-dwarfdump", dump_tparams_llvm))
            _, structs, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump)
            @test haskey(structs, "S<int, 3>")
            tp = get(structs["S<int, 3>"], "template_params", [])
            @test (label, length(tp)) == (label, 2)
            length(tp) == 2 || continue
            @test (tp[1]["kind"], tp[1]["name"], tp[1]["type"]) == ("type", "T", "int")
            @test (tp[2]["kind"], tp[2]["name"], tp[2]["type"], tp[2]["value"]) == ("value", "N", "int", 3)
            # The members are still the struct's, not the parameters'.
            @test [m["name"] for m in structs["S<int, 3>"]["members"]] == ["v", "n"]
            checked += 1
        end
        @test checked == 2
    end

    # ── `const void` is a type, not an unknown ─────────────────────────────
    #
    # clang writes `const void *` as DW_TAG_pointer_type -> DW_TAG_const_type
    # with no DW_AT_type: the qualifier applies to `void`, which has no DIE.
    # `resolve_type` answered "unknown" for a target-less const (a target-less
    # pointer and the transparent qualifiers already said `void`), so every
    # `const void *` parameter and return had c_type `unknown*`: 1257 of them in
    # llama.cpp's tables. The julia_type was right (`Ptr{Cvoid}`), the spelling
    # in metadata and in callback signatures was not.
    dump_const_void = """
     <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
        <c>   DW_AT_producer    : (indexed string: 0x0): clang version 18.1.7jl
        <d>   DW_AT_language    : 29	(C11)
     <1><100>: Abbrev Number: 14 (DW_TAG_subprogram)
        <101>   DW_AT_low_pc      : (index: 0x6): 0x1000
        <102>   DW_AT_name        : (indexed string: 0x1): takes_cv
        <103>   DW_AT_type        : <0x400>
        <104>   DW_AT_external    : 1
     <2><105>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <106>   DW_AT_location    : 2 byte block: 91 78 	(DW_OP_fbreg: -8)
        <107>   DW_AT_name        : (indexed string: 0x2): p
        <108>   DW_AT_type        : <0x400>
     <2><109>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <10a>   DW_AT_location    : 2 byte block: 91 70 	(DW_OP_fbreg: -16)
        <10b>   DW_AT_name        : (indexed string: 0x3): q
        <10c>   DW_AT_type        : <0x420>
     <2><10d>: Abbrev Number: 12 (DW_TAG_formal_parameter)
        <10e>   DW_AT_location    : 2 byte block: 91 68 	(DW_OP_fbreg: -24)
        <10f>   DW_AT_name        : (indexed string: 0x4): r
        <110>   DW_AT_type        : <0x440>
     <2><111>: Abbrev Number: 0
     <1><400>: Abbrev Number: 7 (DW_TAG_pointer_type)
        <401>   DW_AT_type        : <0x410>
     <1><410>: Abbrev Number: 9 (DW_TAG_const_type)
     <1><420>: Abbrev Number: 7 (DW_TAG_pointer_type)
        <421>   DW_AT_type        : <0x430>
     <1><430>: Abbrev Number: 9 (DW_TAG_const_type)
        <431>   DW_AT_type        : <0x435>
     <1><435>: Abbrev Number: 11 (DW_TAG_volatile_type)
     <1><440>: Abbrev Number: 7 (DW_TAG_pointer_type)
        <441>   DW_AT_type        : <0x450>
     <1><450>: Abbrev Number: 9 (DW_TAG_const_type)
        <451>   DW_AT_type        : <0x460>
     <1><460>: Abbrev Number: 5 (DW_TAG_base_type)
        <461>   DW_AT_name        : (indexed string: 0x5): char
        <462>   DW_AT_byte_size   : 1
    """

    @testset "const void is spelled, never unknown" begin
        rt, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump_const_void)
        @test haskey(rt, "takes_cv")
        params = dwarf_params_of(rt, "takes_cv")
        @test params == [("p", "const void*"), ("q", "const void*"), ("r", "const char*")]
        @test rt["takes_cv"]["c_type"] == "const void*"          # the return
        @test rt["takes_cv"]["julia_type"] == "Ptr{Cvoid}"
        # Nothing about this function is unknown to the parser.
        @test !occursin("unknown", string(rt["takes_cv"]))
        # The call type was already right; it must stay so.
        for prm in rt["takes_cv"]["parameters"]
            prm["name"] == "r" && continue
            haskey(prm, "julia_type") && @test prm["julia_type"] == "Ptr{Cvoid}"
        end
    end


    # ── A typedef with no DW_AT_type is a typedef of `void` ───────────────
    #
    # clang writes `typedef void nothing;`, an alias template of `void`,
    # `std::void_t<…>` and `enable_if<cond, void>::type` as a DW_TAG_typedef
    # with no DW_AT_type. `resolve_type` answered such a typedef with its own
    # name, so a `void` function spelled through one returned an unknown record
    # (`type`, `nothing`), and the wrapper refused it: 77 functions of
    # Boost.Multiprecision. Every shape, read with its types before the
    # functions that use them and after them (a typedef can be defined after
    # its first use). A record named `type` is in the dump too: the by-value
    # return repair must not make a `void` return that record.
    void_typedef_types = """
     <1><2f0>: Abbrev Number: 20 (DW_TAG_structure_type)
        <2f1>   DW_AT_name        : (indexed string: 0x10): enable_if<true, void>
        <2f2>   DW_AT_byte_size   : 1
     <2><300>: Abbrev Number: 21 (DW_TAG_typedef)
        <301>   DW_AT_name        : (indexed string: 0x11): type
     <2><302>: Abbrev Number: 0
     <1><310>: Abbrev Number: 21 (DW_TAG_typedef)
        <311>   DW_AT_name        : (indexed string: 0x12): nothing
     <1><320>: Abbrev Number: 22 (DW_TAG_typedef)
        <321>   DW_AT_type        : <0x310>
        <325>   DW_AT_name        : (indexed string: 0x13): nothing2
     <1><330>: Abbrev Number: 23 (DW_TAG_const_type)
        <331>   DW_AT_type        : <0x310>
     <1><340>: Abbrev Number: 22 (DW_TAG_typedef)
        <341>   DW_AT_type        : <0x350>
        <345>   DW_AT_name        : (indexed string: 0x14): cnothing
     <1><350>: Abbrev Number: 24 (DW_TAG_const_type)
     <1><360>: Abbrev Number: 21 (DW_TAG_typedef)
        <361>   DW_AT_name        : (indexed string: 0x15): alias_void<int>
     <1><370>: Abbrev Number: 21 (DW_TAG_typedef)
        <371>   DW_AT_name        : (indexed string: 0x16): void_t<int, long>
     <1><380>: Abbrev Number: 25 (DW_TAG_pointer_type)
        <381>   DW_AT_type        : <0x310>
     <1><390>: Abbrev Number: 5 (DW_TAG_base_type)
        <391>   DW_AT_name        : (indexed string: 0x17): int
        <392>   DW_AT_encoding    : 5	(signed)
        <393>   DW_AT_byte_size   : 4
     <1><3a0>: Abbrev Number: 22 (DW_TAG_typedef)
        <3a1>   DW_AT_type        : <0x390>
        <3a5>   DW_AT_name        : (indexed string: 0x18): type
     <1><3b0>: Abbrev Number: 20 (DW_TAG_structure_type)
        <3b1>   DW_AT_name        : (indexed string: 0x19): type
        <3b2>   DW_AT_byte_size   : 4
     <2><3b3>: Abbrev Number: 26 (DW_TAG_member)
        <3b4>   DW_AT_name        : (indexed string: 0x1a): a
        <3b5>   DW_AT_type        : <0x390>
        <3b9>   DW_AT_data_member_location: 0
     <2><3ba>: Abbrev Number: 0
    """
    # One subprogram per shape: (linkage name, return type DIE or nothing).
    void_typedef_fns = [("_Z9f_enableifPii", "0x300"), ("_Z7f_plainPii", "0x310"),
                        ("_Z4f_ttPii", "0x320"), ("_Z4f_cqPii", "0x330"), ("_Z4f_cvPii", "0x340"),
                        ("_Z7f_aliasPii", "0x360"), ("_Z7f_voidtPii", "0x370"),
                        ("_Z6f_voidPii", nothing), ("_Z5twicei", "0x3a0")]
    function void_typedef_subprograms()
        io = IOBuffer()
        for (i, (sym, ret)) in enumerate(void_typedef_fns)
            o = 0x1000 + 0x20 * i
            h(k) = string(o + k; base = 16)
            println(io, " <1><$(h(0))>: Abbrev Number: 14 (DW_TAG_subprogram)")
            println(io, "    <$(h(1))>   DW_AT_low_pc      : (index: 0x$(i)): 0x$(string(0x4000 + 16 * i; base = 16))")
            println(io, "    <$(h(2))>   DW_AT_linkage_name: (indexed string: 0x$(string(0x30 + i; base = 16))): $sym")
            println(io, "    <$(h(3))>   DW_AT_name        : (indexed string: 0x$(string(0x50 + i; base = 16))): fn$i")
            ret === nothing || println(io, "    <$(h(4))>   DW_AT_type        : <$ret>")
            println(io, "    <$(h(8))>   DW_AT_external    : 1")
            println(io, " <2><$(h(9))>: Abbrev Number: 12 (DW_TAG_formal_parameter)")
            println(io, "    <$(h(10))>   DW_AT_name        : (indexed string: 0x2): q")
            println(io, "    <$(h(11))>   DW_AT_type        : <0x380>")
            println(io, " <2><$(h(15))>: Abbrev Number: 0")
        end
        return String(take!(io))
    end
    void_typedef_cu = """
     <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
        <c>   DW_AT_producer    : (indexed string: 0x0): clang version 23.1.5
        <d>   DW_AT_language    : 33	(C++14)
    """

    @testset "a typedef of nothing is void, in either DIE order" begin
        checked = 0
        for order in (:types_first, :functions_first)
            body = order === :types_first ? void_typedef_types * void_typedef_subprograms() :
                                            void_typedef_subprograms() * void_typedef_types
            rt, sd, _, _ = DWARF_COMPILER.parse_dwarf_dump(void_typedef_cu * body)
            plain = rt["_Z6f_voidPii"]
            @test (plain["c_type"], plain["julia_type"], plain["size"]) == ("void", "Cvoid", 0)
            for (sym, _) in void_typedef_fns
                sym in ("_Z6f_voidPii", "_Z5twicei") && continue
                @test (order, sym, haskey(rt, sym)) == (order, sym, true)
                haskey(rt, sym) || continue
                e = rt[sym]
                # The entry a function with no DW_AT_type has, the repair
                # post-pass included (a record named `type` is in the dump).
                @test (order, sym, e["c_type"], e["julia_type"], e["size"]) ==
                      (order, sym, plain["c_type"], plain["julia_type"], plain["size"])
                # A parameter that points at a typedef of nothing is `void*`.
                @test (order, sym, [(p["c_type"], get(p, "julia_type", "?")) for p in e["parameters"]]) ==
                      (order, sym, [("void*", "Ptr{Cvoid}")])
                checked += 1
            end
            # The control: the same idiom naming `int` stays `int`.
            @test (rt["_Z5twicei"]["c_type"], rt["_Z5twicei"]["julia_type"]) == ("int", "Cint")
            @test haskey(sd, "type")                      # the record is still there
        end
        @test checked == 2 * 7
    end


    @testset "a later unit's declaration does not erase a definition's fact" begin
        # Two units, linked in both orders (readelf of the two libraries):
        #
        #   sr.h       namespace sr { struct Tool { static int make(int, int);
        #              static void reset(int); int get(int) const; int v; };
        #              int use(const Tool*); }
        #   a_def.cpp  defines the three members
        #   b_use.cpp  includes sr.h and defines use(), so its unit declares
        #              Tool's members again
        #
        # The entry of a function with a return type is rebuilt by every DIE
        # of its key, and with the defining unit FIRST the later declaration
        # dropped `has_object_pointer`: the static `make` then got a receiver
        # from the class heuristic. The order follows the IR files' names, so
        # a host showed it or did not (CI's LLVM 22 cells, 2026-11-15). The
        # void `reset` was never rebuilt and kept its answer either way.
        fx(name) = read(joinpath(@__DIR__, "fixtures", "static_redeclared.$name.readelf.txt"), String)
        want = Dict("_ZN2sr4Tool4makeEii" => false, "_ZN2sr4Tool5resetEi" => false,
                    "_ZNK2sr4Tool3getEi" => true, "_ZN2sr3useEPKNS_4ToolE" => false)
        checked = 0
        for order in ("def_first", "use_first")
            rt = RepliBuild.Compiler.parse_dwarf_dump(fx(order))[1]
            for (sym, hop) in want
                @test (order, sym, haskey(rt, sym)) == (order, sym, true)
                haskey(rt, sym) || continue
                @test (order, sym, get(rt[sym], "has_object_pointer", :absent)) == (order, sym, hop)
                checked += 1
            end
            # The rebuilt entry still carries the declaration's own facts.
            @test rt["_ZN2sr4Tool4makeEii"]["c_type"] == "int"
            @test length(rt["_ZN2sr4Tool4makeEii"]["parameters"]) == 2
        end
        @test checked == 8
    end


    @testset "a definition whose declaration comes later in the dump" begin
        # The shape clang 22 linked for test/default_arg_test (CI, 2026-11-15):
        # the first unit holds the out-of-line definitions, the class and its
        # in-class declarations are in the SECOND unit, and each definition
        # names its declaration by an offset that lies ahead of it. The
        # definition has no name of its own, so unless that offset resolves it
        # is dropped whole: the member keeps the declaration's facts alone,
        # which have no parameter names and no word on whether it is static.
        dump = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : clang version 22.1.8
         <1><20>: Abbrev Number: 2 (DW_TAG_subprogram)
            <21>   DW_AT_low_pc      : 0x11a0
            <22>   DW_AT_specification: <0x4d9>
         <2><30>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <31>   DW_AT_name        : a
            <32>   DW_AT_type        : <0x60>
         <2><34>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <35>   DW_AT_name        : b
            <36>   DW_AT_type        : <0x60>
         <2><38>: Abbrev Number: 0
         <1><40>: Abbrev Number: 2 (DW_TAG_subprogram)
            <41>   DW_AT_low_pc      : 0x11b0
            <42>   DW_AT_object_pointer: <0x50>
            <43>   DW_AT_specification: <0x4f0>
         <2><50>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <51>   DW_AT_name        : this
            <52>   DW_AT_type        : <0x70>
            <53>   DW_AT_artificial  : 1
         <2><54>: Abbrev Number: 3 (DW_TAG_formal_parameter)
            <55>   DW_AT_name        : k
            <56>   DW_AT_type        : <0x60>
         <2><58>: Abbrev Number: 0
         <1><60>: Abbrev Number: 4 (DW_TAG_base_type)
            <61>   DW_AT_name        : int
            <62>   DW_AT_byte_size   : 4
         <1><70>: Abbrev Number: 5 (DW_TAG_pointer_type)
            <71>   DW_AT_type        : <0x4c0>
         <1><78>: Abbrev Number: 0
         <0><4b0>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <4b1>   DW_AT_producer    : clang version 22.1.8
         <1><4c0>: Abbrev Number: 6 (DW_TAG_class_type)
            <4c1>   DW_AT_name        : Hinge
            <4c2>   DW_AT_byte_size   : 4
         <2><4d9>: Abbrev Number: 7 (DW_TAG_subprogram)
            <4da>   DW_AT_linkage_name: _ZN5Hinge4makeEii
            <4db>   DW_AT_name        : make
            <4dc>   DW_AT_type        : <0x60>
            <4dd>   DW_AT_declaration : 1
            <4de>   DW_AT_external    : 1
         <3><4e3>: Abbrev Number: 8 (DW_TAG_formal_parameter)
            <4e4>   DW_AT_type        : <0x60>
         <3><4e8>: Abbrev Number: 8 (DW_TAG_formal_parameter)
            <4e9>   DW_AT_type        : <0x60>
         <3><4ed>: Abbrev Number: 0
         <2><4f0>: Abbrev Number: 7 (DW_TAG_subprogram)
            <4f1>   DW_AT_linkage_name: _ZN5Hinge4stepEi
            <4f2>   DW_AT_name        : step
            <4f3>   DW_AT_type        : <0x60>
            <4f4>   DW_AT_declaration : 1
            <4f5>   DW_AT_external    : 1
         <3><4f8>: Abbrev Number: 8 (DW_TAG_formal_parameter)
            <4f9>   DW_AT_type        : <0x70>
            <4fa>   DW_AT_artificial  : 1
         <3><4fb>: Abbrev Number: 8 (DW_TAG_formal_parameter)
            <4fc>   DW_AT_type        : <0x60>
         <3><4fe>: Abbrev Number: 0
         <2><4ff>: Abbrev Number: 0
         <1><500>: Abbrev Number: 0
        """
        rt = DWARF_COMPILER.parse_dwarf_dump(dump)[1]
        @test haskey(rt, "_ZN5Hinge4makeEii") && haskey(rt, "_ZN5Hinge4stepEi")
        mk = rt["_ZN5Hinge4makeEii"]
        st = rt["_ZN5Hinge4stepEi"]
        # The definition's facts reached the member's entry...
        @test get(mk, "has_object_pointer", :absent) == false           # static
        @test get(st, "has_object_pointer", :absent) == true
        @test [p["name"] for p in mk["parameters"]] == ["a", "b"]
        @test [p["name"] for p in st["parameters"]] == ["this", "k"]
        # ...and the declaration that followed kept its own (the return type).
        @test mk["c_type"] == "int" && st["c_type"] == "int"
    end


    @testset "a function keeps its parameters around a nested subprogram" begin
        # A function's DIE can hold another subprogram: the `operator()` of a
        # lambda's closure class, a member of a local class. Where the local
        # type sits among the function's children is the compiler's choice.
        # For one that is a template argument (a lambda handed to
        # `std::thread`, a local class in `Holder<Local>`), clang 21 and 22
        # write it in FRONT of the formal parameters and clang 23 after them:
        #
        #   namespace lam {
        #   double local_in_template(const Item &item, double bias) {
        #       struct Local { double b; double go(const Item &) const; };
        #       Holder<Local> h{Local{bias}}; ... }
        #   int Box::apply(int x, int y) const {
        #       std::thread t([this] { ... }); ... } }
        #
        # The parser had one function open at a time, so the nested subprogram
        # ended the enclosing one, and parameters after it belonged to
        # nothing: the function was then described from its demangled name
        # (CI's LLVM 22 cells, 2026-12-03). The shapes below are cut from
        # `readelf --debug-dump=info` of that source built with clang 21.1.8
        # and 23.1.5; every case is parsed in both orders and must not differ.
        # One line is added: clang gives a local type's member no linkage name
        # and no `DW_AT_external`, and such a function is recorded nowhere
        # (`_subprogram_linkages`), so the ones read back here are external.
        local_class = """
         <3><35>: Abbrev Number: 4 (DW_TAG_structure_type)
            <36>   DW_AT_calling_convention: 5	(pass by value)
            <37>   DW_AT_name        : Local
            <38>   DW_AT_byte_size   : 8
         <4><3b>: Abbrev Number: 5 (DW_TAG_member)
            <3c>   DW_AT_name        : b
            <3d>   DW_AT_type        : <0x1f2>
            <43>   DW_AT_data_member_location: 0
         <4><44>: Abbrev Number: 6 (DW_TAG_subprogram)
            <45>   DW_AT_name        : go
            <48>   DW_AT_type        : <0x1f2>
            <4c>   DW_AT_declaration : 1
            <4c>   DW_AT_external    : 1
         <5><4c>: Abbrev Number: 7 (DW_TAG_formal_parameter)
            <4d>   DW_AT_type        : <0x1f6>
            <51>   DW_AT_artificial  : 1
         <5><51>: Abbrev Number: 8 (DW_TAG_formal_parameter)
            <52>   DW_AT_type        : <0x200>
         <5><56>: Abbrev Number: 0
         <4><57>: Abbrev Number: 0
        """
        item_param = """
         <3><58>: Abbrev Number: 9 (DW_TAG_formal_parameter)
            <59>   DW_AT_location    : 2 byte block: 91 78 	(DW_OP_fbreg: -8)
            <5c>   DW_AT_name        : item
            <5f>   DW_AT_type        : <0x200>
        """
        bias_param = """
         <3><63>: Abbrev Number: 9 (DW_TAG_formal_parameter)
            <64>   DW_AT_location    : 2 byte block: 91 70 	(DW_OP_fbreg: -16)
            <67>   DW_AT_name        : bias
            <6a>   DW_AT_type        : <0x1f2>
        """
        # A second local type, so parameters can sit between two of them.
        closure = """
         <3><a0>: Abbrev Number: 11 (DW_TAG_class_type)
            <a1>   DW_AT_calling_convention: 5	(pass by value)
            <a2>   DW_AT_byte_size   : 8
         <4><a4>: Abbrev Number: 5 (DW_TAG_member)
            <a5>   DW_AT_name        : bias
            <a6>   DW_AT_type        : <0x1f2>
            <a7>   DW_AT_data_member_location: 0
         <4><a8>: Abbrev Number: 12 (DW_TAG_subprogram)
            <a9>   DW_AT_name        : operator()
            <aa>   DW_AT_type        : <0x1ee>
            <ab>   DW_AT_declaration : 1
            <ab>   DW_AT_external    : 1
         <5><ac>: Abbrev Number: 7 (DW_TAG_formal_parameter)
            <ad>   DW_AT_type        : <0x1f6>
            <ae>   DW_AT_artificial  : 1
         <5><af>: Abbrev Number: 8 (DW_TAG_formal_parameter)
            <b0>   DW_AT_type        : <0x1ee>
         <5><b1>: Abbrev Number: 8 (DW_TAG_formal_parameter)
            <b2>   DW_AT_type        : <0x1ee>
         <5><b3>: Abbrev Number: 0
         <4><b4>: Abbrev Number: 0
        """
        varargs = """
         <3><6c>: Abbrev Number: 13 (DW_TAG_unspecified_parameters)
        """
        types = """
         <2><7a>: Abbrev Number: 4 (DW_TAG_structure_type)
            <7c>   DW_AT_name        : Item
            <7d>   DW_AT_byte_size   : 16
         <3><80>: Abbrev Number: 5 (DW_TAG_member)
            <81>   DW_AT_name        : id
            <82>   DW_AT_type        : <0x1ee>
            <83>   DW_AT_data_member_location: 0
         <3><89>: Abbrev Number: 5 (DW_TAG_member)
            <8a>   DW_AT_name        : w
            <8b>   DW_AT_type        : <0x1f2>
            <8c>   DW_AT_data_member_location: 8
         <3><92>: Abbrev Number: 0
         <2><93>: Abbrev Number: 0
         <1><1ee>: Abbrev Number: 15 (DW_TAG_base_type)
            <1ef>   DW_AT_name        : int
            <1f0>   DW_AT_encoding    : 5	(signed)
            <1f1>   DW_AT_byte_size   : 4
         <1><1f2>: Abbrev Number: 15 (DW_TAG_base_type)
            <1f3>   DW_AT_name        : double
            <1f4>   DW_AT_encoding    : 4	(float)
            <1f5>   DW_AT_byte_size   : 8
         <1><1f6>: Abbrev Number: 16 (DW_TAG_pointer_type)
            <1f7>   DW_AT_type        : <0x1fb>
         <1><1fb>: Abbrev Number: 17 (DW_TAG_const_type)
            <1fc>   DW_AT_type        : <0x35>
         <1><200>: Abbrev Number: 18 (DW_TAG_reference_type)
            <201>   DW_AT_type        : <0x205>
         <1><205>: Abbrev Number: 17 (DW_TAG_const_type)
            <206>   DW_AT_type        : <0x7a>
         <1><20a>: Abbrev Number: 0
        """
        # `children` is the function's child DIEs in the order a compiler
        # wrote them; `closed = false` ends the dump inside the function.
        function free_function(children...; closed = true)
            head = """
             <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
                <c>   DW_AT_producer    : clang version 21.1.8
             <1><23>: Abbrev Number: 2 (DW_TAG_namespace)
                <24>   DW_AT_name        : lam
             <2><25>: Abbrev Number: 3 (DW_TAG_subprogram)
                <26>   DW_AT_low_pc      : 0x1160
                <27>   DW_AT_high_pc     : 0x49
                <2d>   DW_AT_linkage_name: _ZN3lam17local_in_templateERKNS_4ItemEd
                <2e>   DW_AT_name        : local_in_template
                <31>   DW_AT_type        : <0x1f2>
                <35>   DW_AT_external    : 1
            """
            tail = """
             <3><6e>: Abbrev Number: 10 (DW_TAG_variable)
                <72>   DW_AT_name        : h
                <75>   DW_AT_type        : <0x1f2>
             <3><79>: Abbrev Number: 0
            """
            return closed ? string(head, children..., tail, types) : string(head, children...)
        end
        key = "_ZN3lam17local_in_templateERKNS_4ItemEd"
        named(rt, k) = [(p["name"], p["c_type"], p["position"]) for p in rt[k]["parameters"]]
        want = [("item", "const Item&", 0), ("bias", "double", 1)]

        # The order clang 23 writes is what the parser always read right.
        after = DWARF_COMPILER.parse_dwarf_dump(free_function(item_param, bias_param, local_class))
        @test named(after[1], key) == want
        @test after[1][key]["c_type"] == "double"

        # Every position of the local types among the parameters. A function
        # is named with the parameters in its symbol's order, whatever came
        # between them.
        orders = ("local class first" => (local_class, item_param, bias_param),
                  "local class between" => (item_param, local_class, bias_param),
                  "two local types first" => (closure, local_class, item_param, bias_param),
                  "a local type around each" => (closure, item_param, local_class, bias_param))
        checked = 0
        for (label, children) in orders
            tables = DWARF_COMPILER.parse_dwarf_dump(free_function(children...))
            rt = tables[1]
            @test (label, named(rt, key)) == (label, want)
            # The function is the same entry whichever order it was read in...
            @test (label, rt[key]) == (label, after[1][key])
            # ...and the nested member is still read as its own function: the
            # receiver and one parameter, none of the enclosing function's.
            @test (label, [p["name"] for p in rt["go"]["parameters"]]) == (label, ["this", "arg1"])
            @test (label, rt["go"]["c_type"]) == (label, "double")
            # The local type's own members stay its own.
            @test (label, [m["name"] for m in tables[2]["Local"]["members"]]) == (label, ["b"])
            checked += 1
        end
        @test checked == length(orders)
        # A second nested member does not take the first one's parameters.
        both = DWARF_COMPILER.parse_dwarf_dump(free_function(closure, item_param, local_class, bias_param))[1]
        @test [p["name"] for p in both["operator()"]["parameters"]] == ["this", "arg1", "arg2"]

        # `...` written after a local type still marks the enclosing function.
        va = DWARF_COMPILER.parse_dwarf_dump(free_function(local_class, item_param, bias_param, varargs))[1]
        @test named(va, key) == want
        @test get(va[key], "is_vararg", false) == true
        @test get(va["go"], "is_vararg", false) == false

        # A dump that ends inside the nested member closes both functions.
        cut = DWARF_COMPILER.parse_dwarf_dump(free_function(item_param, bias_param, local_class; closed = false))[1]
        @test [p["name"] for p in cut[key]["parameters"]] == ["item", "bias"]
        @test haskey(cut, "go")

        # A member function's definition: `this` and the object pointer are
        # the definition's own facts, read on either side of the closure.
        function member_definition(children...)
            return string("""
             <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
                <c>   DW_AT_producer    : clang version 21.1.8
             <1><23>: Abbrev Number: 2 (DW_TAG_namespace)
                <24>   DW_AT_name        : lam
             <2><300>: Abbrev Number: 4 (DW_TAG_structure_type)
                <301>   DW_AT_name        : Box
                <302>   DW_AT_byte_size   : 4
             <3><304>: Abbrev Number: 5 (DW_TAG_member)
                <305>   DW_AT_name        : v
                <306>   DW_AT_type        : <0x1ee>
                <307>   DW_AT_data_member_location: 0
             <3><310>: Abbrev Number: 14 (DW_TAG_subprogram)
                <311>   DW_AT_linkage_name: _ZNK3lam3Box5applyEii
                <312>   DW_AT_name        : apply
                <313>   DW_AT_type        : <0x1ee>
                <314>   DW_AT_declaration : 1
                <315>   DW_AT_external    : 1
             <4><318>: Abbrev Number: 7 (DW_TAG_formal_parameter)
                <319>   DW_AT_type        : <0x330>
                <31a>   DW_AT_artificial  : 1
             <4><31b>: Abbrev Number: 8 (DW_TAG_formal_parameter)
                <31c>   DW_AT_type        : <0x1ee>
             <4><31d>: Abbrev Number: 8 (DW_TAG_formal_parameter)
                <31e>   DW_AT_type        : <0x1ee>
             <4><31f>: Abbrev Number: 0
             <3><320>: Abbrev Number: 0
             <2><321>: Abbrev Number: 0
             <1><330>: Abbrev Number: 16 (DW_TAG_pointer_type)
                <331>   DW_AT_type        : <0x300>
             <1><340>: Abbrev Number: 21 (DW_TAG_subprogram)
                <341>   DW_AT_low_pc      : 0x1200
                <342>   DW_AT_high_pc     : 0x40
                <343>   DW_AT_object_pointer: <0x350>
                <344>   DW_AT_specification: <0x310>
            """, children..., """
             <2><370>: Abbrev Number: 0
            """, types)
        end
        this_param = """
         <2><350>: Abbrev Number: 20 (DW_TAG_formal_parameter)
            <351>   DW_AT_name        : this
            <352>   DW_AT_type        : <0x330>
            <353>   DW_AT_artificial  : 1
        """
        xy_params = """
         <2><358>: Abbrev Number: 9 (DW_TAG_formal_parameter)
            <359>   DW_AT_name        : x
            <35a>   DW_AT_type        : <0x1ee>
         <2><360>: Abbrev Number: 9 (DW_TAG_formal_parameter)
            <361>   DW_AT_name        : y
            <362>   DW_AT_type        : <0x1ee>
        """
        # The closure one level up, as a child of a depth-1 definition.
        member_closure = replace(closure, r"<5><" => "<4><", r"<4><" => "<3><", r"<3><" => "<2><")
        @test occursin("<2><a0>", member_closure) && occursin("<4><ac>", member_closure)
        mkey = "_ZNK3lam3Box5applyEii"
        member_orders = ("closure last" => (this_param, xy_params, member_closure),
                         "closure first" => (member_closure, this_param, xy_params),
                         "closure after this" => (this_param, member_closure, xy_params))
        mchecked = 0
        for (label, children) in member_orders
            rt = DWARF_COMPILER.parse_dwarf_dump(member_definition(children...))[1]
            @test (label, [p["name"] for p in rt[mkey]["parameters"]]) == (label, ["this", "x", "y"])
            @test (label, get(rt[mkey], "has_object_pointer", :absent)) == (label, true)
            @test (label, rt[mkey]["c_type"]) == (label, "int")
            mchecked += 1
        end
        @test mchecked == length(member_orders)

        # Nesting two deep: each function gets the parameters at its own depth.
        deep = """
         <0><b>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <c>   DW_AT_producer    : clang version 21.1.8
         <1><20>: Abbrev Number: 3 (DW_TAG_subprogram)
            <21>   DW_AT_low_pc      : 0x1000
            <22>   DW_AT_linkage_name: outer_fn
            <23>   DW_AT_name        : outer_fn
            <24>   DW_AT_type        : <0x1ee>
            <24>   DW_AT_external    : 1
         <2><30>: Abbrev Number: 11 (DW_TAG_class_type)
            <31>   DW_AT_byte_size   : 1
         <3><34>: Abbrev Number: 12 (DW_TAG_subprogram)
            <35>   DW_AT_linkage_name: middle_fn
            <36>   DW_AT_name        : middle_fn
            <37>   DW_AT_type        : <0x1ee>
            <38>   DW_AT_declaration : 1
            <38>   DW_AT_external    : 1
         <4><40>: Abbrev Number: 11 (DW_TAG_class_type)
            <41>   DW_AT_byte_size   : 1
         <5><44>: Abbrev Number: 12 (DW_TAG_subprogram)
            <45>   DW_AT_linkage_name: inner_fn
            <46>   DW_AT_name        : inner_fn
            <47>   DW_AT_declaration : 1
            <47>   DW_AT_external    : 1
         <6><50>: Abbrev Number: 9 (DW_TAG_formal_parameter)
            <51>   DW_AT_name        : i1
            <52>   DW_AT_type        : <0x1ee>
         <6><54>: Abbrev Number: 0
         <5><55>: Abbrev Number: 0
         <4><58>: Abbrev Number: 9 (DW_TAG_formal_parameter)
            <59>   DW_AT_name        : m1
            <5a>   DW_AT_type        : <0x1f2>
         <4><5c>: Abbrev Number: 9 (DW_TAG_formal_parameter)
            <5d>   DW_AT_name        : m2
            <5e>   DW_AT_type        : <0x1ee>
         <4><60>: Abbrev Number: 0
         <3><61>: Abbrev Number: 0
         <2><64>: Abbrev Number: 9 (DW_TAG_formal_parameter)
            <65>   DW_AT_name        : o1
            <66>   DW_AT_type        : <0x1f2>
         <2><68>: Abbrev Number: 0
         <1><1ee>: Abbrev Number: 15 (DW_TAG_base_type)
            <1ef>   DW_AT_name        : int
            <1f0>   DW_AT_encoding    : 5	(signed)
            <1f1>   DW_AT_byte_size   : 4
         <1><1f2>: Abbrev Number: 15 (DW_TAG_base_type)
            <1f3>   DW_AT_name        : double
            <1f4>   DW_AT_encoding    : 4	(float)
            <1f5>   DW_AT_byte_size   : 8
         <1><20a>: Abbrev Number: 0
        """
        rt = DWARF_COMPILER.parse_dwarf_dump(deep)[1]
        @test named(rt, "inner_fn") == [("i1", "int", 0)]
        @test named(rt, "middle_fn") == [("m1", "double", 0), ("m2", "int", 1)]
        @test named(rt, "outer_fn") == [("o1", "double", 0)]
        @test rt["inner_fn"]["c_type"] == "void" && rt["outer_fn"]["c_type"] == "int"
    end


    @testset "where a class's members are defined, in either unit order" begin
        # yaml-cpp's shape: the class is declared in node.h, its members are
        # defined, `inline`, in impl.h. Each definition names its in-class
        # declaration (`DW_AT_specification`) and carries a file of its own:
        # a concrete definition at -O0, the abstract instance an inlined body
        # leaves at -O2 (`DW_AT_inline`; clang 23, read off a build of the
        # Hub's reproduction). A definition in the declaration's own file
        # writes no file, and a free function's says nothing about a record.
        class_unit(o) = """
          Compilation Unit @ offset 0x$(string(o; base = 16)):
         <0><$(string(o + 0x0b; base = 16))>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <$(string(o + 0x0c; base = 16))>   DW_AT_producer    : clang version 23.1.5
         <1><$(string(o + 0x20; base = 16))>: Abbrev Number: 2 (DW_TAG_namespace)
            <$(string(o + 0x21; base = 16))>   DW_AT_name        : ih
         <2><$(string(o + 0x30; base = 16))>: Abbrev Number: 3 (DW_TAG_class_type)
            <$(string(o + 0x31; base = 16))>   DW_AT_name        : Widget
            <$(string(o + 0x32; base = 16))>   DW_AT_byte_size   : 4
            <$(string(o + 0x33; base = 16))>   DW_AT_decl_file   : 1
         <3><$(string(o + 0x38; base = 16))>: Abbrev Number: 4 (DW_TAG_member)
            <$(string(o + 0x39; base = 16))>   DW_AT_name        : v_
            <$(string(o + 0x3a; base = 16))>   DW_AT_type        : <0x$(string(o + 0x90; base = 16))>
            <$(string(o + 0x3b; base = 16))>   DW_AT_data_member_location: 0
         <3><$(string(o + 0x40; base = 16))>: Abbrev Number: 5 (DW_TAG_subprogram)
            <$(string(o + 0x41; base = 16))>   DW_AT_linkage_name: _ZNK2ih6Widget3getEv
            <$(string(o + 0x42; base = 16))>   DW_AT_name        : get
            <$(string(o + 0x43; base = 16))>   DW_AT_decl_file   : 1
            <$(string(o + 0x44; base = 16))>   DW_AT_type        : <0x$(string(o + 0x90; base = 16))>
            <$(string(o + 0x45; base = 16))>   DW_AT_declaration : 1
            <$(string(o + 0x46; base = 16))>   DW_AT_external    : 1
         <3><$(string(o + 0x50; base = 16))>: Abbrev Number: 5 (DW_TAG_subprogram)
            <$(string(o + 0x51; base = 16))>   DW_AT_linkage_name: _ZN2ih6WidgetD4Ev
            <$(string(o + 0x52; base = 16))>   DW_AT_name        : ~Widget
            <$(string(o + 0x53; base = 16))>   DW_AT_decl_file   : 1
            <$(string(o + 0x54; base = 16))>   DW_AT_declaration : 1
            <$(string(o + 0x55; base = 16))>   DW_AT_external    : 1
         <3><$(string(o + 0x60; base = 16))>: Abbrev Number: 0
         <2><$(string(o + 0x68; base = 16))>: Abbrev Number: 6 (DW_TAG_subprogram)
            <$(string(o + 0x69; base = 16))>   DW_AT_linkage_name: _ZN2ih4makeEi
            <$(string(o + 0x6a; base = 16))>   DW_AT_name        : make
            <$(string(o + 0x6b; base = 16))>   DW_AT_decl_file   : 1
            <$(string(o + 0x6c; base = 16))>   DW_AT_declaration : 1
         <2><$(string(o + 0x70; base = 16))>: Abbrev Number: 0
         <1><$(string(o + 0x90; base = 16))>: Abbrev Number: 7 (DW_TAG_base_type)
            <$(string(o + 0x91; base = 16))>   DW_AT_name        : int
            <$(string(o + 0x92; base = 16))>   DW_AT_byte_size   : 4
         <1><$(string(o + 0x98; base = 16))>: Abbrev Number: 0
        """
        # Definitions naming the declarations of the class unit at `c`.
        def_unit(o, c) = """
          Compilation Unit @ offset 0x$(string(o; base = 16)):
         <0><$(string(o + 0x0b; base = 16))>: Abbrev Number: 1 (DW_TAG_compile_unit)
            <$(string(o + 0x0c; base = 16))>   DW_AT_producer    : clang version 23.1.5
         <1><$(string(o + 0x20; base = 16))>: Abbrev Number: 8 (DW_TAG_subprogram)
            <$(string(o + 0x21; base = 16))>   DW_AT_decl_file   : 2
            <$(string(o + 0x22; base = 16))>   DW_AT_decl_line   : 9
            <$(string(o + 0x23; base = 16))>   DW_AT_specification: <0x$(string(c + 0x40; base = 16))>
            <$(string(o + 0x24; base = 16))>   DW_AT_inline      : 1	(inlined)
         <1><$(string(o + 0x30; base = 16))>: Abbrev Number: 9 (DW_TAG_subprogram)
            <$(string(o + 0x31; base = 16))>   DW_AT_low_pc      : 0x1130
            <$(string(o + 0x32; base = 16))>   DW_AT_specification: <0x$(string(c + 0x50; base = 16))>
            <$(string(o + 0x33; base = 16))>   DW_AT_decl_file   : 3
            <$(string(o + 0x34; base = 16))>   DW_AT_decl_line   : 7
         <1><$(string(o + 0x40; base = 16))>: Abbrev Number: 9 (DW_TAG_subprogram)
            <$(string(o + 0x41; base = 16))>   DW_AT_low_pc      : 0x1150
            <$(string(o + 0x42; base = 16))>   DW_AT_decl_file   : 4
            <$(string(o + 0x43; base = 16))>   DW_AT_specification: <0x$(string(c + 0x68; base = 16))>
         <1><$(string(o + 0x50; base = 16))>: Abbrev Number: 0
        """
        class_files = Dict(1 => "/y/widget.h")
        def_files = Dict(1 => "/y/lib.cpp", 2 => "/y/widget_impl.h", 3 => "/y/widget-inl.h", 4 => "/y/free_impl.h")
        for (label, dump, tables) in
                (("declaration first", class_unit(0x0) * def_unit(0x200, 0x0), [class_files, def_files]),
                 ("definitions first", def_unit(0x0, 0x200) * class_unit(0x200), [def_files, class_files]))
            @testset "$label" begin
                _, sd, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(dump; file_tables = tables)
                @test haskey(sd, "Widget")
                w = get(sd, "Widget", Dict{String,Any}())
                @test get(w, "decl_files", nothing) == ["/y/widget.h"]
                # The abstract instance (get) and the concrete definition
                # (~Widget) both count; the free function's file does not.
                @test get(w, "member_definition_files", nothing) == ["/y/widget-inl.h", "/y/widget_impl.h"]
            end
        end
        # No file tables (a dump read without its line tables): no key.
        _, sd0, _, _, _ = DWARF_COMPILER.parse_dwarf_dump(class_unit(0x0) * def_unit(0x200, 0x0))
        @test haskey(sd0, "Widget") && !haskey(sd0["Widget"], "member_definition_files")
    end

end
