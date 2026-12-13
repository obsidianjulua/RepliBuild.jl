#!/usr/bin/env julia
# test/test_coroutine_frames.jl — a C++20 coroutine's frame type is the
# compiler's, and gets no `struct_definitions` entry (2026-12-12;
# concurrencpp's GENERATOR-coroutine-frame-types report).
#
# LLVM's coroutine splitting writes one record per coroutine the library
# defines, at the top of the unit, declared at the coroutine in the project's
# own source: `<linkage name>.coro_frame_ty`, every member `DW_AT_artificial`
# (`__resume_fn`, `__destroy_fn`, `__coro_index`), and records declared INSIDE
# it that copy the promise and the awaiters (`struct_cf__task__promise_type`,
# whose member is `__int_32`). The parser took each as a library record: on
# concurrencpp 53 exported Julia structs named after mangled symbols, and the
# copies split real names by scope (`<frame>::struct_…`). Nothing can construct
# or pass one. The provenance gate now drops them where it drops a lambda's
# closure type (`Compiler._compiler_made_record`, `_inside_compiler_made_record`)
# and keeps them out of the toolchain records a by-value crossing could bring
# back. The fact asked: the name LLVM writes (`.coro_frame_ty`: a `.` is in no
# C or C++ identifier) AND every member artificial; the copies go by their
# scope, never by their names, which a library could write. For metadata built
# before, the wrap drops what it can still tell by the compiler's spelling
# (`Wrapper._drop_coroutine_frames!`).
#
# No toolchain: the DWARF is a verbatim clang 23.1.5 readelf dump (the
# compile directory replaced by `<dir>`) of this unit, built
# `-std=c++20 -O1 -g -fPIC -shared -fno-exceptions` (a hand-written
# `std::coroutine_traits` so no system header is in it):
#
#   namespace std {
#   template <class R, class...> struct coroutine_traits { using promise_type = typename R::promise_type; };
#   template <class P = void> struct coroutine_handle;
#   template <> struct coroutine_handle<void> { void* p = nullptr; static coroutine_handle from_address(void* a); };
#   template <class P> struct coroutine_handle { void* p = nullptr; /* from_address, from_promise, operator coroutine_handle<>() */ };
#   struct suspend_always { /* await_ready, await_suspend, await_resume */ };
#   }
#   namespace cf {
#   struct task {
#       struct promise_type { int value; /* get_return_object, initial_suspend, final_suspend, return_value, unhandled_exception */ };
#       std::coroutine_handle<promise_type> h;
#   };
#   task twice(int x) { co_return 2 * x; }
#   struct struct_cf__task__promise_type { int kept; };   // the frame copy's name, at namespace scope
#   int keep(struct_cf__task__promise_type* p) { return p->kept; }
#   struct Iface { virtual ~Iface(); };                    // its one member, the vptr, is artificial
#   Iface::~Iface() {}
#   }
#
# test_coroutine_frames_live.jl (devtests) builds a coroutine library with the
# standard `<coroutine>` and wraps it.

using Test
using RepliBuild

const _CF_C = RepliBuild.Compiler
const _CF_W = RepliBuild.Wrapper

const CF_DUMP = raw"""
Contents of the .debug_info section:

  Compilation Unit @ offset 0:
   Length:        0x3a9 (32-bit)
   Version:       5
   Unit Type:     DW_UT_compile (1)
   Abbrev Offset: 0
   Pointer Size:  8
 <0><c>: Abbrev Number: 1 (DW_TAG_compile_unit)
    <d>   DW_AT_producer    : (indexed string: 0): clang version 23.1.5
    <e>   DW_AT_language    : 33	(C++14)
    <10>   DW_AT_name        : (indexed string: 0x1): m.cpp
    <11>   DW_AT_str_offsets_base: 0x8
    <15>   DW_AT_stmt_list   : 0
    <19>   DW_AT_comp_dir    : (indexed string: 0x2): <dir>
    <1a>   DW_AT_low_pc      : (index: 0): 0x1130
    <1b>   DW_AT_high_pc     : 0x7a
    <1f>   DW_AT_addr_base   : 0x8
    <23>   DW_AT_loclists_base: 0xc (location list)
 <1><27>: Abbrev Number: 2 (DW_TAG_namespace)
    <28>   DW_AT_name        : (indexed string: 0x3): cf
 <2><29>: Abbrev Number: 3 (DW_TAG_structure_type)
    <2a>   DW_AT_calling_convention: 5	(pass by value)
    <2b>   DW_AT_name        : (indexed string: 0x26): task
    <2c>   DW_AT_byte_size   : 8
    <2d>   DW_AT_decl_file   : 0
    <2e>   DW_AT_decl_line   : 17
 <3><2f>: Abbrev Number: 4 (DW_TAG_member)
    <30>   DW_AT_name        : (indexed string: 0x4): h
    <31>   DW_AT_type        : <0x1b6>
    <35>   DW_AT_decl_file   : 0
    <36>   DW_AT_decl_line   : 26
    <37>   DW_AT_data_member_location: 0
 <3><38>: Abbrev Number: 3 (DW_TAG_structure_type)
    <39>   DW_AT_calling_convention: 5	(pass by value)
    <3a>   DW_AT_name        : (indexed string: 0x1f): promise_type
    <3b>   DW_AT_byte_size   : 4
    <3c>   DW_AT_decl_file   : 0
    <3d>   DW_AT_decl_line   : 18
 <4><3e>: Abbrev Number: 4 (DW_TAG_member)
    <3f>   DW_AT_name        : (indexed string: 0x6): value
    <40>   DW_AT_type        : <0x268>
    <44>   DW_AT_decl_file   : 0
    <45>   DW_AT_decl_line   : 19
    <46>   DW_AT_data_member_location: 0
 <4><47>: Abbrev Number: 5 (DW_TAG_subprogram)
    <48>   DW_AT_linkage_name: (indexed string: 0x8): _ZN2cf4task12promise_type17get_return_objectEv
    <49>   DW_AT_name        : (indexed string: 0x9): get_return_object
    <4a>   DW_AT_decl_file   : 0
    <4b>   DW_AT_decl_line   : 20
    <4c>   DW_AT_type        : <0x29>
    <50>   DW_AT_declaration : 1
    <50>   DW_AT_external    : 1
 <5><50>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <51>   DW_AT_type        : <0x26c>
    <55>   DW_AT_artificial  : 1
 <5><55>: Abbrev Number: 0
 <4><56>: Abbrev Number: 5 (DW_TAG_subprogram)
    <57>   DW_AT_linkage_name: (indexed string: 0xa): _ZN2cf4task12promise_type15initial_suspendEv
    <58>   DW_AT_name        : (indexed string: 0xb): initial_suspend
    <59>   DW_AT_decl_file   : 0
    <5a>   DW_AT_decl_line   : 21
    <5b>   DW_AT_type        : <0x1f9>
    <5f>   DW_AT_declaration : 1
    <5f>   DW_AT_external    : 1
 <5><5f>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <60>   DW_AT_type        : <0x26c>
    <64>   DW_AT_artificial  : 1
 <5><64>: Abbrev Number: 0
 <4><65>: Abbrev Number: 5 (DW_TAG_subprogram)
    <66>   DW_AT_linkage_name: (indexed string: 0x19): _ZN2cf4task12promise_type13final_suspendEv
    <67>   DW_AT_name        : (indexed string: 0x1a): final_suspend
    <68>   DW_AT_decl_file   : 0
    <69>   DW_AT_decl_line   : 22
    <6a>   DW_AT_type        : <0x1f9>
    <6e>   DW_AT_declaration : 1
    <6e>   DW_AT_external    : 1
 <5><6e>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <6f>   DW_AT_type        : <0x26c>
    <73>   DW_AT_artificial  : 1
 <5><73>: Abbrev Number: 0
 <4><74>: Abbrev Number: 7 (DW_TAG_subprogram)
    <75>   DW_AT_linkage_name: (indexed string: 0x1b): _ZN2cf4task12promise_type12return_valueEi
    <76>   DW_AT_name        : (indexed string: 0x1c): return_value
    <77>   DW_AT_decl_file   : 0
    <78>   DW_AT_decl_line   : 23
    <79>   DW_AT_declaration : 1
    <79>   DW_AT_external    : 1
 <5><79>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <7a>   DW_AT_type        : <0x26c>
    <7e>   DW_AT_artificial  : 1
 <5><7e>: Abbrev Number: 8 (DW_TAG_formal_parameter)
    <7f>   DW_AT_type        : <0x268>
 <5><83>: Abbrev Number: 0
 <4><84>: Abbrev Number: 7 (DW_TAG_subprogram)
    <85>   DW_AT_linkage_name: (indexed string: 0x1d): _ZN2cf4task12promise_type19unhandled_exceptionEv
    <86>   DW_AT_name        : (indexed string: 0x1e): unhandled_exception
    <87>   DW_AT_decl_file   : 0
    <88>   DW_AT_decl_line   : 24
    <89>   DW_AT_declaration : 1
    <89>   DW_AT_external    : 1
 <5><89>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <8a>   DW_AT_type        : <0x26c>
    <8e>   DW_AT_artificial  : 1
 <5><8e>: Abbrev Number: 0
 <4><8f>: Abbrev Number: 0
 <3><90>: Abbrev Number: 0
 <2><91>: Abbrev Number: 9 (DW_TAG_subprogram)
    <92>   DW_AT_low_pc      : (index: 0): 0x1130
    <93>   DW_AT_high_pc     : 0x2e
    <97>   DW_AT_frame_base  : 1 byte block: 57 	(DW_OP_reg7 (rsp))
    <99>   DW_AT_call_all_calls: 1
    <99>   DW_AT_linkage_name: (indexed string: 0x35): _ZN2cf5twiceEi
    <9a>   DW_AT_name        : (indexed string: 0x36): twice
    <9b>   DW_AT_decl_file   : 0
    <9c>   DW_AT_decl_line   : 28
    <9d>   DW_AT_type        : <0x29>
    <a1>   DW_AT_external    : 1
 <3><a1>: Abbrev Number: 10 (DW_TAG_formal_parameter)
    <a2>   DW_AT_location    : (index: 0): 0x1c (location list)
    <a3>   DW_AT_name        : (indexed string: 0x3d): x
    <a4>   DW_AT_decl_file   : 0
    <a5>   DW_AT_decl_line   : 28
    <a6>   DW_AT_type        : <0x268>
 <3><aa>: Abbrev Number: 11 (DW_TAG_variable)
    <ab>   DW_AT_location    : (index: 0x1): 0x2f (location list)
    <ac>   DW_AT_name        : (indexed string: 0x3e): __promise
    <ad>   DW_AT_type        : <0x25e>
    <b1>   DW_AT_artificial  : 1
 <3><b1>: Abbrev Number: 12 (DW_TAG_variable)
    <b2>   DW_AT_name        : (indexed string: 0x41): __coro_frame
    <b3>   DW_AT_decl_file   : 0
    <b4>   DW_AT_decl_line   : 28
    <b5>   DW_AT_type        : <0x329>
    <b9>   DW_AT_artificial  : 1
 <3><b9>: Abbrev Number: 13 (DW_TAG_call_site)
    <ba>   DW_AT_call_origin : <0x28f>
    <be>   DW_AT_call_return_pc: (index: 0x1): 0x113d
 <4><bf>: Abbrev Number: 14 (DW_TAG_call_site_parameter)
    <c0>   DW_AT_location    : 1 byte block: 55 	(DW_OP_reg5 (rdi))
    <c2>   DW_AT_call_value  : 2 byte block: 10 20 	(DW_OP_constu: 32)
 <4><c5>: Abbrev Number: 0
 <3><c6>: Abbrev Number: 0
 <2><c7>: Abbrev Number: 9 (DW_TAG_subprogram)
    <c8>   DW_AT_low_pc      : (index: 0x2): 0x1160
    <c9>   DW_AT_high_pc     : 0x3
    <cd>   DW_AT_frame_base  : 1 byte block: 57 	(DW_OP_reg7 (rsp))
    <cf>   DW_AT_call_all_calls: 1
    <cf>   DW_AT_linkage_name: (indexed string: 0x37): _ZN2cf4keepEPNS_29struct_cf__task__promise_typeE
    <d0>   DW_AT_name        : (indexed string: 0x38): keep
    <d1>   DW_AT_decl_file   : 0
    <d2>   DW_AT_decl_line   : 31
    <d3>   DW_AT_type        : <0x268>
    <d7>   DW_AT_external    : 1
 <3><d7>: Abbrev Number: 15 (DW_TAG_formal_parameter)
    <d8>   DW_AT_location    : 1 byte block: 55 	(DW_OP_reg5 (rdi))
    <da>   DW_AT_name        : (indexed string: 0x12): p
    <db>   DW_AT_decl_file   : 0
    <dc>   DW_AT_decl_line   : 31
    <dd>   DW_AT_type        : <0x3a2>
 <3><e1>: Abbrev Number: 0
 <2><e2>: Abbrev Number: 16 (DW_TAG_structure_type)
    <e3>   DW_AT_containing_type: <0xe2>
    <e7>   DW_AT_calling_convention: 4	(pass by ref)
    <e8>   DW_AT_name        : (indexed string: 0x2e): Iface
    <e9>   DW_AT_byte_size   : 8
    <ea>   DW_AT_decl_file   : 0
    <eb>   DW_AT_decl_line   : 33
 <3><ec>: Abbrev Number: 17 (DW_TAG_member)
    <ed>   DW_AT_name        : (indexed string: 0x2a): _vptr$Iface
    <ee>   DW_AT_type        : <0x2a0>
    <f2>   DW_AT_data_member_location: 0
    <f3>   DW_AT_artificial  : 1
 <3><f3>: Abbrev Number: 18 (DW_TAG_subprogram)
    <f4>   DW_AT_linkage_name: (indexed string: 0x2c): _ZN2cf5IfaceD4Ev
    <f5>   DW_AT_name        : (indexed string: 0x2d): ~Iface
    <f6>   DW_AT_decl_file   : 0
    <f7>   DW_AT_decl_line   : 33
    <f8>   DW_AT_virtuality  : 1	(virtual)
    <f9>   DW_AT_vtable_elem_location: 2 byte block: 10 0 	(DW_OP_constu: 0)
    <fc>   DW_AT_declaration : 1
    <fc>   DW_AT_external    : 1
    <fc>   DW_AT_containing_type: <0xe2>
 <4><100>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <101>   DW_AT_type        : <0x2b0>
    <105>   DW_AT_artificial  : 1
 <4><105>: Abbrev Number: 0
 <3><106>: Abbrev Number: 19 (DW_TAG_variable)
    <107>   DW_AT_name        : (indexed string: 0x33): __clang_vtable
    <108>   DW_AT_type        : <0x27f>
    <10c>   DW_AT_external    : 1
    <10c>   DW_AT_declaration : 1
    <10c>   DW_AT_artificial  : 1
    <10c>   DW_AT_accessibility: 3	(private)
 <3><10d>: Abbrev Number: 0
 <2><10e>: Abbrev Number: 9 (DW_TAG_subprogram)
    <10f>   DW_AT_low_pc      : (index: 0x6): 0x1190
    <110>   DW_AT_high_pc     : 0x10
    <114>   DW_AT_frame_base  : 1 byte block: 57 	(DW_OP_reg7 (rsp))
    <116>   DW_AT_call_all_calls: 1
    <116>   DW_AT_linkage_name: (indexed string: 0x3b): _ZN2cf5twiceEi.resume
    <117>   DW_AT_name        : (indexed string: 0x36): twice
    <118>   DW_AT_decl_file   : 0
    <119>   DW_AT_decl_line   : 28
    <11a>   DW_AT_type        : <0x29>
    <11e>   DW_AT_external    : 1
 <3><11e>: Abbrev Number: 20 (DW_TAG_formal_parameter)
    <11f>   DW_AT_name        : (indexed string: 0x3d): x
    <120>   DW_AT_decl_file   : 0
    <121>   DW_AT_decl_line   : 28
    <122>   DW_AT_type        : <0x268>
 <3><126>: Abbrev Number: 21 (DW_TAG_variable)
    <127>   DW_AT_location    : 2 byte block: 75 0 	(DW_OP_breg5 (rdi): 0)
    <12a>   DW_AT_name        : (indexed string: 0x41): __coro_frame
    <12b>   DW_AT_decl_file   : 0
    <12c>   DW_AT_decl_line   : 28
    <12d>   DW_AT_type        : <0x329>
    <131>   DW_AT_artificial  : 1
 <3><131>: Abbrev Number: 11 (DW_TAG_variable)
    <132>   DW_AT_location    : (index: 0x3): 0x46 (location list)
    <133>   DW_AT_name        : (indexed string: 0x3e): __promise
    <134>   DW_AT_type        : <0x25e>
    <138>   DW_AT_artificial  : 1
 <3><138>: Abbrev Number: 22 (DW_TAG_label)
    <139>   DW_AT_name        : (indexed string: 0x4f): __coro_resume_0
    <13a>   DW_AT_decl_file   : 0
    <13b>   DW_AT_decl_line   : 28
    <13c>   DW_AT_decl_column : 6
    <13d>   DW_AT_artificial  : 1
    <13d>   Unknown AT value: 3e0d: 0
    <13e>   DW_AT_low_pc      : (index: 0x6): 0x1190
 <3><13f>: Abbrev Number: 23 (DW_TAG_inlined_subroutine)
    <140>   DW_AT_abstract_origin: <0x302>
    <144>   DW_AT_low_pc      : (index: 0x7): 0x1195
    <145>   DW_AT_high_pc     : 0x3
    <149>   DW_AT_call_file   : 0
    <14a>   DW_AT_call_line   : 28
    <14b>   DW_AT_call_column : 21
 <4><14c>: Abbrev Number: 24 (DW_TAG_formal_parameter)
    <14d>   DW_AT_location    : 2 byte block: 75 10 	(DW_OP_breg5 (rdi): 16)
    <150>   DW_AT_abstract_origin: <0x30b>
 <4><154>: Abbrev Number: 24 (DW_TAG_formal_parameter)
    <155>   DW_AT_location    : 5 byte block: 75 14 6 31 24 	(DW_OP_breg5 (rdi): 20; DW_OP_deref; DW_OP_lit1; DW_OP_shl)
    <15b>   DW_AT_abstract_origin: <0x311>
 <4><15f>: Abbrev Number: 0
 <3><160>: Abbrev Number: 0
 <2><161>: Abbrev Number: 9 (DW_TAG_subprogram)
    <162>   DW_AT_low_pc      : (index: 0x8): 0x11a0
    <163>   DW_AT_high_pc     : 0xa
    <167>   DW_AT_frame_base  : 1 byte block: 57 	(DW_OP_reg7 (rsp))
    <169>   DW_AT_call_all_calls: 1
    <169>   DW_AT_linkage_name: (indexed string: 0x3c): _ZN2cf5twiceEi.destroy
    <16a>   DW_AT_name        : (indexed string: 0x36): twice
    <16b>   DW_AT_decl_file   : 0
    <16c>   DW_AT_decl_line   : 28
    <16d>   DW_AT_type        : <0x29>
    <171>   DW_AT_external    : 1
 <3><171>: Abbrev Number: 20 (DW_TAG_formal_parameter)
    <172>   DW_AT_name        : (indexed string: 0x3d): x
    <173>   DW_AT_decl_file   : 0
    <174>   DW_AT_decl_line   : 28
    <175>   DW_AT_type        : <0x268>
 <3><179>: Abbrev Number: 25 (DW_TAG_variable)
    <17a>   DW_AT_name        : (indexed string: 0x3e): __promise
    <17b>   DW_AT_type        : <0x25e>
    <17f>   DW_AT_artificial  : 1
 <3><17f>: Abbrev Number: 12 (DW_TAG_variable)
    <180>   DW_AT_name        : (indexed string: 0x41): __coro_frame
    <181>   DW_AT_decl_file   : 0
    <182>   DW_AT_decl_line   : 28
    <183>   DW_AT_type        : <0x329>
    <187>   DW_AT_artificial  : 1
 <3><187>: Abbrev Number: 22 (DW_TAG_label)
    <188>   DW_AT_name        : (indexed string: 0x50): __coro_resume_1
    <189>   DW_AT_decl_file   : 0
    <18a>   DW_AT_decl_line   : 28
    <18b>   DW_AT_decl_column : 6
    <18c>   DW_AT_artificial  : 1
    <18c>   Unknown AT value: 3e0d: 1
    <18d>   DW_AT_low_pc      : (index: 0x8): 0x11a0
 <3><18e>: Abbrev Number: 26 (DW_TAG_call_site)
    <18f>   DW_AT_call_origin : <0x2f4>
    <193>   DW_AT_call_tail_call: 1
    <193>   DW_AT_call_pc     : (index: 0x9): 0x11a5
 <4><194>: Abbrev Number: 14 (DW_TAG_call_site_parameter)
    <195>   DW_AT_location    : 1 byte block: 54 	(DW_OP_reg4 (rsi))
    <197>   DW_AT_call_value  : 2 byte block: 10 20 	(DW_OP_constu: 32)
 <4><19a>: Abbrev Number: 14 (DW_TAG_call_site_parameter)
    <19b>   DW_AT_location    : 1 byte block: 55 	(DW_OP_reg5 (rdi))
    <19d>   DW_AT_call_value  : 3 byte block: a3 1 55 	(DW_OP_entry_value: (DW_OP_reg5 (rdi)))
 <4><1a1>: Abbrev Number: 0
 <3><1a2>: Abbrev Number: 0
 <2><1a3>: Abbrev Number: 3 (DW_TAG_structure_type)
    <1a4>   DW_AT_calling_convention: 5	(pass by value)
    <1a5>   DW_AT_name        : (indexed string: 0x4c): struct_cf__task__promise_type
    <1a6>   DW_AT_byte_size   : 4
    <1a7>   DW_AT_decl_file   : 0
    <1a8>   DW_AT_decl_line   : 30
 <3><1a9>: Abbrev Number: 4 (DW_TAG_member)
    <1aa>   DW_AT_name        : (indexed string: 0x4e): kept
    <1ab>   DW_AT_type        : <0x268>
    <1af>   DW_AT_decl_file   : 0
    <1b0>   DW_AT_decl_line   : 30
    <1b1>   DW_AT_data_member_location: 0
 <3><1b2>: Abbrev Number: 0
 <2><1b3>: Abbrev Number: 0
 <1><1b4>: Abbrev Number: 2 (DW_TAG_namespace)
    <1b5>   DW_AT_name        : (indexed string: 0x5): std
 <2><1b6>: Abbrev Number: 3 (DW_TAG_structure_type)
    <1b7>   DW_AT_calling_convention: 5	(pass by value)
    <1b8>   DW_AT_name        : (indexed string: 0x25): coroutine_handle<cf::task::promise_type>
    <1b9>   DW_AT_byte_size   : 8
    <1ba>   DW_AT_decl_file   : 0
    <1bb>   DW_AT_decl_line   : 8
 <3><1bc>: Abbrev Number: 27 (DW_TAG_template_type_param)
    <1bd>   DW_AT_type        : <0x38>
    <1c1>   DW_AT_name        : (indexed string: 0x11): P
 <3><1c2>: Abbrev Number: 4 (DW_TAG_member)
    <1c3>   DW_AT_name        : (indexed string: 0x12): p
    <1c4>   DW_AT_type        : <0x27f>
    <1c8>   DW_AT_decl_file   : 0
    <1c9>   DW_AT_decl_line   : 9
    <1ca>   DW_AT_data_member_location: 0
 <3><1cb>: Abbrev Number: 5 (DW_TAG_subprogram)
    <1cc>   DW_AT_linkage_name: (indexed string: 0x20): _ZNSt16coroutine_handleIN2cf4task12promise_typeEE12from_addressEPv
    <1cd>   DW_AT_name        : (indexed string: 0x14): from_address
    <1ce>   DW_AT_decl_file   : 0
    <1cf>   DW_AT_decl_line   : 10
    <1d0>   DW_AT_type        : <0x1b6>
    <1d4>   DW_AT_declaration : 1
    <1d4>   DW_AT_external    : 1
 <4><1d4>: Abbrev Number: 8 (DW_TAG_formal_parameter)
    <1d5>   DW_AT_type        : <0x27f>
 <4><1d9>: Abbrev Number: 0
 <3><1da>: Abbrev Number: 5 (DW_TAG_subprogram)
    <1db>   DW_AT_linkage_name: (indexed string: 0x21): _ZNSt16coroutine_handleIN2cf4task12promise_typeEE12from_promiseERS2_
    <1dc>   DW_AT_name        : (indexed string: 0x22): from_promise
    <1dd>   DW_AT_decl_file   : 0
    <1de>   DW_AT_decl_line   : 11
    <1df>   DW_AT_type        : <0x1b6>
    <1e3>   DW_AT_declaration : 1
    <1e3>   DW_AT_external    : 1
 <4><1e3>: Abbrev Number: 8 (DW_TAG_formal_parameter)
    <1e4>   DW_AT_type        : <0x280>
 <4><1e8>: Abbrev Number: 0
 <3><1e9>: Abbrev Number: 5 (DW_TAG_subprogram)
    <1ea>   DW_AT_linkage_name: (indexed string: 0x23): _ZNKSt16coroutine_handleIN2cf4task12promise_typeEEcvS_IvEEv
    <1eb>   DW_AT_name        : (indexed string: 0x24): operator coroutine_handle
    <1ec>   DW_AT_decl_file   : 0
    <1ed>   DW_AT_decl_line   : 12
    <1ee>   DW_AT_type        : <0x22a>
    <1f2>   DW_AT_declaration : 1
    <1f2>   DW_AT_external    : 1
 <4><1f2>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <1f3>   DW_AT_type        : <0x285>
    <1f7>   DW_AT_artificial  : 1
 <4><1f7>: Abbrev Number: 0
 <3><1f8>: Abbrev Number: 0
 <2><1f9>: Abbrev Number: 3 (DW_TAG_structure_type)
    <1fa>   DW_AT_calling_convention: 5	(pass by value)
    <1fb>   DW_AT_name        : (indexed string: 0x18): suspend_always
    <1fc>   DW_AT_byte_size   : 1
    <1fd>   DW_AT_decl_file   : 0
    <1fe>   DW_AT_decl_line   : 14
 <3><1ff>: Abbrev Number: 5 (DW_TAG_subprogram)
    <200>   DW_AT_linkage_name: (indexed string: 0xc): _ZNKSt14suspend_always11await_readyEv
    <201>   DW_AT_name        : (indexed string: 0xd): await_ready
    <202>   DW_AT_decl_file   : 0
    <203>   DW_AT_decl_line   : 14
    <204>   DW_AT_type        : <0x271>
    <208>   DW_AT_declaration : 1
    <208>   DW_AT_external    : 1
 <4><208>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <209>   DW_AT_type        : <0x275>
    <20d>   DW_AT_artificial  : 1
 <4><20d>: Abbrev Number: 0
 <3><20e>: Abbrev Number: 7 (DW_TAG_subprogram)
    <20f>   DW_AT_linkage_name: (indexed string: 0xf): _ZNKSt14suspend_always13await_suspendESt16coroutine_handleIvE
    <210>   DW_AT_name        : (indexed string: 0x10): await_suspend
    <211>   DW_AT_decl_file   : 0
    <212>   DW_AT_decl_line   : 14
    <213>   DW_AT_declaration : 1
    <213>   DW_AT_external    : 1
 <4><213>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <214>   DW_AT_type        : <0x275>
    <218>   DW_AT_artificial  : 1
 <4><218>: Abbrev Number: 8 (DW_TAG_formal_parameter)
    <219>   DW_AT_type        : <0x22a>
 <4><21d>: Abbrev Number: 0
 <3><21e>: Abbrev Number: 7 (DW_TAG_subprogram)
    <21f>   DW_AT_linkage_name: (indexed string: 0x16): _ZNKSt14suspend_always12await_resumeEv
    <220>   DW_AT_name        : (indexed string: 0x17): await_resume
    <221>   DW_AT_decl_file   : 0
    <222>   DW_AT_decl_line   : 14
    <223>   DW_AT_declaration : 1
    <223>   DW_AT_external    : 1
 <4><223>: Abbrev Number: 6 (DW_TAG_formal_parameter)
    <224>   DW_AT_type        : <0x275>
    <228>   DW_AT_artificial  : 1
 <4><228>: Abbrev Number: 0
 <3><229>: Abbrev Number: 0
 <2><22a>: Abbrev Number: 3 (DW_TAG_structure_type)
    <22b>   DW_AT_calling_convention: 5	(pass by value)
    <22c>   DW_AT_name        : (indexed string: 0x15): coroutine_handle<void>
    <22d>   DW_AT_byte_size   : 8
    <22e>   DW_AT_decl_file   : 0
    <22f>   DW_AT_decl_line   : 4
 <3><230>: Abbrev Number: 28 (DW_TAG_template_type_param)
    <231>   DW_AT_name        : (indexed string: 0x11): P
    <232>   DW_AT_default_value: 1
 <3><232>: Abbrev Number: 4 (DW_TAG_member)
    <233>   DW_AT_name        : (indexed string: 0x12): p
    <234>   DW_AT_type        : <0x27f>
    <238>   DW_AT_decl_file   : 0
    <239>   DW_AT_decl_line   : 5
    <23a>   DW_AT_data_member_location: 0
 <3><23b>: Abbrev Number: 5 (DW_TAG_subprogram)
    <23c>   DW_AT_linkage_name: (indexed string: 0x13): _ZNSt16coroutine_handleIvE12from_addressEPv
    <23d>   DW_AT_name        : (indexed string: 0x14): from_address
    <23e>   DW_AT_decl_file   : 0
    <23f>   DW_AT_decl_line   : 6
    <240>   DW_AT_type        : <0x22a>
    <244>   DW_AT_declaration : 1
    <244>   DW_AT_external    : 1
 <4><244>: Abbrev Number: 8 (DW_TAG_formal_parameter)
    <245>   DW_AT_type        : <0x27f>
 <4><249>: Abbrev Number: 0
 <3><24a>: Abbrev Number: 0
 <2><24b>: Abbrev Number: 3 (DW_TAG_structure_type)
    <24c>   DW_AT_calling_convention: 5	(pass by value)
    <24d>   DW_AT_name        : (indexed string: 0x40): coroutine_traits<cf::task, int>
    <24e>   DW_AT_byte_size   : 1
    <24f>   DW_AT_decl_file   : 0
    <250>   DW_AT_decl_line   : 2
 <3><251>: Abbrev Number: 27 (DW_TAG_template_type_param)
    <252>   DW_AT_type        : <0x29>
    <256>   DW_AT_name        : (indexed string: 0x3f): R
 <3><257>: Abbrev Number: 29 (DW_TAG_GNU_template_parameter_pack)
 <4><258>: Abbrev Number: 30 (DW_TAG_template_type_param)
    <259>   DW_AT_type        : <0x268>
 <4><25d>: Abbrev Number: 0
 <3><25e>: Abbrev Number: 31 (DW_TAG_typedef)
    <25f>   DW_AT_type        : <0x38>
    <263>   DW_AT_name        : (indexed string: 0x1f): promise_type
    <264>   DW_AT_decl_file   : 0
    <265>   DW_AT_decl_line   : 2
 <3><266>: Abbrev Number: 0
 <2><267>: Abbrev Number: 0
 <1><268>: Abbrev Number: 32 (DW_TAG_base_type)
    <269>   DW_AT_name        : (indexed string: 0x7): int
    <26a>   DW_AT_encoding    : 5	(signed)
    <26b>   DW_AT_byte_size   : 4
 <1><26c>: Abbrev Number: 33 (DW_TAG_pointer_type)
    <26d>   DW_AT_type        : <0x38>
 <1><271>: Abbrev Number: 32 (DW_TAG_base_type)
    <272>   DW_AT_name        : (indexed string: 0xe): bool
    <273>   DW_AT_encoding    : 2	(boolean)
    <274>   DW_AT_byte_size   : 1
 <1><275>: Abbrev Number: 33 (DW_TAG_pointer_type)
    <276>   DW_AT_type        : <0x27a>
 <1><27a>: Abbrev Number: 34 (DW_TAG_const_type)
    <27b>   DW_AT_type        : <0x1f9>
 <1><27f>: Abbrev Number: 35 (DW_TAG_pointer_type)
 <1><280>: Abbrev Number: 36 (DW_TAG_reference_type)
    <281>   DW_AT_type        : <0x38>
 <1><285>: Abbrev Number: 33 (DW_TAG_pointer_type)
    <286>   DW_AT_type        : <0x28a>
 <1><28a>: Abbrev Number: 34 (DW_TAG_const_type)
    <28b>   DW_AT_type        : <0x1b6>
 <1><28f>: Abbrev Number: 37 (DW_TAG_subprogram)
    <290>   DW_AT_linkage_name: (indexed string: 0x27): _Znwm
    <291>   DW_AT_name        : (indexed string: 0x28): operator new
    <292>   DW_AT_type        : <0x27f>
    <296>   DW_AT_declaration : 1
    <296>   DW_AT_artificial  : 1
    <296>   DW_AT_external    : 1
 <2><296>: Abbrev Number: 8 (DW_TAG_formal_parameter)
    <297>   DW_AT_type        : <0x29c>
 <2><29b>: Abbrev Number: 0
 <1><29c>: Abbrev Number: 32 (DW_TAG_base_type)
    <29d>   DW_AT_name        : (indexed string: 0x29): unsigned long
    <29e>   DW_AT_encoding    : 7	(unsigned)
    <29f>   DW_AT_byte_size   : 8
 <1><2a0>: Abbrev Number: 33 (DW_TAG_pointer_type)
    <2a1>   DW_AT_type        : <0x2a5>
 <1><2a5>: Abbrev Number: 38 (DW_TAG_pointer_type)
    <2a6>   DW_AT_type        : <0x2ab>
    <2aa>   DW_AT_name        : (indexed string: 0x2b): __vtbl_ptr_type
 <1><2ab>: Abbrev Number: 39 (DW_TAG_subroutine_type)
    <2ac>   DW_AT_type        : <0x268>
 <1><2b0>: Abbrev Number: 33 (DW_TAG_pointer_type)
    <2b1>   DW_AT_type        : <0xe2>
 <1><2b5>: Abbrev Number: 40 (DW_TAG_subprogram)
    <2b6>   DW_AT_low_pc      : (index: 0x3): 0x1164
    <2b7>   DW_AT_high_pc     : 0x1
    <2bb>   DW_AT_frame_base  : 1 byte block: 57 	(DW_OP_reg7 (rsp))
    <2bd>   DW_AT_object_pointer: <0x2c7>
    <2c1>   DW_AT_call_all_calls: 1
    <2c1>   DW_AT_decl_line   : 34
    <2c2>   DW_AT_linkage_name: (indexed string: 0x39): _ZN2cf5IfaceD2Ev
    <2c3>   DW_AT_specification: <0xf3>
 <2><2c7>: Abbrev Number: 41 (DW_TAG_formal_parameter)
    <2c8>   DW_AT_name        : (indexed string: 0x31): this
    <2c9>   DW_AT_type        : <0x3a7>
    <2cd>   DW_AT_artificial  : 1
 <2><2cd>: Abbrev Number: 0
 <1><2ce>: Abbrev Number: 40 (DW_TAG_subprogram)
    <2cf>   DW_AT_low_pc      : (index: 0x4): 0x1170
    <2d0>   DW_AT_high_pc     : 0x17
    <2d4>   DW_AT_frame_base  : 1 byte block: 57 	(DW_OP_reg7 (rsp))
    <2d6>   DW_AT_object_pointer: <0x2e0>
    <2da>   DW_AT_call_all_calls: 1
    <2da>   DW_AT_decl_line   : 34
    <2db>   DW_AT_linkage_name: (indexed string: 0x3a): _ZN2cf5IfaceD0Ev
    <2dc>   DW_AT_specification: <0xf3>
 <2><2e0>: Abbrev Number: 42 (DW_TAG_formal_parameter)
    <2e1>   DW_AT_location    : (index: 0x2): 0x36 (location list)
    <2e2>   DW_AT_name        : (indexed string: 0x31): this
    <2e3>   DW_AT_type        : <0x3a7>
    <2e7>   DW_AT_artificial  : 1
 <2><2e7>: Abbrev Number: 26 (DW_TAG_call_site)
    <2e8>   DW_AT_call_origin : <0x2f4>
    <2ec>   DW_AT_call_tail_call: 1
    <2ec>   DW_AT_call_pc     : (index: 0x5): 0x1182
 <3><2ed>: Abbrev Number: 14 (DW_TAG_call_site_parameter)
    <2ee>   DW_AT_location    : 1 byte block: 54 	(DW_OP_reg4 (rsi))
    <2f0>   DW_AT_call_value  : 1 byte block: 38 	(DW_OP_lit8)
 <3><2f2>: Abbrev Number: 0
 <2><2f3>: Abbrev Number: 0
 <1><2f4>: Abbrev Number: 43 (DW_TAG_subprogram)
    <2f5>   DW_AT_linkage_name: (indexed string: 0x2f): _ZdlPvm
    <2f6>   DW_AT_name        : (indexed string: 0x30): operator delete
    <2f7>   DW_AT_declaration : 1
    <2f7>   DW_AT_artificial  : 1
    <2f7>   DW_AT_external    : 1
 <2><2f7>: Abbrev Number: 8 (DW_TAG_formal_parameter)
    <2f8>   DW_AT_type        : <0x27f>
 <2><2fc>: Abbrev Number: 8 (DW_TAG_formal_parameter)
    <2fd>   DW_AT_type        : <0x29c>
 <2><301>: Abbrev Number: 0
 <1><302>: Abbrev Number: 44 (DW_TAG_subprogram)
    <303>   DW_AT_specification: <0x74>
    <307>   DW_AT_inline      : 1	(inlined)
    <307>   DW_AT_object_pointer: <0x30b>
 <2><30b>: Abbrev Number: 41 (DW_TAG_formal_parameter)
    <30c>   DW_AT_name        : (indexed string: 0x31): this
    <30d>   DW_AT_type        : <0x31a>
    <311>   DW_AT_artificial  : 1
 <2><311>: Abbrev Number: 20 (DW_TAG_formal_parameter)
    <312>   DW_AT_name        : (indexed string: 0x32): v
    <313>   DW_AT_decl_file   : 0
    <314>   DW_AT_decl_line   : 23
    <315>   DW_AT_type        : <0x268>
 <2><319>: Abbrev Number: 0
 <1><31a>: Abbrev Number: 33 (DW_TAG_pointer_type)
    <31b>   DW_AT_type        : <0x38>
 <1><31f>: Abbrev Number: 45 (DW_TAG_variable)
    <320>   DW_AT_specification: <0x106>
    <324>   DW_AT_alignment   : 8
    <325>   DW_AT_location    :	(DW_OP_addrx <0xa>)
    <328>   DW_AT_linkage_name: (indexed string: 0x34): _ZTVN2cf5IfaceE
 <1><329>: Abbrev Number: 46 (DW_TAG_structure_type)
    <32a>   DW_AT_name        : (indexed string: 0x4d): _ZN2cf5twiceEi.coro_frame_ty
    <32b>   DW_AT_byte_size   : 32
    <32c>   DW_AT_decl_file   : 0
    <32d>   DW_AT_decl_line   : 28
    <32e>   DW_AT_alignment   : 8
 <2><32f>: Abbrev Number: 47 (DW_TAG_member)
    <330>   DW_AT_name        : (indexed string: 0x42): __resume_fn
    <331>   DW_AT_type        : <0x27f>
    <335>   DW_AT_decl_file   : 0
    <336>   DW_AT_decl_line   : 28
    <337>   DW_AT_alignment   : 8
    <338>   DW_AT_data_member_location: 0
    <339>   DW_AT_artificial  : 1
 <2><339>: Abbrev Number: 47 (DW_TAG_member)
    <33a>   DW_AT_name        : (indexed string: 0x43): __destroy_fn
    <33b>   DW_AT_type        : <0x27f>
    <33f>   DW_AT_decl_file   : 0
    <340>   DW_AT_decl_line   : 28
    <341>   DW_AT_alignment   : 8
    <342>   DW_AT_data_member_location: 8
    <343>   DW_AT_artificial  : 1
 <2><343>: Abbrev Number: 47 (DW_TAG_member)
    <344>   DW_AT_name        : (indexed string: 0x44): __coro_index
    <345>   DW_AT_type        : <0x396>
    <349>   DW_AT_decl_file   : 0
    <34a>   DW_AT_decl_line   : 28
    <34b>   DW_AT_alignment   : 1
    <34c>   DW_AT_data_member_location: 24
    <34d>   DW_AT_artificial  : 1
 <2><34d>: Abbrev Number: 47 (DW_TAG_member)
    <34e>   DW_AT_name        : (indexed string: 0x45): __int_32_0
    <34f>   DW_AT_type        : <0x39a>
    <353>   DW_AT_decl_file   : 0
    <354>   DW_AT_decl_line   : 28
    <355>   DW_AT_alignment   : 4
    <356>   DW_AT_data_member_location: 20
    <357>   DW_AT_artificial  : 1
 <2><357>: Abbrev Number: 47 (DW_TAG_member)
    <358>   DW_AT_name        : (indexed string: 0x47): struct_std__suspend_always_1
    <359>   DW_AT_type        : <0x361>
    <35d>   DW_AT_decl_file   : 0
    <35e>   DW_AT_decl_line   : 28
    <35f>   DW_AT_alignment   : 1
    <360>   DW_AT_data_member_location: 25
    <361>   DW_AT_artificial  : 1
 <2><361>: Abbrev Number: 46 (DW_TAG_structure_type)
    <362>   DW_AT_name        : (indexed string: 0x49): struct_std__suspend_always
    <363>   DW_AT_byte_size   : 1
    <364>   DW_AT_decl_file   : 0
    <365>   DW_AT_decl_line   : 28
    <366>   DW_AT_alignment   : 8
 <3><367>: Abbrev Number: 48 (DW_TAG_member)
    <368>   DW_AT_name        : (indexed string: 0x48): __int_8
    <369>   DW_AT_type        : <0x39e>
    <36d>   DW_AT_decl_file   : 0
    <36e>   DW_AT_decl_line   : 28
    <36f>   DW_AT_data_member_location: 0
    <370>   DW_AT_artificial  : 1
 <3><370>: Abbrev Number: 0
 <2><371>: Abbrev Number: 47 (DW_TAG_member)
    <372>   DW_AT_name        : (indexed string: 0x4a): struct_std__suspend_always_2
    <373>   DW_AT_type        : <0x361>
    <377>   DW_AT_decl_file   : 0
    <378>   DW_AT_decl_line   : 28
    <379>   DW_AT_alignment   : 1
    <37a>   DW_AT_data_member_location: 25
    <37b>   DW_AT_artificial  : 1
 <2><37b>: Abbrev Number: 47 (DW_TAG_member)
    <37c>   DW_AT_name        : (indexed string: 0x4b): struct_cf__task__promise_type_3
    <37d>   DW_AT_type        : <0x385>
    <381>   DW_AT_decl_file   : 0
    <382>   DW_AT_decl_line   : 28
    <383>   DW_AT_alignment   : 4
    <384>   DW_AT_data_member_location: 16
    <385>   DW_AT_artificial  : 1
 <2><385>: Abbrev Number: 46 (DW_TAG_structure_type)
    <386>   DW_AT_name        : (indexed string: 0x4c): struct_cf__task__promise_type
    <387>   DW_AT_byte_size   : 4
    <388>   DW_AT_decl_file   : 0
    <389>   DW_AT_decl_line   : 28
    <38a>   DW_AT_alignment   : 8
 <3><38b>: Abbrev Number: 48 (DW_TAG_member)
    <38c>   DW_AT_name        : (indexed string: 0x46): __int_32
    <38d>   DW_AT_type        : <0x39a>
    <391>   DW_AT_decl_file   : 0
    <392>   DW_AT_decl_line   : 28
    <393>   DW_AT_data_member_location: 0
    <394>   DW_AT_artificial  : 1
 <3><394>: Abbrev Number: 0
 <2><395>: Abbrev Number: 0
 <1><396>: Abbrev Number: 32 (DW_TAG_base_type)
    <397>   DW_AT_name        : (indexed string: 0x44): __coro_index
    <398>   DW_AT_encoding    : 8	(unsigned char)
    <399>   DW_AT_byte_size   : 1
 <1><39a>: Abbrev Number: 32 (DW_TAG_base_type)
    <39b>   DW_AT_name        : (indexed string: 0x46): __int_32
    <39c>   DW_AT_encoding    : 5	(signed)
    <39d>   DW_AT_byte_size   : 4
 <1><39e>: Abbrev Number: 32 (DW_TAG_base_type)
    <39f>   DW_AT_name        : (indexed string: 0x48): __int_8
    <3a0>   DW_AT_encoding    : 5	(signed)
    <3a1>   DW_AT_byte_size   : 1
 <1><3a2>: Abbrev Number: 33 (DW_TAG_pointer_type)
    <3a3>   DW_AT_type        : <0x1a3>
 <1><3a7>: Abbrev Number: 33 (DW_TAG_pointer_type)
    <3a8>   DW_AT_type        : <0xe2>
 <1><3ac>: Abbrev Number: 0

"""

_cf_parse(dump) = Base.invokelatest(_CF_C.parse_dwarf_dump, dump)

# The metadata a build made before the frames were dropped (the repro's, as
# `struct_definitions` had it): the frame, its copies under a frame scope, a
# copy split by scope, and the library's own records.
function _cf_old_metadata()
    rec(scopes, names...) = Dict{String,Any}("kind" => "struct", "byte_size" => "0x8", "scopes" => Any[scopes...],
        "members" => Any[Dict{String,Any}("name" => n, "c_type" => "int", "julia_type" => "Cint",
                                          "offset" => "0x0", "size" => 4) for n in names])
    return Dict{String,Any}("struct_definitions" => Dict{String,Any}(
        "_ZN4mini7doubledEi.coro_frame_ty" => rec([""], "__resume_fn"),
        "struct_mini__lazy_int__promise_type" => rec(["_ZN4mini7doubledEi.coro_frame_ty",
                                                      "_ZN4mini7failingEi.coro_frame_ty"], "__int_32"),
        "class_std____exception_ptr__exception_ptr" =>
            rec(["_ZN4mini7doubledEi.coro_frame_ty::struct_mini__lazy_int__promise_type"], "PointerType"),
        "_ZN12concurrencpp10async_lock8try_lockEv.coro_frame_ty::struct_concurrencpp__details__lazy_promise_4" =>
            rec([""], "__int_8"),
        # The same copy name that is also a real record somewhere: kept.
        "struct_std____n4861__suspend_always" => rec(["_ZN4mini7doubledEi.coro_frame_ty", "mini"], "x"),
        "lazy_int" => rec(["mini"], "h"),
        "promise_type" => rec(["mini::lazy_int"], "value"),
        # No scope recorded (older metadata): kept.
        "Plain" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x4", "members" => Any[]),
    ))
end

@testset "A coroutine's frame type is the compiler's" begin
    @testset "the parser: no frame, no copy declared in it" begin
        _, sd, _, _, ra = _cf_parse(CF_DUMP)
        @test !any(k -> occursin("coro_frame", k), keys(sd))
        @test !any(k -> occursin("coro_frame", k), keys(ra))
        # The library's records, the promise included, are as they were.
        for k in ("task", "promise_type", "Iface", "coroutine_handle<cf::task::promise_type>")
            @test (k, haskey(sd, k)) == (k, true)
        end
        @test [m["name"] for m in sd["promise_type"]["members"]] == ["value"]
        # A class whose only member is artificial (its vptr) is a library record.
        @test [m["name"] for m in sd["Iface"]["members"]] == ["_vptr\$Iface"]
        # The library's own record of the copy's name, at namespace scope: kept,
        # with its own member and no scope split against the copy.
        @test haskey(sd, "struct_cf__task__promise_type")
        @test [m["name"] for m in sd["struct_cf__task__promise_type"]["members"]] == ["kept"]
        @test get(sd["struct_cf__task__promise_type"], "scopes", nothing) == ["cf"]
        @test !any(k -> occursin("::struct_cf__task__promise_type", k), keys(sd))
        # No member row anywhere carries the parser's own `artificial` mark.
        @test !any(m -> haskey(m, "artificial"), (m for (_, d) in sd for m in d["members"]))
    end

    @testset "the fact asked: the compiler's name AND every member artificial" begin
        art(n) = Dict{String,Any}("name" => n, "artificial" => true)
        frame = Dict{String,Any}("kind" => "struct", "name" => "_ZN2cf5twiceEi.coro_frame_ty",
                                 "members" => Any[art("__resume_fn"), art("__destroy_fn")])
        @test _CF_C._compiler_made_record(frame)
        # One member the source declared: not the compiler's frame.
        mixed = merge(frame, Dict{String,Any}("members" => Any[art("__resume_fn"),
                                                              Dict{String,Any}("name" => "x")]))
        @test !_CF_C._compiler_made_record(mixed)
        # Every member artificial, a name a library writes (a class of a vptr alone).
        @test !_CF_C._compiler_made_record(merge(frame, Dict{String,Any}("name" => "Iface")))
        @test !_CF_C._compiler_made_record(merge(frame, Dict{String,Any}("members" => Any[])))
        @test !_CF_C._compiler_made_record(merge(frame, Dict{String,Any}("kind" => "enum")))
        # The dump with one frame member's DW_AT_artificial taken out: the frame
        # is a record again (the name alone does not decide).
        line = "    <339>   DW_AT_artificial  : 1\n"
        @test count(line, CF_DUMP) == 1
        _, sd1, _, _, _ = _cf_parse(replace(CF_DUMP, line => ""))
        @test haskey(sd1, "_ZN2cf5twiceEi.coro_frame_ty")
    end

    @testset "metadata built before: the wrap drops what the compiler's spelling tells" begin
        md = _cf_old_metadata()
        dropped = _CF_W._drop_coroutine_frames!(md)
        @test dropped == sort([
            "_ZN4mini7doubledEi.coro_frame_ty",
            "struct_mini__lazy_int__promise_type",
            "class_std____exception_ptr__exception_ptr",
            "_ZN12concurrencpp10async_lock8try_lockEv.coro_frame_ty::struct_concurrencpp__details__lazy_promise_4"])
        @test sort(collect(keys(md["struct_definitions"]))) ==
              ["Plain", "lazy_int", "promise_type", "struct_std____n4861__suspend_always"]
        # Metadata with no frame: nothing moves.
        md2 = Dict{String,Any}("struct_definitions" => Dict{String,Any}("lazy_int" => Dict{String,Any}()))
        @test isempty(_CF_W._drop_coroutine_frames!(md2)) && haskey(md2["struct_definitions"], "lazy_int")
    end
end
