# A Rust front end: design and measurements

Measured 2026-10-31 on Windows (MSYS2 CLANG64). Nothing in `src/` or `test/`
changed. The question is how RepliBuild wraps a Rust crate with no source
edits: it owns the build, takes types from the DWARF of that build, takes call
shapes from the LLVM IR rustc emits, and calls plain Rust functions with the
compiler's own lowering. This document also sets the order in which to build
that.

Everything below was measured on one scratch crate, `rbprobe` (Appendix A),
and a prototype of the generated sibling crate, `rbprobe_rb` (Appendix B),
unless it is marked as read or inferred. Linux was not measured (§9).

---

## 0. Answers first

1. **DWARF gives an exact layout for every type, including `repr(Rust)` field
   reordering.** Enums with data arrive as `DW_TAG_variant_part`, with the
   discriminant's location and every variant's value. Fat pointers are named
   structures (`&str`, `&dyn rbprobe::Area`). Thin pointers carry their Rust
   spelling (`&mut …`, `alloc::boxed::Box<…>`). Vtables are named variables
   with an address. Run over this dump, the existing parser reads plain
   records, tuples, fat pointers and fieldless enums exactly. It flattens every
   data enum into overlapping members and drops the discriminant. It merges
   every `Some`/`None`/`Ok`/`Err` by bare name, and it reduces `&T`, `&mut T`
   and `Box<T>` to `T*`.
2. **A `define` line alone is enough to make a correct call. It is not enough
   to make a wrapper.** All 12 probes that called with exactly the define
   line's types returned the right value. The 3 that called the same functions
   through `ccall`'s C-ABI lowering were wrong: `{ double, double }` and
   `{ i16, i16 }` returns, and `u128`. What the define line cannot say is what a `ptr` means, a borrow
   or a move. DWARF says that, one formal parameter per Rust parameter, and
   each one maps to 0, 1 or 2 IR parameters. What each crate type exports:
   - a `cdylib`: only its 5 `extern "C"` functions;
   - a `dylib` at opt-level 0: all 49 crate items, plus std;
   - a `dylib` at opt-level 3: 18 of the 46 non-generic functions.

   Mangling is v0 only.
3. **MSYS2's rustc bundles no LLVM: it loads the system `libLLVM-23.dll`.**
   Julia's LLVM 20 cannot parse rustc 1.99's define lines (`dead_on_return`).
   The plan never loads rustc's IR into any LLVM. RepliBuild reads the define
   lines as text, as it already does for clang's, and cargo and rustc do the
   link.
4. **What goes in the TOML.**
   - **Generic instantiations** are declared, with path and signature, into
     a generated sibling crate that becomes the root of the artifact.
     rustc type-checks the declaration.
   - **Drop glue** needs no TOML. The generator emits a `drop_in_place`
     function for each type that crosses by value.
   - **Panics** must end in `catch_unwind` in a generated Rust frame.
     `C-unwind` hands the panic to Julia, which kills the process. Tier 2's
     C++ EH catches it, and Rust then aborts.
5. **Staging.**
   - **Stage 1** wraps the `extern "C"` surface through the C path. It is
     plumbing.
   - **Stage 2** makes Rust-ABI calls through Tier 2 from define lines. This
     is what makes the design more than the deleted C-ABI wrapper.
   - **Stage 3** adds the generated crate: generics, ownership and panics.

---

## 1. Environment

| | |
|---|---|
| Host | Windows 11, MSYS2 CLANG64 |
| rustc | 1.99.1 (58cf8f9c3 2026-10-13) (Rev1, Built by MSYS2 project); host `x86_64-pc-windows-gnullvm`; `LLVM version: 23.1.3` |
| cargo | 1.99.1 (5f94df478 2026-08-27) (MSYS2) |
| clang | 23.1.4 (MSYS2) |
| Julia | 1.13.3, `Base.libllvm_version` 20.1.8 |
| DWARF dumper | GNU objdump 2.47 (MSYS2's `mingw64/bin`), picked by `Compiler._dwarf_dumper` |
| Demangler | `llvm-cxxfilt` (CLANG64), which reads v0 |

Rust was not installed. `pacman -S mingw-w64-clang-x86_64-rust` added rust
1.99.1-1 and two libraries (libgit2, http-parser), and reused the installed
`llvm` 23.1.4. LLVM and MLIR did not move, so `libJLCS.dll` needs no rebuild.

Builds (dev profile with `debug = 2`, `codegen-units = 1`,
`incremental = false`; each took about 0.5 s):

- `cargo rustc --lib --crate-type cdylib -- -C debuginfo=2 --emit=llvm-ir,link`,
  and the same with `dylib`;
- `--release` with `-C debuginfo=2 -C codegen-units=1`, and opt-level 1;
- `rbprobe_rb` with `RUSTFLAGS="--emit=llvm-ir,link" cargo build`, which writes
  one `.ll` per crate from one build.

Calls were made from Julia 1.13 with `ccall`. For first-class aggregate
returns they went through `Base.llvmcall` by function pointer with exactly the
define line's types. That was a measuring device only: Tier 1 stays
quarantined, and the product path is a JLCS thunk (§4.2).

---

## 2. What the deleted generator did

`compile_rust_project` (deleted in `7dfe3ee`) ran `rustc --crate-type cdylib
-g --emit=link` on the first `.rs` file and read its DWARF the way the C path
does. `GeneratorRust.jl` emitted a `ccall` per function by `DW_AT_name`, and
`infer_rust_type` mapped Rust type names by string. A list of 40 names and
the patterns `::`, `<` and `{closure` hid std types. Its fixture,
`test/rust_test/src/lib.rs`, was all `#[no_mangle] extern "C"` and
`#[repr(C)]`, and its `verify.jl` was hand-written `ccall`s.

A cdylib exports only `#[no_mangle] extern "C"` items. In this crate that is 5
of 5, and each of the 46 Rust-ABI functions is either `internal` or not
compiled at all (§4.3). So the generator
could only see an API the author had already written as C. It read no IR, and
it handled no enums with data, generics, `Drop` or panics. CHANGELOG's entry
calls it "effectively a C-ABI wrapper with extra steps".

The new design differs in two places. §4 calls any `pub fn` with rustc's own
lowering. §6 handles generics, ownership and panics without touching the crate.

---

## 3. DWARF

### 3.1 What rustc emits

- DWARF 4, `DW_AT_language 28 (Rust)`, producer `clang LLVM (rustc version
  1.99.1 …)`. There is one compile unit per crate. MSYS2's std rlibs carry no
  DWARF: the dylib's only CU is rbprobe's, and std appears only as code
  instantiated or inlined inside it.
- The dylib's dump has 23,185 lines. Its tag counts: 1,340
  `formal_parameter`, 686 `template_type_param`, 658 `subprogram`, 411
  `inlined_subroutine`, 399 `variable`, 308 `member`, 262 `lexical_block`, 206
  `namespace`, 203 `structure_type`, 101 `pointer_type`, 81 `enumerator`, 59
  `variant`, 29 `variant_part`, 15 `base_type`, 11 `array_type`, 5
  `enumeration_type`, 3 `subroutine_type`.
- There is no `typedef`, `const_type`, `reference_type`, `union_type` or
  `class_type`.

### 3.2 The layouts are exact

`Particle` is declared `tag: u8, mass: f64, id: u32, flag: u8, pos: [f32; 3]`.
DWARF puts `mass@0, id@8, pos@12, tag@24, flag@25` with `byte_size 32` and
`DW_AT_alignment 8`: rustc reordered the fields, and DWARF records the
result. Every record and every member carries `DW_AT_alignment`. `String`
nests as `vec@0` → `Vec{buf@0, len@16}` → `RawVec{inner@0}` →
`RawVecInner{cap@0, ptr@8}`, so a `String` is cap, ptr, len, with ptr and
cap swapped against the declaration order.

Both layouts were checked by calling the library:

- `Particle::new(41, 2.0)` read back `id@8 = 41` and `mass@0 = 2.0`;
- `make_greeting("julia")`, decoded at those three offsets, read `"hello julia"`
  (§4.2).

### 3.3 New shapes

| Shape | Example | What the DWARF says |
|---|---|---|
| Tagged enum | `Shape`, 24 bytes | `structure_type` → `variant_part` with `DW_AT_discr` naming an artificial unnamed member (`u64` at 0) → three `variant`s with `discr_value` 0, 1, 2. Each holds a member named after the variant, typed by a nested `structure_type` of the enum's whole size whose fields sit after the tag (`Circle.r@8`, `Rect.w@8, h@16`). |
| Niche enum | `Slot`, 8 bytes (`Empty \| Full(Box<Particle>)`) | The discriminant is the Box pointer (`u64` at 0). `Empty` has `discr_value 0`; `Full` has none, which makes it the default variant (every other value). |
| Niche in a `bool` | `Mode`, 1 byte (`On(bool) \| Off \| Auto`) | The discriminant is the `bool` byte; `Off` is 2, `Auto` 3, and `On` is the default. |
| `Option<i32>` | 8 bytes | Tag `u32` at 0 (`None` 0, `Some` 1), payload at 4. |
| Fieldless enum | `Level` | `enumeration_type` with `DW_AT_enum_class`, underlying `u8`. |
| Fat pointer | `&str`, `&[f64]`, `&dyn Area` | `structure_type` named `&str`: `data_ptr@0, length@8`. `&dyn rbprobe::Area`: `pointer@0, vtable@8` (typed `&[usize; 5]`). `Box<dyn Area>` is a structure too. |
| Thin pointer | `&Particle`, `&mut String`, `Box<Particle>`, `*const ()` | `pointer_type` whose `DW_AT_name` is the Rust spelling, e.g. `alloc::boxed::Box<rbprobe::Particle, alloc::alloc::Global>`. |
| Vtable | `<Particle as Area>` | A `DW_TAG_variable` named `<rbprobe::Particle as rbprobe::Area>::{vtable}` with `DW_OP_addr`. Its type, `…::{vtable_type}` (40 bytes), is `drop_in_place@0, size@8, align@16, __method3@24, __method4@32`. Slots are positional; the trait has no DIE. |
| Names | | Bare names inside `DW_TAG_namespace` (206 of them, including `{impl#N}` for impl blocks). Instantiations are spelled in the name (`Pair<i32>`, `Vec<i64, alloc::alloc::Global>`) with `template_type_param` children. Tuples are `(i32, f64)` with members `__0`, `__1`; closures are `{closure_env#0}`. |
| Methods | `Particle::new`, `bump`, `kinetic` | Declaration subprograms nested in the struct DIE, with linkage names. `self` is an ordinary first formal parameter. |
| Zero-sized type | `Z` | `byte_size 0`. A ZST parameter is a formal parameter in DWARF and absent from the IR (§4.1). |
| Repeated names | | 13 `Some`, 13 `None`, 7 `Ok`, 7 `Err`, 2 `Empty` structure DIEs (one per enum or instantiation that has the variant), and 7 `{closure_env#0}`. |

### 3.4 What `parse_dwarf_dump` makes of it

The probe ran `Compiler.parse_dwarf_dump` over the GNU objdump dump, with
`_dwarf_file_tables`. It found 416 functions, 139 `struct_defs` and 60
`record_abi` entries. `check_param_arity!` warned of 23 under-counts, all on
std functions inlined into the crate.

| | Result |
|---|---|
| Plain records, tuples, fat pointers | Exact: `Particle` (all five reordered offsets), `Pair<i32>`, `Two16`, `Three32`, `F2`, `CPoint`, `Holder`, `(i32, f64)`, `&str`, `&[f64]`, `&dyn rbprobe::Area`, `String`, `Vec<i64, …>` |
| Fieldless enum | Exact: `__enum__Level` with `Low = 0, Mid = 1, High = 2` |
| Enums with data | Flattened. `Shape` → `[Circle@0, Rect@0, Empty@0]`, `Slot` → `[Empty@0, Full@0]`, `Mode` → `[On@0, Off@0, Auto@0]`. The discriminant member, its offset and every `discr_value` are gone. |
| Variant structs | Keyed by bare name at top level. `Some` keeps one definition marked `conflict` with sizes `[0, 4, 8, 16, 24]`; `None` and `Empty` are absent. |
| Pointers | `&Particle` and `Box<Particle>` both become `Particle*`, so `unbox_id(b: Box<Particle>)` and `particle_mass(p: &Particle)` get the same parameter type. |
| Functions | All of the crate's functions, with one DWARF parameter per Rust parameter (`str_len(s::&str)`, `dyn_area(a::&dyn rbprobe::Area)`). `class` is empty for every method, because `_qualified_name_parts` reads Itanium names. |
| `record_abi` | `pass` is `nothing` for every record (Rust emits no `DW_AT_calling_convention`); `empty` is true for ZSTs. |

### 3.5 What it would need

- **Variant parsing**, giving an enum layout fact: the discriminant's offset,
  size and type, each variant's `discr_value` or "default", and each variant's
  payload type. Without it a data enum can only cross as opaque bytes.
- **Scoped type keys.** An enum scopes its variants (`Option<i32>::Some`), and
  the namespace path scopes everything else. CLAUDE.md lists "distinct types
  sharing a bare name" as an open problem; in Rust it is the default case.
- **Pointer kinds**, read from the pointer DIE's name: `&`, `&mut`, `*const`,
  `*mut`, `Box<…>`, `NonNull<…>`. Ownership (§6.2) depends on this.
- **Rust base names**: `u8`…`u128`, `i8`…`i128`, `f32`, `f64`, `bool`, `char`,
  `usize`, `isize` and `()`, not C spellings. A `char` is a 4-byte Unicode
  scalar value, so it is `UInt32` in Julia, not `Char`.
- **Methods scoped by DWARF nesting**, not by demangling. Trait-impl methods
  sit in `{impl#N}` namespaces, and only their v0 linkage names say which
  trait they implement.
- **Vtable variables** (address and slot types), and only if Julia is to
  dispatch on `dyn` itself (§6.4).

The recommendation is a separate pass over the same GNU-binutils text,
selected by `DW_AT_language 28`, that fills the same metadata shapes plus the
new facts. It should not be more branches inside `parse_dwarf_dump`. That
function's C++ heuristics (the Itanium `class`, the receiver gates,
bare-name canonicalisation) are the parts that are wrong for Rust.

---

## 4. Calls

### 4.1 The lowered signatures

These are the IR `define` lines of the dylib at opt-level 0 (names
demangled, debug metadata dropped). The release build adds attributes
(`noundef`, `noalias`, `nonnull`, `dereferenceable(N)`, `captures(…)`,
`dead_on_return`, `range(…)`). For the three exported functions compared
(`string_len_owned`, `unbox_id`, `make_area`), it does not change a type.

| Rust | `define` |
|---|---|
| `str_len(s: &str) -> usize` | `i64 (ptr %s.0, i64 %s.1)` |
| `slice_sum(v: &[f64]) -> f64` | `double (ptr align 8 %v.0, i64 %v.1)` |
| `index_of(v: &[i32], i: usize) -> i32` | `i32 (ptr align 4 %v.0, i64 %v.1, i64 %i)` |
| `dyn_area(a: &dyn Area) -> f64` | `double (ptr %a.0, ptr align 8 %a.1)` |
| `make_area(k: u32) -> Box<dyn Area>` | `{ ptr, ptr } (i32 %k)` |
| `two16_swap(t: Two16) -> Two16` (two `u16`) | `{ i16, i16 } (i16 %t.0, i16 %t.1)` |
| `f2_make(x: f64, y: f64) -> F2` (two `f64`) | `{ double, double } (double %x, double %y)` |
| `f2_dot(a: F2, b: F2) -> f64` | `double (double %a.0, double %a.1, double %b.0, double %b.1)` |
| `tuple_ret(a: i32) -> (i32, f64)` | `{ i32, double } (i32 %a)` |
| `checked_div(a: i32, b: i32) -> Option<i32>` | `{ i32, i32 } (i32 %a, i32 %b)` |
| `three32_sum(t: Three32) -> u32` (12 bytes) | `i32 (ptr align 4 %t)` |
| `three32_make(a: u32) -> Three32` | `void (ptr sret([12 x i8]) align 4 %_0, i32 %a)` |
| `particle_mass(p: &Particle) -> f64` | `double (ptr align 8 %p)` |
| `particle_by_value(p: Particle) -> Particle` | `void (ptr sret([32 x i8]) align 8 %_0, ptr align 8 %p)` |
| `make_greeting(name: &str) -> String` | `void (ptr sret([24 x i8]) align 8 %_0, ptr %0, i64 %1)` |
| `string_len_owned(s: String) -> usize` | `i64 (ptr align 8 %s)` |
| `parse_num(s: &str) -> Result<i64, String>` | `void (ptr sret([24 x i8]) align 8 %_0, ptr %s.0, i64 %s.1)` |
| `boxed_particle(id: u32) -> Box<Particle>` | `align 8 ptr (i32 %id)` |
| `slot_make(id: u32) -> Slot` | `align 8 ptr (i32 %id)` |
| `opt_ref_id(p: Option<&Particle>) -> u32` | `i32 (ptr align 8 %p)` |
| `mode_code(m: Mode) -> i32` | `i32 (i8 %0)` |
| `level_next(l: Level) -> Level` | `i8 (i8 %l)` |
| `char_code(c: char) -> u32` | `i32 (i32 %c)` |
| `wide(x: u128) -> u128` | `i128 (i128 %x)` |
| `Particle::kinetic(&self, v: f64) -> f64` | `double (ptr align 8 %self, double %v)` |
| `<Shape as Area>::label(&self) -> String` | `void (ptr sret([24 x i8]) align 8 %_0, ptr align 8 %self)` |
| `largest::<f64>(xs: &[f64]) -> f64` | `double (ptr align 8 %xs.0, i64 %xs.1)` |
| *second crate, `small` (Appendix A.2)* | |
| `b3(x: B3) -> B3` (three `u8`) | `i24 (i24 %0)` |
| `i3(x: I3) -> I3` (three `u16`) | `i48 (i48 %0)` |
| `l2(x: L2) -> L2` (`u64`, `u32`) | `{ i64, i32 } (i64 %x.0, i32 %x.1)` |
| `e1(x: E1) -> E1` (three `f32`) | `void (ptr sret([12 x i8]) align 4 %_0, ptr align 4 %x)` |
| `z(_z: Z, a: i32) -> Z` (`Z` is zero-sized) | `void (i32 %a)` |
| `flag(b: bool) -> bool` | `zeroext i1 (i1 zeroext %b)` |
| `opt_box(b: Option<Box<u32>>) -> Option<Box<u32>>` | `align 4 ptr (ptr align 4 %b)` |

The rules that show (rustc's Rust-ABI adjustment, not the C ABI):

- A two-scalar value (a fat pointer, a pair struct, a tuple, `Option<i32>`) is
  two IR arguments, and returns as a first-class `{ a, b }`.
- Any other aggregate up to 8 bytes is one integer of its size (`i24`, `i48`).
- Anything larger goes by plain `ptr` to a copy the caller made, never `byval`,
  and returns through `sret([N x i8])`.
- A zero-sized value is nothing.
- `bool` is `zeroext i1`.
- A function that may unwind carries `personality ptr @rust_eh_personality`.

On the same target, Win64's C ABI passes a 16-byte record such as `F2` by
reference and returns it through a hidden pointer. The Rust ABI passes two
doubles and returns them in two registers.

### 4.2 Calling from the define line alone

| Probe | How | Result |
|---|---|---|
| `must_positive(5)` | `ccall`, `i32 (i32)` | 5 |
| `str_len("héllo")` | `ccall`, `(Ptr{UInt8}, Int64)` | 6 |
| `slice_sum([1, 2.5, 4])` | `ccall`, `(Ptr{Float64}, Int64)` | 7.5 |
| `f2_dot((1,2), (3,4))` | `ccall`, four `Float64` | 11.0 |
| `f2_make(1.5, 2.5)` | IR signature, `{ double, double }` | (1.5, 2.5) |
| the same, as a C struct return | `ccall` returning `F2` | **wrong**: (1.29e-311, 0.0) |
| `two16_swap(1, 2)` | IR signature, `{ i16, i16 }` | (2, 1) |
| the same, as a C struct return | `ccall` returning `Two16` | **wrong**: (2, 0) |
| `checked_div(7, 2)`, `checked_div(1, 0)` | IR signature, `{ i32, i32 }` | (1, 3); tag 0 |
| `make_area(0)` then `dyn_area` | IR signature `{ ptr, ptr }`, then `ccall (ptr, ptr)` | 6.0; the vtable's size/align read 24/8 |
| `Particle::new`, `particle_by_value`, `kinetic` | `ccall` with `sret` buffer and `ptr` | right values at DWARF offsets |
| `make_greeting("julia")` | `ccall` with `sret` buffer | `"hello julia"`, then freed by the binary's `drop_glue::<String>` |
| `wide(2^100 + 7)` | IR signature, `i128 (i128)` | right |
| the same | `ccall` with `UInt128` | **wrong**: Julia's `ccall` lowers `UInt128` differently from LLVM's `i128` on this target |

Conclusions:

- **The define line alone gives a correct call.** All 12 calls made with
  exactly the define line's types returned the right value, with nothing else
  known about the function.
- **The define line alone does not give a wrapper.**
  - At opt-level 0, `particle_mass(p: &Particle)` and
    `particle_by_value(p: Particle)` both take `ptr align 8`. One borrows; the
    other receives a copy that the callee owns and drops. `string_len_owned`
    frees the `String` it is given.
  - Value names do not settle it either. `%s.0`, `%s.1` mark a split
    parameter when the parameter is a plain binding, but `make_greeting`'s
    `name` is `%0, %1` and `must_positive`'s `x` is `%0`.

  DWARF says what each parameter is; the IR says how it is passed.
- **The join** walks DWARF's formal parameters in order against the IR's
  parameters after any `sret`. Each DWARF parameter takes:
  - 0 IR parameters, if its `byte_size` is 0;
  - 2, if its DWARF shape is two scalars and the next two IR types match them;
  - otherwise 1: a scalar, `iN` of its size, or `ptr` for an indirect
    aggregate.

  A function whose IR parameters are not all consumed exactly is refused. That
  is the rule `_c_byval_facts` already applies to `byval`: counts and names
  must agree, else no fact.
- **Tier 3 can carry only part of this.** It works where every IR type is a
  scalar or a pointer, which covered most probes. First-class aggregate returns
  and `i128` need a thunk.
- **JLCS cannot issue these calls today.** `buildCallShape` classifies every
  `!llvm.struct` operand and result as a C record (by the SysV statement, or
  by `classifyWin64Struct`). On Win64 that returns `F2` through a hidden
  pointer, which is the C ABI and the measured wrong answer. A Rust call needs
  a form that passes the define line's types through verbatim, with their
  ABI attributes (`sret(T)` and its `align`, `zeroext` and `signext`), and no
  classification. That is the one dialect change Stage 2 needs.

### 4.3 What each crate type exports

| Build | Exports | Crate items exported | Notes |
|---|---|---|---|
| `cdylib`, opt-level 0 | 5 | 0 | Exactly the five `#[no_mangle] extern "C"` names. Its IR has 12 defines: the 7 Rust ones are `internal`, and only functions reachable from the C surface were compiled at all. |
| `dylib`, opt-level 0 | 1,919 | all 49 | 1,912 v0 symbols, plus the 5 `extern "C"` names, `rust_eh_personality` and the metadata symbol. The 49 crate items are 46 non-generic functions (38 free functions, 3 inherent methods, 4 trait-impl methods, `Drop::drop`), the static `DROPS`, and the 2 instantiations the crate made (`largest::<f64>`, `Pair::<i32>::sum`). std is linked statically and exported too, as is the drop glue the crate instantiated. |
| `dylib`, opt-level 1 | — | 28 functions | |
| `dylib`, opt-level 3 | 1,806 | 18 functions | Small non-generic `pub fn`s are cross-crate-inlinable and get neither a symbol nor a define (`str_len`, `f2_dot`, `wide`, `Particle::new`, …). Without share-generics, `largest::<f64>` is gone. |
| opt-level 3, `-C link-dead-code=yes` | — | 18 functions | No effect. |
| opt-level 3, `-Z cross-crate-inline-threshold=never` | — | all 46 | An unstable flag, measured under `RUSTC_BOOTSTRAP=1` only. It confirms the cause; it is not usable. |

Mangling:

- **v0 only.** `-C symbol-mangling-version=legacy` fails on 1.99.1 ("requires
  `-Z unstable-options`"). Every Rust symbol is `_R…`. The Itanium machinery
  (`_qualified_name_parts`, `_is_itanium_thunk`) must never be pointed at
  these names. CLANG64's `llvm-cxxfilt` demangles v0.
- **The crate disambiguator depends on the build.** rbprobe is
  `CsUmzxmMh9ni_7rbprobe` when built as the root dylib and
  `Cs2NyCfjW8iWo_7rbprobe` when built as rbprobe_rb's dependency. Names must
  be read from the build RepliBuild ran, never written down.
- **An instantiation carries the crate that made it as a suffix.**
  `core::ptr::drop_glue::<alloc::string::String>`, instantiated in rbprobe, is
  `_RINvNtCs5EhuIZY1uw6_4core3ptr9drop_glue…ECsUmzxmMh9ni_7rbprobe`. The
  surface filter keys on the path root (the crate the item belongs to), not on
  the crate's name appearing anywhere in the symbol.
- Rust 1.99 names drop glue `core::ptr::drop_glue::<T>`. The vtable slot is
  still called `drop_in_place`.

---

## 5. LLVM

- **MSYS2's rustc uses the system LLVM.** `rustc.exe` loads `libLLVM-23.dll`
  from `clang64/bin` (per `ldd`), the same DLL that clang 23.1.4 and
  libJLCS use. `rustc -vV` reports 23.1.3, the version it was built against.
  On the reference host, rustc's IR and libJLCS's thunk modules therefore come
  from one libLLVM.
- **rustup's toolchains carry rustc's own LLVM** inside `rustc_driver`. This
  was not measured here. On Linux, where rustup is the usual source and CI's
  LLVM is apt.llvm.org 22 or 23, rustc's LLVM will usually differ from the
  system's.
- **Julia's LLVM cannot read this IR.** Julia 1.13.3's libLLVM is 20.1.8. It
  parsed `captures(none)` and `range(…)` from rustc's release define lines and
  rejected `dead_on_return` (`error: expected ')' at end of argument list`).
  rustc wrote that attribute on `string_len_owned`'s by-value `String`
  parameter at opt-level 3. So rustc's IR cannot be loaded into
  Julia's LLVM, and the same holds for any LLVM older than rustc's.
- **The target matches clang's.** The IR's triple is `x86_64-pc-windows-gnu`
  (host `x86_64-pc-windows-gnullvm`), and its datalayout is byte-identical to
  clang's for `x86_64-w64-windows-gnu`. The target features differ (rustc's
  baseline adds `cx16`, `sse3`, `sahf`), which no call depends on.

The plan:

- **cargo builds and rustc links.** RepliBuild's own link step (in-process
  libLLVM for C, clang for C++) never sees a Rust object or Rust IR.
- **RepliBuild reads only the define lines, as text**, the way
  `_nounwind_definitions` and `_byval_definitions` already read clang's
  (`_ir_split_params` splits the parameter list). With more than one codegen
  unit, rustc writes one `.ll` per unit (16 files at `codegen-units=16`). The
  reader takes them all, as those functions already take a list.
- **The thunk module is JLCS's own.** It is built from transcribed signatures
  and lowered by the system LLVM. "One LLVM per module" holds because no LLVM
  reads another's IR, so `_assert_debug_info_kept` has nothing to check here.
- **One risk remains: two LLVMs lowering the same IR type**, rustc's for the
  definition and the system's for the thunk's call. On MSYS2 they are one
  DLL. Where they differ (rustup), record rustc's LLVM major in the toolchain
  identity, and refuse types whose lowering changed between majors. `i128` is
  the measured example of an IR type with two lowerings on this target
  (`ccall`'s and LLVM's).
- **The toolchain identity for the project hash** is `rustc -vV` (commit hash
  and LLVM version), `cargo -V`, `Cargo.lock` and the target triple.

---

## 6. What must be declared

### 6.1 Generic instantiations: a generated sibling crate

A dylib holds only the instantiations its own code made. `largest::<f64>`
(used by `largest_f64`) and `Pair::<i32>::sum` were exported at opt-level 0
only because share-generics is on in the dev profile; at opt-level 3 neither
was. `largest::<i32>` exists nowhere, and DWARF has nothing for a generic
nobody instantiated.

The prototype `rbprobe_rb` (Appendix B) is a `dylib` crate that depends on
rbprobe as an rlib. It has one non-generic function per instantiation:
`__rb_largest_i32` calls `rbprobe::largest::<i32>`, and `__rb_pair_f64_sum`
calls `Pair::<f64>::sum`. One `cargo build` built both crates, and both
functions answered (9 and 3.75). **The sibling crate is the root of the
artifact RepliBuild wraps.** `rbprobe_rb.dll` exports 49 symbols rooted in
rbprobe beside the shim's 8, so the process has one copy of the crate and of
its statics.

As with `[types] templates`, the set is declared. The generator cannot spell
an instantiation's signature: RepliBuild reads no Rust source, and a generic
that was never instantiated has no DWARF. So the declaration carries the
signature, and rustc type-checks it when it builds the generated crate. A
wrong one is a compile error, never a silent wrong call. The forwarders get
`#[inline(never)]`, so they keep a symbol at any opt-level (§4.3).

### 6.2 Ownership and drop

- **Drop glue exists only for types the crate drops itself.** The dylib has
  `drop_glue::<String>`, `<Vec<i64>>`, `<Vec<u8>>` and `<Box<Particle>>`. It
  has none for `Holder`, which the crate builds and returns but never drops,
  and none for `Box<dyn Area>`.
- **Calling `Drop::drop` is not dropping.** `<Holder as Drop>::drop` is
  exported. Calling it ran the user's `drop` (`DROPS` went 0 → 1) and freed
  neither field.
- **`drop_glue::<String>` from the binary freed** the `String` that
  `make_greeting` returned.
- **The generated crate's drop function freed `Holder`.**
  `__rb_drop_holder(p: *mut Holder) { ptr::drop_in_place(p) }` ran the user's
  `drop` and freed both fields. `__rb_drop_box_dyn_area` compiled, and pulled
  `drop_glue::<Box<dyn Area>>` into the binary, but was not called.

So drop glue needs no TOML. The generator emits a `drop_in_place` function for
every type that crosses by value out of Rust, and it knows those types from
DWARF.

On the Julia side:

- An owned value lives in an owning wrapper whose finalizer calls that function
  (the `Managed<X>` pattern).
- A by-value Rust parameter is a move: the callee drops it, as
  `string_len_owned` does, so the wrapper is spent after the call.
- `&T` and `&mut T` are borrows.

The pointer DIE's name (§3.5) is what tells these apart. Rust memory is freed
only by Rust drop glue, never by `Libc.free`; the two-runtime rule for C on
Windows already says the same.

A TOML key is needed only where DWARF's name is not a path the generated
crate can write. Two cases:

- a type defined in a private module and re-exported with `pub use`;
- the default allocator parameter that DWARF spells out, as in
  `Box<dyn rbprobe::Area, alloc::alloc::Global>`. Naming `alloc::alloc::Global`
  is unstable.

rustc rejects a path it cannot name when it builds the generated crate, so
both fail loudly.

### 6.3 Panics: `catch_unwind` in one generated Rust frame

| Case | Result |
|---|---|
| A Rust-ABI function panics, called by `ccall` | The panic message prints, then the process exits `0xC00000FF` (STATUS_BAD_FUNCTION_TABLE): unwinding fails at the first Julia frame. |
| An `extern "C-unwind"` function panics | The same, `0xC00000FF`. |
| The same inside a Julia `try` | The same. |
| An `extern "C"` function panics | Rust aborts: "panic in a function that cannot unwind". |
| A C++ `catch (...)` around the panic (a clang++ DLL shaped like `jlcs_guard_*`) | The catch runs (`cpp_guard: caught`). At the end of the catch block: "fatal runtime error: Rust panics must be rethrown, aborting". The C++ handler sees the panic although `libc++.dll` does not import the `libunwind.dll` the Rust DLL uses; both unwinders presumably run on Windows SEH (inferred). Rust aborts when foreign code destroys its exception. |
| Generated `__rb_try_must_positive` (`catch_unwind` around the call) | Two panics caught in a row, with the message recovered (`"not positive: -1"`), then a normal call returned 9. The process survives. |
| Generated `__rb_catch(thunk, env)` around a clang-compiled C frame that calls the Rust function (a stand-in for an AOT thunk) | Panics at -1 and -2 caught, 6 returned. The process survives. |

So neither existing mechanism works. `C-unwind` delivers the panic to Julia,
which cannot take it. Tier 2's C++ EH may catch a Rust panic but may not end
it.

The last row is the design: Julia → `__rb_catch` (Rust, generated once,
`catch_unwind`) → JLCS thunk → Rust function. It is the same Windows
structure the C++ path already has, where `jlcs_guard_*` is the catching
frame outside the thunk. Here the catching frame is written in Rust, because
only Rust may end a Rust panic. One trampoline serves every thunk, and no
Rust source is generated per function.

**Routing.** rustc stamps `nounwind` where it can prove a function cannot
unwind. At opt-level 3 it did so for `slice_sum` and `drops`, but not for
`must_positive`, `dyn_area` or `make_area`. At opt-level 0 it did so for no
crate function at all. A function whose define has `nounwind` can be called
without the trampoline, as `_nounwind_definitions` already decides for C++.
`-C panic=abort` would turn every panic into a process abort, so RepliBuild
builds with the default `panic=unwind`.

**Not measured:** a JIT'd thunk frame in the middle (the C stand-in has an
AOT thunk's shape). JLCS registers JIT `.pdata` with `RtlAddFunctionTable`,
and C++ exceptions already unwind through JLCS thunks on Windows. Stage 3 must
measure the Rust case.

### 6.4 Trait objects

`Box<dyn Area>` and `&dyn Area` cross as `{ ptr, ptr }` and `(ptr, ptr)`
(data, vtable). A `dyn` value made by one function was passed to another
correctly. To call a trait method on a `dyn` from Julia, there are two ways:

- **A generated forwarder**, `fn __rb_area(a: &dyn Area) -> f64 { a.area() }`,
  where rustc does the dispatch.
- **The slot index.** DWARF names slots only by position (`__method3`), so the
  slot-to-method map would come from reading a vtable's relocated entries and
  matching them to the addresses of the exported impl methods.

Forwarders are simpler, and are declared the way instantiations are.

### 6.5 Proposed TOML

```toml
[project]
name = "rbprobe"

[rust]
manifest = "Cargo.toml"     # the crate to wrap; cargo resolves its dependencies
package = "rbprobe"
opt_level = 0               # 0: every non-generic pub fn keeps a symbol (§4.3)
features = []
catch_panics = true         # every call without `nounwind` goes through __rb_catch

[[rust.instantiate]]        # rustc type-checks `sig` when it builds the generated crate
path = "rbprobe::largest::<i32>"
sig = "fn(&[i32]) -> i32"

[[rust.instantiate]]
path = "rbprobe::Pair::<f64>::sum"
sig = "fn(&rbprobe::Pair<f64>) -> f64"

[rust.paths]                # a public path for a type DWARF names where it is defined
"rbprobe::detail::Holder" = "rbprobe::Holder"
```

Each new key goes into `docs/src/config.md` and `Discovery.PRESERVED_TOML_KEYS`,
and is consumed or accounted for in `test_config_surface.jl`.

---

## 7. Staging

### Stage 1: the `extern "C"` surface through the C path

- **Build:** cargo, `crate-type = cdylib`, `-C debuginfo=2`, in RepliBuild's
  own target directory.
- **Surface:** the PE export directory (5 of 5 here).
- **Types:** DWARF through the existing parser, which reads `#[repr(C)]`
  records exactly (`CPoint`), plus a table of Rust base names for GeneratorC,
  since DWARF spells `f64`, `i32`, `usize`.
- **Calls:** Tier 3, unchanged.
- **Panics:** a panic in an `extern "C"` function aborts inside Rust
  (measured). An `extern "C-unwind"` function must be refused, because its
  panic kills the process.

What it proves: the cargo driver, artifact discovery, the toolchain identity
and project hash, and that the DWARF path holds for Rust. It has the deleted
generator's scope, done through the existing C path. For a crate whose author
wrote no C API it adds nothing. That is why it comes first, and also why it is
not the point.

### Stage 2: Rust-ABI calls through Tier 2, from define lines

- **Build:** `crate-type = dylib`, with the wrapped crate at opt-level 0.
  Cargo's per-package profiles can keep its dependencies optimized (not
  measured).
- **Surface:** exports whose v0 path root is the crate.
- **Signatures:** a `_rust_abi_definitions` reader for the define lines,
  joined to the DWARF parameters by the 0/1/2 rule, with refusal on any
  mismatch (§4.2).
- **Types:** the Rust DWARF pass (§3.5). Enums with data become byte blobs
  with a discriminant reader; keys are scoped; pointer kinds are kept.
- **Calls:** the JLCS call form that keeps the define line's types (§4.2). A
  function whose IR types are all scalars and pointers may stay on `ccall`.
- **Scope:** borrowed and plain-data values only. A function that moves an
  owned type (`Box`, `String`, `Vec`, anything with drop glue or a `Drop`
  impl) in either direction waits for Stage 3, because Stage 2 could not free
  it.

What it proves: the claim the whole design rests on, that an unmodified
crate's `pub fn`s are callable with rustc's own lowering. §4.2 already shows
it by hand for 12 calls. **This stage is what makes the front end more than
the deleted C-ABI wrapper.**

### Stage 3: the generated crate (generics, ownership, panics)

The generated sibling crate becomes the root of the artifact (a dylib), with
the wrapped crate as an rlib dependency. It holds:

- the declared instantiations;
- one `drop_in_place` function per owned type;
- `__rb_catch`;
- forwarders for `dyn` methods;
- `#[inline(never)]` forwarders when `opt_level > 0`.

On the Julia side: owning wrappers with finalizers, a move spends its
wrapper, and a panic comes back as a Julia exception carrying the panic
message.

What it proves: that the crate's whole API is usable, not only its
monomorphic, borrow-only subset, and that the process survives a panic.

### Each stage's test

- **Stage 1:** the probe crate's `cpoint_*` functions agree with hand-written
  `ccall`s (the role the deleted `verify.jl` had).
- **Stage 2:** the §4.2 call probe as a devtest, plus a negative check of the
  join's refusal.
- **Stage 3:** the shim probe, the catch probe, and a drop counter (`DROPS`)
  for every owned type, run in a child process (`run_isolated`), since the
  failure mode is a process abort.

---

## 8. Rules this would add

These are candidates for CLAUDE.md once the code exists.

- rustc's IR is read as text and never loaded into any LLVM.
- A Rust symbol is read from the build, never written down: the crate
  disambiguator changes with the build configuration.
- The Rust surface is filtered on the v0 path root, not on the crate's name
  appearing in a symbol.
- A join between DWARF and a define line that does not account for every IR
  parameter is a refusal.
- A Rust panic ends in a Rust `catch_unwind` frame. It never reaches a Julia
  frame or a C++ `catch`.
- Rust memory is freed by Rust drop glue only.
- A data enum's layout comes from its `DW_TAG_variant_part`, never from its
  variants' members.

---

## 9. Not measured

- **Linux.** This host has no WSL. Still to measure there:
  - rustup's rustc and its own LLVM;
  - the Rust-ABI shapes on SysV (the small-aggregate rules in §4.1 come from
    rustc's Rust-ABI adjustment and should hold; the define lines will say);
  - ELF exports through `nm -D`;
  - readelf's dump of the same DWARF.
- **rustup's toolchain on Windows** (`x86_64-pc-windows-gnu`, with its own LLVM
  and MinGW runtime).
- **A JIT'd thunk frame** between `__rb_catch` and the panicking function.
- **Larger builds and processes:**
  - crates with dependencies, build scripts, features or workspaces;
  - `-C prefer-dynamic` (std as a DLL);
  - two wrapped Rust crates in one process. Each dylib carries its own std, so
    that would mean two allocators and two panic runtimes (inferred).
- **Other language shapes:** DWARF 5 (`-C dwarf-version`), unions,
  `#[repr(transparent)]`, `#[repr(u8)]` enums with data, `impl Trait`
  returns, closures, `async`.
- **The cost of a thunk** against a `ccall`.

---

## Appendix A. The probe crates

### A.1 `rbprobe`

`Cargo.toml`: package `rbprobe`, edition 2024, and `[profile.dev] debug = 2,
codegen-units = 1, incremental = false`.

```rust
use std::sync::atomic::{AtomicU64, Ordering};

pub struct Particle { pub tag: u8, pub mass: f64, pub id: u32, pub flag: u8, pub pos: [f32; 3] }
impl Particle {
    pub fn new(id: u32, mass: f64) -> Particle { Particle { tag: 7, mass, id, flag: 1, pos: [1.0, 2.0, 3.0] } }
    pub fn kinetic(&self, v: f64) -> f64 { 0.5 * self.mass * v * v }
    pub fn bump(&mut self) { self.id += 1; }
}
pub fn particle_mass(p: &Particle) -> f64 { p.mass }
pub fn particle_by_value(p: Particle) -> Particle { Particle { id: p.id + 100, ..p } }

pub struct Two16 { pub a: u16, pub b: u16 }
pub struct Three32 { pub a: u32, pub b: u32, pub c: u32 }
pub struct F2 { pub x: f64, pub y: f64 }
pub fn two16_swap(t: Two16) -> Two16 { Two16 { a: t.b, b: t.a } }
pub fn three32_sum(t: Three32) -> u32 { t.a + t.b + t.c }
pub fn three32_make(a: u32) -> Three32 { Three32 { a, b: a + 1, c: a + 2 } }
pub fn f2_make(x: f64, y: f64) -> F2 { F2 { x, y } }
pub fn f2_dot(a: F2, b: F2) -> f64 { a.x * b.x + a.y * b.y }
pub fn tuple_ret(a: i32) -> (i32, f64) { (a * 2, a as f64 / 2.0) }
pub fn wide(x: u128) -> u128 { x.wrapping_mul(3) }
pub fn char_code(c: char) -> u32 { c as u32 }

pub enum Level { Low, Mid, High }
pub fn level_next(l: Level) -> Level {
    match l { Level::Low => Level::Mid, Level::Mid => Level::High, Level::High => Level::Low }
}
pub enum Shape { Circle { r: f64 }, Rect { w: f64, h: f64 }, Empty }
pub fn make_shape(k: u32) -> Shape {
    match k { 0 => Shape::Circle { r: 1.5 }, 1 => Shape::Rect { w: 2.0, h: 3.0 }, _ => Shape::Empty }
}
pub fn shape_area_ref(s: &Shape) -> f64 {
    match s {
        Shape::Circle { r } => std::f64::consts::PI * r * r,
        Shape::Rect { w, h } => w * h,
        Shape::Empty => 0.0,
    }
}
pub fn shape_area_val(s: Shape) -> f64 { shape_area_ref(&s) }
pub enum Slot { Empty, Full(Box<Particle>) }
pub fn slot_id(s: &Slot) -> u32 { match s { Slot::Empty => 0, Slot::Full(p) => p.id } }
pub fn slot_make(id: u32) -> Slot {
    if id == 0 { Slot::Empty } else { Slot::Full(Box::new(Particle::new(id, 1.0))) }
}
pub enum Mode { On(bool), Off, Auto }
pub fn mode_code(m: Mode) -> i32 {
    match m { Mode::On(true) => 11, Mode::On(false) => 10, Mode::Off => 0, Mode::Auto => -1 }
}
pub fn checked_div(a: i32, b: i32) -> Option<i32> { if b == 0 { None } else { Some(a / b) } }
pub fn opt_ref_id(p: Option<&Particle>) -> u32 { p.map(|p| p.id).unwrap_or(0) }
pub fn parse_num(s: &str) -> Result<i64, String> { s.trim().parse::<i64>().map_err(|e| e.to_string()) }

pub fn str_len(s: &str) -> usize { s.len() }
pub fn make_greeting(name: &str) -> String { format!("hello {name}") }
pub fn string_len_owned(s: String) -> usize { s.len() }
pub fn sum_vec(v: Vec<i64>) -> i64 { v.iter().sum() }
pub fn make_vec(n: usize) -> Vec<i64> { (0..n as i64).collect() }
pub fn slice_sum(v: &[f64]) -> f64 { v.iter().sum() }
pub fn boxed_particle(id: u32) -> Box<Particle> { Box::new(Particle::new(id, 2.0)) }
pub fn unbox_id(b: Box<Particle>) -> u32 { b.id }

pub struct Holder { pub name: String, pub data: Vec<u8> }
pub static DROPS: AtomicU64 = AtomicU64::new(0);
impl Drop for Holder { fn drop(&mut self) { DROPS.fetch_add(1, Ordering::SeqCst); } }
pub fn holder_new(name: &str, n: usize) -> Holder { Holder { name: name.to_string(), data: vec![0u8; n] } }
pub fn holder_len(h: &Holder) -> usize { h.name.len() + h.data.len() }
pub fn drops() -> u64 { DROPS.load(Ordering::SeqCst) }

pub fn largest<T: PartialOrd + Copy>(xs: &[T]) -> T {
    let mut m = xs[0];
    for &x in xs { if x > m { m = x; } }
    m
}
pub struct Pair<T> { pub a: T, pub b: T }
impl<T: std::ops::Add<Output = T> + Copy> Pair<T> { pub fn sum(&self) -> T { self.a + self.b } }
pub fn largest_f64(xs: &[f64]) -> f64 { largest(xs) }
pub fn pair_i32_sum(p: &Pair<i32>) -> i32 { p.sum() }

pub trait Area { fn area(&self) -> f64; fn label(&self) -> String; }
impl Area for Shape { fn area(&self) -> f64 { shape_area_ref(self) } fn label(&self) -> String { "shape".to_string() } }
impl Area for Particle { fn area(&self) -> f64 { 0.0 } fn label(&self) -> String { format!("particle {}", self.id) } }
pub fn dyn_area(a: &dyn Area) -> f64 { a.area() }
pub fn make_area(k: u32) -> Box<dyn Area> {
    if k == 0 { Box::new(make_shape(1)) } else { Box::new(Particle::new(k, 3.0)) }
}
pub fn total_area(items: &[Box<dyn Area>]) -> f64 { items.iter().map(|a| a.area()).sum() }

pub fn must_positive(x: i32) -> i32 { if x <= 0 { panic!("not positive: {x}"); } x }
pub fn index_of(v: &[i32], i: usize) -> i32 { v[i] }

#[repr(C)]
pub struct CPoint { pub x: f64, pub y: f64 }
#[unsafe(no_mangle)]
pub extern "C" fn cpoint_norm(p: CPoint) -> f64 { (p.x * p.x + p.y * p.y).sqrt() }
#[unsafe(no_mangle)]
pub extern "C" fn cpoint_scale(p: *const CPoint, k: f64) -> CPoint {
    let p = unsafe { &*p };
    CPoint { x: p.x * k, y: p.y * k }
}
#[unsafe(no_mangle)]
pub extern "C" fn c_panics(x: i32) -> i32 { must_positive(x) }
#[unsafe(no_mangle)]
pub extern "C-unwind" fn c_unwind_panics(x: i32) -> i32 { must_positive(x) }
#[unsafe(no_mangle)]
pub extern "C" fn c_drops() -> u64 { drops() }
```

### A.2 `small` (the small-aggregate rules)

Built with `rustc --edition 2024 --crate-type dylib -C debuginfo=2 -C
codegen-units=1 --emit=llvm-ir,link`.

```rust
pub struct B3 { pub a: u8, pub b: u8, pub c: u8 }
pub struct I3 { pub a: u16, pub b: u16, pub c: u16 }
pub struct L2 { pub a: u64, pub b: u32 }
pub struct E1 { pub a: f32, pub b: f32, pub c: f32 }
pub struct Z;
pub fn b3(x: B3) -> B3 { x }
pub fn i3(x: I3) -> I3 { x }
pub fn l2(x: L2) -> L2 { x }
pub fn e1(x: E1) -> E1 { x }
pub fn z(_z: Z, a: i32) -> Z { let _ = a; Z }
pub fn flag(b: bool) -> bool { !b }
pub fn opt_box(b: Option<Box<u32>>) -> Option<Box<u32>> { b }
```

---

## Appendix B. The generated-crate prototype, `rbprobe_rb`

`Cargo.toml`: `crate-type = ["dylib"]`, `rbprobe = { path = "../rbprobe" }`,
and the same dev profile. Built with `RUSTFLAGS="--emit=llvm-ir,link" cargo
build`. Every item is a plain Rust-ABI function; nothing is `extern "C"`.

```rust
pub fn __rb_largest_i32(xs: &[i32]) -> i32 { rbprobe::largest::<i32>(xs) }
pub fn __rb_pair_f64_sum(p: &rbprobe::Pair<f64>) -> f64 { p.sum() }

pub unsafe fn __rb_drop_holder(p: *mut rbprobe::Holder) { unsafe { core::ptr::drop_in_place(p) } }
pub unsafe fn __rb_drop_box_dyn_area(p: *mut Box<dyn rbprobe::Area>) { unsafe { core::ptr::drop_in_place(p) } }

use std::cell::RefCell;
thread_local! { static LAST_PANIC: RefCell<String> = RefCell::new(String::new()); }
fn record(e: Box<dyn std::any::Any + Send>) {
    let msg = if let Some(s) = e.downcast_ref::<String>() { s.clone() }
              else if let Some(s) = e.downcast_ref::<&str>() { s.to_string() }
              else { "panic".to_string() };
    LAST_PANIC.with(|m| *m.borrow_mut() = msg);
}
pub fn __rb_try_must_positive(x: i32, out: &mut i32) -> bool {
    match std::panic::catch_unwind(|| rbprobe::must_positive(x)) {
        Ok(v) => { *out = v; true }
        Err(e) => { record(e); false }
    }
}
pub fn __rb_last_panic_len() -> usize { LAST_PANIC.with(|m| m.borrow().len()) }
pub fn __rb_last_panic_copy(buf: &mut [u8]) -> usize {
    LAST_PANIC.with(|m| { let b = m.borrow(); let n = b.len().min(buf.len());
                          buf[..n].copy_from_slice(&b.as_bytes()[..n]); n })
}

// One generic catching frame: Julia -> __rb_catch -> thunk -> Rust target.
pub fn __rb_catch(thunk: extern "C-unwind" fn(*mut u8), env: *mut u8) -> bool {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| thunk(env))) {
        Ok(()) => true,
        Err(e) => { record(e); false }
    }
}
```

The thunk stand-in for the last probe in §6.3 is a C file compiled with
`clang -O1 -shared`:

```c
typedef int (*target_t)(int);
struct env { target_t f; int x; int out; };
__declspec(dllexport) void thunk_like(struct env *e) { e->out = e->f(e->x); }
```

The C++ guard for the `catch (...)` probe is `extern "C" int cpp_guard(int
(*f)(int), int x) { try { return f(x); } catch (...) { return -999; } }`,
compiled with `clang++ -shared`.

---
---

# Part II. Walking the build

Measured 2026-11-01 on the same host. Two additions to it: rustup's
`stable-x86_64-pc-windows-gnu` toolchain (rustc 1.99.1, the same commit as
MSYS2's), and Julia 1.12.7 beside 1.13.3, which are the two Julias in CI.

Part I asked what a crate gives RepliBuild. Part II walks RepliBuild's
pipeline one stage at a time and asks what each stage does with a crate. This
first pass covers the build (who compiles, who links, which LLVM reads what)
and the call a thunk makes. Later steps become sections as the walk reaches
them (§15).

The probe crate is `rbwalk` (Appendix C.1): ten Rust-ABI functions built as a
`dylib`. From here on, the Hub package `hello_rust` is the walk's subject
(§14).

## 10. Answers first

1. **Rust is C for data and C++ for calls, so it gets a third generator.**
   - Its records, enums and pointers sit where DWARF says, like C's. There are
     no classes, no bases and no hidden `this`; `self` is an ordinary first
     parameter.
   - Its calls are not C's. Names are v0, aggregates cross by rustc's own ABI,
     panics unwind, values have destructors, generics exist only where they
     were instantiated, and `dyn` dispatches through a vtable. That is the C++
     side of RepliBuild (Tier 2, EH, `Managed`, declared templates) with a
     different mechanism at every point.
   - Neither generator's heuristics hold. GeneratorC's type tables are C's
     (`i32` came out `Any`, §14.2), and GeneratorCpp reads Itanium.
   - The toolchain is the C++ bucket's, the system LLVM. Never Julia's.
2. **rustc compiles and links; RepliBuild directs it.** clang gives RepliBuild
   one IR file per translation unit and leaves the link to RepliBuild. rustc's
   unit is the crate, and its link reads files rustc writes during the link:
   the export list, the allocator shim, the metadata object, and 20 std rlibs
   (§12.2). RepliBuild sets the crate type, debug info, opt-level, IR emission
   and link arguments. It reads back what it reads from clang's builds: the
   DWARF, the export table, and the define lines as text.
3. **Julia's LLVM never reads Rust IR, so Tier 1 and the C bucket are out.**
   Julia 1.12.7's LLVM 18.1.7 rejects rustc 1.99's IR at its first
   `#dbg_declare` record, debug build included (§12.5). Julia 1.13.3's LLVM
   20.1.8 parsed this probe's IR, but rejects `dead_on_return` (Part I §5),
   which rustc writes on owned by-value parameters. An `llvmcall` slice of a
   Rust function would need that parse.
4. **Whether rustc has its own LLVM depends on where it came from, and the
   call does not care.** MSYS2's `rustc_driver` imports the system
   `libLLVM-23.dll`, the DLL libJLCS imports. rustup's imports none: LLVM
   23.1.1 is inside it. A thunk lowered on the system LLVM 23.1.3 called both
   builds' functions correctly, 12 of 12 each (§13). Only a define line's text
   and a symbol name pass from rustc's LLVM to the thunk's. Different majors
   were not tested.
5. **No Rust is lowered into MLIR. A call into Rust is, and MLIR expresses
   it.** A thunk is MLIR that calls the function; the function stays rustc's
   machine code. A thunk that calls with `llvm.call` and exactly the define
   line's types and attributes, lowered and JIT'd by libJLCS, was right for
   all 12 probes: first-class struct returns, `i128`, `i24`, `zeroext i1`,
   `sret`. The same thunks through `jlcs.ffe_call` got exactly the four
   struct returns wrong, because its lowering classifies every `!llvm.struct`
   as a C record. The dialect change is that one call form (§13.3).

---

## 11. Where Rust sits in the architecture

### 11.1 Stage by stage

| Stage | C | C++ | Rust |
|---|---|---|---|
| Sources | `DependencyResolver` (git, local) | the same | the same for the crate's repository; cargo resolves crates.io from `Cargo.lock` |
| Discovery | walks files and the include graph | the same | `cargo metadata`: packages, targets, crate types, features. No file walk (step 2) |
| Compile | JLL clang, one IR file per TU | system clang, one per TU | `cargo rustc --lib -- <flags>`: one crate, one IR file per codegen unit |
| Caches | per-file IR `.key`, project hash | the same | cargo's fingerprints for the crate; the project hash adds the rustc identity (§12.1) |
| Link, opt | in-process on Julia's libLLVM, codegen by clang | llvm-link, opt, clang | rustc, with link arguments RepliBuild sets (§12.2) |
| Static promotion, `__rb_` aliases | Tier 1 only | — | none: no Tier 1 (answer 3) |
| DWARF | GNU binutils → `parse_dwarf_dump` | the same | the same dumper → a Rust pass selected by `DW_AT_language 28` (Part I §3.5) |
| Surface | `nm -g`, the PE export directory | the same | the same, filtered on the v0 path root (§14.1) |
| IR facts | `_nounwind_definitions`, `_byval_definitions` | the same | `_rust_abi_definitions`: each define line's types and attributes (§13) |
| `verify_wrap_surface` | R1, R2 | the same | the same |
| Generator | GeneratorC | GeneratorCpp | GeneratorRust, sharing `Wrapper/Utils.jl` |
| Calls | Tier 3 | Tier 2 or 3 | a thunk with the define line's call; Tier 3 where `ccall` lowers every IR type as LLVM does (§13.2) |
| Unwinding | — | `try_call`, `jlcs_guard_*` | `__rb_catch` (Part I §6.3) |
| Ownership | — | `Managed<X>`, by D0 or the library's deleter | `Managed<X>`, by a generated drop function (Part I §6.2) |

### 11.2 C for data, C++ for calls

| | C | C++ | Rust | What RepliBuild does |
|---|---|---|---|---|
| Record layout | DWARF offsets | the same, with bases and a vptr | DWARF offsets of the reordered fields | the layout proof applies unchanged |
| Sum types | `union` | `union` | data enums: a `variant_part`, a discriminant, niches | a new layout fact (Part I §3.5) |
| Pointers | `T*` | `T*`, `T&` | `&T`, `&mut T`, `Box<T>`, raw, fat | pointer kinds kept; a fat pointer is a two-field record |
| Methods | — | hidden `this`, receiver gates | `self` an ordinary first parameter, declared inside the type's DIE | no receiver gates; the owner from DWARF nesting |
| Names | C identifiers | Itanium | v0 | the Itanium code never sees them |
| Aggregates by value | C ABI | C ABI | rustc's ABI, read from the define line | the call keeps the define line |
| Unwinding | — | C++ exceptions | panics, which only Rust may end | a Rust catching frame |
| Destruction | — | D0, D1, D2 | drop glue | a generated drop function |
| Generics | — | templates, declared | generics, declared | a generated sibling crate |
| Dynamic dispatch | — | vptr in the object | vtable in a fat pointer | generated forwarders |

Data is C's column. Every row about calls is C++'s, with a different
mechanism. A branch inside either generator would bring the other's
heuristics with it: GeneratorC's C type names, GeneratorCpp's Itanium `class`
and receiver gates. So Rust gets `Wrapper/Rust/`, a third generator beside the
two, and its shared derivations go through `Wrapper/Utils.jl` as CLAUDE.md
already requires of the pair. Two of those derivations mean something
different for Rust:

- A `&str` is a pointer and a length, not a C string, so the Cstring policy
  does not apply to it.
- A function's Julia name is the last segment of its v0 path, and the module
  path scopes it.

---

## 12. Step 1: the build

### 12.1 Two toolchains

| | MSYS2 `mingw-w64-clang-x86_64-rust` | rustup `stable-x86_64-pc-windows-gnu` |
|---|---|---|
| rustc | 1.99.1 (58cf8f9c3 2026-10-13) | the same commit |
| Host | `x86_64-pc-windows-gnullvm` | `x86_64-pc-windows-gnu` |
| LLVM | the system `libLLVM-23.dll`, imported by `rustc_driver` (`-vV`: 23.1.3) | inside `rustc_driver`, which imports no LLVM DLL (`-vV`: 23.1.1) |
| Linker | `x86_64-w64-mingw32-clang`, CLANG64's clang | its own `x86_64-w64-mingw32-gcc` |
| The dylib's C runtime | UCRT (`api-ms-win-crt-*`) | `msvcrt.dll` |
| The dylib's unwinder | `libunwind.dll` | `libgcc_s_seh-1.dll` |
| System `llvm-as` 23.1.3 reads its IR | yes | yes |
| Thunks with the define line's call (§13) | 12 of 12 | 12 of 12 |

- **MSYS2's rustc is the reference.** It shares one LLVM with libJLCS, its
  DLLs use the UCRT like RepliBuild's, and the same clang links them.
- **rustup's works for calls.** Its DLL uses `msvcrt.dll`, which is Julia's
  runtime rather than RepliBuild's, so "two C runtimes in one process" applies
  to it from the other side. It also needs `libgcc_s_seh-1.dll` at load. Julia
  ships one; which copy this process loaded was not checked.
- **rustup's `windows-msvc` host writes PDB, not DWARF** (read, not measured).
  RepliBuild reads only DWARF.
- **The toolchain identity** in the project hash is `rustc -vV` whole (Part I
  §5). Its `host` and `LLVM version` lines already tell these two apart.

### 12.2 Who links

rustc's link line for `rbwalk`, from `--print link-args` (MSYS2, temporary
paths shortened; each object's contents from `-C save-temps` and `nm`):

```
x86_64-w64-mingw32-clang  <tmp>/list.def  -nolibc --unwindlib=none -m64
  <tmp>/symbols.o                         defines nothing
  rbwalk.rbwalk.<h>-cgu.0.rcgu.o          the crate
  <tmp>/rmeta.o                           rust_metadata_rbwalk_<h>
  rbwalk.<h>.rcgu.o                       __rustc::__rust_alloc, __rust_dealloc, __rust_realloc,
                                          __rust_alloc_zeroed, __rust_no_alloc_shim_is_unstable_v2
  -Wl,-Bstatic   20 std rlibs (libstd, libcore, liballoc, libpanic_unwind, …)
  -Wl,-Bdynamic  -lkernel32 -lntdll -luserenv -lws2_32 -ldbghelp -lunwind
                 -lmingw32 -lmingwex -lmsvcrt -luser32
  -Wl,--nxcompat -o rbwalk.dll -shared librbwalk.dll.a
```

rustc writes the export list, the metadata object and the allocator shim for
this link and deletes them after it. A C++ library is just its objects and its
link flags, but a Rust library is not: RepliBuild could link it only by
re-implementing rustc's linker driver. So RepliBuild sets the link's arguments
instead:

- `-C link-arg=` reaches the linker. The one in §12.3 changed the output.
- `-C linker=` names the linker. On MSYS2 that is already the system clang.
- On ELF, `_self_binding_link_flags` goes in the same way
  (`-C link-arg=-Wl,-Bsymbolic`). A static-std dylib exports std (§12.4), so
  two wrapped crates would export the same std names. That is the bug class
  the rule was written for (inferred; Linux not measured).

### 12.3 Reproducible links

| Build | Two clean builds | PE time stamp |
|---|---|---|
| MSYS2, default | differ: `04dadd0d…`, `efbd0825…` | the clock |
| rustup, default | differ: `a41b21f2…`, `27f0a894…` | the clock |
| MSYS2, `-C link-arg=-Wl,--no-insert-timestamp` | identical: `93aea7ab…` | 0 |

Both linkers write the clock into the PE header. `_reproducible_link_flags`
therefore needs a Rust spelling: without it, `LIBRARY_SHA` moves on every
build. rustup's GNU ld was not measured with the flag.

### 12.4 std: static or shared

| | Default | `-C prefer-dynamic` |
|---|---|---|
| std | linked into the dylib | imports `std-33b59cf903eba3b0.dll` (MSYS2 ships it in `clang64/bin`) |
| Exports | 1,792, of which 10 are rooted in `rbwalk` | 11 |
| Size | 1,640,960 bytes | 27,648 bytes |

- **A shared std** gives one allocator, one panic runtime and one set of std
  statics for any number of crates in the process, and an export table that
  is the crate's own. But the DLL's name carries the toolchain's hash, so a
  vendored build runs only beside that exact std. That DLL must also be found
  at load: PE has no RUNPATH, and `_link_dir_preload_snippet` is the existing
  answer.
- **A static std** is self-contained, but every wrapped crate carries its own
  std, which means two allocators in one process (Part I §9).

This is decision 2 in §16.

### 12.5 Which LLVM reads rustc's IR

| Reader | MSYS2, opt-level 0 | MSYS2, opt-level 3 | rustup, opt-level 0 |
|---|---|---|---|
| System `llvm-as` 23.1.3 | parses | parses | parses |
| Julia 1.13.3, LLVM 20.1.8 | parses | parses | parses |
| Julia 1.12.7, LLVM 18.1.7 | rejects `#dbg_declare` | not run | rejects `#dbg_declare` |

- **LLVM 18** stops at the first debug record (`#dbg_declare`, a format LLVM 19
  introduced), so no debug build reads.
- **LLVM 20** reads this probe. It rejects Part I's, at the `dead_on_return`
  rustc writes on owned by-value parameters.
- **libJLCS** imports the same `libLLVM-23.dll` as MSYS2's rustc, so on this
  host it could parse rustc's IR in-process. Nothing here needs that.

Part I §8's rule stands: rustc's IR is read as text. rustc 1.99's define lines
carry `!guid !N` after `!dbg`, and the reader must accept it.

### 12.6 The flags RepliBuild sets

| Flag | Why |
|---|---|
| `--crate-type dylib` | every non-generic `pub fn` exported; a `cdylib` exports only `extern "C"` (Part I §4.3) |
| `-C debuginfo=2` | every type and parameter in DWARF |
| `-C opt-level=0` on the wrapped crate | at 3, small `pub fn`s lose their symbol (Part I §4.3) |
| `--emit=llvm-ir,link` | the define lines, one `.ll` per codegen unit |
| `-C link-arg=-Wl,--no-insert-timestamp` (PE) | §12.3 |
| `-C link-arg=-Wl,-Bsymbolic` (ELF) | §12.2 |
| `-C panic=unwind` | the default; `abort` turns every panic into a process exit (Part I §6.3) |
| `-C prefer-dynamic` | §12.4, undecided |

`cargo rustc --lib -- <flags>` puts the flags on the root crate only, and its
dependencies build under their profile. That command and `--print link-args`
were measured. `cargo metadata` and `--message-format=json`, which say where
the artifacts are, belong to step 2.

---

## 13. Step 1, continued: the call

### 13.1 The probe

A 40-line transcriber (Appendix C.2) reads each crate function's define line
from the build and writes one MLIR thunk per function, `func.func
@t_<fn>(%args_ptr, %ret_ptr)`:

- one argument slot per IR parameter, holding a pointer to its value (the
  product's slot convention);
- the result stored through `%ret_ptr`.

It writes two modules:

- **The define line's call.** `llvm.call`, with the callee declared by
  `llvm.func` carrying the define line's `zeroext`, `signext`, `sret` and
  `align`.
- **Today's call.** `jlcs.ffe_call`, with the callee declared by `func.func`.

`MLIRNative.lower_to_llvm` lowered each module, `create_jit(...;
shared_libs=[dll])` JIT'd it on libJLCS's LLJIT, and Julia called each thunk
by address.

| Call | Define line | Define line's call, MSYS2 | The same, rustup | `jlcs.ffe_call` |
|---|---|---|---|---|
| `hello_message()` | `{ ptr, i64 } ()` | `"Hello, World!"` | right | **wrong**: a garbage length (`OutOfMemoryError`) |
| `str_len("héllo")` | `i64 (ptr, i64)` | 6 | right | right |
| `f2_make(1.5, 2.5)` | `{ double, double } (double, double)` | (1.5, 2.5) | right | **wrong**: (1.04e-311, 1.04e-311) |
| `f2_dot((1, 2), (3, 4))` | `double (double, double, double, double)` | 11.0 | right | right |
| `two16_swap(1, 2)` | `{ i16, i16 } (i16, i16)` | (2, 1) | right | **wrong**: (2, -32628) |
| `b3_rot((1, 2, 3))` | `i24 (i24)` | (2, 3, 1) | right | right |
| `wide(2^100 + 7)` | `i128 (i128)` | × 3, right | right | right |
| `flag(true)`, `flag(false)` | `zeroext i1 (i1 zeroext)` | false, true | right | right, without `zeroext` |
| `checked_div(7, 2)` | `{ i32, i32 } (i32, i32)` | (1, 3) | right | **wrong**: (1, 0) |
| `checked_div(1, 0)` | the same | tag 0 | right | right (the tag only) |
| `particle_by_value(p)` | `void (ptr sret([32 x i8]) align 8, ptr align 8)` | id 141, mass 2.0 | right | right |

The lowered calls (names shortened):

```
define line's call                                 jlcs.ffe_call
call { double, double } @f2_make(double, double)   call void @f2_make(ptr, double, double)
call { i16, i16 } @two16_swap(i16, i16)            call i32 @two16_swap(i16, i16)
call { i32, i32 } @checked_div(i32, i32)           call i64 @checked_div(i32, i32)
call { ptr, i64 } @hello_message()                 call void @hello_message(ptr)
declare zeroext i1 @flag(i1 zeroext)               declare i1 @flag(i1)
```

### 13.2 What it settles

- **MLIR's LLVM dialect needs nothing for Rust.** Struct literals, integers of
  any width, `llvm.zeroext`, `llvm.sret = !llvm.array<N x i8>` and
  `llvm.align` on the declaration lowered to the define line's own call. What
  assumes C is JLCS's call lowering: `buildCallShape` hands every
  `!llvm.struct` operand and result to `classifyStruct` for the target. On
  Win64 that makes a 16-byte return an `sret`, and a 4- or 8-byte one an
  integer.
- **`flag` through `jlcs.ffe_call` is not evidence.** The declaration lost
  `zeroext`, and the callee assumes the bits above the `i1` are zero. They
  happened to be.
- **Two LLVMs agreed.** rustc's own 23.1.1 (rustup) and the system's 23.1.3
  (libJLCS) lowered the same signatures the same way. Different majors are
  still untested, so Part I §5's risk stands.
- **Results go through a slot.** The probe's thunks return nothing and store
  their result; the product's thunks are not shaped that way.
  - A product thunk's scalar return on Windows goes through a `jlcs_guard_*`
    of one fixed width (`JITManager._invoke_call`). There is none for `i128`,
    `i24` or `i1`.
  - A product thunk's struct return goes through the ciface's `sret` path,
    which is a C crossing of its own.

  A `void t(void** args, void* ret)` thunk has neither problem. It is also
  the shape `__rb_catch` calls (Part I §6.3: `thunk(env)`), so one thunk can
  be called directly or inside the catching frame.
- **Tier 3 is the subset where `ccall` and LLVM agree.** That is a define line
  whose types are all `i8`, `i16`, `i32`, `i64`, `float`, `double` or `ptr`,
  with no first-class struct and no `zeroext` or `signext`. `str_len` and
  `f2_dot` qualify, and so does `particle_by_value`: Part I §4.2 called it
  through `ccall` with an `sret` buffer. `i128` does not (Part I §4.2).

### 13.3 The dialect change

The dialect needs one call form whose lowering is the identity: operands and
result as given, the declaration's parameter and result attributes as the
define line has them, and no `CallShape`. Two ways to have it:

- **An attribute on `ffe_call` and `try_call`** (`abi = "rust"`), for which
  `buildCallShape` returns the identity shape. The two ops keep one
  derivation, as now.
- **A separate op**, which leaves the C path's lowering untouched.

The generator would state the attributes from the define line, the way it
states the SysV class today (`sysv_args`, `sysv_ret`). `try_call` is no use
against a panic: C++ EH catches one and Rust then aborts (Part I §6.3). So a
Rust thunk makes the plain call, and `__rb_catch` sits outside it.

---

## 14. hello_rust

### 14.1 The package

The Hub package is plain Rust: three `pub fn`s in a `dylib`, no `extern "C"`.
Its `replibuild.toml` holds the `[rust]` table Part I §6.5 proposes, and says
that nothing consumes it yet.

| Rust | `define` |
|---|---|
| `hello_message() -> &'static str` | `{ ptr, i64 } ()` |
| `hello_print() -> usize` | `i64 ()` |
| `hello_to(name: &str, times: u32) -> u32` | `i32 (ptr %0, i64 %1, i32 %times)` |

- `hello_message` needs a thunk, for its first-class struct return. The other
  two are Tier 3's.
- `hello_to`'s `name` is `%0, %1`. Part I §4.2 already showed that a split
  parameter's value names cannot be trusted; only the DWARF join can.
- **The surface filter.** The dylib exports 31 symbols whose names contain
  `10hello_rust`, and 3 of them are rooted in the crate. The rest are std
  instantiations hello_rust made (`drop_glue::<StdoutLock>`,
  `default_write_fmt::<StdoutLock>`, …), which carry the instantiating crate
  as a suffix (Part I §4.3).

### 14.2 The ingest detour

Before Part II, this package was a `cdylib` pushed through `[ingest]`. Ingest
is not the path, since it skips the build RepliBuild must own. What it showed
is about the generators:

- **GeneratorC refused the wrapper.** The C path read 3 functions and 85
  types. `Vec<u8, alloc::alloc::Global>` reached a type position unsanitized,
  `i32` became `Any`, and a `*const c_char` parameter became `Ptr{Cvoid}`.
- **85 types came from 3 scalar functions.** std code inlined into the
  crate's compile unit (`writeln!`, the stdout lock) puts std's types into the
  crate's DWARF.

So for Rust the surface walk (`surface_types_only`) is the default, not an
option. An empty result is also legitimate there: a crate of scalar
functions reaches no type, where the C guard calls that a failure.

---

## 15. The walk from here

Each step becomes a section when the walk reaches it, measured the same way.

1. **The build** (§12): a `[rust]` table, the cargo driver, the flags, and
   the toolchain identity in the project hash. The code comes next.
2. **Artifacts and surface**: where the dylib and `.ll` files are (`cargo
   metadata`, `--message-format=json`), the export table filtered on the v0
   path root, and `verify_wrap_surface`.
3. **Define lines and the join**: `_rust_abi_definitions`, joined to DWARF's
   formal parameters by Part I §4.2's 0/1/2 rule. Anything the join does not
   account for is refused.
4. **The Rust DWARF pass**: variant parts, scoped keys, pointer kinds, Rust
   base names, and methods by nesting (Part I §3.5), with the surface walk on
   by default.
5. **The dialect**: the call form of §13.3 and the `void(void**, void*)`
   thunk, in ThunkBuilder and JITManager.
6. **GeneratorRust**: Julia types, names, and routing between Tier 3 and the
   thunk. Borrowed and plain-data values only (Part I's Stage 2).
7. **The sibling crate** (Part I's Stage 3): `__rb_catch`, drop functions,
   instantiations, `dyn` forwarders.

hello_rust is the subject throughout: step 1 builds it, step 6 calls its
three functions, and step 7 lets it panic.

## 16. Decisions for John

1. **The toolchain.** MSYS2's rustc as the reference. rustup's `windows-gnu`
   accepted with its identity recorded (`msvcrt.dll`,
   `libgcc_s_seh-1.dll`), and `windows-msvc` refused (PDB).
2. **std.** Static (self-contained) or `-C prefer-dynamic` (one std per
   process, tied to the toolchain).
3. **The dialect.** An `abi` attribute on `ffe_call`/`try_call`, or a new op.
4. **Part I's Stage 1** (`extern "C"` through the C path). Is it still wanted,
   or does the walk go straight to Rust-ABI calls? hello_rust no longer has
   an `extern "C"` function.

## Appendix C

### C.1 `rbwalk`

`Cargo.toml`: package `rbwalk`, edition 2024, `crate-type = ["dylib"]`,
`[profile.dev] debug = 2, codegen-units = 1, incremental = false`. Built with
`cargo rustc --lib -- --emit=llvm-ir,link`, by each toolchain.

```rust
pub struct F2 { pub x: f64, pub y: f64 }
pub struct Two16 { pub a: u16, pub b: u16 }
pub struct B3 { pub a: u8, pub b: u8, pub c: u8 }
pub struct Particle { pub tag: u8, pub mass: f64, pub id: u32, pub flag: u8, pub pos: [f32; 3] }

pub fn hello_message() -> &'static str { "Hello, World!" }
pub fn str_len(s: &str) -> usize { s.len() }
pub fn f2_make(x: f64, y: f64) -> F2 { F2 { x, y } }
pub fn f2_dot(a: F2, b: F2) -> f64 { a.x * b.x + a.y * b.y }
pub fn two16_swap(t: Two16) -> Two16 { Two16 { a: t.b, b: t.a } }
pub fn b3_rot(x: B3) -> B3 { B3 { a: x.b, b: x.c, c: x.a } }
pub fn wide(x: u128) -> u128 { x.wrapping_mul(3) }
pub fn flag(b: bool) -> bool { !b }
pub fn checked_div(a: i32, b: i32) -> Option<i32> { if b == 0 { None } else { Some(a / b) } }
pub fn particle_by_value(p: Particle) -> Particle { Particle { id: p.id + 100, ..p } }
```

### C.2 The transcriber

A define line becomes a declaration and a thunk. These are the type and
attribute maps; everything else is string assembly.

```julia
function mlir_type(t)
    t == "double" && return "f64";  t == "float" && return "f32"
    t == "ptr" && return "!llvm.ptr";  t == "void" && return ""
    occursin(r"^i\d+$", t) && return t
    startswith(t, "{") && return "!llvm.struct<(" *
        join(mlir_type.(split_top(strip(t[2:end-1]), ',')), ", ") * ")>"
    error("unmapped IR type: $t")
end

# The attributes that change how a call is made. noundef, nonnull, noalias,
# dereferenceable, captures, range: hints about values, not about the shape.
function mlir_attrs(toks)
    out = String[]; i = 1
    while i <= length(toks)
        t = toks[i]
        if t in ("zeroext", "signext", "inreg")
            push!(out, "llvm.$t")
        elseif (m = match(r"^sret\(\[(\d+) x i8\]\)$", t)) !== nothing
            push!(out, "llvm.sret = !llvm.array<$(m[1]) x i8>")
        elseif t == "align"
            push!(out, "llvm.align = $(toks[i+1]) : i64"); i += 1
        end
        i += 1
    end
    return isempty(out) ? "" : " {" * join(out, ", ") * "}"
end
```

What it wrote for `f2_make`, `flag` and `particle_by_value` (symbols
shortened):

```mlir
llvm.func @f2_make(f64, f64) -> !llvm.struct<(f64, f64)>
llvm.func @flag(i1 {llvm.zeroext}) -> (i1 {llvm.zeroext})
llvm.func @particle_by_value(!llvm.ptr {llvm.sret = !llvm.array<32 x i8>, llvm.align = 8 : i64},
                             !llvm.ptr {llvm.align = 8 : i64})

func.func @t_f2_make(%args_ptr: !llvm.ptr, %ret_ptr: !llvm.ptr) {
  %s0 = llvm.getelementptr %args_ptr[0] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
  %p0 = llvm.load %s0 : !llvm.ptr -> !llvm.ptr
  %v0 = llvm.load %p0 : !llvm.ptr -> f64
  %s1 = llvm.getelementptr %args_ptr[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
  %p1 = llvm.load %s1 : !llvm.ptr -> !llvm.ptr
  %v1 = llvm.load %p1 : !llvm.ptr -> f64
  %r = llvm.call @f2_make(%v0, %v1) : (f64, f64) -> !llvm.struct<(f64, f64)>
  llvm.store %r, %ret_ptr : !llvm.struct<(f64, f64)>, !llvm.ptr
  return
}
```

The `jlcs.ffe_call` module differs only in the declaration (`func.func
private @f2_make(f64, f64) -> !llvm.struct<(f64, f64)>`) and the call
(`%r = jlcs.ffe_call %v0, %v1 { callee = @f2_make } : (f64, f64) ->
!llvm.struct<(f64, f64)>`).

---
---

# Part III. Linux, and the build side as built

Measured and built 2026-11-19 on Linux x86-64: rustc 1.97.1 (its own LLVM
22.1.6), cargo 1.97, Julia 1.13.4, libJLCS on the system LLVM/MLIR 23.1.5.
Parts I and II measured on Windows and changed no code. This part answers
§9's "Linux" list, records two findings that change the plan, and says what
of §15's walk now exists in `src/`.

## 17. Answers first

1. **The Linux measurements agree with Windows'.** A `define` line alone gives
   a correct call; the existing extractors read a Rust library; a thunk that
   states the define line's signature is right where `jlcs.ffe_call` is
   wrong. rustc's LLVM (22) and the thunk's (23) are different majors here,
   and agreed: §13.2's "different majors untested" has one data point.
2. **A Rust panic is caught through a JIT'd thunk frame.** Julia →
   `rb_catch` (Rust, `catch_unwind`) → a thunk JIT'd by libJLCS making a
   plain call → a Rust function that panics: caught twice, the message
   recovered, the next call right. Part I §6.3 measured this only with a C
   stand-in for the thunk. Through `jlcs.try_call` the same panic is a
   segfault, so §13.3's rule stands: a Rust thunk makes the plain call and
   the catching frame is Rust's.
3. **An optimized build keeps its functions when incremental compilation is
   on.** §4.3 found that above opt-level 0 a small `pub fn` gets no symbol,
   and had only an unstable flag against it. rustc does not make that
   inference under `-C incremental`: of a 17-function crate, 5 kept a symbol
   at opt-level 1, 4 at opt-level 3, and all 17 at opt-level 3 with
   incremental on (and one codegen unit, so still one `.ll`). `[rust]
   opt_level` above 0 therefore builds a release profile that keeps
   incremental and debug info. It is how rustc behaves, not a promise: the
   surface is read from the library.
4. **Above opt-level 1, LLVM merges functions with the same code** and keeps
   one name as an IR alias of the other: `@c_add = unnamed_addr alias i32
   (i32, i32), ptr @…3add`. The alias is exported, has no `define` line and
   often no DIE. Left unread it is a function missing from the surface with
   no word said. `RustABI.aliases` reads it; the row carries `alias_of`, and
   the target's types when it has no DIE of its own (`own_debug_info`
   false). Those are right for the call and may not be the Rust types the
   function was written with: `flip(Side) -> Side` and `flag(bool) -> bool`
   are one function once optimized, and the library does not say which the
   merged one was. What a wrapper shows for such a function is undecided.
5. **Steps 1 to 6 of §15's walk are built, and the first part of 7** (§19,
   §20). `RepliBuild.build` on a `[rust]` project writes the library and a
   `compilation_metadata.json` that says, for every function of the crate,
   how it is called; the dialect has the call form of §13.3
   (`jlcs.native_call`, a new op); `RustThunks` generates and JITs a thunk
   per function; `wrap` writes a Julia module for functions of plain data,
   and a panic arrives as a Julia exception.
6. **A real crate goes through it: libm** (§19.1), from its pinned upstream
   commit. 114 functions, every one callable from Julia through a generated
   thunk, ten of them returning two values in two registers. It took two
   changes to the build, both of which any real crate would have needed:
   the library is a generated ROOT crate with the wrapped crate as its
   dependency (libm is `#![no_std]` and cannot be the end of a link), and
   lints are capped (libm denies its own warnings, and a newer rustc has
   newer ones).

## 18. Linux measurements

| | Windows (Parts I, II) | Linux |
|---|---|---|
| rustc's LLVM | the system's (MSYS2), or its own (rustup) | its own, 22.1.6; the system's is 23.1.5 |
| DWARF | version 4, one CU per crate, std without DWARF | version 4, one CU per crate, **std with DWARF**: 436,491 dump lines for a 17-function crate, 1,498 of them the crate's |
| Exports of a `dylib` | 1,919 | 1,743 (opt-level 3), all of std among them |
| Reproducible link | needs `--no-insert-timestamp` | the same bytes from a clean rebuild, nothing asked |
| `ccall` with the C rule on a two-scalar return | wrong for `{ double, double }`, `{ i16, i16 }` | wrong for `{ i32, i32 }`, `{ i16, i16 }`; **right by coincidence** for `{ i32, double }`, `{ ptr, i64 }`, `{ double, double }`, where SysV's C rule uses the same two registers |
| `ccall` with `UInt128` | wrong | right |
| A hidden return pointer | the first argument | the first argument on x86-64; its own register (x8) on AArch64, which a `ccall` cannot name |

- **The surface filter is the whole difference between 17 functions and
  1,743**, and the DWARF pass must not build what it will not read: a unit
  is turned into a DIE tree only when it names a wanted symbol.
- **`ccall` being right by coincidence on SysV is not a reason to use it.**
  The rule is §13.2's: `ccall` where every IR type is a scalar or a pointer,
  and a thunk otherwise. On AArch64 a hidden return pointer is "otherwise".
- **A `String` out and in**: `make_greeting` returns one through the hidden
  pointer; read at its DWARF layout; `string_len_owned` takes it by value
  (a pointer to the caller's copy) and frees it. Run in
  `test/rust_test/verify.jl`.
- cargo: `cargo rustc --lib --crate-type dylib -- --emit=llvm-ir,link` puts
  the library at `<target>/debug/lib<crate>.so` and, with one codegen unit,
  the IR at `<target>/debug/deps/<crate>.ll`. `--message-format=json` names
  the library and says whether it is `fresh`. `cargo metadata --no-deps`
  needs no network.

## 19. What is built

| §15 step | Where | What it does |
|---|---|---|
| 1. The build | `Builder/Rust/RustBuild.jl`, `[rust]` in `ConfigurationManager` | writes a root crate (`extern crate <name>;`, a `dylib`, the wrapped crate a path dependency) under `[paths] build`; cargo and rustc build and link it; the flags of §12.6, the profile stated whole; `[rust] dependency` takes the crate from a pinned `[dependencies]` checkout; the metadata key |
| 2. Artifacts and surface | `RustBuild.find_artifacts`, `RustABI.surface`, `RustABI.v0_root` | the library and the crate's IR file from cargo's messages; exported ∩ defined in the crate's IR ∩ rooted in the crate by its v0 path (or unmangled) |
| 3. Define lines and the join | `RustABI.definitions`, `aliases`, `join_function` | each parameter's `pass` (`ignore`, `direct`, `pair`, `cast`, `indirect`) and the IR parameters it takes; anything that does not match in exactly one way is refused with its reason |
| 4. The Rust DWARF pass | `Builder/Rust/RustDWARF.jl` | scoped type keys, variant parts with the discriminant and each variant's value, pointer kinds, fat pointers, methods by nesting; only what the surface reaches |
| 5. The dialect | `jlcs.native_call` (`src/mlir`), `IRGen/RustThunks.jl` | the op lowers to exactly the call it states, with its parameter attributes; one thunk per function, `void thunk(void **args, void *ret)`; `load` JITs them, `call_raw` calls one |

Departures from Parts I and II, each measured:

- **The root crate comes first, not last.** Part I §6.1 and §7 make the
  generated crate Stage 3, for generics, drops and panics. A `#![no_std]`
  crate needs it to build at all: built as the `dylib` itself, libm fails
  with "`#[panic_handler]` function required". Through a root crate the
  fixture exports the same functions (unmangled ones included) and keeps
  them when optimized (39 of 39 with incremental on, 12 without). It also
  means nothing is written into the crate's tree: the lock file is the
  root's, seeded from the crate's when it has one.
- **The flags reach every crate through `CARGO_ENCODED_RUSTFLAGS`**, since
  what follows `--` on a `cargo rustc` line reaches the root alone and the
  wrapped crate is now a dependency. cargo reads that variable before any
  configuration file, so the machine's cargo configuration does not decide
  what is built; the user's own `RUSTFLAGS` are kept in front.
- **`--cap-lints=warn`.** A crate with `#![deny(warnings)]` stops building
  when rustc grows a warning (libm 0.2.8 under rustc 1.97: 111 errors).
  cargo caps lints for a registry dependency for this reason and not for a
  path one. Given twice, rustc takes the flag without complaint, so it can
  go to every crate.
- **The join does not use §4.2's rule as written** ("2 if the DWARF shape is
  two scalars"). rustc's own rule for when a type is two scalars is not
  DWARF's to state (an array of two is not; a struct of two is). So each
  option is checked against the IR types it would take, and the assignment
  must be unique: a shape rustc lays out another way fails to match instead
  of matching wrongly.
- **v0 roots are parsed, not demangled.** The demangler does not print an
  `impl` block's own path, which is where the item lives. `v0_root` was
  checked against the binutils demangler on every symbol where the two say
  the same thing: 672 of 3,660 exported symbols, no difference, none unread.
- **The crate's own `#[no_mangle]` functions are part of the surface.** They
  are the crate's, and the IR states their call like any other. One that
  takes a record the C way (one `{ double, double }` argument) is refused:
  that shape is not in the join yet.
- **`#[track_caller]`** passes a caller location DWARF does not list. Such a
  function is refused, and the reason names the attribute.
- **A new op, not an attribute** (§13.3, decision 3): `jlcs.native_call`.
  `ffe_call` and `try_call` keep one derivation of the C rule and never see
  a Rust call; the invariants test holds that the C and C++ generators
  never emit the new op. Its `arg_attrs` are dictionaries under the LLVM
  dialect's own names, copied to the call site and the declaration as they
  are, which is §C.2's transcriber with nothing left to translate.
- **A pair's two halves are stored where DWARF puts them**, not as the IR
  struct: the thunk extracts each scalar and stores it at its leaf's offset
  in the return type.

### 19.1 A real crate: libm

`rust-lang/libm` at `libm-v0.2.8` (commit `721a5edc`), the Rust port of
MUSL's math library: `#![no_std]`, `#![deny(warnings)]`, no dependencies,
its functions ordinary `pub fn`s in private modules. The recipe is a
`[dependencies]` git entry and `[rust] dependency = "libm"`, `opt_level = 3`.

| | |
|---|---|
| Functions | 114, all callable, none refused or skipped |
| Types | 7 (`f64`, `f32`, `i32`, and the four tuples returned) |
| `nounwind` | all 114: optimized, the compiler proved none can panic |
| Returned as a pair | 10: `frexp`, `modf`, `sincos`, `remquo`, `lgamma_r` and their `f32` twins (`{ double, i32 }`, `{ double, double }`, …) |
| Checks | 1,150, all passing: every function called through its thunk; 28 one-argument and 10 two-argument functions against Julia's over a grid, `f64` and `f32`, to 4 units in the last place; the pairs against `frexp`, `modf`, `sincos`; Bessel, gamma and error functions at known values |
| `ccall` against the thunk | the 104 scalar-only functions give the same bits both ways |
| The upstream checkout | unchanged after the build |

The one thing it found in the library itself: this release's `sincosf` is 6
and 12 units in the last place from its own `sinf` and `cosf` at 1.5 and
3.25. The thunk returns what the crate computes.

Not part of the repository's tests (it clones from the network): the recipe
and its check are the Hub package `packages/rustlibm` (`replibuild.toml`,
`test_deep.jl`). Since §20 it is wrapped and in the Hub's index:
`RepliBuild.use("rustlibm")`, 104 plain calls and 10 through thunks.

## 20. Wrap, for plain data (built 2026-11-19)

| §15 step | Where | What it does |
|---|---|---|
| 7a. The catching frame | `RustBuild._CATCH_FRAME`, in the root crate | `__rb_catch(thunk, args, ret)` ends a panic inside the library; `__rb_panic_message` gives its text (where and what). RepliBuild's own two functions, so `extern "C"`; a hook keeps a caught panic's text off stderr and passes any other panic on |
| — | `RustRuntime.jl` | `Library` (one per wrapped library, thunks JIT'd on first use, never at load), `invoke` (through the frame when the function may panic), `RustPanic` |
| 6. GeneratorRust | `Wrapper/Rust/GeneratorRust.jl` | the module: a type per record and enum, a function per function, a stub with its reason for what is not wrapped |
| — | `PackageRegistry.hash_config` | a Rust project's inputs: every file of the crate's tree, its dependency pin, and `rustc -vV` |

How a value crosses: it is turned into the bytes Rust lays it out as, and the
call's IR arguments are read from those bytes where the join says each one
is. So a record, a tuple or an enum with data is a Julia struct of its bytes
with a property per field at its DWARF offset, and the compiler's field
order and niches need no model.

The call is a plain `ccall` where every type of the `define` line is a
scalar or a pointer AND the function is `nounwind`; its thunk otherwise;
inside the catching frame when it is not `nounwind`. On the fixture crate
unoptimized, every Rust function is guarded; optimized, 16 are plain calls,
15 thunks and 3 guarded.

Not wrapped at this step, as stubs that say why: a function that moves a
value which may own memory (a `Box`, anything of `alloc`, a record holding a
raw pointer), and trait objects. On the fixture: 9 of 43. On libm: none of
114, and `RepliBuild.use("rustlibm")` works. §21 is what moved those.

## 21. Ownership (built 2026-11-19)

| §15 step | Where | What it does |
|---|---|---|
| 8a. Which types | `RustGlue.wanted` | every record, enum, union and `Box` a callable function takes or returns by value, what such a value is made of where Julia may take it apart (a tuple's fields, an `Option`'s or `Result`'s payloads, a `Vec`'s elements, a `Box`'s target), and the targets of references |
| 8b. One line per type | `rb_glue.rs` in the root crate, written by `RustBuild._plan_glue!` | `__rb_drop_<n>(p, _owns)`: Rust's drop code for the type, on the value at `p`. A `Vec` gets two more functions, to read its elements and to build one |
| 8c. Reading it back | `RustGlue.verify`, into the metadata's `glue` | the function's own debug info says which type its spelling named, and whether the compiler drops that type at all |
| 8d. The module | `GeneratorRust` (`_emit_owned`, `decode`'s `take`), `RustRuntime.drop!` | an owning Julia type per type that is dropped; `String` and `Vec` as Julia values; moves; `Result` as a value or a thrown `RustError` |

**The compiler is asked, per type, and its answer is read from the build.**
Whether a type must be dropped is not in its layout. On the fixture: `Guard`
is one `u32` and has `impl Drop`, and a `ccall`-style wrapper would copy it
freely; `View` holds a raw pointer and has no drop code, and the generator's
shape rule (`owns`) called it owning. The line for a type has the type in
its signature twice:

    pub unsafe extern "C" fn __rb_drop_7(p: *mut dep::Token,
        _owns: *const [u8; core::mem::needs_drop::<dep::Token>() as usize]) -> usize

and the build reads the function's DWARF: what `p` points at, by the
compiler's own name, and the length of the array `_owns` points at, 1 or 0.
A spelling that named another type is refused. The function returns its own
number when asked with a null pointer, which keeps every one of these
functions different: two with the same code would be merged and one would
lose its debug info, which is the thing being read.

**The spelling is found by trying.** DWARF names a type by where it is
defined (`rb_fix::inner::Token`); Rust source can only name it by a path
that is public (`rb_fix::Token`, re-exported from a private module, which is
how most crates are laid out). Nothing in the library says which paths are
public, so every candidate (the path, then the path with some of its middle
left out) is one `use` line of a probe compile, and rustc reports every line
that does not resolve in one pass, each with its line number (measured:
privacy and resolution errors together, `E0603` and `E0432`). The first
candidate that resolves is used, and the read-back confirms it named the
type that was meant. `alloc::alloc::Global`, the default allocator DWARF
writes as a type's last argument, cannot be named in stable Rust and is cut.
A type with no path that resolves (public in a private module nothing
re-exports; a closure; a type of a crate the root crate does not depend on)
has no line, and a function that moves it is a stub with that reason.

On the fixture crate (rustc 1.97.1, opt-level 0 and 3): 24 types answered,
13 that Rust must drop and 11 that are plain data; `Token` found under
`rb_fix::Token`; `hidden::Secret` refused with rustc's own words ("module
`hidden` is private"). A first build is two more compiles of the root crate
alone (the probe, then the lines), and one more for each round in which
rustc refuses a line; the wrapped crate is not compiled again. The fixture's
whole first build takes about 5 s with them. A later build finds
`rb_glue.rs` and its record (`rb_glue.json`) and compiles once.

**What a value is in Julia.**

- A `String` returned is a Julia `String`, and a `Vec` whose elements can be
  read (plain data, strings, vectors of those) a Julia `Vector`: copied, and
  Rust's value dropped there and then. By value in, a Julia string or vector
  is built into a Rust one by Rust (`__rb_string_new`, `__rb_vec_new_<n>`),
  which the callee then owns. A `String`'s and a `Vec`'s layout is never
  spelled in Julia: the standard library's own functions read and build them.
- Any other value that is dropped (a `Box`, a record or enum that holds
  something, `Guard`) is a Julia object holding the value's bytes, with a
  finalizer that calls the type's drop function. Passing it by value MOVES
  it: the object is empty afterwards, a second move is an error, and its
  finalizer does nothing. By reference it is passed as a pointer to its bytes.
  A `Box<T>` is also passed where `&T` is taken.
- `&mut String` and `&mut Vec<T>` take the owning object (`RustString("…")`,
  `Vec_f64([…])`), since the change must stay somewhere; `&String` takes
  that or a Julia value, made into an object for the call.
- `Option<T>` is the value or `nothing`, and `Result<T, E>` returned is the
  `T`, or a thrown `RustRuntime.RustError` holding the `E`. `None`, `Ok` and
  `Err` are told apart by the discriminant DWARF gives, niche values
  included (`Option<String>`: one value of the capacity field).
- A value that stays where it is (a field read as a property, an element)
  is copied when it can be and not read at all when it owns something that
  cannot be: two holders of one value would each drop it.

**A function the optimizer merged into another keeps its own types.** Above
opt-level 1 LLVM keeps one of two functions with the same code, and rustc
asks it to leave the other as an alias: no `define` line, no debug info.
§19's answer was to describe the alias through its target and mark its types
as borrowed, which typed `flip(Side)` as `flag(bool)`; with typed owning
objects that became a wrong signature (`string_ref_len(&String)` merged with
`secret_len(&Secret)` and took a `Secret`). Two LLVM options, passed through
rustc's stable `-C llvm-args`, keep the other as a function of its own that
jumps to the kept one, with its own `define` line and debug info
(`RustBuild.MERGED_FUNCTION_FLAGS`; measured: the fixture's three aliases
became three functions with their own types). They are LLVM's options, so an
LLVM without them refuses to start; the build then runs without them and the
alias path of §19 describes what is merged.

On the fixture: all but four functions wrapped at both opt-levels. The four
left: the two calls the join refuses, a `&dyn Trait` parameter, and the
function that returns `Secret`.

**Ten real crates, built, wrapped and loaded** (2026-11-19, opt-level 3,
the pinned tags of the earlier survey; `.claude/rust-probe-2026-11-19/
survey_wrap.jl` in the working checkout). Every module loads; no build
failed; no function was left without types of its own.

| Crate | Functions | Wrapped | Types Rust drops | Plain | No drop function |
|---|---|---|---|---|---|
| strsim | 13 | 13 | 0 | 6 | 2 |
| humantime | 32 | 27 | 0 | 9 | 7 |
| unicode-width | 16 | 16 | 0 | 0 | 1 |
| miniz_oxide | 51 | 48 | 5 | 12 | 8 |
| uuid | 119 | 119 | 2 | 27 | 2 |
| kurbo | 194 | 194 | 12 | 54 | 15 |
| semver | 43 | 40 | 10 | 5 | 2 |
| lz4_flex | 28 | 23 | 6 | 8 | 5 |
| ropey | 77 | 72 | 7 | 12 | 6 |
| tiny-skia | 253 | 190 | 11 | 22 | 27 |
| | 826 | 742 | | | |

Called, not only loaded: semver's `Version::parse` gives an owning `Version`
whose `major`, `minor`, `patch` read back, `VersionReq::matches` answers
both ways, and a string that is no version is a `RustError`.

What the survey found, beside the counts:

- Loading is a test of its own. `core::cmp::Ordering` is a signed byte
  whose `Less` is -1; emitted as an unsigned Julia enum it made every module
  that reaches an `Ord` impl fail to load (semver, uuid). An enum is now
  stored as the integer its DWARF names. The earlier survey built and never
  loaded, and so could not see it.
- `[T; N]` by value (uuid's `[u8; 16]`) and a slice of plain records
  (kurbo's `&[CubicBez]`) were the two shapes of plain data still missing;
  both are in: a tuple of N out, a tuple or vector of exactly N in, and a
  Julia vector of the records.
- The read-back earns its keep: in tiny-skia one candidate path resolved to
  ANOTHER type of the same name, and was refused ("names another type").
- **A type exported only under another name is not found**: humantime's
  `duration::Error` is `humantime::DurationError` (`pub use … as …`), which
  no shortening of its path gives. Its five functions are stubs. rustc
  suggests the public path for the standard library's private modules
  (`suggested_replacement` in its JSON) and not for a crate's own
  re-exports. What will find these is naming the FUNCTION and letting the
  compiler infer its types, which step 9 needs anyway.
- The rest of what has no drop function is rightly so: types private to
  their crate that appear in exported instantiations (strsim's `RowId`),
  and types of a crate the wrapped one depends on and does not re-export
  (kurbo's use of `arrayvec`).
- Still not wrapped, in order of count: a value aligned beyond 16 bytes
  (tiny-skia's SIMD records, 57 functions), which a Julia buffer cannot
  hold; slices of what is not plain; trait objects.

Not built, of ownership: building an owning record or enum from Julia (only
`String` and `Vec` are), `Box::new` from a Julia value, a type of another
crate the wrapped crate does not re-export (the root crate would have to
depend on it), a type exported only under another name, and reading a
`HashMap`. Not checked, because Julia has no
way to: a value that borrows from another must not outlive it, and a
finalizer may run on another thread than the one that made the value.

## 22. Functions with no symbol, and types with no name (built 2026-11-19)

| §15 step | Where | What it does |
|---|---|---|
| 9a. Which functions | `RustBuild.unexported_functions`, `discovery_args` | a second compile of the wrapped crate alone, with `-C link-dead-code`, whose IR lists every function of the crate that is not generic |
| 9b. One line per function | `rb_glue.rs`: `__rb_fn_<n>` | the function is NAMED in the root crate, which makes rustc compile it there; an exported static holds its address |
| 9c. Reading it back | `RustGlue.address_table`, `extract_metadata` | the root crate's IR says which function each static points at; its `define` line and DIE are in the build like any function's |
| 9d. Calling it | `RustThunks.load`, `GeneratorRust` | by address: the thunk's callee is registered on the library's own JIT at that address, and a plain call loads it from the static |
| 9e. Generic functions | `[rust] instantiate` | the one TOML entry: an expression that names a function with its types |
| 9f. Types no path spells | `RustGlue.positions`, `__rb_dropfn_<n>` | the compiler takes the type from a function that returns one |

**The rule for what goes in the TOML** (John, 2026-11-19): an entry only for
what no compile of the same code can say, as for C and C++. So:

- An `#[inline]` function needs none. It has no symbol because it is
  compiled into its callers, and the compiler knows every one of them: with
  `-C link-dead-code` on the wrapped crate alone, rustc writes out every
  function that is not generic, used or not. That compile is of one crate,
  into the build's own target directory with the build's own profile, so the
  dependencies are the ones already built, it is linked into nothing, and
  the normal build stays up to date (measured). Its IR is a second
  `<crate>-<hash>.ll`; which one is found through the copy cargo makes of
  the crate's `.rlib` (`_crate_ir`).
- A generic function nobody instantiated needs one. Nothing in a compile of
  the crate says which type a user wants `largest<T>` for. Instantiations
  the crate makes itself are found like inline functions.

**Naming is enough.** `(rb_fix::small) as *const ()` in a static of the root
crate makes rustc compile `small` there, and the static's initializer in the
root crate's IR is `ptr @<its symbol>`. The existing readers then describe
it: the same join on its own `define` line, the same DWARF. Measured at
opt-level 0 and 3 for an inline function, an inline method, a derived
`Clone`, a generic function, a method of a generic type and a function
taking `impl Trait`. A found function is named by its path as the demangler
prints it, with its paths chosen as a type's are (§21's probe); one with no
public path is not the crate's API and is left out. An `instantiate` entry
that does not compile is the project file's own line and is an error.

**A type no path spells is taken from a function that returns it.**
`Secret` is public in a private module; humantime's `duration::Error` is
exported as `DurationError`. §21 could spell neither. But a function that
returns one can be named, and a `const fn` given that function has the
compiler pick the drop function of its return type (or of the `Ok`, `Err` or
`Some` inside it), with the type never written:

    pub static __rb_dropfn_7: __RbAddr = __RbAddr(__rb_err1(dep::parse) as *const ());

What the static points at is `__rb_drop_owned::<T>` or `__rb_drop_plain::<T>`:
which of the two is the compiler's answer to "is this type dropped", and its
debug info names `T`, which is checked against the type that was meant. So
the only types left without a drop function are those nothing with a public
path returns, and a value of such a type cannot reach Julia.

**A destructor is in the library and is not offered.** `impl Drop for T`
exports `<T as Drop>::drop`, which the wrap of §20 gave a Julia function.
Rust refuses a direct call of one; a wrapper that made one would drop the
value a second time later. It is a stub now.

**Ten real crates again** (same pinned tags, opt-level 3; every module
loads):

| Crate | Functions with a symbol | Functions now | Wrapped |
|---|---|---|---|
| strsim | 13 | 16 | 16 |
| humantime | 32 | 47 | 44 |
| unicode-width | 16 | 20 | 20 |
| miniz_oxide | 51 | 101 | 98 |
| uuid | 119 | 222 | 222 |
| kurbo | 194 | 842 | 838 |
| semver | 43 | 62 | 58 |
| lz4_flex | 28 | 57 | 52 |
| ropey | 77 | 246 | 240 |
| tiny-skia | 253 | 328 | 264 |
| | 826 | 1,941 | 1,852 |

A crate's API is mostly not in its symbol table: kurbo's is four times what
its library exports. Called, not only loaded: ropey's `Rope::from_str`,
`insert` and `len_lines` on an owned rope; kurbo's `Vec2` arithmetic;
humantime's `parse_duration`, whose error is now a value Julia holds; libm's
116 inline helper methods against its exported functions.

Not built, of this: a generic function is wrapped only for the types the
project file names (there is no way to offer "any `T`"); a type no function
with a public path returns; a function of more than eight parameters is not
used to take a type from.

## 23. Trait objects, callbacks and statics (built 2026-11-19)

| §15 step | Where | What it does |
|---|---|---|
| 10a. Which traits | `RustGlue.trait_objects` | each trait a signature names as `dyn`, the types that implement it and its methods, read off the paths of the functions the build describes (`<T as Trait>::method`) |
| 10b. A reference made a trait object | `rb_glue.rs`: `__rb_dyn_<n>(p: *const T, out: *mut &dyn Trait)` | Rust writes the two pointers; the second is the type's table of methods, which only the compiler has |
| 10c. A trait's methods | `__rb_fn_<n>` naming `<dyn Trait as Trait>::method` | the compiler's own shim for a call through a trait object, which has a `define` line and debug info like any function |
| 10d. Callbacks | `rb_glue.rs`: `__rb_cb_<n>`, `RustGlue.callbacks` | per kind of Rust function pointer, a Rust function of that signature that calls on to a C function |
| 10e. Statics | `RustABI.statics`, `RustDWARF.describe`, the metadata's `statics` | the crate's exported global variables, each with its type |
| 10f. The module | `GeneratorRust` (`_emit_traits`, the callback arm, `_emit_statics`) | what the three are in Julia |

**A trait object is two pointers, and Julia writes neither.** Where a
function takes `&dyn Trait`, the module takes a value of any type that
implements the trait (plain data, a type that owns, a number) or a `Box` of
the trait object. For a value, the library's `__rb_dyn_<n>` writes the
reference into the argument's bytes; its debug info says which type and
which trait object its line named, and that is what the metadata's `dyn`
records. A `Box<dyn Trait>` holds the same two pointers already. `&mut dyn
Trait` changes what it is given, so a plain Julia value is refused there
with a message that says to pass a `Ref`.

Naming `<dyn Trait as Trait>::method` in the root crate gives the trait's
method as a function that takes a trait object: rustc compiles a shim for
it, with a `define` line (two pointers for `self`) and a DIE. A default
method dispatches to the type's own override. In the module it is
`Trait_method`.

**A callback is Rust calling Rust calling C.** How a Rust function pointer
is called is the compiler's business, so Julia does not pretend to be one.
For each kind the functions take (`fn(i32) -> i32`), one line of the root
crate is a Rust function of exactly that signature, which the library is
given, and which calls on to an `extern "C"` function kept in a slot. Julia
makes its function a C function (`@cfunction`), sets the slot around the
call (under a lock, and put back whatever happens), and passes the library
its own function. An error in the Julia function is kept and thrown after
the library's function has returned; it does not unwind through Rust. An
`extern "C" fn` parameter needs none of this and gets Julia's C function
directly. A callback may take and return what C carries: integers, floats,
`bool`, `char`, a fieldless enum and thin pointers; a record by reference
arrives as a pointer to one. A generic `F: Fn(f64) -> f64` is a callback
once `instantiate` names it for a function pointer
(`geo::map_sum::<fn(f64) -> f64>`).

The bug this found: rustc names a function POINTER `fn(i32) -> i32` and
leaves the signature it points at unnamed, and both were keyed by that
spelling. One entry, marked as a conflict, and every function taking a
callback had been refused since the build side was written. A signature is
keyed apart now (`{fn} fn(i32) -> i32`).

**A static is read where it is.** `NAME_ptr()` gives where the library has
it and `NAME()` reads its value now, never a copy made at load: a `static
mut` or an atomic changes, and a write through the pointer is seen by Rust
(measured). A `const` is not in a library at all.

Measured on the fixture crate at opt-level 0 and 3: all but five functions
wrapped, and its six statics. The five left: the two calls the join
refuses, a destructor, a function that moves a type nothing returns, and a
callback that takes a `&str`. The ten real crates are unchanged by this step
but for three more functions in ropey: 1,853 of 1,944, every module loads.
Their public APIs hardly use trait objects, function pointers or statics;
the fixture is what covers this step.

Not built: a callback the library KEEPS and calls after the function that
took it has returned (the slot is put back when that function returns); a
callback that takes a string, a slice or a record by value; a Julia type as
the implementor of a Rust trait; a function that RETURNS `&dyn Trait`; a
`dyn` of more than one trait.

## 24. Shipping (built 2026-11-19)

| §15 step | Where | What it does |
|---|---|---|
| 11a. A thunk that names no function | `RustThunks.thunk`, the dialect's `jlcs.native_call` with no `callee` | the thunk calls the address it is handed, in the slot after its parameters |
| 11b. Thunks ahead of time | `RustThunks.aot_library`, `GeneratorRust.compile_thunks`, `RustRuntime.Library` | `wrap` compiles the thunks the module calls into `lib<name>_thunks.so`; the module uses it, or compiles at first use without it |
| 11c. The doctor | `EnvironmentDoctor` (`_check_rust_tool`, `_check_rust_demangler`, `rust_ready`) | cargo, rustc and a demangler that reads rustc's names; `build` asks a Rust project about those and nothing of C or C++ |
| 11d. `discover` | `RustBuild.discover_project`, `discovered_crate`, `project_text` | a folder with a `Cargo.toml` gets a project file that names the crate; cargo is asked, nothing is scanned |
| 11e. The guide | `docs/src/rust.md` | setup, the recipe, how a crate's values look in Julia, with every example run |

**A thunk is the shape of a call, and the caller says which function.** A
thunk used to call its function by name. That is right for a JIT, which was
handed the library, and was already awkward there: a function the library has
no symbol for (§22) had to be registered on the JIT under its name, at the
address the library's static holds. Compiled ahead of time it cannot work at
all, since no loader binds a name the library does not export. So the thunk
takes the function's ADDRESS, as one more slot after the parameters, and
calls through it:

```mlir
func.func @<symbol>_rbthunk(%args: !llvm.ptr, %ret: !llvm.ptr) {
  ...                                               // one slot per parameter, as before
  %sf = llvm.getelementptr %args[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
  %fn = llvm.load %sf : !llvm.ptr -> !llvm.ptr
  %r = jlcs.native_call %fn, %v1, %v2 : (!llvm.ptr, i32, i32) -> i32
  ...
}
```

The dialect's op takes that form: with no `callee` attribute its first
operand is the function's address, `arg_attrs` has one dictionary per
argument of the call (the address is not one), and the lowering is the same
call made through the pointer, with no declaration to retype. The dialect's
ABI version is 3 for it. The module's side is one expression per call: the
loader's address of the symbol (`cglobal`), or, for a function with no
symbol, the value of the library's static, which is what a plain call of
such a function already used.

What follows from a thunk module that names nothing:

- it has nothing for a loader or a JIT to resolve, so there is no symbol to
  look up first and nothing for ORC to wait on;
- the same text is JIT'd or compiled ahead of time, and a function the
  library exports and one it does not are called the same way;
- the ahead-of-time library depends on NOTHING: not the crate's library, not
  libJLCS (a Rust thunk makes a plain call and needs no exception buffer),
  not the C library. It is linked `-nostdlib` by the compiler and linker the
  C bucket uses, which come with Julia. Measured: no `NEEDED` entry, no
  undefined symbol, 29 KB for the fixture's 114 thunks.

**`wrap` compiles the thunks, with no key to ask for it.** Which functions
call through a thunk is the generator's answer, so the stage runs after a
first generation and hands the compiler exactly that set
(`compile_thunks`); the text that names the library is a second generation,
whose calls are the same text. The module bakes the file's hash. At run time
`RustRuntime.Library` opens the thunks library when it is there and is that
file; a thunk it does not have, or no library at all, is the JIT, as
before. So the outcomes are: a wrapper of plain calls (no thunks library, no
JIT), a wrapper with its thunks library (no JIT, and libJLCS is never
loaded: the live test asserts that of the child process), and a wrapper
whose thunks could not be compiled when it was written (the JIT at first
use). The last is not a failed wrap; `wrap` says which it is.

Compiling needs libJLCS and LLVM's `llc` on the machine that runs `wrap`
(the object file is written by `llc`, as for C++ thunks). A machine with
only the prebuilt libJLCS has no `llc` and gets the JIT wrapper.

**A wrapper says which convention its calls are written for.** A module
generated before this hands its thunks one slot fewer, which a thunk of this
convention would read as the function's address. The module passes the
convention's name (`rust-thunk-2`) when it opens its library, and one that
passes another, or none, is refused there, before any call, with a message
that says to wrap again. Measured on the Hub's two packages as they stood.

**The doctor asks the programs the build will start.** `cargo -V` and
`rustc -vV` through `RustBuild.tool`, so `REPLIBUILD_TOOL_CARGO` and
`REPLIBUILD_TOOL_RUSTC` are honoured, and `c++filt` is given one of rustc's
v0 names to read: every name in a Rust wrapper comes from a demangled
symbol, and a binutils older than 2.36 answers with the name it was given.
The three are optional probes (a machine without Rust is not a broken one).
`rust_ready` is those three and the two readers every wrapper needs, and
`build` asks a `[rust]` project about exactly that: it used to ask the C and
C++ doctor first and refuse a crate where the C compiler's headers were
missing.

**`discover` asks cargo and scans nothing.** A folder with a `Cargo.toml`
and no project file is a Rust crate. `cargo metadata` says which packages
the manifest has; the manifest's own library is the crate, a workspace's one
library crate is named with `[rust] package`, several are the user's choice
(the error lists them and shows the file to write), and a binary is refused
as a binary, whatever its siblings are (cargo answers for the whole
workspace from any member's manifest). The file it writes is the crate's
name and the `[rust]` section, nothing else. An existing `[rust]` project is
never rescanned, with `force` too: the scan looks for C and C++ sources, and
would write a C++ project with none.

Found on the way: the first `discover` of a session spent 87 seconds
compiling before it ran, whatever it was asked to do. Its last step calls
`build` or `register`, known at compile time, so compiling `discover`
compiled all of `build`, `wrap` and `register`. They are reached through
`invokelatest` now: 6 seconds, the scan's own code.

Measured (Linux x86-64, rustc 1.97.1): the fixture crate at opt-level 0 and
3 through the JIT and through the thunks library, every probe the same; the
Hub's `rustlibm` (126 thunks, 1,063 checks) and `rustsemver` (57 thunks, 59
checks) re-wrapped and passing.

**What CI found (2026-11-20).** The first run on GitHub's runners failed in
two ways the dev box could not show, both about the toolchain being the
user's:

- *cargo 1.100 moved a build's files.* Every crate's files used to be in
  `target/debug/deps/`; from 1.100 each unit has
  `target/debug/build/<package>/<hash>/out/`. The build found the root
  crate's IR by joining its name to the wrapped crate's directory, and failed
  on its first line. It now reads each place from the hashed file name cargo
  reports, and finds the root crate's IR beside the file the reported
  library is a copy of (`_output_dirs`, `root_ir`, `_crate_ir`).
- *The runners set `CARGO_INCREMENTAL=0`*, which overrides every profile.
  The build states `incremental = true` for an optimized build because that
  is what keeps a small `pub fn` its symbol (§18), so in CI a third of the
  fixture's functions lost theirs. The front end still wrapped them (as
  functions with no symbol, §22), which is the design holding; what failed
  were tests that state which functions have a symbol. The variable no
  longer reaches cargo, and `build.incremental` is stated on the command
  line, where no configuration file undoes it.

Both are reproduced on the dev box now (`rustup` toolchains 1.99.0 and
1.100.0 beside the default 1.97.1, with `CARGO_INCREMENTAL=0`), and the three
live tests pass on all three.

**The first AArch64 run (2026-11-20, CI's arm64 runner, Rust 1.100).** The
build test and the thunk test passed whole: every probe through the JIT and
through the compiled thunks library, hidden return pointers and returned
pairs included. Nothing about a thunk had to change for the architecture,
which is what stating the `define` line was for. The wrapper's probes passed
but for callbacks, and that was Julia's limit, not the ABI's: a callback was
a closure made a C function (`@cfunction(\$f, …)`), which Julia has on
x86-64 and not on AArch64. A callback is now a plain function of the module
per kind, made a C function on any platform, that calls the Julia function
the wrapper holds for the length of the call (§23's slot, one level up).
Two Rust function pointers of one kind in one call are refused: the library
has one function of that signature to be given.

With callbacks reworked, CI's arm64 cell passes the three live tests whole
(the run PR 132 merged on, 2026-11-20). AArch64 is verified there and only
there: no Rust target for it is on the dev box.

Not built, and not run: Windows (CI's Windows cells run the pkg and unit
suites, so the Rust front end has never built a crate there); object files
written by libJLCS itself, so that compiling thunks
needs no `llc`; `show` for a Rust record (it prints as its bytes); the
registry's own toolchain check for a Rust project is skipped, and `build`'s
is what runs.

## 25. The walk from here

The roadmap of §15 is walked. What is left is in the lists at the end of
§21 to §24: each is a piece of its own, and none is needed for the others.

Before any of this reaches a machine without a local libJLCS: the dialect's
ABI version is 3, and the published artifact is version 1
(`deps/jlcs_jll/README.md` has the steps).
