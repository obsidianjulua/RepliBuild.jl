# Changelog

All notable changes to RepliBuild.jl are documented in this file.

## Unreleased

## v5.1.0 (not yet registered)

Version 5.0.0 → 5.1.0; Julia compat `1.13` (CI tests 1.13 and 1.14); Linux
x86-64. The JLCS dialect is ABI 4 (libJLCS 4.0.0, release `jlcs-v4.0.0`).

Everything merged since 5.0.0, #257 to #286, under the pull requests' own
headings, newest first.

### 2026-12-29: RepliBuild loads after CompilerSupportLibraries_jll on Julia 1.13 (#286)

- **Found.** On a fresh install `using SparseArrays; using RepliBuild` (also Enzyme or Flux first) was an `InitError` from `Binutils_jll` 2.47.1: Julia 1.13 drops the host platform's `libstdcxx_version` tag once `CompilerSupportLibraries_jll` is loaded (JuliaLang/julia#63967), and that build of the package refuses a host platform other than the one it was precompiled with. Registered 5.0.0 is affected.
- **Shipped.** `Binutils_jll` is held at 2.47.0 or older until Julia 1.13 is fixed.
- **Tests.** `test_load_order.jl` (unit, new): fails on a fresh resolve without the cap, passes with it.

### 2026-12-29: the members probe's counting window is closed to the collector (#285)

- **What the check is.** The case writes a vector whose second element cannot be copied, and expects every copy made in the attempt to be ended: it reads the fixture's process-wide counts of objects made and ended before and after, and compares the two differences.
- **What went wrong.** Nothing leaked: more objects were ended than made. A collection between the two readings ended objects that were not the attempt's: what earlier cases and the refusals above it had left for the collector, and the two elements of the case's own input vector, which nothing uses after the call.
- **The fix.** The collector is run before the first reading (as `ended_once` already did), and the input vector is held until the second (`GC.@preserve`).
- **Shown.** With a collection forced inside the window: the case fails as CI did without either half (got 1, want 11), fails with only the first (want 3: the two inputs) and with only the second (want 14), and passes with both. `test_members_live.jl` passes as committed (26 of 26, Julia 1.13.5).
- The same pattern was fixed in the held-elements probe by #273. The other counting windows in this probe were read: `ended_once` settles first and keeps its inputs in use.

### 2026-12-25: the C++ type matrix with the positions that took no Julia value closed (#283)

- `docs/updates/CPP_TYPE_MATRIX.md` is the measurement on the tree that #282 merged: 393 cases, 360 work, 11 are handles, 3 take no plain Julia value, 4 are refused, 12 have nothing to pass or cannot be used, 3 are errors. No case is wrong and none kills the process. The record before had 392 cases with 334 working; registered 5.0.0 has 157 of 223 on its own probes.
- The 25 cases that moved are the positions #282 closed (a Julia real at a floating-point position, pairs and tuples, text, `std::vector<bool>`, variants of plain data) and what those types give back. One case was added (a wide string member, written) and one renamed.
- `docs/src/calling.md`: the by-value table said a `std::array<double, 2>` is the struct `array_double_2UL`. It is a tuple both ways, as the manual's own `std::array` section says, with the struct under `<name>_struct`.
- `CLAUDE.md`: two lines brought in step with the measurement (what the coverage tool reads of these libraries; a string inside an `optional`, which is read since members and containers were built).

Measured on Linux x86-64, Julia 1.13, clang 23 with libstdc++ 16, thunks compiled at load. Not measured: thunks compiled ahead of time, libc++.

### 2026-12-25: Julia values at the positions that still took none (#282)

Any real number at a C++ `float`/`double` parameter; a `Pair` or `Tuple` at `std::pair`/`std::tuple`; a `Ref` of a string at a `std::string&` the function writes; strings at vectors of string views, at `std::filesystem::path` and at wide and UTF strings, and back; `Vector{Bool}` and `BitVector` at `std::vector<bool>`; a plain-data `std::variant` and a fixed-extent `std::span` by value. Tests: `test_real_params*.jl`, `test_tuples*.jl`, `test_text_positions*.jl`, `test_value_elements*.jl`, `test_variant_layout.jl`, `test_variant_value_live.jl`.

### 2026-12-25: the C++ type matrix with the six gaps closed (#281)

`docs/updates/CPP_TYPE_MATRIX.md` records 392 cases, 334 working and 3 errors, against 323 and 5 that morning.

### 2026-12-25: Julia complex numbers at `std::complex`, and `std::array` members as tuples (#280)

A Julia `Complex` goes where C++ takes a `std::complex` by value, by reference, or as the element of a vector, list or span. A `std::array` member converts to its tuple and `setmember!` takes one. The manual's member and maker tables are corrected. Tests: `test_complex_members.jl`, `test_complex_members_live.jl`.

### 2026-12-25: a smart pointer at a reference to its object, and string streams by reference (#279)

A `shared_ptr`/`unique_ptr` passes where C++ takes `T&` or `const T&`. A lasting `std_ostringstream()` / `std_istringstream(x)` passes at a reference to its own class, and `std::ostringstream&` / `std::istringstream&` take a Julia `IO`. Tests: `test_taken_refs.jl`, `test_taken_refs_live.jl`.

### 2026-12-25: a container C++ cannot copy is held, ended and read in place (#278)

A returned `std::vector<std::unique_ptr<T>>`, and any type whose copy does not compile, is held by Julia and ended once instead of leaking; `RepliBuild.elements` reads it in place, also as a member. Reading such a member with `RepliBuild.member` is now an error where it gave raw bytes. Tests: `test_uncopyable.jl`, `test_uncopyable_live.jl`.

### 2026-12-25: the C++ type matrix measured again (#277)

`docs/updates/CPP_TYPE_MATRIX.md` records 392 cases, 323 working, against 223 and 157 for registered 5.0.0; the probes try Julia collections, views, streams, makers, members and the exception's class. Seven open findings are listed in CLAUDE.md.

### 2026-12-25: a rebuild keeps the package loadable (#276)

A package that has a wrapper keeps it through a rebuild: the new library, thunks, metadata and wrapper are written beside it and replace the old set together when `wrap` finishes. A failed build or wrap leaves the old set untouched. After `build` alone the new library waits for `wrap`, and `build` and `info` print where; `REPLIBUILD_REBUILD=inplace` restores the old behaviour for a script. Generated wrappers ask RepliBuild where their set is, so a process loading during the swap gets one complete set. Tests: `test_output_sets.jl`, `test_rebuild_keeps_live.jl`.

### 2026-12-25: a wrapper with thunks of another dialect loads (#275)

A package with compiled thunks keeps working across a dialect ABI change: its thunks library is not used, the wrapper compiles its thunks each time it loads and warns once, and wrapping it again makes loading fast. Before, it refused to load until wrapped again. Only dialects whose thunk conventions are unchanged are served (`JITManager.SERVED_DIALECTS`). Tests: `test_thunks_other_dialect.jl`, `test_thunks_other_dialect_live.jl`.

### 2026-12-24: overloads on containers are told apart by what they hold (#274)

- `Wrapper/Cpp/ContainersCpp.jl` (`_container_overload_positions`, `_container_beside`, `_container_part`): a sequence of objects no longer gives way to any `std::vector` array whatever its elements; the element types pick. A `Managed<X>` is an element or value wherever a held `X` is.
- `Runtime/CxxObjects.jl`: an object Julia holds goes to the overload of the C++ type it was built as. Fixed on the way: a `Ref` of a held container at a by-value position was read as the container itself, a wrong value with no error.
- `GeneratorCpp.jl`: an array whose bytes go to a `const char*` overload still takes its own C++ objects. `vector<unsigned char>&&` is its own overload beside another element type, and is still dropped beside its own `const&` twin.
- Tests: `test_container_overloads_live.jl` on the new fixture (every argument kind against every overload set, four neuterings each failing it); `test_containers.jl`, `test_vectors.jl` and `test_vectors_live.jl` extended, the last two for the method count of two array overloads.

#### Checked on re-wrapped copies of thirteen Hub packages

abseil, bullet3, Jolt, jsoncpp, llama.cpp, pugixml, re2, reactphysics3d, simdjson, spdlog, toml++ and yaml-cpp: every test result as on `main`. tinygltf: the three lines its deep test has about exactly this (two pin the old refusal, one is the broken marker for it) change as predicted, and with them edited the copy gives 142 passing and 2 broken.

#### Limits

- A concrete element type that matches no overload (`Vector{Int}` for `int`) is still a `MethodError`.
- Not run: the full unit and dev suites locally (CI runs them); AOT thunks on the new fixture (tinygltf's copy uses them).

### 2026-12-24: the held-elements probe settles the collector before it counts (#273)

- The probe takes a process-wide count of live C++ objects, reads a container in place, and expects the count unchanged. A model an earlier case left for the collector can be finalized between the two readings; the count then falls by that model's eight objects, which is the failure seen. Nothing was copied and nothing leaked: the count went down, not up.
- Both places in `test/held_elements_test/probe_held.jl` that take the count now run the collector first (`collected()`), so only this case's own objects move it.
- Test only; no source change. `test_held_elements_live.jl` passes locally (23 of 23, Julia 1.13.5). The failing cell's timing was not reproduced locally: the cause is read from the numbers in its log.

### 2026-12-24: an object of one class is refused where C++ takes another (#272)

- `src/Runtime/CxxClasses.jl` is the one place that decides; `JITManager.pointer_arg`, `CxxObjects._position_address` and by-value arguments ask it. Each wrapper lists its classes (`_RB_CLASSES`: C++ name, bases with offsets, bases it has no struct for), and a position with no Julia type carries the C++ name (`Ptr{Declared{:var"…"}}` where it was `Ptr{Opaque}`).
- **Refused**, as an `ArgumentError` out of line: an owning object (`Managed<X>`, a held object, a factory's object, a lasting string or container, a Julia-implemented object) and a `Ref` of another type, where the mismatch is certain. An object of the position's own class costs no check.
- **Still passes**: a raw `Ptr` of any element type, unadjusted, on both call paths. It is the caller's word, as `Ptr{Cvoid}` is, and Julia's own convention at a `ccall`; address arithmetic on a typed pointer keeps its type. Also an older wrapper, a class only declared, and a base nothing describes.
- A string object Julia holds (`std_string(…)`, a `CppString`) goes to `f(std::string&)` where it stands beside `f(const std::string&)`. Neither overload is dropped.
- **`RepliBuild.memberptr(x, path...)`** (new public name beside `member` and `setmember!`): the address of a member, typed as the wrapper's struct where it has one. A class held by value passes at its own methods and at pointer and reference positions; a reference member gives the address of what it refers to. Refused: a struct copied out of C++, a bitfield, a path through a container, a null pointer, a released object.
- Tests: `test_foreign_objects.jl`, `test_foreign_objects_live.jl` on `test/foreign_ref_test`; the members tests extended. Negative checks: the relation always unknown, names always equal, the object check returning 0, no class table, no string twins, no member type information.

#### Checked on re-wrapped copies of eight Hub packages

abseil, bullet3, Jolt, llama.cpp, pugixml, simdjson, spdlog and tinygltf: every test result is the same as on `main`, and none of their calls is newly refused. A first version of this change refused a typed pointer of another class and failed Jolt's test, which reaches the `BodyManager` held inside a `PhysicsSystem` by pointer arithmetic; that is what settled the raw-pointer rule above.

#### Limits

- C++'s implicit conversions (`padded_string` to its view) are not modelled: the error says to make the converted object and pass that.
- A raw typed `Ptr{Derived}` at a second base's `T*` passes unadjusted, as before; owning objects and `Ref`s are adjusted.
- A `const Base&` whose base has no struct in the wrapper (`const std::exception&`) still refuses a derived `Managed` object with a `MethodError`; the pointer form takes it.
- `member` on a reference member still reads its 8 raw bytes; `memberptr` is the way to what it refers to.
- One memory-growth check in `test_members_live.jl` read 40.03 MB against a 40 MB limit on Julia 1.14 with the new probe case. Growth levels off after the first rounds, so the check now warms up before measuring; that it is not a leak is a judgement from the curve, not a proof.
- Not run: the full unit and dev suites locally (CI runs them).

### 2026-12-24: a text argument is held until a returned `char*` is a Julia `String` (#271)

- The body is `s_c = cstring_arg(s); return (GC.@preserve s_c begin ptr = ccall(…); ptr == C_NULL ? nothing : Base.unsafe_string(ptr) end)`, through #270's `_within_call`, moved to `Wrapper/Utils/CStrings.jl` since both generators use it. `_text_arguments` decides what is held: every argument passed as a byte pointer. The `[wrap.varargs]` path uses the same helper; a string in the tail is first bound to a named copy.
- **No GC frame holds a root across the foreign call**, the rule a function that leaves by `longjmp` needs: `code_llvm` has no `gcframe` for `String`, `Ptr{UInt8}`, `Ptr{Cvoid}`, `Cstring` and integer arguments, for two strings, or for a pointer buffer beside a `String`, on Julia 1.13 and 1.14, also when the wrapper is inlined into a callback. `GC.@preserve` holds only what the `ccall` already roots. Shapes that had a frame before keep it at the same size.
- Every function that returns `char*` and takes a byte-pointer argument changes text; one with no such argument is byte for byte the same, and so is `<name>_ptr` apart from a docstring sentence.
- Tests: `test_cstring_return_live.jl` on `test/cstring_return_c_test` and `test/cstring_return_cpp_test` (child processes, 40 MB strings); `test_cstring_arg_roots.jl` asserts no frame on the new text; `test_longjmp_wrappers_live.jl` gains 200 jumps out of a function that returns text. With the fix neutered 30 of 54 live checks and 7 of 73 unit checks fail.

#### Checked on rebuilt copies of four Hub packages

| Package | Wrappers that change | Tests |
|:--|--:|:--|
| lua | 14 | `test_deep` 192 of 192, `test` 103 of 103 |
| sqlite | 22 | `test_deep` 138 of 138, `test` 121 of 121 |
| curl | 18 | `test_deep` 243 of 243, `test` 30 of 30 |
| wasm3 | 7 | `test_deep` 35 of 35, `test` 48 of 48 |

lua is the package whose deep test died in the collector when a wrapper once held a root across a call that `longjmp`s. Across the Hub about 157 of 453 plain-call `char*` wrappers change on a re-wrap (counted from the wrappers on disk).

#### Limits

- The same hole for a `char*` that points into an argument that is not text (`name(const struct rec*)` given `Ref(r)`, a buffer at a `void*`) is open and listed under Open problems; three million calls with a 64-byte record showed no wrong answer. Holding those too changes many getters.
- Not run: the full unit and dev suites locally (CI runs them).

### 2026-12-24: a return read through an address is read before the call's temporaries end (#270)

- One mechanism in `GeneratorCpp.jl` (`_within_call`, `_reference_body`) for the string, vector and fixed-array wrappers: the call, a kept Julia error thrown, the null check and the read, an out-vector written back, then the temporaries ended, all inside one `try` and one `GC.@preserve`. A call that throws still ends the temporaries.
- `Wrapper/Utils/CStrings.jl` (`_cstring_block`) does the same for a `char*` return through a thunk, the `[wrap.cstring_owned]` free included. Also fixed there: a `char*` into a `std::string_view` argument and a `const std::array&` into a tuple's own copy, which were read once the argument was no longer held.
- Only a function whose return is read through an address and whose call builds or holds something for an argument changes text. Re-wrapped with both generators on the same builds: `string_members`, `string_keep`, `vectors`, `stdarray` and `sret_inplace` fixtures are identical apart from timestamps; `text_views` changes in one function.
- Documented as the caller's lifetime to manage: `<name>_ptr`, a returned `std::string_view` struct, a `const int&` returned as `Ptr{Cint}`.
- Tests: `test_ref_returns.jl` (unit: the emitted order, run on stand-ins), `test_ref_returns_live.jl` on `test/ref_return_test` (dev, through the JIT and through AOT thunks, with an allocator that overwrites freed blocks). With the fix neutered 18 of 36 live checks fail. Julia 1.13 and 1.14.

#### In the Hub

Read off the wrappers on disk: seven affected functions, five in POCO Foundation (`Message::get` and `operator[]` among them) and two in Abseil. A POCO copy re-wrapped with this branch against the Hub's own build keeps its deep test result (86 of 95, 9 broken, as on `main`), and its wrapper differs in exactly those bodies.

#### Found on the way, not fixed here

On the plain-`ccall` path of both generators, a `char*` return that points into its own string argument is read when that argument is no longer rooted: `unsafe_string` allocates before it copies. The emitted lines over libc's `strchr` with a 3 MB string segfault. The fix is a `GC.@preserve` over the read that must give a `String` argument no GC frame (the rule for functions that `longjmp`), touches many C wrappers, and is its own change. It is listed under Open problems in `CLAUDE.md`.

#### Limits

- The open container pull requests add more returns of this kind (a container by `const&`, a view of elements returned over an argument); they take the same mechanism when this lands.
- Not run: the full unit and dev suites locally (CI runs them).

### 2026-12-23: graph mode, a class's owning type passes in a later library's functions (#269)

- The owner's `type_manifest.json` already recorded `managed`; `_apply_type_imports!` dropped it before the generator saw the entry. It is carried through now, with `managed_ref`: whether the owning type has the `Ref{X}` conversion a plain call's reference position needs (a class made with `new`), read off the owner's own wrapper text.
- The importer binds `const ManagedX = <owner>.ManagedX` in its import section, unless it binds that name already: then no alias and a `wrap:` line, and the class still passes, the signature spelling the owner's type in full. The importer never emits an owning type of its own for an imported class.
- `_managed_ref` and `_sig_owners` accept an imported class, in the function loop and in the overload prediction alike.
- A manifest without the new key behaves as before, so an owner wrapped earlier is not touched. A single-library wrapper is byte for byte the same.
- Tests: `test_cross_library_types.jl` (unit) and `test_cross_library_types_live.jl` on `test/xlib_test` (which gains `Tank` and `Keg`), on Julia 1.13 and 1.14; with the fix neutered 8 and 10 checks fail.

#### Checked on a rebuilt copy of the Hub's abseil

Every test result as on `main` (`test_deep` 73 of 89 with 16 broken, `test` 25 of 25). Re-wrapped against the Hub's own build, the wrappers differ in what this adds: for example `MutexLock(mu)` in the libraries after `synchronization` takes `Union{Ref{Mutex}, ManagedMutex}` where it took `Ref{Mutex}`, and those libraries bind `ManagedMutex` and `ManagedCrcCordState` to the owner's.

#### Limits

- A class with a release function that is not made with `new`: `const X&` still refuses its owning type, in a later library as in its own.
- Where `wrap` reports dropped duplicate methods, the line may show an internal mark in place of the owning type's name (by reading; the wrapper text is clean, and abseil's has none).
- #267 touches the same closure (`heap_owned`): keep both when the second of the two lands.
- Not run: the full unit and dev suites locally (CI runs them).

### 2026-12-23: views of elements take a Julia vector and come back as one (#268)

- Nominated by the name `span<…>` or by a record's declarations (a constructor from a pointer and a count, `data()`, `size()`); the compiler's answer decides, and a class that owns its elements is none. A view is an array's row: no new compiled function and no new convention (`Builder/OwnershipViews.jl`, `Runtime/CxxViews.jl`, `Wrapper/Cpp/ViewsCpp.jl`).
- A view of `const T` views a vector of exactly `T` in place and converts any other for the call. A view the library writes through takes only a `Vector{T}`, a `Memory{T}` or a contiguous view of one; anything else is an `ArgumentError`. A `std::span<T, N>` given another length is an `ArgumentError` before the call.
- Beside a `std::vector`, a pointer to the same elements, a list of initial values or a container at that position, the vector goes where it went before.

### 2026-12-23: a held container read in place, and containers that last (#268)

- `RepliBuild.elements` (new public name): an `AbstractVector`, `AbstractDict` or `AbstractSet` over the object, or a counted sequence (`Runtime/CxxElements.jl`).
- Two more functions on each container row: `ctrdata` (the count, and the address where the elements are contiguous) and `ctrfind` (the type's own `find`). `CONTAINER_VERSION` is 2; a library built at 1 is still served.
- One maker per carried type (`Wrapper/Cpp/MakersCpp.jl`), named as the string and stream makers are; two types with one name get neither, with a `wrap:` line.
- A container returned by a reference that is not `const` is described too.

### 2026-12-24: a view of characters comes back as text (#268)

- A function returning a type the build calls a view of characters (`std::string_view`, fmt's, a library's own) by value or by `const&` returns a `String`, read by a function the unit compiles from the type's own `data()` and `size()` (`replibuild_own_viewread_<n>`), inside the call, before any temporary it may point into ends. View rows get a convention number (`VIEW_VERSION` 2); a library built before keeps returning the struct, with a line saying to rebuild.
- A data member of such a type reads as a `String` through `RepliBuild.member` and `held.field`; `setmember!` on one is refused (the view would point at Julia's characters after the call).
- Merged in: the fix for #265's CI reds, through #266.

### 2026-12-24: the stack's reference returns are read before the call's temporaries end (#268)

- #270 is merged into this branch (its `_within_call`), and the returns this stack adds go through it: a container by `const&` (a map, set or list returned over its own argument crashed, an optional gave wrong text), a view of elements over an argument (wrong values), and a view of characters, which was inside the call already but read before a kept Julia error was thrown.
- Only a function with such a return and an argument built for the call changes text: six of eight fixtures re-wrap byte for byte.
- `test_ref_returns_live.jl` gains six probes (JIT and AOT), each negative-checked. At this tip: 2,852 of 2,852 in a grouped pass of 15 unit files, 1,143 of 1,143 in a grouped pass of 13 dev files. No Hub package was re-wrapped for this change.

#### Tests

`test_element_views.jl`, `test_held_elements.jl` (unit); `test_element_views_live.jl`, `test_held_elements_live.jl` (dev). On the merged branch: the pkg suite, 2,202 of 2,202 in a grouped pass of eleven unit files, 614 of 614 in a grouped pass of seven dev files (Julia 1.13); each half's own files on 1.14.0-beta1 before the merge. Negative checks: caching a container's address reads freed memory; the "is it a view" refusal neutered accepts a class that owns its elements.

#### Checked on rebuilt copies of ten Hub packages

abseil, Jolt, jsoncpp, llama.cpp, pugixml, re2, reactphysics3d, tinygltf, toml++ and yaml-cpp, in the same directories as #266's check. Every result is the same as on #266 except abseil's deep test, whose broken check for a Julia vector at `absl::Span<char>` passes. Rebuild times did not grow.

With text views, checked on six copies on a scratch branch that merges every open pull request: llama.cpp and pugixml keep their results; abseil's `Status::message()` returns `"bad thing"`; a Julia spdlog sink reads `RepliBuild.member(msg, :payload)` as `"hello from spdlog"`; the new reds in abseil, simdjson and toml++ are Hub tests that decode a returned `string_view` by its fields. At this tip: the pkg suite, 3,213 of 3,213 in a grouped pass of 18 unit files and 1,278 of 1,278 in a grouped pass of 16 dev files.

Called from Julia on the copies:
- abseil: `CopyCordToSpan(cord, buf)` with a `Vector{UInt8}` fills it with `"hello world"`; a range there is refused.
- tinygltf: `elements(model, :nodes)` and a node's `translation` read in place, `tr[2] = 20.0` seen by `member`; a buffer's bytes summed with no allocation; `elements(prim, :attributes)["POSITION"]`; `std_vector_double([1.0, 2.0])` assigned to a member.

#### Limits

- Views of elements: one by a reference that is not `const`, one returned by reference, and one that is a data member are not carried. `std::span<T, N>` by value is the refusal it was. `std::span<const char>` and `absl::Span<const char>` take bytes, not a `String`.
- Views of characters: one inside a container (`std::vector<std::string_view>`, a map key) is still its struct, and so is one handed directly to a Julia function by a `std::function` or a virtual function.
- An address the wrapper hands back unread (`<name>_ptr`, `<name>_struct`, a `T&` or `T*` container, a returned stream) is not good after the call when it points into an argument made from a Julia value. `span<const T>` beside `span<T>` as overloads: a vector goes to neither.
- Read in place: no writing or inserting a map's entry; no maker for an optional, a variant or a tuple; a container type that appears only as a returned `T*` stays `Ptr{Cvoid}`; a loop over a map, set or list reads its values once at the start.
- A maker's name carries the element type's full C++ name and can be very long (tinygltf's vector of `nlohmann::basic_json<…>`).
- Not run: the full unit and dev suites locally (CI runs them), graph mode beyond abseil, libc++.

### 2026-12-23: a C++ class's virtual functions implemented in Julia (#267)

- **Build** (`Builder/OverrideUnit.jl`, beside the forced unit, so one more compile and no extra link): per class a subclass whose overrides call a C function pointer held in the object, or the class's own version where there is none; one function per constructor call; a deleter. The library's compiler lays out the object and its vtable. A library that does not link with the unit is linked without it.
- **Smart pointers**: for each `std::shared_ptr<B>` or `std::unique_ptr<B>` a function, member or constructor takes and each implementable class that is `B` or derives from it, a maker. A `shared_ptr` gets the subclass's own delete; a `unique_ptr` is refused where `B`'s destructor is not virtual. The ownership unit now also describes a smart pointer the library takes only by reference.
- **The class's own version**: `<Class>_<f>_base` for every overridable function that is not pure, protected ones included; not exported, named in the owning type's docstring.
- **Wrapper** (`Wrapper/Cpp/VirtualOverrides.jl`): one plain C function per signature, one description per class, a `Managed<X>` with one more field. **Runtime**: `Runtime/CxxOverrides.jl`; `JITManager` keeps an error for the running call (`KeptError`).
- Tests: `test_virtual_overrides.jl` (unit), `test_virtual_overrides_live.jl` on `test/virtual_override_test` (dev: a last owner dropped on a library thread, collections while the library holds the object, destruction counters), both on Julia 1.13 and 1.14.

#### Checked on rebuilt copies of seven Hub packages

| Package | Result |
|:--|:--|
| llama.cpp, pugixml, reactphysics3d, spdlog, yaml-cpp | every test result as on `main` |
| bullet3 | `test.jl` counts compiled sources: 157 with the new unit, where it pins 156 |
| POCO (a graph) | its broken check that nothing makes a Julia `Runnable` passes |

Called from Julia on the POCO copy: a `ManagedRunnable(run = f)` started on 50 `Poco::Thread`s and joined each time; an error thrown by the Julia function on a POCO thread came back as that error. On reactphysics3d: an event listener, a raycast callback and an allocator.

#### Limits

- **spdlog on this base has no implementable sink a logger can take**: its forced and ownership units fall away on `main`, which #259 fixes. Merged with #259 in a scratch clone, a Julia sink given to a `logger` received `(3, "hello from spdlog")`, its flush ran once and its functions were released once.
- A virtual function that returns a smart pointer (`clone()` returning a `unique_ptr`) is not a Julia function, and a pure one refuses its class.
- `std::unique_ptr<B>&&` has no way in; a `unique_ptr` with a deleter of its own is not made.
- A container of smart pointers (a vector or a list of initial values of Julia-implemented objects) is not made from Julia.
- A plain `Managed` object at a `const std::shared_ptr<B>&` is refused; `RepliBuild.shared(x)` passes.
- Virtual operators get no `_base` function.
- Not run: the full unit and dev suites locally (CI runs them), libc++.

### 2026-12-23: the members of a live C++ object are read and written as Julia values (#266)

- The ownership unit gives every type a data member of a library record holds by value (a container, a string, a smart pointer, an atomic) a row: a type some function already names keeps its row, any other gets one filed only under `ownership.members`. New compiled functions: `cellload`/`cellstore` for an atomic, `settext` for a string, `setobj` for an array; containers use the existing assign function.
- The parser records per member `readonly` (`const` or reference, read off the DIE chain), `nontrivial` and `type_scope`. They take no part in which definition of a type is kept.
- The wrapper writes one `CxxObjects.members(::Type{T})` method per record that needs one. `MEMBER_VERSION` equals `CxxMembers.CONVENTION`, and another version is refused by name at wrap.
- If the members' headers cost a call its row, or the relink fails, the unit is made again without members: a member never costs a call.
- Tests: `test_members.jl` (unit), `test_members_live.jl` on `test/members_test` (dev), both on Julia 1.13 and 1.14.

#### Checked on rebuilt copies of ten Hub packages

abseil (a graph), Jolt, jsoncpp, llama.cpp, pugixml, re2, reactphysics3d, tinygltf, toml++ and yaml-cpp, rebuilt and tested in the same directories as #265's check. Every result is the same as on #265 except tinygltf's deep test, whose helpers decode a vector member's 24 bytes by hand: `member(model, :meshes)` is a `Vector` now, and its `@test_broken … isa AbstractVector` passes. On that copy, called from Julia: mesh, node and buffer members, a `Dict` of attributes, and `setmember!` of a string and of a vector of strings.

| Package | Rows in the unit, before | after | Unit compile, before | after | Rebuild, before | after |
|:--|--:|--:|--:|--:|--:|--:|
| Jolt | 365 | 389 | 2.7 s | 2.7 s | 807 s | 795 s |
| llama.cpp | 40 | 286 | 3.4 s | 6.6 s | 1491 s | 1512 s |
| tinygltf | 26 | 83 | 1.0 s | 1.5 s | | |
| yaml-cpp | 20 | 48 | 0.8 s | 1.0 s | | |

#### Limits

- The metadata has no access for data members, so a private member is read and written like a public one.
- A struct with only plain members gets no line (so such libraries do not move), and a `char name[16]` in one is refused by `setmember!`.
- A wrapper from before this does not know which plain members are `const`: rebuild before writing.
- `shared_ptr<const std::string>` reads as `Ptr{Cvoid}`.
- A `std::function` member is not read or written.
- The relink retry without members has not been exercised by any package or fixture; the header case is live-tested.
- Not run: the full unit and dev suites locally (CI runs them), libc++.

### 2026-12-23: C++ containers cross as Julia collections (#265)

- Sequences, sets, maps, multimaps, `std::optional`, `std::variant`, and pairs and tuples inside them, are Julia `Vector`, `Set`, `Dict`, `Union{T, Nothing}`, the held alternative, `Pair` and `Tuple`, at parameters (by value and by reference, out-parameters included) and returns, nested to any depth, for standard types and a library's own.
- A vector of class objects is a `Vector` of held objects; an enum element is the wrapper's enum, in existing vectors too.
- A changed return keeps its old form under `<name>_held` or `<name>_ptr`.
- Tests: `test_containers.jl`, `test_containers_live.jl`.

### 2026-12-23: ref-qualified members, constructor templates, hidden friends, and one bad member of a template (#264)

- A member with a ref-qualifier is forced like any other; of a `const&` / `&&` pair the wrapper calls the `const&` one.
- `[types] instantiate` accepts a ref-qualifier after a parameter list, a constructor template's instance as `ns::C::C(params)`, and a hidden friend as a function of its namespace.
- A member of a `[types] templates` specialization that does not compile is dropped alone with its reason.
- A class declared in a source file is found through a named header that also declares it.
- Tests: `test_member_gaps_live.jl`, `test_partial_templates_live.jl`, `test_source_declared_live.jl`.

### 2026-12-23: a C++ exception arrives with its class and its object (#263)

- `CxxException` carries `type` (the dynamic class) and the thrown object; `RepliBuild.exception_object(e, T)` gives it as a class of the wrapper, so the library's own members can be called on it. `showerror` prints the class.
- libJLCS keeps the exception at its catch site and gains four C API functions. Dialect ABI 4, libJLCS 4.0.0: a new published library is needed, and compiled thunk libraries are wrapped again.
- Tests: `test_exceptions.jl`, `test_exceptions_live.jl`.

### 2026-12-23: a stream parameter takes a Julia IO (#262)

- `std::ostream&` takes any `IO` (written when the call returns); `std::istream&` takes an `IO`, a `String` or bytes.
- A constructor refuses a Julia `IO` and takes a lasting stream from the module's `std_ostringstream()` / `std_istringstream(text)`; `take!` reads an output one.
- An `operator<<` or `>>` that returns the stream it was given returns the caller's `IO`.
- Tests: `test_streams.jl`, `test_streams_live.jl`.

### 2026-12-23: a list of initial values takes a Julia vector or tuple (#261)

- A `std::initializer_list<T>` parameter (by value, `const&`, `&&`) takes an `AbstractVector` or a `Tuple`, nested to any depth; elements are plain data, `std::complex`, `std::string`, or copies of any class the build can copy and end, each ended after the call.
- Beside an overload that takes a Julia vector at the position, a tuple picks the list.
- The design for mapping the remaining containers is `docs/updates/CONTAINER_MAPPING.md`; this is its first step.
- Tests: `test_init_list.jl`, `test_init_list_live.jl`.

### 2026-12-23: a graph recipe states templates and header-only functions per library (#260)

- `[graph.types.<target>]` carries `templates`, `template_headers`, `records` and `instantiate` for one library of a `[graph]` project, with the meaning they have under `[types]` in a plain recipe.
- A top-level `[types]` with entries in a graph recipe is an error for every key (before: an error for `instantiate`, silence for `templates` and `records`).
- A template instance the build made is no longer taken for a type private to a source file, so a dependent library imports it instead of emitting its own.
- Tests: `test_graph_types.jl`, `test_graph_types_live.jl`.

### 2026-12-23: one row or one header no longer costs a library its generated units (#259)

- The forced unit tries default-argument, `new` and delete rows alone when a compile error names no row (a defaulted copy constructor over a move-only element; a protected destructor under `delete`), as it did constructors and members, instead of skipping every row.
- A header that defines the library's own functions and does not compile by itself (an `-inl.h` compiled once into the library) is judged in the unit's own include block, in the forced and the ownership unit, instead of being kept and the unit refused whole.
- Headers are asked alone only when the include block does not compile; the error reported for a row is an `error:` line.
- Found on the Hub's spdlog, which had no forced rows and no ownership types. Tests: `test_heap_row_alone_live.jl`, `test_inl_header_live.jl`, `test_forced_unit_definitions.jl`.

### 2026-12-23: Base can read and write arrays of over-aligned records (#258)

- `reinterpret(UInt8, v)` of an array of a record declared `@over_aligned` was a `MethodError`, and above 16 bytes `write`, `read!`, `unsafe_copyto!` and reads through `pointer(v)` could be an `ArgumentError`. A conversion to a pointer of another element type, and `pointer` of an array or `Memory` of the record, are now Base's own and unchecked; a position that takes the record is checked as before.
- Found on the Hub's boostmultiprecision (11 deep-test checks). Test: `test_over_aligned_records.jl`.

### 2026-12-22: llvmcall is opt-in for every language (#257)

`[link] enable_lto` defaults to `false` for C as it did for C++, and `scaffold_package` writes `false`. A C recipe written by hand without the line is a `ccall` wrapper after a rebuild. The whole-module check refuses a library it cannot open. No wired test or dev fixture exercises llvmcall. Tests: the edited unit files, `fixture:c_test`.

### 2026-12-22: one reading of a metadata number (#257)

`_metadata_int` replaces thirteen copies of the hex-or-decimal parse; `PackageRegistry` uses `Compiler._get_git_head`. No generated output changes. Tests: `test_metadata_int.jl`.

## v5.0.0 (2026-12-20)

Version 4.6.0 → 5.0.0; Julia compat `1.13` (CI tests 1.13 and 1.14). Julia
1.12 stays on the 4.5 line.

Everything merged since 4.6.0, #140 to #253.

The first part (#140 to #175) is what was merged up to #167, what the
release branch adds (#168), the fix for the one defect the Windows run of
the release commit found (#170), `std::string` under libc++, which is
Windows (#174), and a build that no longer loads the library it built
(#175), which is the fix for what #174 broke on Linux before any release
had it.

The later work (#176 to #253) is mostly C++. The standard library's types
cross as Julia values: a Julia function for `std::function`, text for
`std::string_view` and for string members, a Julia `Vector` for
`std::vector`, a tuple for `std::array`. A class is made from Julia with
`new`, a held smart pointer passes as its pointee, and types that share a
bare name are keyed by scope. A run of fixes decides which C++ function a
Julia method calls: `const` twins, overload sets that collapse, a member
beside a static, names that differ in underscores, virtual members with
record signatures. Graph mode builds a project's own code generators, runs
the generated units for every library and loads libraries from a run tree,
work driven by CERN ROOT. Two recipe keys replace hand-written shim files,
three C wrappers were audited, the LLVM floor is 22, the wrapper-load path
is precompiled, Windows x86-64 and Linux AArch64 are paused, and `src/` is
reorganised by moves that change no behaviour.

The last three (#251 to #253) were merged after the release pass, and come
from its six red Hub packages: an `exclude_symbols` pattern is matched on a
function's own name, graph mode builds a library of globals and keeps its
libraries' generated functions and module names apart, and a Julia string
reaches the `std::string` overload where a `const char*` one stands beside
it.

**Why 5.0.0.** This release was slated as 4.6.1 on 2026-11-29 and not
registered then. The support page allows only a major release to change
what a `replibuild.toml` that worked before does, and two recipe lines that
wrapped on 4.6.0 are refused now: `"Any"` in `[wrap.varargs]` (#185), which
passed the Julia object's address, and an `exclude_symbols` pattern written
for the return type printed in front of a function template's name, which
matches nothing now that a pattern is matched on the function's own name
(#251). How RepliBuild is called does not
change: the exported names, their methods and their keyword arguments are
those of 4.6.0. Wrappers change too:

- A Julia `String` at a `char*` that is not `const` is refused (#140 to
  #175).
- A small C struct whose padding Julia's alignment already makes loses its
  padding fields (#164).
- C++ functions return and accept different Julia types. Each is under
  "Names and return types that change" below.

**Calls that were wrong with no error (#140 to #175).** Each of these is in
registered 4.6.0:

- **C through `ccall`:** a record of 16 bytes or less with padding beside a
  `float` or a `double`, passed or returned by value on x86-64 SysV, went in
  the wrong registers. #161 refuses the crossing, and #164 makes it right
  where Julia's own alignment makes the gap, by leaving the padding field
  out. A named union by value had no check at all (#161).
- **C++ plain calls:** the same record through a `noexcept` function, and
  any record by value through a variadic function (#166).
- **The dialect:** a register-class record longer than its registers was
  stored past its stack slot in the thunk, onto a saved register of the
  caller (#163). The fix is in libJLCS and is published as 3.0.2 (#168).
- **C++ accessors:** a byte blob's getter read a dead stack slot from
  compiled code, and gave the right value at top level, where every check had
  run (#165); a bitfield record's member getter loaded from an array nothing
  held (#167).
- **C++ by-value returns:** `std::vector<bool>` was built 40 bytes long in a
  24-byte buffer, and `std::unique_ptr<T[]>` came back in a register where
  C++ uses a hidden pointer (#147).
- **C++ layouts:** a member typed by a library record or enum named like a
  Julia type (`NTuple`, `Ptr`) was a field of Base's type, and an array of a
  library record named like a C type was laid out as that C type in a thunk
  (#165).
- **A thread-local global** was the first calling thread's instance on every
  thread (#143).
- **A function named like its struct** took the struct's field-constructor
  calls (#142).
- **A Julia string at a `char*` the function writes into** was changed in
  place, a literal included (#145).

**Found by the Windows run of the release commit (#170).** A library struct
or enum named like one of Julia's number types (`Float64`, `UInt32`, `Int16`)
kept its name in a C wrapper, and a struct that held one was laid out as if
the member were Julia's type: the wrong size, and the wrong offset for every
member after it, with no error. It is `c_Float64` now. The defect is on every
host and shows where the library's type is not the size of Julia's, which is
why the same fuzzer seeds were clean on Linux. One Hub package has such a
type, bullet3 (`btConvexHullInternal::Int128`; what moves is listed under
"What a package needs" below). #170 read the 31 Hub metadata files on the
Windows box, which do not include it.

**Wrappers that did not load (#140 to #175).** A library whose parameters,
enumerators, enums, records or members are named with Julia's keywords,
Base's names, the wrapper's own names or the names the generators make up
(#159, #160, #165).
`test/tools/abi_fuzz.jl --ident` on seeds 1 to 120, as C and as C++, has no
failing check; on registered 4.6.0, 39 of 60 C units and 37 of 60 C++ units
of seeds 1 to 60 did not load.

**Calls that were wrong with no error (#176 to #249).** The library each was
found on is in parentheses, where its entry names one:

- **The wrong C++ function ran:**
  - of a `const` member and its twin that is not `const`, the wrapper bound
    the `const` one, so `operator[]` on a map-like class never added an
    entry from Julia (#188); the same in three more shapes, a pair of member
    function templates (yaml-cpp's `operator[]<Key>`), a class parameter by
    value beside by `const&` (nlohmann/json) and a pair returning two
    different records (toml++'s `begin()`) (#220);
  - `flush()` and `flush_()` shared one Julia name, and with equal
    signatures the wrapper kept the helper (spdlog, 11 pairs) (#217);
  - an untyped object handle went to a static member of the same name whose
    `std::string` position also took `Ptr{Cvoid}` (POCO's `match`), and of
    two overloads that both relaxed to `::Any` and read the argument as
    different types one was kept (tinygltf's `Value(const Array&)` beside
    `Value(const Object&)`) (#218);
  - `[wrap.rename]` giving members of different classes one name left a
    single `f(this::Any)`, which ran one class's member on every class's
    objects (#221);
  - a default-argument entry point, or a `new` row that leaves arguments
    out, was kept whenever it compiled, also where another overload took the
    call by an implicit conversion (Imath's
    `half(FromBitsTag, unsigned short)` as `half(float)`, tinygltf's
    `Value(const unsigned char*, size_t)` as `Value(bool)`) (#215);
  - a virtual member that takes or returns a class by value was called by
    symbol, so through a base pointer the base's function ran on a derived
    object (#219);
  - a member function and a static function of one name that return the
    same kind of thing: the static overload was lost with no message (#191).
- **The wrong bytes were read:**
  - a held `std::shared_ptr<T>` or `std::unique_ptr<T>` was accepted where
    C++ takes a `T`, and the call read the smart pointer's bytes as the
    object (#216);
  - `X*&` and `X* const&` were typed as a reference to the object, so the
    correct argument was refused and an object given there was read as a
    pointer (#213);
  - `"Any"` in `[wrap.varargs]` passed the Julia object's address (lua's
    `lua_pushfstring` with `%p`), and a header-only enum read `-1` as
    `4294967295` (#185);
  - a function whose body has a local class with member functions, or a
    lambda, could be wrapped without its DWARF parameters and described
    from its demangled name, with `arg1`, `arg2` and `Any` for a record by
    value: 59 functions on seven of the Hub's C++ libraries, and the
    parameter names of 149 more (#178).
- **Memory:**
  - a Julia `String` at a `const std::string&` is a temporary the wrapper
    ends at return, so a function that keeps a view of it was left with
    freed memory (#222);
  - a class whose inline members are defined in a second header (yaml-cpp's
    `Node`) made the build drop the whole ownership unit, so nothing the
    library returned by value was ever ended (#236);
  - an instance of a library class template listed in `[types] templates`,
    returned by value, was never ended (#231), and a `std::basic_string`
    with its own allocator returned by value came back as its bytes, and
    what it owned was never freed (#183).
- **The process ended, or a read raised:**
  - a record aligned to 16 bytes or more, as a field of a caller's own
    struct, could reach the library misplaced for its aligned stores
    (xxHash's `XXH3_state_t` at 64; at 16, Jolt's `Vec3` and box2d3's
    `b2Vec2W`) (#203, #207);
  - a library that replaces Julia's signal handlers when it is opened (CERN
    ROOT's `libCore`) ended the process at the first collection with more
    than one thread, or at exit (#199);
  - a byte blob's accessors named the vtable pointer `:_vptr$Base`, which
    Julia reads as a call of `$`, so any member of a polymorphic blob raised
    `UndefVarError` (concurrencpp, llama.cpp) (#228).

**Wrappers and builds that were refused (#176 to #253).**

- A member function and a static function of one name, where one of them
  defines two Julia functions: the duplicate-method guard refused ROOT's
  `libCore` wrapper, about 190,000 lines, for `TDataType::GetTypeName`
  (#191).
- A class whose base shares its short name (`nlohmann::detail::exception`,
  derived from `std::exception`): the wrap was refused for a method defined
  twice (#209).
- A function returning a `std::vector` iterator by value: the `*` inside the
  iterator's template arguments was read as a pointer return, the call was
  left typed `Any`, and the module was refused (#212).
- `X*&` with a pointee nested in a class named an undefined type, and the
  wrapper did not load (ReactPhysics3D) (#213).
- A variadic member of a class template put `Ptr{TVectorT<double>}` into a
  `@ccall` type position, and the text did not parse (ROOT's Matrix) (#197).
- A library's own class template listed in `[types] templates` had its
  destructor written into the thunk module twice, and every thunked call of
  the library failed with "JIT not initialized" (#210).
- `[types] instantiate` refused every entry whose type names `std::string`,
  under libstdc++, as "a virtual member function" (#208), and an entry in
  namespace `std` was compiled, linked and then dropped with no message
  (#223).
- An `exclude_symbols` pattern naming a member only the build's unit would
  define stopped the wrap as "matched nothing" (#233).
- Two `std::function` types that differ only by `&` have one Julia name, and
  the wrapper defined its maker and its call method twice; such a name now
  defines neither, and `wrap` says so (#180).
- In graph mode: a generated source whose step runs one of the project's own
  programs or reads one of its libraries (#190, #193), a name several types
  share in one library (#192), a member whose type one library only declares
  (#198), and a target not named `lib<target>.so` or with nothing to call
  (#211). A library that exports globals and no function stopped the build
  as an empty surface, and a library named like a type its wrapper binds
  (target `log_entry`, class `LogEntry`) was refused at wrap with advice no
  graph recipe can follow (#252).
- A Julia `String` where one C++ name has a `const char*` overload and a
  `std::string` overload at one position, and a third overload (an enum, an
  integer) makes that position strict, was an ambiguous `MethodError`:
  jsoncpp's `Value(p, "text")`, and 11 overload sets in 6 Hub packages
  (#253).

**Added (#140 to #175):**

- **C++ ownership.** An object that has to be ended is held where C++ built
  it, ended once by its own destructor, and copied only by its own copy
  constructor; the build's compiler says which types those are (#153, #156).
- **Thread-local globals** are read through an accessor the build compiles
  (#143).
- **Two tools:** `test/tools/hub_sweep.jl`, the Hub sweep as one command
  (#141), and `test/tools/cpp_type_matrix.jl`, which measures what a wrapper
  can make, pass and read back for the C++ standard library's types (#146,
  #148, #149).
- **The manual** says what is stable, a C library built from source and
  called through plain calls (#157); its Set up page matches 4.6's toolchain
  (#151); and `long double` has a section (#145).

**Added for C++ (#176 to #249):**

- **`std::function`.** A parameter taking one by value, by `const&` or by
  `&&` takes a Julia function, which the library may keep. A Julia error
  becomes a C++ exception and comes back as the error it was, or is kept
  where C++ cannot throw (`noexcept`, a library thread). One returned by
  value, refused until now, is built in the caller's buffer, held, and
  called with call syntax; an empty one is a `CxxException` naming
  `bad_function_call`. While C++ holds a Julia function, thunk calls are
  collection-safe (#177). A `std::string` in the call is a Julia `String`
  both ways: the convention number is 2, and a library built at 1 keeps
  working without a rebuild (#180).
- **Text.** `std::string_view`, and a library's own view type, take a Julia
  `String` over the string's own bytes; a `std::basic_string` with its own
  allocator takes and returns one; a `const std::string&` return is a
  `String` (#183). A `std::string` member reads as a `String` from the
  object in place, and `RepliBuild.member(x, :a, :b)` reads C++'s `x.a.b`
  (#182). Where C++ deletes the overload taking a temporary, a Julia string
  is an `ArgumentError`, and each module's `std_string(text)` makes a
  `std::string` that lives until Julia releases it (#222). `std::string` is
  text under `-Xclang -fno-use-ctor-homing` (#229).
- **Arrays.** A Julia vector where C++ takes, fills or returns a
  `std::vector` of numbers, enums, pointers, plain structs, such vectors or
  `std::string`; a `std::vector<T>&` is copied in and written back (#186).
  `std::array<T, N>` is an `NTuple`, alone, nested, and as the element of a
  vector (#189).
- **Objects.** `ManagedX(args...)` makes an object with `new`, through the
  class's own `operator new`, and owns it; a class the compiler calls plain
  data stays a Julia value (#202). A held smart pointer passes as the object
  it points at, and `RepliBuild.pointee(x)` gives its typed address (#216).
  A reference to a base class takes an object of a derived class, a base
  that is not at offset 0 reached by its static offset (#226). A record
  aligned to 16 bytes or more is declared to `RepliBuild.AlignedRecords`: a
  misaligned address is an `ArgumentError` before the library runs, and
  above 16 `Ref(x)`, `Ref{T}()` and `Ref{T}(x)` are storage at the record's
  alignment (#203, #207). Two more by-value objects are copied and ended:
  an instance of a `[types] templates` class template, and a class whose
  copy constructor the library never emitted (#231).
- **Dispatch.** A member function and a static function of one name are
  both methods of one Julia function (#191). A virtual member that takes or
  returns a class by value is called through a function the forced unit
  compiles, which C++ dispatches, a pure one included (#219). A static
  member called with its default arguments left out is a call of its own
  (#200).
- **Types.** Records and enums whose bare name has two or more shapes over
  two or more known scopes are keyed `<scope>::<name>`, with the old names
  bound and exported; an unnamed enum inside a class gives `<Class>_<name>`
  constants, and `<name>` where it has one value across classes (#195). A
  typedef with no target is `void` (#229). Two more records cross by value:
  one with a base or member templated on a `const` type, and one holding an
  enum that is only declared (#230). A polymorphic byte blob is readable,
  and a C++20 coroutine's frame type is not wrapped (#228). A function with
  a local class or a lambda keeps its DWARF parameters (#178).
- **The generated units reach more of a header:** inline members defined in
  another header than their class (#236), inline members whose symbols carry
  an ABI tag (#224), a plain overload beside a function template of its name
  (#214), `always_inline` constructors and an override the debug information
  does not mark `virtual` (#233), inline constructors of a class template
  specialised on an enumerator (#232), and names the in-process demangler
  refuses, read through `llvm-cxxfilt` (#225). A row that needs a symbol
  defined nowhere is skipped alone, before the relink, where it used to cost
  the library its whole forced unit (#200), and a shorter call is kept only
  where the probe unit's IR shows it calling its own member (#215).
- **Messages.** The `long double` refusal names the type and the position,
  and a failed ahead-of-time thunk stage is reported once with its reason
  (#227).

**C wrappers (#185),** from an audit of lua, cjson and libvterm:
`[wrap.varargs]` refuses `"Any"`; `member_offset` and `STRUCT_OFFSETS` know
a member by the struct's field name as well as its C name; a parameter of a
bit-flag enum takes any integer, range-checked; a header-only enum reads a
negative value as negative; the constants of anonymous enums are bound; and
the generated text is laid out evenly, with the parsed code equal on 14
regenerated wrappers.

**Recipe keys:**

- **`[types] instantiate`** (#176): functions the build compiles from the
  headers, one C++ spelling per entry, an entry that cannot be compiled
  being a build error naming it. Measured on boostmath: the 133-line shim
  deleted and the same 90 functions bound. It takes a function whose type
  names `std::string` (#208), a function beside a function template of its
  name (#214), and a function in namespace `std`; an entry that ends up
  uncalled is named in the build or wrap output (#223).
- **`[compile] header_sources`** (#176): headers that define functions,
  compiled once as a unit of their own and included by no other generated
  file. Measured on clipper2: `src/export_tu.cpp` deleted, 5 more functions
  and none fewer.
- **`[graph] project_targets`** (#201): targets of the project's own build,
  which `build` checks against the configured graph and makes with
  `ninja <targets>` in the project's build tree, for files a library reads
  at run time that no generator step needs.
- **`[wrap.varargs]`** refuses `"Any"` and says to use `"Ptr{Cvoid}"`
  (#185).
- **`[types] templates`**: the members an entry instantiates are exported
  under `visibility = "hidden"`, imath going from 189 wrapped functions to
  952 (#235); only containers get a method table, so a library's own class
  template listed there no longer breaks its thunk module (#210); an
  instance is named for ownership, and for its `new` rows and owning type,
  through `[types] template_headers` (#231, #235).
- **`[types] records`**: the build asks the compiler which type each entry
  names, so an alias or a differently spelled template-id is no longer
  reported as having no definition (#223).
- **`[wrap] exclude_symbols`**: a pattern naming a member only the build's
  unit would define counts as a match (#233). A pattern is matched on a C++
  function's own name and parameters, never on the return type a demangler
  prints in front of a function template's name: a pattern for a namespace
  takes what is declared in it, its function templates included, and no
  function that only returns one of its types. One written for the return
  type in front matches nothing, and the error says so (#251).
- **`[wrap] shim_headers`**: where the build cannot know which header
  defines a class's inline members, the skip reason says to name it there
  (#236).

**Graph mode (CMake projects):**

- **Generators.** The project's own build makes the tools a generator step
  runs and the libraries it reads, and nothing else, before the steps run
  (#190); an object file that build makes on the way to a tool is no refusal
  (#193).
- **Generated units.** Every C++ library of a `[graph]` project gets the
  units a single library gets: inline constructors and members, default
  arguments, ownership, the standard library's types, thread-local
  accessors (#196).
- **The run tree.** On Linux a graph library is loaded from `<output>/run/`,
  laid out as the project's build tree with each library a hard link of
  RepliBuild's file, so a library that finds files by its own location
  finds them (#194). The place is the target's own artifact, `OUTPUT_NAME`
  and versioned files included, and a library whose sources compile to no
  function is built and loaded for its dependents and gets no wrapper
  (#211).
- **`[graph] project_targets`** has the project's own build make targets no
  generator step needs (#201).
- **Types across libraries.** A name marked `conflict` on either side is
  neither imported nor an error (#192); a member whose type one library only
  declares is an unknown size, not a second layout (#198); a split name and
  its bare twin in an earlier library are one type (#195).
- **Also found there:** a variadic member of a class template no longer
  refuses its whole wrapper (#197), and Julia's signal handlers are kept
  across a library's open (#199).
- **A library of globals** (Abseil's `log_internal_nullguard`, three
  constants and no function) builds and gets a wrapper of their accessors.
  For a single library an empty function list is still an error (#252).
- **Generated functions keep to their library.** A constructor with no
  symbol of its own, bound through a whole call, is left to the linked
  library that made the call. And each C++ library numbers the rows of its
  generated unit in a range of its own: numbered from zero in every library,
  two libraries gave one symbol name to two functions (Abseil's
  `replibuild_new::n0()` was the constructor of five classes in eight
  libraries), and the later library's was dropped as bound earlier. An
  existing graph relinks and re-extracts its second and later C++ libraries
  once (#252).
- **Module names.** A library whose module name is a type its wrapper binds
  gets the module `R<Name>`, and the type keeps its name: Abseil's `status`
  is `Abseil.RStatus`, and `Status` is `Status`. No module of an existing
  Hub graph changes (#252).

Seven of these entries (#192, #193, #194, #197, #198, #199, #201) give what
was measured on CERN ROOT v6-40-04 when each was written: Core, Thread and
RIO, and from #193 on MathCore, Matrix and Hist as well. #252 was measured
on Abseil 20260817.0, which builds, wraps and loads with it: 58 libraries,
57 wrappers.

**Names and return types that change (#176 to #249).** "Re-wrap" and
"rebuild" are each entry's own statement; a line with neither has none:

- A function returning `std::vector<T>` by value returns a `Vector`, and the
  object is `<name>_held`. One returning `const std::vector<T>&` returns a
  `Vector`, and the address is `<name>_ptr`. Of an overload that reads a
  vector and its twin that writes it, the one that writes is wrapped.
  Rebuild (#186).
- A function returning `std::array<T, N>` by value returns its tuple, and
  the struct is `<name>_struct`. One returning `const std::array&` returns a
  copy as a tuple, and the address is `<name>_ptr`. Each second name is left
  out where the library has a function of that name. Rebuild (#189).
- A function returning `const std::string&` returns a `String`, and the
  address is `<name>_ptr`: re-wrap. A `std::basic_string` with its own
  allocator returned by value is a `String`, where it was bytes with a
  warning: rebuild (#183).
- `o.name` on an object Julia holds is a `String` for a `std::string`
  member, where it was 32 bytes nothing could read. Re-wrap (#182).
- Of a `const` member and its twin, the function calls the twin. Where the
  two return different records, the Julia return type is the twin's
  (toml++'s `begin()`). `[wrap.rename]` on the `const` one's symbol keeps
  both. Re-wrap (#188, #220).
- Names that differed only in underscores: the function whose spelling is
  the shared name keeps it, and every other keeps its own underscores
  (`spdlog_logger_flush_`). A renamed function still answers to the name it
  shared wherever nothing else has that signature (zlib's three-argument
  `inflateInit`). A tie is left out and reported. Re-wrap (#217).
- Functions that were named by their raw symbol have their demangled names
  (Imath's `Vec3<T>::length`, 51 fmt internals in spdlog). Rebuild (#225).
- 228 of eigen's function templates returning a SIMD vector type shared the
  name `_vector`; each has its own name and class, and `_vector` is gone
  (rebuild). An enumeration that counts past a gap (abseil's `StatusCode`)
  is an enum type, not an integer mask. A short constructor call of a class
  with a virtual base names its parameters as the declaration does
  (rebuild) (#234).
- Types that share a bare name are `<scope>::<name>`. The old names stay
  bound and exported, no bound enumerator name is taken away, and a field or
  a `Ref`/`Ptr` position spelled by a scoped name takes the emitted type
  where it was bytes (#195).
- A coroutine's frame type and its member copies are no longer emitted and
  exported as structs (108 on concurrencpp) (#228).
- `X*&` and `X* const&` are `Ref{Ptr{X}}`. Re-wrap (#213).
- A function with a local class or a lambda has its own parameter names and
  types, where it had `arg1`, `arg2` and `Any`. Rebuild (#178).
- A shorter call that another overload took is no longer offered. Rebuild
  (#215).
- Two overloads that relax to one signature and read an argument as
  different types bind neither, and one method raises an error naming both.
  A static member's `std::string` position drops the untyped pointer where a
  member of the same name and arity takes its object there. Re-wrap (#218).
- Members of different classes under one `[wrap.rename]` name are methods
  typed by their class's object; where the types cannot tell two apart,
  none is bound. Re-wrap (#221).
- A static function beside a member function of its name takes its strict
  type where the member has its object: an enum as itself, a pointer as the
  Union of what callers pass for its target. The receiver stays `::Any`
  (#191).
- A `const Base&` position was typed `Ref{Base}` and takes any object,
  checked at the call. Re-wrap (#226).
- New refusals at the call: a Julia string where C++ deletes the overload
  taking a temporary (re-wrap, #222); a held object at a pointer position of
  a laid-out type it is not (#216); a misaligned address of a record aligned
  to 16 bytes or more (#203, #207).
- C: a parameter of a bit-flag enum takes any integer, and a header-only
  enum's negative value is negative (#185).

**Toolchain and loading:**

- **The LLVM floor for C++ libraries is 22** (#181). RepliBuild asked for 21
  and was tested on 22 and 23; clang 21 does not name a constructor on its
  in-class declaration, which is where the build looks for `std::string`'s.
  With an older LLVM `check_environment()` says so instead of building.
- **An installed `JLCS_jll` is used for libJLCS** (#184) when it is of this
  RepliBuild's dialect, not older than `src/mlir/JLCS_VERSION`, and has a
  library for the machine. RepliBuild does not depend on it and never loads
  its module; `REPLIBUILD_JLCS=jll` forces it.
- **The wrapper-load path is precompiled** (#249). The first C++ wrapper a
  session loads is ready in about 1 to 2.5 s on Julia 1.13 (10 s before) and
  under 1 s on 1.14 (3.4 s before). Precompiling RepliBuild takes 4 to 7 s
  longer, and `PrecompileTools` is a direct dependency.

**Windows and Linux AArch64: paused, and not part of this release.** Both
hosts were paused on 2026-12-19 (#248): `RepliBuild.host_support` gives the
verdict, loading on either warns, CI's toolchain-free suites run on Linux
x86-64 alone, and the manual, the README and the release gate say "paused".
CI's three AArch64 cells were removed on 2026-12-11 (#205); the AAPCS64
struct rules are still checked on x86-64 against the compiler's AArch64
output, and nothing is built or called on an AArch64 machine. No run on
either host is part of this release. What follows is what ran on Windows
before the pause, kept as history.

The dev suite ran in full on a Windows box for the first time
since the 4.3 line (#154, #155). Registered 4.6.0's libJLCS does not compile
there: `src/mlir/VERSION` is libc++'s `<version>` on a filesystem that folds
case, so C++ wrapping did not work on Windows in 4.6.0. A Windows compile now
asks for DWARF 5, which carries the deleted functions DWARF 4 does not.
That run was on `main` at `67ce2f7` with #155: the pkg suite
137 of 137, the unit suite 11,281 of 11,281, the dev suite 84 of 93 jobs with
eight failures read and named. What was merged after it (#156 to #167) and
the release branch ran on Windows through CI's pkg and unit cells alone,
until the full run on the release commit (#170; `main` at `38b3611`, Julia
1.13.3, LLVM/MLIR 23.1.4, libJLCS built from the 3.0.2 sources):

| | Release commit | With #170 |
|:--|:--|:--|
| pkg | 139 of 139 | 139 of 139 |
| unit | 12,474 of 12,474 | 12,554 of 12,554 |
| dev | 91 of 99 jobs | 92 of 99 jobs |
| `abi_fuzz.jl`, seeds 1 to 60 | 2,786 checks, no FAIL | the same |
| `abi_fuzz.jl --ident`, seeds 1 to 120 | 4 failing of 5,508 | none of 5,508 |

Seven dev jobs are red there before and after, each read: a Julia `String`
at a `std::string` parameter under libc++ (two), tests that pin libstdc++'s
names and layouts (two), and Rust (three). The eighth on the release commit
was a probe that stated an offset for an eight-byte `long`. Identifier
stress had not run on Windows before; its four failing checks are #170's
defect.

#174 then made the two `std::string` jobs pass there. A returned
`std::string` is a Julia `String` under libc++ 23, and a `std::string`
parameter takes one: no `libc++.dll` exports the constructor the wrapper
needs, so the build compiles a function into the library that builds the
string. Measured on the same box with #174: the pkg suite 139 of 139, the
unit suite 12,668 of 12,668, the dev suite 94 of 99 jobs. The five red jobs
left are the two tests that pin libstdc++'s names and layouts, and Rust.

#175 has not run on a Windows box, where every build starts the load
check's child process and #174's two tests are what its questions could
move. Nothing merged after it (#176 to #249) has had a full run there
either.

**libJLCS.** The library's soname is the dialect's (#150, dialect 3.0.1), and
3.0.2 is 3.0.1 with #163's fix (#168, release `jlcs-v3.0.2`, the one
`Artifacts.toml` names). Run against each published x86-64 library,
`test_register_slot_live.jl` fails on 3.0.0 and on 3.0.1 and passes on 3.0.2.

**`clean` keeps downloaded sources** unless a person says to delete them
(#144).

**Internal.** `src/` was reorganised by pure moves, with
every module name unchanged: the runtime modules in `src/Runtime/` (#204),
`Builder/Compiler.jl` as a header that includes 24 files by build step
(#238), graph mode and the CMake config generation in `Builder/MultiLib/`
(#239), the Rust front end's build side in `Builder/Rust/` (#240),
`Wrapper/Utils.jl` as 16 files by topic (#242), `ClangJLBridge.jl` in
`src/Wrapper/` and `ThunkBuilder.jl` in `src/IRGen/` (#244), and the
toolchain files in `Builder/Toolchain/` (#247); docs and comments name the
files the code is now in (#245, #246). Test selection: each file of
`module Compiler` is a test area of its own, held by the pkg suite (#241),
and a change that only adds or edits entries of `test/suites.jl` selects
those files (#237). CI: a pull request runs the whole dev suite on one cell
and the toolchain set on the other three, and a push to `main` runs every
cell whole (#237); the dev suite starts for every file under `src/` (#206);
the three AArch64 cells are removed (#205).

**Measured before registration, on `main` at `5a8a22d2` (2026-12-19, Linux
x86-64).** Windows x86-64 and Linux AArch64 are paused and are not part of
this release, so nothing below was run on either.

- **CI** on that commit, the push to `main`, 7 of 7: the pkg and unit suites
  on Julia 1.13.2 and 1.14.0-beta1; the whole dev suite on LLVM 22 and on
  LLVM 23 with both Julias; Docs.
- **The installed copy:** `Pkg.add` of the repository at that commit into a
  throwaway environment, with no local libJLCS (3.0.2 from the artifact),
  then a C, a C++ and a Rust project discovered, built, wrapped, registered
  and used. 37 of 37 checks on Julia 1.13.4 and on 1.14.0-beta1. Three checks
  of the script were brought up to date first: a `std::vector` returned by
  value is a Julia `Vector` since #186, with the object under `<name>_held`.
- **The type matrix:** 22 of 22 families, 223 cases; 157 work, 26 are opaque
  handles, 14 take no plain Julia value, 4 are refused, 19 have nothing to
  pass, 3 are errors. None is wrong and none kills the process. (At the
  2026-11-29 measurement: 193 cases, 111 working.)
- **`abi_fuzz`**, seeds 1 to 120, as C and as C++: shape mode, 5,506 checks,
  no FAIL, 136 expected refusals; identifier mode, 5,512 checks, no FAIL, 150
  expected refusals.
- **The Hub sweep, as a rebuild**, on a copy of the Hub's 62 packages (oneDNN
  left out; the Hub checkout itself was not touched): 56 clean, with every
  deep test passing, a compiled thunks library wherever one is expected, and
  no source fetched again. Six are red, and none is a defect of this release:
  - boostmath: its own check of its export table, 8 of 9, as at 4.6.0 (its
    deep test passes, 70 of 70).
  - bullet3 and jolt: each `test.jl` pins the number of compiled sources, and
    the build compiles one more since the ownership unit (156 and 147).
    Jolt's deep test also allocates a 64-byte-aligned class with `malloc`,
    which the alignment check of #203 refuses, as it should.
  - jsoncpp: three expectations in its tests pin gaps that have been closed
    (a destructor wrapper that now exists, a postfix `++` that is no longer
    refused and was being run on zeroed memory, a `@test_broken` that now
    passes). With those three updated, `test.jl` is 29 of 29 and the deep
    test 106 passing and 1 broken of 107.
  - concurrencpp (not indexed): its deep test keeps a raw pointer to an
    executor after its last use of the runtime object that owns it, so
    Julia's collector can delete the runtime under it. With the collector
    off it passes as on 2026-12-13 (69 passing, 6 broken of 75), four runs
    of four. The manual now says to hold the owner.
  - abseil (not indexed, never wrapped): the build stops on a library that
    exports three constants and no function, a gap recorded in the Hub on
    2026-12-13 and listed under "Not Yet Built".
- **Coverage on the swept copy**, by `test/tools/`'s two tools. C: 10,745 of
  10,747 exported functions callable, net of recipe exclusions, over 30
  packages (99.98%); the two left are micropython's `mp_decimal_exp`, a
  refusal, and mpack's `mpack_expect_cstr_match`, reached through a sibling.
  C++: 38,984 of 39,471 over the 39 libraries measured (98.77%), with 373
  refusals, 114 drops and no thunk in a manifest that nothing invokes. The
  surface is three times the 2026-11-22 reading (13,210) because thirteen C++
  libraries were added to the Hub; 234 of the refusals are Eigen functions
  that pass a 256-bit SIMD vector by value, 68 are `long double` by value,
  and 74 of the drops are overload sets that come out as one Julia signature
  (64 in POCO).

**After that pass: #251 to #253, and `main` at `689609a6` (2026-12-20).**
The six red packages were taken up one by one.

- **Four were their own tests**, updated in the Hub: bullet3 and jolt (the
  count of compiled sources; jolt's 64-byte-aligned class is now made with
  the wrapper's own `Managed` constructor, which runs C++ `new`), jsoncpp
  (three closed gaps, now tested as working) and concurrencpp (each testset
  keeps its runtime alive while it uses a pointer into it).
- **Two were the engine's, and each led to more:** boostmath's hidden
  classes are the recipe's to name, and the pattern that names them showed
  that patterns were matched against return types (#251); abseil's stop was
  the first of three, with a name collision between libraries behind them
  (#252); and jsoncpp's last broken test was the ambiguous string (#253).
- **Each pull request's CI:** 7 of 7.
- **On the merge of all three:** CI on the push, 7 of 7: the pkg and unit
  suites on both Julias, the whole dev suite on LLVM 22 and on LLVM 23 with
  both Julias, and Docs.
- **The Hub packages they touch, again on the copy with that commit:** abseil
  rebuilt, 25 of 25 and 73 passing with 16 broken of 89; jsoncpp, tinygltf,
  yamlcpp, boostmath and earcut wrapped again, every test passing or broken
  as before (jsoncpp's deep test 158 of 158, none broken); re2, which links
  abseil's libraries, 74 of 74 and 108 passing with 6 broken of 114.
- **Measured again on that commit:** the installed copy, 37 of 37 checks on
  Julia 1.13.4 and on 1.14.0-beta1 (5.0.0 from the repository, libJLCS 3.0.2
  from the artifact, no local build); and the type matrix, 223 cases with
  the same verdict in every cell as on the pass (157 work, 26 opaque, 14
  take no plain Julia value, 4 refused, 19 with nothing to pass, 3 errors).
- **Not run again on that commit:** the fuzzer and the whole Hub sweep. The
  fuzzer's units are C headers with no `exclude_symbols`, no graph and no
  `std::string`, so none of the three changes reaches them.

What a package needs to pick this release up:

- **A re-wrap** for everything the generators write. A package with a
  compiled thunks library (`aot_thunks`, and every Rust crate) is wrapped
  again in any case: the library's soname changed after 4.6.0, RepliBuild
  refuses a thunks library linked against the old one and says so, and
  thunks compiled before #163 keep the old code. `use()` wraps again by
  itself. Of the later work, the entries that say a re-wrap is enough: the
  `const` twin (#188, #220), the underscore names (#217), the overload sets
  (#218), receivers of different classes (#221), a string the function
  keeps and `std_string` (#222), a reference to a base class (#226), the
  `long double` message and the report of a failed thunk stage (#227), a
  `std::vector` iterator return (#212), the typing of `X*&` and its load
  failure (#213), a record templated on a `const` type (#230), a
  `std::string` member (#182), and a `const std::string&` return (#183).
  Coroutine frame types are left out of older metadata at wrap (#228).
- **A rebuild** (delete `.replibuild_cache/project_hash`) for what the build
  makes: the ownership facts and their three functions per type (#153), the
  accessors of thread-local globals (#143), the by-value facts of a class
  template named with a pointer, array or function type (#147), the name
  of a nameless member beside a member called `_anon1` (#160), and, where
  the C++ runtime exports no constructor for it (libc++), the function that
  builds a `std::string` parameter (#174). A returned `std::string` under
  libc++ 23 is read on a re-wrap. Of the later work, the entries that say a
  rebuild is needed: `std::function` (#177) and text in its call (#180),
  string views and strings with their own allocator (#183), `std::vector`
  (#186), a smart pointer's pointee (#216), virtual members with record
  signatures (#219), shorter calls (#215), the forced unit's new rows (#214,
  #224, #232, #233, #236), names read through `llvm-cxxfilt` (#225), a
  typedef of `void` and `std::string` under `-fno-use-ctor-homing` (#229), a
  record holding a declared-only enum (#230), the two by-value objects of
  #231, `[types] templates` members under hidden visibility (#235),
  `[types] records` and `std` entries of `[types] instantiate` (#223),
  the parameters of a function with a local class or a lambda (#178), and
  two of #234's three naming fixes. `std::array` (#189) says so indirectly:
  metadata built before it wraps as before, and its reason says to rebuild.
- **A local `libJLCS` is built again** (`src/mlir/build.sh` or `Pkg.build`),
  for the soname and for #163. On Windows, as of its last runs before the
  pause, that was `Pkg.build("RepliBuild")`, and every package was compiled
  again on its next build, because the compile fingerprint has the DWARF
  version in it (#154).
- **A C++ library needs LLVM 22 or newer** (#181).
- **A recipe** with `"Any"` in `[wrap.varargs]` does not wrap until the
  entry is `"Ptr{Cvoid}"` (#185). One with an `exclude_symbols` pattern
  written for a return type does not wrap until the pattern is removed, and
  a pattern for a namespace no longer leaves out functions that only return
  its types, so a wrapper can gain those (#251).
- **A `[graph]` project** relinks every C++ library but its first, once
  (#252).
- **Names and calls to check for in callers:**
  - everything under "Names and return types that change (#176 to #249)"
    above;
  - a parameter declared `char*`, not `const char*`, refuses a `String`, a
    `SubString`, a `Symbol` and `codeunits` of a string, and takes a byte
    buffer (#145);
  - a C struct of 16 bytes or less with padding beside a `float` or a
    `double` has no `_pad_N` field where Julia's alignment makes the gap, so
    its positional constructor takes the members alone; one whose gap Julia
    cannot make, and a union a floating-point member decides, is a refusal
    by value (#161, #164). No Hub C struct changes;
  - after a rebuild, a C++ function that returns a container, a smart
    pointer or a class with a destructor by value returns the object
    (`x[]` is the bytes it used to return), and a by-value parameter gets a
    copy (#153);
  - a C++ variadic function that takes or returns a record by value is a
    refusal (#166). No Hub function is one;
  - a function named like a struct, with as many parameters as the struct
    has fields, is `name_` (#142). No Hub function moves;
  - a parameter Julia or the wrapper has a use for gets a `_`, an enumerator
    its enum's name, a record or enum `c_` (#159, #160);
  - a struct or enum named like one of Julia's number types (`Float64`,
    `Int32`, `Bool`) is `c_Float64` (#170). In the Hub that is bullet3's
    `btConvexHullInternal::Int128`, a class of one source file: the type is
    `c_Int128`, and eight top-level names move with it (the type, its
    `DMul<Int128, unsigned long>` instantiation, their two scoped aliases
    and four functions, `btConvexHullInternal_Int128_mul` becoming
    `btConvexHullInternal_c_Int128_mul`). The old eight are bound nowhere.
    `Rational128`, which holds two of them, is a struct of fields where it
    was a 40-byte blob, because its members are now measured as the
    library's;
  - a C enum is declared under the name its uses spell, and keeps the
    spelling 4.6.0 declared it under as an alias: four Hub enum types (curl,
    miniaudio, raylib, sundials) answer to both names (#160, #168);
  - `std::vector<bool>` has no `CppVector` factory (#147), and the `_ZTH…`
    stubs of thread-local variables, which could never be called, are gone
    (#143);
  - `clean(toml)` keeps downloaded sources, and `deps = true` deletes them
    (#144).

Left as it is, and known:

- The forced unit exports the constructors of every class the debug
  information describes, whatever `[compile] visibility` says, and that is
  left as it is: a recipe names the classes it means to hide in
  `exclude_symbols`, and the guide says so (#251). boostmath's own check of
  its export table failed for this when #140 to #175 were measured, as at
  4.6.0, and passes with `"boost::math::detail::*"` in its recipe.
- On Windows, at its last runs before the pause: Rust crates were not run,
  and two dev tests state libstdc++'s member names and layouts, so they
  were red under libc++ (`test_toolchain_byvalue_live.jl`,
  `test_template_arg_records_live.jl`).
- On every host a wide string and a `std::string*` are not converted. A
  non-`const` `std::string&` takes a module's `std_string` (#222) and no
  Julia `String`, and in a `std::function`'s call it is still an address
  (#180).
- A C++ wrapper still writes the padding fields a C wrapper now leaves out,
  so the two wrappers of one header differ in a struct's field list; every
  call is right either way.
- From the later entries' own limits: `std::vector<bool>`, a vector of what
  is not plain data and a pointer to a vector are what they were (#186); a
  `std::function` whose call takes or returns a class by value other than a
  `std::string`, or a `long double`, is refused by name (#177, #180); a
  signal handler a library installs later, inside a call, is not put back
  (#199); a vendored graph whose libraries read files beside themselves
  needs the project's build tree, and the run tree is Linux only (#194);
  types that share their name and their scope, or whose scope is not known,
  still trap by value, and `DWARFParser` still keys virtual classes by bare
  name (#195).

The sections below are compiled from the merged pull requests' `## Changelog`
headings, newest first.

### 2026-12-19: a Julia string goes to `std::string` beside a `const char*` overload (#253)

**Found.** Where a C++ name has a `const char*` overload and a `std::string` overload at one position, and a third overload (an enum, an integer) makes that position strict, a Julia `String` was a `MethodError` (ambiguous): both methods named `AbstractString` and neither was more specific. jsoncpp's `Value(p, "text")` was the reported case (Finding 2 of the jsoncpp wrapper audit); on a Hub copy rebuilt today the same shape is in 11 sets of 6 packages (jsoncpp, tinygltf, POCO, yaml-cpp, simdjson, abseil). Where nothing else stood beside the pair, a `String` already reached the `std::string` overload.

**Shipped.** `_string_beside_char_pointer` reads the wrapper's final text: where two methods of one name are the same at every position but one, and there one takes `const char*` and the other a `std::string` the wrapper builds, the `const char*` method takes a `Cstring`, a byte pointer or a byte vector there, and no longer a string. Methods told apart by another position are left alone, so no call that worked moves.

**What a caller sees.** `Value(p, "text")`, `ManagedValue("text")`, `Emitter << "two"`, `File(p, path)` work, and a `String` with a zero byte inside arrives whole. A `Cstring` or a byte vector still calls the `const char*` overload. Where the class deletes the `std::string` overload for a temporary, the call is the existing `ArgumentError` that says to pass `std_string(text)`, which itself reaches the overload (it was ambiguous there too). No name or return type changes; a package gets it on a re-wrap.

**Tests.** `test/test_string_beside_char_pointer.jl` (unit, new), `test/test_overload_dispatch_live.jl` with `overload_dispatch_test`'s new `Table`, `Label`, `Keeper` and `pick`.

### 2026-12-19: graph mode builds a library of globals, its libraries' generated functions no longer share names, and a module gives way to a type (#252)

- A graph library that exports globals and no function (Abseil's `log_internal_nullguard`) builds, and gets a wrapper of their accessors. For a single library, an empty function list is still the R1 error.
- A constructor with no symbol of its own (`T() = default`, an `always_inline` one), which the forced unit binds through a whole call, is left to the linked library that made the call. Before, every library that linked it compiled the call again.
- Each C++ library of a graph numbers its forced-unit rows in a range of its own. Two libraries gave one name to two functions: Abseil's `replibuild_new::n0()` was the constructor of five classes, and a later library's `Managed` constructor was dropped as bound by an earlier library. The second and later C++ libraries of an existing graph are relinked and re-extracted once.
- In a graph, a library whose module name is a type it binds (a class it defines, or one it only declares) gets the module `R<Name>`, and the type keeps its name. Abseil's `status` is `Abseil.RStatus`, and `Status` is still `Status`. A single library is unchanged.
- Found on the 5.0.0 release pass's Hub copy: abseil's three stops, and behind them the name collision. abseil now builds, wraps and loads.
- Tests: `test_graph_mode.jl`, `test_graph_units.jl`, `test_wrap_surface_guard.jl`, `test_graph_units_live.jl`, `test_graph_names_live.jl`. graph_names_test gains `log_entry` and `point`; graph_units_test gains `table` (constants only), `Cell` (defaulted constructor, described by both libraries), and `Acc`/`Abc` (heap rows with the same parameters in two libraries).

### 2026-12-19: `exclude_symbols` matches a function's own name, never its return type (#251)

- **What was found.** A pattern was matched against the text a demangler prints, and for a function template's instance that text begins with the return type (the Itanium ABI writes it into the symbol of a template instance only). A pattern for a namespace therefore also left out every function returning a type of that namespace, and missed the namespace's own function templates. The Hub's boostmath would have lost `cyl_bessel_j`, `cyl_bessel_k` and `cyl_neumann` to `boost::math::detail::*`; earcut carried a second pattern, `"* mapbox::detail::*"`, for the templates.
- **What shipped.** A pattern is matched against the function's own name and parameters (`Compiler._own_signature`) at wrap, at build and in the plans of the build's generated unit. A pattern that matches nothing and would have matched the old text is reported as one written for a return type. The guide says what a namespace pattern takes, and that `visibility = "hidden"` does not hide the constructors and member functions the build compiles from headers (since 4.5.1): name them in `exclude_symbols`.
- **Changes a working recipe.** A pattern written for the return type in front of a template's name matches nothing and stops `wrap` with an error naming it. A pattern for a namespace no longer takes functions that only return its types, so a wrapper can gain those functions.
- **Needs.** `wrap` for functions the library defines; a rebuild where a pattern names a constructor or member function the build compiles from a header.
- **Tests.** `test_exclude_symbols.jl`, devtests `test_exclude_inline_live.jl` (its fixture gained a namespace of helpers, a function template in it, and a public template that returns one of its types).

### 2026-12-19: The wrapper-load path is precompiled (#249)

- Shipped: a precompile workload for the Julia half of `JITManager.initialize_global_jit`, on vendored fixture metadata. The first C++ wrapper a session loads is ready in about 1 to 2.5 s on Julia 1.13 (10 s before) and under 1 s on 1.14 (3.4 s before). Precompiling RepliBuild takes 4 to 7 s longer. `PrecompileTools` is a direct dependency.
- Found: CI's Julia 1.13 dev cells were slow because every test child compiled that path again, and Julia 1.13 takes about three times as long as 1.14 to do it in a fresh process. With optimization lowered both Julias take the same time, and the two write different kinds of cache for the package, so 1.14 appears to reuse work that 1.13 repeats; that part is a reading, not proven.
- Tests: `test_precompile_workload.jl` (unit) runs the workload, requires real thunk text from it, and carries its own control (an empty set writes next to nothing), since the workload's errors are swallowed at precompile time. The pkg suite and the unit tests that scan the source tree pass locally.

### 2026-12-19: Windows and Linux AArch64 are paused (#248)

- Shipped: `RepliBuild.host_support` and a load-time warning on Windows x86-64 and Linux AArch64; CI's toolchain-free suites run on Linux x86-64 alone; the manual, README and release gate say "paused".
- Found while writing the warning: it cannot point a Windows user at 4.6.0, whose `libJLCS` did not compile there, so it names dates and no version.
- Tests: `test_host_support.jl` (unit) asks the verdict about every host through its arguments, checks what loading does with each verdict, and holds three places equal: the verdict, `test.yml`'s host list and the manual's platform table. Negative-checked three ways (a Windows cell put back, the manual's row set to "Supported", the verdict set to `:supported`): each is red. The pkg suite passes locally; the unit and dev suites are CI's.

### 2026-12-15: the toolchain files are in `src/Builder/Toolchain/` (#247)

- `Tools.jl`, `LLVMEnvironment.jl`, `BuildBridge.jl`, `JLCSLibrary.jl` and `EnvironmentDoctor.jl` moved there byte for byte, with the same module names. `src/mlir/build.sh` reads the LLVM floor from the new path.

### 2026-12-14: comments in `src/` name the file the code is in (#246)

- Nine comments and docstrings that named `Compiler.jl` or `Wrapper/Utils.jl` for a function now in a file of `src/Builder/Compiler/` or `src/Wrapper/Utils/` name that file.
- Three wrap-time error messages (the raw-Cstring refusal, the bound-name refusal, the virtual-base refusal) name the file to look in.

### 2026-12-14: docs and test comments name the files the code is in (#245)

- `docs/src/internals.md` describes `Wrapper` as the one module it is and gives the file of `src/Builder/Compiler/` for each build step.
- `docs/src/inheritance-abi.md` and `docs/src/mlir.md` name functions that exist, and two dead links to deleted update notes are permalinks.
- An audit of every reference from the tests into the modules (8,516 of them) found all of them resolving, and no test reading an emptied header.

### 2026-12-14: `ClangJLBridge.jl` and `ThunkBuilder.jl` live where their work is (#244)

- `src/Builder/ClangJLBridge.jl` is `src/Wrapper/ClangJLBridge.jl` and `src/Builder/ThunkBuilder.jl` is `src/IRGen/ThunkBuilder.jl`, byte for byte, with the same module names.
- A change to `ThunkBuilder.jl` or `LibDW.jl` now selects that file's own tests under `--changed` (`test/suites.jl`, held by the pkg suite).

### 2026-12-14: `Wrapper/Utils.jl` split into files by topic (#242)

The 5,832 lines both generators share are now 16 files under `src/Wrapper/Utils/` (function names, enums, the surface filters, record layout, signatures, the Cstring policy, the layout tables, aliases, the method dedup, traps, blob setters), included by `Utils.jl`. A pure move inside `module Wrapper`, shown by comparing the parsed top-level forms and the source lines before and after, and by re-wrapping four Hub packages to identical wrappers. Tests: the pkg suite's change-map check for the folder.

### 2026-12-13: each file of `module Compiler` is its own test area (#241)

`areas_of_path` maps a file of `src/Builder/Compiler/` to an area named as the file and to `:pipeline` (the fixture jobs), where every file selected all of `dwarf`, `build`, `c` and `cpp` (172 of 182 unit files, 130 of 147 dev jobs). 164 entries of `test/suites.jl` list the files they reach, computed from the sources for the tests that call into the module and by hand for the live tests. The pkg suite recomputes the reach and refuses an entry that leaves a file out. Tests: "A test lists the Compiler files its calls can reach" in `test/runtests.jl`.

### 2026-12-13: the Rust front end's build side in `Builder/Rust/` (#240)

`RustBuild.jl`, `RustABI.jl`, `RustDWARF.jl` and `RustGlue.jl` moved from `src/Builder/` to `src/Builder/Rust/`. Module names are unchanged; git shows four byte-identical renames. Tests: the pkg suite's change-map guards; the Rust unit tests.

### 2026-12-13: graph mode and the CMake config generation in `Builder/MultiLib/` (#239)

`BuildGraph.jl`, `CMakeGraph.jl`, `GraphGenerators.jl`, `GraphBuild.jl`, `GraphRunTree.jl`, `GraphMode.jl` and `SysConfigGen.jl` moved from `src/Builder/` to `src/Builder/MultiLib/`. Module names are unchanged; git shows seven renames, six with their one-line path comment updated. Tests: the pkg suite's change-map guards; the graph unit tests.

### 2026-12-13: `Builder/Compiler.jl` split into files by build step (#238)

`module Compiler` is unchanged; its 17,859-line file is now a header that includes 24 files from `src/Builder/Compiler/` (cache and keys, compile, link, library, symbols, demangling, type maps, the generated units, the DWARF dump and parser, metadata). A pure move, shown by comparing the parsed top-level forms and the source lines before and after. Tests that read the module's source read `TestSupport.compiler_source()`. Tests: the pkg suite's change-map guard; the ten source-reading unit tests.

### 2026-12-13: test selection and the CI split (#237)

`test/run.jl --changed` selected every job whenever `test/suites.jl` changed, which is every change that adds a test; a change that only adds or edits entries of `TESTS` now selects those files. On a pull request CI runs the whole dev suite on one cell (the newest LLVM with the newest Julia) and the toolchain set (`devtests.jl --toolchain`: the fixtures and the files marked `toolchain = true`) on the other three; a push to `main` runs every cell whole. Tests: the pkg suite's two new testsets.

### 2026-12-13: inline members defined in another header than their class (#236)

A class whose inline members are defined in a second header (yaml-cpp's `Node`) had no member functions bound, and its undefined destructor made the build drop the whole ownership unit, so nothing the library returned by value was ever ended. The build now reads from the debug information which header defines a class's members and includes it; where it cannot know, the skip reason says to name the header in `[wrap] shim_headers`. One type that needs a symbol defined nowhere is refused alone. Needs a rebuild. Tests: `test_inline_other_header_live.jl`, `test_dwarf_attribution.jl`, `test_ownership_unit.jl`.

### 2026-12-13: `[types] templates` members under hidden visibility (#235)

A library built with `visibility = "hidden"` got none of the members a `[types] templates` entry instantiates: they were hidden like everything else, and nothing exported them. The build now reads which definitions the explicit instantiations made and exports those. A specialization only the templates unit names also gets its `new` rows and owning type, through `[types] template_headers`. On imath, wrapped functions go from 189 to 952. Needs a rebuild. Tests: `test_template_members_hidden.jl`, `test_template_members_hidden_live.jl`.

### 2026-12-13: three naming fixes (#234)

A short constructor call of a class with a virtual base names its parameters as the declaration does, not after the VTT (POCO's stream constructors). An enumeration that counts past a gap (abseil's `StatusCode`) is an enum type, not an integer mask. A function template returning a SIMD vector type has its own name and class, where 228 of eigen's shared the name `_vector`; that name, which never was any function's, is gone. The first and third need a rebuild. Tests: `test_default_args.jl`, `test_c_generator_policies.jl`, `test_local_entity_names.jl`, `test_vector_return_names_live.jl`.

### 2026-12-13: three build-side fixes (#233)

An override the debug information does not mark `virtual` now counts, so a `final` class that overrides every pure virtual is no longer called abstract and its constructor is callable (concurrencpp's `manual_executor`). A header constructor marked `always_inline`, which leaves no symbol even in the build's own unit, is bound through a function of that unit that makes the whole call (reactphysics3d's 17 math constructors). An `exclude_symbols` pattern naming a member only the build's unit would define no longer stops the wrap as "matched nothing". Needs a rebuild. Tests: `test_override_virtuality_live.jl`, `test_always_inline_ctors_live.jl`, `test_exclude_inline_live.jl`.

### 2026-12-12: inline constructors of a class template specialised on an enumerator (#232)

A template argument the demangler writes as a cast (`Box<(e::Kind)1>`, `(short)-16382`) made both spellers of the build's generated unit refuse the class, so it had no inline constructor and could not be made from Julia: 360 constructors of Boost.Multiprecision. The cast is now written as printed, which names the same specialization. The deleter of a class template's specialization made with `new` was also never matched to its class (a space in the demangled name), so no such class had an owning type. Needs a rebuild. Tests: `test_inline_constructors.jl`, `test_inline_methods.jl`, `test_enum_template_args_live.jl`.

### 2026-12-12: two more by-value objects are copied and ended (#231)

An instance of a library class template listed in `[types] templates`, returned by value, was not held and never ended, because the build had no header to name it under; it is now named under `[types] template_headers`. A class passed by value whose copy constructor the library never emitted was refused although the build had compiled its copy; the wrapper now makes the temporary with the build's function and ends it after the call. Needs a rebuild. Tests: `test_template_instance_ownership_live.jl`, `test_unemitted_copy_live.jl`.

### 2026-12-12: two more records cross by value (#230)

A record with a base or member templated on a `const` type was refused because the SysV classifier cut the `const` out of the template arguments and then found no record of that name (35 functions in Eigen); a qualifier is now cut only outside template arguments. A record holding an enum that is only declared was refused for having no layout (45 functions in Abseil); such a member is now the integer of the declaration's size. The first reaches a package on a re-wrap, the second on a rebuild. Tests: `test_const_tmplarg_records_live.jl`, `test_declared_enum_members_live.jl`, `test_sysv_record_abi.jl`, `test_by_value_crossing.jl`.

### 2026-12-12: a typedef of `void` is `void`, and `std::string` is text under `-fno-use-ctor-homing` (#229)

A return spelled through a typedef, alias or `enable_if` that resolves to `void` was refused as an unknown record (77 functions in Boost.Multiprecision); a typedef with no target is now `void`. Under `-Xclang -fno-use-ctor-homing` the library only declares `std::string`, so no string crossed as text; the build now has its own compiler describe a string the surface names and the library only declares, and says so in one line where it cannot. Needs a rebuild. Tests: `test_dwarf_attribution.jl`, `test_void_typedef_live.jl`, `test_std_strings.jl`.

### 2026-12-12: polymorphic byte blobs are readable, and coroutine frame types are not wrapped (#228)

A byte blob's accessors named the vtable pointer `:_vptr$Base`, which Julia reads as a call of `$`, so any member of a polymorphic blob raised `UndefVarError` (concurrencpp, llama.cpp); one function now names a blob's members for every emitter, and generated text with a stray `$` is refused at write time. A C++20 coroutine's compiler-made frame type and its member copies were emitted and exported as structs (108 on concurrencpp); they are left out, in the build and for older metadata at wrap. Tests: `test_blob_member_names.jl`, `test_vptr_blob_live.jl`, `test_coroutine_frames.jl`, `test_coroutine_frames_live.jl`.

### 2026-12-12: the `long double` refusal says why, and a failed thunk stage is always reported (#227)

A C++ function crossing `long double` by value was refused with a message about a missing record layout and advice that could not help; it now names the type and the position and says what a caller can do. When `wrap` generated a wrapper twice and the ahead-of-time thunk stage failed in the first generation, nothing was printed and a JIT wrapper was written; the failure is now reported once with its reason, in the output and in the wrapper's header. Reaches a package on a re-wrap. Tests: `test_unheld_float_traps.jl`, `test_thunk_manifest.jl`.

### 2026-12-12: a reference to a base class takes an object of a derived class (#226)

A `const Base&` parameter was typed `Ref{Base}` and refused a derived pointer, `Ref`, held object or `Managed` object, where a `Base*` parameter and a method's object took them. Such a position now takes any object, checked at the call, and a base that is not at offset 0 is reached by its static offset; a virtual base names the upcast helper. The `<Derived>_as_<Base>` helpers take every object a caller holds, a held by-value return included. Reaches a package on a re-wrap. Tests: `test_derived_refs.jl`, `test_derived_refs_live.jl`.

### 2026-12-12: templates constrained by `enable_if` get their names (#225)

Clang mangles a template parameter of dependent type with `Tn`, which `nm -C` and the in-process demangler do not read, so such functions were named by their raw symbol (Imath's `Vec3<T>::length`, 51 fmt internals in spdlog) and the forced unit skipped the members nothing had instantiated. A name the in-process demangler refuses now goes to `llvm-cxxfilt` in one batch, respelled to the same form, and a name that is still the symbol is the whole symbol. Needs a rebuild. Tests: `test_demangle_fallback.jl`, `test_tn_names_live.jl`.

### 2026-12-12: inline members whose symbols carry an ABI tag are defined (#224)

On libstdc++ every inline member returning a `std::string` has `[abi:cxx11]` in its name, and the forced unit skipped all of them as unnameable (POCO 73, reactphysics3d 10, yaml-cpp 9, simdjson 3). The member is now spelled without the tag, which the compiler adds back, and the readers of the unit's IR allow for a tag in a row's function name. Needs a rebuild. Tests: `test_abi_tagged_inline_methods.jl`, `test_abi_tagged_inline_methods_live.jl`.

### 2026-12-12: `[types] records` no longer warns about defined classes, and a `std` function named in `[types] instantiate` is wrapped (#223)

A `records` entry written as an alias or as a differently spelled template-id was reported as having no definition; the build now asks the compiler which type each entry names. A `[types] instantiate` entry in namespace `std` (`std::make_shared<T, A...>`, `std::numeric_limits<T>::max`) was compiled, linked and then dropped by the standard-library screen with no message; a symbol the recipe names now passes that screen, and an entry that ends up uncalled is named in the build or wrap output. Needs a rebuild. Tests: `test_visible_records.jl`, `test_visible_records_live.jl`, `test_instantiate.jl`, `test_instantiate_live.jl`.

### 2026-12-12: a Julia string is refused where the function keeps it, and `std_string` makes one that lasts (#222)

A Julia `String` at a `const std::string&` is a temporary the wrapper ends at return, so a function that keeps a view of it was left with freed memory. Where C++ deletes the overload taking a temporary (`f(const std::string&&) = delete`), a Julia string is now an `ArgumentError`. Each module gets `std_string(text)`, a `std::string` that lives until Julia releases it: passed as the object at `const std::string&` and `std::string&`, copied at a by-value position. Reaches a package on a re-wrap. Tests: `test_string_keep.jl`, `test_string_keep_live.jl`.

### 2026-12-12: members of different classes under one Julia name take their own class's object (#221)

`[wrap.rename]` giving members of different classes one name left a single method `f(this::Any)`, which ran one class's member on every class's objects. Each such receiver is now typed as its class's object (derived classes included), so the members are methods told apart by the object. Where the types cannot tell two apart, none is bound and one method says so. Wrappers without such a collision are unchanged. Reaches a package on a re-wrap. Tests: `test_member_receivers.jl`, `test_member_receivers_live.jl`.

### 2026-12-12: the `const` twin is no longer bound in three more shapes (#220)

A `const` member was still bound in place of its non-`const` twin for a pair of member function templates (yaml-cpp's `operator[]<Key>`: `m[1] = 5` raised), for a class parameter by value beside by `const&` (nlohmann/json: a missing key aborted), and for a pair returning two different records (toml++'s `begin()` returned the `const` iterator). The twin is now paired by the member as the demangler spells it, and the `const` one stays only where it hands Julia more than the twin does: a native value beside a record or an address, or a record beside an address. Reaches a package on a re-wrap. Tests: `test_const_twin_shapes.jl`, `test_const_twins.jl`, `test_const_twins_live.jl`.

### 2026-12-12: a virtual member that takes or returns a class by value is called through the vtable (#219)

Such a member was called by symbol, so through a base pointer the base's function ran on a derived object (`virtual std::string name() const`). The build's forced unit now compiles, for each such public member, a function that makes the call on the object, which C++ dispatches; the wrapper binds the member's name to it. A pure virtual of that shape is a call instead of a refusal. Where no function can be made the static call stays and is named in the wrap report and the docstring. Needs a rebuild. Tests: `test_virtual_record_dispatch.jl`, `test_virtual_record_dispatch_live.jl`, `test_pure_virtual_live.jl`.

### 2026-12-12: an overload set no longer runs the wrong C++ function (#218)

An untyped object handle was dispatched to a static member of the same name whose `std::string` position also took `Ptr{Cvoid}` (POCO's `match`); that position now drops the untyped pointer where a member of the same name and arity takes its object there. Two overloads that both relaxed to `::Any` and read the argument as different types kept one (tinygltf's `Value(const Array&)` beside `Value(const Object&)`); neither is bound now, and one method raises an error naming both, until `[wrap.rename]` names one. Reaches a package on a re-wrap. Tests: `test_overload_dispatch.jl`, `test_overload_dispatch_live.jl`.

### 2026-12-12: C++ names that differ only in underscores get a Julia name each (#217)

`flush()` and `flush_()` shared one Julia name, and with equal signatures the wrapper kept the helper (spdlog, 11 pairs). Names are now planned over the whole function list: the function whose spelling is the shared name keeps it and every other keeps its own underscores (`spdlog_logger_flush_`). A renamed function still answers to the name it shared wherever nothing else has that signature (zlib's three-argument `inflateInit`). Where two different C++ names still give one name and one signature, the function whose own spelling the name is keeps it, and a tie is left out and reported; sort order no longer decides. Reaches a package on a re-wrap. Tests: `test_underscore_names.jl`, `test_underscore_names_live.jl`.

### 2026-12-12: a held smart pointer passes as the object it points at (#216)

A held `std::shared_ptr<T>` or `std::unique_ptr<T>` was accepted where C++ takes a `T`, and the call read the smart pointer's bytes as the object. A held object at a pointer position of a laid-out type it is not is now an `ArgumentError`. Where the build's compiler says what a type points at, the smart pointer passes as that object (as `this`, at `T*` or `T&`, at a base at offset 0), and `RepliBuild.pointee(x)` gives its typed address. The second part needs a rebuild. Tests: `test_cxx_objects.jl`, `test_ownership_unit.jl`, `test_smart_pointee_live.jl`.

### 2026-12-12: a shorter call is offered only where it is the member's own (#215)

A default-argument entry point, or a `new` row that leaves arguments out, was kept whenever it compiled, also where the member has no defaults and another overload took the call by an implicit conversion (Imath's `half(FromBitsTag, unsigned short)` as `half(float)`, tinygltf's `Value(const unsigned char*, size_t)` as `Value(bool)`). A row is now kept only when the probe unit's IR shows it calling its own member; a member row is read through a qualified twin that exists in the probe compile only. Needs a rebuild. Tests: `test_default_arg_overloads.jl`, `test_default_arg_overloads_live.jl`.

### 2026-12-12: a plain overload beside a function template of its name is named (#214)

A member or free function with a function template of the same name beside it is now defined by the forced unit and accepted by `[types] instantiate`. Both units took the function's address through a helper that deduces a return type from the overload set, which C++ cannot do when the set holds a template. A row that fails so is rewritten to take the return type from a call with arguments of exactly the parameter types. Units with no such row are unchanged. Needs a rebuild. Tests: `test_instantiate.jl`, `test_inline_methods.jl`, `test_overload_template_live.jl`.

### 2026-12-12: a reference to a pointer is passed as the address of a pointer (#213)

A parameter such as `X*&` or `X* const&` was typed as a reference to the object, so the correct argument was refused and an object given there was read as a pointer. With a pointee nested in a class the wrapper also named an undefined type and did not load (ReactPhysics3D). The position is now `Ref{Ptr{X}}` and takes a `Ref` of a pointer. The load failure and the typing are fixed on a re-wrap; the metadata's own spelling on a rebuild. Tests: `test_pointer_references.jl`, devtests `test_pointer_references_live.jl`.

### 2026-12-12: a function that returns a `std::vector` iterator by value no longer stops the wrap (#212)

The `*` inside the iterator's template arguments was read as a pointer return, the call was left typed `Any`, and the whole module was refused. The return is now the wrapper's own struct, which can be passed back to the library. Reaches a package on a re-wrap. Tests: `test_iterator_returns.jl`, devtests `test_iterator_returns_live.jl`.

### 2026-12-12: graph mode builds projects whose libraries are not named `lib<target>.so`, and ones with a library that has nothing to call (#211)

A CMake target with `OUTPUT_NAME` or a versioned file stopped the build at the run tree; the library is now placed at the target's own artifact, at the end of the project's link chain where one exists. A library whose sources compile to no function stopped the build as a "format mismatch"; in a graph it is now built and loaded for its dependents and gets no wrapper. Tests: `test_graph_run_tree.jl`, `test_graph_mode.jl`, devtests `test_graph_names_live.jl`.

### 2026-12-12: a class template listed in `[types] templates` no longer breaks its library's thunks (#210)

A library's own class template listed there got a container method table, and its destructor was then written into the thunk module twice, which made every thunked call of the library fail with "JIT not initialized". Only containers get a method table now, a member already in the module is not written again, and a module that defines a symbol twice is refused by name before it is parsed. Tests: `test_template_dtor_thunks.jl`, devtests `test_template_dtor_thunks_live.jl`.

### 2026-12-12: a base class that shares its short name with the class is not taken for the class (#209)

A class such as `nlohmann::detail::exception`, derived from `std::exception`, made the C++ wrap refuse the whole wrapper for a method defined twice. The build now records where each base is declared, and the generator takes a struct for a base only when it is another type declared in that scope. A base it cannot name gets no pointer conversion and none of its members, and the wrap says so. Tests: `test_base_same_name.jl`, devtests `test_base_same_name_live.jl`.

### 2026-12-11: `[types] instantiate` takes a function whose type names `std::string` (#208)

Under libstdc++ every such entry was refused as "a virtual member function", because the build read the entry's symbol through a pattern that did not allow for the ABI tag in the name of the constant holding it. The entries are emitted, exported and wrapped like any other. Tests: `test_instantiate.jl`, devtests `test_instantiate_live.jl`.

### 2026-12-11: a record aligned to 16 bytes is never handed to the library misplaced (#207)

A C or C++ record aligned to exactly 16 bytes whose Julia struct is aligned less is declared to `RepliBuild.AlignedRecords` at 16. That covers a SIMD type such as Jolt's `Vec3` or box2d3's `b2Vec2W`, an `alignas(16)` record, and a record holding a `long double`. An address of one that is not a multiple of 16 is an `ArgumentError` before the library runs. Before, a field of a caller's own struct could sit 8 bytes off and crash the library's aligned stores. `Ref(x)` and arrays were already placed at 16 and are unchanged. Tests: `test_over_aligned_records.jl`, devtests `test_over_aligned_records_live.jl`.

### 2026-12-11: the dev suite starts for every source file (#206)

`tier2-linux.yml` named the folders of `src/` one by one, so the runtime modules, moved into `src/Runtime/` by #204, started no dev suite on a pull request. The trigger is `src/**` now, and the pkg suite matches every source file, every listed test file and `Project.toml` against both workflows' `pull_request` filters (`runtests.jl`, "Every source file starts the suites on a pull request").

### 2026-12-11: CI no longer runs on AArch64 (#205)

The pkg, unit and dev suites ran on GitHub's `ubuntu-24.04-arm` runner; those three cells are removed. The AAPCS64 struct rules are still checked on x86-64 against the compiler's AArch64 output; nothing is built or called on an AArch64 machine. The support page says so.

### 2026-12-11: the runtime modules have a folder (#204)

`OpenEnums`, `StdStrings`, `CxxObjects`, `CxxFunctions`, `CxxArrays` and `RustRuntime`, the modules a generated wrapper calls at run time, moved from the top of `src/` to `src/Runtime/`. Nothing a wrapper or a user names changes. The test runner's change map has a rule for the folder, and the pkg suite checks that every file the map names exists.

### 2026-12-10: a record aligned above 16 bytes is never handed to the library misplaced (#203)

A C or C++ record whose alignment is above 16 bytes (xxHash's `XXH3_state_t`: 64) is declared to the new `RepliBuild.AlignedRecords` by its wrapper. `Ref(x)`, `Ref{T}()` and `Ref{T}(x)` are now storage at the record's alignment. An address of one that is not aligned is an `ArgumentError` before the library runs, wherever it comes from: a field of a caller's own struct, an array element, a `Base.RefValue`, a hand-computed pointer, or a call through a thunk. Found by the audit of the Hub's xxhash, where a struct holding the state crashed in the library's aligned stores. Tests: `test_over_aligned_records.jl`, devtests `test_over_aligned_records_live.jl`.

### 2026-12-10: C++ objects made from Julia with `new` (#202)

`ManagedX(args...)` makes a C++ object with `new`, through the class's own `operator new`, and owns it. A class the compiler calls plain data stays a Julia value. Every `Managed` type ends its object once, at `RepliBuild.release!` or by the collector. The build's `delete` for such a class never adopts a pointer a library function returns. Tests: `test_heap_objects.jl`, `test_graph_units_live.jl`, `test_tier2_pointer_args.jl`.

### 2026-12-10: Graph mode: `[graph] project_targets`, made by the project's own build (#201)

A library may read files at run time that its project's build makes with a target no generator step needs. CERN ROOT's `move_artifacts` copies `etc/plugins/` (the plugin manager's handler files), `gdb-backtrace.sh` and `pdg_table.txt` into the build tree. Graph mode asks the project's build only for what generator steps need (#190, #193), so those files were never made. Without them a ROOT user loses the plugin handlers (minimizers a fit asks for by name, remote `TFile::Open` of `http://` or `root://` URLs, the streamer-info factory in a process that has not loaded RIO), ROOT's crash backtrace and the particle table.

`[graph] project_targets` names such targets. `build` checks each against the configured graph, prints `project targets: <names>, made by the project's own build system`, and runs `ninja <targets>` in the project's build tree (`GraphGenerators.make_project_targets`, as the generator needs are made). The files land where the project's build puts them, which is where the run tree (#194) takes the build tree's files from. `discover` keeps the key: the whole `[graph]` section is in `PRESERVED_TOML_KEYS` already. It is in `docs/src/config.md` and the graph guide.

Measured on ROOT v6-40-04 (graph mode, six libraries, with the other graph PRs merged locally). With the `etc/plugins` an earlier hand run had made removed, `TPluginManager::FindHandler("ROOT::Math::Minimizer", "Minuit2")` through the wrappers returned null. With `project_targets = ["move_artifacts"]`, `build` (83 s, everything else cached) had ROOT's build copy the 48 plugin directories back, and the same call returned a handler whose class is `ROOT::Minuit2::Minuit2Minimizer`.

Tests:
- `test_graph_project_targets.jl` (unit): the key read, written back by `save_config`, absent by default, refused as a non-list; the positional `GraphConfig` without it; names resolved by name or id; unknown names refused, all named.
- `test_graph_project_targets_live.jl` (dev, on a new fixture `test/project_targets_test`: a library and a target nobody depends on that copies a data file into the build tree): without the key the file is not made; with it, `build` says so, the file is there and the library builds, wraps and answers; an unknown name is refused before anything is compiled. With the call in GraphMode removed, four checks fail.
- `test_config_surface.jl`, `test_graph_mode.jl` and `test/runtests.jl` pass. Not run: the dev suite.

`GraphMode.jl` is touched in one place (the call after `check_targets`); it rebases trivially over graph-units' #196.

### 2026-12-10: the forced unit skips a row that needs a symbol defined nowhere, before the relink, binds a static member's short call, and leaves a hidden member unbound (#200)

One row whose definition reached a symbol nothing defines used to cost a library its whole forced unit (ROOT's MathCore: `IntRndm()` calling `IntRndm_impl()`); the row is now skipped with the symbol named, decided from the unit's IR against what the library loads with, and every other row stays. A static member called with its default arguments left out (`TFile::Open(path)`) is a call of its own. A member the library defines out of line and keeps hidden is not bound: counted as provided, llama.cpp's 445 hidden members shadowed ten C API functions. Every C++ library with default-argument rows builds different bytes once (the unit's preamble). Tests: `test_forced_unit_reach.jl`, `test_default_args.jl`, `test_graph_units_live.jl`, `test_default_args_live.jl`.

### 2026-12-10: Julia's signal handlers are kept across a library's open (#199)

A library may install its own signal handlers when it is opened. CERN ROOT's `libCore` does in its static initializers: it takes SIGILL, SIGABRT, SIGBUS, SIGFPE, SIGSEGV, SIGUSR2 and SIGSYS from Julia (and SIGCHLD, SIGALRM, SIGURG and SIGWINCH, which Julia does not handle). Julia's collector stops threads through SIGSEGV at a safepoint, so the first collection with more than one thread, or the one at exit, ended the process in ROOT's handler ("*** Break *** segmentation violation"). A ROOT user had to set `Root.ErrorHandlers: 0` in a `.rootrc` ROOT reads before the module loaded.

JITManager now saves Julia's handlers in its `__init__` (`_rb_save_julia_signals!`). `initialize_global_jit` opens the library first (`_rb_open_keeping_signals`), before the JIT setup, so the loader runs its initializers there. It then gives any of those signals whose handler was replaced Julia's back, and warns once per library, naming the signals. It also catches a library opened earlier by something else, since it compares against what Julia had and not against the moment before the open. Linux only; elsewhere it does nothing.

Measured on ROOT v6-40-04 (six libraries, graph mode, all the graph PRs merged locally, the wrappers as they were): `test_deep.jl` with no `.rootrc` and no `ROOTENV_USER_PATH`, on four threads, passes every step (a TH1D written to a TFile and read back), collects hard and exits 0. The one warning reads "libCore.so replaced Julia's handler for SIGILL, SIGABRT, SIGBUS, SIGFPE, SIGSEGV, SIGUSR2, SIGSYS when it was opened; Julia's are back."

Not covered: a handler a library installs later, inside a call. ROOT's interpreter (LLVM) installs a one-shot crash handler the first time it writes a temporary file, which happens when it has to build a C++ module on the fly. With the modules the project's build makes, it doesn't.

Tests:
- `test_signal_guard.jl` (unit, in a child): the saved set; a replaced SIGUSR2 put back; a signal Julia never set (SIGALRM) left alone; one warning.
- `test_signal_guard_live.jl` (dev, needs clang), on a fixture library whose initializer takes SIGSEGV, SIGBUS and SIGUSR2. Opened with a plain `dlopen`, a four-thread collection ends the process in its handler. Opened through `initialize_global_jit`, the handler is Julia's again, the library's function answers, and the child exits 0. With the guard's check removed from the open, that child dies.
- `test/runtests.jl` passes. Not run: the dev suite.

### 2026-12-10: Graph types: a member whose type one library only declares is an unknown size, not a second layout (#198)

Wrapping CERN ROOT's Hist after MathCore in graph mode stopped with: "`Fitter` has one scope (ROOT::Fit) and two layouts". It is one type. `ROOT::Fit::Fitter` holds a `ROOT::Fit::FitConfig fConfig` at offset 0x18. Under constructor homing a class's definition is in the debug information of the library that constructs it (MathCore), and a library that only holds one (Hist) has a declaration, so the member reads as size 0 there. MathCore's type manifest has the real size, 168 bytes. Hist's metadata has 58 placed members of size 0 like it.

Where two libraries' layout signatures differ, `_layouts_agree` now compares the two definitions: the same kind, record size, alignment and bases, the same placed members at the same offsets (a bitfield at the same bits), and each member's size equal where both libraries know it. A placed member that is no bitfield and has size 0 is an unknown size, skipped for size and nothing else. The owner's definition comes from its metadata, and only when it is the one its manifest's signature was made from.

Measured on ROOT v6-40-04's real metadata (Hist checked against the type manifests of Core, Thread, RIO, MathCore and Matrix, the check Hist's wrap makes): `main` refuses with the Fitter error; this branch resolves, 167 types imported, `Fitter` among them.

Tests: `test_cross_library_types.jl` gets a testset: a size-0 member on the importer's side and on the owner's side are imported; the counter-cases stay two layouts (same offsets with a known size that differs, on either side; an offset that differs; a record size that differs; a member more; a bitfield of size 0, whose bits decide). With the comparison neutered the testset fails at its first import. `test_cross_library_types.jl` (155) and `test/runtests.jl` pass. Not run: the dev suite.

### 2026-12-10: A variadic member of a class template no longer refuses its whole wrapper (#197)

Found wrapping CERN ROOT's Matrix library in graph mode (session `root-runtime`): `TVectorT<double>::TVectorT(Int_t lwb, Int_t upb, Double_t iv1, ...)`. GeneratorCpp's variadic interception passed the fixed parameters to the `@ccall` emitter as the metadata spells them, and the metadata spells a class template's receiver `Ptr{TVectorT<double>}`. That is a `@ccall` type position, so the text did not parse and `_assert_wrapper_parses` refused the whole wrapper (Matrix: every function, and Hist after it in the graph).

A fixed parameter whose spelling has `<`, `>` or `::` now goes through the plain path's own `_ccall_param_type` and `_resolve_forward_ptr`: the struct the module emits (`Ptr{TVectorT_double}`), or the empty struct it declares for a class it does not lay out (`Ptr{Bag_int}`). Every other spelling is left as it was, so no other variadic wrapper's text moves. Graph mode has no `[wrap.varargs]`, so such a function gets its base wrapper (the fixed arguments only), as before.

Tests: `test_cpp_varargs_byvalue.jl` gets two rows, a variadic member of `Box<double>` (laid out) and of `Bag<int>` (not), and checks the module parses and each `@ccall` names the emitted struct. Without the fix the module does not parse and three checks fail. Not run: the dev suite. Measured on ROOT: the Matrix wrapper is written (numbers in the run-tree PR's ROOT account).

### 2026-12-10: a graph library gets the generated units a single library gets (#196)

Inline constructors and member functions its headers define, calls with default arguments left out, objects returned by value held and ended, the standard library's strings, views, vectors, fixed arrays and functions, and thread-local accessors, for every C++ library of a `[graph]` project (`Compiler.run_generated_units!`, `GraphBuild.unit_group`). A library leaves to the libraries it links what they define, and asks about a class it only declares with their description of it. Tests: `test_graph_units.jl`, `test_graph_units_live.jl`.

### 2026-12-10: Types that share a bare name get their scoped names (#195)

**What shipped**
- `Compiler._scope_shared_names!` (parser, before any name is read): every record and enum whose bare name has two or more shapes over two or more known scopes is renamed `<scope>::<name>`, declarations included, keeping `bare_name`. The shape (`_die_shape`) is what one Julia type standing for them would state: size, alignment, call convention, each member's name, place and type, each base; an enum's integer type and enumerators. It runs to a fixed point, so a record holding a split type is split too. One at global scope keeps the bare name. Toolchain types are left out (`_dropped_by_provenance`, now shared with the provenance gate).
- `_legacy_picks` / `_mark_shared_names!`: the entry the old rule kept gets `legacy_name`; definitions the old rule saw as one Julia type are resolved so that the old `Row` is the one holding the old `Cell`.
- `GeneratorCpp`: `_shared_name_aliases` / `_shared_enumerator_aliases` bind and export the old names; a field or `Ref`/`Ptr` position spelled by a scoped name takes the emitted type (`_library_field_type`, `_record_name_as_emitted`) where it was bytes.
- `Generator.jl`: a header enum (Clang.jl names `alpha::Mode` `Mode`) whose bare name the DWARF has as a split enum is dropped, as when the DWARF kept the bare name; emitted, it was a third enum.
- `TypeImports.jl`: a bare key with one known scope matches an earlier library's split entry of that scope and bare name, and the other way round (`_scope_alternates`, `_is_scoped_twin`, `_effective_scopes`); the importer binds both names; `type_imports.json` records `owner_key`.
- Unnamed enums inside a class: `_collect_class_anon_enum!` (parser, onto the class's entry as `anon_enum_constants`), `_class_anon_enum_constants` (GeneratorCpp, after the header's constants): `<Class>_<name>` always, `<name>` only where it has one value across classes (negative check: the first build's rule bound `kLimit` to the first class).
- The conflict trap's note says what is left: "share their name and their scope, or their scope is not known".
- No bound name is taken away: `_render_enum_chunks` takes `fresh` (`_split_new_enum_names`, from `legacy_name`, which is now set even where the bare name stays an entry of its own), so an enum the split newly emits gives way to the enum that had the name. `_legacy_enumerator_aliases` keeps the old prefixed names of a kept enum's moved members. In the import section, `_type_imports_chunk`'s `reserved` and the `split_here` mark make a split import give way.

**What was found**
- The experiment's shape (size, member names and offsets) left two types that differ only in a member's type as one entry, and a record holding a split type then crossed by value with the kept member's type and no trap, where the old rule trapped it. Comparing member types and running to a fixed point fixes both.
- In C++, two units' global types of one name are merged into ONE DWARF type at the link (LLVM merges C++ types by mangled name), so the DWARF is wrong for one of them and nothing can tell. A C++ same-scope conflict comes only from anonymous namespaces and local classes; the fixture uses anonymous namespaces.
- `DWARFParser` (the llvm-dwarfdump reader for virtual classes) still keys classes by bare name, so two virtual classes of one name are one type info. A virtual call is still right (each method's own slot; vptr at 0 under Itanium): the live fixture's `virtual_calls` probe reaches an override through it. Not changed.

**Tests**
- `test/test_scoped_names.jl` (unit, new): synthetic DWARF for every case above, the old-name picks, the alias functions, unnamed enums in a class.
- `test/test_scoped_names_live.jl` (dev, new fixture `test/scoped_names_test`): built, wrapped and called from compiled functions in a child: by-value returns, references, methods, both enums, int/float `Cell`s, constants, virtual calls, the old names.
- `test/test_conflict_trap_fixture.jl` rewritten: the cross-scope functions are called and checked by value; anonymous-namespace types and C's case still trap and say why.
- `test_cross_library_types.jl` and `test_cross_library_types_live.jl` (xa has `Dir::Ctx` and `Pad::Ctx`, xb uses `Dir::Ctx` alone): one Julia type, the by-value call right.
- `test_anon_enum_constants.jl`, `test_conflicted_names.jl`, `test_determinism_fixture.jl` updated.
- ROOT's enum shapes in the fixture and the unit tests, with negative checks: `sn::EObjBits` beside the newly emitted `Pad::EStatusBits` (with nothing fresh, `kCanDelete` and `kNone` are `UndefVarError`); `Tone` and `Pad::Mode` sharing `kShared` (`Mode_kShared`, as `main`'s wrapper binds it); RIO's `kSTLstring` import shape in `test_cross_library_types.jl`.

**Run here** (Linux x86-64, Julia 1.13.4), after the rebase onto main 0824c8bf (#196, #198):
- unit: `test_scoped_names.jl` (63), `test_cross_library_types.jl` (180), `test_conflicted_names.jl` (131), `test_anon_enum_constants.jl`, `runtests.jl`;
- dev: `test_scoped_names_live.jl` (59), `test_cross_library_types_live.jl` (88), `test_conflict_trap_fixture.jl` (79), `test_graph_units_live.jl` (49);
- `unit.jl --changed`: 14,485 checks before the last three fixes.
- **Not run:** the whole dev suite, Julia 1.14, AArch64 and Windows (CI), any Hub rebuild, a ROOT build or wrap.

### 2026-12-10: Graph run tree: a graph library is loaded from where the project's own build puts it (#194)

A library may find files by its own location at run time (`dladdr`, `realpath`, a path from its directory). CERN ROOT finds its whole tree that way from where `libCore.so` is: `lib/*.pcm`, `../etc`, `../include`, and `libCling`, which it opens by name. A graph library sits at `<output>/<target>/lib/`, where none of that is, so ROOT could not start from Julia: "libCling … does not exist", then "cannot load symbol …/bin/julia: undefined symbol: CreateInterpreter", and the process ended.

`GraphRunTree.lay_out_graph` lays out `<output>/run/` as the project's build tree: every entry a symlink into it, the directories on the way to a wrapped library real, and each library a **hard link** of RepliBuild's file at the place the project's build gives its artifact (the File API's artifact path, so nothing assumes `lib/`). A hard link is the same file, so the loader keeps one copy whatever path opens it; a copy would be a second library with its own globals, and a symlink resolves back to `<target>/lib`. A relative link beside a library (`libfoo.so.1 -> libfoo.so.1.2.3`) is kept relative so it names the placed library. `preload_text` is the graph module's first submodule: its `__init__` checks that each run path is still the library's file (a library linked again after the tree was laid out is refused with "build again") and opens it, so the process knows each library by its run-tree name before a wrapper opens it.

Linux only. Elsewhere `lay_out_graph` places nothing and says nothing: Windows needs privileges for a symlink, its loader tells DLLs apart by name, and a graph library there is preloaded another way.

Measured on ROOT v6-40-04 (Linux x86-64) with a run tree laid out by hand and `Root.ErrorHandlers: 0`: `ROOT_GetROOT()` returns, `TObject_ClassName` of a `TNamed` is "TNamed", `TFile_Open` writes and closes a file, collections on four threads survive, the process exits 0, and `dl_iterate_phdr` shows one copy of each library.

**Measured on ROOT v6-40-04 with this branch** (plus #193 and #197, and a local, unpushed patch to the cross-library layout check in `TypeImports.jl`, whose real fix is another session's: a member whose type a library only declares reads as size 0 there): `build` of Core, Thread, RIO, MathCore, Matrix and Hist lays out `julia/run/`, six run paths that are the libraries' own files; `wrap` writes the graph module with the preload. With `Root.ErrorHandlers: 0` read through `ROOTENV_USER_PATH`, a Julia session on four threads loads all six (67 s), starts ROOT, makes a `TH1D`, fills it, reads `GetMean` (2.625), writes it to a `TFile`, reads it back as a `TH1D` with the same mean and entries, collects hard and exits 0. ROOT's own build reads that file (key `h`, `TH1D`, 14 streamer infos).

**When it is laid out, and where it can fail.** The run tree is laid out again at the end of every `build`, after the last link: a library linked again, or a file the project's build rewrites, is a new file (a new inode), and the old hard link would keep the old one. The graph module refuses to load when a run path is not its library's file, saying to build again. Each library's hard link is made inside the output folder (`<output>/run` beside `<output>/<target>/lib`), and a refused hard link there is an error naming both paths, never a copy. The files beside a library come from the project's build tree, which may be on another filesystem: there they fall back to symlinks, and ROOT then prints the "ROOT PCM … file does not exist" lines below and does without that data, as before this PR.

A ROOT run found one more rule, the commit before the hook: files beside a placed library are hard links of the build tree's, not symlinks. ROOT keys a C++ module's embedded dictionary data (`lib<X>_rdict.pcm`) by the module file's real directory and then looks beside the loaded library; with symlinks, "ROOT PCM … file does not exist" for MathCore, Matrix and Hist, and that data unused. With hard links, no such line.

**Alternative not taken: an install view.** Lay out `<output>/install/` from the File API's install rules instead. It would vendor as a self-contained copy, but the File API carries no `install(DIRECTORY … PATTERN)` filters (ROOT's `install(DIRECTORY lib/)` would copy cling's static archives), no RPATH fix-up and no script installers, it is not what the project runs its own tests from, and it was not measured.

Tests: `test_graph_run_tree.jl` (unit: placement by artifact path, one inode per library, links into the build tree, versioned links, refusals, `relink!` after a copy, the preload and its stale-tree refusal). `test_graph_run_tree_live.jl` on a new fixture, `test/runtree_test`: `greet` reads `<its dir>/../share/greet/greeting.txt` when it loads and opens `<its dir>/libplug.so` by path. Through the graph module as `wrap` writes it today, `greet` finds neither; opened through the run tree first, it reads the project's greeting, and its `dlopen` reaches the one copy of `plug` the wrapper calls (a shared counter, one loaded copy each). `test/runtests.jl` passes.

**The last commit is the GraphMode hooks**, at four points of `GraphMode.jl` (the coordinating session lifted graph-units' ownership for exactly these lines): `build_graph_project` lays the tree out once every library is linked for good and records each library's place (`run` in `graph.toml`); `wrap_graph_project` lays it out again and hands the pairs to `graph_module_text(…; preload)`, which puts the preload submodule first; `vendored_paths` vendors `run/`. The registry's `_store_graph_build` then makes each run-tree library its library's file again (`relink!`): a copy is a second file. The links into the project's build tree stay links, so a vendored graph whose libraries read files beside themselves needs the project's build tree. That commit is to be rebased over graph-units' PR (relinks in graph mode), which should merge first; everything before it stands without it.

The live test runs the user's flow on the fixture: build, wrap, the module `wrap` writes; an edit to `greet.c` and a second build that links greet again (each run path is still its library's file; with the build-time layout neutered, that check and the preload's own refusal both fail); `register`, and `use` from the vendored copy (one file per library there too). `test_graph_mode.jl` (150) and `test_graph_mode_live.jl` (50 + 53) pass with the hooks.

### 2026-12-10: Graph generators: an object file the project's build makes on the way to a tool is no refusal (#193)

Adding MathCore, Matrix and Hist to the ROOT graph project stopped before anything ran, with `GeneratorNeedsCompile` for three object files of `clangCppInterOp`. Hist's dependency closure reaches `rootcling` (its dictionary's tool) and, through it, `Cling` (libCling). libCling takes 31 object files as sources through `$<TARGET_OBJECTS:…>` (the File API's "Object Libraries" group). 28 come from OBJECT libraries, which `requested_sources` already leaves out; 3 come from `clangCppInterOp`, a STATIC library, so they were requested, and since a compile writes them, the plan refused the build.

The project's own build compiles those objects when it makes the tool the steps need. So a requested file in the closure of what the steps need (the same walk that decides which steps are the project's own) is that build's, and it exists once that build has run. Any other requested compile or link output is still refused, as #190 has it.

Measured on ROOT v6-40-04 (Linux x86-64): `build` with targets Core, Thread, RIO, MathCore, Matrix, Hist runs the generators (ROOT's own build makes rootcling, libCling and the libraries the dictionaries declare), links MathCore, Matrix and Hist, and extracts their metadata, in 184 s.

**Not covered.** A WRAPPED library that itself takes `$<TARGET_OBJECTS:s>` of a STATIC library `s`, and sits in a tool's closure, now reaches GraphBuild instead of the refusal, with `s`'s object files listed among its generated sources. From reading `GraphBuild._reach` (not measured): the File API lists `s` among the library's `dependencies` (it does for ROOT's libCling and `clangCppInterOp`), so `s` is a static target reached through dependencies and its IR is folded into the library, which is what CMake's link does with those objects; `_compile_reads` skips the object files themselves. The one difference: when a shared library the wrapped one links has folded `s` already, `_reach` leaves `s` out of the second (it is "behind" that library), where CMake would link the objects into both.

Tests: `test_graph_generators.jl` gets ROOT's shape (a tool linking a shared library that takes a static library's objects; the object is not refused, the tool is the one need) and the counter-case (an object nothing the steps need is built from: still refused). Neutering the new filter fails the first. `test/runtests.jl` passes. Not run: the dev suite.

### 2026-12-10: a name several types share in one library no longer refuses the next library's wrap (#192)

**What shipped.**

- In graph mode, each library's types are checked against the libraries wrapped before it: same scope and two layouts is an error, since two libraries compiled with different views of one type must not both be wrapped. A name marked `conflict` on either side is now left out of that check: it is neither imported nor an error, and stays the importing library's own, with a report line (`_resolve_type_imports`).

**What was found.**

- ROOT's `libCore` has two classes named `TContext`, nested in `TDirectory` (32 bytes) and in `TVirtualPad` (16 bytes). The build keeps one definition per bare name and marks it `conflict`; it kept the pad's. `libRIO` knows only the directory's. The check read that as "one scope (TDirectory), two layouts" and refused RIO's whole wrap, for what is no ODR violation: the mismatch is the bare-name key, not the libraries.
- Six more names in ROOT's Core and RIO are in the same position (`EStatusBits`, `EState`, `ELogLevel`, `EMode`, `ESTLType`, `EValues`).

**ROOT with this branch** (v6-40-04, Core, Thread and RIO): all three wrappers are written and the top module loads them in 46 s in a process of its own; `TROOT::RootVersionCode()` is 403460, a `TNamed` built from Julia reads back its name and title, RIO has 12,123 functions, and `TContext` is 32 bytes in RIO and 16 in Core. The process then ends badly at exit: ROOT tries to start its interpreter and cannot find `libCling` beside `libCore`. That is the next item, not this change's.

**What this does not do.** The two types still share one entry inside Core: a by-value crossing of either is a trap, and one enum's enumerators are bound nowhere. Giving each its scoped name (`TDirectory::TContext`) is a separate change, in progress.

**Tests.** `test/test_cross_library_types.jl` (146 checks; new: the owner has several types of the name, this library has, and a conflicted name with equal layouts is still not imported; the plain two-layouts error is unchanged).

### 2026-12-10: a member function and a static function of one name are both callable (#191)

**What shipped.**

- A class with `Text name()` and `static const char* name(Kind)` now has both as methods of one Julia function: `name(object)` calls the member, `name(kInt)` the static. The static's first parameter takes its strict type (the enum as itself; a pointer as the Union of what callers pass for its target); the receiver stays `::Any`, as it always has (`_integer_width_overloads`).
- Where nothing tells the static's argument from an object (it takes a pointer to the class itself, or a `void*`), there is still one method, and `wrap` names the function that is not reachable, as before.
- The dedup drops a wrapper chunk when ANY of the functions it defines is taken by a later chunk, not only when all are (`_dedup_method_chunks`). A chunk is one C++ function and may define two Julia functions (`f` and `f_ptr`).

**What was found.**

- ROOT's `libCore` wrapper, about 190,000 lines, was refused by `_assert_no_duplicate_methods` for a single signature: `TDataType::GetTypeName()` returns a `TString` (one function), and the static `GetTypeName(EDataType)` returns a C string (two functions: the `String` one and `_ptr`). Both were `(::Any)`; the member's chunk claimed the name, and the static's chunk was kept whole because `_ptr` was still free, so the name was defined twice.
- Reproduced without ROOT on a 20-line library before anything in `src/` changed; with both functions returning the same kind of thing the same pair was a silent loss of the static overload instead of a refusal.
- The prediction skipped every position where any function of the set had its receiver, so a receiver beside an ordinary parameter was never compared.
- No Hub package is affected: their C++ metadata has one member/static pair of equal arity (msdfgen's `DistanceMapping::inverse`), whose static takes a record by value and was never grouped with the member.

**Tests.** `test/test_member_static.jl` (unit, 25 checks: the prediction on synthetic rows, the dedup on synthetic chunks, the C++ generator on synthetic metadata). `test/test_member_static_live.jl` (dev, 27 checks on the new fixture `test/member_static_test`: every function says which of the two ran, called from compiled functions in a child). Negative checks: with the receiver branch skipped, 10 unit checks fail and the fixture's wrap is refused; with the dedup asking `all` again, 2 fail.

### 2026-12-09: graph mode builds a project's own code generators (#190)

**What shipped.**

- A generated source whose build step runs one of the project's own programs (ROOT's `rootcling`), or reads one of its libraries, was refused before anything ran (`GeneratorNeedsCompile`). `GraphGenerators.run_generators` now has the project's own build make exactly those artifacts first (`ninja <artifacts>` in the build tree: its compiler, its flags, its link), then runs the generator steps as before. Nothing else of the project is compiled or linked that way.
- A need is a tool a command runs (`:tool`), a file a step declares that a compile or a link writes (`:input`), or a library the command names (`:named`). One need per artifact: cmake writes a tool a command `DEPENDS` on twice, and the declaration is kept.
- A step the project's build runs on the way (a header the tool is compiled against, the dictionary of a library another dictionary reads) is that build's own (`GeneratorPlan.project`). It is found by walking what the needs are built from, order-only inputs included, and left out of the narrowed manifest.
- Still refused before anything runs: a file the graph itself lists as a generated source that a compile or a link writes (`:requested`). A project build that fails is `GeneratorNeedFailed`, with the project's own compiler output, and no generator step has run.
- `build` prints which targets the project's build system will make before it starts (`GraphMode._announce_generators`).

**What was found.**

- Running such a step from both builds is not harmless. With the walk that finds the project's own steps disabled, the second `build` rebuilt the tool and the library every time (`[1/5] Building C object … gg_dictgen` where it now says `no work to do`): the narrowed manifest rewrote the dictionary, and the project's ninja saw it newer than everything built from it.
- Graph mode's scope for a selected library is its whole dependency closure, the tool included, so a header the tool is compiled against is requested too. It comes back as one of the project's own steps.

**Tests.** `test/test_graph_generators.jl` (unit, 96 checks; new: a tool as a need with ninja's spelling, a declared and a named library, the refusal that remains, a step reached through an order-only input of the tool's compile, rootcling's shape, one need per artifact). `test/test_graph_generators_live.jl` (dev, 60 checks with cmake, ninja and a C compiler; new: the tool made by the project's build and nothing else, rootcling's shape with the values each dictionary must hold, a second run that builds nothing, a tool that does not compile, and the fixture built, wrapped and called as a `[graph]` project). The fixture `test/graph_generators_test` gains a dictionary tool compiled against a generated header and two libraries whose dictionaries it writes, the second reading the first's library and side file.

Negative check: with `_closure!` redefined to return nothing (exact signature), 4 unit checks fail and 2 error, and 5 live checks fail.

### 2026-12-08: `std::array` as a Julia tuple, and a vector of them as a Julia vector of tuples (#189)

**What shipped.**

- `std::vector<std::array<T, N>>` takes and returns a Julia `Vector{NTuple{N, T}}`, at one and two levels, out-parameters included: earcut's `const std::vector<std::vector<std::array<double, 2>>>&` takes `[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]]`. Nested arrays (`NTuple{3, NTuple{3, Cdouble}}`), and elements that are an enum, `bool`, a pointer or a library struct.
- A `std::array<T, N>` parameter by value, `const&` or `&&` also takes a tuple of `N` (converted element by element; one that does not fit is an `InexactError` before any C++ runs) or a `Ref` of one; by a reference the function writes, a `Ref{NTuple{N, T}}`, written in place. What it took before still passes. Where two overloads take a tuple of as many elements of different types (`pick(const std::array<int, 2>&)` beside `pick(const std::array<double, 2>&)`), each takes its own exact tuple.
- A `std::array` taken only by reference had no usable Julia argument before (`Ref{array_int_4UL}` of an empty placeholder struct); it now takes a tuple.
- A function returning a `std::array` by value returns its tuple (`NTuple{N, T}`, the bytes of the struct the call returns), and one returning `const std::array&` returns a copy read from the address. What it returned before is `<name>_struct` (the struct) and `<name>_ptr` (the address), each left out where the library has a function of that name. Such a function takes the thunk path.
- The wrapper's struct for a `std::array` converts to its tuple and back (`Base.convert`, by its bytes), so the struct from `<name>_struct` or a member goes wherever the tuple is taken. A `Vector` of the struct passed where a function rewrites a `std::vector<std::array<T, N>>&` gets back what was written; before the conversion back existed it failed with a `MethodError` after the C++ call had run.

**How, by concept.** The name `array<…>` only nominates. The build's ownership unit (step 4d) gets a new block, `OwnershipUnit.FIXED_PREAMBLE`, written only into a unit that has such a row, which asks the compiler, at compile time, whether a value of the type has its first element at its own address (`data()`, or `[0]` before C++17) and says how many (`size()`), and whether the type is exactly that many elements and nothing else. The answer is stated in instantiation names (`fixed_facts`, `fixed_leaf`) and lands in the metadata as `ownership.fixed_arrays` and an array entry's `leaf.fixed`. The block compiles no function: a fixed array's bytes are its elements, and an `NTuple` is those bytes. Nothing in Julia reads `_M_elems` or `__elems_`. Checked against clang and gcc at C++14, 17 and 20: `std::array` of every kind is one; `std::span<char, 8>`, `std::vector`, a zero-length array, a class whose `data()` points elsewhere, and a class named `array` with one more member than it counts are none.

**What was found.**

- The element-name match in `_array_leaf_struct` squashed spaces only, and the compiler writes `std::array<double, 2ul>` where the debug information writes `array<double, 2UL>`; its message then said the layout was not in the debug information, which was false where the struct existed. It now matches modulo an integer literal suffix's case (`_same_type_spelling`); the message says what it knows (a standard-library layout is kept only where crossed by value; a spelling that differs in `const` or `*` placement is the case still open). For metadata built before this change, an `array<…>` element is matched as it always was, so a re-wrap of old metadata is byte for byte, and its reason says to rebuild.
- `_promote_toolchain_records!` was not widened: the element type does not need a struct, so no other package's wrapper moves.

**Tests.** `test/test_stdarray.jl` (unit, 159 checks: nomination, plan, unit text, facts, metadata, the Julia types, the name match, the wrapper text, old metadata, the runtime; negative checks by redefining `_fixed_type_plan`, `_fixed_overload_positions`, `_same_type_spelling` and `_fixed_convert_chunk` with their exact signatures). `test/test_stdarray_live.jl` (dev, 74 checks on the new fixture `test/stdarray_test`: the compiler's facts, the wrapper, metadata stripped of the new keys wrapping as before, the C++ guard compiled with each of its two conditions removed, and a probe in a child through the JIT and through thunks compiled ahead of time). `test_toolchain_byvalue_live.jl`'s probe reads `std::array<double, 2>` returned as a tuple and, under `arr2_struct`, as the struct whose layout the build keeps. Every function in the fixture returns what C++ received (a sum, a count, a code).

### 2026-12-07: a method declared for const and for non-const objects calls the non-const one (#188)

- Where a C++ class has two forms of one member function, one `const` and one not, the wrapper's function now calls the one that is not `const`, as C++ does for an object that can be changed. It called the `const` one, so a form that adds a missing entry (`operator[]` on a map-like class) never added it from Julia.
- The `const` form is still the one called where it returns a value and the other an address: a number, a `String`, a vector.
- To call both, give the `const` one a name with `[wrap.rename]`, keyed by its symbol.
- A package gets this on a re-wrap.
- Tests: `test_const_twins.jl`, devtests `test_const_twins_live.jl` on `test/const_twin_test`.

### 2026-12-07: a Julia vector where C++ takes, fills or returns a `std::vector` (#186)

- A parameter declared `std::vector<T>`, `const std::vector<T>&` or `std::vector<T>&&` takes a Julia vector, and a function returning `std::vector<T>` or `const std::vector<T>&` returns a Julia `Vector`, where `T` is a number, an enum, a pointer, a plain struct of the library, another such vector, or a `std::string`. No recipe key. The elements are copied each way by functions the build compiles into the library.
- A parameter declared `std::vector<T>&`, which the function fills or changes, takes a Julia `Vector`: C++ gets a vector built from it, and when the call returns the Julia vector is resized and overwritten with what the function left. If the call throws, the Julia vector is unchanged. A range or a view is refused with an error that says to `collect` it, and one Julia vector at two such parameters of one call is refused. A C++ vector object still passes there and is written in place.
- A function that returned a vector by value now returns a `Vector` instead of the C++ object; the object is under the same name with `_held`. A `const&` return has its address under the name with `_ptr`.
- Where two C++ overloads differ only in what their vector holds, both are wrapped and told apart by the Julia vector's element type. Where one overload reads a vector and its twin writes it, the one that writes is wrapped.
- `std::vector<bool>`, a vector of what is not plain data and a pointer to a vector are what they were.
- The ownership unit no longer includes `<memory>` for a `std::vector`'s allocator, which under `-fstandalone-debug` had put `_Lock_policy` into wrappers.
- A package gets this on a rebuild, not a re-wrap.
- Tests: `test_vectors.jl`, devtests `test_vectors_live.jl` on `test/vectors_test`.

### 2026-12-06: C wrapper audit fixes (lua, cjson, libvterm under 4.6.1) (#185)

- `[wrap.varargs]` refuses `"Any"` and says to use `"Ptr{Cvoid}"`: a variadic slot typed `Any` passed the Julia object's address, so lua's `lua_pushfstring_Any(L, "%p", Ptr{Cvoid}(0x1234))` printed a heap address. `_assert_no_any_ccall_argument` no longer exempts the variadic tail. (`test_varargs_any_refused.jl`, `test_wrapper_type_bindings.jl`.)
- `member_offset` and `STRUCT_OFFSETS` know a member by the field name the struct has (`type_`) as well as its C name (`type`), C and C++; the error lists the struct's own names (`STRUCT_MEMBER_C_NAMES`). (`test_member_offset_names.jl`, devtests `test_member_offset_names_live.jl`.)
- Generated text: `__init__` at one indentation (`_init_function`), Tier-1/LTO conversion lines indented once, byte-blob `getproperty` branches indented, no empty "Forward Declarations" banner, no empty `# Arguments`, a blob's comment names members it cannot read. Parsed code equal on 14 regenerated wrappers. (`test_wrapper_text_layout.jl`.)
- A C wrapper's parameter of a bit-flag enum takes any integer, range-checked (`_bitflag_enum_type_bases`); libvterm's `vterm_keyboard_key(vt, KEY_ENTER, 0)` was a `MethodError`. Also the variadic path's fixed parameters. (`test_bitflag_enum_params.jl`.)
- Header-only enums read a negative value as negative (was `4294967295` for `-1`). (`test_header_enum_provenance.jl`.)
- Constants of anonymous enums are bound, each a `Cint` unless a value of its enum does not fit one (then the integer type Clang gives the enum), from the project's headers only; a taken name is left out and reported. libvterm's 16 `VTERM_PROP_*`/`VTERM_UNDERLINE_*`/`VTERM_BASELINE_*` constants were missing. (`test_anon_enum_constants.jl`, devtests `test_header_enums_live.jl`.)

### 2026-12-06: an installed `JLCS_jll` is used for libJLCS (#184)

When the Julia environment has `JLCS_jll` of this RepliBuild's dialect, not older than RepliBuild's own dialect version (`src/mlir/JLCS_VERSION`), with a library for the machine, RepliBuild uses that copy. Otherwise it uses its own download, as before. RepliBuild does not depend on `JLCS_jll`, never loads its module, and does not change how the dialect is released. `REPLIBUILD_JLCS=jll` forces it, and `check_environment()` names the source. Tests: `test_jlcs_library.jl`, `test_jlcs_abi_version.jl`, `test_deps_build_gate.jl`, devtests `test_jlcs_artifact_live.jl`.

### 2026-12-05: a Julia string where C++ takes a string view (#183)

- **Added:** a parameter declared `std::string_view`, by value or by `const&`, takes a Julia `String`. So does a library's own view type (fmt's `fmt::string_view`): the build's compiler says whether a type is a view of characters. The view is over the Julia string's own bytes for the length of the call, so nothing is copied and a NUL inside is a character. Beside a `const char*` or `std::string` overload of the same name the string goes there, as before. Needs a rebuild.
- **Added:** a `std::basic_string` with its own allocator takes and returns a Julia `String`, built and freed by functions the build compiles with the library's allocator. Needs a rebuild.
- **Changed:** a function returning `const std::string&` returns a Julia `String`, a copy of the library's string as it is at the call. The address it used to return is `<name>_ptr`. Reaches a package on a re-wrap.
- **Fixed:** a `std::basic_string` with its own allocator returned by value came back as its bytes with a warning, and what it owned was never freed.
- **Tests:** `test_text_views.jl`, `test_text_views_live.jl`.

### 2026-12-04: A `std::string` member of a struct reads as a `String` (#182)

A struct member declared `std::string` was 32 bytes nothing could read. On an object Julia holds, `o.name` is now a `String`; through a pointer the library returned, and through a struct inside a struct, `RepliBuild.member(x, :a, :b)` reads C++'s `x.a.b` where the object is. A string with its own allocator and the `first` of a `std::pair` read the same way. A struct copied out of C++ keeps the bytes: a string points at its own characters, and a copy is stale once the string changes. Wide strings, arrays of strings and pointers to strings are not read. A wrapper gets this on a re-wrap. Tests: `test_string_members.jl`, `test_string_members_live.jl`.

### 2026-12-04: The LLVM floor for C++ libraries is 22 (#181)

RepliBuild asked for LLVM 21 or newer and was tested on 22 and 23. With clang 21 a `std::string` parameter of a wrapped function took no Julia `String`: that compiler does not name a constructor on its in-class declaration, which is where the build looks for one. The floor is now 22, and with an older LLVM `check_environment()` says so instead of building. C libraries are unaffected. Tests: `test_doctor_llvm_probe.jl`, `test_llvm_prefix_search.jl`.

### 2026-12-04: A `std::string` in a `std::function`'s call is a Julia `String` (#180)

A Julia function C++ calls through a `std::function` gets a `String` where the signature takes `std::string` by value, by `const&` or by `&&`, and returns any Julia string where it returns `std::string`; Julia calling a held `std::function` passes a string and gets a `String`. The characters are copied by C++ the build compiles, so nothing reads a `std::string`'s layout and a string with its own allocator is the same. A string the callee writes (`std::string&`) is still an address. The convention number is 2, and a library built at 1 keeps working without a rebuild. Found on the way: two `std::function` types that differ only by `&` have one Julia name, and the wrapper defined its maker and its call method twice, which refused the wrap; such a name now defines neither, and `wrap` says so. A package gets text on a rebuild. Tests: `test_std_function.jl`, `test_std_function_calls.jl`, `test_std_function_live.jl`.

### 2026-12-03: a function with a local class or a lambda keeps its parameters (#178)

- **Fixed:** a C++ function whose body has a local class with member functions, or a lambda, could be wrapped without its DWARF parameters. It was then described from its demangled name, with parameters named `arg1`, `arg2` and typed `Any` where it takes a record by value, or as a member function with unnamed parameters. Such functions now get their own names and types. On seven of the Hub's C++ libraries this is 59 functions and the parameter names of 149 more. Needs a rebuild.
- **Tests:** `test_dwarf_attribution.jl`.

### 2026-12-02: A Julia function where C++ takes a `std::function` (#177)

A wrapped function that takes `std::function<R(A...)>` by value, by `const&` or by `&&` takes a Julia function, a closure or any callable. The library may keep it: it lives as long as any C++ copy does and is released once. The build compiles a maker per type and its compiler states the call's types; the wrapper has one plain C function per signature. A Julia error becomes a C++ exception and comes back as the error it was, or is kept where C++ cannot throw (`noexcept`, a library thread). While C++ holds a Julia function, thunk calls are collection-safe: a callback from a library thread otherwise hung at its first collection. `M.<type>(f)` makes one to keep. Carried: numbers, enums, pointers and references; refused by name: a class by value, `long double`. Found on the way: a generated unit's standard headers put their enums into every wrapper, and a helper the demangler could not read was wrapped as a function. One type has one row under every spelling a signature gives it: a function described from its demangled name spells `std::function<int (int)>` where the DWARF spells `function<int (int)>`, the unit's compiler says the two are one type, and the wrapper has one C function for it (CI's LLVM 22 cells had two; clang 21 and 22 leave a function with a lambda without DWARF parameters, which is logged as an open problem). A package gets this on a rebuild. Tests: `test_std_function.jl`, `test_std_function_live.jl`.

### 2026-12-02: A `std::function` Julia holds, and calls (#177)

A `std::function` returned by value, refused until now, is built in the caller's buffer and held where C++ built it, ended once. It, and one behind a pointer, are called from Julia with call syntax; an empty one is a `CxxException` naming `bad_function_call`, not the end of the process, and a Julia function C++ holds throws its own error when called this way. Where the build did not describe the type the call stays refused. Tests: `test_std_function_calls.jl`, `test_std_function_live.jl`.

### 2026-12-02: `[types] instantiate`: functions the build compiles from the headers (#176)

A function template has no code until something names one of its instances, and an inline function none until something calls it, so a header-only library (Boost.Math) or a function the library never calls (Jolt's `JPH::RegisterTypes`) needed a hand-written file of explicit instantiations. `[types] instantiate` names the functions, one C++ spelling per entry, with the parameter list of the overload meant where the name is several. A generated unit takes each one's address; the functions reach the wrapper under their own names and the export table under `visibility = "hidden"`. An entry that cannot be compiled is a build error naming it. Measured on boostmath: the 133-line shim deleted, the same 90 functions bound, `test_deep.jl` 70/70. Tests: `test_instantiate.jl`, `test_instantiate_live.jl`.

### 2026-12-02: `[compile] header_sources`: headers compiled once, as a unit of their own (#176)

A header that defines functions and is meant for one file, which none of the library's files is (Clipper2's `clipper.export.h`), needed a hand-written file of `#include`s. `[compile] header_sources` lists such headers in include order; the build compiles them once, as one generated file, and no other file RepliBuild generates includes them, so nothing is defined twice. Listing one also in `[wrap] shim_headers` or `[types] template_headers` is an error naming it, and so is a header that does not compile in its place. Measured on clipper2: `src/export_tu.cpp` deleted, the C API bound, 5 more functions and none fewer, tests 12/12 and 233/233. Tests: `test_header_sources.jl`, `test_header_sources_live.jl`.

### 2026-12-02: the build does not load the library it built; llama.cpp builds again (#175)

**What was wrong.** Two things, one new and one old.

- #174 made every metadata extraction ask whether a wrapper finds the constructor a `std::string` is built with, and asked by opening the freshly linked library in the build process (`Compiler._resolves_for_wrapper`), right after `create_library`'s check had opened and closed the same file. A library's static initializers run at each load. ggml's installs a terminate handler and asserts the handler was not its own already, which fails when one file is unloaded and loaded again at the same address, so every build of the Hub's llama.cpp ended in `abort()` on Linux. It was on `main` for a day and in no release.
- The check itself (`_assert_library_resolves`, once per link) and the STL table's question about undefined members (`_resolved_through_library`) were loads in the building process too, in 4.6.0 and before. A session that built a library and then loaded its wrapper loaded the final file twice, and a library that refuses that ended the session.

**How it was found.** The Linux checks were made again on the release commit after #170 and #174 (`main` at `ed7d8438`). A rebuild of the nine Hub C++ packages that record a `std::string` layout, on a copy, left eight clean and llama.cpp dead, with the stack in `_mark_string_constructors!`. #174's twelve CI cells and its Windows run were green: no fixture has such an initializer, and the Hub packages rebuilt for it were pugixml and fmt. The fixture written for the fix then died in a session that built and used it, which is the older case; John asked for that to be fixed here too (2026-12-02).

**The fix.** The building process no longer loads the library.

- **The check runs in a child process** (`_load_check_verdict`): a plain Julia opens the link-directory libraries and then the library, `RTLD_NOW | RTLD_LOCAL`, and prints one verdict line. The build reads that line, not how the child ended. The child sets the Windows error mode (a file that is not an image is a modal box otherwise) and has a time limit. A library whose initializer ends the process is now a build error with what the process printed. Where no child can be started the check is skipped with a warning. About a quarter of a second per link.
- **The two questions are read from symbol tables** (`_reached_through_handle`): the library's dynamic table (`_runtime_defined_names`: `nm -D`, or the PE export directory) for what its own handle gives, and on ELF, where a handle also searches dependencies, the C++ runtimes it names as `DT_NEEDED` (`_needed_cxx_runtimes`, from `readelf -d`), opened by soname, which is the copy the process already has. The `std::string` question then asks the runtimes a wrapper names (`StdStrings.cxx_runtime_libraries`). A name only some other dependency defines is answered "not found", and the build then compiles its own function or binds nothing: never a symbol the wrapper will not find.

**The same answers.** On the nine Hub libraries, the table answer for the string constructors against one real load of each in a fresh process: 14 of 14 symbols agree.

**Still a load.** Tier 1's pre-flight opens the library when a `[wrap.tier1] enable` package is wrapped. That tier is outside the stable claim and was left.

**Also corrected here.** #170's notes said no Hub package has a type named like a Julia number type, from the 31 metadata files on the Windows box. bullet3 has `btConvexHullInternal::Int128`: on a re-wrap eight top-level names move with it and `Rational128` becomes a struct of fields. bullet3's tests pass (80 of 80, 45 of 45). John accepted the rename without aliases (2026-12-02); the release notes and this section's head say what moves.

**Tests.**

- `test_load_check.jl` (unit, 36): no function that asks about a built library has a `dlopen` in it, read off the parsed source; the reading of the child's output, a dead child and a timed-out one included; the check on a library every host has, on a file that is not a library, and with a preload that will not load; and what a handle reaches, on a real ELF library, through a dependency on libstdc++ and without one.
- `test_std_strings.jl` (unit, 211): the `DT_NEEDED` reading on a vendored `readelf -d`, which sonames are C++ runtimes, and the constructor question on a real library.
- `test_single_load_live.jl` (dev, 23): `test/single_load_test/once.cpp` ends a process that loads one file of it twice, and counts its loads in the process's environment. A child builds it: more than one link, no load. A second child wraps it and passes and returns strings. A third builds, wraps, loads and calls in one process: one load, the wrapper's.
- Negative checks: on `main` (`ed7d8438`) the build child dies and 14 of the first 15 checks fail; on the first commit of this pull request, which fixed #174's load alone, 7 of 23 fail and the one-session child dies.
- The fixture's Windows half (`GetModuleFileName`, `GetFileAttributesEx`) has not been compiled.

### 2026-12-01: a returned std::string is read where libc++ 23 keeps its short-string bits (#174)

**What was wrong.** On Windows every `std::string` returned by value stayed the C++ object, and the wrapper said "it is a libc++ string without the `__is_long_` bit". The build had recorded the layout correctly. libc++ 23 puts `__is_long_` and `__size_` in an anonymous struct inside `__short`, so the leaf's path is `_anon1.__rep_.__s._anon1.__is_long_`, and `StdStrings.string_reader` matched `__s.__is_long_`.

**The fix.** `_named` takes the build's names for nameless members (`_anon1`) out of a path before the libc++ arm matches: C++ reaches the members of an anonymous struct as the enclosing record's own. The libstdc++ arm matches on the last component and is unchanged.

**Tests.**

- `test_std_strings.jl`: the layout this Windows box's build recorded, vendored as `_LIBCXX23`; the reader it gives; the longest short string (22) and the shortest heap one (23) read through it. With `_named` switched off, 2 checks fail.
- `test/sret_inplace_test/probe_sret.jl` called `short_str_abi_cxx11`, the name libstdc++'s ABI tag gives. It calls whichever name the wrapper has; a wrapper with neither is an error.
- Live on Windows: 2,400 calls returning short and heap strings all read right. `test_sret_in_caller_buffer.jl` went from 12 of 23 to 14 of 23, the nine left being the parameter side.

### 2026-12-01: a std::string parameter is built where no image exports its constructor (#174)

**What was wrong.** Two things.

- The parser recognised a constructor declaration with `C[124]E`. libc++ tags every member it keeps out of its ABI, so `basic_string(const char*, size_type, const allocator&)` is `…C4B9nqe230104EPKcyRKS4_` and was never recorded. `_constructor_variants` and the generator's `C1` derivation had the same blind spot.
- Recognised, it still cannot be called. It is inline; no `libc++.dll` exports it (of the members taking a pointer and a length, only `__init`, `assign` and `append` are exported); and a wrapped DLL carries it only by accident. libstdc++ exports its own, which is why Linux worked.

**The fix.**

- `Compiler._structor_marker` finds a constructor or destructor marker and reads the ABI tags after it by their length (`_after_abi_tags`). The parser, `_constructor_variants` and `_complete_object_constructor` use it.
- `Compiler._mark_string_constructors!` asks, at every extraction, whether a wrapper would find the constructor's `C1` the way the wrapper looks symbols up at run time (`_resolves_for_wrapper`: the library's own handle, then the C++ runtimes named for the host's `abi`). The answer is `string_layout.constructor_bound`.
- Where it is `false`, the ownership unit's row for that string type also compiles `replibuild_own_string_<n>` (`OwnershipUnit.string_keys`, `STRING_PREAMBLE`): a placement `new` of the type from `(p, n)`, the overload the compiler picks, returning a status so a C++ throw becomes a Julia error.
- The wrapper builds through `StdStrings.Builder` and ends the object with the destructor the DWARF names, as before.

A constructor that is found is never replaced. There is no host check in the engine: the decision is what the symbol tables say.

**Why a function and not the constructor itself.** Forced, clang emits only the `C2` variant; it would export a member libc++ deliberately keeps out of its ABI under libc++'s name; and a plain C function with a status needs no allocator argument and cannot throw through a `ccall`.

**What stays a refusal.** A wide string, a `std::string*`, and a non-`const` `std::string&`. Graph mode has no ownership step, compiles no such function, and says so beside the call.

**Side effect on Windows.** The parser now sees every tagged constructor, not only the string's. In the Hub's fmt, `std::allocator<char>` and `std::allocator<wchar_t>` gain a declared constructor, and the inline-constructor pass plans both. Nothing callable is emitted (`emitted: false`) and the wrapper's functions are the same 612, but the DLL exports four more `replibuild_force::ctor` helper symbols. pugixml's metadata and function set are unchanged apart from the string.

**Linux, argued from the code.**

- With no ABI tag, `_structor_marker` answers what the regexes answered. The audit compared old and new over the 4,057 Linux mangled names in `test/fixtures`: identical on every one.
- On libstdc++ `constructor_bound` is `true`: the constructor is exported and found through the library's handle, the lookup the wrapper already makes at run time. The emitted text is then what it was.
- `string_keys` is empty unless `constructor_bound` is `false`, so the ownership unit's text is unchanged, and with it the library's bytes and `LIBRARY_SHA`. The shared `PREAMBLE` is untouched; the new C++ is a separate block written only into a unit that needs it.
- Linux metadata gains `constructor_bound: true`. Each extraction of a library with a recorded string constructor opens the built library once more and closes it.

**Tests.**

- `test_std_strings.jl` (unit, 194 checks): the tag reading, the marker, the variants, the parser on a vendored dump with a tagged constructor, the question and its three answers, the plan with and without a builder, and `StdStrings.build_string` with stand-in C functions for each status.
- `test_ownership_unit.jl` (unit): a string row, its fourth function, the unit's text with and without one, the rows that are refused.
- `test_sret_in_caller_buffer.jl` (dev): the check that stated libstdc++'s call text now states each runtime's call exactly, from the build's recorded answer, and fails if the answer is neither. Three fixture functions whose positions must stay refusals, and two probes: no leak over 20,000 calls with an 8 KiB string, each object ended once; and the refusals.
- Negative checks by the authoring session, each the exact function neutered in its source and restored byte for byte: eight unit ones and one live, all failing their test.
- Negative checks by the audit: with `_after_abi_tags` switched off, 14 of 194 unit checks fail; with `string_keys` returning nothing and a cold rebuild, the live test reads 17 of 28 and every failing call is a refusal with the reason written beside it, never a wrong value.

**Measured on Windows** (Windows 11, MSYS2 CLANG64, clang/LLVM 23.1.4, Julia 1.13.3, libJLCS built from the 3.0.2 sources):

| | `origin/main` (`404ff02`) | With commit 1 | This branch |
|:--|:--|:--|:--|
| pkg suite | not run | not run | 139 of 139 |
| unit suite, fresh worktree | 12,542 of 12,542 | 12,551 of 12,551 | 12,668 of 12,668 |
| dev suite | not run | 92 of 99 jobs | 94 of 99 jobs |
| `test_sret_in_caller_buffer.jl` | not run | 14 of 23 | 28 of 28 from a cold build |

- The branch's numbers were read twice, by the authoring session and again by the audit, with the same totals.
- The "With commit 1" dev run is the authoring session's baseline, on a `git archive` copy of `origin/main` with commit 1 applied.
- The five dev failures are main's own on Windows: `test_toolchain_byvalue_live.jl` and `test_template_arg_records_live.jl` state libstdc++'s answers, and the three Rust live tests do not run there. Their failure lines are identical in both runs.
- Newly passing: `test_sret_in_caller_buffer.jl` and `test_tier2_pointer_args_live.jl` (36 of 39 to 39 of 39).
- Hub, pugixml and fmt rebuilt on recipes from the Hub's main (the authoring session's run; the audit compared the two builds' metadata, wrappers and export tables): the four refused string parameters now build the string, pugixml's test passes 13 of 13, and `as_utf8(as_wide(s)) == s` for 7 of 7 strings.

**Not verified.** Linux and AArch64 (this CI); Julia 1.12, which `main` does not support; a real `bad_alloc` inside the builder, which is tested with a stand-in; graph mode on Windows.

### 2026-11-30: A record or enum named like a Julia bits type moves in any text (#170)

**What was wrong.** The name screen kept a library record or enum under its own name whenever the wrapper's text did not use that name. For `Float64`, `Int32`, `UInt32`, `Int16`, `Bool` and the like, the text never does, but the metadata does: the build spells a C scalar by Julia's name (`julia_type: "Int32"` for an `int32_t`), and GeneratorC measures a member by that spelling (`_C_PRIM_FIELD_LAYOUT`, `_C_JULIA_SCALAR_BYTES`, the float test of a by-value record) before it asks the records it resolved. With

```c
struct Float64 { int a; int b; int c; };
struct holder  { struct Float64 two[2]; };
```

`holder` was emitted as 32 bytes where C has 24, with a `_pad_tail` C does not have. An untagged `typedef struct { short s[3]; } UInt32` and an `enum Int16` were misread the same way, and every member after such a field had the wrong offset. No error at wrap or at load.

**How it was found.** `abi_fuzz.jl --ident`, seeds 1 to 120, on Windows: 4 failing checks of 5,508, all in seed 38 built as C. The generated `struct Float64` is 16 bytes on Windows and 8 on Linux, where reading it as Julia's `Float64` gives the right size by accident. That is why the same seeds were clean on Linux.

**The fix.** `NameScreen._record_name_refusal`: a record or enum whose name a module that has bound nothing knows as a `DataType` of plain bits moves to `c_<name>` in any text (reason `:scalar_type`), beside the existing `:unbindable` case. It asks Julia and keeps no list, so a spelling a later table starts to read is covered already. `Integer`, `Tuple`, `Ptr`, `String`, `Dict` and `Any` are not bits types and are judged from the text as before. The move is made in the metadata the generators read, so every layout reader sees `c_Float64`; a member's `julia_type` follows only where its `c_type` named the record, so a real `uint32_t` member beside a library `UInt32` keeps Julia's type.

The wrap reports each one: ``type `Float64` is bound as `c_Float64`: the wrapper spells C types with Julia's own `Float64`, and a member of the library's type of that name would be measured as Julia's``.

**What changes for users.** A struct or enum named like a Julia number type has a new name (`docs/src/release-notes.md`, under 5.0.0's "Wrapper names that change"). Under the old name, any struct holding one was wrong. None of the 3,846 types in the 31 Hub metadata files on the Windows box has such a name, so no Hub wrapper changes.

**Also fixed.** `test/identifier_names_test/probe.jl` stated LP64's offset (16) for the member after `long _anon1[2]`. It is `2 * sizeof(Clong)`. This was the one red line of `test_identifier_names_live.jl` on Windows.

**Tests.**

- `test_identifier_names.jl` (unit), new testset:
  - the predicate's answer for thirteen bits-type names and ten that are not;
  - `_screen_records` on made-up metadata, in a probe generation and in a final one;
  - the C generator's structs evaluated in a module and measured: `sizeof(holder) == 0x18`, and the offsets of every member of a struct mixing the three kinds with real scalars.
- `test_identifier_names_live.jl` (dev): `test/identifier_names_test` gains `struct Float64`, an untagged `UInt32`, `enum Int16` and two structs holding them, by value both ways. A child checks sizes, offsets, values and that the module binds none of the three names itself.
- Negative check, the predicate's `:scalar_type` answer removed: the unit test reads 32 for `sizeof(holder)`, and the child reports the module binding its own `Float64` and `sizeof(twice) = 32, not 24`.
- `test_name_screen.jl` now states the new rule: `Cvoid` and `Int` move in a text that does not use them. `test_name_screen_live.jl` pins the move of `Bool`, `Cvoid`, `Int`, `Cstring` and `UInt8` and no longer the reason; the names its wrappers bind are unchanged.

### 2026-11-30: Section 1 of the release gate, run on Windows (#170)

Windows 11, MSYS2 CLANG64, Julia 1.13.3, LLVM/MLIR/clang 23.1.4, libJLCS built from the 3.0.2 sources. `docs/updates/NEXT_RELEASE.md` has the evidence per box.

| | Release commit (38b3611) | With this change |
|:--|:--|:--|
| pkg suite | 139 of 139 | 139 of 139 |
| unit suite | 12,474 of 12,474 | 12,554 of 12,554 |
| dev suite | 91 of 99 jobs | 92 of 99 jobs |
| `abi_fuzz.jl`, seeds 1 to 60 | 2,786 checks, none failing | the same |
| `abi_fuzz.jl --ident`, seeds 1 to 120 | 4 failing of 5,508 | none failing of 5,508 |
| `cpp_type_matrix.jl` | 161 cases, none crashing | not run again |

- **The seven red dev jobs are the same before and after**, with the same failing expressions, and none is a wrong call the release claims to make right:
  - `test_sret_in_caller_buffer.jl`, `test_tier2_pointer_args_live.jl`: a Julia `String` is not taken for a `std::string` parameter under libc++, which the release notes name as a limit on Windows. The call is a `MethodError`.
  - `test_toolchain_byvalue_live.jl`, `test_template_arg_records_live.jl`: the tests pin libstdc++'s member names and layouts. Read the libc++ way, the values are the library's.
  - `test_rust_build_live.jl`, `test_rust_thunks_live.jl`, `test_rust_wrap_live.jl`: Rust is not supported on Windows.
- **`Pkg.build` did not rebuild a stale libJLCS.** It reported the dialect "already built and loadable": its check compares the dialect's ABI number and LLVM's version, and the 3.0.2 sources change neither. The library was rebuilt with `src/mlir/build.sh`. Noted in the gate file; not fixed here.
- **The type-matrix box is left open.** The matrix ran (161 cases, no crash); five cases read `WRONG`, and all five are the probe expecting libstdc++'s layout or a `String` where libc++'s `std::string` is not decoded. Whether a Windows matrix reading is part of the gate is John's call.

### 2026-11-29: the release branch: dialect 3.0.2, and a C enum keeps the name 4.6.0 declared it under (#168)

- **Shipped:** `src/mlir/JLCS_VERSION` is 3.0.2, built with BinaryBuilder for x86-64 and AArch64 Linux and published as `jlcs-v3.0.2`; `Artifacts.toml` and the Yggdrasil copy of the recipe name it. The C generator binds the library's own spelling of an enum as a `const` of the type it declares under the sanitizer's name, and exports it (`Wrapper._legacy_enum_type_aliases`): only where that spelling is a plain identifier Julia binds, that a module which has bound nothing does not know, and that nothing else in the module binds.
- **Found:** the release audit read #160 against the support page's rule for wrapper names. Four enum types of the Hub's packages had changed name on a re-wrap with the old name bound nowhere: curl's `__socket_type`, sundials' `SUNErrCode_`, miniaudio's `ma_dr_wav__metadata_parser_stage` and raylib's `drwav__metadata_parser_stage`. Both published libJLCS builds, 3.0.0 and 3.0.1, have the stack-slot overrun #163 fixed in the sources.
- **Tests:** `test_enum_legacy_names.jl` (unit, 45). With the rule returning nothing, 18 of 44 fail or error; with its check against the module's other names removed, the wrapper is refused for a name bound twice. The four Hub packages re-wrapped on a copy carry one alias each and pass their tests.

### 2026-11-29: a C++ bitfield record's member getter reads through a Ref it holds (#167)

**What was wrong.** For a member that is not a bitfield, in a record that has bitfields, GeneratorCpp wrote

```julia
function get_n(s::BF)::Cint
    p = pointer(collect(s._data)) + 4
    return unsafe_load(Ptr{Cint}(p))
end
```

The array `collect` makes is referenced by nothing once `pointer` has returned, so the load reads memory the collector is free to take. No wrong value was observed: the session that noticed it ran 20,000 compiled calls on each Julia. It is wrong all the same, and its twin in the byte blob's getter (`pointer_from_objref(Ref(x._data))`, fixed in #165) did return garbage from compiled code. imgui has about 300 such getters.

**The fix.** The getter binds a `Ref` of the bytes and loads under `GC.@preserve` of that binding, as the byte blob's getter and setter do:

```julia
buf = Ref(getfield(s, :_data))
return GC.@preserve buf unsafe_load(Ptr{Cint}(pointer_from_objref(buf) + 4))
```

It also no longer allocates an array per read. The C generator's getter of the same kind already preserved its array and is unchanged.

**What changes on a re-wrap.** The text of those getters in C++ wrappers that have bitfield records; nothing else.

**Looked at and left.** The union accessors of both generators load through `pointer_from_objref(u)` of their own argument with no `GC.@preserve u`. The caller holds the argument, and nothing between taking the pointer and the load can run the collector, so I left them; adding the preserve would be stricter and would rewrite every union accessor's text in every wrapper.

**Tests.** `test_cpp_mutable_records.jl`, a new testset: a bitfield record with an `int`, a `double`, a `long long` and a pointer member; each getter's text binds what it loads from and preserves it, and each is called from a compiled function, with the collector run between calls. With the emitter put back, 9 of its 23 checks fail (the text ones; the values still read right, as they did before). `CLAUDE.md` extends the rule under "JLCS dialect and ABI". Run locally on this branch: the pkg suite, that file, `test_char_bitfield_emission.jl` and `test_char_bitfield_live.jl`.

### 2026-11-29: A C++ wrapper's variadic call takes a by-value verdict (#166)

**What was wrong.** GeneratorCpp's `[wrap.varargs]` interception passed `generate_vararg_wrappers` only the `long double` and unmapped-type traps. A fixed parameter or a return that crossed a record by value went into the `@ccall` with Julia's own layout. Julia's struct for `fd` is `a::Cfloat; _pad_0::NTuple{4, UInt8}; b::Cdouble`, and Julia classes the padding bytes INTEGER where C++ has SSE. So `take_fd_and(fd(1.5, 2.5), 0)` read its count from a general register holding the float's bits and walked off the end of its arguments. A bare SIMD vector (`NTuple{4, Cfloat}`) and an `Int128` were passed the same way, unchecked. A non-variadic C++ function crossing any of these goes to its thunk; a variadic one has no thunk to go to.

**The fix.** The verdict lives in `DispatchLogic.jl`:

- `_plain_call_refusal` holds, for one crossing, the reasons `is_ccall_safe` sends a function to its thunk: a class passed through a temporary's address, a name several types share, an empty class, a SIMD vector or a record holding one, a 128-bit integer, and (second commit) padding the Julia struct holds where C passes none. `is_ccall_safe` used to check these inline and now asks this function. A new kind of value no plain call carries goes there, and both paths see it.
- `vararg_crossing_refusals` returns one phrase per fixed parameter and for the return. It covers what `_plain_call_refusal` names, plus any other record, union, standard-library container, or type the table does not lay out (`FunctionGen.by_value_crossing`, the thunk's own verdict). GeneratorCpp's variadic path passes it to `generate_vararg_wrappers` as `trap`, after `long double` and unmapped types. GeneratorC is unchanged; its variadic path already takes `_c_byvalue_verdict`.

I chose refusal over a call for every record by value, including one a plain call would carry right (`struct id { int a; double b; }`):

- The right call for a record is the thunk's, and no thunk can make a variadic call.
- The gate lets a `noexcept` function pass a record to `ccall` only after proving the Julia struct against it. The variadic path makes no proof.
- Measured on the Hub, no C++ variadic function crosses a record by value, so the refusal costs no Hub function.

The answer is the same on SysV, Win64 and AAPCS64, apart from which reason names a padded record.

**Not done.** A C++ variadic call still does not check whether the function may throw (a throw through `@ccall` is `std::terminate`) or whether it is virtual (the `@ccall` calls the symbol statically). Neither is a by-value question. Refusing functions that may throw would refuse every Hub variadic, since none is `noexcept`. Both are logged under "Open problems" in `CLAUDE.md`.

**Byte-for-byte evidence.** Each comparison uses the unpatched base (6c9c191) and the branch:

- **Hub copies of imgui (20 variadic functions) and box2d (2):** copied into a scratch directory, re-wrapped with JIT dispatch by each version, and diffed as whole wrappers. They are identical apart from the baked library path and `# Generated:`, at both commits. The Hub checkout was not written to.
- **`argument_names_test` built as C++ (`an_sum`):** whole wrapper identical apart from the path.
- **`padding_class_test` built as C++:** only `take_fd_and` and `take_fd_and_Cint` change. Every function left in the wrapper now goes through a thunk, so the wrapper no longer has a `DISPATCH_TIER` table; it is derived from the emitted calls.
- **The unit test's synthetic C++ module:** exactly the six functions that cross by value change (twelve names). Every kept function is identical.
- **`is_ccall_safe` asked without padding:** the same answer old and new for all 26,491 functions in nine C++ metadata files (bullet3, clipper2, fmt, jolt, llamacpp, pugixml, imgui, box2d and the fixture). It is also the same with every function forced `noexcept`, which makes the by-value checks decide (2,465 are refused).

**Tests.**

- `test/test_cpp_varargs_byvalue.jl` (unit, 198 checks). It covers:
  - the verdict for every parameter and return kind, on each of `:sysv`, `:win64` and `:aapcs64`;
  - that the gate gives the same reasons;
  - GeneratorCpp end to end over synthetic metadata: traps under the base name and the overload names, and the kept `@ccall` lines pinned to the base's text.
- `test/test_cpp_varargs_byvalue_live.jl` (dev, 15 checks, locks `padding_class_test`). It builds `test/padding_class_test` as C++ with the new `variadic.cpp`, wraps it, and runs `probe_cpp_varargs.jl` in a child process. A record, a union or a returned record by value is refused with its reason. `sum_ints` and the record passed through a pointer give the right values. The non-variadic `take_fd` through its thunk gives 17.5.
- Negative checks, each made by redefining the function with its exact signature, keywords included:
  - `vararg_crossing_refusals` returning nothing: 94 of 198 unit checks fail. The live test's child crashes with SIGSEGV at its first variadic call, and 8 of 15 live checks fail.
  - `_plain_call_refusal` returning `nothing`: 47 unit checks fail, 6 of them in the gate's testset.

### 2026-11-29: A noexcept C++ function crossing a padded small record takes its thunk (#166)

**What was wrong.** A C++ function that cannot throw is a plain `ccall` when the records it crosses allow one (`is_ccall_safe`, `_crosses_small_blob`). GeneratorCpp emits `struct fd { float a; double b; }` with `_pad_0::NTuple{4, UInt8}`. `ccall` classes an eightbyte from every field in it, and padding written as bytes is INTEGER, while C classes it from the members alone: SSE. The gate counted bytes over a float only where a member was written as bytes, never a padding field. On x86-64 SysV, with no error:

- `double take_fd_nx(fd) noexcept` returned 0.0 for 17.5;
- `take_df_nx` returned 15.0 for 17.5;
- `take_fp_nx` returned 1.0 for 16.0;
- `give_fd_nx` and `give_outer_nx` returned garbage records.

Without `noexcept` the same functions go through their thunks and are right.

**The fix.** `_plain_call_refusal` now asks the C generator's own question, `_c_padding_misstated`, of the padding the emitted struct holds, against the record's SysV eightbyte classes (`sysv_record_abi`). It asks for a return and a parameter, at 16 bytes or less; a larger record is passed in memory and is not affected. `_c_padding_misstated` is called where it is, in `GeneratorC.jl`, which is not edited: both generators now ask that one function.

The padding comes from what GeneratorCpp actually emitted. `emitted_pad_ranges` reads the structs off `struct_chunks`: a field named like one of the record's members ends where the member does, and any other `NTuple{k, UInt8}` field is padding. The padding of a record held by value, or in an array, is added at its member. A field it cannot place makes the whole record padding, which sends the crossing to the thunk.

GeneratorCpp passes the reader to `is_ccall_safe` and to `vararg_crossing_refusals`, so the variadic path names the padding reason too. A caller that passes nothing gets the old answer. Win64 and AAPCS64 pass these records by size, as the Julia struct is passed, and are not asked.

Only the tier moves: no struct's field list changes. If the emitter stops writing a padding field where Julia's alignment already gives the gap, the question answers no by itself. The C generator's own padding decision, John's call in "Open problems", is untouched.

**The union half.** A C++ wrapper's `ccall` path does not have it. A named union by value, or a record holding one by value, already goes to the thunk: `_is_struct_unsafe` refuses a union, and `_record_natural_layout` refuses a record with a union inside. The live test confirms it on both the base and the branch: `take_fu_nx`, `give_fu_nx`, `take_mixed_nx`, `take_iu_nx` and `take_holds_fu_nx` all take the thunk and give the right values.

**What moves.**

- **The Hub's C++ packages: nothing.** I asked the gate with and without the padding question for every function of eight copies (bullet3, clipper2, fmt, jolt, llamacpp, pugixml, imgui, box2d), reading padding off each copy's own wrapper text. That is 26,469 functions and 1,703 records with padding fields, and none moves. imgui and box2d were also re-wrapped with the branch: whole wrappers identical apart from the path.
- **The fixture: exactly the seven padded `noexcept` functions** (`take_fd`, `give_fd`, `take_df`, `take_fp`, `take_outer`, `give_outer`, `take_fd_in_array`).
- `tail`'s functions were already thunks: its DWARF size is more than its members lay out to, so `_record_natural_layout` refuses it.

**Tests.**

- `test/test_cpp_padding_class.jl` (unit, 139 checks). It covers:
  - the padding read off GeneratorCpp's own text for `fd`, `df`, `fp`, `tail`, `outer`, a record in an array, the agreeing records, a union and a blob;
  - that a struct with no padding field is a plain call;
  - the gate per `:sysv`, `:win64` and `:aapcs64`, for parameters and returns: the padded ones take the thunk on SysV only, the records Julia and C agree on (`id`, `di`, `ff`, `big`) stay on `ccall` when `noexcept`, and unions stay on the thunk;
  - the shared reason for a return and a parameter (`tail`'s padding-only return is let through);
  - the variadic path's phrase;
  - GeneratorCpp's routing.
- `test/test_cpp_padding_class_live.jl` (dev, 34 checks, locks `padding_class_test`). It builds the fixture as C++ with the new `noexcept.cpp`, checks the tier each `noexcept` function takes, and calls all 22 from a child through `probe_cpp_noexcept.jl`: every value is right.
- Negative checks, with the exact signatures:
  - `emitted_pad_ranges` returning `key -> nothing`: 37 unit checks fail. In the live child `take_fd_nx` = 0.0, `take_df_nx` = 15.0, `take_fp_nx` = 1.0, `take_outer_nx` = 0.0, and garbage returned records; 9 of 34 live checks fail.
  - `_c_padding_misstated` returning `false`: 24 unit checks fail.
- `test_cpp_varargs_byvalue.jl` and `probe_cpp_varargs.jl` now accept `fd`'s padding reason as well as "a record" (the prefix "takes `fd` by value (a record" holds on every host).

**Suites,** on Julia 1.13.4 and 1.14.0-beta1, with a local libJLCS that includes PR #163: `runtests.jl` green on both; `unit.jl` 12,299 / 12,299 on both; `devtests.jl` 7,605 / 7,605 on both (99 jobs).

**Also here.** The padding fixture's `union mixed` is `long long`, so its members are eight bytes on Windows too (the last commit of the padding work, which missed #164), and the `noexcept` probe builds that union from a `Clonglong` to match. `CLAUDE.md`'s "Open problems" is consolidated across the three pieces of work: the variadic and `noexcept` entries are closed, and one is added for what is left (a C++ wrapper still writes the padding fields a C wrapper leaves out, so the two wrappers of one header differ in a struct's field list; every call is right either way).

On the merged tree the pkg suite, the four new test files, `test_padding_class.jl`, `test_varargs_emission.jl` and the identifier and padding live tests pass locally; CI is the full run.

### 2026-11-29: C++ members typed by a record named like a Julia type (#165)

**What was wrong.**

- *The C++ wrapper's structs (90n, 106n).* A member whose type is the
  library's `struct NTuple` (90n) or `enum NTuple` (106n) was a field of
  Base's `NTuple`. The metadata spells such a member by the record's C name
  (`julia_type: "NTuple"`), the sanitizer emits the record as `c_NTuple`, and
  the struct loop read the spelling as a Julia type before it asked whether
  it named a record. The struct had another size than C's (8 bytes for 12,
  48 for 40), so nothing could be built, passed or returned. A member of a
  record the sanitizer renames in some other way (`union x_`, emitted `x`;
  libstdc++'s `std::__cow_string`, emitted `_cow_string`) was its bytes.
- *The thunk's record bodies (117n).* `struct Node { Cint length[2]; }`,
  where `Cint` is the library's 24-byte record: the thunk laid `length` out
  as C's `int[2]` and padded the record to its size with 40 bytes. The body
  passed its size check, and every call moved the first eight bytes and
  garbage after them, in both directions. `map_cpp_type(t, records)` read a
  bare name against the library's records but did not hand them on to an
  array's element.
- *A blob's accessor and its own argument (found by the live test of the
  first fix).* With `union x_` typed in a field, `struct keeps { int n;
  union x_ zero; }` became a byte blob, as every struct holding a named union
  is, and its `getproperty(x::keeps, s)` builds the member with `x(bytes)`
  and stores it with `convert(x, v)`: `x` was the argument. The name screen
  moves a type a function's local shadows, but read only braces and `::` as
  the places a type is written. A library `union x` held in a blob had the
  same bug before this change.

**The fix.**

- `GeneratorCpp`: `_library_field_type`, ahead of the struct loop's reading
  of Julia spellings. A member spelled by a record or enum the sanitizer
  renames, bare or under `Ptr{…}` or as an array's element, is looked up by
  its key and takes the emitted name (never re-sanitized: Bullet's
  `enum _` is emitted `c__`, which the sanitizer reads as `c_`).
- `TypeUtils`: `map_cpp_type(t, records)` hands the records on to an
  array's element (`_map_cpp_type`).
- `NameScreen._local_type_shadows`: a call's head (`x(bytes)`) is a place a
  type is written, unless the local is assigned a function, and so is
  `convert`'s first argument where it is an argument of the function (a
  local assigned a value may hold a type on purpose: `_rb_setfield_copy`'s
  `ft`).

**What was found on the way.** (The getter bug below is the main one.)

- `DWARFParser` (the llvm-dwarfdump reader behind `jlcs.type_info` and
  virtual dispatch) gave 117n's `Node` the member `("short", "Cvoid", 0)`:
  the unit also has a function named `Node`, and the line parser mixes the
  two. The `type_info` of a class with no virtual methods is not on any call
  path, and the three units pass with it; not fixed here.
- The Hub's fmt wrapper changes in one field: `system_error`'s `_M_msg`
  (from `std::runtime_error`) is a field of type `_cow_string` instead of 8
  bytes (below).

**Tests.**

- `test_identifier_names.jl` (unit): a C++ struct whose members are a
  `struct NTuple`, an `enum Ptr`, an array of `NTuple`, a pointer to one and
  an `enum _`; the thunk body of an array of a `struct Cint`; the call-head
  and `convert` shadows, and what is not one.
- `test_identifier_names_live.jl` (devtests): the fixture gains `struct
  NTuple`, `enum Ptr`, `struct boxes` holding them, and `struct pair_of {
  struct Cint two[2]; }`, called through thunks in C++; the union `x_` is now
  `c_x` in both wrappers.
- Negative checks, each fix taken out of the source in turn (the field rule
  and the array rule live in a closure and a recursive helper, so no method
  override reaches them):
  - the field rule: 5 unit failures (`one::NTuple`, `p::Ptr`,
    `two::NTuple{2, NTuple}`, `at::Ptr{Cvoid}`); with the array rule also
    out, the C++ child of the live test dies with signal 11 in the new
    `boxes` case;
  - the array rule: 6 unit failures (`[2 x i32]` and 24 bytes of padding
    for `pair_of`'s body);
  - the call head: 2 unit failures; `convert`'s argument: 2; both out, the
    live C++ case `member_types_as_declared` fails (`keeps` is not
    callable).

### 2026-11-29: a C++ byte blob's getter reads through a Ref it holds (#165)

**What was wrong.** Every getter of a C++ byte-blob struct read its bytes as
`pointer_from_objref(Ref(x._data))` under `GC.@preserve x`. The `Ref` the
pointer points into was preserved by nothing, and `x._data` is a call of the
same `getproperty`, which infers as a Union once a member is a mutable
record (a named union, a bitfield record). Compiled code then read a dead
stack slot. box2d's `b2ClipVertex.v` (a `b2Vec2` beside the union
`b2ContactID`) is garbage when read from any function, on Julia 1.13 and
1.14, and right at top level, which is where every existing check read it.
No error. On registered code and on `main`.

**How it was found.** The first fix made the identifier fixture's `struct
keeps { int n; union x_ zero; }` such a blob in C++, and the dev suite on
Julia 1.14 read `k.n` as garbage in the live probe.

**The fix.** The getter holds the `Ref` in a local and preserves it, and
takes the bytes with `getfield` (`buf = Ref(getfield(x, :_data)); GC.@preserve
buf …`), as the generated setter already did. Six templates in
`GeneratorCpp`'s blob accessor.

**Tests.** `test_cpp_mutable_records.jl`: two blobs of that shape (box2d's
and the fixture's), their generated getters evaluated in a scratch module
and called from compiled functions; the identifier probe reads members from
a function too. Negative check (the old read put back): `c.v` reads
`(4.0f-45, 0.0f0)` and `k.n` 3019 on 1.13, `(1.19f-23, …)` and 2 on 1.14,
and the text check fails.

### 2026-11-29: A small C struct leaves out padding Julia's alignment already makes (#164)

**What was wrong.** On x86-64 SysV a record of 16 bytes or less travels in
registers its members pick, one per eight bytes, and padding picks none.
The C generator wrote the padding as `_pad_N::NTuple{k, UInt8}` fields, and
Julia's `ccall` classes an eightbyte from every field in it, so padding beside
a `float` made the eightbyte INTEGER where C says SSE. Registered 4.6.0
passed such a record in the wrong registers with no error; #161 made the
call a refusal.

**The fix.** `_c_padding_fields_dropped` (GeneratorC): a struct of fields
leaves its own padding fields out when

- its padding is misstated by the rule #161 added (`_c_padding_misstated`,
  against the record's SysV eightbyte classes from its DWARF facts), and
- `_c_natural_layout` proves that Julia's layout of its fields, with no
  padding field, puts every member at its DWARF offset and gives the
  record's size and alignment (`_c_record_align`).

Every other struct keeps its fields byte for byte. The SysV classes are asked
on every host (`_sysv_classes_any_host`, never the `abi` argument), so the
same metadata gives the same field list wherever it is wrapped: consumer code
names the fields. Win64 and AAPCS64 pass such a record by its size and
alignment, which the padding fields never changed. A record holding one
(`struct outer { struct fd inner; }`) is right too: a member's own padding
reaches the verdict only while its type keeps it. The emitted struct says
why it has no padding field in a comment.

Still refused on SysV: a gap Julia's alignment does not make (`struct tail
{ int a; char b[3]; char c; int : 7; }`, twelve bytes, of which Julia's
layout of the fields makes eight), an over-aligned record (`aligned(16)`), a
member aligned beyond its type, a record holding one of those, and unions.

**What changes for a user.** Such a struct has one field fewer per gap, so its
positional constructor takes the members alone (`fd(1.5f0, 2.5)`).
`STRUCT_OFFSETS`, `STRUCT_SIZES`, the zero-initializer, `with`, the type
manifest's layout signature and layout fact are unchanged (they come from
DWARF or from the size and alignment). A re-wrap applies it.

**What was found.**

- Hub: no C struct changes. Re-wrapping a copy of the Hub's 31 C packages
  gives wrappers byte-identical to #161's apart from the timestamp and the
  root path (2,800 struct definitions compared). Read independently from the
  metadata: 734 records of 16 bytes or less, 137 with padding, none whose
  padding `ccall` misstates. So no Hub test or example constructs an
  affected struct.
- abi_fuzz, seeds 1 to 120, C mode, against #161's tables on the same
  seeds, no FAIL in either mode:
  - shape: 2,753 checks, identical (2,629 PASS, 56 GAP, 68 XFAIL). No
    shape-mode unit has such a record, on #161 or here, so this is a
    non-regression reading only.
  - `--ident`: 2,756 checks; 4 GAP became PASS (86n `with` and 104n
    `struct_size`, call and return, each a record whose padding Julia's
    alignment makes), no PASS moved. 73n's `f5` stays refused: its record is
    the twelve-byte shape (`unsigned int; char[3]; signed char; int : 7;`).
- **A C++ wrapper has the same bug on its `ccall` path, not fixed here.**
  GeneratorCpp still writes `_pad_0` into `fd`, and a `noexcept` (or C-linkage
  `nounwind`) function crossing it by value takes `ccall`:
  `_crosses_small_blob` reads only member fields written as bytes, never the
  padding fields. `double take_fd_nx(struct fd) noexcept` returned 0.0, and
  the returning twin garbage. Recorded under Open problems in `CLAUDE.md`.
  The C++ struct should follow the C one: the same header then gives the
  same field list in both wrappers (and in a graph that imports a type
  across languages), and its `ccall` path becomes right for the records
  that can drop their padding. That takes `_c_padding_misstated`,
  `_c_natural_layout` and `_c_padding_fields_dropped` moved to `Utils.jl`,
  GeneratorCpp's field loop asking them, and `_crosses_small_blob` counting
  the padding fields that remain, so a record that keeps them goes to the
  thunk. The thunks read a Julia value at DWARF offsets and need nothing.

**Tests.**

- `test/test_padding_class.jl` (unit): the two new halves of the rule, the
  refusal list per `abi`, every struct's text on SysV, three records that
  must keep their padding (one holding `tail`, an `aligned(16)` one, a
  member aligned beyond its type), and the field list equal on `:sysv`,
  `:win64` and `:aapcs64` (the loop's count asserted).
- `test/test_padding_class_live.jl` with `test/padding_class_test/probe.jl`:
  the C wrapper calls `take_fd`, `take_df`, `take_fp`, `take_outer`,
  `give_fd` and the variadic `take_fd_and` with the right values on SysV,
  `take_tail`, `take_fu`, `take_mixed` and `give_fu` are still stated
  refusals, and a new case builds `fd` and `outer` from their members.
- Negative checks, each red where it should be:
  - `_c_padding_fields_dropped(pad_ranges, classes, fields, byte_size::Int,
    align::Int)` answering `false` (the struct keeps its padding, #161's
    behaviour): unit 10 failures (the rule, the SysV refusal and call lists,
    four struct texts); live 5 failures, C only (the struct texts, three
    probe cases refused, `fd(1.5f0, 2.5)` a `MethodError`).
  - `_c_natural_layout(fields, byte_size::Int, align::Int)` answering `true`
    (the natural layout assumed, not proven): unit 13 failures (six rule
    cases; `tail`, `fda` and `ffa` lose their padding and are called); live
    3 failures (`tail`'s text, and `take_tail` called where it must be
    refused).
  - The classes asked only when `abi === :sysv` (a source edit in a copy of
    the tree): unit 8 failures, all in "the field list is the same on every
    convention" (`fd`, `df`, `fp`, `mixed_s` on `:win64` and `:aapcs64`).

- Every synthetic record's sizes hold under LLP64: the eight-byte integer
  members are `long long`, in the unit test (babba05: `mixed_s` gave `long`
  eight bytes, and both Windows unit cells failed) and in the live fixture's
  `union mixed`, whose probe wrote past an eight-byte union under LLP64.
  With the generator's `Clong` made four bytes in-process, the unit test
  before babba05 fails at that line and passes after it (81 of 81).

**Suites** (Linux x86-64, at 29498cf; after babba05 and the fixture change
the padding unit and live tests were run again on both Julias, green):

| | Julia 1.13 | Julia 1.14 |
|---|---|---|
| pkg (`test/runtests.jl`) | green | green |
| unit (`test/unit.jl`) | 12,016 passed | 12,018 passed |
| dev (`test/devtests.jl`) | 7,555 passed | 7,554 passed |

Not run: Windows and AArch64 (CI's cells), and the C++ follow-up.

CI at babba05: all twelve cells green, the Windows unit cells included (their first run failed on a synthetic record that gave `long` eight bytes; babba05 makes it `long long`). The live fixture's `union mixed` gets the same change in the next pull request (it matters only to a dev-suite run on Windows).

### 2026-11-29: a register-class record's stack slot covers the record (#163)

**What was wrong.** On x86-64 SysV an eightbyte no member is in has no class and no register:

```c
struct tail { int a; char b[3]; char c; int : 7; };   /* 12 bytes, one register */
struct alignas(16) al { double d; };                  /* 16 bytes, one register */
```

The generator states such a record `regs:int` or `regs:sse`, which is what C does. `buildCallShape` then allocated the slot as the one register (`i64`, 8 bytes), stored the whole record into it (12 or 16 bytes) and read the register back. The store ran 4 or 8 bytes past the slot. What lay there was the backend's choice. In the thunk of `int take_tail(struct tail, struct tail)` it was the saved copy of `%rbx`:

```
sub    $0x18,%rsp          ; a 24-byte frame
...
mov    %cx,0x19(%rsp)      ; the second record's last bytes, above the frame
mov    %r14b,0x18(%rsp)
...
pop    %rbx                ; comes back changed
```

The caller is Julia's compiled code. Whether it crashed depended on what it kept in that register: PR #161's new live test segfaulted in `JITManager.invoke` on CI's Julia 1.13.2 (both LLVM cells) and passed on 1.13.4, on 1.14 and on AArch64. A return had the mirror fault: the register stored into an 8-byte slot and a 12-byte record loaded from it.

It is in `main` and in registered 4.6.0, for any C++ function that takes or returns such a record by value through a thunk. Other targets size the slot by the record already (Win64 an integer of the record's size, AAPCS64 a block that covers it), and so does SysV wherever the registers cover the record, which is every record without a classless trailing eightbyte.

**Who has it.** No Hub package: the metadata of the Hub's twelve C++ packages (oneDNN left out) generates 25,908 thunk calls, and none crosses a record longer than its registers. The same scan finds the three such crossings in PR #161's fixture, so it is not blind to the shape. A library needs an unnamed bitfield at the end of a small record, or a small record aligned beyond its members, passed or returned by value.

**The fix.** `coercionSlotType` takes the record and adds bytes behind the registers when the record is longer. The registers keep their offsets, and a slot that already covered its record is byte for byte what it was.

**Not fixed by a merge alone.**
- The published libJLCS (3.0.1) has the old lowering, and it is what an install with no local build loads. `docs/updates/NEXT_RELEASE.md` gets a box for a new release of the library at the same dialect number.
- An AOT thunks library keeps the code it was compiled with until its package is wrapped again. The release notes item about wrapping again says so.
- A checkout with a local build needs `cd src/mlir && ./build.sh`.

**Tests.** `test/test_register_slot_live.jl` (dev suite) generates a module with both record shapes taken and returned, lowers it, and reads its LLVM IR: every record stored whole into a stack slot, and every record loaded whole from one, fits in that slot. That rule holds on every target and does not depend on what the caller keeps in a register. Against a libJLCS without the fix it fails naming all five slots (`%tail in a slot of i64` three times, `%al in a slot of double` twice); with it, 20 of 20. `CLAUDE.md` has the rule under "JLCS dialect and ABI".

### 2026-11-29: the by-value class probe collects before each case takes its baseline (#162)

**What was wrong.** `test/byvalue_class_test/probe_bv.jl` (the child of `test_byvalue_class_live.jl`, from the ownership work) counts the library's live objects and its destructor calls, each case from a baseline it takes itself. An object an earlier case left to the collector is ended whenever the collector next runs. On the Linux AArch64 dev cell of #160 it ran in the middle of `move_consumes_once`:

```
("move_consumes_once", "FAIL collected afterwards: nothing more: got (13, 2), want (12, 1)")
```

one destructor call and one dead object more than the case made. #160 touches nothing the case exercises, and the same cell passed on #156 and #159: the collector's timing, not the code under test.

**What shipped.** The probe's case helper runs the collector before each case, so what earlier cases left is ended before a baseline is taken.

**Tests.** `test_byvalue_class_live.jl`: 92 of 92 on Julia 1.13.4 and on 1.14.0-beta1; the pkg suite passes. The failure itself depends on when the collector runs and was not reproduced here.

### 2026-11-28: a small record whose padding C passes in another register, or in none, is refused (#161)

**What shipped.**

- **`_c_padding_misstated`** (GeneratorC): the byte ranges the emitter wrote as padding, a member's own included (`explicit_pads`), against the record's eightbyte classes from its DWARF facts (`sysv_record_abi`, one per eightbyte a member covers). A padded eightbyte that is not INTEGER to C is a misstatement; in a return, a padding-only one is let through. SysV at 16 bytes or less: Win64 passes a record by size, and AAPCS64 by size unless every member is one floating type, which has no padding.
- **`pad_offenders`** in `_c_byvalue_verdict`, so the plain path and the `[wrap.varargs]` path take it alike, with a refusal text of its own.
- **A named union's size and float risk are in the tables the verdict asks** (`blob_struct_sizes`, `blob_float_risk`), so it gets the register-class and unaligned-member refusals a blob gets.

**What was found on the way.**

- **The shape fuzzer never generated the shape.** 120 seeds, 5,500 checks, no failure: every record with a float followed by padding that was passed by value happened to be over 16 bytes. Identifier mode draws other shapes from the same generator and hit it three times in 60 seeds. A clean shape run says what those seeds drew.
- **A C++ wrapper's variadic call has no verdict on its fixed arguments**: `double take(struct fd r, int n, ...)` compiled as C++ reads `n` from the wrong register and runs off its argument list. Open, in `CLAUDE.md`; the live probe runs that case for the C wrapper alone.
- **The call could be made right instead of refused**, by leaving out a padding field where Julia's own alignment already gives the gap (`a::Cfloat; b::Cdouble` is the record exactly, and `ccall` classes it as C does). That changes the field list and the positional constructor of every such struct in every package, so it is John's call and is listed, not done.

**Tests.** `test_padding_class.jl` (unit: the rule, and the generator's text for made-up metadata under SysV, Win64 and AAPCS64). `test_padding_class_live.jl` (dev: `test/padding_class_test` built as C and as C++ from one source and called from a child; each call gives the right value or, through the C wrapper on SysV and for these shapes alone, the refusal).

Negative check, the padding rule answering "no" for everything: 10 of the unit test's assertions fail, and in the live test the C wrapper's calls are made and come back wrong (10 assertions fail), which is the defect reproduced. The C++ half is unaffected.

**The fuzzer**, as C:

| | `main`, and #160 | with this change |
|:--|:--|:--|
| shape seeds 1 to 120 (2,753 checks) | 2,629 pass, 68 expected `long double` refusals, 56 gaps | the same, check for check |
| identifier seeds 1 to 120 (2,756 checks, on top of #160) | 8 fail: wrong values in five units, a crash in one | none fails: those 8, and 6 other checks of the same functions, are stated refusals |

As C++, seeds 61 to 120 in identifier mode still fail 10 checks in three units (90n, 106n, 117n), none of them this.

### 2026-11-28: enums, enumerators, records and members with names Julia or the wrapper has a use for (#160)

**What was wrong.** Each of these is ordinary C, and each gave a module that did not load, a wrap that was refused, or an accessor that threw:

| In the library | What happened |
|:--|:--|
| an enumerator `ccall`, a `struct cglobal` | Julia lets no module bind either name: "invalid assignment location" |
| `struct Tuple`, an enumerator `Union` | a docstring on a method names `Tuple` and `Union` in the module it is in, so every documented function failed at load |
| `enum quote`, `enum __`, an enum typedef'd `macro` | the C generator declared an enum under the library's spelling and used it under the sanitizer's: text that does not parse, a type Julia refuses, or uses naming an empty stand-in struct |
| `struct _check_build_identity`, `struct _flush_cstdout` | the struct's zero-initializer was the wrapper's own function again; the wrap was refused for a method defined twice |
| a member `_pad_tail` or `_pad_0` | two fields of one name |
| a member `baremodule` | a field that does not parse |
| `union x_` as a member's type | declared `x`, and `getproperty(x::T, s::Symbol)` read `Ptr{x}` with its own argument |
| a member of type `union Ref`, `enum quote` in a record with bitfields | the getter spelled the type as the library does: Base's `Ref`, or text that does not parse |
| a member `_anon1` beside a nameless member | the build's made-up name for the nameless one was `_anon1` too |

**What shipped.**

- **The name screen asks Julia three more things and reads two more off the text** (`Wrapper/NameScreen.jl`); none is a list.
  - `_bindable_name`: a name Julia lets no module bind moves in any text, an enumerator to `<enum>_<name>`, a type to `c_<name>`.
  - `_doc_signature_refs`: what a docstring on a method leaves to its module, read off the expansion of `Core.@doc`.
  - `_own_function_clashes`: a type beside a function of its name that is the wrapper's own (the function comes first, or the type is an enum, or one method is defined twice).
  - `_local_type_shadows`: a function's own argument or local written where a type goes. The type moves, also where the sanitizer had already renamed it.
  - The name a moved type is reported under is the name it is declared under.
- **The C generator declares an enum under `_sanitize_c_type_name` of its name**, as its signatures and fields always spelled it. A bitfield record's getters spell a member's type as declared, in both generators.
- **A field the generator adds takes a name beside the library's members** (`_own_field_name`), and a member's name is one Julia parses: `make_c_identifier` and `make_cpp_identifier` keep their word lists and ask `_reserved_word` for what the lists lack (`baremodule`).
- **The build gives a nameless member a name beside the record's own members** (`_anon1_`); needs a rebuild.
- **Three wrong readings in the fuzzer's probe are corrected** (`test/tools/abi_fuzz/child.jl`). They were 22 of the 32 failing checks in units that loaded: a library entity named `with` taken for the C wrapper's helper in a C++ wrapper, which has none; `_end` taken for the Julia type of `typedef struct … end` beside a `struct _end`; a blob's storage field `_data` taken for a C member `data`.

**What was found on the way.**

- **Four Hub enums were declared under one name and used under another** (above). In miniaudio and raylib the uses named an empty struct the wrapper had put in the enum's place.
- **A second batch of seeds (61 to 120) loads every unit and still fails 18 checks in 9 units.** The classes are a long tail. `CLAUDE.md` lists what is left under Open problems.
- **Three of those are not about names**: a small record with padding beside a `float`, and a union, passed by value through `ccall`, give wrong values on `main` with plain names too. That is its own pull request.
- An existing test pinned `c_Task_` as the name of a second moved type. A trailing `_` does not survive the sanitizer a type is declared through, so the name is `c_c_Task`.

**Tests.** `test_identifier_names.jl` (unit: each rule against the running Julia, the verdict on small texts, and both generators' text for made-up metadata). `test_identifier_names_live.jl` (dev: `test/identifier_names_test` built as C and as C++ from one source, wrapped, loaded and used from a child).

Negative checks, each by replacing the rule with its exact method signature:

| Rule neutered | Unit (117) | Live (51) |
|:--|:--|:--|
| `_bindable_name` says yes | 12 fail | 28 fail: neither module loads |
| `_doc_signature_refs` is empty | 3 fail | 12 fail: the C module does not load |
| `_own_function_clashes` finds none | 4 fail | both wraps refused |
| `_local_type_shadows` finds none | 8 fail | 2 fail: `k.zero` throws |
| `_reserved_word` says no | 9 fail or error | both wraps refused |
| `_own_field_name` keeps the name | 6 fail | 20 fail: neither module loads |

**The fuzzer** (`test/tools/abi_fuzz.jl`, as C and as C++):

| | registered 4.6.0 / `main` before #159 | after #159 | now |
|:--|:--|:--|:--|
| identifier mode, seeds 1 to 60: C units that do not load | 39 of 60 | 16 | 0 |
| identifier mode, seeds 1 to 60: C++ units that do not load | 37 of 60 | 12 | 0 |
| identifier mode, seeds 1 to 60: failing checks (of 2,794) | 102, and 1,664 that could not run | 60, and 636 | 0 |
| shape seeds 1 to 60 (2,804 checks) | no failure | the same | the same, check for check |
| shape seeds 61 to 120 (2,702 checks) | | | no failure |
| identifier mode, seeds 61 to 120 (2,718 checks) | | | every unit loads; 18 checks fail in 9 units |

### 2026-11-28: a parameter's name is one its function can be written with (#159)

**What was wrong.** A wrapper function is written with the library's own parameter names, and inside that function the name means the argument. All of this is ordinary C:

| Declaration | What happened |
|:--|:--|
| `int f(int ccall)`, `int f(int cglobal)` | the module did not load: "ccall" is not a valid function argument name |
| `int f(int _, int __)` | the module did not load: all-underscore identifiers are write-only |
| `int f(int Base)`, `int f(int RepliBuild)`, `int f(int GC)` | loaded; `Base.unsafe_convert(…)` in the body read the argument, and the call threw |
| `int f(int Ptr)`, `int f(int Cint)` | the same, at the body's own `Ptr{Cvoid}` or `Cint(x)` |
| `int f(int LIBRARY_PATH)` | the same, at the library every `ccall` names |
| `int C::f(int obj)`, C++, on a class a factory makes | the method proxy got two arguments named `obj`, and the module did not load |

Parameter names went through `make_c_identifier` / `make_cpp_identifier`, which keep a list of keywords and know none of these. The name screen covers functions, records and enumerators, not parameters.

**What shipped.**

- **One derivation, `Wrapper._argument_name`** (`Wrapper/Utils.jl`), asked by every emitter that writes a signature from the library's parameter names: both generators' function loops, the `[wrap.varargs]` path, and the C++ factory constructors and method proxies.
- **It asks Julia and keeps no list of words** (`_argument_reads_as_itself`): a name is moved when Julia will not parse and lower it as an argument, when `Core` or `Base` binds it to anything but a function (types, modules and constants are what a body names bare; a Base function is always called as `Base.f`), or when it is `RepliBuild` or the wrapper's own `LIBRARY_PATH`. A moved name gets a `_`; an all-underscore name is `arg<i>`.
- **An emitter tells the rule what only it knows its body is written with** (`avoid`): the types the function's own call names (`struct state *state`, which the C generator already handled and the C++ generator did not), a proxy's receiver `obj` and the raw function it calls, the factory a constructor calls and `finalizer`.
- The docstring's "Arguments" list keeps the library's own names: it describes the C declaration.

**What was found on the way.**

- **The first version of the rule moved too much.** It also moved any word Julia reads between two values (`isa`, `in`, `where`). Re-wrapping the Hub's C packages showed sixteen functions in six packages with a parameter named `in` or `where` (curl, libwebp, micropython, miniaudio, pcre2, zlib), all of which work: no body written for a library's function uses those words that way. The rule now leaves them alone, and the re-wrap is byte-identical.
- **The `obj` case was not in the fuzzer's results** (it generates no classes). It turned up when the live fixture got a method with that parameter name.
- **Two unit tests are red on `main` on a machine with a system LLVM**, for a reason in the test: #158.

**Tests.** `test_argument_names.jl` (unit: the rule, and the text of both generators and the varargs path for made-up metadata, every function lowered by Julia). `test_argument_names_live.jl` (dev: `test/argument_names_test` built as C and as C++ from one source, wrapped, and called from a child; each function returns its arguments as decimal digits, so an argument bound to the wrong position shows; the C++ half goes through a thunk, a plain call, two factory constructors and the method proxies).

Negative checks, each by replacing the rule with the exact method signature and watching the tests go red:

| Rule neutered | Unit (135) | Live |
|:--|:--|:--|
| names as before the rule | 36 fail | the C wrapper does not load ("ccall" is not a valid function argument name); the C++ wrap is refused |
| every name "reads as itself" | 63 fail | the same |
| `avoid` ignored | 7 fail | the C wrap is refused (three `ccall` types shadowed by a parameter); the C++ module does not load (function argument name not unique: "obj") |

**The fuzzer, before and after** (`test/tools/abi_fuzz.jl --seeds=1:60`, as C and as C++, `main` at `67ce2f7` against this branch):

| | before | after |
|:--|:--|:--|
| identifier mode, C units that do not load or whose wrap is refused | 39 of 60 | 16 of 60 |
| identifier mode, C++ units | 37 of 60 | 12 of 60 |
| identifier mode, checks that pass (of 2,794) | 970 | 1,979 |
| shape seeds (2,804 checks) | 2,719 pass, 68 expected refusals, 17 gaps, no failure | the same, check for check |

No check that passed fails. 951 checks that could not run now pass, and 58 that failed pass. Sixteen checks that could not run before now run and fail, in four C++ units and one C unit; each comes from the name of a record, a field or an enumerator, none from a parameter's. What is left in identifier mode is names of enums, enumerators and records (an enumerator named `ccall`, an enum type named `quote`, a struct named `Tuple`, two names that meet after a move, an enum named `__`, a record ending in two `_pad_tail` fields); `CLAUDE.md` lists them with counts under Open problems.

**Existing packages.** Re-wrapped with this branch from metadata built on `main`, on copies of the Hub: 31 C packages (35 wrapper files) and the six C++ packages rebuilt for #153 (bullet3, clipper2, fmt, jolt, llamacpp, pugixml; wrappers and thunk manifests). Every file is identical to what `main` wrote apart from its `# Generated:` line.

### 2026-11-28: the build-gate test reads its child's two streams through one handle (#158)

**What was wrong.** `test_deps_build_gate.jl` runs `deps/build.jl` in a child and reads what it printed. `_dbg_run` gave `pipeline` the output file's path once for stdout and once for stderr, so the file was opened twice and each stream wrote from its own offset 0. The script says why it will not use the library it found on stderr (`@info`: "has no dialect ABI version", "does not load"), and on a machine with a system LLVM and MLIR it then goes on to a local build and prints "building JLCS dialect against LLVM/MLIR …" on stdout. That line landed on top of the start of the first message, and the two assertions that look for it failed:

```
a library with no ABI version is not "already built"    |    2     1      3
a file that is not a library does not hold the build up |    3     1      4
```

CI's cells have no system MLIR, never print the second line, and are green. On the dev box (LLVM and MLIR 23.1.5 installed) the unit suite was red on `main` at these two.

**What shipped.** One open, both streams, the way `run_isolated` in `test/support/TestSupport.jl` already does it.

**Tests.** The file itself: 10 pass and 2 fail before, on this branch's base and from the main checkout; 12 of 12 after, three runs in a row. The pkg suite passes.

### 2026-11-28: C through `ccall`, measured for the release list (#157)

- **Shipped:** `docs/src/support.md` says what is stable (a C library built from source and called through plain calls) and what is outside it (`[wrap.tier1]`, `[link] enable_lto`, `[ingest]`, and C++ and Rust for now). No engine change.
- **Measured:** the ABI fuzzer on seeds 1 to 60 has no FAIL; the thirteen Hub recipes with slicing on pass their deep tests on plain calls; C coverage on thirty rebuilt packages is unchanged from 4.6.0.
- **Found:** identifier stress breaks 39 of 60 generated C units, as it did in 4.6.0. Recorded under Open problems.

### 2026-11-28: the ownership tests state the invariant; the Hub packages counted (#156)

- **Shipped:** nothing in the engine. `test/ownership_test` gains `own_sizeof`; `test_cxx_objects_live.jl`, its probe and the in-place return probe read names and sizes from the build.
- **Found:** the Windows run of #154 predates the ownership tests, and two of them would have been red there for stating libstdc++'s names and sizes. The ownership step is about a third of a llama.cpp rebuild.
- **Checked in `docs/updates/NEXT_RELEASE.md`:** section 2's last box (the Hub packages), with the counts.
- **Tests:** `test_cxx_objects_live.jl`, `test_ownership_unit_live.jl`, `test_sret_in_caller_buffer.jl`.

### 2026-11-28: a file that is not a library is an answer, never a dialog (#155)

- **Shipped:** `JLCSLibrary.dlopen_quiet`, and `library_abi_version` through it; `deps/build.jl`'s child sets its error mode before it opens libJLCS. `abi_fuzz` gives a signed bitfield's setter a value in the field's range (`field_value`).
- **Found:** on Windows a process started by Julia shows a modal "Bad Image" box for a file that is not an image and waits for a click; the dev suite's `test_jlcs_abi_live.jl` hung behind it, and the doctor or `Pkg.build` would on a truncated `libJLCS.dll`. The fuzzer had failed seeds 10 and 37 since the setter rule of 2026-11-18, for a value it chose itself.
- **Tests:** `test_jlcs_library.jl`, `test_deps_build_gate.jl` (unit). `abi_fuzz` seeds 1:60 on Windows: 0 FAIL in C and in C++.

### 2026-11-28: a full run on a Windows box (#154)

- **Shipped:** the dialect's version file is `src/mlir/JLCS_VERSION`; `Pkg.build` builds libJLCS again when the one that is there speaks another dialect ABI; a Windows compile asks for DWARF 5 unless the project names a version (`dwarf_version_flags`); the Hub sweep tool closes the wrappers it reads; a Rust thunks library links on Windows with an entry point of its own.
- **Found:** `src/mlir/VERSION` was libc++'s `<version>` on a case-folding filesystem and libJLCS did not compile on Windows; DWARF 4, clang's mingw default, has no `DW_AT_deleted`, so a class that can be neither copied nor moved was passed by value there; a Windows Hub sweep's `clean` failed on every package and the sweep went on without it.
- **Needs:** `Pkg.build("RepliBuild")` after updating a Windows checkout. A Windows package is recompiled on its next build (the compile fingerprint moves) and its metadata is DWARF 5 from then on.
- **Tests:** `test_deps_build_gate.jl`, `test_dwarf_version_flag.jl` (unit); new testsets in `test_windows_port.jl`, `test_graph_build.jl`, `test_rust_thunks.jl`; thirteen test files that stated Linux's answer.

### 2026-11-27: a C++ object that has to be ended is held where C++ built it (#153)

**What was wrong.** A by-value return was built in the caller's buffer and its bytes were then copied into a Julia value. An object that points into itself (`std::list`, `std::map`, `std::set`, `std::unordered_map`, a short `std::string` inside a `pair`) was invalid at the new address: lookups happened to work, `rbegin()` answered wrong, and a walk to `end()` did not stop. Nothing ever ran a destructor on the bytes. A by-value parameter was lent the caller's bytes where C++ copies or moves, so a callee that moved out of its parameter left the caller holding a dead object it could pass again.

**What shipped.**

- **The build asks the compiler** (`Builder/OwnershipUnit.jl`, `compile_project`'s step 4d). A generated unit names each type a function returns or takes by value through an address. The compiler states its size, alignment, and whether it is trivially destructible, copy-constructible and move-constructible, and compiles three functions per type that end, copy and move one. The answers are the metadata's `ownership`. Nothing is inferred from a type's shape or name. A type is named through a declaration where one exists, and otherwise by its own qualified name (the scope its definition was read in, now recorded with each by-value record's facts), with the standard headers its spelling needs. The compile judges every line, and a size other than DWARF's refuses it.
- **The runtime** (`CxxObjects.jl`): `Owned{T}` is the storage a call built into, kept. The C++ object is the Julia object's first bytes, so its address never changes. `release!`, `isalive`, `copy`, `move`.
- **The C++ generator** returns an `Owned` where the facts say the type has to be ended; makes a temporary with the copy constructor for a by-value container (`CxxObjects.byvalue`); lends a library class to the thunk's own copy or move constructor (`CxxObjects.lend`); and settles both in a `finally`, so a call that throws ends what it was given. A reference to such a class or smart pointer takes the object. A return it cannot hold says so in a comment beside the call, with the build's reason, and `wrap` lists those functions.
- No change to the dialect, to a thunk's convention or to the ABI version.

**What was found on the way.**

- **The dev suite stayed fully green after the generator changed**, with tests that assert the old shape. Every fixture that is a single `.cpp` with no header had got no facts: a return type was named only through a declaration the unit could include. Naming a type by its own name closed that.
- **A unit was written with the winners' headers alone.** A row can compile only because another candidate's header declares what it names; without that header the unit did not compile and the library was built without it. The unit is now written with the include block its rows were judged with.
- **A `const T&` parameter of a library class is typed `Ref{T}`**, not `::Any`, so a returned object would have been a `MethodError` at every reference to its own class. The position takes the object too.
- **An implicit copy constructor nothing emitted now exists.** The unit copies one object of each class, so the compiler defines the constructor, and a class that was refused by value ("its copy constructor is implicit and not trivial") is passed correctly.
- **A moved object gets its second destructor call**, as in C++: the temporary's when the call returns, and the moved-from object's.
- With the old lending restored as a negative check, the live probe dies of a segmentation fault after the library keeps a vector it was passed by value: the defect this closes, reproduced.

**Tests.** `test_ownership_unit.jl` and `test_cxx_objects.jl` (unit); `test_ownership_unit_live.jl` and `test_cxx_objects_live.jl` (dev: `test/ownership_test` is built, wrapped and called from Julia in a child; the library counts its live objects, so a leak and a double ending both show). Older live tests that asserted the bytes shape are updated to the rule: a self-pointing record comes back pointing at itself, a wide string is held and ended, a returned container passes at a reference as itself.

Negative checks, each by neutering the rule and watching its test go red:

| Rule neutered | Unit | Live probe |
|:--|:--|:--|
| no finalizer registered | 3 fail | `collected_once`: 900 of 900 still alive |
| by value lends instead of copying (the old behaviour) | 13 fail | the caller's vector reads 0, then SIGSEGV |
| a moved object is not spent | 11 fail | 3 cases fail |
| ending is not guarded by state | 6 fail | |
| a dead object still passes | 12 fail | |
| the generator ignores the facts | 23 fail | |
| a type is not named by its own name | | 3 std types skipped in a header-less project |
| the unit is written with the winners' headers | | the unit does not compile; no type gets facts |

**The type matrix** (`docs/updates/CPP_TYPE_MATRIX.md`, measured with this change): 193 cases; 111 work, 32 are handles, 20 take no plain Julia value, 5 are refused, 22 have nothing to pass, 3 are errors. **None is wrong and none kills the process** (2026-11-24: 98 work, 10 wrong). The three errors are the same three as before and are explained in the document; none is a wrong call.

**What the build step costs.** One more small compile, a relink and an extraction for a C++ package that crosses such types. On a copy of the Hub's pugixml (480 functions, compile cache warm, other jobs running on the box): a rebuild in a warm process went from 4.4 to 4.9 s on `main` to 6.8 to 7.0 s here. A package with no such type runs no step.

**What is not covered** (in `CLAUDE.md` under Not Yet Built): a class defined in a source file, which no unit can include; a graph-mode or ingested library; a class the wrapper emits as a mutable record; a type aligned above 16 bytes; a class with a trivial destructor that points into itself. Windows has not run the new code beyond the suites that need no compiler.

### 2026-11-27: the gate for the next registration (#152)

- **Shipped:** `docs/updates/NEXT_RELEASE.md`, the list of what must be true before the next version is registered, and its rule in `CLAUDE.md`.
- **Decided:** C's stable surface is the `ccall` path (John).

### 2026-11-26 — Set up page matches 4.6's toolchain (#151)

- **Which copy runs.** `llvm-dwarfdump` is tried from the system first on every host (`system_first`); the page said Linux always tries RepliBuild's copy first. The "recent addition" framing is gone: the page says which programs come with RepliBuild and that the system's copy is the fallback.
- **Running a C++ wrapper** needs neither `clang++` nor the system LLVM on Linux (the deployment page already said so); on Windows `libJLCS.dll` needs MSYS2's LLVM, and the table says so.
- **`llc`** compiles a wrapper's stubs ahead of time (`aot_thunks = true`, and every Rust crate's `wrap`) and was named nowhere. It is now in the table and in the list of names looked up on `PATH`; without it the stubs are compiled at load. The Rust page names a missing `llc` as the usual reason for `thunks: not compiled ahead of time`.
- **`c++filt`** comes with RepliBuild and is in the binutils row.
- **Settings:** `REPLIBUILD_TOOLS` also orders `c++filt` and `llvm-dwarfdump`, and for the C linker `system` means the compiler's default linker; `REPLIBUILD_TOOL_<NAME>` also takes `CXXFILT`, `LD_LLD`, `CARGO` and `RUSTC`.
- **Reading the report:** the sample shows the path line printed under each program, and the groups table has the Rust group.

Docs build (`julia --project=docs docs/make.jl`) passes with only the existing warnings. The stable site changes at the next tag.

Not checked, and not claimed on the page: whether a system `llc` older than 23 reads the IR the prebuilt libJLCS (LLVM 23 inside) writes for ahead-of-time stubs.

### 2026-11-25: libJLCS has the dialect's soname (dialect 3.0.1) (#150)

- **Shipped:** the library's soname is `libJLCS.so.<ABI_VERSION>` and its file `libJLCS.so.<VERSION>`, set by the dialect's CMake after `add_llvm_library`. `open_thunks_library` refuses a thunks library that brought another libJLCS into the process. Dialect 3.0.1, release `jlcs-v3.0.1`; both recipes install LLVM's licence.
- **Found:** a thunks library linked against a libJLCS of another soname loads the old file as a second copy, silently; five Hub packages on the dev box did. The stray tag `jlcs-v4.5.0` is deleted.
- **Needs:** AOT packages wrapped again after the library changes; a local build made again with `src/mlir/build.sh`.
- **Tests:** `test_jlcs_soname.jl` (unit), `test_jlcs_soname_live.jl` (dev).

### 2026-11-24: a reference to a smart pointer takes the bytes one is returned as (#149)

- **Shipped:** a reference parameter to a `std::shared_ptr` or `std::unique_ptr` takes its typed pointer or a `Ref` of the bytes a by-value return gives (`_value_ref_bytes`). A pointer or reference return to a record named with a function type is typed (`_typed_pointer_return` reads a function pointer's `(` outside the template arguments).
- **Found:** made `::Any`, the reference took any pointer, and a `@cfunction` pointer passed for a `std::function&` was read as the object and killed the process; the position stays typed.
- **Tests:** `test_placeholder_references.jl` (unit), `test_placeholder_references_live.jl` (dev, fixture `test/placeholder_refs_test/`). `docs/updates/CPP_TYPE_MATRIX.md` re-measured.

### 2026-11-24: the type matrix measured again after the by-value fixes (#148)

- **Shipped:** `docs/updates/CPP_TYPE_MATRIX.md` re-measured on main: 191 cases, none of which kills the process. The `function` probe library hands out a `std::function` it owns, so a by-value and a by-reference pass are measured.
- **Found:** a `std::function*` the library returns is `Ptr{Cvoid}` and is not taken where a `const std::function&` is declared, the same defect as a smart pointer's reference; a pointer of the declared type made by hand works.
- **Tests:** none added; `test_cpp_type_matrix_tool.jl` covers the changed family.

### 2026-11-23: by-value returns of `std::vector<bool>` and `std::unique_ptr<T[]>` (#147)

- **Shipped:** a container's by-value size comes from the DWARF, then from the table (`stl_value_bytes`), and the table answers 40 for `vector<bool>`. A record is named by what is outside its template arguments (`_by_value_record_name`), so one with a pointer, reference, array or function type in its arguments keeps its by-value facts. A record taken by value through the caller's object's address with no layout (a `std::function`) is converted like any pointer. `std::vector<bool>` gets no `CppVector` factory.
- **Found:** `std::vector<bool>` returned by value was built 40 bytes long in a 24-byte buffer. `std::unique_ptr<T[]>` and `std::shared_ptr<T[]>` were returned in registers while the callee wrote through an argument register. A class with a destructor named with a pointer was returned and passed in registers. A class template instantiated on a pointer type is spelled two ways and gets no copy-constructed temporary (open).
- **Tests:** `test_template_arg_records.jl` (unit), `test_template_arg_records_live.jl` (dev, fixture `test/tmplarg_records_test/`); one assertion of `test_by_value_crossing.jl` pinned the old name rule and is corrected.

### 2026-11-23: a type matrix for the C++ standard library (#146)

- **Shipped:** `test/tools/cpp_type_matrix.jl` and 22 probe libraries. For each standard-library type it answers whether Julia can make one, pass one by value and by reference, and read one back, by building the library, wrapping it and calling the wrapper. `docs/updates/CPP_TYPE_MATRIX.md` is the first measurement.
- **Found:** values that point into themselves (`list`, `map`, `set`, `unordered_map`, a short `std::string` inside a record, wide strings) are not valid after a by-value return; `std::vector<bool>` returned by value overruns its buffer; `std::unique_ptr<T[]>` is returned without its hidden pointer; nothing ends a value returned by value; `std::function`, `std::variant` and `std::istream` by reference are bound with nothing to pass; a smart pointer by reference refuses `Ref` of its bytes. None is fixed here.
- **Tests:** `test_cpp_type_matrix_tool.jl` (unit): every family is whole, a probe's lines are read back as written, a probe that dies is resumed from the next case, the table loses no case.

### 2026-11-23: a Julia string is refused at a `char*` the function may write into; `long double` documented (#145)

**For the release notes:** a C or C++ function parameter declared `char *` (not `const char *`) no longer accepts a Julia `String`, `SubString`, `Symbol` or `codeunits(s)`: the function may write into it, and a Julia string must not change. Pass a byte buffer instead, for example `buf = Vector{UInt8}("text\0")`, and read the text back with `GC.@preserve buf unsafe_string(pointer(buf))`. A `Vector{UInt8}`, `Ptr`, `Ref` and `C_NULL` pass as before, and `const char *` still takes a `String`. Takes effect on a re-wrap.

**Shipped.**
- `Wrapper._points_to_writable_char`: a pointer to plain `char` whose pointee is not `const`, read off the spelling before the last `*` (`FunctionGen._strip_top_cv` drops a leading `const`, so `_points_to_plain_char` alone cannot tell).
- Every `ccall` path binds such an argument through `JITManager.char_buffer_arg` (GeneratorC, GeneratorCpp's `ccall` path and the `[wrap.varargs]` fixed parameters, all through `_cstring_param_arg`); Tier 2 tells `pointer_arg` the new pointee `JITManager.CharBuffer` (`_pointer_arg_type`).
- A `String`, `SubString`, `Symbol` or `codeunits` of a string is an `ArgumentError` naming what to pass:
  > a `String` cannot be passed where C takes a `char *` it may write into (not `const char *`): a Julia string is immutable and may be shared (a string literal is one object for every call), and the function would change it in place. Pass a byte buffer it can write into, NUL-terminated and as large as the function needs, for example `buf = Vector{UInt8}("text\0")` or `buf = zeros(UInt8, 256)`, and read the text back with `GC.@preserve buf unsafe_string(pointer(buf))`.
- Everything else passes exactly as `cstring_arg` passes it, so every such function stays callable. On Tier 2 a `char*` keeps refusing what it refused before (an object, a `Vector{Float64}`, an integer) with the same `MethodError`.
- The refusal is out of line (`@noinline _refuse_string_at_char_buffer`), as `_refuse_embedded_nul` is: a wrapper compiled for a `Ptr` or an integer beside the buffer has no GC frame, and one for a `Vector{UInt8}` has exactly what the `const char*` conversion already gave it (the longjmp rule; `test_cstring_arg_roots.jl` reads `code_llvm`).
- `const char*` is unchanged, the NUL rule included. A `char* const` parameter (the pointer `const`, the `char` writable) is a buffer too; spelled `char *const`, `_strip_top_cv` does not read it, so it is no C string to `_points_to_plain_char` and stays as it was. No Hub parameter is spelled either way.
- `docs/src/calling.md`: the Strings section states the rule with a run example (`upcase(buf)`, `copy_name(out, length(out))`), the type table and "What a pointer argument accepts" say which `char*` takes what, and a new `long double` section says what a call does today (the `ABI Safety Trap` error) and what to do instead: `[wrap] exclude_symbols`, or that plus a `[wrap.macros]` entry of the same name with `double` types, which RepliBuild compiles into a small converting function (run: `mx_half(3.0) == 1.5`). The design note under "Not Yet Built" in `CLAUDE.md` is unchanged.

**Found.** Before, on `main`: `f() = (s = "abc"; M.upcase(s); s)` returned `"ABC"`, and a second call found the literal already `"ABC"` before `upcase` ran: the function had rewritten the string literal compiled into `f`. `t = "hello"; u = t; M.upcase(t)` left `u == "HELLO"`.

**Hub.** Read-only over every package's `compilation_metadata.json`: 155 C functions take a non-`const` `char*` (156 parameters, 17 of 30 C packages: lz4 51, curl 29, mpack 28, quickjs 10, miniaudio 8, argon2, glfw and raylib 4, libvterm and micropython 3, cjson, libjpegturbo, sqlite and sundials 2, lua, miniz and zlib 1), and 64 C++ functions (68 parameters: tinyxml2 21, imgui 16, llama.cpp 13, fmt 9, bullet3 2, jolt, onednn, pugixml 1). Nearly all are output buffers (`dst`, `buf`, `zBuf`, `pBufferOut`) or functions that edit in place (`cJSON_Minify`).
- **Hub call sites changed: none.** Every Hub script line that calls one of these functions (46 lines in 11 packages: lz4 25, argon2 4, cjson 4, mpack 3, libvterm 2, miniz 2, llama.cpp 2 in its example `generate.jl`, curl, imgui, sundials and zlib 1) already passes a byte buffer, a `pointer` of one, or `C_NULL`; none passes a `String` or `codeunits`.
- **Still working:** the ten packages whose tests call such functions were re-wrapped with this branch (`test/tools/hub_sweep.jl --rewrap`, which saved each `julia/` first) and every test passed: argon2 test_deep 86/86, cjson 809/809, curl 243/243 and test 30/30, imgui 202/202 and test 96/96 (thunks library present), libvterm 46/46, lz4 323/323, miniz 173/173, mpack 172/172, sundials test 141/142 with its own `@test_broken`, zlib 271/271. No source was fetched again. The saved `julia/` folders were then put back (`--restore`), so the Hub's wrappers are the 4.6.0 ones it had; no Hub file was edited.

**Tests.**
- `test/test_cstring_params.jl` (unit): the writable spellings, the conversion each path binds (`_cstring_param_arg`, the varargs fixed parameters), the refusals and their message for every kind of string on both `char_buffer_arg` and `pointer_arg(CharBuffer, …)`, everything else passing unchanged, and Tier 2's `_pointer_arg_type`.
- `test/test_tier2_pointer_args.jl` (unit): its `_pointer_arg_type` table said `char*` is `Cstring`; it is `CharBuffer` now, and `const char* const` stays `Cstring`.
- `test/test_cstring_arg_roots.jl` (unit): `code_llvm` of the generator's own conversion inside the `ccall` shape it emits: no GC frame for a `Ptr` or an integer, nothing beyond the `const char*` baseline for a `Vector{UInt8}`, and the `String` path a call followed by `unreachable` with no allocation.
- `test/test_cstring_params_live.jl` (dev): `cs_upcase` (C), `cpp_upcase` (C++ `ccall`) and `thunk_upcase` (Tier 2), each given a `String`, a `SubString`, a `Symbol` and two kinds of `codeunits` (all refused, the literal unchanged afterwards), a byte buffer, an `Int8` buffer, a pointer and a `Ref` (all written); `cs_copy`'s `dst` refuses a `String` too.
- Negative check: `_points_to_writable_char(c_type::AbstractString)` returning `false` fails 10 of the unit file's 126 checks and 35 of the live test's 128.

**Verified** on Linux x86-64 (Julia 1.13.4, system LLVM/MLIR 23.1.5): `runtests.jl` green; `unit.jl` green on 1.13 and on 1.14.0-beta1 (10,719 pass each, on the final commit); `devtests.jl --changed` green (5,798 pass, 72 jobs) on the commit before the last, which changed only `test_tier2_pointer_args.jl` (a unit file whose table said `char*` is `Cstring`) and `CLAUDE.md`. **Not verified:** Windows and AArch64 (CI only); the change is host-independent text and Julia-side conversion.

### 2026-11-23: `clean` keeps downloaded sources unless a person says to delete them (#144)

- **Shipped:** `clean(toml)` keeps the sources a project downloaded. At an interactive prompt on a terminal it asks whether to delete them too, and only `y` deletes; in a script nobody is asked and they stay, with a line saying how to delete them. `deps = true` deletes without asking, `deps = false` keeps without asking. `build(toml; clean = true)` always keeps them.
- **Found:** a bare `clean(toml)` and `build(toml; clean = true)` both deleted `.replibuild_cache/deps/`, so the next build downloaded unchanged sources again. The upgrade notes recommend `build(toml; clean = true)`, and nine Hub `test.jl` scripts called a bare `clean`.
- **Tests:** `test_clean.jl` (unit); `test_graph_mode_live.jl` now asserts that a bare `clean` keeps a fetched project and `deps = true` removes it.

### 2026-11-23: thread-local globals read the calling thread's instance (#143)

**Shipped.**
- The build reads which variables are thread-local off the linked IR (`Compiler._thread_local_definitions`: `@x = thread_local global`, any linkage another module can name). That is the same statement on every target: `nm` prints `D`/`B` for such a symbol, `readelf --dyn-syms` types it `TLS` on ELF only, and clang writes no DWARF location for one on COFF. The metadata marks each such global `thread_local`.
- A new step 4c in `compile_project` compiles one exported function per thread-local global into the library, `replibuild_tls_<symbol>`, returning the calling thread's address (`_tls_accessor_plan`, `_tls_unit_text`; the unit is `replibuild_tls.c`/`.cpp` in the build cache). The unit declares each variable itself, in its namespace, with an incomplete type of its own (`struct replibuild_tls_opaque`), so it needs no header, and the compiler computes the address: `__tls_get_addr`, the TEB, and for C++ the variable's wrapper function, which runs a dynamic initializer in a thread that has not used the variable yet. The compiled unit's IR must name each symbol (`_tls_rows_checked`). A library that does not build with the unit is built without it, and every row is refused with the linker's line. The metadata is extracted a second time only when a unit was linked: the first extraction already plans, and writes each refused row's reason, so a library whose thread-local globals are all refused (or that has none) costs nothing more.
- Both generators call the accessor on every use (`Wrapper._thread_local_global_chunk`, one derivation). `<name>_ptr()`'s docstring says the address is valid on the calling thread only, and that a task can move to another thread where it yields. A thread-local global with no accessor gets `<name>()`/`<name>_ptr()` that raise an error naming the reason (`tls_refused` in the metadata): a static `thread_local` data member (no unit can declare it outside its class; the metadata now marks static members `record_member`), a variable the library does not export, and a graph-mode library (no step 4c).
- `wrap` reports `N thread-local global(s), read in the calling thread through an accessor` and names the ones that refuse.
- C++'s `_ZTH<x>` ("TLS init function") and `_ZTW<x>` ("TLS wrapper function") are no longer listed as API functions; the first was wrapped as a stub that refused for want of debug information. `replibuild_tls_*` are the globals' accessors, not functions of the module.
- On PE the accessors are `dllexport` (as the macro shims are) and `_pe_export_intent` counts them as ours, so a library that relied on auto-export keeps it.

**Found.** Reproduced on `test/tls_global_test` before the change, Julia 1.13, two threads, the main thread calling first:
- C: on another thread `tls_counter_ptr()` was the main thread's address (`0x…356ae220` against the library's `&tls_counter` `0x7fc8…0830`); `tls_counter()` read the main thread's 100, not 7; a write through `tls_counter_ptr()` on that thread changed the main thread's value to 55.
- C++: `cfg_depth_ptr()` was the first thread's instance; `dyn()` (a `thread_local` initialized by a call) read 0 on a new thread, its initializer never run; `Slot_n_ptr()` (a static member) answered silently.

After: every case passes, `dyn()` reads its initialized value on a fresh thread, and `Slot_n()`/`Slot_n_ptr()` refuse with "it is a static data member, which can be declared only inside its class".

**Reaches a package on a rebuild**, not a re-wrap: the mark and the accessor are made by the build. Metadata without `thread_local` (built before this) keeps today's `cglobal` accessors. An ingested library has no IR to read and cannot be added to, so its thread-local globals keep `cglobal` too (listed under Not Yet Built).

**Names.** No name changes. Removed: the `_ZTH…` stubs, which could never be called (`docs/src/support.md`: "when it never worked"). The accessors of a static `thread_local` member keep their names and now refuse where they used to return the first caller's instance.

**Hub.** No change expected. Read-only over every Hub package's built library (`readelf --dyn-syms`, symbols of type `TLS` that are defined) and its `compilation_metadata.json`: no C or C++ package binds a thread-local global (libjpegturbo's one TLS symbol is a promoted static, `__rb_libjpegturbo_errStr`, not in its globals; rustlibm's and rustsemver's six are Rust's standard library, and the Rust front end does not take this path), and no package's metadata has a `_ZTH`/`_ZTW` function row.

**Tests.**
- `test/test_tls_globals.jl` (unit): the IR read on clang 23's lines for x86-64 Linux, `-fvisibility=hidden` and x86_64-w64-windows-gnu; the plan (C and C++, refusals); the unit's text; the IR check; the metadata marks; `_is_tls_helper`; both generators' text, loaded; the global drop through the accessor.
- `test/test_tls_globals_live.jl` (dev): builds `test/tls_global_test` as C and as C++, wraps it, and runs `probe.jl` in a child started with `--threads=2`, comparing each accessor with the library's own `&variable` on a thread other than the first caller's.
- `test/test_cpp_globals.jl`: `record_member` on real DWARF 4 and 5 dumps.
- Negative checks, each with its exact method signature: `_thread_local_definitions(ir_files)` returning an empty set fails 12 and errors 6 of the live test's 34; `_is_thread_local_global(entry) = false` fails 11 live and 16 unit checks.

**Verified** on Linux x86-64 (Julia 1.13.4, system LLVM/MLIR 23.1.5): `runtests.jl` green and `unit.jl` green (10,470 pass) on 1.13, `unit.jl` green (10,470 pass) on 1.14.0-beta1, `devtests.jl --changed` green (7,012 pass, 86 jobs), all on the final commit. **Not verified:** Windows (the accessors' `dllexport` and export-gate path never ran on a Windows host; CI's Windows cells run no compiler) and AArch64 (CI only).

**Not Yet Built** (logged in `CLAUDE.md`): accessors for a static `thread_local` data member (the unit would need the class's definition), for a graph-mode library, and for an ingested library.

### 2026-11-23: a function that takes its struct's field-constructor calls moves to `name_` (#142)

**Shipped.**
- Julia gives `struct pair; a::Cint; b::Cint; end` two constructors, `pair(::Cint, ::Cint)` and the converting `pair(a, b)`. The library function's method, `pair(::Union{Integer, Base.Enum}, …)` in C and `pair(::Integer, ::Integer)` in C++, is more specific than the converting one, so `pair(1, 2)` called the C function and `pair(Cint(1), Cint(2))` built the struct. No text defines a method twice (the field constructor is implicit), so neither `_assert_no_duplicate_methods` nor `NameScreen._constructor_clashes` saw it.
- The name screen now moves a kept function with a method of as many positional arguments as a struct of its name has fields (`NameScreen._field_constructor_clashes`, reason `:field_constructor`), through the mechanism that already moves a function beside a type's zero-initializer: the function becomes `pair_`, the type keeps `pair(…)`, and the wrap's `names:` report says why. A varargs method that can take that many arguments counts.
- Only where the clash is real (`_field_constructor_arities`): a struct with no inner constructor (one turns Julia's off) and at least one field that is not `NTuple{N, UInt8}`. A byte blob, a bitfield record and a union are built from their bytes, which no function argument the generators type takes, so a function beside one keeps its name, and so does a method of another arity. Both generators; the screen reads the text either one writes.
- `docs/src/calling.md`'s table of renamed names has the new row.

**Found.** Reproduced on the new `test/field_ctor_shadow_test` before the change (C and C++): `pair(3, 4)` returned the `Int32` 34 from the C function, so `pair_sum(pair(3, 4))` was a `MethodError`; `pair(Cint(3), Cint(4))` built the struct.

**Names (`docs/src/support.md`).** This moves a wrapper name: the function `pair` becomes `pair_`. The rule keeps an old name working unless it "never worked", and one call cannot keep both meanings: under `pair`, the function was reached only for arguments that are not exactly the field types, so `pair(get_a(), get_b())` with two `Cint`s from the library built a struct where a C caller meant the function, and the struct's own `pair(1, 2)` never built a struct. This follows the existing invariant that a type's constructor keeps its name over a function of that name. **Hub count: 0 functions move.** Read-only over the Hub's 4.6.0 wrappers (the new rule run on each wrapper's text) and over every package's `compilation_metadata.json` (a free function named like a record with as many parameters as the record has members): 4 functions share a name with a record (clipper2's `RectClip64` and `RectClipLines64`, llama.cpp's `ggml_backend_graph_copy`, sqlite's `sqlite3_trace`), and none has as many parameters as the record has fields.

**Tests.**
- `test/test_type_name_collisions.jl` (unit): the screen's verdict on a toy text (the move, the generation after it standing, the report line, the loaded module building the struct from `pair(1, 2)`), a varargs method, `_field_constructor_arities` (field struct, padded struct, bitfield record, union, byte blob, inner constructor, no field), `_signature_arity`, and both generators on synthetic metadata with `pair`, a bitfield record, a union, a byte blob and another arity. The existing case "a method of another signature" was a one-field struct beside a one-argument function, which is this defect; it now uses another arity.
- `test/test_field_ctor_shadow_live.jl` (dev): builds `test/field_ctor_shadow_test` as C and as C++ in a temporary copy, wraps it and calls it from a child: `pair(1, 2)`, `pair(Cint(1), Cint(2))` and `pair(Int8(1), UInt16(2))` are the struct the library reads, `pair_(1, 2)` is the function, and the bitfield, union, packed and other-arity functions keep their names.
- Negative check: `_field_constructor_clashes(sc::_NameScreen, uses::_NameUses, text::AbstractString)` returning an empty set fails 10 of the live test's 24 (C and C++: `pair_sum(::Int32)`, `pair_` undefined) and fails the unit file at its new testset.

**Verified** on Linux x86-64 (Julia 1.13.4, system LLVM/MLIR 23.1.5): `runtests.jl` green, `unit.jl` green (10,437 pass) on 1.13, `unit.jl` green (10,437 pass) on 1.14.0-beta1, `devtests.jl --changed` green (6,998 pass, 86 jobs). A wrapper change only: reaches a package on a re-wrap. **Not verified:** Windows and AArch64 run in CI only (the change is text-level and host-independent).

### 2026-11-23: the Hub sweep is one command, and nothing pulls unchanged sources (#141)

- **Shipped:** `test/tools/hub_sweep.jl <hub>`: per package it saves `julia/`, rebuilds from the sources already there (`clean(deps = false)`, `build`, `wrap`), runs every `test_deep*.jl` and `test.jl`, checks the generator stamp, the compiled thunks library and that no source was fetched again, and writes one table. A rebuild that leaves no wrapper gets its saved folder back. A test script that calls `clean` is not run and fails its package. `--verify`, `--rewrap`, `--plan`, `--resume`, `--restore`.
- **Found:** nothing in the engine: the resolver already fetches only when a pin is new. The pulls came from a bare `clean` in nine Hub `test.jl` scripts, which deleted the checkout on every run.
- **Tests:** `test_hub_sweep_tool.jl` (unit), `test_hub_sweep_live.jl` (dev, a three-package Hub made in a temporary directory, one with a git dependency).

## v4.6.0 (2026-11-21)

Version 4.5.1 → 4.6.0; Julia compat `1.13` (CI tests 1.13 and 1.14). Julia
1.12 stays on the 4.5 line: 4.5.1 when this was released, 4.5.2 since (below).

Three things make this release:

- **The dialect library is downloaded, not built.** On Linux (x86-64 and
  AArch64) `libJLCS` is a lazy artifact built with BinaryBuilder, with LLVM
  and MLIR 23 linked in, so C++ wrapping needs no system MLIR (#119). The
  dialect has an ABI version, and a library of another number is refused
  before it is called (#125); this release is ABI 3, published as
  `jlcs-v3.0.0` (#132). A local build in `src/mlir/build` still wins, and
  Windows still builds its own. The same recipe is open for Yggdrasil as
  `JLCS_jll` (JuliaPackaging/Yggdrasil#15725).
- **The tools come with the package.** `readelf`, `objdump`, `nm`, `c++filt`,
  `git`, `cmake` and `ninja` resolve in one place, from their JLLs first off
  Windows (#119); the C bucket links with the bundled LLD, so a C project on
  Linux builds, wraps and runs with an empty `PATH` (#120); `llvm-dwarfdump`
  falls back to a bundled copy where the system has none (#124); and DWARF can
  be read in-process through libdw, opt-in (#121).
- **A Rust front end.** `discover`, `build`, `wrap` and `use` on a Cargo
  crate as it is, with no `extern "C"` and no `#[repr(C)]` (#132). Measured on
  Linux x86-64, and on Linux AArch64 in CI; Windows is not run.

The rest is the 2026-11-17 call-level audit: 22 small libraries wrapped and
then called from Julia, and the defects that found, fixed in #127, #130 and
#131. The user manual was rewritten around setup, the recipe and the wrapper
(#128, which carried no changelog section of its own), and has a page on which
releases get fixes and what a version number promises (#133).

Before registration the Hub was rebuilt and wrapped on this line and its
tests run: 46 packages, every one but oneDNN, whose build does not fit the dev
box's memory and which John took out of sweeps. It found one crash new on this
line and three defects older than it, fixed in #135, #136 and #137:

- a wrapper for a `const char*` held a GC root across the call since #130, so
  a Julia callback that left through `luaL_error` (a `longjmp`) crashed the
  collector (#135);
- a C++ function defined with a `const` scalar parameter was called with the
  wrong registers through a thunk (`scaled(2.5, 4)` was 0.0, with no error),
  and a record of const members returned by value took its library's whole
  thunk module with it, as llama.cpp's did (#136);
- fmt and clipper2 did not build: the forced unit (4.5.1) included a header
  that defines functions, and the relink defined them twice (#137).

One thing the sweep found is left as it is: the forced unit exports 19
constructors of `boost::math::detail::` classes from boostmath, whose recipe
means to export only its shim. The wrapper works; the package's own check of
its export table fails.

Measured on the Hub's wrappers after the sweep, by `test/tools/`'s two
coverage tools: 99.99% of the C packages' exported functions are callable
(10,315 of 10,316, 30 packages), and 99.64% of the indexed C++ libraries'
(13,163 of 13,210).

What a package needs to pick this release up:

- **Every C project relinks once**, and its `LIBRARY_SHA` changes: the linker
  is part of the toolchain identity, and LLD's output is not GNU ld's (#120).
- **A rebuild** (delete `.replibuild_cache/project_hash`) for what lives in
  the metadata: arrays of 65536 elements or more, which had no size (#121);
  C++ globals outside the global namespace, pure virtual methods and an
  operator template's class (#130); and the `nounwind` fact without which a
  C++ library's C-linkage functions run through thunks (#127).
- **A re-wrap** for the rest. A wrapper with a compiled thunks library
  (`aot_thunks`) gets #136's thunks on that re-wrap; a JIT wrapper gets them
  with the update.
- **A local `libJLCS` built before the ABI version must be built again**
  (`src/mlir/build.sh` or `Pkg.build`); `check_environment()` says so (#125).
- **Names and calls to check for in callers:**
  - constructor and destructor thunks are the complete-object variants, so a
    consumer that names a thunk reads the name from the wrapper (#127);
  - `<`, `>`, `<=`, `>=`, `<<`, `>>`, `->`, `new[]` and `delete[]` operators
    have new names; `()`, `[]` and `,` gain one and keep the old (#130);
  - a Tier 2 pointer parameter refuses what C++ would not take there (#127);
  - an abstract class's constructor is a refusal (#130);
  - factories that share a constructor signature are called as
    `X(Val(:<factory>), …)` (#130);
  - a library name that is also a name of the wrapper's own text moves
    (`String_`, `c_Integer`), and so does a function or global named like its
    struct (`name_`) (#127, #131);
  - a `String` holding a NUL is an `ArgumentError` at every `const char*`
    parameter. It was cut at the NUL before, or passed whole to a function
    that also takes its length (`lua_pushlstring`, `mpack_write_str`): there,
    pass `codeunits(s)` or a byte vector (#130, #135);
  - `MLIRNative.libJLCS` is a `Libdl.LazyLibrary`; code that needs the file
    calls `MLIRNative.libJLCS_path()` (#119).

New dependencies: `Binutils_jll`, `Git_jll`, `CMake_jll`, `Ninja_jll`,
`Zlib_jll`, `Zstd_jll`, `Artifacts`, `LazyArtifacts` (#119), `LLD_unified_jll`,
`LLVM_unified_jll` (#120) and `Elfutils_jll` (#121).

Two things landed on `main` after their pull requests and are not in the
sections below: the Rust front end's three live tests pass on CI's Linux
AArch64 cell, compiled and JIT'd, which #132's own text lists as not run; and
`deps/jlcs_jll/yggdrasil/build_tarballs.jl` was rewritten to Yggdrasil's rules
for the pull request named above.

The sections below are compiled from the merged pull requests' `## Changelog`
headings, newest first.

### 2026-11-22: the release sweep's entries, and a coverage tool that counts a return built in the caller's buffer (#138)

- **Shipped:** this section's paragraph on the release sweep and its entries for #135, #136 and #137; in `docs/src/release-notes.md`, what the sweep found, the rule for a `String` that holds a NUL, and the three problems 4.5.1 keeps; `test/tools/cpp_thunk_coverage.jl` matches `<m>_thunk_inplace` beside `<m>_thunk`.
- **Found:** the coverage tool counted every C++ function whose return is built in the caller's buffer as dropped, 59 across the Hub's indexed libraries, under the cause "dispatch collision". Registered 4.5.1 has the three older defects the sweep found (checked on Julia 1.12.7: a `const` scalar parameter is declared a pointer, a record of const members is marshalled as a byte array, and a project with a defining header fails its relink). llama.cpp's wrapper from the sweep had no compiled thunks library, because a wrap whose thunk module does not lower still succeeds as a JIT wrapper; re-wrapped on the merged `main` it has one again.
- **Tests:** none new; the docs build. On the merged `main` (#135, #136 and #137 together) the Hub packages the three fixes touch pass their verifier tests: clipper2 233 and llama.cpp 33 after a re-wrap, lua 191, mpack 172, blake3 654, bullet3 45, imgui 202, jolt 151, boostmath 70, msdfgen 26, stl 35, tinyxml2 11, pugixml 13, box2d 15; fmt, which has no test, loads.

### 2026-11-21: the forced unit leaves out a header that defines functions, and a failed relink falls back (#137)

- **Shipped:** the forced unit's IR is read for definitions with external linkage that are not its own (`_foreign_strong_definitions`); a header that brings one is left out of the unit (from `[wrap] shim_headers`' place in it, or from every row's list), the rows declared only there are skipped with that reason, and the build names the headers. A relink that still fails with the forced unit falls back to the library without it, with every row reported; the first link stays a hard error.
- **Found:** fmt and clipper2 did not build. The forced unit included fmt's `format-inl.h` (an implementation file a forced record is declared in) and clipper2's `clipper.export.h` (in the recipe's `shim_headers`), each meant for one translation unit, and the relink was "multiple definition of". Every compile of the unit had succeeded; nothing read what it defined. Both wrappers dated from 4.5.0, before the forced unit.
- **Tests:** `test_forced_unit_definitions.jl` (unit), `test_defining_headers_live.jl` (dev, fixture `test/defining_header_test/`, both shapes and the fallback).

### 2026-11-21: const-qualified types in the thunk generator, and a byte-bodied record on the marshal path (#136)

- **Shipped:** a record member, a by-value parameter and a return spelled with `const` or `volatile` are typed as the type they qualify (`StructGen._member_mlir_type`, `_strip_top_cv` at the two signature sites). A record whose emitted body is a byte region crosses a thunk as its bytes on the tiled branch too, for a parameter and for a return. A JIT wrapper gets both when RepliBuild updates; a wrapper with a compiled thunks library needs a re-wrap. No rebuild.
- **Found:** `map_cpp_type` has no entry for a qualified spelling and answers `!llvm.ptr`. For a member that degraded the record to bytes (70 of llama.cpp's 951 records). For a parameter it passed a `const double` in an integer register: `scaled(2.5, 4)` was 0.0 with no error. And the tiled crossing path marshalled field by field without looking at the body, so a byte-bodied record made a thunk that did not verify and took the library's whole module: llama.cpp's Tier 2 did not initialise on the release sweep. All three are older than 4.6.0.
- **Tests:** `test_const_members.jl` (unit), `test_const_members_live.jl` (dev, fixture `test/const_member_test/`, callees built by clang++).

### 2026-11-21: a String at a `const char*` leaves the wrapper holding no GC root (#135)

- **Shipped:** `JITManager.cstring_arg(::String)` inlines to one `memchr` and the argument itself, with the refusal of an embedded NUL out of line (`_refuse_embedded_nul`), so a wrapper given a `String` has no GC frame, as before #130. The refusal's message says to pass `codeunits(s)` or a byte vector for bytes that travel with their length. Wrappers already written by 4.6.0 need no re-wrap.
- **Found:** the Hub's lua segfaulted in the collector on every run of its deep test. A callback that leaves through `luaL_error` abandons the Julia frames between the `longjmp` and `lua_pcall`; #130's conversion had inlined Base's `Cstring` check, whose `throw` builds a message, which gave the wrapper a GC frame that was then never popped. Found by the release sweep, not by the suites: nothing in them left a wrapper by `longjmp`.
- **Tests:** `test_cstring_arg_roots.jl` (unit: the compiled wrapper has no GC frame for a `String`, and has one for a `SubString`), `test_longjmp_wrappers_live.jl` (dev, fixture `test/longjmp_wrapper_test/`: 200 jumps per call shape in a child, the abandoned stack overwritten and the collector run inside the frame that made the protected call).

### 2026-11-21: a "Support and versions" page in the manual (#133)

- **Shipped:** `docs/src/support.md`: the supported release lines by Julia version, the platform table, what major, minor and patch releases may change, the rule for names a wrapper binds, the rebuild steps after an update (`clean(toml; deps=false)`, `use(name; force_rebuild=true)`), the Hub's pinning, and what a bug report needs. `docs/Project.toml` takes RepliBuild from the checkout through `[sources]`.
- **Found:** nothing in the code. The page states a naming promise and a pre-release Hub sweep as policy. Against the first, 4.6.0 keeps the old shared name for `operator()`, `operator[]` and `operator,` and drops the old names of `<`, `>`, `<=`, `>=`, the shifts, `->`, `->*`, `new[]` and `delete[]` (#130). The Hub sweep had not been run on the 4.6.0 line when this merged.
- **Tests:** none; the docs build.

### 2026-11-19: Rust front end: a Cargo crate, wrapped as it is (#132)

**Shipped.** `[rust]` projects: `build` has cargo and rustc compile and link a generated root crate around the wrapped one, and writes metadata from the build's IR and DWARF; `wrap` writes the Julia module and compiles its thunks into a library of their own; `register` and `use` work. Covered: scalars, strings, slices, records, enums, tuples, `Option`, `Result`, panics, ownership (`String`, `Vec`, `Box`, records that hold them), `#[inline]` functions, generic functions through `[rust] instantiate`, trait objects, callbacks, statics. `discover` writes the project file for a folder with a `Cargo.toml`, and the doctor reports cargo and rustc. New dialect op `jlcs.native_call`; dialect ABI version 3, with libJLCS 3.0.0 published as `jlcs-v3.0.0`. User guide: `docs/src/rust.md`.

**Found.** rustc gives a small `pub fn` no symbol above opt-level 0 unless incremental compilation is on; LLVM merges functions with the same code and leaves one with no types of its own; a function pointer and the signature it points at shared one DWARF key, so every function taking a callback was refused; `core::cmp::Ordering` is a signed byte, and an unsigned enum of it made a module fail to load; the first `discover` of a session compiled all of `build`, `wrap` and `register` (87 s); cargo 1.100 changed where a build's files go; `CARGO_INCREMENTAL=0` in the environment overrides the build's profile.

**Tests.** `test_rust_abi.jl`, `test_rust_dwarf.jl`, `test_rust_config.jl`, `test_rust_glue.jl`, `test_rust_thunks.jl`, `test_rust_wrap.jl`, `test_rust_discover.jl`, `test_doctor_rust.jl`; live `test_rust_build_live.jl`, `test_rust_thunks_live.jl`, `test_rust_wrap_live.jl` on `test/rust_test/`.

### 2026-11-18: A function or global named like a struct no longer takes the struct's zero-initializer (#131)

- C's separate namespace for struct tags let curl declare `const struct Curl_ssl *Curl_ssl;`. The struct's zero-initializer `Curl_ssl()` and the global's accessor `Curl_ssl()` were one Julia method. Included as a file, the accessor replaced the zero-initializer silently, a precompiled package refused to load, and since `_assert_no_duplicate_methods` the wrap was refused. A function with no arguments named like a struct (`struct pool *pool(void)`) had the same shape.
- The name screen now moves such a function or accessor to `name_` (`_constructor_clashes`, reason `:type_constructor`) and reports it, so `T()` stays the zeroed record for every struct. GeneratorC and GeneratorCpp both, and unions, byte blobs and bitfield records.
- A global's pointer accessor is named from the library's spelling and screened on its own: `conf_ptr()` stays `conf_ptr()`, and a global the screen moved for another reason gets `Dict_ptr` again instead of `Dict__ptr`.
- curl's Hub wrapper, refused by the guard since #130, is accepted and loads when regenerated from its existing metadata.
- Tests: `test_type_name_collisions.jl` (unit; the verdict, both generators, `[wrap.rename]`, a name Base also has), `test_type_name_collisions_live.jl` (dev; fixture `test/type_name_collision_test`, called in a child). `test_name_screen.jl` and the `name_screen_test` probe now expect `Dict_ptr`.

### 2026-11-18: Signed bitfields read signed; `char` by value is the host's `char`; a C enum parameter takes an integer (audit B14, B15) (#130)

- A signed bitfield (`int c:7`) was read as unsigned (-3 came back as 125) and its setter threw for a negative value. Both generators now read it sign-extended, typed as its declared C type: an enum's underlying type, plain `char` the host's `Cchar`. Its setter takes exactly the field's range and throws `InexactError` outside it (`_bitfield_signed_type`, `_bitfield_sign_extend`, `_bitfield_signed_store`). Unsigned and `bool` fields are unchanged.
- A `char` parameter by value was typed and passed as `UInt8` (`zeroext`) while a `char` return is `Cchar`, so `f(Cchar(-5))` threw, and on x86-64 the callee saw 251. The Tier 2 thunk extended it by the metadata's `UInt8` the same way. A by-value `char` is now `Cchar` in both generators (`_char_param_ctype`). It takes any valid `char` or byte (-128..255, `_integer_arg_conversion`), dispatches on the host's concrete `char` inside a C++ overload set, and the thunk extends it by the host's `char`. `signed char` maps to `Int8` on every host. `char*` is unchanged.
- A C open-enum parameter now takes an `Integer` too, converted by the enum (`Union{E, Integer}`), as C converts implicitly. Bitmask aliases are unchanged.
- Tests: `test_char_bitfield_emission.jl` (unit), `test_char_bitfield_live.jl` (dev; fixtures `char_bitfield_c_test/`, `char_bitfield_cpp_test/`). `test_cpp_mutable_records.jl`, `test_type_mapping.jl` and `test_open_enums.jl` updated to the new emission.

### 2026-11-18: A string at a pointer to plain `char` has `Cstring` semantics on the ccall paths; `signed char*` returns are bytes (audit B16, B18) (#130)

- Every function of a C wrapper, a C++ wrapper's `noexcept` and proven-`nounwind` C-linkage functions, and the fixed parameters of `[wrap.varargs]` passed a `const char*` as `Ptr{UInt8}` with the argument as it came: `my_strlen(SubString("hello world", 1, 5))` was 11 and `my_strlen("ab\0cd")` was 2 with no error. Such an argument is now bound through `JITManager.cstring_arg` (the same string conversion `pointer_arg(Cstring, s)` gives Tier 2): a `SubString` is copied and NUL-terminated, an embedded NUL is an `ArgumentError`, and a `Ptr`, `C_NULL`, a `Ref`, a byte vector pass as before; a `Cstring`, which was a `MethodError` there, passes too. Which parameters: `Wrapper._points_to_plain_char`, also asked by Tier 2's `_pointer_arg_type`.
- `const signed char*` returns came back as a `String` (`{-1, -2, 0}` → `"\xff\xfe"`). The build maps `signed char*` to `Ptr{Int8}` (no `_ptr` sibling); metadata written before is corrected at wrap from the return's `c_type` (`_signed_char_returns!`), which rewrites only a spelling naming `signed char`, so a `char*` return keeps the Cstring policy.
- Tests: `test_cstring_params.jl` (unit), `test_cstring_params_live.jl` (dev) on `test/cstring_param_c_test` and `test/cstring_param_cpp_test`.

### 2026-11-18: C++ globals outside the global namespace (audit B19) (#130)

A namespace member (`cfg::depth`) and a static data member (`Stat::count`) are exported under mangled symbols, but the metadata keyed every global by its bare DWARF name, so the wrap dropped them as "not in the library's dynamic symbol table", and a static member's definition (`DW_AT_specification`, no name of its own) was not recorded at all. `parse_dwarf_dump` now reads each variable's `DW_AT_linkage_name`, specification, access and scope (`_library_variables`; DWARF 5's in-class `DW_TAG_variable` and DWARF 4's `DW_TAG_member` both), and `globals` is keyed by the symbol with `name`, `scope` and, when not public, `accessibility`. GeneratorCpp names the accessor by the qualified name (`cfg_depth`, `geo_Vec3_live_count`), binds the symbol, and gives a type it cannot hold by value (`std::string`) the `_ptr` accessor only. Private and protected static members get no accessor; `constexpr` members with no symbol are listed in the new `global_constants` metadata key; the wrap says how many of each. C wrappers are byte-identical. A package gets this on a rebuild, not a re-wrap. Tests: `test_cpp_globals.jl`, `test_cpp_globals_live.jl` (DWARF 5 and 4, libdw against readelf).

### 2026-11-18: A pure virtual member function is called through the vtable (audit B21) (#130)

`virtual const char *name() const = 0;` has no definition, so no symbol, and the wrap surface is built from the symbol table: an interface's own methods had no wrapper, and nothing could call `name()` on the `Animal*` a factory returned. No dialect change.

- The parser records, on every member function a record declares, whether it is pure and its vtable slot (`DW_AT_vtable_elem_location`); libdw prints both as readelf does.
- The build writes a function row marked `vtable_only` for every public pure virtual a library record declares and no symbol defines, with its DWARF signature and slot. Passed over, each with a reason in the metadata's `vtable_methods` and in the wrap report: a destructor, a private or protected member, a variadic one, a class with internal linkage.
- Its thunk is one `jlcs.vcall` and declares no callee. The wrapper binds it like any Tier 2 method, JIT or AOT (`Animal_name(p)`, the `_ptr` sibling of a `char*` return, the factory struct's proxy), never through `ccall`. An override that throws arrives as `CxxException`.
- A pure virtual that takes or returns a record by value is a refusal: a vtable call carries scalars and pointers only, and there is no symbol to call instead.
- The constructor of an abstract class is a refusal. It was bound to the base-object constructor, which on storage of its own leaves an object whose pure slots hold `__cxa_pure_virtual`; `Animal_describe(p)` on such an object already ended the process.
- `verify_wrap_surface`, the JIT's pre-flight and `VisibilityProbe` no longer take such a row's name for a symbol.
- Tests: `test_pure_virtual_methods.jl`, devtests `test_pure_virtual_live.jl`; `test_libdw_dwarf_live.jl`, `test_virtual_classes_live.jl` and `test_visibility_probe.jl` updated.

### 2026-11-18: Operator names are a function of the operator (audit B22) (#130)

The build read the `<` of `operator<`, `<<`, `<=`, `<<=` and the `>` of `->`, `->*` as a template bracket, so those names kept their parameter list (`geo_Vec3_operator_geo_Vec3_constref_const`), and an operator template's class kept its return type (`bool geo::V`), which no receiver gate recognised. The curated list made `operator()`, `operator[]` and `operator,` all `Class_operator`, `->` the same as `-`, and `new[]` the same as `new`, so pugixml's `<`/`>` and `<=`/`>=` pairs derived alike and one of each was dropped.

- The split steps over an operator's token (`Compiler._operator_token_at`), and the return-type strip handles operators.
- `_julia_function_name` reads the operator from the symbol (`_operator_spelling`) and gives those operators words: `operatorless`, `operatorgreater`, `operatorlessassign`, `operatorgreaterassign`, `operatorlessless`, `operatorgreatergreater`, `operatorlesslessassign`, `operatorgreatergreaterassign`, `operatorminusgreater`, `operatorminusgreatermul`, `operatorcall`, `operatorindex`, `operatorcomma`, `operator_new_array`, `operator_delete_array`. Every other operator's name is unchanged.
- `Class_operator` stays bound, with the methods it had, through copies placed before the dedup (`_operator_legacy_aliases`), and a `[wrap.rename]` key on it still matches.
- Names reach a package on re-wrap; an operator template's class needs a rebuild.
- Tests: `test_function_name_derivation.jl` ("operators"), `test_local_entity_names.jl`.

### 2026-11-18: A record's field may point at a factory class (#130)

- A C++ class with a factory and a deleter is emitted as an owning `mutable struct X` holding a handle. It was written after every record, but the struct loop counted it as defined at its DWARF position, so `struct Cage { Animal *pet; }` emitted `pet::Ptr{Animal}` above `Animal`, and the wrapper failed at include with `UndefVarError: Animal`.
- Such a class is now defined ahead of every record when a record's field names it (`Ptr{X}`, `Ptr{Ptr{X}}`, `NTuple{N, Ptr{X}}`), with one inner constructor that stores the handle (`_idiomatic_early_type`). Its factory constructors follow every record as outer constructors, so a factory that takes the record holding the pointer, a later record, an enum or another factory class still loads. A record that a pointer cycle sorts ahead of the class keeps `Ptr{X}` instead of `Ptr{Cvoid}`.
- Wrappers with no such field are byte-identical (stress_test, mi_test, vi_test, finalizer_test, pure_virtual_test).
- New write-time guard `_assert_types_defined_before_use`: it refuses a name in a field type, a type-parameter bound or a method's argument types that the module binds only further down.
- GeneratorC has no owning types and does not have the bug.
- Tests: `test_factory_field_order.jl` (unit), `test_factory_field_order_live.jl` (dev, `test/factory_field_test/`).

### 2026-11-18: Factories that share a constructor signature are called by name; no method is defined twice (#130)

- A factory class's constructors were deduplicated by parameter text, names included, so two factories of one Julia signature defined it twice. `make_animal(int legs)` and `make_animal_doubled(int half)` both gave `Animal(::Cint)`: included as a file, the second replaced the first silently (`Animal(Cint(4))` made 8 legs), and a precompiled package refused to load. Text-identical parameters went the other way and silently dropped a factory: `finalizer_test`'s `Rect` lost `make_rect`, and `vi_test`'s `Left()` called `make_diamond_as_left`.
- A signature one factory has keeps its plain constructor, byte for byte. A signature several share is none of theirs: each takes `Val(:<factory>)` first, in the inner and the early (outer) form (`_factory_ctor_plan`). The struct's docstring and a `wrap:` line name them.
- Method proxies are keyed by dispatch signature.
- `_assert_no_duplicate_methods` refuses any wrapper that defines one method twice. Every dev-suite wrap passes it; the Hub's curl wrapper would not (`Curl_ssl()`, a C global's accessor beside the struct's zero-initializer).
- Tests: `test_factory_ctor_collisions.jl` (unit), `test_factory_ctor_collisions_live.jl` with `test/factory_ctor_test/` (dev). `test_cpp_finalizers.jl` and `finalizer_test/probe_finalizers.jl` now name the `Rect` factory.

### 2026-11-18: `/stable/` is the released manual again (#129)

The docs workflow's `/dev/` → `/stable/` mirror, meant only for a repository with no release tag, ran on every deploy: its tag test piped `git ls-remote` into `grep -q` under `pipefail`, and git's SIGPIPE read as "no tags". It replaced Documenter's link to the newest release with a copy of main's manual and cut the releases out of the version picker. The test no longer uses a pipe, and a failing `ls-remote` fails the step. No test in the suites covers a workflow file; the three cases above were run by hand.

### 2026-11-18: a class passed by value: the thunk declares what it calls, and makes the temporary C++ would (#127)

- `using` a wrapper died (SIGSEGV in MLIR's translation) when any wrapped function took, by value, a class with a destructor: the thunk module called the class's C1/D1 without declaring them, because their only declarations were their own thunks' and the manifest filter dropped those. The function-thunk pass now declares every constructor and destructor a scope names, once; the JIT pre-flights them; and a module that calls an undeclared symbol is refused by name before the JIT and the AOT stage see it.
- A move-only class was duplicated bytewise and one copy destroyed. How the temporary is made is read from the declared constructors: copy; move where C++ has no copy; bytes only where the copy is trivial; otherwise an ABI trap that says why. The temporary is ended by D1, or D2 where it takes no VTT, never by the deleting destructor, and is aligned as an object.
- A class in a namespace, a nested class and a template specialization were never found for their parameter and went as bytes; they take the same path now.
- Tests: `test_byvalue_class_temporaries.jl`, `test_byvalue_class_live.jl`.

### 2026-11-18: a pointer to an enum is a pointer, `unsigned __int128` is a type, the character types are scalars (#127)

- `E*` and `E&` were mapped to the enum by value: `void out_enum(enum Small *out)` was `ccall(..., (Small,), out)` and C wrote through the value (SIGSEGV); in C++ `color_is(const Color&, Color)` returned false for equal values. They are `Ptr{E}` and `Ref{E}` in parameters, members, globals and returns.
- One `unsigned __int128` refused the whole wrap. It is `UInt128`, and a parameter or return the map has no Julia type for is one trap stub naming the C type, on every ccall-emitting path of both generators.
- `ccall` passes a 128-bit integer as two halves, which matches C only while both get registers (five `long`s and then an `unsigned __int128` read a wrong value; signed `__int128` had the same latent bug). The C generator refuses those positions; the C++ generator sends them to a thunk; a thunk refuses them under Win64.
- `char8_t`, `char16_t`, `char32_t` are integers, and an enum defined with no enumerators (`std::byte`) has an entry.
- Tests: `test_type_mapping.jl`, `test_type_mapping_live.jl`.

### 2026-11-18: a Tier 2 call checks what it is given where C++ takes a pointer (#127)

- A pointer parameter and every `this` is `::Any`, and `JITManager.invoke` boxed whatever arrived: a struct value as `this`, a Julia function for a function pointer, a `Vector` for `const std::vector<int>&` were each read as an address (SIGSEGV), and in an overload set a scalar no integer overload took fell into the `const char*` member. A Tier 2 body now converts every such argument with `JITManager.pointer_arg(<declared type>, x)`; anything it does not accept is a `MethodError` with a hint, before any C++ runs.
- An STL container taken by value takes the value the library returned for one (`vec_sum_val(vec_iota(5))` segfaulted).
- A `char*` takes a string with `Cstring` semantics: a `SubString` is copied and terminated (it was read past its end), an embedded NUL is an `ArgumentError`.
- Changed for callers after a re-wrap: a Tier 2 pointer parameter no longer takes an array of another element type, a string for `void*`, a `Ref` to a Julia object, or a handle type with no `unsafe_convert(Ptr{Cvoid}, x)`.
- Tests: `test_tier2_pointer_args.jl`, `test_tier2_pointer_args_live.jl`.

### 2026-11-18: wrappers bind the complete-object constructor and destructor; every virtual method dispatches through the vtable (#127)

- `<Class>_<Class>` is C1 and `<Class>_destroy_<Class>` is D1; `<Class>_delete_<Class>` is D0 with one parameter; no wrapper takes a VTT. `VBottom_VBottom(p)` ran the base-object constructor with no VTT and segfaulted. C2/D2 stand in only for a class with no virtual base.
- Three causes of static calls for virtual methods: a class with no data members of its own (`Dog_name(puppy)` returned "dog"), a class a later compile unit only declares, and a `noexcept` virtual bound as a plain `ccall`.
- For consumers: thunk names move from C2/D2 to C1/D1 on the next wrap, and `noexcept` virtuals from tier 3 to tier 2. A consumer that names a thunk must read the name from the wrapper.
- Tests: `test_structor_variants.jl`, `test_virtual_dispatch.jl`, `test_virtual_classes_live.jl`.

### 2026-11-18: C linkage that may throw takes a thunk; a symbol with no debug information is an alias or a refusal (#127)

- In a C++ library a function with C linkage reaches `ccall` only when its definition is `nounwind` in the linked IR; any other takes a thunk and a throw arrives as `CxxException`. `extern "C" int f(int x) { if (x < 0) throw …; }` ended the process in `std::terminate`.
- Cost, measured on the repo's fixtures: 36 C-linkage functions moved to thunks (stress_test 25 of 65; 12 with `-O2` in `[compile] flags`); a JIT thunk call is about 46 ns against 2 ns. Metadata without the `nounwind` key takes the thunk, so a C++ package's C API runs through thunks until the package is rebuilt.
- A symbol with no DWARF entry takes the signature of the described exported function at its address (`int f(int) __attribute__((alias("g")))` was bound as `f()::Cint`); one with no such function is a refusal that says there is no debug information.
- Tests: `test_c_linkage_unwind.jl`, `test_c_linkage_unwind_live.jl`, `test_alias_signatures.jl`, `test_alias_signatures_live.jl`.

### 2026-11-18: one screen for every top-level name a wrapper binds (#127)

- A library identifier that is also a name of the wrapper's own text changed what the text meant: `int String(int)` became a method of `Base.String` in every module (`String(1) == 101`); `int Cint(int)` made `Cint(::Enum)` a `MethodError`; `eval`, `include`, `ccall`, `Base`, `Libdl`, `RepliBuild` failed the load; `LIBRARY_PATH` and `METADATA` refused the wrap; C++ records `Bool`, `Cvoid`, `Int`, `Integer`, `Cstring`, `UInt8` segfaulted or failed to load.
- `Wrapper/NameScreen.jl` asks Julia and the wrapper's text and keeps no list. Functions become `String_`, records `c_Integer`, enumerators `Kind_Symbol`; a module name the text uses is an error naming `[wrap] module_name`; `wrap` prints each move. `[wrap.rename]` wins. A wrap may generate twice.
- Tests: `test_name_screen.jl`, `test_name_screen_live.jl`.

### 2026-11-17: Julia 1.13 is the floor from 4.6.0 (#126)

4.6.0 requires Julia 1.13. CI tests Julia 1.13 and 1.14 (LLVM 20 and 23). Julia 1.12 (LLVM 18) is supported by the 4.5 line, last released as 4.5.1 from branch `release-4.5`.

### 2026-11-17: a dialect ABI version, and the recipe to register `JLCS_jll` (#125)

**What shipped**

- `src/mlir/ABI_VERSION`, compiled in by `CMakeLists.txt` and exported as `jlcs_abi_version()`; `JLCSLibrary.ABI_VERSION` reads the same file, so a build from the checkout always agrees.
- `JLCSLibrary.library_abi_version`, `abi_problem`, `verify_abi!`: asked once per library per process, in `path()` (so before the `ccall`s' own open) and in `MLIRNative.check_library`. A library that does not load has no version to compare; that stays the loader's error. The doctor reports a mismatch for a local build and for the artifact.
- `src/mlir/VERSION`: the binary's version. The local recipe reads it; `write_artifacts_toml.jl` takes only that version's tarballs.
- `deps/jlcs_jll/yggdrasil/build_tarballs.jl`, and the local recipe restaged to the layout of a clone so both run the same script. `julia_compat` is 1.10.

**What was found**

- The probe opens the library with the flags the `ccall`s' own open uses: the first open of a library decides how its symbols bind.

**Tests**

- `test_jlcs_abi_version.jl` (unit): one number read by both sides and no second copy; the refusal and its advice per source; the two recipes being the same build, and the Yggdrasil one naming a pinned commit and no local path.
- `test_jlcs_abi_live.jl` (dev): the library in use reports the version; libraries built in the test with another version, with none, and one that does not load.
- An `abi` probe in `test_jlcs_artifact_live.jl`.
- runtests, unit (6416) and devtests (4858) pass on Julia 1.13; the dialect area also with `REPLIBUILD_JLCS=artifact` (2928).

### 2026-11-17: `llvm-dwarfdump` comes from the resolver, the system's first and a bundled one from LLVM 20 (#124)

A JIT C++ wrapper needed `llvm-dwarfdump` on PATH every time it loaded. It now falls back to `LLVM_unified_jll`'s copy where there is no system one and Julia's LLVM is 20 or newer.

- **Shipped:** `llvm-dwarfdump` in `Tools.PROVIDERS` with `sibling`, `min_llvm` and `system_first`; `Tools.order(name)`; `parse_vtables` and `Debug.dwarf` through `Tools.tool_cmd`; the doctor names a bundled copy.
- **Found:** a tool that reads DWARF is not version-free because DWARF is. LLVM 18's dumper prints typedef names unqualified, which changed the classes on 11 of 42 Hub libraries and the thunk IR of 9 of 10 C++ packages; LLVM 20's matched LLVM 23's on all 42. A bundled copy is therefore never preferred to the system's, and never used below LLVM 20.
- **Tests:** `test_tools_resolver.jl`, `test_bundled_dwarfdump_live.jl`.

### 2026-11-17: the resolver test names the tool that did not start (#123)

One Windows job on `main` failed in `test_tools_resolver.jl` when a tool's first `--version` took longer than the probe's 20-second limit on a loaded runner. The assertion now waits 180 seconds and reports the tool and its source. Test only.

### 2026-11-17: libdw as a second DWARF reader, and two readelf misreads (#121)

**What shipped**

- `Builder/LibDW.jl`: `DumpLines(path)` walks the DIE tree through libdw and produces readelf's lines as the parser asks for them, once per parser pass; `file_tables` is `_dwarf_file_tables`' answer; `info_dump` writes the whole text for inspection. `Compiler._dwarf_reader` reads `REPLIBUILD_DWARF`; libdw asked for where it cannot work is an error, never the other reader. A library without debug info is an empty dump, as readelf's is.
- `parse_dwarf_dump` iterates its input through `_dump_lines`, so the readelf path no longer builds a vector of lines either.
- `test/tools/dwarf_readers_diff.jl`: both readers over existing libraries (`--hub <path>`), comparing the five parsed tables key by key.

**What was found**

- **An array of 65536 elements or more had no elements.** GNU readelf prints a constant stored in four or eight bytes in hex (`DW_AT_count : 0x10000`), and the bound was read with `(\d+)`, which took the `0`. `DW_AT_data_bit_offset` had the same read. Both go through `_dwarf_count`.
- **A `-gdwarf-4` build's declaration files were garbage.** A DWARF 4 line table prints `Entry Dir Time Size Name` and was read as DWARF 5's layout, so every name came out as `0\t0\t<name>`. Each table is now read by its own column header, and a relative name is resolved against the unit's `DW_AT_comp_dir`. DWARF 5 output is unchanged.
- With those fixed, the two readers give identical tables on 36 fixture libraries and 41 Hub libraries (oneDNN and llama.cpp left out for size).
- Jolt and Bullet built and wrapped by `main`, by this stack, and by this stack with `REPLIBUILD_DWARF=libdw`, in one directory: the same `LIBRARY_SHA`, metadata and manifests, and the same wrapper apart from `generated_at`.

**Tests**

- `test_libdw_reader.jl` (unit): reader selection, the location-expression printer, and every tag and attribute name the parser matches being printable.
- `test_libdw_dwarf_live.jl` (dev): equal tables from both readers at DWARF 4 and 5, C and C++; libdw with every GNU dumper removed; the 65536-element array from either reader.
- runtests, unit and devtests pass on Julia 1.13; devtests also with `REPLIBUILD_DWARF=libdw`.

### 2026-11-17: the C bucket's linker and fallback tools come from the package (#120)

**What shipped**

- `Compiler._bundled_linker` / `_bundled_linker_flags`: `ld.lld` through `Tools`, only for `language = c`, on Linux, beside the JLL clang, when `Tools` took the JLL's copy or `REPLIBUILD_TOOL_LD_LLD`. `REPLIBUILD_TOOLS=system` is the driver's own linker, never an `ld.lld` on PATH. `_toolchain_identity` names the choice.
- `Tools.matched_llvm_bin`: LLVM_unified_jll's tools directory when its `llvm-link` and `opt` start and report `Base.libllvm_version`'s major; the last entry of `LLVMEnvironment.c_toolchain_bin_dir`. A program run from it gets its library path after the toolchain overlay (`Tools.with_dir_env`), and `_llvm_tool_major` starts it the same way.

**What was found**

- The driver starts LLD in the clang's own environment, which is what lets it find its libLLVM; that is why the bundled linker needs the JLL clang.
- The rules a link must keep hold under LLD: `test_reproducible_link.jl` and `test_codegen_flags.jl` pass, and the live test checks `SYMBOLIC` on the result.
- Jolt and Bullet (C++, so not linked by LLD) built and wrapped by `main` and by this stack in one directory give the same `LIBRARY_SHA`, metadata and manifests, and the same wrapper apart from `generated_at`.

**Tests**

- `test_bundled_linker.jl` (unit), `test_bundled_linker_live.jl` (dev).
- `test_c_inprocess.jl`'s fallback case now runs: 17 of 17, none skipped.
- runtests, unit and devtests pass on Julia 1.13.

### 2026-11-17: a prebuilt libJLCS, and one resolver for the non-LLVM tools (#119)

**What shipped**

- `deps/jlcs_jll/build_tarballs.jl`: a BinaryBuilder recipe for libJLCS. `-DJLCS_STATIC_LLVM=ON` (new, off by default) links LLVM and MLIR as archives and exports only `mlir*`, `jlcs*` and `registerJLCSDialect` through `src/mlir/jlcs_exports.map`. `-DJLCS_MLIR_TABLEGEN` names a host `mlir-tblgen` for a cross build. `write_artifacts_toml.jl` writes the `Artifacts.toml` entries from the tarballs.
- `Builder/JLCSLibrary.jl`: where libJLCS is, decided when the library is first needed and never at precompile. `deps/build.jl` fetches the artifact before trying a local build; `check_environment()` reports it without downloading and no longer requires `mlir-tblgen` and cmake for Tier 2 when the library is prebuilt.
- `Builder/Tools.jl`: the tool resolver. A JLL copy counts only if it starts, and its environment rides on the `Cmd`. cmake and ninja get no library path, since they start the system compiler. `BuildBridge.execute` resolves a tool name itself; a command literal goes through `Tools.tool_cmd`.

**What was found**

- `LLVM_full_jll` exports MLIR's archives with the LLVM shared library as their dependency, so a static link has to repoint every imported MLIR target at LLVM's component archives.
- Its archives are GCC-built: a clang build of the static library asks for a constructor variant (C2) they do not define. `-z defs` makes that a link error instead of a library that fails only under `RTLD_NOW`.
- The toolchain overlay sets `PATH` and the loader path outright, so a JLL tool's environment has to go on after it.

**Tests**

- `test_tools_resolver.jl` (unit), including a walk of the parsed source for a command literal that names a resolved tool outside `Tools.tool_cmd`.
- `test_jlcs_library.jl` (unit), `test_jlcs_artifact_live.jl` (dev).
- runtests, unit and devtests pass on Julia 1.13, devtests also with `REPLIBUILD_JLCS=artifact`; the new unit tests and the artifact load pass on Julia 1.12.

## v4.5.2 (2026-11-22)

Released from branch `release-4.5` (#139), not from `main`: version 4.5.1 →
4.5.2, Julia compat `1.12` (CI tests 1.12 and 1.13). A patch release of the
Julia 1.12 line that carries two of the v4.6.0 entries above and nothing else:

- #136, const-qualified types in the thunk generator, and a byte-bodied record
  on the marshal path;
- #137, the forced unit leaves out a header that defines functions, and a
  failed relink falls back.

Each defect was confirmed on registered 4.5.1 with Julia 1.12 before it was
ported. #135 is not in it: the regression it fixes entered `main` after 4.5.1.

What a package needs: nothing for a wrapper that calls through the JIT; a
re-wrap for one with a compiled thunks library (`aot_thunks`); a build for a
package that failed on 4.5.1 with "multiple definition of".

The full section is `CHANGELOG.md` on the `release-4.5` branch.

## v4.5.1 (2026-11-17)

Version 4.5.0 → 4.5.1; Julia compat `1.12` (CI tests 1.12 and 1.13).
**This is the last release line that supports Julia 1.12.** The work that
follows it moves RepliBuild's tools and the dialect library into the package,
at Julia's own LLVM, and Julia 1.12's LLVM 18 is too old for part of that; it
is planned as 4.6.0 with Julia 1.13 as the floor.

What a package needs to pick this release up:

- **A rebuild** (delete `.replibuild_cache/project_hash`) for what lives in
  the metadata: memberless records (#101), `std::string` parameters (#103),
  the forced inline constructors, member functions and default arguments
  (#105, #108, #111), `[types] records` (#107).
- **A re-wrap** for the rest: nested-type aliases (#110), the SIMD union
  classes and narrow integer arguments in the thunks (#114, #115), a C
  integer parameter taking an enum (#106, #109).
- **One rename to check for in callers:** a class whose only destructor is the
  deleting one is bound as `<X>_delete_<X>`, no longer `<X>_destroy_<X>`
  (#102).

Builds and wraps of large C++ packages are faster with identical output
(#116), CI's move to Ubuntu 26.04 is handled (#117), and 64-bit unsigned
enumerators are right under both JSON majors `Project.toml` allows (#118).
The sections below are compiled from the merged pull requests' `## Changelog`
headings, newest first.

### 2026-11-17: an enumerator above `typemax(Int64)` survives the metadata read on JSON 0.21 (#118)

JSON 0.21 reads an integer above `typemax(Int64)` as an `Int64` wrapped modulo 2^64; JSON 1.x returns a `BigInt`. A 64-bit unsigned enum's top values therefore reached the generators negative on one of the two majors `Project.toml` allows: `Status(-281474976710656)` on an `OpenEnum{UInt64}` (an `InexactError` at load), and a flag set with bit 63 emitted as an open enum.

- **Shipped:** `Wrapper._enumerator_value`, which both generators read every DWARF enumerator through: a negative value of an 8-byte unsigned enum is the value plus 2^64; a signed enum and every narrower enum are untouched; a value beyond `Int64` is an `Int128` under both majors.
- **Found:** `test_wide_enums_live.jl` was green or red by which JSON the gitignored Manifest had resolved (a worktree's had 0.21.4, the main checkout's 1.x). Widening the read itself (`inttype`) was rejected: it changes the type of every integer in the metadata on one major only.
- **Tests:** `test_enumerator_values.jl` (unit, toolchain-free) writes metadata as the build does, reads it as wrap does and runs both generators; with the helper neutered it fails in both on JSON 0.21.

### 2026-11-17: the doctor probes the PATH's own `llvm-config` before a versioned name (#117)

GitHub's Ubuntu 26.04 image ships LLVM 21 as `llvm-config-21` beside whatever is on PATH. The doctor probed `<name>-<minimum>` first, read 21, and judged a libJLCS built against the PATH's LLVM 23 "built against LLVM 23.1.6, but llvm-config is 21.1.8": Tier 2 unavailable on a working toolchain, and every x86-64 cell of `tier2-linux` red before a test ran.

- **Shipped:** `EnvironmentDoctor._versioned` tries the bare name, then versioned names newest first; `_pick_llvm_tool` takes the first that meets the minimum and keeps "too old" for when nothing else is there.
- **Found:** the doctor, `build.sh` and `find_system_llvm` each answered "which LLVM" their own way; the doctor now agrees with `build.sh`, whose LLVM libJLCS is built against. A runner image is a toolchain: read the log's `Runner Image` lines before the diff.
- **Tests:** `test_doctor_llvm_probe.jl`.

### 2026-11-17: the forced unit's rows are tried in groups, and two scans become lookups (#116)

Profiling a Jolt build and wrap showed three costs that were RepliBuild's own, each invisible on a fixture and quadratic or near it at library size.

- **Shipped:** `_alone_verdicts` tries the forced unit's rows in groups of `_ALONE_GROUP_SIZE` and halves a failing group, in place of one compile per row. `_forced_exportable_ir` asks the symbol set about each definition's name instead of scanning every symbol against every `define` line. `_strong_member_index` files a library's strongly defined members by class once, for `_type_manifest` and `_resolve_type_imports`.
- **Measured:** Jolt's build with a warm IR cache 583 s to 237 s, its wrap 35.9 s to 23.2 s; Bullet's build 141 s to 108 s. Outputs byte-identical (library hash, forced unit, metadata apart from `timestamp`, wrappers and manifests of thirteen Hub packages).
- **Found:** Julia's profiler does not sample a task waiting on a process, so stage time has to come from timestamps on the build's log lines; two directories never compare equal, because output paths are baked into the metadata and the skip reasons. Both are in `CLAUDE.md`'s new Performance section, with the method.
- **Tests:** `test_inline_constructors.jl` (the verdicts equal one compile per row, with far fewer compiles; a library-sized export rewrite finishes in seconds), `test_cross_library_types.jl` (the index gives the scan's answers).

### 2026-11-16: a thunk passes a narrow integer the way a C caller does (#115)

- **An enum is an integer.** A by-value enum parameter crosses as its underlying integer, sized by the enum's `byte_size` (`_enum_mlir_int`), never as a one-member record and never through `map_cpp_type(julia_type)`, which answered a struct for `Int8` and `UInt16`.
- **Every integer argument narrower than `int` is extended by the thunk** (`_narrow_int_extension`): `i1`, `i8` and `i16`, enum or plain (`bool`, `char`, `uint8_t`, `short`, …), are loaded at their width, zero- or sign-extended to `i32` by the parameter's or the enum's signedness (plain `char` follows the host's `Cchar`), and the callee is declared taking the `i32`. A plain narrow integer was passed as `i8` with no extension, which happened to work because the value had just been loaded from memory; it is now stated.
- A real one-member record (`struct { char c; }`) is unchanged: it is a record in C too, and its callee reads only its bytes.
- The Julia side is unchanged; this is a change to the thunk module only, so a package gets it on a re-wrap.

**Tests**
- `test_narrow_args_live.jl` (dev, on `test/narrow_arg_test`, callees built by the system compiler and kept out of line): a member function indexing an array with a `uint8` enum (Jolt's shape), `uint8`, `int8` and `uint16` enums, a 32-bit enum, plain `uint8_t`/`int8_t`/`uint16_t`/`short`/`bool`, and all kinds mixed among a `long` and a `double`; 200 rounds each with the stack disturbed between calls. It also reads the thunk module the engine was given: each callee is declared with `i32`, each extension matches the type's signedness, and no enum appears as a record in a declaration or a call. On `main` the child segfaults.
- `runtests.jl` green, `unit.jl` 5937/5937, full `devtests.jl` 4708 pass with the 1 broken `main` has.
- `test/tools/abi_fuzz.jl --seeds=1:30`, `main` against this branch: 1386 result rows each, identical apart from timings.

**Jolt** (a copy of the Hub's package as built on `main`, re-wrapped on this branch): its `test_deep.jl` with an added check that calls `JPH_PhysicsSystem_GetNumActiveBodies` and `JPH_BodyManager_GetNumActiveBodies` once per step for 200 steps and compares each with the field `mNumActiveBodies[0]`. With the Hub's current wrapper the process segfaults in that check; re-wrapped, all 400 calls agree and the rest of the test passes.

### 2026-11-16: a 16-byte SIMD vector takes part in the SysV eightbyte merge (#114)

- `SysVRecordABI`: a 16-byte vector member is a `:vec16` leaf, (SSE, SSEUP), merged like any class: SSEUP against SSE is SSE, against INTEGER it is INTEGER, and an SSEUP left with no SSE below it becomes SSE. Only where (SSE, SSEUP) survives the merge (a vector alone, or beside a member covering one eightbyte, e.g. `union { __m128; double; }`) is the record still `:unstated` and trapped.
- AAPCS64 refuses a `:vec16` leaf exactly as it refused the old `:unstated` one (a record holding a vector is not modelled there); Win64 does not read this classifier.
- Not built, logged in CLAUDE.md: a record that IS one 16-byte vector by value, which needs a vector-typed call statement in the dialect.

**Tests**
- `test_sysv_abi_oracle.jl`: five union-with-vector records added to the table diffed against LLVM's ABI library (LLVM 23); four agree as register classes, and the vector-beside-a-double is the refusal it should be. 1961/1961.
- `test_simd_union_live.jl` (dev, on `test/simd_union_test`, callee built by the system compiler): the float union both ways, among other int/double/float arguments, the integer union, the union one record down, member functions, and the lone vector still refused. Every lane is checked from a child.
- `runtests.jl` green, `unit.jl` 5930/5930, full `devtests.jl` 4652 pass with the 1 broken `main` has.
- `test/tools/abi_fuzz.jl --seeds=1:30`, before (`main`) and after: 1386 result rows each, identical apart from timings.

**Jolt** (a copy of the Hub package, built cold on a branch merging this with #112 and #113, with the header override and the CPU-compute exclusion removed from its recipe):
- A like-for-like re-wrap of one metadata: 413 trap stubs on `main`, 4 with this change, none of them vector types.
- The full build's wrapper has no vector trap left. What remains: 669 `align_val_t` (aligned `operator new`/`delete` overloads), 52 `Mat44` and a few other 64-byte records, 6 unknown classes, and 3 singles.
- Jolt's `test_deep.jl`, with its nine shim calls replaced by the direct ones (`JPH_BodyInterface_GetCenterOfMassPosition`, `GetLinearVelocity`, `SetLinearVelocity`, `AddImpulse`, `SetAngularVelocity`, `GetAngularVelocity`, `SetPosition`, `GetPosition`): 145/145, including the HelloWorld trajectory bit for bit against the same scene in C++.

### 2026-11-16: a fragment header no longer takes the forced unit's rows with it (#113)

- `generate_inline_definitions` compiles the unit's include block by itself before any row is judged. When it fails, each header is compiled alone, in parallel (`check_headers!`, the check that used to run serially and only after a round that named no row), and dropped from every row's list; a row left with no header is skipped as "its header does not compile on its own (<header>: <error>)". The default-argument rows follow the same headers.
- The wrap report groups that reason apart from rows that do not compile themselves.
- Cost: one extra `-fsyntax-only` compile of the include block per build that has a forced unit; the per-header pass runs only when that fails.

**Tests:** `test_fragment_header_live.jl` (dev, on `test/fragment_header_test`: two ordinary classes and one declared through a begin/end pair; the ordinary rows are forced and run, the fragment's rows are skipped for their header, nothing is blamed on a row). On `main` the same fixture skips an innocent member, `Plain::twice`, as "does not compile: expected '}'". `test_inline_methods.jl` covers the report's grouping. `runtests.jl`, `unit.jl` and `devtests.jl --area=build,dwarf,cpp` green.

Jolt itself was not rebuilt on this branch alone; the Hub can restore `-DJPH_USE_CPU_COMPUTE` and the three excluded paths once this is merged.

### 2026-11-16: an enumerator above typemax(Int64) no longer ends the wrap (#112)

- `_is_bitflag_enum` works in `Int128` and answers `false` for a value beyond that; it never throws. The same function is what `TypeImports` asks, so that path is covered too.
- Nothing after the check needed changing: an enum over a 64-bit unsigned type is emitted as `OpenEnum{UInt64}` (or `const E = UInt64` for a flag set), and the value is written as a literal that converts.
- Not changed, logged in CLAUDE.md: `[wrap] exclude_symbols` filters functions and globals and does not reach enums or records, which is why the Hub's attempt to exclude the enum "matched nothing".

**Tests:** `test_c_generator_policies.jl` (the Jolt value set is not a flag set; a mask through bit 63 is; a value beyond any C type is `false`, not an error), `test_wide_enums_live.jl` (dev, on `test/wide_enum_test`: the wrap completes, `0xffff000000000000` round-trips through the library both ways and prints by name, a flag set through bit 63 is an integer alias, an ordinary flag set is unchanged). `runtests.jl`, `unit.jl` (5934/5934) and `devtests.jl --area=dwarf,cpp,c` (1785 pass, 1 broken as on `main`) green.

Jolt itself was not rebuilt here; the Hub can retire `overrides/` once this is merged.

### 2026-11-15: a call that leaves default arguments out is bound (#111)

- `_default_argument_plan`: for every public constructor and member function a library record declares (`record_abi[…]["methods"]`) and every proper prefix of its parameters, one candidate row. The unit writes each as a function in namespace `replibuild_default` that makes the call on `Class* self` (`self->f(a0, …)`, or placement new for a constructor). A call the header has no defaults for is a compile error on its row, which the unit's row tracing drops silently; one that compiles has had its defaults filled in by clang and is the short call's entry point.
- **Which overload:** the arguments have exactly the member's parameter types, so C++ either takes that member or calls the call ambiguous (dropped). A prefix another member of the class declares in full is never generated; that call is that member's.
- **No undefined symbols:** a row is kept only when the member it calls is defined by the library or by the unit itself (read off the unit's IR).
- **Identity in the metadata:** the function's symbol is demangled as `Class::f(prefix)` before the function entries are built, and `_apply_default_argument_identity!` names its first parameter `this`. Both receiver gates, `_julia_function_name`, `[wrap.rename]` and `exclude_symbols` then treat it as the method with fewer parameters, so it becomes one more method of the member's Julia function. Parameter names come from the member's own definition; types and return type are the function's own DWARF. The entry carries `default_arguments` (`of`, `omitted`), and the metadata's `default_arguments.bound` lists every row with its symbol.
- **Not covered** (logged in CLAUDE.md): a static member's short call (its function is removed, since it takes an object the member does not), a free function's, an operator's, a class template specialization's members, graph mode.
- A package gets these on a rebuild, not a re-wrap.

**Tests:** `test_default_args.jl` (unit: candidate rows, each row's line, row tracing, the identity rewrite and what it removes), `test_default_args_live.jl` (dev, on `test/default_arg_test`: an out-of-line and a header-only constructor, `setLimit` with two to five arguments, an overload beside a defaulted member, a by-value record returned through the short call, and no binding where there is no default, where the short call is another member's, for a static and for a protected member; values of the omitted arguments read back through the library from a child). `runtests.jl`, `unit.jl` (5895/5895) and `devtests.jl --area=build,dwarf,cpp` (1799 pass, 1 broken as on `main`) green.

**Bullet3** (a copy of the Hub package, built on this branch): 4,150 candidate calls, 181 bound, of 143 functions. Through the wrapper (9/9): `btDefaultMotionState(start)` gives an identity centre-of-mass offset; `btRigidBodyConstructionInfo(mass, ms, shape)` a zero local inertia; `setLimit(lo, hi)` softness 0.9, bias 0.3, relaxation 1.0; `stepSimulation(dt)` one step of 1/60 (the body falls by g·dt²); `btDbvtBroadphase()` builds. `test_deep.jl` 45/45. The build with warm IR took 182 s against 171 s before; `libbullet3.so` 10.2 → 10.3 MB.

### 2026-11-15: a class-nested type also answers to the name its functions carry (#110)

- The C++ wrapper emits `const btCollisionWorld_ClosestRayResultCallback = ClosestRayResultCallback` for every emitted record declared inside a class, after the layout tables, and keys `STRUCT_SIZES` / `STRUCT_OFFSETS` by both names (`Wrapper._nested_type_aliases`). The alias is `sanitize(scope::name)`, which is the prefix `_julia_function_name` gives the type's functions.
- Additive only. The bare name does not change (consumers use it), and a wrapper with no class-nested type is byte for byte what it was.
- No alias when: the scope is a namespace alone (`ns::T` stays `T`), the name has distinct definitions (`conflict`) or more than one scope, the enclosing class has no entry in the metadata, or the module already binds the alias (a free function `World_Mark` beside a nested `World::Mark`).
- This does not disambiguate two classes that each nest a type of the same name: those are still one bare key, marked `conflict` when their layouts differ, and get no alias. That stays the open problem in CLAUDE.md. Nested enums are not aliased. The aliases are not exported.
- The scope was already in the metadata (`scope` / `scopes`, enclosing records included), so this needs a re-wrap, not a rebuild.

**Tests:** `test_nested_type_aliases.jl` (unit: which records qualify, the section's text, the tables), `test_nested_type_aliases_live.jl` (dev, on `test/nested_type_test`: the alias is the type, both names key the layout, one name through storage, constructor, method and read-back, a taken name not rebound). `runtests.jl`, `unit.jl` (5764/5764) and `devtests.jl --area=dwarf,cpp` (1282/1282) green before `main` was merged in; the merge conflicted only in `test/suites.jl` (adjacent lines), and `runtests.jl` and the unit file are green after it.

**Bullet3** (a copy of the Hub package, re-wrapped): 73 nested types gain a qualified name (`btCollisionWorld_RayResultCallback`, `btCollisionWorld_LocalRayResult`, `btRigidBody_btRigidBodyConstructionInfo`, …); the diff against the previous wrapper is the alias section and the extra table keys only; `test_deep.jl` 45/45.

### 2026-11-15: a fixed-width C integer parameter relaxes like `int` (#109)

- `int32_t` is `Int32` in the metadata, which the relaxed list did not name, so `add_i32(10, 32)` was a MethodError (an `Int` literal is not an `Int32`) and so was an enumerator. GeneratorC and the C arm of the varargs path's fixed parameters now read one list, `_C_INTEGER_PARAM_CTYPES`: the C aliases and `Int8`…`UInt64`. Out of range is an `InexactError` from the body's conversion.
- C++ is unchanged.

**Tests:** `test/c_test/verify.jl` (`add_i32(10, 32)`, `add_i32(OP_DIV, OP_SUB)`, the out-of-range throw). `unit.jl` (5731/5731) and `devtests.jl --area=c` green on the branch before `main` was merged into it; the merge touched no file this commit does.

### 2026-11-15: the build defines the library's inline member functions (#108)

- The DWARF parser writes every member function a record declares to `record_abi[name]["methods"]` (the constructor rows' facts plus `virtual`).
- `_inline_method_plan`: declared minus defined, for public, non-virtual members, spelled from the demangled name (`_method_spelling`). The forced unit takes each address through `replibuild_force::args<A...>::m` / `mc`, which picks the overload with exactly those parameters (`const` or not, a static member through the function-pointer overload) and deduces the return type, into a `used` constant. The symbols join the sidecar and the export rewrite. Metadata gains `inline_methods` (forced rows with `emitted`, skipped rows with reasons) and the wrap report names both.
- `generate_inline_definitions` replaces the body of `generate_inline_constructors` (kept as a wrapper). Every row is one line of the unit, and a failed compile is traced to rows by the lines its diagnostics name, then compiled again; only constructors, whose errors sit in the placement-new helper and name no row, fall back to one compile per row.
- **A member the unit's IR only declares is skipped** ("declared in its header with no body there"): its address in a constant is a data relocation, and the library would not load. The probe compiles to IR for this. Negative-checked by neutering the read: the fixture's library then fails to load on `_ZN2im4Body12declaredOnlyEi`.
- **A class template specialization's members are not forced**; listing the specialization in `[types] templates` instantiates them. Forced, 2,990 of Bullet's 4,999 undefined inline members were `btAlignedObjectArray<T>` and `btAlignedAllocator<T, 16>` over 216 specializations. This is the scope question the report left to the engine; it is one constant (`_TEMPLATE_MEMBER_SKIP`) to reverse.
- Passed over silently: constructors and destructors, virtual members (emitted with the vtable), private, protected, implicit and deleted members. Not covered, logged in CLAUDE.md: free inline functions and operators (no class DIE declares them), inline destructors, volatile or ref-qualified members, graph mode.
- A package gets its inline methods on a rebuild, not a re-wrap: older metadata has no `methods` rows.

**Tests:** `test_inline_methods.jl` (unit: parser rows, spelling, plan, unit text, diagnostic-to-row tracing, the IR reading, the report), `test_inline_methods_live.jl` (dev, on `test/inline_method_test`: 15 members forced and called from a child, including a const/non-const pair, an overload set, a static, an operator and an `always_inline` member). `test_by_value_crossing.jl` and `test_memberless_records.jl` set the new `methods` key aside where they state an entry whole. `runtests.jl` and `devtests.jl --area=build,dwarf,cpp` green; `unit.jl` ran 5817 pass with those four assertions failing, which the last commit fixes (both files re-run green; the full unit suite was not re-run after it).

**Bullet3** (a copy of the Hub package, built on this branch):

| | before | after |
|---|---|---|
| functions in the wrapper | 5,576 | 7,365 |
| `libbullet3.so` | 8.9 MB | 10.2 MB |
| `Bullet3.jl` | 4.75 MB | 5.95 MB |
| `test_deep.jl`, whole process | 24 s | 34 s |

2,009 member functions of 190 classes forced. All 24 methods the report lists are bound, `test_deep.jl` is 45/45, and the report's own checks pass through the wrapper (11/11): `setLinearVelocity` then `getLinearVelocity`, `applyCentralImpulse` on a 2 kg body, `setFriction`/`setRestitution`, `isActive`, `btTransform::getOrigin`, hinge `setLimit` then `getLowerLimit`, `setBreakingImpulseThreshold`, `isEnabled`. A build with warm IR takes about 170 s, most of it #105's per-row constructor fallback. Clipper2 was not rebuilt.

### 2026-11-15: `[types] records` makes a class no source mentions visible (#107)

- New key `[types] records = ["btDefaultMotionState", "ns::Class"]`. A generated unit (`replibuild_records.cpp`, `Compiler.generate_visible_records`) includes `[wrap] shim_headers` then `[types] template_headers` and instantiates `replibuild_force::record<T>(T*)` per entry. It is compiled in the first pass beside the templates TU, so the first extraction sees the class and the inline-constructor pass forces what it declares.
- An entry that does not compile against those headers (a misspelled name, a declared-only class, a missing header) is a build error naming each bad entry with the compiler's error; the helper takes `sizeof(T)` so a declared-only name cannot pass silently.
- An entry that compiles and still has no definition in the metadata (constructor homing under plain `-g`) is a warning naming it and the flag to add.
- The key is in `Discovery.PRESERVED_TOML_KEYS`, round-trips through `save_config`, and is in `docs/src/config.md`.
- Not for a class template: a specialization goes in `[types] templates`, whose `template class T;` line is invalid for a non-template, which is why that key could not do this.
- Seen on the way, not changed: #105's helper struct (`replibuild_force::ctor_impl<true, T, A…>`) gets a memberless-record entry and is emitted as a `struct ctor_impl_true_…` in the wrapper.

**Tests:** `test_visible_records.jl` (unit: the key, the unit's text, the name lookup), `test_visible_records_live.jl` (dev, on `test/visible_record_test`: not listed → absent; listed → a type, the inline constructor forced and called from a child; plain `-g` → the warning; a typo and a declared-only name → the build error), `test_toml_preservation.jl`. `runtests.jl`, `unit.jl` (5761/5761) and `devtests.jl --area=build,dwarf,cpp` green.

**Bullet3** (a copy of the Hub package, `shims/visible_records.cpp` dropped, `records = ["btDefaultMotionState"]` added): 502 constructors of 331 classes planned, which is the report's figure with the shim; `btDefaultMotionState_btDefaultMotionState` wraps; `test_deep.jl` 45/45. The Hub recipe itself is not changed here.

### 2026-11-15: a C wrapper's integer parameter takes an enum (#106)

- GeneratorC and the C arm of the shared varargs path's fixed parameters spell a C integer parameter `Union{Integer, Base.Enum}` (`_C_INTEGER_PARAM` in `Wrapper/Utils.jl`). The body's conversion (`Cint(key)`) is Base's for any `Enum`, so nothing else changes. The enum itself is still not an integer: `KEY_SPACE + 1` stays an error.
- C++ keeps `::Integer`: an overload set can hold `f(int)` beside `f(E)`, whose `::Any` method the union would take the enum from.
- Not changed, and found on the way: a fixed-width parameter (`int32_t`, metadata `julia_type` `Int32`) is typed strictly as `Int32`, so it takes neither an enum nor an `Int` literal.
- Every C wrapper's text changes on its next wrap (the parameter annotation), with no change in what it accepted before.

**Tests:** `test_c_generator_policies.jl` (the emitted signature), `test/c_test/verify.jl` (`identity(OP_MUL)` live, with `OP_MUL isa Integer` false). `runtests.jl`, `unit.jl` (5731/5731) and `devtests.jl --area=c` green. A copy of the Hub's raylib re-wrapped on this branch: `IsKeyPressed(KEY_F)`, `IsKeyDown(KEY_SPACE)`, `IsMouseButtonDown(MOUSE_BUTTON_LEFT)` and `TraceLog(LOG_INFO, …)`'s signature all take the enum.

### 2026-11-15 — The build defines a library's declared-but-undefined inline constructors (#105)

A constructor declared in a class and defined by no translation unit of the library (inline in a header, used nowhere in the library's own code) is now defined by the build: after the first link, a generated unit (`replibuild_ctors.cpp`) includes the record's header and odr-uses each such constructor through placement new, the library is relinked with it and the metadata extracted again. The constructors then wrap like any other (`Class_Class(this, args…)`), `Managed`/factory rules included. The class and parameters are spelled from the demangled DWARF key; a constructor template, a deleted, private, protected or implicit one, a conflicted name, a record with no header, an unspellable name, one `exclude_symbols` drops and a header that does not compile alone are skipped and named in the wrap report; an abstract class is declined by the unit's guard and reported. Hidden definitions are made exportable at link on ELF and PE. Found on the Hub's bullet3 (`btSphereShape`, `btDefaultMotionState`, `btRigidBodyConstructionInfo`), where a hand-written shim stood in. Needs the class's definition in the DWARF (`-fstandalone-debug` or `-fno-use-ctor-homing` under constructor homing). Tests: `test_inline_constructors.jl`, devtests `test_inline_ctors_live.jl`.

### 2026-11-15: the IR sanitizer reads a global's type by bracket balance (#104)

The LTO copy of a C library cut any exported global whose type contains a space (arrays of literal structs, nested arrays, packed structs, quoted C++ names) at the first space, so the module failed to assemble and `<lib>_lto.bc` was never written (Hub wasm3, `GENERATOR-lto-global-type-truncated.md`). The type is now read by bracket depth. A declaration keeps `thread_local` and `addrspace`. A type that can't be delimited keeps its definition, with a warning. The keyword strips for LLVM 19 attributes no longer eat a function named `range`, `captures`, … at its definition and calls. Test: `test_ir_sanitize_globals.jl` (unit), which parses the sanitized module in Julia's own libLLVM.

### A std::string parameter takes a Julia string (2026-11-15) (#103)

A function taking `const std::string&` or `std::string` by value took the object's byte stand-in, which a caller cannot build. Now a Julia string is built into a real `std::string` by the wrapper and ended after the call.

- The build records, beside the string's destructor, the declared constructor that builds from a `const char*` and a length (`_string_constructor`, from the record's own DWARF declarations; libstdc++'s allocator-taking form and libc++'s two-argument form both). A package gains it on a rebuild.
- `StdStrings.string_arg` builds the object in a slot (the constructor found per host at first use, through the library's handle), the wrapper passes its address, and `release!` ends it in a `finally`, so a C++ throw still ends it. A pointer to an existing object passes through unended.
- The position is typed `Union{AbstractString, Ptr{Cvoid}, STLWrappers.CppString}`, in the loop and the overload prediction alike; a `const char*` overload beside it stays its own method. A function taking one goes to Tier 2 even when `noexcept`.
- What cannot be built keeps the stand-in with the reason: old metadata (rebuild), a wide string, a non-`const` reference, no such constructor. A host whose runtime lacks the constructor raises, naming the function.
- Tests: `test_std_strings.jl` (unit), devtests `test_sret_in_caller_buffer.jl`; pugixml rebuilt, `as_wide` takes a `String`.

### A deleting destructor is `<X>_delete_<X>` (2026-11-14) (#102)

D0, D1 and D2 were all `<X>_destroy_<X>`. A class whose only destructor in the library is the deleting one (an implicit virtual destructor at `-O2`: 93 of Bullet's 259, box2d 20, msdfgen 3, tinyxml2 2, fmt 1) bound it under the non-freeing name with an ordinary docstring, and a caller who freed afterwards double-freed.

- `_julia_function_name` spells a D0 as `delete_`, by the symbol alone (`_is_deleting_destructor`); D1 and D2 keep `destroy_`. Every D0 is bound, beside `destroy_` where the class has both.
- A `delete_` docstring says it frees through the class's `operator delete`, that the object must have come from that allocator and must not be freed again, and whether a `destroy_` exists.
- The wrap report names each class whose only destructor is D0.
- A consumer calling the old name on such a class fails to load instead of corrupting the heap. Tests: `test_cpp_finalizers.jl`, devtests `test_cpp_finalizers_live.jl`, `test_function_name_derivation.jl`; bullet3 and box2d rebuilt.

### Every defined library record has an entry (2026-11-14) (#101)

A C++ class that adds methods and no data member (Bullet's `btBoxShape`, `btSphereShape`, `btQuaternion`, `btVector4`: 39 of 603) had no `struct_definitions` entry, so no `STRUCT_SIZES` size, an empty Julia type, a trap for every by-value crossing, and every class deriving from it lost the bases above it.

- The parser gives every defined library record an entry, `members = []` and `base_classes` included (`_memberless_record_entry`: a definition of more than zero bytes, not anonymous, not a lambda's closure). Nothing is flattened in the metadata: GeneratorCpp flattens the non-virtual bases into fields, the SysV classifier reads the bases' leaves, and StructGen pads the thunk body. A non-virtual base is a hard dependency of the struct order.
- An empty class (a stateless functor) keeps the convention's verdict ahead of its one-byte entry: dropped on SysV, a register pad on Win64 and AArch64; `is_ccall_safe` sends it to the thunk. A record with a virtual base is sized and constructible, and not laid out from that base.
- A record with no field anywhere is its bytes at its DWARF size, never an 8-byte placeholder.
- A Hub package gains the entries on a rebuild. Tests: `test_memberless_records.jl` (unit), devtests `test_memberless_live.jl`; bullet3 rebuilt, 24/24.

**CI follow-up (arm64).** The first run's `ubuntu-24.04-arm` runtests failed in `test_memberless_records.jl`: `thunk_crossings` asked the convention for a class on every `:layout` crossing, a `DW_CC_pass_by_reference` record included, and AAPCS64 cannot class a record past a virtual base, so `VB`, which crossed by address while it had no entry, trapped there. A by-reference record is a pointer on every convention and needs no class: the check is skipped for it, parameter and return (second commit), and the test now asserts the three conventions by name.

## v4.5.0 (2026-11-14)

Version 4.4.0 → 4.5.0; Julia compat `1.12` (CI tests 1.12 and 1.13, nothing
tested older). **Every C++ wrapper must be generated again** (the Tier 2
thunk of a pass-by-reference return changed name and convention), and a
rebuild records the `std::string` layouts the new decoder reads. The
sections from #88 to #98 are compiled from the merged pull requests'
`## Changelog` headings (#93 and #96 are one change, merged twice); #74 to #86
wrote theirs into this file directly, before that rule.

### A std::string returned by value is a Julia String (2026-11-14)

A C++ function returning `std::basic_string<char>` by value returned an opaque `NTuple{32, UInt8}`, and the C++ object was never ended. Since #96 the string is built in the caller's buffer, so it can be read where it lives: libstdc++'s short string points into itself, and a copy would point at nothing.

- The build records each by-value `basic_string`'s layout from its own DWARF on its `record_abi` entry (`string_layout`): the members at depth with their offsets, the character type, and the destructor declared in the record. A package gains decoders on a rebuild.
- `StdStrings.string_reader` recognises libstdc++'s and libc++'s layouts and refuses anything else with a reason; no offset or size is hardcoded.
- The wrapper reads the characters into a `String` (`StdStrings.take_string!`), then calls the destructor on the object where it lives. The destructor is found per host at first use: through the library's own handle, which on ELF reaches libstdc++ when the library does not define it, and on Windows the C++ runtime by name. With none, the bytes come back with one warning, never a silent leak.
- A string the wrapper cannot decode keeps its bytes, with the reason beside the call: old metadata (rebuild), `wchar_t`/`char16_t`/`char32_t` strings, an unknown layout.
- Parameters taking a `String` are not built (they need the runtime's constructor); logged in Not Yet Built.
- Tests: `test_std_strings.jl` (unit), devtests `test_sret_in_caller_buffer.jl`; pugixml rebuilt: `as_utf8`, `evaluate_string` and `path` return `String`s.

**CI follow-up.** Every devtests cell (libstdc++ 13 on Ubuntu 24.04, x86-64 and arm64) returned the raw 32 bytes for `std_string_is_a_julia_string`. The probe now reports the wrapper's reason and the recorded layout on a miss (a925d26), which named the gate: the layout was read, but `_M_dataplus` was a leaf at offset 0, with no `_M_p` under it. Reproduced against Ubuntu's extracted libstdc++ 13 headers: at `-std=c++17` that unit emits no `basic_string` constructor, so clang's constructor homing writes `_Alloc_hider` as a declaration-only DIE; libstdc++ 16 (the dev box) emits one and the definition. `string_reader` now takes a leaf named `_M_dataplus`, typed `_Alloc_hider` (bare or scoped), spanning exactly a pointer as the data pointer at the leaf's offset, and refuses any other span with the reason. A declaration-only DIE has no byte_size, so the parser records the member's size as 0 (what 7ede52b's first CI run showed); the span is then the distance to the next leaf, which the DWARF does place. 647c1b2's rule (a definition-less base contributes no bytes when the derived record's members tile its whole size) was a hypothesis the probe disproved as the cause; it stays, tested, because the shape is real. Verified where it can be: `test_std_strings.jl` 50/50 with the homed-leaf cases; the live path on libstdc++ 13 is CI's to show.

### `[wrap.rename]`: a Julia function name chosen by hand (2026-11-14)

- `[wrap.rename]`: a table of `key = "julia_name"`, key the function's mangled symbol or the Julia name the wrapper derives (anchored globs), applied inside the one name derivation so every emitter binds the chosen name and the old name is bound nowhere. A key matching no function, a chosen name colliding with another binding, or two keys naming one function differently are hard errors naming the parties; a non-identifier value is a load error. Preserved across `discover(force=true)`.
- The C++ generator's factory and proxy references pass the function's mangled symbol to the name derivation, so a rename keyed on the symbol reaches them.
- `stl_test` gains a renamed function template as the live case; `test_function_name_derivation.jl` covers the table, its checks and the overload prediction.

### A pass-by-reference return is built in the caller's buffer (2026-11-13)

Every Tier 2 function returning a record C++ passes by reference
(`DW_CC_pass_by_reference`: a class with a non-trivial copy constructor or
destructor, `std::string`, `std::map`, …) got an object that had been moved
bytewise out of a dead stack frame. C++ builds such a return where the hidden
pointer says and never moves it. The thunk passed its own `alloca` as that
pointer and returned the bytes, which MLIR's C-interface wrapper copied into the
caller's buffer; an STL container returned by value took a byte-blob path whose
large return LLVM's backend demoted to a hidden pointer to its own temporary,
with the same result. It held only while the object meant the same bytes at any
address. Found while decoding a returned `std::string`: libstdc++'s short-string
pointer came back aimed at the thunk's frame, and the destructor then freed a
stack address.

- **The thunk** (`FunctionGen.returns_in_caller_buffer`, the one predicate the
  thunk and every call site ask): for such a return it is
  `thunk_symbol(m, true)`, `<m>_thunk_inplace`, returns void, and takes the
  caller's buffer in argument slot 0, like any pointer argument (the other
  arguments start at slot 1). It forwards that pointer as the callee's hidden
  return pointer, still stated as `sret` under AAPCS64 (x8), and never allocas
  or reads the return.
- **The call site** (GeneratorCpp): `_rb_ret = JITManager.return_slot(T)` (a
  `Ref` for an isbits `T`, a zeroed object for a mutable one), the void
  `invoke`/`invoke_aot_ptr` with `slot_address(_rb_ret)` first under
  `GC.@preserve`, then `return slot_value(_rb_ret)`. The Julia return type is
  what it was. An AOT slot's table entry is the thunk it resolves, and the
  manifest scan reads both spellings, so the manifest is unchanged.
- **A stale wrapper fails loudly.** One generated before this calls
  `<m>_thunk`, which no longer exists for such a function; the JIT lookup and
  the AOT slot resolution say the wrapper predates the change and to re-wrap,
  instead of passing arguments where the buffer goes. **Every C++ Hub wrapper
  with a by-reference return needs a re-wrap** (no rebuild): pugixml 9 call
  sites, fmt 8, measured; the re-wrap changes those call sites and nothing else.
- Tests: `test_by_value_crossing.jl` (the thunk's new shape, every host
  convention), `test_introspection.jl` (AOT slot symbols, the manifest scan),
  devtests 8c' `test_sret_in_caller_buffer.jl`: a class that stores `this`,
  and a short `std::string`, are built in the caller's buffer (C++'s own
  checks agree), the wrapper's call site works, the old name gets the re-wrap
  message. With the predicate neutered by its exact signature, `self` comes
  back a stack address and the string's data lies outside the buffer.

### `[types] templates` entries match the compiler's spelling; an empty table warns (2026-11-13)

- `[types] templates`: an entry is matched to the compiler's spelling of the container through a per-entry `replibuild_force::tag<T, N>` instantiation, so a typedef in the recipe (`std::vector<Clipper2Lib::Point64>`) yields the table of `std::vector<Clipper2Lib::Point<long>>` and a factory named after the entry as written. Before, clipper2's two listed vectors gave empty tables and no factory, silently.
- An entry that yields no table is a warning naming the reason; a vector factory whose element type has no Julia layout in the wrapper is a warning and no factory, never `CppVector{Any}`.
- `_normalize_stl_type` normalises nested template arguments at depth 0; the greedy regex mis-read `std::vector<std::vector<…>>`.
- The templates TU's `replibuild_force::` helpers are filtered out of the wrappable surface (clipper2's wrapper carried five, fmt's two, as Tier 2 functions). `verify_wrap_surface` R1 accepts a templates-only package whose surface is its STL method table.
- New unit test `test_stl_table_matching.jl`; `stl_test` fixture gains a `std::vector` of a library record behind a typedef, created and read through its factory in a child.

### A thunk's runtime-library callee binds through the library's own handle (2026-11-13)

The ledger said STL members living in the C++ runtime library were unbound because the JIT searched only the wrapped library. Measured: a `[types] templates` entry instantiates every member in the library (stl_test: 205 `basic_string` members defined, 0 undefined), and a member a library calls in libstdc++ without instantiating resolves through the library's own handle on glibc (382 of 382 undefined `std::` symbols across the Hub's C++ libraries, once nm's `@GLIBCXX_…` version suffix is cut; with it on, none).

- `extract_stl_method_symbols` admits an undefined member of a listed container when a build-time pre-flight through the library's handle (`RTLD_NOW | RTLD_LOCAL`, `dlsym`, `dlclose`) resolves it, marked `runtime_library`; nm's two listings are read with `-p` and paired by position, the version suffix cut (`_nm_symbol_lines`).
- `initialize_global_jit` pre-flights every callee its thunk module names through the library's own handle (`_preflight_callees`): the library's own are ORC's, a foreign one the handle resolves is registered on that engine at that address (`register_symbol`), never through `RTLD_DEFAULT`, and one the handle cannot resolve is dropped from the module with a warning, so ORC never blocks on it. `_check_module_declarations` names any declaration nothing pre-flighted.
- AOT thunks need nothing: the thunks library binds such a callee at `dlopen` from the global scope (Julia's bundled libstdc++ first; ABI-compatible for `basic_string`).
- On the Hub this binds nothing new today (every listed container is instantiated; clipper2's and fmt's listed containers give empty tables), so the live test proves determinism and no regression. What stays unbound: Windows/libc++ (a DLL handle sees only its exports) and containers a library uses but does not list.
- Tests: `test_jit_runtime_symbols.jl` (unit), `test_jit_runtime_symbols_live.jl` (dev, after `fixture:stl_test`).

### A derived class's aliased destructor keeps its own symbol (2026-11-13)

tinyxml2's metadata carried `_ZN8tinyxml27XMLNodeD2Ev` four times: once as
`XMLNode::~XMLNode()`, and once each as `XMLComment::~XMLComment()`,
`XMLUnknown::~XMLUnknown()` and `XMLDeclaration::~XMLDeclaration()`, with the
derived class as `class` and `this::XMLNode*`, while the derived classes' own
D1/D2 symbols were in no entry. `XMLComment_destroy_XMLComment` called
`XMLNode`'s base destructor under a `Ptr{XMLNode}` receiver
(`cpp_thunk_coverage.jl` found the three as unexplained drops).

- The cause was `extract_symbols_from_binary`, not DWARF: it paired `nm`'s
  mangled and demangled listings by ADDRESS, and clang emits constructors and
  destructors as aliases (`-mconstructor-aliases`: D1 is D2's alias always,
  and at `-O1` and above a derived class's trivial destructor is an alias of
  its base's), so eight names sat at one address and every one of them took
  the mangled name nm listed last there. The two listings are now taken with
  `-p` (the symbol table's own order, which nm's default sort does not give:
  with `-C` it collates the demangled names) and paired line by line
  (`_pair_nm_outputs`), so each symbol keeps its own two names; the address
  map stays as the fallback, with a warning, for an `nm` whose listings do not
  line up, where a `__rb_` alias still never displaces the real name. The
  pairs are then put in the order of nm's sorted demangled listing
  (`_order_like_listing`), the order the metadata and so every wrapper has
  always had (a locale collation nothing in Julia reproduces), with D1 before
  D2 and C1 before C2 among aliases of one name, so the dedup keeps the
  variant it kept before and a package without the shape re-wraps
  byte-identical apart from the alias variants its manifest gains. The class
  then comes from each symbol's own demangled prefix, as the rule says, and a
  derived destructor's thunk calls the derived symbol (the same code, by its
  own name).
- The STL method table (`_stl_methods_from_nm`) keeps its address map: it
  dedups constructor and destructor variants per method on purpose, and its
  synthetic tests pair by address.
- Tests: `test_symbol_hygiene.jl` pairs the tinyxml2 listing shape (eight
  names at one address, a data symbol and a spaced demangled name between
  them) and checks the fallback; `test_cpp_finalizers.jl` runs the generator
  on metadata derived from such listings and checks each class's destroy
  function names its own symbol and the owner frees through the derived D0;
  `test_cpp_finalizers_live.jl` builds the fixture at `-O2` with a `Twig :
  Leaf` whose destructor adds nothing, checks the two D2s share an address in
  the library, that the metadata gives `Twig` its own D0/D1/D2 and `Leaf`'s
  symbols stay `Leaf`'s, and that collected `ManagedTwig`s run `Leaf`'s
  destructor body and `Leaf`'s `operator delete` once each.
- tinyxml2, metadata re-extracted from its cached IR and re-wrapped (nothing
  recompiled): the three destroy functions now call their own classes'
  symbols; see the PR for the diff.

### Tier 2 overloads dispatch on a pointer's target and on an enum (2026-11-13)

A Tier 2 pointer parameter is `::Any`, so a `Managed` object, a `Ref`, a
`String` pass through `Base.unsafe_convert`, and an emitted enum relaxed the
same way (its name was not in the bound set). So `GetID(const char*)` and
`GetID(const void*)`, `append_child(xml_node_type)` and `(const char*)`,
`load_file(const char*)` and `(const wchar_t*)` were one Julia signature
each, and `_dedup_method_chunks` kept whichever came last: 52 of the 89
dropped C++ functions `test/tools/cpp_thunk_coverage.jl` counted on the Hub.

- `_integer_width_overloads`, which already kept the C width on the integer
  positions an overload set disagrees on, now marks pointer and enum
  positions the same way, and both it and the function loop spell a strict
  position through `_strict_param_spelling`: a `char*` of either sign as
  `Union{AbstractString, Cstring, Ptr{UInt8}, Ptr{Int8}, AbstractVector{UInt8}}`,
  a record's pointer as `Union{Ptr{T}, Ref{T}, AbstractVector{T}}` with the
  owning types that `unsafe_convert` to it (`Managed<T>`, a factory struct), an
  enum as itself (never `Union{E, Integer}`, which would take an integer
  overload's arguments), `void*` and a target nothing emits as the `Any` they
  were. A position the set agrees on is as ergonomic as before, so a wrapper
  with no such overload set is byte-identical. A receiver is never strict:
  tinyxml2's metadata carries `~XMLComment` entries whose `this` points at
  `XMLNode` (one of them `XMLNode`'s D2 symbol), and typing them would have
  taken the `::Any` receiver every caller passes a `Ptr{Cvoid}` to.
- A `T&&` overload beside its `const T&`/`T&` twin is not emitted at all
  (`_rvalue_shadowed`). Julia has no rvalue, both were one signature, and
  the kept one was whichever came last: msdfgen's `Shape::addContour`,
  pugixml's `xpath_node_set(xpath_node_set&&)` moved where a caller copied.
  A `T&&` overload with no twin is emitted as before.
- `thunk_manifest.json` is written from the set the FINAL text calls
  (`_thunks_named_in_text`: the JIT string, the AOT slot through the
  `_THUNK_SLOTS` table, the AOT virtual `thunk_<m>`), after the dedup, so a
  dropped chunk leaves no thunk; across the Hub the manifests listed 87 that
  no call site named and the JIT compiled for nothing. The AOT stage takes
  the same set.
- `cpp_thunk_coverage.jl` sets the drops the generator means aside as
  "expected" with their reason (destructor variants, `const`/non-`const`
  pairs, an rvalue overload beside its twin, two C spellings of one integer
  width), reports them apart, and measures over the callable surface; a
  C++ function whose Julia name another function spells to (pugixml's
  `operator<` and `operator>` are both `operator_`) is named as such.
- Measured on the Hub, before and after re-wrapping pugixml and tinyxml2
  alone (nothing rebuilt): `cpp coverage: 4703/4738 (99.26%), traps 6,
  dropped 29, expected 60` → `4711/4738 (99.43%), traps 6, dropped 21,
  expected 60`. The two wrappers changed in exactly the recovered overloads
  (pugixml: `load_file`/`save_file` with `const wchar_t*`, the four
  `*_child(xml_node_type)`; tinyxml2: `LoadFile`/`SaveFile` with `const
  char*`) and their manifests shrank by 23 and 24 thunks. The 11 remaining
  overload drops are imgui's and msdfgen's, which recover on their next wrap.
  (`test_tier2_typed_dispatch.jl`.)

### A toolchain record is laid out from its bases (2026-11-13)

An exported C++ function that returned or took `std::tuple`, `std::optional`
or `std::complex` by value was an ABI trap stub on every host. The 2026-10-29
promotion keeps the layout of a toolchain record the library reaches by value,
but these had none to keep: libstdc++'s `tuple<int, double>` and
`optional<double>` have no member of their own (every byte comes through
bases: `_Tuple_impl` over `_Head_base`, `_Optional_base` over a memberless
`_Optional_payload` over `_Optional_payload_base`), and the parser gives a
record with no members no entry. `complex<double>` had an entry, but its member
is a `complex` scalar, which promotion did not count as laid out.

- **An entry from bases.** `parse_dwarf_dump` now records a toolchain record
  with no member of its own when it has a non-virtual base. A library record
  keeps the old rule (no member, no entry): its Julia type would have no fields.
- **A layout from bases.** `_promote_toolchain_records!` promotes such a record
  through `_laid_out_from_bases`: every member of every non-empty, non-virtual
  base, at depth, at the base's offset plus its own (a bitfield's
  `data_bit_offset` with it), in place of the base, which leaves
  `base_classes`. `tuple<int, double>` is `_M_head_impl::double` at 0 and
  `_M_head_impl_1::int` at 8 (libstdc++ stores elements in reverse; a shared
  name is numbered). The intermediate bases are flattened, never promoted. A
  base that cannot be looked up stays a base; one deeper down leaves the record
  unflattened rather than missing bytes. Everything downstream (StructGen, the
  SysV classifier, both generators) already reads members at offsets, so
  nothing else changed.
- **A union's empty member.** `optional`'s `_Storage<T>` union holds the value
  beside an empty `_Empty_byte` (no entry). A union now drops a member whose
  type is a 1-byte empty record (the rule the empty-base marking uses): it
  overlaps the others and holds no bytes they do not.
- **complex.** The parser already named the width from the base type's
  `byte_size` (`complex float` at 8, `complex double` at 16, `complex long
  double` at 32, `_complex_base_name`); promotion now counts those as laid
  out. `std::complex<long double>` is callable on both conventions: 32 bytes
  whose first eightbyte is X87, so x86-64 SysV returns it through `sret`; on
  AArch64 `long double` is an IEEE quad, and the record is an HFA of two, in
  v0 and v1 (`test_aapcs64_record_abi.jl`, and `test_aapcs64_abi_spec.jl`
  against clang's aarch64 lowering). The live probe reads the value back
  through C++ in the host's own `long double`: an x87 decoder in the first
  version read a quad's zero low fraction bytes as the mantissa and failed on
  the arm64 CI cell with `(0.0, 0.0)`.
- Tests: `test_toolchain_records.jl` (CI) gains libstdc++-shaped tuple,
  optional, complex and bitfield-in-a-base tables, and the deeper-base
  fallback; it fails with `_laid_out_from_bases` neutered by its exact
  signature, with the complex acceptance removed, and with the union's
  empty-member drop removed. devtests 8g `test_toolchain_byvalue_live.jl`:
  `tup`, `maybe`, `cplx` were asserted traps; they and new `maybe_int`,
  `cplxf`, `cplxl` (read back by `cplxl_re`/`cplxl_im`) and by-value parameters (`tup_sum`, `maybe_or`,
  `maybe_int_or`, `cplx_norm`, `cplxf_norm`) are called through Tier 2 with
  the values C++ computes.

### C++ coverage, measured: 98.0% (2026-11-13)

C sat at a measured 99.97% because `test/tools/c_ccall_coverage.jl` counts
real `ccall` targets in the parsed wrappers and names every miss by cause;
C++ coverage was a feeling. `test/tools/cpp_thunk_coverage.jl` is its twin,
hand-run and unwired, reading the Hub's wrappers, metadata, thunk manifests
and graph manifests as they are:

- The surface is one function per mangled symbol (DWARF lists a definition
  once per compilation unit) net of `[wrap] exclude_symbols` matched as wrap
  matches them, functions the metadata marks not exported, and, in a graph,
  functions an earlier library's wrapper binds (`type_manifest.json`
  `bound_symbols`). Graph packages give one row per C++ library; their C
  libraries are the C tool's and are skipped with a note.
- Bound is what the PARSED code does: a `ccall`/`@ccall` target (Tier 3) or
  an invoked thunk (Tier 2: `JITManager.invoke("_mlir_ciface_<m>_thunk")`,
  an AOT slot resolved through the emitted `_THUNK_SLOTS` table, an AOT
  virtual `ccall((:thunk_<m>, THUNKS_LIBRARY_PATH))`). A thunk the manifest
  lists and nothing invokes is not bound.
- Every miss is attributed: a trap stub by the reason its message carries
  (no layout, SysV refusal with the classifier's reason, conflicted name,
  unresolved return, `long double`, FFI trap), with the records that block
  functions counted; a drop by what the generator did (a destructor variant,
  a `const`/non-`const` pair or an overload set collapsing to one `::Any`
  signature in `_dedup_method_chunks`, undeclared varargs, a manifest thunk
  whose chunk the dedup dropped, or nothing emitted). Types are counted as
  emitted: fields, byte blob, byte record, opaque, imported, owner.
- On the 4.4.0 wrappers, 12 C++ libraries (11 packages and hello_world's two
  graph libraries): 4703 of 4798 bound (98.02%; 1293 by ccall, 3410 by
  thunk), 6 traps, 89 drops. By count: 37 overloads collapsed to one `::Any`
  signature with another overload bound, 28 destructor variants (one Julia
  method per class, by construction), 15 `const`/non-`const` pairs, 7 other
  dispatch collisions (pugixml's `operator>`/`operator>=`, two tinyxml2
  destructors), 3 by-value records with no layout (fmt's `allocator<char>`,
  clipper2's `std::function`), 3 `long double` by value (fmt), 2 undeclared
  varargs (imgui). Also found: the thunk manifest is written from the
  pre-dedup set, so it lists 87 thunks across the Hub that no call site
  invokes and the JIT compiles for nothing.
- Vacuous green is refused: at least one library measured, nonzero surface.

### An imported enum brings its values (2026-11-11)

The first report from the Hub's build-and-report loop (`hello_world`,
`GENERATOR-imported-enum-values.md`): in graph mode an importer got an enum's
type (`World.Mood === Hello.Mood`) and none of its enumerators, so a caller had
to know which library owned each enum and spell its values through the owner.
The import pre-pass aliased the type alone and the enumerator loop skipped an
imported enum entirely. Now the owner's type manifest records each enum's
enumerators as bound (`[base, bound, value]`, the collision prefix included:
`_enumerator_facts` off the pending enums and what `_render_enum_chunks` bound),
`_type_imports_chunk` emits one alias per enumerator to the owner's bound name,
applying the owner's collision rule against the importer's own top-level names
(an importer that binds `RED()` gets `Color_RED`), and the export list carries
them. `World.Happy === Hello.Happy`. The live fixture then showed a second
gap: a library whose DWARF lacks an enum it uses only through a header got that
enum from the Clang.jl header walk, a second type beside the owner's. Header
enums are now import candidates too (`__enum__<name>` keys off
`header_enums`), the pre-pass runs after the header merge, and an imported
header enum is removed from `header_enums` so nothing emits it twice.
(`test_cross_library_types.jl`: both collision directions; devtests
`test_cross_library_types_live.jl`: a C and a C++ owner's values through the
importer, and a header-only use that imports instead of re-emitting.)

### Three test suites, one list, a runner that runs what a diff touches (2026-11-11)

devtests was one 18-minute process that printed every build's progress and
every file's summary in one stream, and runtests carried eighty toolchain-free
files beside the registration basics. Agents lost iterations to it. The tree is
now three suites over one list, `test/suites.jl`:

- **pkg** (`runtests.jl`, what `Pkg.test()` runs): the package loads, VERSION
  has one source, the config surface, the environment doctor, and the
  structural guards (every `test_*.jl` listed in exactly one suite or in
  `EXPERIMENTAL`, no include-time exit, every import declared). Seconds.
- **unit** (`unit.jl`): the toolchain-free regression tests, in one process, as
  runtests ran them.
- **dev** (`devtests.jl`): everything that compiles, links or JITs
  (`test/run.jl`). The seven discover-driven fixtures are jobs of their own
  (`fixture:<name>`, `test/support/fixture.jl`), and the two inline testsets
  devtests had (the pipeline on stress_test, ingest on c_test) are files
  (`test_pipeline_live.jl`, `test_ingest_live.jl`).

`run.jl` selects by the list and runs the selection in one process, each job a
nested testset, so a failing file no longer ends the run. `--changed[=ref]`
maps the diff to areas (`areas_of_path`: build, dwarf, c, cpp, dialect, graph)
and runs the files that cover them, plus changed test files and the jobs
locking a changed fixture; `--area=`, `--files=`, `--list`. `--processes` runs
a child per job in parallel with a log each (`test/.logs/`), honouring `after`
(a job runs after the jobs it names, skipped when one failed) and `locks` (two
jobs on one fixture directory never run at once). Measured: a child compiles
the build paths again before its first build, so children are not faster (48
of them four at a time, 597s against 614s in one process; a 16-job selection
2m30s either way). The win is selection: the dialect area is 16 of 48 jobs,
the C area 11. CI runs `unit.jl` beside `runtests.jl`; devtests is unchanged
there. `REPLIBUILD_SKIP_TESTS` still names fixtures to skip.

### Graph mode builds libwebp: object sources, versioned sonames, file-local types (2026-11-11)

The first upstream graph taken from a pinned dependency, the Hub's libwebp
(sharpyuv ← webp ← libwebpmux / webpdemux), stopped three times, each on a
shape common to CMake projects and reproduced first on a library-free fixture.

- **An OBJECT library's objects listed as a consumer's sources were asked of
  the generator step.** `add_library(webp $<TARGET_OBJECTS:webpdecode> …)`
  makes the File API list each object file as a generated source of `webp`;
  `GraphGenerators.requested_sources` requested all 112, and planning refused
  with `GeneratorNeedsCompile` naming `webpdecode`, before anything ran. A
  compile writes those files, not a generator, and `GraphBuild._reach` already
  folds the object target by matching the same listing. `requested_sources` now
  skips every `:object` target's artifacts (normalised, so CMake's `/./`
  spelling of the artifact matches the consumer's). Objects consumed through
  `target_link_libraries` were never listed this way and are unchanged.
- **A VERSIONed shared dependency was linked by a file only CMake writes.**
  With `VERSION`/`SOVERSION`, the File API's artifact (and `nameOnDisk`) is the
  name link `libsharpyuv.so`, while a dependent's link line names the real file
  `libsharpyuv.so.0.1.2`; the "not another target's artifact" filter compared
  exact paths, kept it, and `webp`'s link failed (`no such file`).
  `CMakeGraph._link_libraries` now also drops an argument that is an
  artifact's versioned real name (`<artifact>.N[.N…]` on ELF,
  `<stem>.N[.N…].dylib` on Mach-O). A system library's versioned file
  (`/usr/lib/libz.so.1`) is not a target's artifact and stays.
- **Two `.c`-file structs that share a name were one type with two layouts.**
  webp's decoder and its demuxer each define `typedef struct {…} MemBuffer;` in
  a `.c` file. C has one tag scope, so #80's identity check saw one scope and
  two layouts and refused the wrap as an ODR violation. A type declared only in
  translation units' own source files, never a header (`TypeImports._tu_local`,
  by extension, so path spelling does not matter: these `decl_files` keep `./`
  segments), is local to its file: it stays each library's own, reported. Header
  types keep the ODR error unchanged.
- **Tests.** `test_graph_generators.jl` (runtests): object artifacts listed as a
  consumer's sources are not requested, the same path with no object target is.
  `test_graph_generators_live.jl` (devtests): `graph_generators_test/` gains
  `gg_parts` (OBJECT) consumed by `gg_whole` as `$<TARGET_OBJECTS>` and a
  VERSIONed `gg_ver` it links; from cmake's own reply, the generator step
  requests and compiles nothing, and no `gg_ver` file is a link library.
  `test_cmake_graph.jl` (runtests): versioned ELF and Mach-O names are dropped,
  a system library's and a prefix-sharing name are kept.
  `test_cross_library_types.jl` (runtests): two `.c`-declared layouts are two
  types (one side local is enough), header-declared ones still error. Each new
  check fails with its fix neutered. The Hub's libwebp `test_deep.jl` passes
  48/48, including an animation encoded by libwebpmux and decoded by webpdemux.

### A graph's CMake project can be a pinned dependency (2026-11-10)

`GraphMode.configure` required `[graph] source` to be a directory of the
project holding `CMakeLists.txt`, so a graph of an upstream project (ROOT) had
to be checked out by hand beside the TOML, unpinned, while a single-library
project has taken its sources from a pinned `[dependencies]` entry for a year.

- `[graph] dependency = "<name>"` names a `[dependencies.<name>]` entry whose
  checkout is the CMake project. The entry keeps every key it has as a
  single library's dependency (`url`, `tag`, `commit`, `submodules`,
  `sha256`, `subdir`, `path`); `source` becomes a directory inside the
  checkout, relative (`"."` by default). A `system` entry, an absent entry, an
  absolute `source` or one leaving the checkout are load errors naming the
  key and the entry. The spelling: one key says *which* entry, and `source`
  keeps its one meaning (the CMake directory) under a different root, so the
  `[dependencies]` table stays the one place a source is pinned and fetched.
- `build` already ran `resolve_dependencies` before graph mode, so the clone,
  the pin check and the submodule fetch are the single-library path, untouched;
  `DependencyResolver.checkout_root` says where that path puts a dependency's
  tree, fetched or not, and `GraphMode.source_dir` joins `source` to it. It
  is the one place the graph's source is read: `configure`, `check_targets`,
  the manifest (which now records `dependency` and the checkout as `source`),
  `input_files`, `describe` (a `from:` line with the pin) and `clean`'s
  self-protection all ask it. `configure` refuses a checkout the resolver did
  not fetch, or one with no `CMakeLists.txt` under `source`, naming the key,
  the entry and its pin, before cmake runs.
- `hash_config` feeds `GraphMode.source_identity` (the entry's name, type, pin
  and location with `source`) before the checkout's files, which
  `input_files` already walked relative to the source directory: a moved pin
  is another hash before the clone follows it, an unchanged one hashes the
  same wherever the deps cache sits, and a `clean(toml; deps = false)` keeps
  the clone and the hash.
- `Discovery.PRESERVED_TOML_KEYS` already kept `[graph]` whole and every
  `[dependencies]` entry, so `discover(force = true)` keeps the key.
- Tests: `test_graph_mode.jl` (parsing, every refusal, `source_dir` for the
  three types, `input_files` and `hash_config` over a fake checkout, manifest,
  `describe`, `save_config` round trip, preservation); `test_graph_mode_live.jl`
  serves `test/graph_mode_test/` from a bare repository in a temp dir over
  `file://`, pinned by tag and commit as the Hub pins, and builds, wraps,
  probes and registers it as the local case does, then checks `clean(deps =
  false)` keeps the clone and the next build reuses it, a second upstream
  tag with a moved pin re-checks out and re-vendors through `use`, a pin the
  tag does not meet is a refusal that leaves the clone as it was, and `clean`
  removes the clone.

### A float member makes no eightbyte SSE: the last 31 Hub C stubs are calls (2026-11-10)

GeneratorC refused a by-value byte blob with a float member inside the SysV
register window, since the `NTuple{N,UInt8}` stand-in claims INTEGER for every
eightbyte and a float record goes in XMM registers. The refusal read the
presence of a float, not the record's class. Under SysV an eightbyte's class is
the merge of every member in it and INTEGER wins, so a union of an integer and a
double, or a float beside a bitfield, is INTEGER and the blob travels exactly as
C does. mpack's `mpack_tag_t` (an enum and a union of integers, a float and a
double, 16 bytes) is INTEGER, INTEGER, and its 31 functions were the whole of
the Hub's remaining C misses.

- `_c_register_class_misstated` takes `sysv_classes`, the record's eightbyte
  classes from its DWARF facts through the Tier 2 classifier
  (`sysv_record_abi`, memoised as `_rec_sysv_classes`), and admits the record
  when every eightbyte is INTEGER. An SSE eightbyte (`AB16`: two floats in
  one), a low eightbyte of padding C passes nowhere, or facts the classifier
  cannot read keep the refusal. Blobs and structs of fields over a byte region
  (`abi_class_risk`) both: a region's bytes claim INTEGER too, and when C's
  merge of the same members is INTEGER so is the stand-in's.
- Measured with `test/tools/c_ccall_coverage.jl` after re-wrapping mpack in
  place: 7790 of 7792 net of recipe exclusions, 99.97%; 100% with the two
  sibling-reached names (zlib's `gzgetc`, mpack's `mpack_expect_cstr_match`)
  counted. mpack's `test_deep.jl` passes on the re-wrapped wrapper.
- Live on SysV with poisoned registers (`test_c_sret_abi.jl`): `BF12` (a
  float, a bitfield, an int), refused since the C1 work, now returns in
  RAX:RDX, and the new `TG16` (mpack_tag_t's shape) crosses both ways.
  `AB16` stays refused. (`test_c_sret_classification.jl`,
  `test_c_generator_policies.jl`: the synthetic `FloatBits`, `BF8`, `BF12`,
  `Tag16` and `Tag16_v` are calls on SysV; the predicate's class table.)

### C ccall coverage, re-measured: 99.6% (2026-11-10)

The last measurement was from 2026-08-29 (98.6%, 5368/5444, 17 packages), taken
by hand. `test/tools/c_ccall_coverage.jl` now takes it: for each Hub C package,
the functions its shipped `.so` exports (`nm -D`, less `__rb_*`) against the
`ccall`/`@ccall` targets in the wrapper's parsed code, with the recipe's
`exclude_symbols` applied as wrap applies it and each miss labelled.

On the 4.4.0 wrappers on disk, 26 C packages:

- 7759 of 7792 exported functions are called, 99.58%, past the 99% target; on
  August's 17 packages, 5419/5452 = 99.39%. Raw, before glfw's 235 excluded
  `_glfw*` internals, 7759/8027.
- The 43 varargs misses are gone: each is now a `[wrap.varargs]` `@ccall`.
- Left: mpack's 31 functions that take or return `mpack_tag_t` by value, ABI
  trap stubs on SysV, and two names reached through a sibling export (zlib's
  `gzgetc` calls `gzgetc_`, mpack's `mpack_expect_cstr_match` its macro shim),
  which are callable and only miss by symbol.

### A git dependency shows its progress at a terminal (2026-11-10)

`_clone_dep` ran `git clone --quiet`, so a large dependency (raylib, a Boost
superproject) sat at "cloning <url>..." for minutes with no sign of life.

- When stderr is a terminal, the clone, the pin re-checkout's `fetch` and the
  submodule fetch run with `--progress`, and git's own progress drives one
  ProgressMeter bar per local phase (receiving objects, resolving deltas,
  updating files) under the "cloning" line (`_run_git`, `_git_progress`).
  ProgressMeter was already a dependency.
- `--quiet --progress` keeps only the server's progress, so the progress path
  drops `--quiet`; the chatter that brings back (the server's phases and
  totals, "Cloning into…", a submodule's "registered for path…" and its stdout)
  is dropped, and every other line git writes (`fatal:`, `error:`,
  `warning:`) is passed through. A failure still raises
  `ProcessFailedException`, so the callers' pin and cleanup logic is unchanged,
  and a bar git abandons stays where it stopped, never drawn at 100%.
- Every record is drawn (`force`): git paces them itself, and ProgressMeter's
  pacing, made for tight loops, drew nothing for a phase of a few records.
- Off a terminal (a redirected log, CI, a background Hub build) every command
  runs `--quiet`, exactly as before.
- Test: `test_git_progress.jl` (runtests): a captured transcript, a live
  file:// clone with progress forced on, a failing clone, and the quiet path.
  It fails with the chatter filter or the forced draws taken out.

### One Julia type per C++ type across the libraries of a graph (2026-11-10)

Graph mode wrapped each library of a CMake project on its own, so library B got
a second Julia type for each of library A's types its DWARF held, often an
empty one, and passing A's object into B's function was a `MethodError`.
Option 1 of `docs/updates/CROSS_LIBRARY_TYPES.md` is built: B's wrapper
imports the types an earlier library of the graph emitted as its own and
defines none of them (`Wrapper/TypeImports.jl`).

- **Ownership comes from the graph plus what each wrapper emitted.** Every wrap
  writes `type_manifest.json` beside its library, derived from the final text:
  each type it defined, with its Julia name, kind (struct, blob, mutable,
  factory struct, enum, placeholder), size, scopes, layout signature, the size
  and alignment it measures as when it is a field, whether it carries a
  register-class risk, its `Managed` type, its strongly defined members, and
  the mangled symbols the wrapper binds. `GraphMode.wrap_graph_project` wraps
  in topological order and hands each library the manifests of the ones before
  it. The first earlier library whose manifest emitted a key as its own owns
  it, when the identity check passes: the `scopes` meet (new metadata keys
  `scopes` and `decl_files` on every record and enum entry, collected beside
  the definitions so `_canonical_definition` is unchanged; unknown on either
  side keeps the type own, reported), equal layout signatures where both have
  one (unequal is a wrap error naming both libraries), and no member of the
  type defined strongly in both (an error; not checked on PE). A name reached
  only by declaration (a class another library homes) imports on the bare
  name. Two earlier libraries that both emitted a type are siblings: the
  first is taken and the rest reported.
- **The importer's text.** The pre-pass in `wrap_introspective` marks each
  imported entry with the owner's body, so every layout reader sees the owner's
  definition; both generators ask one predicate, `_emits_type`, in every
  per-type loop (forward declarations, structs, enums, `Managed` types,
  factory structs, upcasts, the layout table). An imported type is one line,
  `const X = Base.parentmodule(@__MODULE__).Owner.X` (`..Owner.X` is import
  syntax, not an expression), in a section before the enums, with
  `IMPORTED_FROM` (each owner's manifest and digest) and a `_check_type_imports`
  `__init__` calls to warn when an owner was re-wrapped alone. A derived record
  flattens an imported base's fields; a record embedding an imported one proves
  its layout from the manifest's field facts; `Managed<X>`, factory structs and
  `<f>_safe` belong to the owner; the D0 factory-struct rule is graph-wide
  (`graph_subclassed`); a function an earlier wrapper binds is not wrapped
  again. A class an earlier library could only forward-declare (its owner
  wrapped later) keeps that placeholder, and the owner adds the
  `Base.unsafe_convert` from its owning types to the placeholder's pointer.
  `_assert_no_imported_redefinition` refuses a wrapper whose text defines an
  imported name.
- **The thunk side.** An importing wrap writes `type_imports.json`: the
  owners' definitions, `record_abi` facts and constructor/destructor rows.
  `JLCSIRGenerator.apply_type_imports!` merges it into the metadata the JIT
  and the AOT builder hand to `generate_jlcs_ir`, so a by-value crossing of
  an imported record has a layout where it trapped `:opaque`, and RAII finds
  the owner's symbols; those rows get no thunk.
- **Inert outside graph mode.** A single-library wrap has no earlier
  manifests, so every type is own and the wrapper is byte-identical (checked
  on the C and C++ fixtures); it writes a manifest nothing reads.
- Not built, logged: hoisting sibling-only types, cross-project imports between
  Hub packages, virtual delete, and a class with no members of its own, which
  has no metadata entry and so cannot say what it derives from.
  (`test_cross_library_types.jl`; devtests `test_cross_library_types_live.jl`
  on `test/xlib_test/`, a C owner, a C++ owner and a C++ importer.)
### A C++ record over-aligned through a member goes to Tier 2 (2026-11-10)

`struct MA32 { alignas(32) double a; double b, c, d; };` is 32-aligned, but
clang writes that only as DW_AT_alignment on the member `a`: MA32's own DIE
names no alignment, and `struct NestMA { MA32 m; }` names none anywhere in its
own DWARF. Both layouts are natural (every member where natural alignment puts
it, the size a multiple), so `_is_struct_unsafe`, which read only the record's
own `alignment`, let an `extern "C"` or `noexcept` function taking or returning
either reach GeneratorCpp's plain ccall. On SysV such a record by value is
MEMORY class and sits on the stack at 32; behind a 24-byte stack argument the
ccall put it at 24, and the callee summed the wrong bytes (`ma32_sum` gave
651.5 where C gives 6355.5). A return went through a buffer aligned for the
Julia stand-in, where the callee may store with aligned vector moves.

- `_is_struct_unsafe` now asks `_c_record_align`, the derivation GeneratorC's
  hidden return buffer already used: the record's own alignment, every member's
  `alignas`, every member type's (scalars, arrays, nested records at any
  depth). Above 8, the function goes to Tier 2, whose SysV classification
  already read member alignment: both records cross a thunk correctly in both
  directions.
- `_c_record_align` skips a member with no byte offset and no bits, a C++
  static data member or `__clang_vtable`, which takes no storage. Counted, a
  static of a type nothing could measure made a 32-byte record 32-aligned. A
  bitfield, which has no byte offset either, still counts; C has no other
  offset-less member, so no C answer moves.
- Records whose scalar members are aligned above 8 also go to Tier 2 now:
  `long double`, whose return is refused there instead of crossing as bytes,
  `__int128`, and SIMD vectors, which already went. So does a record whose
  array member is `aligned(16)` (`test_simd_vectors.jl`'s RAl, 16 bytes),
  which the vector gate had pinned to ccall as "not a vector": it is not one,
  and that is now asserted on its own.
- Tests: `test_record_natural_layout.jl` (synthetic MA32, NestMA, a
  32-byte record with an unmeasurable static, and a bitfield's alignment);
  devtests `test_cpp_record_routing.jl` adds MA32, NestMA, an `__int128`
  record and an 8-aligned MEMORY control to its fixture, with tiers and live
  calls both ways. Both fail with either half of the fix reverted. `abi_fuzz` cannot reach the
  change: its C++ mode routes every function to Tier 2 by exception and its C
  mode has no static members.
- Still open: an alignment only a typedef carries is not in DWARF.

### The slice cache keeps one module per libLLVM major (2026-11-10)

`.replibuild_cache/slices/` gained a directory per promoted module and never
lost one: every relink that changed the module, every `SLICER_VERSION` bump,
and every key written before the libLLVM major joined it stayed on disk (the
Hub's sqlite held three, 11 MB, of which one could ever be read again). Clearing
the wrapper's `julia/slices/` never touched it.

- `slice_library` now ends by removing the keys its own key replaces
  (`_prune_slice_cache`): every other key of the same libLLVM major, and every
  legacy `<hash>-v<N>` key with no major. A key of another major is kept,
  because it is the other Julia's: pruning it would make the two Julias in the
  CI matrix re-slice each other's work on every wrap. Only key-shaped
  directories are touched, and a prune that fails is logged at `@debug` and
  changes no verdict.
- One project has one promoted module, so a cache now holds at most one key
  per libLLVM major. Graph mode does not slice; a `[cache] directory` shared
  by two Tier 1 projects would make them prune each other (unchanged
  correctness, lost cache hits).
- Test: `test_slicer.jl`'s synthetic-IR testset "the slice cache keeps one
  module per libLLVM major", which fails with the prune neutered.

### A method proxy keeps its owner alive across the call (2026-11-10)

GeneratorCpp's method proxies read `area(obj::Rect) = Rect_area(obj.handle)`.
`obj` is dead once its handle is read, and the raw wrapper allocates before C++
runs (a Tier 2 `invoke` packs its argument slots), so a collection there ran
`obj`'s finalizer, the deleting destructor, on the object the call was about to
use. The finalizer live probe's `area(Rect(2, 3))` segfaulted inside the thunk
on one x86-64 CI cell (LLVM 22, Julia 1.13.2) after passing on every earlier
round and on the LLVM 23 cell of the same commit: a race, not a flake. The proxy
is now `GC.@preserve obj Rect_area(obj.handle)`; the Managed types and the
`unsafe_convert` methods were never exposed, since `ccall` roots what it
converts. `test_cpp_finalizers.jl` gains a `Rect::area() const` row and pins
the form; the live test pins it on the real wrapper.

### AArch64 AAPCS64 struct ABI classifier, Linux arm64 supported (2026-11-09)

RepliBuild refused every host but Linux x86-64 and Windows x86-64 because the
struct classifiers knew two conventions, x86-64 SysV and Microsoft x64, and
`kHostAbi` in `JLCSPasses.cpp` `#error`ed elsewhere. The third convention is
now built, on both tiers, and Linux AArch64 passes the load gate. Nothing
changes on an x86-64 host: the SysV lowering is byte-identical (the oracle, the
live SysV records, `test_struct_abi` and `abi_fuzz` on seeds 1–30 give the
same answers), and Win64 reads no statement.

- **One host decision.** `RepliBuild.host_record_abi()` (`:sysv`, `:win64`,
  `:aapcs64`) is the one place the host is read. `GeneratorC._c_record_abi`
  returns it, `FunctionGen.generate_function_thunks`, `thunk_crossings`,
  `by_value_crossing` and `sysv_trap_reason` take it as `abi`, and
  `generate_jlcs_ir` passes it down, so a test generates another host's
  module here. `__init__` admits Linux x86-64 and AArch64 and Windows x86-64,
  and names what is missing elsewhere.
- **The rules** (`src/IRGen/ir_gen/AAPCS64RecordABI.jl`, read off clang 23 for
  `aarch64-linux-gnu`): a homogeneous floating-point aggregate (at most four
  leaves of one floating type, no padding, nested records and arrays
  flattened, a union's members counted once per position, empty bases
  skipped) goes in one floating register per leaf at ANY size, four doubles
  included; otherwise a record of 16 bytes or less goes in general registers,
  as `i64` or `[2 x i64]` by size, or `i128` (an even register pair) when its
  alignment is 16, where an argument reads the UNADJUSTED alignment (a
  member's `alignas`, a nested record's own `aligned`, never the record's own)
  and a return the adjusted one; a return of 8 bytes or less is `iN` of its
  exact size; over 16 bytes is a pointer to a caller copy with no `byval`, or
  an sret slot. Field alignment plays no part (a packed `{ char; double }` is
  `[2 x i64]`). A C++ empty record is one `i64` in and nothing out (clang's
  rule for C++, which the thunks serve). The verdict travels on the call as
  `aapcs64_args` / `aapcs64_ret`, one convention per module.
- **The dialect.** `AbiTarget::AAPCS64`, selected by `__aarch64__` on Linux
  (Darwin and Windows on ARM still `#error`, by name), or by the new CMake
  option `JLCS_FORCE_ABI_AAPCS64` for an inspection-only build;
  `JLCS_FORCE_ABI_WIN64` is a CMake option too. `buildCallShape` reads the
  statement into one coerced block (`i64`, `[2 x i64]`, `i128`, `iN`,
  `[N x fT]`) stored and reloaded through a 16-aligned slot: an array or
  `i128` argument is what makes the AArch64 backend keep its registers
  consecutive, and the SysV register-count demotion stays SysV's, since the
  backend spills a block whole. An indirect argument is the Win64 shape (a
  bare pointer to the alloca). `classifyAAPCS64Struct` classifies from the
  body for hand-written IR. The probe seam is generalised:
  `jlcs_probe_aapcs64_call_shapes` runs the real `buildCallShape` under the
  AArch64 target on any host and reports `indirect:<align>` for the pointer
  copies.
- **Tier 3** (`GeneratorC`): `_c_class_window(abi)` (16 on SysV, 64 on
  AAPCS64, 0 on Win64) replaces the literal 16 of the register-window
  refusals, since a float-bearing blob of up to four `long double`s may be an
  HFA; `_c_return_in_memory` is never `true` on AAPCS64 (an HFA over 16 bytes
  returns in registers, and Julia's own lowering tells the two apart from the
  stand-in's fields where an explicit sret could not); field misalignment and
  copy alignment refuse nothing; the one new trap is
  `_c_register_pair_misplaced`, a 16-aligned record of 16 bytes or less whose
  stand-in is aligned below 16 and so lands in the wrong register pair; every
  SIMD vector crossing is refused.
- `long double` is spelled `C_LONG_DOUBLE_MLIR` on the thunk path: `f80` on
  x86-64, `f128` on AArch64.
- **Not modelled, refused:** a record holding a SIMD vector (AAPCS64's
  homogeneous vector aggregates). A C translation unit inside a C++ library
  is not told apart for the empty-record rule (C drops the argument).
- **Tests.** `test_aapcs64_record_abi.jl` (runtests) pins one synthetic
  record per rule, the statements, the empty-record crossings and GeneratorC's
  predicates under `abi = :aapcs64`. `test_aapcs64_abi_spec.jl` (devtests)
  builds a C corpus of hand-written records with real DWARF, probes the
  dialect under the AArch64 target and diffs every call shape against
  `clang --target=aarch64-linux-gnu -S -emit-llvm` of the same unit: a
  specification test, like `test_win64_abi.jl`. The live run is the new
  `ubuntu-24.04-arm` cell of `tier2-linux.yml` (LLVM 23, Julia 1.13), and
  `test.yml` runs runtests on that runner too. This change was made on an
  x86-64 box; the first arm64 run found two things:
  - **The JIT could not resolve `DW.ref.__gxx_personality_v0`** and every thunk
    of a library went with it. AArch64 ELF spells the personality in
    `.eh_frame` as `DW_EH_PE_indirect|pcrel` through a per-object slot, a weak
    hidden symbol the MC layer emits after the IR layer has listed the
    module's symbols; nothing claims it, and RuntimeDyld takes the relocation
    for an external one. `JlcsJIT.cpp` now sets
    `setAutoClaimResponsibilityForObjectSymbols` on AArch64 ELF, as `lli` does
    for PowerPC, whose encoding is the same; the slot stays the object's own,
    next to its code, where the 32-bit pc-relative reference reaches it.
  - **A pass-by-reference record came back as garbage** (`Ticket`, the
    stress test). The thunk passes the hidden return pointer as a plain first
    argument, which x86-64 puts where the sret pointer goes (RDI, RCX) and
    AArch64 does not: the indirect result register is x8, reached only by an
    `sret` attribute. The generator now states the slot (`aapcs64_args =
    ["sret:<bytes>", …]`) and `buildCallShape` stamps `llvm.sret` on it and
    on its own memory-class return slots, call site and declaration, under
    AAPCS64 alone; x86-64 IR is unchanged. Checked from this box with a
    `JLCS_FORCE_ABI_AAPCS64` build: the lowered module's LLVM IR carries
    `ptr sret([12 x i8])`, and `llc -mtriple=aarch64-unknown-linux-gnu` puts
    the pointer in `x8` before the call and the HFA in `d0`–`d2`.
  - **A float-bearing blob the facts call no HFA is callable** (fifth arm64
    run, 2026-11-10). `_c_register_class_misstated` refused every float-bearing
    blob inside the 64-byte window as a possible HFA; the anonymous-union
    fixture's `TaggedValue` (an integer tag, flags and a union of an integer, a
    double and pointers, 24 bytes) is none, and Julia's blob goes through the
    same hidden pointer. The predicate takes `hfa` from `aapcs64_record_abi`
    on the record's DWARF facts and refuses only `true` or unreadable.
  - **Tests that stated the x86-64 answer through the host.** The oracle test
    now generates SysV statements by name; `test_sysv_record_abi`,
    `test_thunk_byte_regions`, `test_by_value_crossing` and
    `test_c_sret_classification` ask each convention by name; the live SysV,
    SIMD and C sret tests take the AArch64 answer where it differs (a
    `long double` HFA return works, every vector crossing is refused, no
    carrier and no aligned buffer), and `test_c_sret_abi` pins the AAPCS64
    wrapper's shape from this host's metadata on every host. The spec test's
    corpus uses `__builtin_memset`: a multiarch glibc keeps `<string.h>`'s
    target headers where a bare `--target` cannot find them.
  - **The nested-struct probe read "not Windows" as SysV** (sixth arm64 run,
    2026-11-10). Its 9-byte packed `PackedFV` must be refused by value on
    SysV (MEMORY class, INTEGER blob); AAPCS64 puts a 9-byte record that is no
    HFA in two general registers each way, so the plain call the generator
    emits there is right, and the probe reported it as a silent crossing. The
    probe asks `host_record_abi()` and, on Win64 and AAPCS64, checks the sum
    the blob brings back; `test_abi_nested` pins the fixture's shape for all
    three conventions from this host's metadata.
  - **The debug inspection test read the thunk's machine code in x86-64**
    (seventh arm64 run, 2026-11-10): `mov` and `0x10(%rax)` for vtable slot 2.
    The arm64 object is right (`ldr x8, [x8, #16]`); the test spells the load
    mnemonic and the 16-byte slot operand per `Sys.ARCH`, the one host fact a
    disassembly test cannot avoid, and errors on an architecture it has no
    spelling for.

### A C enum takes any value of its underlying type (2026-11-08)

LlamaChat's GUI drives a terminal pane through the Hub's libvterm wrapper and
could not send F1–F12. C names them `VTERM_KEY_FUNCTION(n)`, which is
`VTERM_KEY_FUNCTION_0 + n`, and declares only `VTERM_KEY_FUNCTION_0` (256) and
`VTERM_KEY_FUNCTION_MAX` (511). Both generators emitted every C enum that is
not a bitmask as a Julia `@enum`, which accepts declared values only, so
`VTermKey(257)` was an `ArgumentError` and the call never reached libvterm.
imgui's key chords (`ImGuiMod_Ctrl | ImGuiKey_S`) hit the same wall. A C enum is
an integer type with named constants; any value of the underlying type is a
value of the enum, and APIs pass such values.

- **`RepliBuild.OpenEnums.OpenEnum{T} <: Base.Enum{T}`.** Each such enum is
  now `primitive type E <: RepliBuild.OpenEnums.OpenEnum{T} <width> end`, an
  `enumerators(::Type{E})` table, and one `const` per enumerator
  (`_open_enum_chunk`, the one renderer both generators go through). `E(x)`
  takes any value of `T` (an `InexactError` past `T`'s range), and `convert`
  takes an `Int` where a field or argument wants `E`. Because it subtypes
  `Base.Enum`, `Int(x)`, `Cuint(x)` (what a Tier 2 body passes), `ccall`
  passing, `isless`, `hash`, `read`/`write` and `x isa Enum` are Base's own. A
  declared value prints exactly as an `@enum` member did (the type supplies
  Base's `namemap`, defined only while Base has it); an undeclared one prints
  as `VTermKey(257)`, never `<invalid #257>`. `instances`, `typemin`/`typemax`
  and `|`, `&`, `xor`, `~` within one enum are defined.
- Bitmask enums stay integer aliases (`_is_bitflag_enum`); aliased enums stay
  `const Alias = Canonical`; the collision rule and its renames are unchanged.
  Duplicate values are two constants, and the first declared name prints.
- Every wrapper already imports RepliBuild in its header, ahead of the enum
  section, so a consumer needs nothing new.

- **Measured** by re-wrapping Hub packages, no rebuild:
  - **libvterm:** F1, F5 and F12 (`VTermKey(257)`, `(261)`, `(268)`) reach the
    library and come back as `\eOP`, `\e[15~` and `\e[24~`. The wrapper they
    replace refused all three with `ArgumentError` before any call.
  - **test_deep:** imgui 202/202, libvterm 46/46, llamacpp 33/33, pugixml
    13/13, glfw 37/38 (the one asserts the Hub path, which a copy does not
    have).
  - **Precompilation:** a package that includes the libvterm wrapper
    precompiles and loads from cache.
  - **LlamaChat's chat-box probe:** 22/22, with LlamaChat's vendored llama.cpp
    wrapper still the `@enum` kind (264 enums).
- **Compatibility.** A wrapper written by this version names
  `RepliBuild.OpenEnums`, so it needs this RepliBuild or later to load. A
  wrapper written before keeps working, since its `@enum`s are plain Julia.
  Code that relied on `E(n)` throwing for an undeclared `n` no longer gets the
  error; nothing in the Hub did. Re-wrap to pick it up.
- **Tests.** `test_open_enums.jl` (runtests) covers:
  - construction at 8, 16, 32 and 64 bits and at `Clong`, and the
    `InexactError` past the underlying range;
  - printing of declared and undeclared values, duplicates, `instances`,
    `typemin`/`typemax`, the combining operators, and `read`/`write`;
  - a GeneratorC wrapper that passes an undeclared value to libc's `abs` and
    gets one back, and GeneratorCpp's emission.

  Six test files that matched `@enum` text now match the new shape. A closed
  constructor, the `@enum` renderer, Base's undeclared printing, and a missing
  `namemap` each fail it. runtests 118 and devtests 69 pass.

### A pointer or reference return is typed from its declaration (2026-11-08)

Building a chat GUI on the Hub's imgui, glfw and libvterm wrappers (LlamaChat),
the session cast returns back to their types at every call site:
`Ptr{W.GLFWwindow}(W.glfwCreateWindow(…))`, `Ptr{G.ImGuiStyle}(G.ImGui_GetStyle())`,
`Ptr{G.ImVec4}(G.ImGui_GetStyleColorVec4(…))`. The metadata had each type
(`GLFWwindow*`, `ImGuiStyle&`, `ImVec4 const*`); both generators typed a return
only when it was `T*` with `T` in `struct_types`, so an opaque handle (declared,
never defined: glfw's window, monitor and cursor), a reference, `T const*` and
`T**` all came out `Ptr{Cvoid}`, though the parameters taking the same handle were
already `Ptr{GLFWwindow}`.

- **`_typed_pointer_return`** (`Wrapper/Utils.jl`, both generators) reads the
  declarators off the return's C type, `const`/`volatile` in any position, and
  gives `Ptr{T}` or `Ptr{Ptr{T}}` when `T` is a type the module emits
  (`_typed_return_names`, read off the emitted text like `_defined_type_names`).
  It runs only where the existing steps left `Ptr{Cvoid}` or `Any`, so nothing
  typed before changes.
- **Not a mutable record.** A named union or a record carried as its bytes is a
  `mutable struct`, and `unsafe_load(Ptr{T})` on one reads C's bytes as an object
  reference (abi_fuzz X5); those stay `Ptr{Cvoid}`, as do `void*`, function
  pointers and names the module does not emit. `char*` keeps the Cstring policy.
- **Not ownership.** GeneratorCpp emits `f_safe(…)::ManagedX`, which attaches a
  finalizer, for a `Ptr{X}` return whose class has a deleter. A return typed only
  by its declaration never gets one (`newly_typed_return`): `ImGui::GetIO()`
  returns memory the context owns.
- Measured by re-wrapping the Hub packages without a rebuild: glfw types 9 returns
  (`glfwCreateWindow` → `Ptr{GLFWwindow}`, `glfwGetMonitors` →
  `Ptr{Ptr{GLFWmonitor}}`, …), imgui 6 (`GetIO`, `GetPlatformIO`, `GetStyle`,
  `GetStyleColorVec4`), libvterm none (its handles were already typed); no `_safe`
  wrapper added or removed. test_deep: imgui 202/202, libvterm 46/46, glfw 37/38
  (the one asserts the Hub path, which a copy does not have); the chat-box probe,
  which keeps the GUI's casts, 22/22. A cast like `Ptr{X}(…)` around a typed
  return is now a no-op, so callers keep working; re-wrap to pick it up.
- Not covered: a handle that appears only in return types has no `struct T end`
  (forward declarations come from parameters), and stays `Ptr{Cvoid}`.
- **Tests.** `test_typed_pointer_returns.jl` (runtests): every declarator
  spelling; mutable records and value constants left out of the names; through
  GeneratorC an opaque handle, a double pointer, `T* const`, a mutable record's
  `U**`, `void*` and `const char*`; through GeneratorCpp a reference, `T const*`,
  a mutable record's reference, and the ownership gate (a `T*` return keeps its
  `_safe` wrapper, a `T&` return of the same class gets none).

### A symbol `exclude_symbols` drops seeds no toolchain record (2026-11-08)

Rebuilding the Hub's glfw on v4.4.0 printed "5 toolchain record(s) held or passed
by value": glibc's `pthread_mutex_t`, `__pthread_mutex_s` and
`re_pattern_buffer`, and the kernel's `input_absinfo`. glfw is built without
`-fvisibility=hidden`, so its internal state global `_glfw` is in the dynamic
table, and the by-value walk seeded from it. Its TOML drops `_glfw*` at wrap, so
nothing in the wrapper reaches those records, yet Glfw.jl grew them and the
`_GLFW*` records that hold them (707 changed lines, the public `GLFW*` structs
untouched).

- **The exported set loses what wrap drops, before it seeds anything.**
  `Compiler._without_excluded_symbols` removes every symbol a `[wrap]
  exclude_symbols` pattern matches, the way `_apply_symbol_filter!` matches at
  wrap: a function on its mangled, demangled or function-name spelling, a
  global on its exported name (`extract_symbols_from_binary` keeps code symbols
  only, and an unmangled global's symbol is its name). `exported === nothing`
  still means "could not look" and seeds as before.
- `_glob_to_regex` and `_glob_matcher` moved to package level, since the Builder
  compiles the patterns too; the Wrapper imports them.
- **Tests.** `test_toolchain_records.jl`: the walk drops exactly what wrap
  drops over the same symbols (a global, a mangled, a demangled and a
  function-name match), with data symbols absent from `symbols`. The live
  fixture gains `Ledger tbv_ledger`, an exported global holding
  `pair<long, long>` that its TOML excludes: the record stays out and `Ledger`
  keeps its entry. Removing the helper, its globals loop, or the call site
  each fails the live test; the first two fail the unit test too.

## v4.4.0 (2026-11-08)

**A toolchain record a library passes or holds by value keeps its layout, so a
function returning `std::pair`, `std::array` or `std::string_view` is callable;
a dependency can be a tarball pinned by its hash.** Generated wrappers change
names and types (an enumerator that collided is bound as `<enum>_<name>`, a
`Ref{Any}` parameter is `Ptr{Cvoid}`, overloads that differ only in an integer
width are separate methods), so this is a minor release. Also in this release: a
Tier 2 argument crosses at its C width; a wrapper that binds a name twice is
refused; a pointer or reference return is an address; a record with a `*` or `&`
inside its template arguments crosses as a record, not a pointer; SIMD vectors
classify by their size, and on Win64 and through the C++ ccall gate; a record
outside `std` is never STL-internal; a C++ name in an MLIR literal is escaped;
`nounwind` is read per IR file; the project-hash marker names what was built;
Fedora's binutils are GNU binutils; a local dependency's `exclude` is applied.
Some fixes are in what `build` extracts: rebuild, then re-wrap.

### A toolchain record passed or held by value keeps its layout (2026-11-08)

Boost.Math's root finders and minimisers (`brent_find_minima`, `bisect`,
`toms748_solve`) return `std::pair<T, T>` by value, and the Hub's boostmath
left them out because the wrapper could only trap them. Every function that
returned or took a toolchain record by value was in the same place, and so was
a library record holding one: the provenance gate in `parse_dwarf_dump` kept
any record declared in a toolchain header out of `struct_definitions`, so the
record had ABI facts (`record_abi`: size, pass convention) and no layout.

- **`Compiler._promote_toolchain_records!`.** The gate sets toolchain
  definitions aside instead of discarding them, and puts back the ones an
  exported function or global crosses by value (the dynamic symbol table, as
  for everything else the wrapper binds), and what each record so reached holds,
  a library record's members included, marked `"toolchain" => true`. Without
  that gate the llama.cpp package promoted 123 Vulkan-Hpp records its hidden C++
  passes around, two of them named like Base's `Event` and `Semaphore`; with the
  dynamic table alone it still promoted 55 libstdc++ iterator records, because
  `namespace std` keeps default visibility, so the standard library's own
  functions are screened out as the function list screens them. Gated,
  llama.cpp promotes none and the Hub's boostmath exactly `pair<double, double>`. A record is promoted only when its whole
  by-value closure has a layout. STL containers (which keep their own path) and
  `INTERNAL_TYPE_BLOCKLIST` names never are, and a library record of the same
  name keeps its entry. The build prints the records it kept.
- **An empty base adds nothing to the SysV class.** libstdc++'s `std::pair`
  derives from an empty `__pair_base`, which has no members and so no entry,
  and the classifier stopped at it. So did it at a library `struct P : Tag {
  double a, b; }`: every by-value crossing of such a record was a trap. A
  1-byte empty base is now marked on the base entry and skipped. An `alignas`
  empty base is not marked, since it raises the derived record's alignment.
- **GeneratorCpp's STL screen lets a promoted record through.** Its name list
  includes `pair<` and `basic_string_view<`, so a promoted pair still had no
  Julia struct. `_is_stl_internal_record` answers no for a `"toolchain"` record.
- **A tiled body that does not add up is laid out by offset.** `_apply_dwarf_layout`
  returned an `is_struct_packed` body as emitted, on the reasoning that its
  members tile the DWARF sizes; a member spelled to the wrong type (a template
  record as `!llvm.ptr`, 2026-10-30) still tiled and came back short. The
  emitted members are now measured.
- `stl_container_size`, `_scope_suffixes` and `_outside_template_args` moved to
  package level, since the Builder reads them too; IRGen keeps its names for
  them.

Checked live on `test/toolchain_byvalue_test` (devtests 8g): `std::pair` in each
SysV shape (two SSE, INTEGER+SSE, packed ints, two floats, a pair in a pair, a
24-byte memory return, `pair<int*, bool>`), pairs as parameters, `std::array`,
`std::string_view`, and a library record holding a pair, each against what the
C++ computed. `std::tuple`, `std::optional` and `std::complex` remain traps (no
layout to keep). Each change was negative-checked by removing it:
`test_toolchain_records.jl` (runtests) and the live test fail without each.

### Fedora's binutils are GNU binutils (2026-11-07, issue #68)

A first-time user on Fedora 44 had `binutils-2.46.1-1.fc44` installed and
`check_environment` reported no GNU readelf, objdump or nm. Fedora builds
print their version as `GNU nm version 2.46.1-1.fc44`: the distro's package
version, and no `Binutils` word. `_is_gnu_binutils` accepted the substring
`GNU Binutils` (Debian, Ubuntu, Arch, MSYS2) or a line opening `GNU objdump`
or `GNU readelf`, so Fedora's `nm` was refused on every machine, and the
symbol reader with it.

- **Every binutils program's own line is the identity.** The check now
  accepts a line opening `GNU nm`, `GNU ar`, `GNU objcopy`, `GNU strip`,
  `GNU ranlib`, `GNU size` or `GNU strings` beside objdump and readelf. LLVM's
  tools open with `LLVM (http://llvm.org/)` or say `compatible with GNU
  objdump` mid-line, and stay rejected.
- **The doctor says what it saw.** When no DWARF dumper is accepted,
  `_dumper_candidate_report` runs each candidate's `--version` once more and
  the advice lists each one's exit code and first line (`readelf: not GNU
  binutils — \`…\``, or `did not start`); the `nm` refusal quotes its first
  line too. The candidate list is `_dumper_candidates`, shared with
  `_dwarf_dumper`. The readelf refusal in #68 is still unexplained by the
  code, and this is what will explain it.
- **Tests.** `test_windows_port.jl`: the Fedora, Arch and Ubuntu spellings
  of readelf, nm and objdump are accepted, LLVM's `nm`/`readelf` banner and an
  indented `GNU nm` are not, and the candidate report has one classified line
  per candidate.

### Archive dependencies, and `exclude` on a local dependency (2026-11-07)

Wrapping NASA's CDF library (issue #68's library) for the Hub ran into the
fact that it ships as a tarball. The two ways around that were both wrong:
vendor the tree into the Hub, or point a `type = "local"` dependency at a
directory a hand-written script fills. The local route then hit two more
things.

- **`type = "archive"`.** A dependency with the tarball's `url` and its
  `sha256` (64 hex, required: a URL pins nothing, and the hash is what a
  rebuild from cold checks, as `commit` is for a clone). The resolver fetches
  it through `Pkg.PlatformEngines.download_verify_unpack`, the engine that
  fetches artifacts, so both hosts and every archive format Pkg reads are
  covered; the hash is checked before anything is unpacked and a mismatch is
  a hard error that leaves no tree behind. The unpacked tree goes under
  `.replibuild_cache/deps/<name>/` with a marker recording url and hash: a
  changed pin re-fetches, an unchanged one is reused. `subdir` names the
  dependency root inside the archive; without it, a tarball whose top level
  is a single directory has that directory as its root. The tree is then
  walked like a clone (`_collect_git_dep_root!`), `exclude` included. A plain
  path as `url` is a local tarball, spelled into a `file:///` URL the way
  Downloads wants it on either host.
- **A local dependency's `exclude` was read and ignored.** The local branch
  of the resolver walked its tree without consulting it; only clones
  filtered. One rule, `_dep_excluded`, now serves every type.
- **A local dependency is in-tree for the shim-header guard.**
  `verify_shim_headers` accepted the project root and the build cache as the
  only places a shim header may resolve to, so a local dependency anywhere
  else was refused like a system header. `_shim_allowed_roots` adds each
  local dependency's path.
- **Tests.** `test_dep_archive.jl` (runtests, no toolchain, no network: the
  tarball is made with `Pkg.PlatformEngines.package` and reached by
  `file://`): load refuses a missing or short hash and archive keys on
  another type; a fetch excludes, records the marker, is reused on a cache
  hit and re-fetched on a url change; a wrong hash is a hard error with no
  tree left; `subdir` picks the root and a missing one warns and contributes
  nothing; a plain path and its `file://` spelling fetch the same file.
  `test_dep_cache.jl`: a local dependency with `exclude` drops the named
  paths, and its path is among the shim roots.

### The project-hash marker names what was built (2026-11-05)

Found by an audit of the build stage's cache reads, which reproduced each case
on a one-function C library whose `f()` the build got wrong while reporting
success. The marker is `.replibuild_cache/project_hash`. When it matches,
`compile_project` prints "cache: project unchanged" and returns the existing
library without looking at anything.

- **A failed build no longer leaves the last good build's marker.**
  `compile_project` kept the old marker until it saved a new one. A build that
  failed after writing its library (the wrap-surface guard, the load check,
  DWARF extraction) therefore left a new library beside the previous build's
  hash. Reverting the change that broke the build restored those inputs, and
  the fast path returned the failed build's library. Measured: set
  `visibility = "hidden"`, R1 refuses, revert, and the next build is "project
  unchanged" over a library that does not export `f`, with 0 functions in the
  metadata. The marker is now removed on a fast-path miss, before anything is
  built.
- **The marker is the hash of what the build compiled.** `save_project_hash`
  hashed the inputs again at the end, so a file saved while the build ran
  (llama.cpp spends 18 minutes in DWARF extraction) was recorded as built.
  Every later build was then "project unchanged" over the version before it.
  `compile_project` now takes the hash once, before reading anything, uses it
  for the fast-path check, and saves that value. `is_project_cache_valid` and
  `save_project_hash` take it as `hash`.
- **A compile that never ran is a failure.** `compile_single_to_ir` judged
  success by `isfile(ir_file)`. A compiler that fails deletes its `-o` output,
  but one that never started deletes nothing: `SPAWN_FAILED` from a command
  line past Windows' 32,767 characters, or a JLL clang the OS refuses. The
  previous build's IR then passed for this one's, was stamped with the new
  fingerprint and linked, and stayed a cache hit for those flags on every
  later build. Reproduced through a 40,618-character include path:
  `ENAMETOOLONG`, the error printed inline, and a library with the old value.
  The IR and its key are now removed before a compile, and only exit 0 with
  the file present counts, as `GraphBuild._compile_one` already did.
- **Tests.**
  - `test_project_hash.jl` (runtests): a build that misses drops the marker
    before it builds. No toolchain: the failing change is a 200,000-character
    define, which no process can be handed on either host (Linux allows
    128 KiB per argument).
  - `test_compile_never_ran.jl` (runtests): the same trigger through
    `compile_single_to_ir` and both batch paths of `compile_to_ir`.
  - `test_build_markers_live.jl` (devtests §9a): the three cases end to end
    on real C builds, `f()` called in a child.
  - Each was negative-checked against the old code.

Still open from the same audit:
- `needs_recompile` gates source content by mtime only;
- the header walks skip `.inc`, `.inl` and `.ipp`;
- `use()` after an upgrade re-wraps the old metadata;
- graph `wrap` accepts metadata older than its library;
- smaller ones.

### A Tier 2 argument crosses at its C width (2026-11-03)

Found by the full-surface test of the Hub's pugixml wrapper. A thunk slot
holds a pointer to the argument's storage, and the thunk loads the C
parameter's width from it; the generated body handed `JITManager.invoke` the
Julia value as the caller spelled it. A parameter declared `::Integer` (every
C integer type, CLAUDE.md's rule) therefore took an `Int8` and boxed one byte,
and the thunk read four: `pugi_xml_attribute_as_int(attr, Int8(-1))` answered
`-1371856897`, then `619396351`, a different number on every call. `Int32`
and `Int64` happened to work because the box was wide enough and the host is
little-endian. The ccall path never had this: `ccall` converts to the declared
C type itself (and GeneratorCpp's BRANCH 2 spells `x_c = Cint(x)` on top);
only a thunk cannot.

- **The emitted Tier 2 body converts first.** `_tier2_invoke_args`
  (GeneratorCpp) spells the invoke's argument list: `Cint(def)`,
  `Cuint(options)`, `Csize_t(size)` for a parameter in `_INTEGER_CTYPES`, and
  the `@enum`'s base type for a parameter whose C type is an emitted enum
  (`Cuint(encoding)` for pugixml's `xml_encoding`), which the enum value and
  any Integer both convert to. `emitted_enum_base` records that base type
  per emitted enum name, an alias taking its canonical's. Pointers,
  references, strings, `Bool`, floats (declared at their exact type) and
  records cross as before. The AOT dispatch branch shares the same list.
- **Tests.** `test_tier2_scalar_widths.jl` (runtests): synthetic metadata,
  the emitted bodies carry the conversions and the signatures stay
  `::Integer`; neutered (names returned unchanged), 3 of its 8 assertions
  fail. `test/cpp_routing_test` gained `scalar_widths(int, unsigned, size_t,
  Kind)`, C++ linkage so it is a thunk; its probe (devtests
  `test_cpp_record_routing.jl`) calls it with `Int8`, `UInt8` and `Int16`
  arguments and an `Int8` for the enum, and checks the callee's weighted sum:
  44 pass live on Windows. pugixml re-wrapped and its 441-assertion test
  passes; the wrapper changed only in those argument lists.

### A reference return is an address; a reference to a type Julia cannot hold is a raw pointer (2026-11-01)

Two findings from the full-surface tests of the Hub's Boost.Filesystem and
Boost.Charconv wrappers:

- **A pointer or reference return to an STL container was declared as the
  container by value.** `path::native()` returns `const std::wstring&`.
  `generate_function_thunks`' fallback for a return `map_cpp_type` left as
  `!llvm.ptr` excluded `*` but not `&`, and `get_stl_container_size` strips
  both, so the thunk declared a 32-byte blob return: on Win64 that passes a
  hidden pointer, the callee took it for `this`, and the Julia side got a slot
  on the thunk's stack as the "address" of the string. The fallback now reads
  the type's own declarators (`_outside_template_args`) and leaves any pointer
  or reference return as `!llvm.ptr`; a by-value container is the blob as
  before. (`test_by_value_crossing.jl`.)
- **`Ref{Any}` and `Ptr{Any}` parameters are `Ptr{Cvoid}`.** A reference to a
  type Julia has no scalar for (`long double&`, `unsigned __int128&`) arrived
  with the metadata's `Ref{Any}`, and GeneratorCpp spelled the parameter so
  (33 signatures in boostcharconv, 15 in boostjson, 3 in boostfilesystem). The
  only value a caller can pass to `Ref{Any}` is `Ref{Any}(x)`: a pointer to a
  box slot, which the callee overwrites with 10 or 16 bytes. `_ccall_param_type`
  now spells both as `Ptr{Cvoid}`, the address of a buffer the caller owns.
  (`test_cpp_return_resolution.jl`.)

### An enumerator never rebinds another top-level name (2026-11-01)

Found by John in the Hub's Boost.JSON wrapper, built on Windows under MSYS2 CLANG64 with Julia 1.13.

- **A scoped enum's enumerators land at module scope, where a record of the same bare name replaces them.** `@enum kind::UInt8 begin null = 0; bool = 1; …; string = 5; array = 6; object = 7 end` came first in `BoostJson.jl`, and `struct string`, `struct array`, `struct object` (the `boost::json` records) came later. Julia 1.12+ allows the redefinition silently, so `BoostJson.object` was the struct and `kind::object` was reachable only as `kind(7)`; a consumer writing `boost_json_value_kind(v) == BoostJson.object` compared an enum against a type, and the package test compared the integer. `kind::null` and `literals::null` rebound each other the same way, and two of boostfilesystem's bitflag enums bound `const none = …` twice. The across-enum alias (2026-09-20) covered only identical member sets.
- **The export list spelled the raw DWARF name while the `@enum` bound the sanitized one.** Boost spells `kind::bool_`, `kind::double_`, `literals::true_`, `literals::false_` with a trailing underscore (C++ keywords); the sanitizer strips it, and the export list did not, so the wrap reported "4 name(s) dropped from `export` — the module never binds them: bool_, double_, false_, true_". Two derivations of one name.
- **One derivation: `_enumerator_julia_name`** (`Wrapper/Utils.jl`), the sanitizer of the generator, then the collision prefix, then the keyword escape. **One renderer: `_render_enum_chunks`.** Both generators now hold each enum back as a `_PendingEnum` (an aliased enum as a `_PendingEnumAlias`) and render the section last, against `_toplevel_names` of the wrapper's text without its enum section, header to footer. An enumerator whose name is also a record, a function, a global, a constant, an enum type, or an enumerator of another emitted enum is bound as `<enum>_<name>` (`kind_object`, as C++ spells it), both enums move when two share a member, a comment above the `@enum` names each collision, and the export list carries the names the `@enum` binds, spliced in at the position it always had. An enumerator that collides with nothing keeps its name byte for byte; consumers call those. The enum section still lands first in the file, and `_layout_chunk` is given the enum type names directly instead of reading them off the text.
- **`_assert_no_duplicate_toplevel_names`** (`Wrapper/Generator.jl`), beside the other write-time refusals, reads every top-level binding off the emitted text with its kind and line (`_defined_bindings`, the walk `_defined_names` now shares) and refuses a wrapper that binds a name twice, except methods overloading and one type with its constructors. A collision the enumerator rule misses, or one from any other emitter, is refused with the line of each binding rather than written. Run read-only over the Hub wrappers built on the reference host, it found only the three enumerator classes above.
- **Tests.** `test_enumerator_collisions.jl` (runtests): the derivation under both sanitizers; the Julia behaviour pinned; `_defined_bindings` kinds and lines; the refusal on an enumerator and a struct, two constants, a constant and a function, two structs, two enums sharing a member, a function and a constant, and its silence on overloads, constructors and an unparseable body; then, for each generator over Boost.JSON's shape (`kind`, `literals`, records `object`/`array`/`string`, a global `string`, a function `array`), the module parses, defines `object` as the struct, binds `kind_object`, `kind_array`, `kind_string`, `kind_null` and `literals_null`, keeps `bool`, `double`, `int64`, `c_true`, exports the renamed names and not `bool_`, loads against libjulia with those bindings, and, with the rename neutered in the text, is refused naming `object`; a function alone and a global alone collide too; two bitflag enums sharing `none`; and with nothing colliding the `@enum` text is byte for byte the old emission. Hub: boostjson re-wrapped in place and its `test.jl` compares `boost_json_value_kind` against `kind_object`.

### By-value template returns: a pointer inside the arguments, a `const` the lookup kept (2026-11-01)

Wrapping Boost.JSON 1.92's inline DOM API (the Hub's `boostjson` keep file)
exposed two Tier 2 return defects, one of them a confirmed crash:

- **A `*` or `&` inside template arguments made a record a pointer.**
  `FunctionGen._table_entry` tested the whole spelling for a declarator, so
  `pair<boost::json::key_value_pair *, bool>` (returned by `object::emplace`,
  `insert_or_assign`) and Boost.System's `result<boost::json::value &,
  boost::system::error_code>` (every `try_as_*`/`try_at`; 39 crossings in that
  one package) were `(:direct, nothing)`. The thunk returned the 16-byte pair in
  a register and the Julia stub spelled it `Ptr{Cvoid}`. On Win64 a record over
  8 bytes comes back through a hidden pointer the thunk did not pass, so the
  callee read `this` from the string_view copy's register: calling
  `boost_json_object_emplace_int` was an `EXCEPTION_ACCESS_VIOLATION` inside
  `object::empty`. SysV returned the pair in RAX:RDX and happened to work. The
  declarator test now reads `_outside_template_args(t)`, the spelling with every
  balanced `<…>` removed, in `_table_entry`, `_sysv_record_of` and
  `is_ccall_safe`'s two walks; `pair<int*, bool>*` keeps its own `*`. A
  declared-only record with such arguments is `:missing` → `:opaque`, and
  `thunk_crossings` refuses the function ("returns `pair<…>` by value"); one
  with a layout crosses by it: `value::try_as_int64`'s `result<long long,
  error_code>`, a 32-byte variant, now comes back through the sret on Win64
  with its alternative and payload intact, where it was read from RAX before.
  In boostjson 23 functions became trap stubs (the `pair` returns and parser
  internals) and the `try_as_*` family became callable. `Compiler._by_value_record_name` still skips
  these spellings, so `record_abi` records no facts for them (a refusal needs
  none; `:indirect` precision would). (`test_by_value_crossing.jl`,
  `test_cpp_return_resolution.jl`.)
- **A `const` on a by-value return defeated the Julia-side lookup.** DWARF
  spells `key_value_pair::key()`'s return `const basic_string_view<char>`; the
  record is keyed without the `const`, emitted as `basic_string_view_char`, and
  crossed as a parameter, but GeneratorCpp's Tier 2 return resolution looked
  the spelling up as written, missed, and left the `Any` sentinel, which
  `JITManager.invoke` refused at the call ("unresolved `Any` sentinel"). Every
  lookup in that block now reads `FunctionGen._strip_top_cv(c_ret)`.
- **A return left `Any` is refused where the function is defined.** The runtime
  check was the only guard; a wrapper could ship an `invoke(…, Any, …)` that
  raised on first use. GeneratorCpp now emits an ABI Safety Trap stub naming
  the unresolved return (`_unresolved_return_trap_msg`) and requests no thunk
  for it, like the other refusals. (`test_cpp_return_resolution.jl`.)

The Hub's `boostjson/test.jl` names both findings in its header; the `key()`
assertion and the trap on `emplace` land with a re-wrap.

### SIMD vectors: Win64 bare vectors, the C++ gate, nested AVX records, a 3-lane vector's size (2026-11-01)

The audit of #60 (`SIMD vectors by value classify by their size`) ran its
fixture on Windows and read the C++ generator; what it found, and what moved:

- **A bare vector argument faulted on Win64.** clang's Win64 lowering passes a
  vector of any size by reference to a copy aligned to its size, and `ccall`
  passes the tuple standing in for one of 8 bytes or less in a register:
  `take_v2f(<2 x float>)` read two floats through RCX (`take_v2f`, `take_v2i`
  faulted; `take_v1f` read NaN). The 16-byte one went by reference too, to a
  copy Julia aligned to 4 where the callee's `movaps` wants 16, and worked by
  luck. GeneratorC now refuses a bare vector of 8 bytes or less on Win64, with
  the reason, and carries one of 16 bytes or more inside `_RB_ByVal16{N}` (a
  16-aligned copy); a tuple that is not the vector's size (`<3 x float>`: 16
  bytes in a 12-byte tuple) and a size old metadata does not record are
  refused. The live test's `@test_broken` for the 8-byte case is gone: it is
  a refusal now, asserted as one.
- **Every over-aligned record by reference on Win64 crosses in the carrier.**
  The same copy problem held for a record with a vector or `_Alignas(16)`
  member: `_c_byval_param_shape` under `:win64` answered `:own` for every
  record. It now answers `:carrier` for a record over 8 bytes aligned above 8
  whose size is a multiple of 16, `:trap` for one whose size is not, and
  `:own` otherwise; DWARF's alignment is enough there, since a copy aligned
  more than the callee reads is harmless. 16 is all Julia can give: a callee
  built for AVX reading a 32-aligned record with `vmovaps ymm` is not covered,
  and the metadata does not say how the callee was built. `test_c_sret_abi`'s
  Win64 arm now expects the carrier for `D4A`, `MA32`, `HVec`, `HV4`, `NestA`,
  `A32` and `V4A`.
- **The C++ generator's ccall gate learned the vector verdict.** A C-linkage
  or `noexcept` function in a C++ library goes through `is_ccall_safe`, which
  ignored vectors, so the fixture's own functions were judged safe for a plain
  ccall and emitted as one: the calls the C generator refuses on SysV, and the
  Win64 fault above. A bare vector (`crosses_as_vector`) or a record holding
  one at any depth (`holds_vector`) now takes the thunk, which states a
  record's class from DWARF and refuses a bare vector on every host. The live
  fixture gained C-linkage twins (`take_c_r_v4f`, `make_c_r_v2f`, `take_c_v4f`,
  …) so the C++ build exercises the gate.
- **A record that is one vector at any depth is `:unknown` over 16 bytes.**
  With `-mavx` clang passes `struct { struct { v8f v; } in; }` as one
  `<8 x float>`, exactly as the one-level record; the check looked one level
  down and classified the nested one MEMORY. `_sysv_sole_vector` recurses
  through single-member records and single bases.
- **A 3-lane vector is 16 bytes.** clang pads `ext_vector_type(3)` of float to
  16 and writes the array DIE's `DW_AT_byte_size`, which the parser did not
  keep for arrays; `_die_byte_size` sized it as lanes × element (12). The
  attribute is kept on array DIEs and wins when present.
- **An array spelling in a ccall type is refused at write time.**
  `_undefined_ccall_types` screened identifiers only, so `float[4]` in a ccall
  type position passed and the module failed to load; it is reported like an
  undefined type.
- **The SysV return scan is bounded.** `_fuzzy_dwarf_lookup` ran on every
  function's return type under SysV, primitives and pointers included, scanning
  every struct name; it runs for record spellings only.

Noted, not changed: Tier 2's sret buffer is `Ref{T}()`, aligned as the Julia
record is, and a thunk returning a record aligned 16 stores through it; the
live fixture's `make_r_v4f` through Tier 2 passes on Win64, and whether the
heap box is 16-aligned by construction or by luck is not settled.
`sysv_vector_misread`'s `_sysv_holds_vector` pre-check is not redundant with
the comparison beside it: without it a record `:unknown` for another reason
(a bitfield) would be reported as a vector misread.

### Boost in sections: the first three Hub packages from the superproject (2026-10-31)

Boost.Filesystem, Boost.Charconv and Boost.JSON 1.92.0 are Hub packages
(`boostfilesystem`, `boostcharconv`, `boostjson`), each a git dependency on
`boostorg/boost` with `submodules` set to the closure Boost's own tool
computes (`tools/boostdep/depinst/depinst.py -X test -X example -X doc
<lib>`), the library's `PRIVATE` CMake defines in `[compile] flags`, and
`exclude` entries for the configure checks, generators and benchmarks the
submodules carry outside `test/`, `example/` and `doc/`. Each has a `test.jl`
that drives the wrapper on this host (Windows, MSYS2 CLANG64): 23, 18 and 16
assertions. Wrapping them found two generator bugs, fixed below, and the recipe
is in the guide (Wrap a library, Boost).

- **A keep file for a Boost library takes its `*_SOURCE` define back.**
  `[compile] flags` define `BOOST_FILESYSTEM_SOURCE` for every TU, and under
  it `path.hpp` and `directory.hpp` leave the inline API undefined (the
  source build defines the versioned `detail::` functions it forwards to), so
  the keep file linked against nothing. It `#undef`s the macro before its
  first include and compiles as a user TU, at the default
  `BOOST_FILESYSTEM_VERSION 3`. `BOOST_FORCEINLINE` members (`filename`,
  `stem`, `extension`) still have no symbol: always-inline is honoured in an
  `optnone` function too, so their `detail::path_algorithms::*_v3` entry
  points are the API.
- **Boost.Filesystem on a `-std=c++17` build needs
  `BOOST_FILESYSTEM_NO_CXX20_ATOMIC_REF`**, which Boost's CMake defines when
  its `std::atomic_ref` probe fails; the sources then use `boost::atomic_ref`
  from `libs/atomic`. Its other probe defines (`HAS_STATX`, `HAS_STAT_ST_MTIM`)
  are absent, so the library takes its portable paths.
- Findings left as they are, noted in the recipes and under Not Yet Built: C++
  overloads that differ only in integer width collapse to one Julia signature
  (`Integer` parameters), so Boost.Charconv's integer `to_chars` keeps only the
  `unsigned long long` one; `boost::core::string_view` has a 16-byte layout in
  the metadata and crosses by value, but the wrapper emits no Julia type for
  it (screened as STL-internal), so a caller spells `{ptr, len}` and passes
  the struct by value; a `std::string` returned by value is a 32-byte stand-in
  (libstdc++'s size, libc++'s object is 24) the caller decodes by hand. And
  the build's "DWARF parameter extraction dropped parameters" warning on
  `operator()` (charconv, json) is five lambdas' `operator()` declaration DIEs
  sharing one bare-name key with no linkage name, so `check_param_arity!`
  compares one lambda's parameters with another's count; none is a callable
  symbol, so the warning is noise, not a dropped parameter.

### A record outside `std` is never STL-internal, and overloads keep their integer width (2026-10-31)

Two of the findings above, fixed. Both reach a Hub package on a **rebuild**:
the first lives in the metadata.

- **Each record carries the scope it is declared in.** DWARF keys every record
  by its bare name, and the C++ generator's STL screen matches bare names
  (`basic_string_view<`, `pair<`, `vector<`), so `boost::core::basic_string_view<char>`
  was screened like `std::string_view`: not emitted, its by-value parameters
  `::Any` with no Julia type to construct, a by-value return of it `Ptr{Cvoid}`.
  The parser now writes `scope` on every record definition (`boost::core`,
  `std::__1`, `""` at global scope) from the DIE tree: a namespace DIE is a
  context like a record's, and a record's parent is the DIE last opened one
  level up only while that is also the DIE last opened there (a record local
  to a function, whose subprogram sets no context, gets no scope rather than
  a stale one). `TypesCpp._is_stl_internal_record(name, structs)` is the screen
  the generator asks, through one closure: a record whose scope is outside
  `std`, `__gnu_cxx` and `__cxx*` is never STL-internal; without a scope, or
  inside `std`, the name decides as before, so nothing the screen passed is
  lost. Boost.Charconv's and Boost.JSON's `string_view` parameters are now
  `sv::basic_string_view_char`, a struct of `p_` and `n_`.
  (`test_record_scope.jl`.)
- **Overloads that differ only in an integer parameter's width stay distinct
  Julia methods.** Integer parameters are annotated `::Integer`, which made
  `to_chars(char*, char*, int, int)` and `to_chars(char*, char*, long long, int)`
  one signature; `_dedup_method_chunks` kept the last and the other C++ entry
  point was unreachable (Boost.Charconv kept one of five). Before the function
  loop, `_integer_width_overloads` predicts each wrapper's name and dispatch
  signature the way the loop builds them, and for a set of distinct symbols
  that would share one, marks the parameter positions whose C integer type
  differs; those keep the C type (`value::Cint`, `value::Clonglong`), the
  positions the set agrees on stay `::Integer` (`base`), so `to_chars(b, e,
  255, 16)` still takes any integer base and `Int32(-7)` now formats through
  the `int` overload. Positions index `func["parameters"]`, before any
  injected `this`. A width is the type the alias names on the host, not its
  spelling (`int` and `long` are one width on Windows, `long` and `long long`
  on Linux): such a set stays `::Integer` and folds as before, and
  `_method_sig_keys` compares concrete types too, so a set strict on one
  position whose spellings coincide dedups rather than defining one dispatch
  signature twice, which precompilation refuses ("Method overwriting is not
  permitted"). (`test_integer_width_overloads.jl`.)

- **A `surface_types_extra` pattern naming a reachable type is a match.**
  `_apply_surface_type_filter!` tested the keep patterns only on keys the
  reachability walk had not reached, and `matches` is also the hit counter, so
  a pattern for a type the walk reached counted zero hits and failed the wrap
  as "matched nothing" (Boost.Filesystem's `copy_options`, reached once the
  keep file compiled a function taking it). Every key is matched now, as the
  symbol filter already did. (`test_surface_types.jl`.)

### A C++ name in an MLIR string literal is escaped (2026-10-31)

- **One name failed the parse of the whole module.** Record names reach the
  JIT module as `!llvm.struct<"…">` and `!jlcs.c_struct<"…">` literals, and
  clang spells a `(unsigned char)3` template argument as `'\x03'`. MLIR's
  lexer knows backslash-backslash, backslash-quote, `\n`, `\t` and
  backslash plus two hex digits, and refuses any other backslash as "unknown
  escape in string literal"; the module did not parse, so every thunk in the
  library was lost, with the ccall wrappers left (Boost.Charconv's
  `cache_block_count_t<true, (unsigned char)'\x03'>`, Boost.JSON's
  `parse_number_helper<false, '\x00'>`). `TypeUtils.mlir_string_literal` is
  the one spelling of the literal (backslash and quote escaped),
  `mlir_struct_ref` the bare named reference, and `mlir_struct_name` reads
  the name back; every emission site in StructGen, FunctionGen and
  JLCSIRGenerator writes through the first two, and every parser that read a
  name out of a spelling (the layout pass, the dependency walk, the
  fixed-offset slices, the member resolver and a body's measure) reads it
  through the third. The first cut left the member resolver and the measure
  on the escaped capture, which misses the lookup, so a record holding such a
  member degraded to bytes where a plain name embeds the body.
  (`test_struct_layout.jl`.)
- **Two records never share an alias id.** The `!Struct_<id>` alias replaced
  every character outside `[A-Za-z0-9_]` by `_`, which is not injective:
  Boost.JSON's `parse_number_helper<true, '+'>` and `<true, '-'>` both became
  `!Struct_parse_number_helper_true______`, and MLIR refused the module for a
  "redefinition of type alias id", again taking every thunk with it.
  `TypeUtils.alias_safe_name` adds a 12-hex digest of the real name whenever
  the replacement changed it; a plain identifier keeps the alias it had.
  (`test_struct_layout.jl`, `test_template_members.jl`.)
- The guide's Boost section said submodules are not fetched and each Boost
  library had to be its own repository; it now gives the superproject recipe.

### SIMD vectors by value classify by their size (2026-10-31)

- **What was wrong.** DWARF spells a vector (`__attribute__((vector_size))`, `__m128`) as the array of its lanes, marked `DW_AT_GNU_vector`, and `resolve_type` keeps that spelling (`float[4]`). The parser used the flag only for a member's alignment, so both tiers passed every vector lane by lane. clang's SysV lowering, against what the thunks and `ccall` did (`jlcs_probe_sysv_call_shapes` on the reference host, GeneratorC asked for `:sysv`):
  - `{<4 x float>}` is one XMM register, and both tiers used XMM0 and XMM1;
  - `{<1 x float>}` is INTEGER (RDI), and both used XMM0;
  - `{<2 x int>}` and `{<8 x char>}` are SSE, and both used a GPR;
  - `{<1 x double>}` is MEMORY, and both used XMM0;
  - a bare vector argument crossed a thunk as `!llvm.array`, one register per lane.

  Each is a plausible wrong value. On both hosts, a C function **returning** a vector made GeneratorC emit `ccall(…, float[4], …)`, which Julia evaluates when the module loads (`getindex(float, 4)`), so the whole wrapper failed to load (measured on Windows). Win64 otherwise passes these by size, as Julia does: every other case called correctly there. An array of vectors (`v4f lanes[2]`) also lost its 16-byte alignment, so its record's byval slot was stated at 8 where clang uses 16. Found while measuring LLVM's ABI library for the live path (`docs/updates/LLVM_ABI_LIVE.md`): the oracle could not see it, because both of its sides read the array spelling.
- **Change.**
  - The parser records `vector_size` (the bytes of one vector) on a member that is a vector or an array of them, on a parameter and on a return. A member's alignment is the vector's size. This is `Compiler._vector_size`, which replaces `_is_vector_type`.
  - `FunctionGen.sysv_record_abi` classifies a vector member by its size, as clang's `X86_64ABIInfo` does on Linux. Up to 4 bytes is INTEGER. 8 bytes is SSE, except `<1 x double>`, which is MEMORY. So these records are now callable on Tier 2 with the right statement.
  - A 16-byte vector is one SSE register (SSE, SSEUP), which no call statement states. That record is the new kind `:unstated`, which `sysv_trap_reason` refuses on SysV.
  - Over 16 bytes, a record that is one vector of its own size goes in a YMM register when the callee was built for AVX. The metadata does not say whether it was, so that record is `:unknown`.
  - `thunk_crossings` refuses a bare vector argument or return on every host.
  - GeneratorC refuses (`vector_offenders`, one verdict for the plain and `[wrap.varargs]` paths):
    - a vector return, on both conventions;
    - on SysV, a bare vector argument, and a record whose class differs from ccall's lane-by-lane reading of its `NTuple` stand-in (`FunctionGen.sysv_vector_misread`, `sysv_record_abi(…; vectors = false)`).

    `{<2 x float>}` and `{<2 x float>; int}` classify the same both ways and stay callable.
  - The SysV oracle (`jlcs_abi_oracle_sysv`) takes a `vector` type.
- **Metadata from before `vector_size` fails safe.** A re-wrap without a rebuild reads no key, and missing used to mean "not a vector". So the `float[4]` return was still emitted and the wrapper still failed to load.
  - A parameter or return spelled as an array can only be a vector: C and C++ never pass or return an array by value, and DWARF gives a parameter declared as one its pointer type. `FunctionGen.crosses_as_vector` reads that spelling without the key, and `thunk_crossings` and GeneratorC both ask it. Refusing those is exact.
  - A member is not exact. Old metadata gave a vector member an `alignment` equal to its size, and an array type with `aligned` gets the same (cglm's `vec4`, `float[4]` aligned 16), so the two are one shape there. Such a member with no key (`_sysv_vector_unrecorded`) makes its record `:unknown` on SysV, and the trap says to rebuild. The parser now writes `vector_size: null` on that array, so a rebuilt `vec4` record classifies as its lanes again. Win64 crosses records by size and asks nothing.
- **Rebuild, then re-wrap.** The fact is in `compilation_metadata.json`.
- **Tests.**
  - `test_simd_vectors.jl` (runtests, no toolchain) parses a vendored GNU objdump dump of a C unit with a vector of each size, an array of vectors, a nested one, an aligned array, a bare argument and a return. It checks:
    - the parser's facts, including the `null` marker;
    - every record's class under both readings, and `sysv_vector_misread`;
    - the Tier 2 refusals in the emitted IR;
    - GeneratorC's output on both conventions, including Win64's aligned return buffer; both wrappers parse;
    - the same dump with every `vector_size` stripped, standing for old metadata.
  - `test_simd_vectors_live.jl` (devtests §12d) builds `test/simd_live_test/` as C and as C++ at -O0 and -O2. A child calls six vector records and bare 8- and 16-byte vectors both ways, with the SSE registers poisoned, and checks values against C. Each host asserts its own convention, so CI's tier2-linux runs the SysV calls.
  - On Windows: 108 pass and 2 `@test_broken`. Those are a bare 8-byte vector argument through Tier 3, which clang passes by reference and ccall by value, and the callee faults. It runs in a child of its own until that refusal is decided.
  - `SAO_CURATED` in `test_sysv_abi_oracle.jl` gains `<1 x float>`, `<2 x int>`, `<8 x char>`, `<1 x double>`, `<2 x float>`, `{<2 x float>; int}` and an aligned `float[4]` record, which agree with LLVM's ABI library and with clang. It also gains `<4 x float>`, which is refused both ways.
  - Each of the seven fixes was neutered in turn, and the test failed each time.
### `nounwind` is read from each IR file's own attribute groups (2026-10-31)

- **Found by the Rust front-end review (PR #59).** `_nounwind_definitions` kept one `#N` → nounwind table for every IR file it read and resolved every definition after reading them all. LLVM numbers attribute groups per module, so with several files the last file's `#0`, `#1`, … decided for all of them. On a Rust crate built with four codegen units, a function that panics was reported `nounwind` over the four files and not over its own.
- **Where it reached the router.** A C++ library whose linked IR is more than one module: `link_optimize_ir`'s per-TU list when llvm-link declines to merge, and a graph library's `linked_ir`. A function declared `noexcept` by bare name whose own group lacks `nounwind` could be confirmed by another file's group, routed to a plain `ccall` (Tier 3), and abort the process on a throw. A function wrongly left out went to Tier 2, which is safe. A library linked from one module, the usual case, is unaffected.
- **Fix.** Groups are resolved in the file that defines them. `_byval_definitions` reads `byval` from the `define` line itself and was not affected.
- **Rebuild, then re-wrap** a C++ package that links from several modules: the routing is in its metadata (delete `.replibuild_cache/project_hash`).
- **Tests.** `test_noexcept_routing.jl` (runtests): a throwing function and a `nounwind` one, each in its own file under the same `#0`, read in both orders. Both orders failed before the fix.

## v4.3.1 (2026-10-31)

**Multi-library projects build and wrap from CMake's own build graph; git
dependencies fetch the submodules they list.** A `[graph]` section takes a
CMake project's targets, flags, defines, include paths and build-time generated
sources from its File API, compiles and links each library with RepliBuild's
own toolchain, and wraps them as one graph module that includes one module per
library, in load order. A git dependency's `submodules` fetches exactly the
listed paths, pinned by the superproject's commit. Also in this release: `[wrap]
shim_defines`; C++ finalizers free what they own; a Tier 2 record holding a
template member keeps its size; Tier 2 on Linux classifies by-value records from
their DWARF facts; Tier 3 places over-aligned by-value records in the slot C
reads; libraries bind their own exports to themselves on Linux; a bare `ingest`
no longer registers; and `clean(toml; deps=false)` keeps the vendored clones.
Some fixes are in what `build` extracts: rebuild, then re-wrap.

### Graph mode end to end: a [graph] section builds, wraps and registers a CMake project's libraries (2026-10-30)

- **What was needed.** CMakeGraph, GraphGenerators and GraphBuild ran only as functions: no TOML key selected them, nothing extracted metadata or wrapped per library, and GraphBuild relinked every library on every call. John's answer to the cross-library design's decision 1 (2026-10-30): a graph is delivered as one graph module.
- **`[graph]`** (`source`, `targets`, `options`, `build_type`; `ConfigurationManager.GraphConfig`, the new `RepliBuildConfig` field `graph`) selects graph mode. `RepliBuild.build` configures the CMake project into `<[paths] build>/cmake` (File API, Ninja), runs the generator steps the selected libraries need, compiles and links them and the shared libraries they link into `<[paths] output>/<target>/lib/`, and runs for each library what `compile_project` runs after its link: `nounwind` and `byval` off its linked IR, `compilation_metadata.json`, `verify_wrap_surface`. All three use the config the library was linked with (`GraphBuild._library_config`, which now also carries `module_name` and `graph`). `RepliBuild.wrap` wraps each library in topological order into a wrapper of the single-library shape, then writes `<output>/<Graph>.jl`, `module <Graph>` including them in that order, so each library's dependencies are open before its `__init__` opens it. `<output>/graph.toml` is the graph's manifest. The section is strict: an unknown key or wrong type is an error, as is `[graph]` with `[ingest]`.
- **Module names** come from one rule (`GraphMode.library_module_names`): `module_name_for(target)`; an `R` in front of a name bound in `Base` or `Core`, or of `Libdl` or `RepliBuild`, which every wrapper names qualified (`Core` → `RCore`); `_2`, `_3`, … on a collision, ignoring case, with the graph module or an earlier library. Measured on Julia 1.13.3: a submodule named `Core`, or named like its parent module, is unreachable (`G.Core` is Julia's `Core`, `Zlib.Zlib` is `Zlib`). The graph module is not renamed: the registry finds its file by that name, so an unusable one is an error that says to set `[wrap] module_name`.
- **Caches.** GraphBuild records a link key per library (`link.key`: every unit's IR by content with its compile key, the link arguments and libraries, the toolchain, the dependencies' link keys; SHA-256 through `_key_feed!`) and does not relink a library whose key is unchanged. A generated source that a step rewrites unchanged recompiles to the same IR and relinks nothing. Graph mode does not re-extract metadata whose `metadata.key` is the library's link key. Still on every build: the configure, every generator step, and the key checks. `build_graph(plan::GraphPlan; …)` builds a plan made beforehand.
- **A moved graph binds its own copies.** On ELF a graph library gets its file name as its soname: without one, a dependent's `DT_NEEDED` matched the copy the wrapper had opened only by path, so the absolute runpath `create_library` writes found the project's copy, and a vendored graph held two copies of a library's state. On Windows a graph library's link_dirs preload opens each dependency where it sits in the graph, relative to the wrapper, before the build-time path, which for a vendored graph was the project's copy (or a load error once the project was deleted). Single-library wrappers are unchanged.
- **Registry.** `register` vendors the graph module, the manifest and each library's `lib/` directory to `builds/<hash>/` (not the IR), and `use(name)` returns the graph module, from the vendored copy once the project is gone. `hash_config` covers every file of the CMake project's tree (not `.git`, not RepliBuild's build, output, cache and `.debug` directories) and both buckets' toolchains: CMake files decide every flag, and a generator step reads files no target lists.
- **Found on the way.** CMake's File API lists a custom command's `<output>.rule` as a generated source, which the Ninja generator never writes, so `run_generators` on a graph `cmake_graph` read refused every project with a custom command. `requested_sources` now asks for the output a `.rule` stands for; for a custom target's header it is that header's only spelling. Graph mode asks the generators only for what the selected libraries' scope lists (`GraphBuild.scope_ids`).
- **`clean`** removes the cmake tree and the output directory (never one holding the TOML or the CMake project), `info` lists each library and its module, and `discover(force=true)` keeps the whole `[graph]` section.
- **Not done.** Cross-library type identity: each wrapper still emits every type its DWARF holds. Other `[wrap]`, `[compile]` and `[types]` keys per library. A project-level fast path. Metadata extraction runs one library at a time. A `[graph] source` taken from a `[dependencies]` git checkout (ROOT will need one). A library's module name asks the running Julia what `Base` and `Core` bind, so a target name only one Julia release binds is renamed on that release alone. `hash_config` reads every file of the CMake tree on each `use`.
- **Tests.** `test_graph_mode.jl` (runtests): the section's parsing, defaults, refusals, `save_config` round trip and preservation; the module-name rule (Base/Core names, the wrapper qualifiers, digits, collisions, case, order); the graph module's text (load order on a graph whose sorted order differs, parses, nothing machine-specific); one config per library; link-key inputs and the cached-link conditions; `scope_ids` and the generator graph, `.rule` requests; `[graph] targets` checks; the registry's input files, vendored paths and completeness; `describe`; the Windows preload text for a graph library next to a single library's. `test_graph_mode_live.jl` (devtests §22) builds `test/graph_mode_test/` (C `cbase`, C `Core` linking it with a generated header, C++ `cxxlib` linking Core, an unselected `extra`, an executable) through `build`/`wrap` only; in a child, every library sees one copy of cbase's counter and `cxx_total` calls across both boundaries; an unchanged rebuild relinks and re-extracts nothing, and an edit to cxxlib relinks cxxlib alone; `register` vendors the graph and `use` loads it, again after `clean` and with the project deleted.

### The build-graph contract (2026-10-30)

- **Needed.** A multi-library project (CERN ROOT is the motivating case) is a graph of targets its own build system already resolved. The File API reader, the build-time generator step and the executor were written in parallel against one description of that graph.
- **`RepliBuild.BuildGraph`** holds `TargetGraph(source_dir, build_dir, targets)`. Each `GraphTarget` has an id, a name, a kind (`:shared`, `:static`, `:object`, `:module`, `:executable`, `:utility`, `:interface`), its sources (`GraphSource`: path, compile-group index or 0 when not compiled, `generated`), its compile groups (`CompileGroup`: language, flags, defines, `IncludeDir`s), dependencies, link libraries and artifacts. Construction checks the kind and every source's group index. `topological_order` puts dependencies first and breaks ties by sorted id, so the order never follows a Dict's; an unknown dependency, a duplicate id or a cycle is an error that names the targets. The module runs no tool.
- **Tests.** `test_build_graph.jl` (runtests) on hand-built graphs.

### The build graph read from CMake's File API (2026-10-30)

- **Needed.** Graph mode compiles every target of a multi-library project itself, but takes the graph from what the project's own CMake resolved: targets, per-target compile groups with inherited usage requirements, dependencies, generated sources and link inputs. compile_commands.json cannot carry most of it (curl's `libcurl_shared` compiles two files and links ~190 objects of `libcurl_object`, which is why `SysConfigGen._object_library_hint` exists).
- **Change.** `RepliBuild.CMakeGraph`: `cmake_graph` writes a `codemodel-v2` query into the build directory and runs a configure-only cmake in the toolchain environment (as `SysConfigGen.cmake_probe` does; that module is unchanged). `read_cmake_graph` reads the reply into a `BuildGraph.TargetGraph`:
  - the current index (an `error-*` index newer than it is an error);
  - the one configuration (several, as a multi-config generator writes, is an error that names them unless `config` picks one);
  - each target's kind, sources (group index + 1, 0 when not compiled; `isGenerated` kept), compile groups, dependencies, the `libraries` link arguments that are not another target's artifact, and artifacts.

  Every path is absolute, `/`-separated and lexically normalised: an object library's artifact is spelled `…/helpers.dir/./x.c.obj` and its consumer's source `…/helpers.dir/x.c.obj`. `dependencies` is stored sorted, because CMake's order for it moved between two configures of one project.
- **Command fragments are not arguments.** `-O3 -DNDEBUG` (`CMAKE_<LANG>_FLAGS_<CONFIG>`) is one compile fragment, and `CMAKE_<LANG>_STANDARD_LIBRARIES` is one link fragment of ten `-l` flags on MinGW. The contract's `flags` and `link_libraries` hold arguments, so each fragment is split by the rules of the shell that runs the build (Windows command-line rules on a Windows host except under MSYS/Unix Makefiles, POSIX shell rules elsewhere), in order, never joined with a neighbour. A Windows fragment can carry a backslashed path (curl's `libcurl.def`), which a POSIX split would eat.
- **Not changed.** The contract. The reply's `libraryPath` and `flags` link roles, `languageStandard`, `sysroot`, `precompileHeaders`, source groups and the 2.9+ dependency splits are not read (the contract has no field for them). The codemodel carries no custom-command lines at all.
- **Tests.** `test_cmake_graph.jl` (runtests, no toolchain) reads vendored replies of a fixture project (a PUBLIC include inherited through a link edge, a private define, an OBJECT library, a custom-command source and a custom-target header, a non-target link library) and of libcurl at the Hub's pinned commit. It also drives both splitters with both spellings, and checks path normalisation, configuration choice and failed-reply errors. `test/tools/gen_cmake_graph_fixtures.jl` regenerates the fixtures; it refuses to write one that does not read back exactly as the live reply, keeps a machine path, or no longer shows the shapes the test asserts on.

### Build-time generators of a graph run from a narrowed ninja manifest (2026-10-30)

- **Needed.** A graph's sources marked `generated` (rootcling dictionaries, moc, protoc, a header a script prints) must exist before the executor compiles, and they come from steps of the project's own build. cmake's Ninja generator gives every custom command of a target an order-only input on the full artifact of every target that target depends on, so `ninja <output>` and `cmake --build --target <utility>` compile and link those libraries first (`build gen.h: CUSTOM_COMMAND gen.h.in || libbase.dll`, cmake 4.4.5, ninja 1.13.2). A tool the project compiles is recorded the same way, as an order-only input on the executable.
- **Change.** `GraphGenerators.run_generators(g)` reads the build tree's ninja graph through ninja's tools (`-t targets`, `-t query`, `-t commands -s`), walks it from the generated sources, and runs the steps that write them from a narrowed manifest (`CMakeFiles/replibuild_generators/generators.ninja`). Those are the build's own commands, run by the configured ninja from the build tree, with the inputs each step declares and without order-only inputs on library artifacts. `plan_generators` answers without running.
  - Before anything runs it refuses with `GeneratorNeedsCompile`, naming the target, when a step declares a compile or link output (`:input`), depends on an executable (`:tool`, rootcling's shape), or names a library in its command (`:named`).
  - `GeneratedSourceUnwritten` when no step writes a missing file; `GeneratorStepFailed` when a step fails.
  - Every step runs on every call (the manifest carries no depfiles). `GeneratorRun.ran` comes from ninja's log.
- **libpng.** 1.6.59's `pnglibconf.h` (awk, `cc -E`, awk; the limit SysConfigGen names) is written by three steps with nothing compiled. Its `#define`s match `pnglibconf.h.prebuilt` except `PNG_ZLIB_VERNUM`, which the generated header reads from the `zlib.h` the preprocessor saw. The `cc -E` is the compiler the configure chose, not RepliBuild's.
- **Not changed.** The contract. Only `-G Ninja` build trees are supported (Makefiles and Ninja Multi-Config are refused). A compile inside a script step is not seen as one.
- **Tests.** `test_graph_generators.jl` (runtests) drives a fake of ninja's tools: request and step order, dropped ordering, each refusal, the parsers on ninja 1.13 text, manifest escaping. `test_graph_generators_live.jl` (devtests §21) configures `test/graph_generators_test/` with Ninja and checks the files are written, nothing is compiled, the project's own ninja log is never created, and the tool step is refused.

### The graph executor compiles and links a multi-library project (2026-10-30)

- **Needed.** A project of several libraries has a build graph its own build system resolved: targets, the sources each compiles under which flags, defines and include path, and the order. RepliBuild built one library from one flag set, so it could not compile such a project without flattening it.
- **`RepliBuild.GraphBuild`** compiles every translation unit of a `BuildGraph.TargetGraph` under its own source's compile group and links one library per `:shared` or `:module` target into `<out>/<name>/lib/lib<name>.<dlext>`, in `topological_order`. It goes through `Compiler`'s per-file IR cache, `link_optimize_ir` and `create_library`. `plan_graph(g, out)` decides everything without running a tool; `build_graph(g, out; only)` runs it and returns one `TargetResult` per target. Each library directory also holds `graph_target.toml` (sources, include path, defines, bucket, linked IR and dependencies), which is what metadata extraction needs to take the library on alone.
- **Target kinds.**
  - An `:object` target's IR folds into the libraries that link its objects; CMake lists the object files as the consumer's sources.
  - A `:static` target is folded, not archived, so each library is one IR module whose `nounwind`/`byval` facts and DWARF cover everything it exports. The whole static target lands in each library that folds it. A static target behind a shared dependency is not folded again: the File API lists dependencies transitively, and without that rule every library would carry a copy of what its shared dependencies fold. A static target no library folds is a library itself.
  - A library links against every `:shared` target it reaches, deps first: `-L`/`-l` and rpaths (`$ORIGIN`-relative too) on ELF, an import library and preloaded DLLs on PE.
  - `:module`, `:executable` and `:utility` dependencies only order the build; executables and utilities are not built.
- **One LLVM per module.** A library is in the C bucket only when every translation unit in it, folded ones included, is C. An object or static target folded into libraries of both buckets is compiled once for each. Every unit gets `-g` and, off Windows, `-fPIC` when the group's own flags do not end there, and `-x` from the group's language. Compiles run in parallel across every thread; libraries that do not depend on each other link in parallel.
- **Refused before anything runs:** a target whose generated sources (compiled units, or headers it lists) do not exist yet, named per target; a source in a language other than C and C++ (RC version resources are left out and listed); a library with no translation unit; target names that are not one directory each on a case-folding file system.
- **`Compiler`.** `create_library` takes `extra_link_args`, `_toolchain_identity` takes a bucket, and `compute_compile_fingerprint`'s header walk is now `_feed_include_headers!`. Existing builds are unchanged.
- **Not done.** Wrapping and a TOML key for graph mode. A link cache: every library relinks, though compiles are cached. Assembly sources, precompiled headers, and prebuilt objects listed as sources. Tier 1: LTO bitcode and static promotion are off.
- **Tests.** `test_graph_build.jl` (runtests) plans hand-built graphs: per-group arguments, the `-g`/`-fPIC` rules, the bucket, object folding once per bucket, static folding and standalone static libraries, File API-shaped transitive dependencies with object artifacts, link order and inputs on ELF and PE, `only`, independence from listing order, the refusals, the link config and the compile fingerprint. `test_graph_build_live.jl` (devtests §20) builds `graph_build_test/`: C++ `alpha`, and `beta` linked against it with an object target folded in, each source `#error`ing on another target's define. It calls `beta_combine` across the library boundary in a child process. An unchanged rebuild compiles nothing, and changing beta's define recompiles beta's unit alone. It then builds two C libraries in the C bucket, whose linked module carries the JLL clang's producer.

### Git dependencies fetch the submodules they list (2026-10-30)

- **A superproject came back empty.** `_clone_dep` ran a plain `git clone`, so `boostorg/boost` cloned as an almost empty tree: its libraries are submodules, about 170 of them. Each Boost library that stands alone had to be a dependency of its own (Boost.Math with `BOOST_MATH_STANDALONE`).
- **New key.** `[dependencies.<n>] submodules = ["libs/math", "libs/config"]` (git only) fetches exactly those paths with `git submodule update --init --checkout --force --depth 1 -- <paths>`. The fetch runs after the superproject's checkout and its `commit` check, never recursively. If the key is absent or empty, the dependency is the plain clone it was. `--checkout` overrides a `.gitmodules` `update = none|merge|rebase`, which upstream controls.
- **The superproject's pin covers its submodules.** Its tree records each submodule's commit as a gitlink, so `commit` pins them too.
  - `_verify_dep_pin` checks each listed submodule's HEAD against its gitlink (`git ls-tree HEAD`) on every path, the cache hit included. A submodule off its recorded commit, or not fetched, is a hard error. Superproject drift still re-resolves with a warning.
  - A listed path where the superproject records no submodule is a hard error before any fetch. Without that check, a failed `git submodule update` would read as a failed clone and resolve the dependency to nothing.
  - The marker records the fetched list (`submodules=`). A changed list re-resolves as a tag change does. A marker from before has no such line and reads as none.
  - A re-checkout fetches the submodules again, since `git checkout` moves the gitlinks but not the submodules' working trees.
- **Each fetched submodule is one more source root of the same dependency.** It gets the same include heuristic (the root, `include/`, `src/`), the same walk with the same skipped directories, and the dependency's `exclude`, matched against the path relative to the dependency's root (`libs/math/…`). It is still one flat source list and one include path compiled into one library.
  - A directory with its own `.git` is no longer walked as part of the root around it. So a submodule dropped from the list contributes nothing, although its checkout stays in the cache.
  - A clone without fetched submodules has no nested `.git`, so existing git dependencies resolve the same sources.
- **Entries are validated at load.** Each must be a relative, `/`-separated path of letters, digits, `.`, `_`, `+` and `-`, with no `.`, `..` or empty component and no leading `-`. `submodules` on a dependency that is not `type = "git"` is an error. Entries are sorted and deduplicated.
- **`discover(force=true)` deleted every `[dependencies]` entry**, not only this key: `generate_config` emits none, and the table was not preserved. config.md said so, while `save_config`'s comment assumed the pin round-tripped through it. `PRESERVED_TOML_KEYS` gains `("dependencies", "*")`, which keeps each entry whole; `_collect_preserved_sections` reads `"*"` as every key of the section.
- **Not changed.**
  - The superproject is still cloned in full. config.md's `tag` row said a tag made the clone shallow; corrected.
  - A submodule's own submodules are not fetched.
  - There are no per-submodule flags or targets.
- **Tests.** `test_dep_submodules.jl` (runtests; git only, no network) builds a superproject over `file://` with three submodules: one marked `update = none` in `.gitmodules`, and one whose recorded commit is behind its tip. It checks:
  - only the listed ones are fetched, at the recorded commit;
  - their sources and `include/` dirs reach the resolved config, and `exclude` hits by the dependency-relative path;
  - an unlisted and a delisted submodule contribute nothing;
  - adding to the list fetches;
  - a tag bump moves a submodule to the new recorded commit;
  - a submodule moved off its commit fails;
  - a listed path that is absent or a plain directory fails and leaves no clone;
  - a marker from before reads as none;
  - 18 bad entries are refused at load;
  - `save_config` and `discover(force=true)` keep the key.

### Cross-library types: design (2026-10-30)

- **Found:** in a multi-library graph, each wrapper emits every type its own DWARF holds.
  - B's wrapper declares a second Julia type for every type of A it touches.
  - That type is empty when clang homed A's class in A (vtable and constructor homing, measured on clang 23.1.4).
  - So A's `Managed` objects, by-value records and enums cannot be passed to B's functions. Raw pointers can.
  - B's derived classes lose A's base fields, and B's Tier-2 by-value crossings of A's classes trap.
  - Inline functions from A's headers are wrapped by both, and the two thunks share one name in JITManager's cache.
- **Design:** `docs/updates/CROSS_LIBRARY_TYPES.md`.
  - Recommends that B import the types A owns.
  - Ownership comes from `BuildGraph.topological_order` and each wrapper's emitted-type manifest.
  - The identity check uses a new `scopes` metadata fact plus `_layout_signature`.
  - Delivery is submodules of one generated graph module (`const X = ..A.X`).
  - Rejects one module for all libraries, and a shared types module.
- **Not changed:** no code; the implementation waits on John's approval of the design.
- **Tests:** none. The doc's section 7 is the test plan for the implementation.

### CERN ROOT measured as a graph-mode target (2026-10-30)

- **`docs/updates/ROOT_RECON.md`** measures ROOT v6-40-04 (`-Dminimal=ON`, Ninja, clang 23.1.4, Ubuntu 24.04, 4 cores) through the CMake File API. The build has 3,365 compiles, and 2,364 of them are ROOT's bundled LLVM 20 and Clang. `--target rootcling` takes 31.9 min and 1.02 GB; the whole minimal build takes 34.1 min and 1.29 GB from scratch.
- **Every ROOT library waits on ROOT's own interpreter.** Core's dictionary comes from `rootcling_stage1`, which links the bundled LLVM/Clang/cling, and every other dictionary comes from `rootcling`, which links libCling. A system LLVM must be exactly 20.1.x (19.1.1 is refused at configure), and Clang is always ROOT's patched copy. The generator closure is therefore handed to ROOT's build as `--target rootcling`, and RepliBuild compiles the libraries it wraps.
- **Dictionaries follow the library graph.** A dictionary's real inputs are its headers and its dependencies' `.pcm` files. The dependency `.so` files Ninja lists only set the order: under `strace`, rootcling never opens them, and a replayed command reproduced `G__Hist.cxx`. The File API marks dictionaries `isGenerated` without their commands.
- **Windows is out for ROOT.** ROOT builds with MSVC only: its CMake stops on MSYS2 CLANG64, and cling's Windows code assumes Visual Studio.
- Docs only; nothing in `src/` or `test/` changed.

### A record holding a template keeps its size in Tier 2 (2026-10-30)

- **A by-value Tier-2 return lost every member after a template-typed one, with no error.** Found on Windows with a probe library for `std::array` and `std::pair`: `Holder { std::array<int, 3> xs; std::pair<int, float> kv; int tag; }` returned by value gave `tag = 0` where the callee wrote 7, and `H2 { Vec<int, 3> a; int tag; }`, whose template is the project's own, gave 0 where it wrote 9. Every function taking these by reference, and `Vec<int, 3>` on its own, were right.
- **Cause.** StructGen spelled each member's type with `map_cpp_type`, which names a record only when the spelling is a bare identifier, answers `!llvm.ptr` for anything else, and takes its pointer branch on any `*`, including one inside template arguments (`pair<int*, int>`). The member's DWARF size reached `_resolve_struct_member_type` as `fallback_size`, but that function rewrites only `!llvm.struct<"…">`, so the size never applied: `H2` was emitted as `[!llvm.ptr, i32]` (12 bytes against C's 16) and `Holder` as 20 against 24, with `tag` four bytes early in the thunk's body. The callee's return buffer is sized from the same body. FunctionGen already finds a template record for a parameter or return through `_table_entry`; members had no such path.
- **Fix.** `StructGen._member_mlir_type` spells the member at all four of StructGen's member sites (the packed literal, `_dwarf_struct_align`, `_sized_member_types` and the alias dependency walk). A template instantiation held by value is the named ref, which resolves to its definition, to its alias, or, for a type the provenance gate dropped, to a byte region of the member's DWARF size; an array of them is an array of that ref. Record, pointer, reference and function are told apart outside the template arguments, so `pair<int*, int>` is a record and `Vec<int, 3>*` a pointer. The dependency walk no longer skips every spelling with a `*` in it, which would have left a non-packed template's alias unordered. `map_cpp_type` is unchanged: in a function signature, a bare ref to a record the table lacks is a parse error.
- **An array of records the table lacks held one byte per record.** `_resolve_struct_member_type`'s array branch resolved the element with no fallback size, so an unknown element became `!llvm.array<1 x i8>` and `Foo[2]` held 2 bytes. Each element now gets its share of the member's DWARF size.
- **Not changed.** A `std::array` or `std::pair` by value is still an ABI Safety Trap: the provenance gate keeps libc++ records out of `struct_definitions` (the roadmap entry on by-value toolchain types), and the trap says the layout is not in the library's DWARF when the gate dropped it. `generate_type_info_ir` still spells a class member through `map_cpp_type`, so a template member reads `!llvm.ptr` in that class's `jlcs.type_info`.
- **Tests.** `test_template_members.jl` (runtests) measures the emitted bodies with no toolchain: a project template member, libc++ `array`/`pair` members with no table entry, `pair<int*, int>`, arrays of records the table lacks (template, plain name, two dimensions), a pointer to a template staying a pointer, and a non-packed template's alias defined before its user. With `_member_mlir_type` reduced to `map_cpp_type`, 25 of its 36 assertions fail; with the element fallback removed, 6. The probe library (outside the tree) passes every call that is not a trap after the fix: `holder_make`, `holder_sum` and `h2_make` return what C wrote.

### The user manual says what RepliBuild does (2026-10-26)

- **Found by doing what it says.** The manual's steps were run on a one-file C library and a one-file C++ library (discover, build, wrap, call, register, `use`, unregister, clean), and every claim checked against the source. Most held; these did not, and are fixed in the docs only.
- **Install.** The Ubuntu lines were "what the Tier 2 Linux CI job installs" and installed LLVM 21; CI installs 22 and 23, and those are now what the page recommends, with 21 named as the floor. git is a requirement for git dependencies (RepliBuild runs the `git` command, and `check_environment()` does not look for it); on Windows it has to be on the Windows `PATH`. Home and the README say that every machine running a C++ wrapper needs the LLVM/MLIR and the dialect, and that RepliBuild is not a JLL/BinaryBuilder replacement.
- **Wrap a library** is a loop now: discover, build, wrap, look at what you got (a new section: the output, withheld names, empty structs, missing functions, Safety Trap stubs), edit, build again. It says that `discover` writes a debug build (no `-O`, `optimization_level = "0"`) and sections that do nothing, lists every key `force=true` keeps (it missed six), says the one-shot call adds a package to `@v1.x` and how to avoid that, and that a rebuild on Windows cannot replace a DLL a session has loaded.
- **Edit the TOML.** `[wrap.varargs] proven_at` is documented: the warning on every wrap without it, how it is checked, and that a project with no pinned dependency cannot set it. Each varargs overload is its own function named after its types (`f_Cint`), a value macro is a function of no arguments, `[wrap] headers` has a row, `language = "rust"` is gone (that generator was deleted, and the value is not checked: anything but `"c"` is C++), and `link_dirs` adds an rpath, or on Windows a DLL preload. Internals said the Clang.jl header walk recovers macro definitions; it reads enums and callback typedefs (`_extract_enums_via_ast!`, and the `constants` it returns stay empty), so a macro reaches a wrapper only through `[wrap.macros]`. `shim_headers` does nothing without `[wrap.macros]` or `shim_defines`: no shim file is written.
- **Call a wrapper.** A C wrapper's field structs have no `setproperty`; union and bitfield accessors are named, per generator; names that would shadow Base are withheld from `export`; a `_ptr` result goes to a free function as `Ptr{Cvoid}(p)`; single inheritance has no `_as_` helper; `STRUCT_SIZES` and `STRUCT_OFFSETS` are listed.
- **Header-only libraries** have a section in Wrap a library. RepliBuild wraps only what was compiled, and the manual never said so: a header-only library has no sources, so `build` fails, and a header's inline functions are absent with no error. The section says what to add for each kind of header: `[wrap] shim_defines`, or a two-line implementation file, for an stb-style implementation section (the macro defined in one place and not in `[compile] flags`, which reaches the shim file too and gives every function two definitions; `shim_defines` is the entry below); `[wrap.macros]` entries for `static inline` C functions, since the shim calls them the way it calls a macro, and with no other source the shim file is the whole build; a declaration without `inline` for a C `inline` function; and a C++ keep file that takes each inline function's address, explicitly instantiates templates, and calls constructors and destructors from a function under `#pragma clang optimize off` (without it `-O2` inlines them and drops them). Each recipe was built, wrapped and called on a scratch header-only C and C++ library on Windows, at `-O0` and `-O2`, including a header-only git dependency whose keep file lives in the package folder. config.md §2 and §2.1–§2.2, Ship a package and Troubleshooting point to it, and Call a wrapper says that a namespace and template arguments are part of a C++ name. It also names the two limits a Boost build hits first, both found on Linux on 2026-10-25 and recorded until now only in CLAUDE.md: a git dependency comes without its submodules, so `boostorg/boost` is an empty tree and each Boost library that stands alone is a dependency of its own (Boost.Math with `BOOST_MATH_STANDALONE`); and a template instantiation's Julia name carries every template argument with no rename key yet (Boost.Math's `pdf` is over 600 characters).
- **The REPL loop is written down.** Registry says that `use` after an edit rebuilds, vendors and returns a new module in the same session, that a module you already hold keeps its own build, and that including the project's own wrapper cannot iterate (Windows will not replace a loaded library); the header-only section shows the loop. Run in one session on Windows: a C header grew from `shim_defines` alone to two macro entries over three `use` calls (about 2.5 s each after an edit), a C++ header the same way (3.2 s), and each earlier module still called its own build.
- **Ship a package.** The constructor example calls `b2World_b2World` instead of a mangled symbol, the "warm the thunk" advice names the internal call BoxWorld uses (there is no public one), and `scaffold_package` has a section: what it writes, and what to change in its template before the first `Pkg.build`.
- **Troubleshooting, Registry, Changelog.** New rows for the unversioned varargs warning, a `Cstring` or struct value given to a pointer parameter, a withheld name, a Windows rebuild or `unregister` while the library is loaded, and an edit the per-file IR cache misses when the clock went back. The Changelog page has an Unreleased section, since the manual documents `clean(toml; deps=false)` and other changes 4.3.0 does not have.
- **Found and left for an engine change.** `discover` writes the inert sections; `proven_at` cannot be set without a pinned dependency, so its warning cannot be silenced; the generated callback docstring's `@cfunction` example ends in a stray ` Ptr{Cvoid}` and its heading renders as code (`_param_docs!`); `scaffold_package`'s template turns `enable_lto` on and nests the wrapper module inside the package's; the install hints `check_environment()` and `build.sh` print name LLVM 21; a factory struct's constructors take their C types exactly (`Widget(Cint(7))`); C and C++ wrappers name union and bitfield accessors differently; `discover` picks the language from source files only, so a folder of C++ headers gets `language = "c"` and C flags; a C build's in-process link failure does not say why (`_link_ir_libllvm` logs the LLVM error at `@debug`) and suggests `[link] fallback = true`, which cannot help a duplicate definition; on Windows, `[compile] visibility = "hidden"` on a library with no `dllexport` annotations exports the statically linked mingw CRT, and the wrapper binds `DllMain`, `abort`, `memcpy` and 17 more as zero-argument `Cint` functions; each `use` after an edit vendors a new build under `~/.replibuild/builds/` and nothing prunes the superseded ones (`unregister` removes only the entry's current build).

### `[wrap] shim_defines` builds a header's implementation from the TOML (2026-10-26)

- **A single-header library needed a file of its own, or a workaround with two traps.** An stb-style header compiles its implementation only where a macro such as `STB_IMAGE_IMPLEMENTATION` is defined. From the TOML alone that took a `-D` in `[compile] flags` plus a `[wrap.macros]` entry, because `generate_macro_shims` wrote the shim file only for macros: with no entry the build had no source and stopped at "Compilation produced no library". The `-D` then reached every file the build compiles, so a library source that included the same header defined every function a second time and the link failed. And `discover(force=true)` rewrites `[compile] flags`, so the define vanished; the next build had no implementation, and its functions left the wrapper with no error. Found while documenting header-only libraries.
- **`[wrap] shim_defines`** (`["STB_IMAGE_IMPLEMENTATION"]`, or `NAME=VALUE`) is written as `#define` lines at the top of the shim file, before its `#include`s, and in no other file. The file is written when `macros` or `shim_defines` has entries, so `shim_headers` plus `shim_defines` puts the implementation in the library on the first build, and the first wrap binds it. A bare `NAME` is `1`, as `-DNAME` is. An entry that is not one macro definition on one line is a load error, since it is pasted into C and a dropped define fails silently; so is `shim_defines` without `shim_headers`. `discover(force=true)` keeps the key. The shim header guard now runs for a defines-only file too, since a system copy of the header would build that copy's implementation. With no macros the file has no `RB_SHIM_EXPORT` functions, so on Windows the auto-export default publishes the implementation.
- **Tests.** `test_shim_defines.jl` (runtests): the file written with defines alone (defines before includes, no shim functions) and with macros, no file with neither, the `#define` spelling, seven refused entries and the missing `shim_headers`, the `save_config` round trip, and the guard on a defines-only file. `test_toml_preservation.jl` keeps the key. `test_shim_defines_live.jl` (devtests §7f) builds `shim_defines_test/stbish.h` with no source and no macro entry and calls its implementation in a child process; builds it again beside a library source that includes the header, which links against the one implementation; and shows the same project with the `-D` in `[compile] flags` failing the link. Each part neutered alone fails them: no `#define` written (3 unit, 4 live: the TOML-only build succeeds and its functions are missing), the old macros-only gate (4 unit, 1 live), the old guard gate (2), the preserved key removed (2), validation off (6).

### `ingest` registers the way `discover` does (2026-10-26)

- **A bare `ingest` built, wrapped and changed the user's Julia environment.** `ingest` defaulted `register=true` and called `PackageRegistry.register` right after writing the TOML, before its own `build`/`wrap`, inside a `try` that logged failures at `@debug`. Since 4.3.0 `register` builds and wraps in place, vendors to `~/.replibuild/builds/<hash>/` and adds a package to `@v#.#`, so `ingest(lib; headers=…)` with the default `build=false` did all of that, and a failure (a library without DWARF, say) left a registry entry and said nothing. The comment claimed this mirrored `discover`, which registers only with `build=true, wrap=true`. Found in a walkthrough of the user docs.
- **Now `discover`'s rule.** A bare call writes the TOML and nothing else; `build=true, wrap=true` calls `register`, which builds, wraps, and then vendors; `register=false` builds and wraps only. A registration failure is thrown. The docstring and the Ingest sections of `guide.md` and `api.md` say so.
- **Tests.** `test_ingest.jl` (runtests), with `REPLIBUILD_HOME` in a temp dir and `REPLIBUILD_JULIA_ENV=none`: a default call leaves the registry empty and builds nothing, and with the registry home blocked by a file, `build=true, wrap=true` throws the registry's `IOError` instead of reaching the build. With the old tail restored both fail (an entry `fake` is registered; the build's `ErrorException` is thrown instead). devtests' ingest block: `build=true, wrap=true` on the c_test library leaves an entry with a vendored wrapper and no Julia environment.

### A C++ finalizer frees what it owns (2026-10-26)

- **The struct a factory function makes leaked every object.** GeneratorCpp turns a class with a factory (`Rect* make_rect(double, double)`) into a `mutable struct Rect` whose GC finalizer frees the pointer. With no library deleter function the finalizer was the class's destructor, called by its Julia name `Rect_destroy_Rect`, which the deleting destructor (D0) and the destructors that only end the object's lifetime (D1, D2) all share; dedup keeps the last definition, D2, so the object's storage was never freed. Found running the user manual's steps on a scratch library, 2026-10-26. No Hub wrapper had such a struct.
- **85 `Managed*` types in the Hub leaked the same way** (imgui 66, box2d 10, fmt 5, pugixml 3, tinyxml2 1). A `Managed<X>` took the first destructor in metadata order, D0 when the class has one. A class without a virtual destructor has no D0, so its finalizer ran D2.
- **A method whose one parameter is `this` was taken for a deleter by its name.** The scan matched any one-parameter function named delete, destroy or free. imgui's `ImDrawList::_ClearFreeMemory()`, `ImDrawListSplitter::ClearFreeMemory()`, `ImGuiInputTextState::ClearFreeMemory()`, `ImTextureData::DestroyPixels()` and two `ImVector<…>::clear_delete()`, and pugixml's `xml_document::_destroy()`, free buffers or elements and leave the object allocated: seven more leaking `Managed*` types.
- **A factory's name invented its class.** The class was read off the name before the return type, so `Rect* make_rect_nx(...)` made a struct `RectNx`, which C++ does not have, and a name naming an unrelated class gave the object that class's finalizer.
- **One deleter per class.** It is the library's deleter function for the class, else the class's D0 by its `D0Ev` mangling, never by metadata order. A deleter function has no receiver by `FunctionGen._has_receiver`, so a static member qualifies: tinyxml2's `XMLNode::DeleteNode(XMLNode*)` and `XMLElement::DeleteAttribute(XMLAttribute*)` return objects to tinyxml2's pools and stay its deleters, as does pugixml's `xpath_variable_set::_destroy(xpath_variable*)`. It takes one `X*` and is named delete, destroy or free; several match, the smallest mangled name. Both finalizers call the deleter by its mangled symbol.
- **A class with neither has no `Managed<X>` and no `<f>_safe`** (John's call). Run on the Hub's own metadata, the patched generator emits 26 of box2d's 36 `Managed*` types, fmt 2 of 7, imgui 3 of 74, pugixml 6 of 10 and tinyxml2 9 of 10: 91 gone when those wrappers are regenerated, which no Hub test or example uses. `ManagedImGuiContext` now calls `ImGui::DestroyContext(ImGuiContext*)` instead of D2, and llamacpp's 17, all deleter functions, are unchanged.
- **A factory makes the class its pointer return names**, or the class its name names when that class derives from the returned one (`create_circle()` returning `Shape*`). Its struct's finalizer is the library's deleter function for the class or for the returned type, else the class's D0 when no class in the library derives from it, since D0 is called directly and would skip a subclass's destructor. A class with neither keeps its raw bindings. Two factories with one Julia signature give one constructor, as before.
- **Not changed.** The factory struct still takes the class's name in place of its layout struct (John's call), and its constructors take their C types exactly (`Widget(Cint(7))`). `<f>_safe` still wraps whatever a `noexcept` function returns: ownership is not in DWARF, so a function returning a pointer the library keeps (`GetShape()`) must not go through it, and `Managed<X>`'s D0 is called directly, so the object must be an `X`, not a subclass; docs/src/calling.md says both. The name match still takes `ImFontAtlasBuildDestroy(ImFontAtlas*)` for imgui's atlas deleter, and it frees the atlas's builder, not the atlas.
- **Tests.** `test_cpp_finalizers.jl` (runtests) runs the generator on metadata with each shape: D2 listed before D0, a class with no D0 and no deleter function, a deleter function listed after the destructor, a method named `FreeMemory` whose one parameter is `this`, a static member deleter beside a D0, factories named for no class, for an unrelated class and for a subclass, and a factory for a class with a subclass. Removing the D0 filter, the receiver gate, the name check or the subclass rule fails 2, 2, 5 and 2 of its 28 assertions, and gating on `is_method` instead of the receiver fails 1. `test_cpp_finalizers_live.jl` (devtests) builds `finalizer_test`, whose deleting destructors count the storage they free, and in a child process collects 20 factory-made `Rect`s and ten each of `Widget`s and three `Managed` types; every destructor body that ran also freed its object, and the static deleter ran. Generated by the unpatched generator, the same wrapper's `Rect`s ran 20 destructor bodies and freed nothing. The classes of `test_emission_determinism.jl` and `determinism_test` that give the Managed blocks an order to keep now have deleting destructors.

### `surface_types_only` reaches a template-spelled record (2026-10-25)

- **A record keyed with its template arguments was unreachable from every signature that names it.** `_surface_type_keys` matched a spelling whole or by identifier token. A template instantiation's key keeps its arguments (`normal_distribution<double, boost::math::policies::policy<…> >`), so no token equals it, and a signature never spells it whole: boostmath's `pdf`/`cdf`/`quantile` take their distribution as `const T<…>&` (`Ref{T<…>}`), its constructors and accessors as `T<…>*`, and its methods record `boost::math::T<…>` as the class. All five distributions were dropped with the internals and emitted as empty structs, with no error; the Hub package kept them through `surface_types_extra`. Found wrapping Boost.Math, 2026-10-25.
- **Every dress is peeled before the lookup.** `_surface_core_spellings` takes a spelling to its fixed point under one removal at a time: `Ptr{…}`/`Ref{…}`/`NTuple{N, …}` unwrapped, a leading `const`/`volatile`/`struct`/`class`/`union`/`enum` cut, a trailing `*`, `&`, `&&`, `const`, `volatile` or `[N]` cut, and the leading scope cut at depth 0 of the template arguments (`_cpp_innermost_scope`, so an argument's own `ns::` stays, as the key carries it). Each form is tried as a key, bare and under `__enum__`; the token walk is unchanged, so nothing reachable before is lost. On boostmath's metadata the filter now keeps the five distributions with no keep-pattern (13 of 48 records, the same 13 the pattern list kept).
- **Tests.** `test_surface_types.jl` (runtests): the key is reached from each dress on its own (`const T<…>&` as c_type only, `Ref{T<…>}` as julia_type only, `T<…>*`, `Ptr{T<…>}`, `T<…> const* const` as a return, `NTuple{2, T<…>}`, `ns::T<…>` as the class, `const ns::T<…>&&`), a spelling whose argument lacks the key's `ns::` is not, and a name ending in `const` is not undressed. Reverting `resolve` to the whole-or-token match fails all eight cases.

### `clean(toml; deps=false)` keeps the vendored git clones (2026-10-25)

- `clean` removed `.replibuild_cache/` whole, and DependencyResolver's clones live in its `deps/`, so a Hub `test.jl`, which cleans before it rebuilds, re-cloned its dependency every run: minutes of each boostmath run. `deps=false` removes every other cache entry (the IR cache, the project hash, the slices) and keeps `deps/`, so the next build re-checks each clone's pin marker instead of fetching; with no `deps/` present the cache directory goes as before. The default is unchanged. `test_clean.jl` (runtests).

### Tier 2 classifies a by-value record from its DWARF facts (2026-10-25)

- **Every family the oracle listed was wrong live.** The dialect classified a record for x86-64 SysV from the LLVM body StructGen emitted for it, and a body cannot carry what the convention asks. An explicit pad array is bytes like a field's, so an eightbyte of a float and padding went in a general register: `{float; double}` crossed in RDI and XMM0 where C uses XMM0 and XMM1, and so did `{double; float}`, `{void*; float}`, `{int : 32; float}`, `aligned(16) float`, `_Complex float` and a `{double; float}` nested in a tiled body. A tiled body spells a nested record, an enum or a union's members as bytes, which hid a misaligned field inside: a packed `{char; {short; float}}` and a union holding a packed `{char; int}` went in registers where C uses memory, and abi_fuzz seeds 21 and 22 (`packed {char; {enum}}`) segfaulted on that shape, the callee reading a shifted pointer or writing its result through a shifted register. A bitfield's storage unit sat at its byte offset with its whole type, which read as misaligned where C checks only the bits: `#pragma pack(1) {char; int : 31}` went in memory where C uses one register. `long double` and `_Complex` members were `!llvm.ptr`, so a 16-byte `{long double}` or `{_Complex double}` emitted as 8 bytes. No body says `aligned(16)`, so `__int128` and `aligned(16)` records got 8-aligned byval and sret slots. Run live on Linux (clang 23.1.3, Julia 1.13.2) with the SSE registers poisoned before each call, 12 of 19 records returned garbage at -O0 and -O2; three that passed as arguments did so because Julia's own copy had left the second eightbyte in XMM1.
- **The facts are read on the Julia side and stated on the call.** `FunctionGen.sysv_record_abi` (`src/IRGen/ir_gen/SysVRecordABI.jl`) classifies a record from the metadata: members at their offsets, bitfields by bit range with no alignment check, an unnamed bitfield as padding, nested records and arrays at their real offsets, a union's members at its start, integers, pointers and enums INTEGER, `float`/`double`/`_Float16` SSE, `long double` X87 with X87UP above it, `_Complex` as its two halves, `__int128` as two INTEGER eightbytes; merge as clang's `X86_64ABIInfo` does (equal stays, NO_CLASS yields, MEMORY wins, then INTEGER, an x87 class against another is MEMORY, else SSE), a misaligned field anywhere makes MEMORY, so does more than 16 bytes or an X87UP not under X87. The record's alignment is `DW_AT_alignment` where clang wrote it, else the members' lowered until the layout fits it (a `packed {char; long double}` is 17 bytes, so 16 lowers to 1, as clang says). A typedef'd scalar is read through the member's `julia_type`. The thunk generator states the verdict on every `jlcs.ffe_call`/`jlcs.try_call`: `sysv_args`, one entry per operand, and `sysv_ret`, each `mem:<align>`, `regs:int,sse`, `regs:none,sse` (a low eightbyte of padding, passed nowhere) or `ignore` (a record of padding). A call with no record by value states nothing, so its IR is unchanged.
- **`buildCallShape` acts on the statement under the SysV target.** A stated record takes its class from it: byval and sret slots at the stated alignment (16 for `aligned(16)`, `__int128`, `long double`), the high eightbyte alone read from and stored to offset 8 when the low one is padding, no operand and a void call for a record of padding. An operand or result with no statement is classified from its body as before, which hand-written IR (`test_struct_abi.jl`) relies on. The Win64 rules never read the statement. A malformed statement is a lowering error. The probe seam prints `none` and `ignore` for the new shapes. Design choice: the alternative was carrying the leaf list into `!jlcs.c_struct` and classifying in C++. The Julia side already needed the verdict for its own refusals (an x87 return, an unreadable member), the facts are host-independent so the probe keeps diffing the SysV answer on a Windows box, and one derivation on one side leaves the C++ as the actor and the oracle as the check on the whole.
- **StructGen emits `long double`, `_Complex` and `__int128` members at their size.** `map_cpp_type` gives `f80` (10 bytes stored, 16 allocated and 16-aligned, in a packed body too), `!llvm.struct<(f32, f32)>` / `(f64, f64)`, and `i128`; the layout table measures them. A `long double` by itself stays `:opaque` to `by_value_crossing`, which both generators trap as before.
- **What SysV still refuses, and why.** A `long double` record returned by value: C leaves it in st0, where no thunk looks (as an argument it goes in memory, byval 16, and works). A record of 16 bytes or less holding a member whose kind DWARF does not settle (a spelling the classifier does not know and the metadata gives no Julia type for, a record with no definition, an STL type): its class is unknowable. `thunk_crossings` reports both as `abi_trap`, and GeneratorCpp's stub says so, apart from the "layout missing from DWARF" explanation it kept giving. On Win64 neither is refused, and the generator states nothing for the unreadable record (`sysv_statement`); asking for its statement threw and took every thunk of the library with it (Windows CI on this branch). `_byte_region_unclassifiable` and `_record_float_risk` are gone: a float union or a two-bitfield record of 16 bytes or less, which SysV refused as bytes that might hold a float, is INTEGER like C's and is called.
- **Tests.** `test_sysv_abi_oracle.jl`: 0 of 1165 crossings disagree (306 records, 919 functions); every curated record is `:agree` but the `long double` return, which is `:trap`; `SAO_FAMILIES`/`SAO_FUZZ_KNOWN` are gone and every disagreement fails, named by its shape. Neutered (`sysv_call_fact` returning no statement, so the dialect reads the body), 50 disagree and the suite goes red, and the live probe fails 22 of its 49 directions. `test_sysv_record_abi.jl` (runtests) pins each rule on synthetic metadata, the statements the generator emits, and the refusals. `test_sysv_live.jl` (devtests §12c) builds `test/sysv_live_test` as C++ at -O0 and -O2, one record per rule plus the ones that used to be refused and the controls, and a child calls each both ways with the SSE registers poisoned: 212 pass, the `long double` return traps as expected. `test_thunk_byte_regions.jl` asserts the classes of its unions and bitfield records and the statements on their calls. `test/tools/abi_fuzz.jl --seeds=1:60 --modes=cpp` on Linux: 1402 checks, 1368 pass, 0 fail, 34 expected refusals (`long double` scalars); the run of 2026-10-24 had 5 failures in 3 units. runtests.jl is green on Julia 1.13.2 (Arch, clang 23.1.3), and devtests.jl gives 3580 pass, 0 broken: the 47 broken of 2026-10-24 are gone.
### Tier 3: over-aligned records passed by value, and the `[wrap.varargs]` guards (2026-10-25)

- **A MEMORY-class record C passes in a 16-byte-aligned stack slot landed one slot early (review W2, 2026-10-24).** `take2(Big24, D4A)`, with `D4A` an `aligned(16)` record of four doubles, returned 494.5 for 4883.5 on Linux: C reads the record at the next 16-aligned slot after the 24-byte argument, and Julia's `ccall` of the stand-in passes it `byval` with no alignment, which the X86 backend takes as `max(type, 8)` = 8. `take1(D4A)` and `take3(Big24, Big24, D4A)` passed because their slots happened to be 16-aligned. No error, a plausible value. GeneratorC's parameter traps stopped at 16 bytes and never read alignment; the 2026-10-18 alignment work reached return buffers only.
- **The compiler's own slot alignment is recorded at build time.** `Compiler._byval_definitions` reads each definition's `byval(%struct.T) align N` parameters off the linked IR, beside `_nounwind_definitions`, and `_mark_byval_params!` writes them to the function as `byval_params` (record name and alignment, in parameter order; an empty list for a definition with none, no key for a function the IR only declares or when there is no IR). DWARF cannot always say what C used: a `packed` record whose members sit at their natural offsets has the same DIEs as the unpacked one, `#pragma pack(8)` capping an `__int128` member likewise, and an alignment only a typedef carries is not in DWARF at all. Win64 definitions carry no `byval` (a record goes by reference to a copy), so the key is an empty list there and nothing changes. A fix computed at build time: an existing package gets it on a rebuild (delete `.replibuild_cache/project_hash`), not a re-wrap.
- **GeneratorC passes a 16-aligned slot through a carrier and refuses the rest.** `_c_byval_facts` matches the recorded parameters to the ones its own classifier calls MEMORY (the counts and names must agree, else no fact is attributed), and `_c_byval_param_shape` decides per parameter: Julia's own byval for a slot aligned 8 or less; for an exact 16 on a record over 16 bytes and a multiple of 16, the value's bytes go into `_RB_ByVal16{N}`, a struct of `<2 x double>` chunks whose LLVM type is 16-aligned, so the backend places the slot where C reads it (`_rb_byval16`, emitted once per wrapper that needs it, ahead of the functions); an ABI Safety Trap for everything else above 8, with the reason: a 32-aligned slot (Julia's allocas and heap are 16-aligned at most, and a `<4 x double>` carrier segfaults in the byval copy, measured), a size that is not a multiple of 16 (an alignment a typedef added), a 16-byte MEMORY record (a carrier that small travels in XMM), and metadata without `byval_params`, whose trap says a rebuild records it. Where the IR says 8 and DWARF says 16 (the `packed` case), the IR wins and the plain ccall stays. Win64 is untouched: `_c_record_abi()` gates the whole decision. Options weighed: a compiled C shim per function (the mechanism `[wrap.macros]` uses) needs the function set, which only the DWARF of the link it would have to precede can name, so a second compile and link plus the PE export rules; routing to Tier 2 gives the record byval alignment 8 today as well (`test_sysv_abi_oracle.jl`'s `:underaligned` family).
- **The `[wrap.varargs]` path takes the same verdict (review W5).** GeneratorC's VARARGS INTERCEPTION branch `continue`d before `blob_abi_offenders`, BRANCH 0's sret and the `long double` trap, so a variadic function whose fixed parameters held a packed or float-bearing record of 16 bytes or less got a plain `@ccall` with the record spelled by name, and one returning such a record read it from registers C never wrote. `_c_byvalue_verdict` is now the one derivation for both paths (the register-window refusals, the stack slots and their carriers, `long double`, and BRANCH 0's return shape); `generate_vararg_wrappers` takes `trap` (the stub body, under every name the function would define) and `sret` (the explicit, optionally aligned, buffer ahead of the fixed arguments and the `;`), and a per-parameter `byval_carrier`. Its fixed parameters go through `_ccall_param_type` as the plain path's do. GeneratorCpp's varargs branch passes the `long double` trap too.
- **Tests.** `test_c_sret_classification.jl` (runtests): tables for `_c_byval_param_shape` and `_c_byval_facts`, `_byval_definitions` on a synthetic module (a quoted name, llvm-link's `.N`, a coerced register-class record, sret, a `byval` without `align`, a declaration), and the emission form of each over-aligned argument with and without facts, for both conventions. `test_varargs_emission.jl` (runtests): one variadic function per shape (packed, float blob, `long double`, 16- and 32-aligned, plain and aligned sret), both conventions, every call site still variadic. `test_c_sret_abi.jl` (devtests): `take_*` for all eight over-aligned records after a 24-byte stack argument, every argument member and the return checked live in a child, the wrapper's shape, and the build's `byval_params` against clang's lowering of the fixture for both targets. Negative checks, each with the exact method signature: `_c_byval_param_shape` answering `:own` for every input turns the live `take_d4a` into the wrong value and the form tables red; `_byval_definitions` returning an empty table turns every carrier into the no-record refusal; `_x87_crossings` returning nothing makes the varargs `long double` stubs plain calls.

### Template parameters parse from GNU binutils dumps (2026-10-25)

- **`template_params` was empty for every instantiation on Linux.** The readelf parser matched `DW_TAG_template_type_parameter` and `DW_TAG_template_value_parameter`, llvm-dwarfdump's spelling; GNU binutils writes `DW_TAG_template_type_param` and `DW_TAG_template_value_param`, so the match never hit. It now matches the short spelling, which is a prefix of both. `S<int, 3>` from a real readelf dump gives `T = int` and `N = int, 3`. Metadata only: nothing in the generators reads `template_params` yet. `test_dwarf_attribution.jl` parses the readelf dump and the same dump respelled the llvm-dwarfdump way.
### The registry's dirty digest follows the generator's inputs (2026-10-25)

- **Every note in CLAUDE.md re-vendored every build.** `hash_config` mixes in `_generator_fingerprint`, which hashes the checkout's uncommitted state so a generator edit cannot be served from a stale vendored build. It hashed the whole tree, and a dev checkout is dirty in CLAUDE.md or CHANGELOG.md most of the time, so `use` missed its cache after each saved sentence. The digest now covers `src/` and `Project.toml` (`_GENERATOR_DIRTY_PATHS`): tracked diffs and untracked files there, nothing elsewhere. `test_registry.jl`: a scratch git repo with edits to CLAUDE.md, docs/ and an untracked note keeps an empty digest; a source edit, an untracked source file and a Project.toml edit each change it. Widening the paths back to the whole tree fails the first assertion.
### `const void` is a type, not an unknown (2026-10-25)

- **Every `const void *` parameter and return had c_type `unknown*`.** clang writes `const void *` as a pointer to a `DW_TAG_const_type` with no `DW_AT_type`, since `void` has no DIE. `resolve_type` already answered `void*` for a target-less pointer and `void` for a target-less `volatile`/`restrict`/`_Atomic`, but `unknown` for a target-less `const`. llama.cpp's metadata carried 1257 of them. The julia_type was right (`Ptr{Cvoid}`, the mappers strip `const` and see `void*`), so calls were correct; the metadata and the callback signatures built from it were misspelled. A target-less const now resolves to `const void`. `test_dwarf_attribution.jl`: a synthetic dump with `const void *`, `const volatile void *` and `const char *` parameters and a `const void *` return; nothing about the function may be `unknown`.
### Header enums come from the project's headers; a scaffold includes the wrapper file wrap writes (2026-10-25)

- **The Clang.jl enum walk took every `EnumDecl` in the translation unit.** A project header that includes `<system_error>` or `<charconv>` brought libstdc++'s `errc` and `_Integer_kind` into the wrapper as "supplementary" enums, and which ones depended on the libclang Clang.jl ships for the running Julia (LLVM 18 on 1.12, 20 on 1.13): pugixml's wrapper differed by 101 lines between the two Julias, with the thunk manifest identical. `_extract_enums_via_ast!` now keeps only declarations whose file lies under the directory of a named header or under an include dir (normalised; case-folded on Windows). `test_header_enum_provenance.jl` (runtests): a header that includes a foreign header by absolute path and a second one through an include dir keeps `Color`, `Shared` and a namespaced `enum class`, and drops `Foreign`; no system header is involved, so the check does not depend on libstdc++ being found. Neutering the gate makes `Foreign` appear.
- **`scaffold_package` wrote a TOML whose module name did not match the file its module included.** `[project] name` was the package name lowercased, so wrap derived `Scaffoldprobe` and wrote `julia/Scaffoldprobe.jl`, while `src/ScaffoldProbe.jl` included `julia/ScaffoldProbe.jl` and warned "wrapper not built yet" on every case-sensitive filesystem; Windows folds case, which is how the release missed it. The same TOML wrote `root` as the absolute package path in a basic string, which on Windows holds `\a`-style escapes and does not parse; it is now `"."`, the TOML's own folder, as `discover` writes it, so the scaffold is also relocatable. The blank TOML now pins `[wrap] module_name` to the package name, and the scaffolded module asks the TOML for the file through the new `ConfigurationManager.wrapper_module_name(toml_path)`, so a registry TOML that names the library (`lua`, inside `LuaWrapper`) includes `julia/Lua.jl`. `get_module_name` and `wrapper_module_name` share one derivation, `module_name_for`. `test_registry.jl`'s scaffold testset checks the pinned key, both derivations and the module text; neutering the pin fails it.
### The SysV ABI oracle builds against a dylib-only LLVM, and runs on Linux (2026-10-24)

- **Arch ships no `libLLVMABI.a`; its `libLLVM.so.23.1` carries `llvm::abi`.** The dialect's CMake looked for the archive alone, so on Arch (llvm, mlir and clang 23.1.3) libJLCS built with the oracle off and `test_sysv_abi_oracle.jl` skipped, while Linux CI (apt.llvm.org, archive shipped) ran it. With no archive and `LLVM_LINK_LLVM_DYLIB`, CMake now compiles and links the same probe against the `LLVM` imported target (`check_cxx_source_compiles` with `CMAKE_REQUIRED_LIBRARIES LLVM`), keyed on the LLVM version like the archive check. Resolved, the oracle is compiled in and nothing new is linked: libJLCS's `NEEDED` set is unchanged. The archive path is as before, and a dylib without the component gives the same libJLCS as before with the test skipping. A plain `./build.sh` in the existing build directory picks the change up.
- **First run on Linux.** On an Arch box (Julia 1.13.2 and 1.12.7; the host layout has Itanium bitfields and an 8-byte `long`) the corpus is 300 records and 907 functions (48 refused on SysV); 1108 crossings compared, 42 disagree, every one in a known family, so the test passes with 42 `@test_broken`. Windows had 47 of 1097 with MS bitfields.
- **The disagreements are wrong values in live calls.** A scratch C++ fixture with one record per family and C++-linkage `take_R(R)`/`make_R()` (not noexcept, so each call takes a Tier 2 thunk), the callee at -O0 and again at -O2, the XMM registers poisoned before each call and padding masked out of the comparison: every `int_for_sse` record comes back with garbage in its float eightbyte, and four of the seven are wrong as arguments (`{float; double}`, `{int : 32; float}`, a nested `{double; float}`, `_Complex float`; the other three pass only because Julia's copy of the value leaves the second eightbyte in XMM1). `{char; {short; float}}` packed, a union holding a packed record, `#pragma pack(1) {char; int : 31}`, `long double` and `_Complex double` are wrong in both directions. The two `underaligned` records (`{__int128; long long}`, `aligned(16) {long long ×3}`) pass at both levels: that family needs a callee that loads its byval slot with an aligned instruction. The agreeing controls pass. The fixture is kept in the gitignored `.claude/sysv-live-2026-10-24/`.
- **The fuzzer sees the same defects on Linux.** `test/tools/abi_fuzz.jl --seeds=1:60` (the oracle's seed range) on the same box: 120 units built and loaded, every C (Tier 3) check passes, and 5 checks in 3 C++ (Tier 2) units fail. Seeds 21 and 22 segfault: a packed `{char; {enum}}` record, 5 bytes with the enum at offset 1, is MEMORY class to C and a register to JLCS (`reg_for_mem`), so in `f2(R3, R1, short, void*, R2, int, const R3*, …)` every later argument shifts and the callee dereferences a shifted pointer, and in `T2 f3(int)` the callee writes its result through what it takes for the hidden return pointer. Seed 24 is `int_for_sse` with the cascade: `{int[1]; {unsigned char : 1; float}}` crosses as two integer eightbytes, the callee reads the next argument as the float and a string pointer as the one after. The same seeds pass on Win64, whose classifier crosses these records by size. Output and the minimised repros are kept in the gitignored `.claude/abi-fuzz-linux-2026-10-24/`.
- **Tier 1 binds a slice's public declares through the process, and Julia ships zlib.** Rebuilding the Hub's zlib with 4.3.0 on Linux and running its `test_deep.jl` aborts in the gz file API with `double free or corruption (!prev)`: gdb shows `gzclose_w` executing from Julia's own `lib/julia/libz.so.1` (zlib 1.3.2), called from a Tier 1 slice of the Hub's zlib 1.3.1. The slice declares the public name, ORC resolves declares process-wide, and Julia's libz was loaded first. Static promotion covers internal symbols only; most sliced zlib functions declare another public zlib function (`deflate`, `deflateEnd`, `inflate`, `deflateInit2_`, `gzclose_w`, …). The same recipe passes on Windows, which has no process-wide symbol namespace. Not a 4.3.0 regression: the 4.1.0 wrapper routes the same functions to Tier 1. Julia's crash reporter then deadlocks allocating on the corrupted heap, so the process looks hung rather than crashed. Fixed the next day, together with the native half of the same binding (the library's own PLT calls were interposed too): see "A Tier 1 slice binds its library's own symbols by alias, never by public name" below.
- **Hub subset on Linux, 4.3.0.** cjson, md4c, expat, stl, zlib, mpack, pugixml, lua, clipper2 and box2d rebuilt in place from their vendored clones with `project_hash` removed (every build re-extracted, no cache hits, 1 to 2 minutes each on the N150) and verified: all pass except zlib, above. clipper2's wrap compiled `libclipper2_thunks.so` from its manifest in one pass. `register` of cjson into an isolated `REPLIBUILD_HOME` and environment with Pkg offline, `use` twice, and `using Cjson` from that environment in a fresh Julia all work. Relinking cjson gives the same `LIBRARY_SHA`. **One determinism miss:** re-wrapping pugixml on Julia 1.12.7 after 1.13.2 differs by 101 lines, all in the "supplementary enums from headers" block, where 1.13.2 emits libstdc++'s `errc` and `_Integer_kind` and 1.12.7 does not: `_extract_enums_via_ast!` has no header-location filter and Clang.jl's libclang is Julia's LLVM generation (18 vs 20). The thunk manifest is identical.
- **`abi_fuzz.jl` no longer registers its units into the default Julia environment.** It set `REPLIBUILD_HOME` to its work directory but not `REPLIBUILD_JULIA_ENV`, and since 4.3.0 `discover(build=true, wrap=true)` registers the project, which `Pkg.develop`s it into `@v1.13`. One `--seeds=1:60` run left 180 path deps pointing into a tmpfs scratch directory in the user's default environment, found by the commit review and removed with `Pkg.rm`. The tool now sets `REPLIBUILD_JULIA_ENV=none`, as the test suites do.
- **Over-aligned by-value parameters through Tier 3 are wrong on SysV after another stack argument** (review finding, run live). A C `take2(Big24, D4A)`, `D4A` an `aligned(16)` record of four doubles, returns 494.5 for 4883.5 on Linux: C reads the record at the next 16-aligned stack slot after the 24-byte `Big24`, Julia's ccall of the generated stand-in passes it `byval` with alignment 8, one slot earlier. `take1(D4A)` and `take3(Big24, Big24, D4A)` pass because their slots happen to be 16-aligned. The 2026-10-18 fix gave hidden return buffers the record's alignment; GeneratorC's parameter traps stop at 16 bytes and never read alignment. Fixture in the gitignored `.claude/albig-2026-10-24/`. Also from the same commit review, two Linux-only gaps recorded in CLAUDE.md: `scaffold_package` writes the project name lowercased so the scaffold includes a wrapper file name that only a case-folding filesystem matches, and the `[wrap.varargs]` path skips every SysV by-value guard.
### Parallel builds no longer rewrite the caller's environment (2026-10-24; found 2026-10-02)

`BuildBridge.run_command` ran every tool inside `LLVMEnvironment.with_llvm_env`.
That function saved the toolchain's keys from the process-global `ENV`, set them,
ran the tool and restored them. The per-TU IR compile calls `run_command` under
`Threads.@threads`, and the per-TU object compile under `asyncmap`. Overlapping
save/restore cycles do not nest. Say A saves the user's `LD_LIBRARY_PATH` and
sets `""` (a system toolchain force-clears it). B saves `""`, A restores the
user's value, and then B restores `""` by deleting the variable. After a parallel
C++ build the user's `LD_LIBRARY_PATH` and `CPATH` were gone, `PATH` kept the LLVM
bin prefix, and `LLVM_ROOT`/`LLVM_DIR`/`Clang_DIR` stayed set. Every later
subprocess inherited that. With `JULIA_NUM_THREADS=auto`, `stress_test`'s three
TUs were enough. In two of three parallel devtests runs, the `verify` child lost
the `LD_LIBRARY_PATH` that libJLCS needed and died on `libLLVM.so.22.1`.
Repeated discover+build of `stress_test` with sentinel values corrupted builds
2 and 3 of 3 on the old code, and 0 of 6 with the fix.

- The environment rides on the command. `LLVMEnvironment.llvm_cmd(cmd)` merges
  `toolchain.env_vars` over the command's own environment (or a copy of `ENV`)
  with `setenv`. This process's `ENV` is not written. `run_command`, `run_tool`
  and Discovery's include scan use it; `ASTWalker` takes a new `prepare_cmd`
  keyword for that. A key mapped to `""` still reaches the child set and empty.
  A bare command name still resolves against the toolchain `PATH`, because libuv
  searches the child's environment.
- On Windows the merge is case-insensitive. An inherited `Path` or `CLANG_DIR` is
  dropped before `PATH`/`Clang_DIR` is added. `addenv` would hand the child both
  spellings.
- `with_llvm_env` stays exported, with no caller in `src/`. It is serialized on a
  lock, so overlapping calls queue instead of corrupting each other. A variable
  that was set to `""` is now restored as `""`; it used to be deleted.
- `test_llvm_env_isolation.jl` (CI) builds a toolchain with the real
  `build_environment_vars`, runs julia children that print what they received,
  and samples `ENV` while overlapping `BuildBridge.execute` calls run in both
  concurrent shapes. Run against the old tree, the sampler fails in both shapes on
  every run. Each part of the fix was also neutered alone, and its assertions
  failed. An AST guard refuses a call to `with_llvm_env` anywhere in `src/`; it
  found three in the old tree.
### A Tier 1 slice binds its library's own symbols by alias, never by public name (2026-10-24)

- **The defect.** A slice is declarations-only, ORC resolves a `declare` process-wide, and the pre-flight (`_tier1_preflight!`) only asks whether the library *has* each symbol. Static promotion covered internal and hidden symbols, but a slice that called another **public** function of its own library declared that public name, and the process gave it the first library that defined it. Julia loads its own `lib/julia/libz.so.1` (zlib 1.3.2) at startup, before any wrapper's library. The Hub's zlib (1.3.1, `[wrap.tier1] enable = true`) ran `gzclose` as a slice whose `gzclose_w` was Julia's: it freed a `gz_state` the Hub's zlib had allocated with another layout, and `packages/zlib/test_deep.jl` aborted with `double free or corruption (!prev)`. 24 of the 45 sliced zlib functions declared a name Julia's libz also exports (`deflate`, `deflateEnd`, `inflate`, `deflateInit2_`, `gzclose_w`, `adler32_z`, `crc32_z`, …). Julia bundles zlib, zstd, pcre2, curl, ssh2, git2, mbedtls/openssl, gmp, mpfr, openlibm and nghttp2, so a Tier 1 recipe for any of those was wrong on Linux. Windows has no process-wide namespace and did not show it. Julia's crash reporter then deadlocks in `malloc` on the corrupted heap, so the failing process looked hung in a futex wait with no CPU; gdb with `handle SIGSEGV nostop noprint pass` shows the abort.
- **The fix, build half.** With `[wrap.tier1] enable`, `_promote_statics_libllvm` runs a third pass, `_alias_exports!`: every exported definition — external linkage, default visibility, a function or a global — gets the exported LLVM alias `__rb_<lib>_<name>` on the same address, recorded as `public name => alias` in `exported_aliases.json` and the metadata's `exported_aliases`. Not aliased, and therefore declared by name as before: declarations (the library does not define them), weak and `available_externally` definitions (a slice reaching a weak symbol is hazard-demoted), `llvm.*`, names already promoted to `__rb_*`, and thread-local globals (the C API cannot declare an alias for one). A `dllexport` aliasee gives a `dllexport` alias, so on PE the alias reaches the export directory whenever the aliasee does; `_pe_export_intent`'s decision is unchanged because the alias carries `dllexport` only where the module already had one. The rename map (`promoted_symbols`) is what it was, and a tier1-off build is byte-for-byte what it was: no alias, same dynamic symbol table, same `LIBRARY_SHA`.
- **The fix, slice half.** `Slicer._extract!` keeps its signature and first calls `_claim_rb_aliases!` on the clone: it reads the `__rb_*` aliases into `aliasee => alias`, moves each out of the way (a scratch name, internal linkage, so `globaldce` removes it, since the C API cannot erase an alias) and internalizes every other alias too, so no alias ever reaches a slice. The closure walk now demands an alias for every reached exported definition (`_is_exported_definition`: a function or global with external linkage and default visibility that is not `__rb_*`) and records the rename; after the bodies are deleted and the initializers dropped, each such declaration takes its alias name. A reached exported definition with no alias refuses the slice, with a reason that names the rebuild (`delete .replibuild_cache/project_hash`); it is a verdict, cached like any refusal, never a `:slicer_error`. `SLICER_VERSION` is 6: a v5 entry declares public names.
- **An alias shares its aliasee's address, and symbol extraction keyed `nm` by address.** `extract_symbols_from_binary` builds `address => mangled name` from `nm -g` and let the last line win, and `nm` sorts by the locale's collation, so on this box `__rb_zcollide_gzclose_w` displaced `gzclose_w` while `zc_verbosity` displaced its alias: five of the fixture's eight functions vanished from the metadata, and which five depended on the host's locale. A `__rb_` name no longer displaces another name at its address, and the aliases stay filtered out of the API as before.
- **Existing Tier 1 builds relink once.** The project-hash tag is `replibuild-project-hash-v3`: a v2 build's promoted module has no aliases, and a wrap over it would refuse every slice that reaches a public definition (correct, ccall, with warnings). The bump rebuilds every project once after the upgrade, which for an unchanged project is the link stage only (the per-file IR cache is keyed separately); `use` of a registered package reaches the same rebuild through `hash_config`.
- **Regression test: `test/test_tier1_alias_binding.jl` (devtests §7e, the one Tier 1 test devtests runs, by John's call).** Synthetic IR first: the alias set is exactly the exported definitions (the thread-local, weak, declared, hidden and internal cases all excluded, `dllexport` mirrored), a sliced `api` declares `__rb_probe_helper`, `__rb_probe_pub_state`, `__rb_probe_pub_tab` and keeps `free_like` by name, and a module promoted without aliases refuses rather than errors. Live: `test/tier1_alias_test/` names its public functions after zlib's exports (`gzclose_w`, `gzclose`, `gzclose_r`, `adler32_z`, `adler32`) plus public data (`z_verbose`, `z_errmsg`), each returning a sentinel; a decoy library with every one of those names and other values is `dlopen`ed `RTLD_GLOBAL` before the wrapper, in a child process. Every function takes Tier 1, every `TIER1_DECLARES` entry is a `__rb_zcollide_` name, every call returns the fixture's sentinel, and `code_llvm` of the `gzclose` kernel calls `__rb_zcollide_gzclose_w`. Two lessons the fixture had to learn: a leaf returning a literal is constant-propagated into its callers at `-O2` (IPSCCP, `noinline` notwithstanding) and the caller has nothing left to declare, so the leaves read a `zc_seed` global; and an exported mutable global is reached through the GOT, so an earlier `RTLD_GLOBAL` definition interposes it for the library's *native* code as well, which is ELF and not the subject, so `zc_seed` is hidden (zlib's `-DHAVE_HIDDEN` shape) and promotion renames it. `test_slicer.jl`'s fan-out hub now declares `__rb_slicetest_st_sc_mid_N`, and `test_static_promotion.jl` checks the alias map against the dynamic symbol table. Negative-checked by neutering each half with its exact method signature inside its module and running the file: `_is_exported_definition(gv) = false` in `Slicer` fails 12 assertions of the synthetic alias-declare testset (public names declared); `_alias_exports!(mod, lib_token::String, aliases::Dict{String,String}) = aliases` in `Compiler` fails 5 of the exported-aliases testset (no alias in the module); `_self_binding_link_flags(; windows::Bool = Sys.iswindows()) = String[]` fails the five native probes and the `SYMBOLIC` check (the decoy's and Julia's copies answer the library's own calls); the one-line `address_to_mangled[address] = mangled` of old fails 28, starting with `dwarf: 3 functions` instead of 9. A first run of the negative script appended each override *after* `end # module`, which defines it in the parent module and neuters nothing: every case passed, which is the vacuous green the rule warns about. The three experimental suites and this file are green on Julia 1.13.2 and 1.12; runtests and devtests (59 testsets, none skipped) are green on 1.13.2.
- **The same defect has a second route, and the alias fix alone did not make the Hub's zlib pass.** Rebuilt with the aliases, `test_deep.jl` still died of `double free or corruption`. `LD_DEBUG=bindings` on the rebuilt `libzlib.so` showed why: the library's **own native** references to `gzclose_w`, `deflate`, `inflate`, `deflateEnd` and `adler32_z` bound to Julia's `libz.so.1`. On ELF a library's call to its own exported function goes through the PLT and its load of an exported global through the GOT, and the dynamic linker resolves both through the global scope before the library itself (symbol interposition), so the Hub zlib's native `gzclose` handed Julia's `gzclose_w` a `gz_state` the other zlib laid out. The slice was the route gdb happened to catch; the native route was there all along and is why the gz layer, whose state is private, broke while the stream API, whose `z_stream` is public and stable across the two versions, worked by accident. `create_library` now links every library `-Wl,-Bsymbolic` on ELF (`_self_binding_link_flags`; nothing on PE, where a DLL never goes through its import table for its own symbols): the rebuilt zlib's dynamic section carries `SYMBOLIC` and the only dynamic relocations left are libc's. Both halves are needed: `-Bsymbolic` binds references *inside* the library, and a slice is code outside it whose `declare` still goes through ORC's process lookup, which the alias answers. Nothing RepliBuild builds is linked against by an executable, so the data half of `-Bsymbolic` has no copy relocation to split. `test_tier1_alias_binding.jl` checks the native half too: with the decoy loaded first, a plain `ccall` of the fixture's `gzclose` reaches its own `gzclose_w`, and its native reads of `z_verbose` see the value a Tier 1 write stored. `test_codegen_flags.jl` drives both spellings of the flag.
- **Live.** The Hub's zlib rebuilt in place on Linux (`project_hash` removed; `tier1: 118 slices accepted (5 refused, 0 errored, 0 hazard-gated, 1 oversize, 0 unresolved-symbol)`, 112 emitted for 107 functions, every `TIER1_DECLARES` entry for a zlib symbol a `__rb_zlib_` name) and `packages/zlib/test_deep.jl` passes, 271 of 271, including the gz file API and the Tier 1 liveness testset. The machine reset once mid-run (the N150's known fault); the committed half survived, the scratch scripts did not.

### The SysV struct classifier, diffed against LLVM's ABI library (2026-10-24)

- **A second opinion for `classifySysVStruct` and `buildCallShape`.** LLVM 23 ships an ABI lowering library (`llvm/ABI`) with an x86-64 SysV classifier written to match clang. `test/test_sysv_abi_oracle.jl` (devtests §12b) asks it and the dialect about the same records and lists every disagreement. The corpus is one C unit: the records and functions `test/tools/abi_fuzz` generates for 60 seeds, 38 hand-written records for what the generator never makes (`long double`, `__int128`, `_Complex`, `aligned(16)`, unnamed bitfields, an empty record), and `take_R(R)`/`make_R(void)` for each record. It is built once as C, and both sides read the records from the build's DWARF metadata: about 1100 by-value crossings in 900 functions.
- **Two test seams in libJLCS.** `jlcs_probe_sysv_call_shapes` runs the real `buildCallShape` with `AbiTarget::SysV` over every `jlcs.ffe_call`/`jlcs.try_call` in a module, on any host, so the Windows dev box checks the Linux convention. It is fed the module `generate_jlcs_ir` writes for the metadata, so StructGen's and FunctionGen's choices are part of what is checked. The lowering itself is unchanged and still takes the host's ABI. `jlcs_abi_oracle_sysv` (`src/mlir/impl/JLCSAbiOracle.cpp`) builds the records as `llvm::abi` types and runs `computeInfo`. The record's alignment is DW_AT_alignment where clang writes it (it writes the actual alignment whenever `aligned` or `#pragma pack` applies), else the members' alignment lowered to what the layout shows.
- **The oracle is checked against clang.** For each hand-written record, its answers equal clang's own `x86_64-unknown-linux-gnu` lowering of the C definition (byval and sret alignment included).
- **Optional, LLVM 23+.** CMake compiles the oracle only when it finds the ABI library, by compiling the calls it makes rather than reading a version (22 has the type system alone, 21 no library). It links the static `libLLVMABI.a` file, not the `LLVMABI` target, whose static Core and Support would sit beside the LLVM dylib. Elsewhere libJLCS builds exactly as before and the test skips (`:llvm_abi` in `TestSupport.have`). Checked with a build that forces the check off.
- **47 of 1097 crossings disagree on Windows. These are SysV defects in Tier 2, not fixed here.** Each family is `@test_broken`, one per crossing, with a hand-written repro, and the report prints each record's C definition and a minimal record:
  - *Padding is INTEGER.* `classifySysVStruct` counts StructGen's explicit pad arrays as INTEGER, so an eightbyte holding a float and padding goes in a general register. `{float; double}` crosses in RDI and XMM0 where C uses XMM0 and XMM1, and so do `{double; float}`, `{void*; float}`, `{int : 32; float}`, `aligned(16) float`. A tiled (`is_struct_packed`) body spells a nested record that is not tiled as bytes, which hides its floats the same way (`struct { struct { double; float; } in; }`).
  - *Misaligned fields hidden in bytes.* A nested record in a tiled body, an enum inside a packed literal, and a union's members are bytes to the classifier. A packed record holding one of them at an odd offset crosses in registers where C uses memory.
  - *A bitfield's storage unit tiled at its byte offset* reads as a misaligned field: `#pragma pack(1) { char c; int b : 31; }` goes in memory where C passes one register (`i40`).
  - *`long double` and `_Complex` members map to `!llvm.ptr`.* A tiled 16-byte `{ long double x; }` or `{ _Complex double z; }` emits as 8 bytes, against the rule that an emitted struct is its DWARF size, and crosses in RAX/RDI where C uses memory and st0, or XMM0 and XMM1. FunctionGen does not trap these, although `long double` by itself is an ABI trap. The size is wrong on Win64 too, where the 8-byte body goes in a register and C passes the 16-byte record by reference.
  - *Over-alignment.* A 16-aligned record (`aligned(16)`, `__int128`) gets byval and sret alignment 8; C gives 16, and byval alignment places the stack slot.
- **Tests.** A disagreement in no family fails, and so does one that appears only inside a call whose record agrees alone (register accounting). Negative-checked against two dialect builds: one with no SSE class (the hand-written SSE records and the harness go red) and one without the "does not fit, so memory" rule (the spill guards and 17 in-call disagreements go red). `test/tools/abi_fuzz/model.jl` exports `emit_enum` and `emit_record`, which the corpus uses. On Windows (LLVM/MLIR 23.1.3) the test passes on Julia 1.13.2 and 1.12.7, runtests.jl is green, and devtests.jl gives 3264 pass and 48 broken: these 47 and the one already broken on main.

### `Pkg.build` builds the JLCS dialect on Windows (2026-10-23)

- **Every RepliBuild install on Windows started without Tier 2, and said so quietly.** `deps/build.jl` never tried to build on Windows: build.sh needs an MSYS2 CLANG64 shell, which it took `Pkg.build` not to be. Each version installs into a new depot folder, so every upgrade also lost the dialect. The first C++ wrapper to load then logged "JLCS dialect library not found", and `check_environment()` showed a single yellow WARN among green OKs on a box where every tool the build needs had passed.
- **MSYS2's bash is a CLANG64 shell from any process.** Started as a login shell with `MSYSTEM=CLANG64`, its `/etc/profile` puts `clang64/bin` first on PATH. `deps/build.jl` now runs build.sh that way: `<MSYS2_ROOT>/usr/bin/bash.exe -l <src/mlir/build.sh>`, with `MSYS2_ROOT` defaulting to `C:/msys64`. On the reference box a cold build takes about 15 seconds, and a folder with a space in its path builds too. As on Linux, it never throws: no MSYS2, or a CLANG64 without cmake, `mlir-tblgen` or `llvm-config`, gives the warning and a working Tier 3 install. A library that built but will not load because `clang64\bin` is not on PATH is reported as that.
- **A minor LLVM upgrade now rebuilds the library.** `libLLVM-<major>.dll` is named by major alone, so a library built against another minor still loads, and a loadability check alone passed it. `deps/build.jl` compares build.sh's `jlcs_llvm_version` stamp with CLANG64's `llvm-config`, as the doctor does.
- **The advice is runnable from where the user is.** The doctor's libJLCS advice, which `MLIRNative.check_library`'s error shares, now gives `using Pkg; Pkg.build("RepliBuild")`, and a one-line PowerShell command that needs no MSYS2 shell: `C:/msys64/usr/bin/env.exe MSYSTEM=CLANG64 /usr/bin/bash -l '<…>/src/mlir/build.sh'`. It also says to close Julia sessions before a rebuild, because Windows will not overwrite a loaded DLL (the link fails with "Permission denied"). Both `deps/build.jl` and the doctor take the command from `src/mlir/windows_build.jl`, one copy for both. When the dialect is the only Tier 2 piece missing, the summary says "Tier 2 (MLIR thunks) not built yet" and prints the `Pkg.build` line.
- **Tests.** `test_user_messages.jl` (runtests): the command and the PowerShell line, built from a Windows path with a space under a non-default root; `MSYS2_ROOT` normalisation; the "not built yet" summary when only the library is missing, but not when it is stale or a tool is missing; and `deps/build.jl` runs the MSYS2 command. The Windows branch of `deps/build.jl` was run by hand on a scratch copy: a cold build, an already-built library, a stale stamp, a folder with a space, and a bogus `MSYS2_ROOT`, and the printed PowerShell line was run from Windows PowerShell 5.1.

## v4.3.0 (2026-10-23)

**The registry builds a project where it lives; AOT thunks come from wrap.**
Minor, because two public calls change what they do. `register(toml)` builds
and wraps the project in place, vendors the build to
`~/.replibuild/builds/<hash>/`, and adds a Julia package around it to a Julia
environment, so `using MyProject` works; `use` follows edits by rebuilding in
place. A bare `discover` no longer registers anything. With `[compile]
aot_thunks = true`, `wrap` compiles the thunks library for exactly the thunks
it binds, in one pass, and `build` no longer compiles thunks. Also in this
release: the ABI fixes the differential fuzzer found (Tier 3 records return
where the target says, through a buffer with the record's alignment; Tier 2
unions and bitfield records cross by value as their bytes, and `#pragma pack`
bodies stay packed), and switching Julia or the C++ toolchain rebuilds what
the switch affects. v4.2.1 was never registered, so its changes (LLVM.jl 10,
Julia 1.13 in the support window, Tier 1 on Windows) ship here too.

Merged after the release commit and registered with it (the first six entries
below: PRs #25 to #29, and the `scaffold_package` compat): the same source wraps
the same on Julia 1.12 and 1.13 and after an upstream edit, and lambda closure
types are no longer emitted; a call that passes by value a type whose name
several types share is an ABI trap; function-pointer types carry their
parameter lists, and a callback's `@cfunction` example comes from its own
signature; Windows links are reproducible, and a link longer than one Windows
command line goes through a response file; `scaffold_package` writes a
RepliBuild compat that admits the RepliBuild that wrote it.

Upgrading from 4.2.0: rebuild, then re-wrap (`build(toml; clean=true)`, or
delete `.replibuild_cache/project_hash`), because the metadata now records
member sizes, record alignment, conflicted names and function-pointer
parameters. The first build also compiles every file once more, because IR
file names changed. A project registered by an earlier RepliBuild keeps
building the copy that version made; register it again, from the project.

Verified on Windows (MSYS2 CLANG64, LLVM/MLIR 23.1.3) on the release commit:
runtests.jl 2702 and devtests.jl 1331 plus 1 broken (already broken on main),
each on Julia 1.12.7 and 1.13.2, and the docs build. PR #23's CI ran Linux
devtests against LLVM/MLIR 22 and 23. The Hub was swept on Windows the same day:
all 26 packages at their old pins, then 18 upstream version bumps. imgui and
llamacpp were rebuilt for PR #22 from their previous manifests and finished
in one pass. hello_world, fmt, tinyxml2, pugixml and box2d were re-wrapped on
the release commit and pass. Each of PRs #25 to #29 was verified on its own
branch (its entry gives the counts) and passed its PR's CI, Linux devtests
against LLVM/MLIR 22 and 23 included; CI passed again on the final commit.

### `scaffold_package` writes a RepliBuild compat its package can resolve (2026-10-23)

- **A scaffolded package asked for RepliBuild 2.** `_project_toml` wrote `RepliBuild = "2"` into the generated `Project.toml`, a literal left from the 2.x line. Pkg therefore resolved the package against RepliBuild 2.x, the newest version that entry admits, not the RepliBuild whose `replibuild.toml` template and `deps/build.jl` it was given.
- **The entry is now `_replibuild_compat()`**: the caret spelling of the running RepliBuild's version, which the registry's own packages (`_write_package`) already wrote. Both take it from that one function.
- **Not covered; the scaffold is stale in other ways too.** Its `replibuild.toml` sets `root` to the absolute path of the scaffolded folder, so the package breaks when moved, and turns `[link] enable_lto` on, which is parked. Its `src/<Name>.jl` includes `julia/<Name>.jl`, but `wrap` names the file after `get_module_name` (`Scaffoldprobe.jl` for `ScaffoldProbe`), which only a case-insensitive filesystem finds, and the wrapper's module then nests inside the package's.
- **Tests.** `test_registry.jl` (runtests): a scaffolded `Project.toml` names RepliBuild's UUID, and its compat, read by `Pkg.Versions.semver_spec`, admits `RepliBuild.VERSION`, excludes 2.5.3 and the next major, and equals `_replibuild_compat()`. With `"2"` put back, the testset fails.

### The same IR links to the same library on Windows (2026-10-23)

- **Every relink of an unchanged project gave a different DLL.** A PE image holds its link time in two fields: the COFF file header's `TimeDateStamp`, and the debug directory entry lld writes when the image has debug info (its `.buildid` CodeView record). lld fills both from the clock. Two links of the same IR a second apart differed in those two fields and nowhere else. A wrapper's `LIBRARY_SHA` is the SHA-256 of the library file, so it changed with them: llamacpp's cached IR, relinked on another day, changed that one line of a 60336-line wrapper. A CI job that judges a Hub bump by diffing regenerated wrappers would see it on every run.
- **Every link of a shipped binary passes `Compiler._reproducible_link_flags()`**, which is `-Wl,--no-insert-timestamp` on Windows and nothing elsewhere. It writes 0 to both fields. It covers `create_library` (the IR link and the per-TU-object fallback), `create_executable`, and the AOT thunks library.
  - Both PE linkers take that spelling: CLANG64's lld 23.1.3, which the system clang++ and the C bucket's JLL clang both link with, and GNU ld 2.47 from MSYS2's MINGW64. lld-link's `/Brepro` writes a hash of the image there instead, and GNU ld has no such option.
  - lld's build ID is a hash of the image without those two fields, so it already repeated across relinks; the flag does not change it.
- **ELF needed nothing.** It holds no link time, and a build ID, when a linker writes one, is a hash of the output. lld cross-linking `x86_64-linux-gnu` on the Windows box gave identical files a second apart, with and without `--build-id`. Linux devtests (`tier2-linux.yml`) will run the new test against the real toolchains; it has not run there yet.
- **`LIBRARY_SHA` means what it did**: the SHA-256 of the library file, not a build ID. What changed is that it is stable. A rebuild that relinks the same IR keeps it, so it moves only when the library's bytes do. The bytes still move, correctly, when the project's path does (DWARF holds absolute paths), as well as with any change upstream of the link. The directory Julia is started from does not reach them: the IR's compile directory is the project root, and two cold builds from different working directories gave the same IR and the same library. The wrapper's other build-dependent lines are timestamps by name: `# Generated:` (the wrap) and `METADATA["generated_at"]` (the build).
- **Tests.**
  - test_reproducible_link.jl (devtests §9b): a C fixture (JLL clang, in-process link) and a C++ fixture (system clang++, llvm-link, opt) are each built, have their project hash deleted, and are built again in a later second from the same per-file IR. An executable is linked twice. The bytes must match, and on PE both link-time fields must be 0 (`TestSupport.pe_link_times`, which reads the image itself). With the flags neutered by their exact method signature, 9 of 21 fail, in all three fixtures; the files differed at exactly the two fields.
  - test_aot_thunks.jl: the thunks library that pass 2 links again from the same thunk set has pass 1's bytes and a 0 header timestamp, although a child process ran between the two links. Neutered, both checks fail.
  - test_codegen_flags.jl (runtests): both host spellings, and that each of the three link functions passes the flags. Removing the call from any one of them fails it.
  - The eight devtests fixtures that build a library (stress, mi, vi, stl, c, c_abomination, callback, aot), relinked from the per-file IR devtests had just cached: all eight identical, stl_test's regenerated templates TU included. With the flags neutered, all eight differ in the header's four bytes and the debug entry's.
  - runtests 2700 on Julia 1.12.7 and 2708 on 1.13.2; devtests 1354 plus 1 broken (already broken on main) on both. The new test and its negative check give the same results on both Julias. With the emission-determinism change below merged in: runtests 2768 and devtests 1395 plus 1 broken, on both Julias.

### Function-pointer types carry their parameter lists (2026-10-23)

Upgrading: rebuild (delete `.replibuild_cache/project_hash`) to get the signatures and the examples built from them. A re-wrap of older metadata gets only the generator fixes, and no example from DWARF.

- **No function pointer read from DWARF had parameters.** Pass 2 of `parse_dwarf_dump` reads formal parameters only inside an open subprogram, and it never opened a `DW_TAG_subroutine_type`'s context. Every function-pointer `c_type` was therefore `function_ptr(R)*`, parameters, members and globals alike: llama.cpp's four-argument `ggml_backend_eval_callback` was `function_ptr(bool)*`. Pass 1 now collects a subroutine type's parameter types in dump order: its direct-child formal parameters, then `...` for `DW_TAG_unspecified_parameters`. So `typedef bool (*eval_cb)(void *, bool, void *)` is `function_ptr(_Bool; void*, _Bool, void*)*`, and `int (*)(const char *, ...)` is `function_ptr(int; const char*, ...)*`. It is pass 1 because that pass builds the type table: clang emits a subroutine type after the first function that takes it, and pass 2 resolves each signature as it meets it, so a list collected there would be complete for signatures met after the type and empty for those met before it.
- **A signature's branches shared one cycle guard.** `resolve_type` passed one `visited` set to the return type and to every parameter, so a type met twice looked like a cycle: `int (*)(int, int)` came out `function_ptr(int; unknown, unknown)` as soon as there were parameters. Each branch now gets its own copy.
- **The suspected mis-attribution did not happen.** Pass 1 left its subroutine context on the dump's last subroutine type, and pass 2 started with it. The formal parameters of a subroutine type before the dump's first subprogram therefore recorded that last type as their parent. Nothing was pushed onto it, because pass 2 pushed a parameter only inside an open subprogram, which is also why no list ever had parameters. That pass-2 branch and its state are gone.
- **Consumers of the new form.** Every reader of `c_type` strings was checked for a function-pointer type with `;`, commas, brackets and nested parentheses inside its own parentheses. Tier routing, ccall and thunk types, sizes and the by-value record facts do not change: each of them tests for `*`, `&`, `(` or `function_ptr(` before reading anything inside the parentheses, so a function pointer is `Ptr{Cvoid}` or `!llvm.ptr` there. Four consumers read the whole string for something only its outer type could mean:
  - **`cpp_to_julia_type` took an array's extents from the first `[`.** Two callbacks that each take a pointer to an array, `function_ptr(void; int[4]*)*[2]`, became `NTuple{8, Ptr{Cvoid}}`. A struct with that member is a 16-byte field read and written as 64, a record that is no longer natural, and a global loaded at 64 bytes. The extents are now the trailing run, which is how `parse_dwarf_dump`'s member-size fallback already read them. `int (*p[2])[4]` became eight ints the same way, before any of this.
  - **GeneratorC's `_struct_has_float_member` matched any `float` in a member's type.** So an array of callbacks taking a `float` counted as a float member, which on SysV makes a small blob passed by value an ABI-trap stub. An array is now judged by its element, which is a pointer here. `float*[4]` was the same false positive before.
  - **The callback docstring's `(signature: …)` text is escaped.** A callback without an example (see below) is documented with DWARF's signature as text, which now names every parameter type, and it is written into a `"""` docstring, where `\` escapes and `$` interpolates.
  - **`surface_types_only` now reaches the types a callback's signature names.** The reachability walk takes every identifier in a `c_type`. Those types are the ones a user needs to write the callback, which is the class `surface_types_extra` exists for. What a callback receives as `void *` stays unreachable: that is md4c's `MD_*_DETAIL`. No Hub package sets the key.
- **A callback without a header typedef gets its `@cfunction` example from DWARF** (John's decision). The example came only from the header typedef the parameter is declared with. So a callback spelled out in the declaration, `int (*cb)(int)`, had none, and nor had one whose typedef the header scan cannot read.
  - `_dwarf_callback_signature` builds the example from the DWARF signature. It strips exactly one pointer and splits the lists at depth 0. Each type is spelled the way the generator spells a parameter's ccall type, through `_ccall_param_type`: one function per generator, which the parameter loop now calls too.
  - There is no example for a variadic callback, a pointer to a callback (an out-parameter) or a type the wrapper cannot spell. Those keep the signature as text.
  - Both generators now document parameters through one function, `_param_docs!`, which replaces two identical copies of the loop.
  - Metadata built before this change spells every signature `function_ptr(R)*`, and an example from it would document a four-argument callback as taking none. So the build now marks its metadata `function_pointer_parameters`, and without the mark there is no example from DWARF.
- **Measured.** After devtests, each of the 13 built fixtures was rebuilt from its IR cache (`project_hash` deleted) and wrapped twice, with the parent commit's code and with this change.
  - Metadata: 4 fixtures change and 9 are identical. 15 function-pointer parameters (`c_type` and `function_pointer_signature`) and 2 struct members gain their parameter lists: stress_test 10 parameters, callback_test 2, determinism_test 2, and c_abomination_test 1 plus the 2 members. Its parameter is a function pointer that returns one, `function_ptr(function_ptr(double; float)*; int)*`. `type_registry` keys follow the strings; nothing in `src` reads them. No `julia_type`, size, offset, global or typedef changes.
  - Wrappers: 12 of 13 are identical, so the parameter-step refactor changed no line. determinism_test's one callback without a header typedef, `dt_run_raw`'s, now has the example `@cfunction(my_callback, Cint, (Cint,))` where it had the text `(signature: function_ptr(int)*)`. Every other fixture callback is declared with a typedef the headers spell, and keeps its example.
  - llama.cpp at its Hub pin, in a copy, DWARF only (nothing rebuilt or wrapped): the tables `parse_dwarf_dump` builds from its DLL have 190 function-pointer entries. Before, none had a parameter list; now 173 do, and the other 17 take none. With the signature text masked, those 173 entries are identical before and after: their `julia_type`s, sizes, offsets and recorded typedefs did not change. `ggml_backend_eval_callback` is `function_ptr(bool; int, ggml_tensor*, ggml_tensor*, void*)*`. Of the API's 21 callback parameters, 3 record no typedef. One is `llama_set_abort_callback`'s, whose definition spells the type out; its DWARF signature, `function_ptr(bool; void*)*`, gives `@cfunction(my_callback, Bool, (Ptr{Cvoid},))`. The other two are out-parameters that point to a callback (`ggml_log_callback *`), and get no example.
- **Tests.**
  - `test_dwarf_attribution.jl` (devtests §14) has two new testsets. One parses a GNU objdump of a C unit that clang emitted with every subroutine type after its users. It covers a typedef'd callback (`void*` twice, around `_Bool`, which is also the return type), a variadic one, a raw `int (*)(int, int)`, and struct members including a function pointer that takes a function pointer. The other puts a subroutine type before the first subprogram and one after it, with a struct between them.
  - `test_function_pointer_types.jl` (runtests, new) covers the consumers: array extents, the float-member check, reachability through a callback, and the docstring text in both generators. It covers the DWARF examples too:
    - The structural rules, with a mapper that names every type.
    - In both generators, one signature with and without a header typedef gives one example.
    - A declared record, one declared under a sanitized name (`baremodule`, so `Ptr{c_baremodule}`), an enum, an undeclared pointee and a callback parameter are spelled correctly.
    - No example for a variadic callback, a pointer to a callback, a reference, or `long double`, nor from older metadata.
  - `test_emission_determinism.jl` and `test_determinism_fixture.jl` now expect DWARF's example for their callbacks without a typedef, and still never the decoy's.
  - Each fix was checked by neutering it: no pass-1 collection, a shared `visited` (on the parameters, and on the return), no `...`, a subroutine context that never closes, the first-`[` regex, the whole-string float check, either generator's unescaped text, and a reachability walk that skips function pointers. For the examples: no DWARF example at all, variadic allowed, any pointer level, a split that ignores `<>`, either generator's raw `julia_type` in place of its parameter step, GeneratorC without `_as_declared`, and no metadata guard. Each fails its testset.
- **Verified** on Windows (MSYS2 CLANG64, LLVM/MLIR 23.1.3):
  - runtests: 2833 on Julia 1.12.7 and on 1.13.2. That is the parent commit's 2754, plus 69 in the new file and 2 in `test_emission_determinism.jl`, plus 8 `Symbol hygiene` checks that run only when the fixture libraries are already built.
  - devtests: 1389 plus 1 broken on 1.12.7 and on 1.13.2. That is the parent commit's counts plus §14's 18 new assertions and one in §8d. The broken one is the C in-process pipeline test, already broken on main. `Debug: static inspection` counts the `.mlir` dumps earlier runs left on disk, so it moves by one between runs.
  - `test/tools/abi_fuzz.jl` was not run: its type model has no function pointers and no pointers to arrays, so none of its units reaches the changed code.

### A type whose name several types share no longer crosses a call by value (2026-10-23)

Upgrading: rebuild (delete `.replibuild_cache/project_hash`) to record each conflicted name's sizes. A re-wrap alone traps conflicted records already, and treats every conflicted enum as differing in width.

- **What was wrong.** Types are keyed by their bare DWARF name. Since the entry below, `parse_dwarf_dump` keeps one definition per name and marks it `conflict` when the definitions are distinct types. Every reference by that name gets the kept layout, and a by-value crossing got it too. `FunctionGen.by_value_crossing` answered from the struct table before it consulted `record_abi`, whose own `conflict` would have made the crossing a trap. GeneratorCpp's ccall passed the kept Julia struct, and GeneratorC never asked. A function taking llama.cpp's `llama_vocab::impl` by value would have been called with another `impl`'s layout.
- **Measured first, read-only.** Each Hub package's shipped library was re-parsed with the new parser, and every function in its existing metadata was checked, members and bases included. Across 26 packages (9644 wrapped functions, 1549 of them taking or returning a record by value) and the 13 devtests fixtures, no function takes, returns or holds by value a record whose name is conflicted.
  - The Hub has 13 conflicted names in 6 packages: llamacpp 7, tinyxml2 2 (`MemPoolT<N>::Block`, `Item`), fmt 1, cmark 1, and two enums, `Type` in box2d and `ContentsType` in imgui.
  - The one by-value use is box2d's `b2Contact::AddType`, which takes `b2Shape::Type`. All five `Type`s are 4 bytes.
  - None of the 13 names is reached through a pointer or reference parameter, a method's receiver or a global either.
  - A stricter comparison found no other conflicts. Across the fixtures and the Hub, 758 record names have several definitions. Adding each placed member's float, integer or pointer class to `_layout_signature` marks none beyond the 12 records it already marks.
  - With this change, the new verdict over the same 9990 Hub functions, against libraries re-parsed by the new parser, traps none. box2d's `Type` records sizes `[4]`, so `AddType` stays callable. No Hub wrapper changes, so none was rebuilt.
- **Now a by-value crossing of a conflicted record is an ABI trap, and so is one of a record that holds such a record by value at any depth** (a member, an array member, a base):
  - `by_value_crossing` returns `:conflict`. `conflicted_within` walks bases and placed members, and stops at a record that names itself as its base: llama.cpp's kept `graph` and `extra_buffer_type` do, since a derived class has its base's bare name. `thunk_crossings` gives the reason, the thunk generator writes `// no thunk for …`, and GeneratorCpp's BRANCH 1 emits its trap stub. The stub's message says why for this cause; a layout missing from DWARF keeps its old text, word for word.
  - `is_ccall_safe` sends such a C++ function to the thunk path, so a `noexcept` or `extern "C"` one reaches the same trap.
  - GeneratorC traps it before BRANCH 0, so it gets neither an sret buffer nor a convenience overload, both of which would ccall. The shared varargs path (`generate_vararg_wrappers`) continues past both generators' traps, so it traps too, under every name it would define.
  - The stub (`_conflict_trap_body`, `_CONFLICT_TRAP_NOTE`) raises:
    ```
    ABI Safety Trap: cannot call 'f'. It takes `impl` by value, and distinct records in this library are named `impl` (8 and 16 bytes). RepliBuild keys types by their bare DWARF name and keeps one definition per name, which need not be the one this function means, so no call could pass it correctly. Keep the function out with [wrap] exclude_symbols.
    ```
- **An enum traps only when its definitions differ in width** (John's decision). An enum crosses as an integer of its width, so box2d's five `Type`s, which differ only in their enumerators, still cross as one `i32` and `AddType` stays callable. The parser now records `conflict_sizes`, the distinct byte sizes of all the definitions, on every conflicted entry. An enum entry without it (metadata from the entry below) is treated as differing.
- Not covered: a `Ptr{T}` or `Ref{T}` parameter typed with a conflicted name, a method's receiver, a global, and a field of another record still get the kept layout on the Julia side. The measurement found no such use in the Hub. See Open problems in CLAUDE.md.
- **Tests.** Each fix was checked by neutering it.
  - `test_conflicted_names.jl` (runtests) uses a synthetic two-unit dump: two `impl`s, two 4-byte `Mode`s, and a 1-byte and a 4-byte `Kind`. It checks the sizes the parser records and every verdict: direct, qualified, a member, an array member, a base, nested, a self-based record, by address, the enum widths, and metadata without sizes. It also checks the thunk generator's skips, `is_ccall_safe`, and both generators' stubs (varargs included). A layout missing from DWARF must keep its message. All 10 neuters (parser, verdict ×2, walk ×2, routing, GeneratorC, varargs, enum width, the C++ message) fail it.
  - `test_conflict_trap_fixture.jl` (devtests §8e) builds `test/conflict_trap_test/` (two C++ units: `impl`, `Mode` and `Kind` in two namespaces) and `test/conflict_trap_c_test/` (two C files, two `struct state`s) from source. It checks the sizes in the real metadata, that each trap has no tier row and no thunk, and that every other function keeps its tier. A child process then calls everything. The traps raise; `Duo`, a pointer to an `impl` and `Mode` return the right values, through Tier 3 and through thunks. Neutering the parser, the verdict, the routing or GeneratorC fails it.
- **Verified** on Windows (MSYS2 CLANG64, LLVM/MLIR 23.1.3):
  - runtests: 2893 on Julia 1.12.7 and on 1.13.2. That is the entry below's 2754 plus this entry's 131, plus 8 that `test_symbol_hygiene.jl` asserts only once the mi_test and vi_test fixtures are built: a first 1.12.7 run in a fresh tree, before any devtests, gave 2885.
  - devtests: 1431 plus 1 broken on 1.12.7, 1430 plus 1 broken on 1.13.2. That is the entry below's 1371 and 1370 plus §8e's 60. The broken test is the C in-process pipeline, as before. The one count apart is still `Debug: static inspection`, which follows the `.mlir` dumps on disk.

### The same source wraps the same on every Julia release and after every upstream edit (2026-10-23)

Upgrading: rebuild (delete `.replibuild_cache/project_hash`) to get the DWARF changes. A re-wrap alone gets the generator's. A C++ package's wrapper changes once: the kept definition of a name that has several moves to the content-chosen one, and lambda closure types leave. The first build after the change also compiles every TU once more, because IR file names changed.

A dry run of an unattended llama.cpp bump (b11819 → b11828, nine upstream commits, no public header change) built, wrapped and passed `test_deep.jl` with 0 API changes, yet the wrapper had about 1000 changed lines. Re-running the same source on Julia 1.12.7 and 1.13.2 separated the causes. A CI job that judges a bump by diffing the wrapper could not have read that diff.

- **DWARF extraction kept the last definition it met, in a `Dict`'s order.** `parse_dwarf_dump` keys types by their bare DWARF name and walked `type_refs`, a `Dict` keyed by DIE-offset strings, so the last definition of a name in that Dict's order was the one written. That order is the hash order of the offset strings, which changes with the Julia release (1.12 and 1.13 hash strings differently) and with every shift of the offsets, i.e. every upstream edit. Measured on llama.cpp: same source and path on 1.12.7 against 1.13.2 gave 2 struct sizes and 21 layouts that differed; nine upstream commits on one Julia gave 2 sizes and 16 layouts. Two kinds of names have several definitions:
  - **The same type, spelled differently.** C and C++ compile units both define ggml's records: `_Bool` against `bool`, a C11 anonymous union member `_anon1` against C++'s named `data` (`GGML_COMMON_AGGR_U`), and only a class's vtable home carries `__clang_vtable`. These now differ only in spelling, and one of them is kept by content.
  - **Distinct types sharing a bare name**: six pimpl `impl`s, two `input_decision`s, two `llm_graph_input_kpool`s. A bare-name key can describe only one. The one kept is now chosen by content and marked `"conflict"`, and the build prints which names they are. Keys stay bare: `resolve_type`, every member and signature `c_type`, and the generators' class lookup (`_cpp_innermost_scope`) all name types that way, so qualifying the keys is a change across all of them, not done here (see Open problems in CLAUDE.md).
  - `_canonical_definition` keeps the definition whose sorted-key text (`_canonical_text`) sorts first, and marks `conflict` when the definitions disagree on `_layout_signature`. `_layout_signature` covers kind, size, alignment, each placed member's offset and size, and each base's offset. Enums, globals (a C++17 inline variable is defined in every unit that uses it) and the typedef table are chosen the same way. Every pass where one DIE can win over another now walks `_die_order` (dump order), never `type_refs` itself. That includes the anonymous-aggregate naming pass, which sorted the offset strings: `"0xff00"` sorts after `"0x10000"`, so an offset gaining a digit reordered two parents.
  - The choice depends on the definitions only. Neither the Julia release, nor the DIE offsets, nor the order of the compile units moves it.
  - `children_by_parent` is built in dump order too, so a record's children are in declaration order. Template parameters would keep their written order, but none are parsed from a GNU dump today (see Not Yet Built).
- **Lambda closure types are no longer emitted** (John's decision). A lambda stored in a `std::function` or a `std::tuple` has a closure class declared at the lambda, in the project's source, so the provenance gate kept it. The anonymous-aggregate pass named it after the libc++ record that holds it, `__func<(lambda at <abs path>:<line>:<col>), …>`. llama.cpp had 53 of them. No function, global or other struct referenced any of them. They appeared only in `STRUCT_SIZES`/`STRUCT_OFFSETS` and in one another, and they changed name whenever the checkout moved or the source above the lambda gained a line: 602 of the dry run's changed lines. An anonymous type named after a parent the gate drops is now dropped with it (`drops_type`, transitively). A project record's own anonymous members are kept.
- **`Managed*` blocks are emitted in sorted order.** GeneratorCpp iterated its `deleters` Dict, so the same metadata gave 17 blocks (280 lines) in another order on 1.13.2.
- **A callback's `@cfunction` example is its own typedef's, or there is none.** The example came from whichever header typedef's name best matched the parameter's or the function's name. Ties and a first-entry fallback followed `Dict` order, and the pick was often another callback's: `ggml_backend_compare_graph_backend` documented a signature unrelated to its `ggml_backend_eval_callback` on both Julias, and `ggml_backend_cpu_set_abort_callback`'s example was wrong on 1.12.7. The DWARF parser now records the typedef a function-pointer parameter is declared with (`function_pointer_typedef`, the innermost of a typedef chain), and both generators take that typedef's header signature (`_callback_typedef_signature`). A parameter without one got no example, since DWARF's own signature had no parameter list. It has one now, and gives the example (see "Function-pointer types carry their parameter lists" above). The metadata key needs a rebuild; a re-wrap of older metadata has no examples.
- **More `Dict`-ordered emission and lookups, found by sweeping both generators and the thunk generator.** None of these was in the dry run's diff, because llama.cpp exercises none of them:
  - Global accessors and header-only enums were emitted in Dict order (both generators).
  - Of several metadata keys that sanitize, or fuzzy-match, to one name, the first met was used: `julia_to_cpp_struct`, the nested-struct size lookups, `_fuzzy_dwarf_lookup`, and FunctionGen's `_fuzzy_struct_lookup`, which picks a thunk's by-value layout. Each now takes the smallest key.
  - StructGen emitted aliases in Dict order. When an enum and a record shared a bare name, which one `!Struct_<name>` described depended on that order too. It is now the enum's, which is what `by_value_crossing` already decides.
  - The JLCS generator's vtable declarations, type_info ops and vcall table, the STL thunks and the array-view thunks now iterate sorted.
- **IR file names use SHA-256** (`_ir_dir_key`, through `_key_feed!`) of the source directory, after `_canon_path`. With `Base.hash`, switching Julia renamed every IR file: llama.cpp compiled all 226 TUs again, and `build/` kept both sets (2.4 GB). The templates TU's `.key` fingerprint had the same flaw. The first build after this change compiles every TU once more. The old `<src>-<8 hex>.ll` set is left in `build/` and is safe to delete (`clean` does).
- **Docs.** `calling.md` said a function pointer's signature is in its docstring. It was there only when the parameter is declared with a typedef the headers spell, until DWARF's signature gave one too (see "Function-pointer types carry their parameter lists" above).
- **Tests.** Each one was checked by neutering its fix.
  - `test_emission_determinism.jl` (runtests). Synthetic objdump DWARF laid out per compile unit. The same units in six orders and offsets give one set of tables. Spellings are kept by content and distinct types are marked. The closure goes with its libc++ parent, and a project record's anonymous union stays. The typedef is recorded through a chain. Both generators' text does not change when every metadata Dict is rebuilt at another capacity and in another order. Globals, header enums and `Managed` blocks are sorted. Callback examples come only from the parameter's typedef. The fuzzy lookups and StructGen give one answer for every Dict layout. Golden SHA-256 values cover the IR name and the templates fingerprint. Each neutered fix, including the old last-writer-wins loop, `Managed` in Dict order, the name-similarity scoring and `Base.hash` names, fails its testset.
  - `test_determinism_fixture.jl` (devtests §8d, `test/determinism_test/`). A C unit and two C++ units with ggml-style shared headers, two pimpl `impl`s, a lambda in a `std::function`, a class with a vtable home, three globals and a decoy callback typedef, built from source. The real objdump DWARF gives the same tables at three offset shifts and in three unit orders. In the metadata, the C spellings are kept, `impl` is marked, there is no closure, and `dt_hooks_u` is present. Each source has exactly one IR file, named by a SHA-256 the test computes itself. The wrapper has `Managed` blocks and globals in sorted order, the typedef's `@cfunction` example and no other. Re-wrapping from a metadata file with every object's keys reversed gives identical text. All eight neutered fixes fail it.
- **Verified** on Windows (MSYS2 CLANG64, LLVM/MLIR 23.1.3):
  - runtests: 2754 on Julia 1.12.7 and on 1.13.2 (v4.3.0 on this box: 2694, plus the new file's 60).
  - devtests on 1.12.7: 1371 plus 1 broken, which is v4.3.0's 1331 plus 1 broken (the C in-process pipeline test) and §8d's 40.
  - devtests on 1.13.2: 1370 plus 1 broken. The one count apart is `Debug: static inspection`, which asserts once per `.mlir` dump on disk. `.debug/` outlives `clean_test_dir`, so that count follows the files earlier runs left. vi_test's Tier 2 module text hashed to the same dump name on both Julias.
  - **Every built devtests fixture wraps the same on both Julias.** After devtests, each of the 13 built fixtures (C and C++) was re-wrapped from the same build on 1.12.7 and on 1.13.2: 13 identical, generation time aside. The v4.3.0 generator on the same metadata gives 7 that differ: `Managed` order (aot_test, determinism_test, mi_test, stress_test), the callback example (callback_test, c_abomination_test: a different guessed signature on each Julia) and global order (c_sret_test).
  - **llamacpp**, at its Hub pin b11819, copied to a short path and built cold. The Hub clone was not touched.
    - Built and wrapped on 1.12.7, then wrapped from the same build on 1.13.2: identical, 60336 lines, thunk manifest too.
    - Rebuilt on 1.13.2: all 226 IR files were reused (`compile: 226 cached`), and the metadata is equal key for key. The wrapper differs only in `LIBRARY_SHA`, because lld writes the link time into the PE header, so every relink gives a new DLL.
    - Against the Hub's wrapper (v4.3.0 code, same pin): 1053 functions with no signature change, 1088 API functions at the same tiers, 0 trap stubs before and after. The 53 lambda types are gone. The one-time move to content-chosen definitions changes 4 sizes and 13 layouts. The sizes are 4 of the 7 conflicted names (`extra_buffer_type`, `graph`, `graph_mtp`, `impl`, `input_decision`, `layer`, `llm_graph_input_kpool`). The layouts are spellings: the C unit's (`block_q4_K` keeps `_anon1`, `ggml_cplan` and `ggml_compute_params` keep `_Bool`), and a vtable home's `__clang_vtable`, which is no field, on 9 classes. `extra_buffer_type` is the one conflicted name among them.
    - `test_deep.jl` with the nomic model: 33/33.

### A link longer than one Windows command line goes through a response file (2026-10-22)

- **A C++ build with enough translation units could not link on Windows.** CreateProcess accepts at most 32,767 characters of command line, and the link put every per-TU `.ll` on one `llvm-link` command line. The Hub's llamacpp with ggml-vulkan (384 TUs) came to ~39,000 characters from its checkout depth. llvm-link never started, and the `clang++ -shared` fallback, handed the same list, failed with `ENAMETOOLONG`. The CPU-only build (226 TUs, ~25,000 characters) fits.
- **Long input lists go to a response file.** On Windows, when a link's command line would pass 30,000 characters, `Compiler._args_with_response_file` writes the inputs to `build/<name>.rsp` and passes `@<file>`. Flags stay on the command line. It covers llvm-link in `link_optimize_ir`, both `clang -shared` calls in `create_library` (the IR list and the per-TU objects), and `create_executable`.
  - llvm-link reads a response file by Windows rules, but the clang driver reads it by GNU rules, where `\` is an escape (measured: `C:\Users\…` reached clang as `C:Users…`). So each input is written double-quoted with `/` separators, which both read the same. A path holding a quote or a line break is refused.
  - Off Windows nothing changes.
- **A program that never started is reported as one.** `BuildBridge._run_command_impl` returned a spawn failure as `("Error: <the whole command>", 1)`. So `link_optimize_ir` warned "llvm-link failed (exit 1)" about a tool that had not run, and 45 KB of command reached the log. It now returns `BuildBridge.SPAWN_FAILED` (-1) and "could not start <program> (<n> arguments, <chars> characters of command line): <reason>". The llvm-link warning then says the tool was not run, and why.
- **The C bucket's JLL clang is reported when it does not start, not replaced.** `_clang_for_c_bucket` caught every error and ran the system clang instead. So a JLL clang that loaded but did not start would have silently become a system-clang build of the C bucket: a binary the OS refuses to run (Smart App Control refused Clang_unified_jll's pkgimage and libclang.dll on 2026-10-18), or a command line past the limit. That is the IR-version mismatch the bucket exists to prevent, with nothing to explain it. Such a failure now returns `SPAWN_FAILED`, with a message that names the JLL binary and says the system clang was not used in its place. The fallback stays for a Clang package or JLL that cannot be loaded (`_jll_clang()` returns `nothing`).
- **Tests.**
  - test_response_files.jl (runtests): the writer's threshold, both host spellings, the file's encoding, the refusal, and the four call sites; then spawn failures: a missing program on every host, and on Windows a 40,000-character command line. Then the C bucket: the real JLL clang given a 200 KB argument (no host starts that), a JLL clang whose binary is missing, and a JLL that cannot be loaded, which still falls back. Neutering the writer, the spawn check, or the C-bucket report fails its testset; with the old catch-all, the missing-binary case ran the system clang and returned 0.
  - test_link_cmdline_limit.jl (devtests §19): the real llvm-link and clang read a forced response file on every host, from a directory with a space. Then 200 one-line TUs at a deep path build end to end; on Windows that link passes the limit. With the writer neutered, that build fails with `ENAMETOOLONG`.
  - TestSupport gains `:llvm_link`, found on the `PATH` that `with_llvm_env` sets.
  - The Hub's llamacpp with ggml-vulkan, built cold from a 70-character package path (the Hub checkout's is 64): llvm-link read all 384 inputs from `build/llamacpp_link.rsp`, test_deep.jl passes 33/33, and all 13 layers run on the Vulkan GPU.
  - On main with #25 merged: runtests 2803 on Julia 1.13.2 and 1.12.7; devtests (1.13.2) 1384 plus 1 broken (already broken on main). Two existing testsets count what is on disk: "Symbol hygiene" adds 8 once the MI/VI fixtures are built, and "Debug: static inspection" adds 1 per `.mlir` file in vi_test's `.debug/`.

### AOT thunks are compiled by wrap, in one pass (2026-10-22)

- **A new `[compile] aot_thunks = true` package needed `build` and `wrap` twice.** `build` compiled the thunks library, but which thunks a wrapper binds is decided by `wrap`'s generator, which saved that set to `thunk_manifest.json` only afterwards. With no manifest yet, the first build guessed: a thunk for every function in the metadata.
  - One thunk the guess could not compile or link sank the whole library (on Windows every function a thunk calls must resolve at link time), so the first wrap fell back to JIT.
  - Or the wrap bound a thunk the guess lacked, and refused.
  - Either way only a second build and wrap, reading the manifest, converged. The 2026-09-10 fix made that second pass reachable; it did not remove it.
- **`wrap` compiles the thunks now, as its last stage.** The C++ generator decides the set, writes the manifest, then calls the AOT stage with exactly that set, and `_assert_aot_thunks_present` checks the library's exports. The stage is `ThunkBuilder.build_aot_thunks(config, lib; needed_symbols)`, passed down by `Wrapper.wrap_library` (`aot_compile`). One derivation, one pass. `build` no longer compiles thunks, and `wrap` takes the time it used to spend on them.
- **When the stage writes no library**, the generator throws `AOTStageFailed` and `wrap_library` generates the wrapper again with JIT dispatch, as a missing library did before. `build_aot_thunks` returns whether it wrote the library.
- **Messages.** The export check no longer tells you to re-run `build()` and `wrap()`: a missing symbol now means the MLIR generator was asked for it and emitted no thunk. The load-time messages say to run `wrap()` again rather than rebuild.
- **Docs.** config, Ship a package, internals and the MLIR page say `wrap` compiles AOT thunks. The internals and MLIR pages also said AOT thunks need no MLIR at run time. They need `libJLCS` there, as Ship a package already said.
- **Tests.**
  - test_aot_thunks.jl (devtests §5c): a cold `build` leaves no thunks library, and the first `wrap` compiles exactly the thunks it binds. Against main's code the same test fails there, because build's guess also compiled thunks for the Tier-3 `extern "C"` factories.
  - test_thunk_manifest.jl: the stage gets the generator's set once, after the manifest; `wrap_library` falls back to JIT when the stage fails; the export check still refuses a stage that reports success without a library. Removing the stage call, the fallback, or the manifest-first order each fails its testset.
  - imgui, the smaller of the two Hub packages that use AOT, built cold from a copy (the Hub clone was not touched). Main's first pass compiled a 731.5 KB thunks library from the guess, and its second pass the 696.0 KB exact set. This branch compiles the 696.0 KB set on the first wrap (1384 AOT call sites, no JIT), and imgui's test_deep.jl passes 202/202 against it. imgui's guess happened to compile on this box, so it does not show the two-pass failure itself.
  - runtests 2677 on Julia 1.12.7 and 1.13.2; test_aot_thunks.jl 175 on both; devtests (1.12.7) 1320 + 1 broken (already broken on main). The docs build has no new warnings.

### The registry builds a project where it lives, vendors that build, and adds it to the Julia environment (2026-10-21)

- **A project builds in its own root, and only there.** `discover`, `build` and `wrap` already worked in the project. `use` did not: it built a copy of the project's sources that `register` had staged inside the registry, because the stored TOML's relative `root` pointed there.
  - Two projects with the same relative paths overwrote each other's staged sources, so `use("twin_a")` loaded twin_b's library.
  - Edits to the project never reached `use` until it was registered again.
  - A registered project's first `use` compiled it a second time.
- **`register` vendors the project's own build.**
  - An entry points at the project's TOML.
  - `register` runs `build` and `wrap` on the project in place, which is a cache hit when they are current, and copies the output to `~/.replibuild/builds/<hash>/`, keyed on `hash_config`.
  - It writes `~/.replibuild/packages/<Module>/`, a Julia package whose entry file includes that vendored wrapper.
  - It adds that package to a Julia environment: `env`, by default the `@v#.#` one; `:active`, a path, or `nothing` are the alternatives, and `REPLIBUILD_JULIA_ENV` changes the default. `using <Module>` then loads it.
  - An environment without RepliBuild gets the running copy, which generated the wrapper. A package's own Project.toml, one with a `name`, is never changed.
  - `register(toml; build=false)` records the project only.
- **`use`** loads the vendored build while the project's inputs still hash to it. After an edit it rebuilds and wraps the project in place, vendors the result, and points the package at it. It loads the last vendored build, with a warning, when the project has moved or been deleted.
- **Vendored builds are immutable folders.** A session that has a build loaded keeps it. On Windows no open DLL is ever overwritten: re-vendoring rewrites the package's small entry file.
- **The package's entry file** uses `Base.include(Base.__toplevel__, …)`. A package file is evaluated in `Base.__toplevel__`, where a bare `include` does not exist, and the wrapper defines its own module.
- **`unregister`** removes the vendored build, the package and its place in the environment. It never removes the project's files; the old code deleted the stored TOML, which is now the project's own.
- **`discover`:** a bare `discover` no longer registers, since there is nothing to vendor yet. `discover(...; build=true, wrap=true)` ends with `register`.
- **Entries registered by an earlier RepliBuild** point at their registry copy and keep building it until registered again.
- **Tests no longer touch the user's registry or Julia environments.** devtests' chained `discover` had registered fixtures in the real `~/.replibuild` on every run. Both suites now set `REPLIBUILD_HOME` to a temp dir and `REPLIBUILD_JULIA_ENV=none`.

### User docs and messages say what RepliBuild does; registry entries get their own folders (2026-10-21)

Two checks found these. One followed the user docs alone, as a new user, in a fresh environment: a small C library and a small C++ library, the registry, and six deliberate mistakes. The other audited every user-facing message. Every call in the walkthrough returned the right value; what failed was the guidance around it.

- **Registry (behaviour).**
  - Every entry staged its project into one shared folder, and a relative `root` resolves to the stored TOML's folder. Two projects with the same relative paths overwrote each other's sources, so `use("twin_a")` loaded twin_b's library.
  - Each entry now has a folder of its own (`_entry_dir`), holding its build tree too. Registering again replaces the directories it staged, and `unregister` removes the folder. An entry registered before this keeps the shared folder until it is registered again.
  - `use(name; force_rebuild=true)` now builds from nothing (`build(clean=true)`). It used to re-wrap only: an unchanged project hash skipped the build, so metadata from an older RepliBuild survived the call meant to replace it.
- **`discover(path; build=true, wrap=true)`** on a project that already had its TOML returned before building or wrapping, silently. It now keeps the TOML and runs both.
- **`wrap` without `compilation_metadata.json`** asked "Did you compile with -g flag?", although RepliBuild always passes `-g`, then fell back to `wrap_basic`. `_assert_base_calls_qualified` refuses that function's output, so the fallback could never succeed. It is now an error that says to run `build`.
- **`check_environment()`**:
  - A `libJLCS.dll` that would not load because `clang64\bin` was missing from PATH was reported as built against an LLVM that is gone, with the advice to rebuild. It now says which of the two it is (`_clang64_bin_off_path`).
  - The MSYS2 probe read `MSYSTEM`. Julia started from PowerShell was told to switch to the CLANG64 shell, and Git Bash (which sets `MSYSTEM=MINGW64`) got a C++ ABI warning while every tool came from clang64. It now reads where `clang++` lives.
  - New probe: `llvm-dwarfdump`. Every JIT C++ wrapper runs it, by that bare name, when it loads; Tier 2 now requires it.
  - The summary said "C and C++ wrappers will build" on the C bucket's evidence alone. It now has a separate C++ line, decided by `clang++` and `llvm-config`.
  - "Tier 2 unavailable" said C++ "falls back to ccall where it can". It now says what is actually left: a C++ wrapper's noexcept functions whose arguments ccall can pass.
  - The install advice:
    - Debian/Ubuntu now lists the MLIR packages that `llvm.sh` does not install.
    - Windows says to put `clang64\bin` on PATH, and the cmake advice is per platform.
    - The dialect build line is written with `/`, because bash strips backslashes, and names `Pkg.build` on Linux.
- **The build's load check** reported a Smart App Control block, and a DLL missing from PATH, as "unresolved symbols". `_load_failure_message` now tells the three apart.
- **Registry messages.**
  - `search` ended with "Install: RepliBuild.use(...)", which fails for an unregistered name. It now prints the register-then-use steps.
  - `use`'s error for a name not in the registry now mentions the Hub.
  - `list_registry`'s "cached / not built" looked under the TOML's hash, but builds are stored under `hash_config`, so it always said "not built". It now says whether `use` has built the entry.
  - `unregister`'s removal of cached builds had the same mismatch, and is gone.
- **Messages that named the wrong fix.**
  - "Run discover() first to find C++ sources" appeared for a project discover had already scanned.
  - The generated stale-wrapper warning said only "Re-run wrap()". A fix in what `build` extracts also needs `build(toml; clean=true)`.
  - The FFI trap and the strict-mode type error recommended an internal function. They now name `[types.custom]` and the other `[types]` keys.
  - `clean` on Windows now says that a loaded library blocks the delete.
  - The "Run … first" messages print the path with `repr`, so it pastes into Julia.
- **Docs.**
  - install: where the dialect lives for a `Pkg.add` install and when to rebuild it; `llvm-dwarfdump` on PATH; binutils on Linux; the full Windows setup; Smart App Control.
  - calling: how to construct and destroy a C++ object (`T()` is a zeroed value, not a construction); `Managed*` and `_safe` as they are generated; by-value versus pointer struct parameters; argument types; `libc_free`; when `dispatch_tier` exists.
  - Ship a package: a C++ wrapper needs libJLCS where it runs, JIT or AOT, plus the Windows runtime DLLs.
  - Registry: `use` builds from the copy `register` made.
  - Troubleshooting: the Windows loader cases and calling errors.
  - API: `LIBRARY_SHA`, not `BUILD_ID`.
  - The changelog page covers 4.1 to `main` and says which fixes need a rebuild rather than a re-wrap.
  - README: the broken WINDOWS_PORT.md link, and the stale autocrlf step.
  - WINDOWS_PORT.md marks its setup section superseded, and its one open item closed by `f99e07f`.
- **Generated wrappers** change only in the text of those two messages: the stale-wrapper warning and the FFI trap.
- **Tests:**
  - `test_user_messages.jl` (new, runtests).
  - Four new testsets in `test_registry.jl`.
  - Each of the seven code fixes was undone, using its exact method signature. Each time, its own testset failed.
- **Verified** on Windows (MSYS2 CLANG64, LLVM/MLIR 23.1.3):
  - runtests: 2660 on Julia 1.12.7 and on 1.13.2.
  - devtests (1.12.7): 1318, plus the 1 broken test already broken on main.
  - A local docs build: no broken links or anchors.

### Tier 2: a tiled record's bitfield is read where its body puts it (abi_fuzz X9; 2026-10-21)

- **A record holding a bitfield could reach the callee with the bitfield, or members after it, wrong.**
  - `is_struct_packed` calls a record packed when its member sizes sum to its size, and its thunk body then tiles the members end to end (`get_julia_offsets(info, true)`).
  - The marshal that copies the Julia value into that body reads each member at its DWARF offset. A bitfield has none, and `_dwarf_member_offsets` then fell back to aligned guesses for the whole record.
  - On MinGW a `#pragma pack(1) {unsigned; unsigned long long : 7}` is 12 bytes, with the bitfield's own 8-byte unit at 4. The body put the unit at 4, but the marshal read it from 8: the callee got four bytes of the record and four from past its end.
  - A member without a DWARF offset is now read where the body puts it.
- **A matching sum is no longer taken for a tiling.** `is_struct_packed` also requires every member with a DWARF offset to sit at it, and every bitfield's bits to lie inside the unit the tiling gives it.
  - MinGW lays bitfields out MS-style, one declared-size unit per run, so its exact sums are real tilings.
  - Itanium packs a bitfield into the neighbouring bytes: `{short; int : 4; short}` sums to its 8 bytes with the second short at 4, not 6. Such a record now crosses as its bytes.
- **Tests:**
  - `test_thunk_byte_regions.jl` (runtests) checks the offsets of the three failing shapes (fuzz units 12, 31 and 39), the marshal they produce, and the Itanium counter-example. With the offset fix removed 4 checks fail; with the tiling check removed, 5.
  - `cpp_routing_test` gains `PB12`, passed and returned live. Without the fix, `pb12_sum` read `m2` as 0.
- **Fuzzer, C++ mode, seeds 1–40, Julia 1.13.2:** the 15 failures left after the merged fixes pass, and nothing regresses. That mode now has no failures: against the base, all 153 pass.

### Tier 2 thunks: unions and bitfield records cross by value as their bytes; `#pragma pack` bodies stay packed (abi_fuzz X2, X8; 2026-10-20)

- **X2: a union or bitfield record passed by value reached the callee as its first byte, or crashed it.**
  - A record with no field-by-field body (a union, a bitfield record, overlapping members) is `!llvm.array<N x i8>` to StructGen, and the thunk passed and returned it as that array.
  - LLVM splits an array argument into one register per element, so the callee read byte 0 and whatever the other registers held. On Win64, which passes a record of any size but 1, 2, 4 or 8 by reference, the callee read that byte as an address.
  - Such a record now crosses as `_byte_blob_type(N)`, a packed struct of the same bytes, in both directions. The dialect's SysV and Win64 classifiers place it as C places a record without float members.
  - On SysV, one of 16 bytes or less that may hold a `float` or `double` is refused with a trap stub (`_byte_region_unclassifiable`). C passes it in SSE registers, and its bytes cannot say which ones. Win64 crosses a record by size alone, so nothing is refused there.
- **X8: a `#pragma pack` record holding a pointer-aligned record got an unpacked thunk body.**
  - `_sized_member_types` measured an alias member (`!Struct_X`) as X's bytes, alignment 1, while the body emitted the alias, which has X's alignment.
  - The natural-layout check accepted the member at offset 4, LLVM moved it to 8, and the body came out 4 bytes larger than the record.
  - The member is now measured as what is emitted, so the body is packed.
- **Tests:**
  - `test_thunk_byte_regions.jl` (runtests) checks the X8 body, which records are byte regions, the SysV and Win64 verdicts, and the declarations a thunk module gets. With each fix removed in turn (the X2 crossing, the SSE refusal, the X8 measure), 5, 1 and 2 checks fail.
  - `cpp_routing_test` gains the unions `U4` and `U12`, the bitfield record `BF8` and a `#pragma pack(4)` record `PK28`. `test_cpp_record_routing.jl` (devtests) checks that each routes to Tier 2 and calls each live.
  - `make_u4`, `make_u12` and `make_bf8` return each record by value through a thunk, live, and pass it back in. That takes X1 (the record Julia allocates) and X2 (the thunk receiving it as C returns it) together.
  - The repros `X2-18-cpp-call_f2-union`, `X2-53-cpp-call_f3-bitfield`, `X2-99-cpp-call_f1-bitfield` and `X8-49-cpp-call_f4` pass.
- **Fuzzer, with this entry, X1/X5/X6 and C2/I1/M1 together, compared with the base on Julia 1.13.2:**
  - C++ mode, seeds 1–40: failures drop from 153 to 15. 138 checks go from FAIL to PASS, 95 more than X1/X5/X6 alone, including `9/cpp ret/f5`, and none the other way.
  - The 15 left are calls that pass a record holding a bitfield. Some members arrive wrong: the bitfield, or members laid out after it. Tier 3 passes the same calls. That is X9, fixed in the entry above.
  - C mode, seeds 1–106: no failures. Identifier mode, seeds 1–40: the same verdicts as C2/I1/M1 alone.

### Tier 2 and C++ accessors: unions and bitfield records move through their bytes; wide bitfields (abi_fuzz X1, X5, X6; 2026-10-20)

The C++ generator emits a named union and a bitfield record as a `mutable struct` whose one field is the record's C bytes. In Julia such a type is a reference, and three places moved one as if it were not.

- **X1: every Tier 2 function returning a union or bitfield record threw `UndefRefError`.**
  - `JITManager._invoke_call` allocated the sret buffer as `Ref{T}()`, which is an undefined reference for a mutable `T`, and the ccall conversion threw.
  - It now allocates the record, zeroes it, and hands the thunk the address of its bytes, both through the Windows guard and in the direct call.
  - A mutable type with no inline byte layout is refused before the call.
- **X5: accessors read a union or bitfield-record member with `unsafe_load(Ptr{T}(p))`**, which reads C's bytes as an object reference.
  - The bitfield-record accessor and the blob `getproperty` now build such a member from its bytes.
  - The blob setter stores the bytes back (new `_blob_store_expr` kind `:mutable_record`).
- **X6: bitfields wider than 32 bits.**
  - The getter loaded a `UInt32` and masked it with a mask that does not fit, so it always threw. It could also read past the record, and there was no setter.
  - The getter and a new setter gather exactly the bytes the field spans, into an integer wide enough for them. A field over 32 bits reads as `UInt64`.
- X4's repro already passed on this base (ef8f822 sizes the member, which then degrades to bytes).
- **Tests:** `test_cpp_mutable_records.jl` (runtests). It evaluates the generated accessors in a scratch module and returns a record through `_invoke_call` from a Julia callback standing in for the thunk.
  - With each fix removed in turn, 1, 2 and 2 checks fail.
  - The repros `X1-48-cpp-call_f1`, `X5-73-cpp-access_R3` and `X6-31-cpp-access_R4` pass.
- **Fuzzer, compared with the base** (C++ mode, seeds 1–40, Julia 1.13.2):
  - Failures drop from 153 to 110; 44 checks go from FAIL to PASS.
  - One went the other way: `9/cpp ret/f5`, a crash inside a callee whose call check fails on both runs. That callee takes a bitfield record by value (X2, open on that branch), so whether it crashes depends on what the misplaced registers hold.

### Tier 3: one refused function stays one; records are spelled as declared; module names are identifiers (abi_fuzz C2, I1, M1; 2026-10-20)

- **A `long double` parameter could refuse the whole wrapper (C2).**
  - BRANCH 0, the explicit-sret path, never applied the `long double` trap.
  - So a function that took a `long double` and returned a record through a hidden pointer got a ccall that declared the `long double` as `Any`, and `_assert_no_any_ccall_argument` refused the whole module.
  - BRANCH 0 now leaves such a function to BRANCH 2, which emits its trap stub, and the rest of the library wraps.
  - No `long double` support was added.
- **A record named with a Julia keyword broke the wrapper (I1).**
  - Records and enums are declared under `_sanitize_c_type_name` of their C name (`baremodule` becomes `c_baremodule`).
  - Signatures, however, took the metadata's raw spelling unless it held `<>`, `::` or other non-identifier characters. `ccall(..., baremodule, ...)` reached a type position, and the module failed to parse.
  - GeneratorC now re-spells return and parameter types through `_as_declared`, a table of the names the sanitizer changes. That covers `Ptr{…}`/`Ref{…}` and `Any` parameters named by their C type.
  - Names the sanitizer leaves alone are untouched, so ordinary wrappers are byte-identical.
  - `begin` and `elseif` were missing from both sanitizers' keyword lists, so `typedef struct {…} begin;` emitted `struct begin` and the wrapper did not parse. Both lists now escape every word the parser rejects as a type name; `test_enum_underscore_name.jl` checks each word against the parser for both generators.
- **A project directory starting with a digit gave a module that did not load (M1).**
  - `get_module_name` produced `3cCallF21`, and `module 3cCallF21` parses as a module named `3`.
  - The derived name now gets a `_` prefix, or becomes `Wrapper` when nothing is left.
  - `_assert_wrapper_parses` now refuses a module whose name is not an identifier.
- **SysV: a blob return of 16 bytes or less whose fields' alignment cannot be proven is refused**, as the parameter path already did. An unaligned field would make it MEMORY class while its byte image comes back in registers. Win64 is unaffected.
- **Tests:**
  - `test_c_sret_classification.jl` covers C2, I1 and the SysV case, for both ABIs. `test_function_name_derivation.jl` covers M1.
  - With each fix removed in turn, 6, 10, 2, 3 and 1 checks fail.
  - The fuzzer repros `C2-31-c-load` and `I1-11n-c-load` pass.
- **Fuzzer, compared with the base on Julia 1.13.2** (C mode, shape seeds 1–106 and identifier seeds 1–40):
  - C2's 4 failures pass. The 96 checks behind the 4 refused wrappers now run: 86 pass, and 10 are `long double` stubs.
  - Identifier passes go from 61 to 101, and no failure from a keyword-named type is left.
  - Nothing that passed before fails. Unit 33n now loads, and 9 of its checks fail on names that shadow Base bindings (I4/I5), which are still open.

### Enum and typedef'd members have a size, and the C++ struct emitter can take them (2026-10-18)

- **`parse_dwarf_dump` gave three kinds of member size 0**: an enum member, a
  member whose type is a typedef of a record or an enum, and an array of records.
  It sized a member from its C type's spelling and a lookup of record names.
  `_die_byte_size` follows the member's type DIE instead. A typedef or a qualifier
  leads to its target, and an enum or a record gives its `byte_size`. An array is
  its element times its dimensions, and a pointer or a reference is 8. On the
  Hub, 1,908 member sizes go from 0 to a size, in 23 of 26 packages. Each fits its
  slot (the next member's offset, or the record's end), and no size that was
  already set changes. Apart from the timestamp, nothing else in the metadata
  changes. A package gets this on a rebuild (delete
  `.replibuild_cache/project_hash`), not a re-wrap.
- **GeneratorCpp's struct field path now meets those records, and a size-0
  member had been masking its gaps.** Such a record was always a blob. Re-wrapped
  on the new metadata, box2d, fmt, imgui and llamacpp did not load, and llamacpp
  had 194 structs of the wrong size.
  - **Arrays of records.** An array named its element wrong:
    `NTuple{2, ImVector<unsigned int>}` was sanitized whole into
    `NTuple_2_ImVector_unsigned_int`, and `NTuple{16, b2ContactRegister}` named a
    struct emitted later. `_usable_field_type` now peels the array and checks the
    element like any other field type.
  - **Members with no offset.** A static data member, or clang's
    `__clang_vtable`, has no offset. It was sorted as 0 and became a field at the
    front of the struct. It is not a field any more (`layout_members`). Every
    polymorphic class carries `__clang_vtable`, which on its own made each of them
    a blob.
  - **Fields the layout proof cannot measure.** These were emitted anyway. A
    bitfield record or an opaque placeholder is a `mutable struct`, a reference
    where C has the value inline. A forward declaration is an empty
    `struct X end`. The proof answered `:unknown` and the fields went out
    unproven: `llama_hparams` came out 492 bytes for 29180. A type is now a
    field's type only when the proof can measure it and it has the member's DWARF
    size. Otherwise the member is its bytes (`_member_field`).
  - **Enum members are typed.** An enum member is now typed as its enum
    (`k::Kind`). The layout comes from the enum as emitted; an alias has its
    canonical's.
  - **A forward declaration could replace an enum.** Typed enum fields exposed
    this. `dwarf_defined_names` held raw enum names, so an enum emitted under
    another name (`Type` → `c_Type`) also got `struct c_Type end`, and Julia 1.12
    lets that replace the `@enum`. In box2d and fmt, every later `::c_Type` meant
    an empty struct; box2d's `b2Contact_AddType` took two of them.
  - **A record holding a named union is a blob, checked by type.** A named
    union is a `mutable struct`, so as a field it is a reference, and the proof
    measures it as a pointer. An 8-byte union at an aligned offset fits that
    measure. abi_fuzz unit 104's `R5`, which ends in `union T4 m6`, got fields,
    so `R5` was not plain bits and C's bytes in it crashed the GC. Before, its
    size-0 enum members had made it a blob.
  - **Setters for records that stop being blobs.** A blob struct gets
    `setproperty`/`setproperties`; a field struct got neither. llama.cpp's
    consumers set `llama_context_params` and `llama_model_params` fields with
    them. Every C++ field struct now gets `setproperty`, plus a `setproperty!`
    whose error says to use it (`_field_setter_chunk`).
  - **Routing.** A record of 16 bytes or less goes to Tier 2, as a blob does, when
    its fields put bytes where C has a `float` or `double`: a member written as
    bytes, or a field whose record is a blob (`_type_has_sse`,
    `_crosses_small_blob`). Bytes over integers or an enum stay on ccall.
- **The thunk generator met them too, and a whole JIT module failed (abi_fuzz
  X3).** StructGen calls a record packed when its member sizes add up to its
  `byte_size`, and such a record crosses a thunk through `jlcs.marshal_arg`,
  member by member into its packed body. The body holds a record, an enum or an
  array of records as that type's bytes. `memberTypes` spelled the member from
  its C type instead, so the `insertvalue` did not type-check and the module
  failed to translate to LLVM IR, taking every Tier 2 function in the library
  with it.
  - With sizes, many more records add up: abi_fuzz C++ mode went from 4 units
    failing this way to 33.
  - `memberTypes` are now read off the packed body itself.
  - The 4 units where X3 showed before (41, 52, 54, 78) build their engines
    too, so X3's bitfield-and-enum shape is fixed as well.
- **Hub.** All 26 packages were rebuilt with the new parser, and the 7 C++ ones
  re-wrapped. That re-wrap came before two of the fixes above, the named-union
  rule and the `marshal_arg` fix, and neither was measured on the Hub. The first
  can only turn a field struct into a blob. The verifiers were not rerun.
  - The 19 C wrappers are byte-identical apart from `LIBRARY_SHA`, since a rebuild
    relinks the library.
  - Blob counts in the C++ wrappers: tinyxml2 18 → 0, fmt 34 → 5, pugixml 30 → 0,
    box2d 53 → 3, imgui 31 → 0, llamacpp 317 → 0.
  - Loaded and measured against DWARF, every emitted struct has its `byte_size`
    and every field its offset. That includes 8 structs that were already wrong
    (imgui 2, llamacpp 6).
  - No `DISPATCH_TIER` entry changed.
- **Tests.**
  - `test_dwarf_member_sizes.jl` (runtests) parses a vendored GNU objdump dump of
    a C file with each member kind, and calls `_die_byte_size` directly.
  - `test_record_natural_layout.jl` runs the C++ generator on synthetic metadata
    covering every case above. It checks the emitted text and the tiers, then
    loads the module and checks the sizes, the enum field and the setters, and
    that every struct emitted immutable is plain bits.
  - `test_cpp_record_routing.jl` (devtests) checks `EnumRec`'s typed fields and
    its Tier 3 route on a real build.
  - `test_packed_layout.jl` (runtests) checks that each `marshal_arg`'s
    `memberTypes` are its packed body's fields. `test_jlcs_producers.jl` §H
    (devtests) builds the engine for such a module.
  - Negative checks: with the old member sizing, the parser test fails 15 of 24
    and the live test 3 of 24. With each of the 9 generator guards removed in
    turn, the unit test fails 1 to 4 checks. With `memberTypes` spelled from the
    C types again, the packed-layout test fails 2 and §H fails to build its
    engine.
- abi_fuzz, C mode, seeds 1–106, Julia 1.12.7 and 1.13.2: no check changes
  against the previous commit.
- abi_fuzz, C++ mode, seeds 1–106, against the previous commit on the same Julia:
  - FAILs go from 527 to 428 on 1.12.7 and from 529 to 432 on 1.13.2.
  - 97 checks go from FAIL to PASS on each, and none goes the other way. On
    1.12.7 six more checks changed, all of them ones that already differed
    between the baseline runs. Two went back to FAIL (59/cpp `ret/f1` and
    77/cpp `ret/f2`), the X2/X5 garbage reads the previous entry saw pass.
  - 41 of the 97 are X3's engine failures. X3 is gone: 54 checks to 0.
  - X7's two units (57 and 79) now pass: the misaligned enum member had size
    0, so the record was never classed packed.
  - X4's repro unit (53) passes its layout checks (8 FAILs to 2).
  - X5 is unchanged.

### Tier 3: a hidden return buffer has the record's alignment (2026-10-18)

- **A record returned through a hidden pointer could crash its callee.**
  Julia's ccall allocates that buffer at the alignment of the Julia type
  standing in for the record: 1 for an `NTuple{N,UInt8}` byte blob, 4 for a
  struct of `Float32`s. C's callee may assume the record's own alignment and
  store with `movaps`. `S16 get(void) { return g; }`, with a 16-aligned `S16`,
  compiles to `movaps %xmm0, (%rcx)`, and Julia put a blob's buffer at
  `-24(%rbp)`: an access violation on every call that was not inlined into a
  frame where it happened to land aligned. A record is more aligned than its
  stand-in with `aligned(N)` on it, an `_Alignas` member, a member of an
  over-aligned typedef (cglm's `vec4` style), a vector member, a `long double`,
  or any of these nested.
- **The parser records the alignment.** `DW_AT_alignment`, which clang emits
  in DWARF 4 as well, becomes `alignment` on the record and on the member in
  `struct_definitions`. Clang puts it on the member when it comes from an
  over-aligned typedef, whose own DIE carries none. A vector member
  (`DW_AT_GNU_vector`) gets its size. Packages need a rebuild to carry it;
  delete `.replibuild_cache/project_hash`.
- `_c_record_align` is the record's alignment: the largest of its own
  attribute, its members', and its member types' alignments (`long double`
  16, nested records, arrays by element). A member type nothing can measure
  makes it the largest power of two dividing the size, which is never too
  small. `_c_sret_buffer_align` asks for the wrapper's own buffer where that
  alignment is above both the stand-in's and 8: on x86-64 nothing faults on a
  misaligned access below 16.
- BRANCH 0 emits it: `Ref{NTuple{size + align - 1, UInt8}}()`, the record at
  the first aligned address inside, and `unsafe_load` of the stand-in from
  there. Such a return takes this branch whatever `c_safe` says. A function
  with a `long double` parameter keeps its x87 stub instead, because BRANCH 0
  would hand its `Any` argument to ccall and refuse the wrapper (C2).
- C++: the record-level key wakes `_is_struct_unsafe`'s check that sends a
  record aligned above 8 to Tier 2. In the Hub only libc++'s `aligned_storage`
  unions carry one, and unions go to Tier 2 already.
- Tests. `test_c_sret_classification.jl` (runtests) pins `_c_record_align`
  for every shape above and the plain ones, `_c_sret_buffer_align`, the parser
  on a vendored GNU objdump dump (record attribute, `_Alignas` member,
  over-aligned typedef member, vector, nested record), and what BRANCH 0 emits
  for both ABIs, including the `long double` guard. `c_sret_test` gains eight
  makers that copy an aligned global out, so clang stores the return with
  `movaps`. `test_c_sret_abi.jl` (devtests) calls them through `invokelatest`,
  so the buffer is the wrapper's own, and checks `_c_record_align` against the
  alignment clang gives each record's global for both targets.
  Negative-checked: with the old rule the unit test fails 25 of 231 and the
  live child dies of an access violation in `make_ab16`; without the vector
  rule `HVec` comes out 4-aligned in both tests; without the parser's capture
  they fail 8 of 231 and 24 of 82; without the `long double` guard, 3 of 231.
  runtests.jl passes on Julia 1.12.7 and 1.13.2, devtests.jl on 1.12.7, and
  the live test on both.
- **abi_fuzz** (C mode, shape seeds 1–106 and identifier seeds 1–40, Julia
  1.12.7 and 1.13.2), compared with this branch before the merge and this
  change: no check changes status, and no verdict text changes beyond paths,
  timings and timestamps. The fuzzer generates no over-aligned record. In
  identifier mode, units 16n, 26n and 27n quote a parse error from a function
  that is now in BRANCH 0's explicit-sret form. b934795 generates the same
  text from the same metadata, so that comes from the merged
  `_record_natural_layout` commit, not from this one.
- **Hub**: the 19 C packages were rebuilt with `project_hash` removed, so
  their metadata carries alignment. That covers box2d3's SIMD solver records,
  duktape's and lua's `jmp_buf` holders, miniaudio's and raylib's atomics, and
  xxhash's 64-aligned `XXH3_state_s`. On the same DWARF, b934795's parser and
  this one give identical records apart from the new keys. Re-wrapped from
  that metadata, every wrapper is byte-identical to b934795's under the SysV
  rules and the Win64 rules: no Hub function returns an over-aligned record
  through a hidden pointer. Every verifier passes on the rebuilt Hub (17
  `test_deep.jl`, curl's `test.jl`, pcre2 loads, and the mpack tag check).
  The Hub's earlier metadata came from an older parser (2026-10-11), whose
  member sizes differ. The rebuilt wrappers differ from the earlier ones only
  in a timestamp and, in box2d3, miniaudio, raylib and tomlc17, in the
  >16-byte returns the merged commit moves between a plain ccall and the
  explicit sret.
- Not covered, in CLAUDE.md's Open problems: GeneratorCpp's own ccall path,
  the `[wrap.varargs]` path, an alignment only a typedef carries, SysV byval
  parameters, and SysV records holding a `long double`.

### Tier 3: the register-class traps are SysV's only (2026-10-18)

- **Win64 refused by-value crossings it makes correctly.** Two GeneratorC
  traps assume SysV's register classes. The float-member trap refuses a
  record of 16 bytes or less kept as an `NTuple{N,UInt8}` blob when it has a
  float member, because SysV passes it in XMM registers while the blob claims
  INTEGER. `abi_class_risk` refuses the same way a named-field struct holding
  an opaque region of mixed float and integer members. Win64 gives a record no
  register class: C passes and returns it by size alone (1, 2, 4 or 8 bytes as
  an integer of that width, any other size by reference to a copy or through a
  hidden return pointer), and Julia lowers a non-primitive type of the same
  size the same way. There the traps only cost callable functions: 31 in the
  abi_fuzz corpus after C1, and all 31 of Hub mpack's stubs (`mpack_tag_t` is
  16 bytes and holds a union of integers and floats).
- `_c_register_class_misstated(byte_size, class_risk; abi)` decides both traps
  per target, from `_c_record_abi()`: on SysV at 16 bytes or less when the
  stand-in may misstate the class, as before, and never on Win64. SysV's
  MEMORY-class exemption for returns and its unaligned-field blob trap are
  unchanged.
- **C2 can now refuse a whole wrapper where Win64 used to refuse one
  function.** BRANCH 0 (explicit sret) runs only when no blob trap fired, and
  it never applies the `long double` trap (abi_fuzz C2). A function that takes
  a float-bearing blob or a mixed-region struct by value, returns a record
  BRANCH 0 takes (over 16 bytes and nominated by `c_safe`), and also takes a
  `long double` used to get the `long double` stub on Win64. It now reaches
  BRANCH 0, and its `Any` argument refuses the wrapper. No fuzz unit and no Hub
  package has one. Fixing C2 closes it.
- Tests: `test_c_sret_classification.jl` pins the predicate and what is
  emitted for both ABIs: float blobs as parameters and as a register-sized
  return, an mpack-shaped mixed region, the struct embedding it, and an
  all-float region that is callable on both. `test_c_generator_policies.jl`
  checks a float-bearing bitfield blob as parameter and return for both ABIs,
  and loads the Win64 module, whose blob crossings reach their ccall.
  `abi_nested_test`'s probe now expects `packedfv_sum` (a 9-byte packed float
  blob) refused on SysV and called on Win64, where it returns 11.0.
  Negative-checked through the exact method signature. With SysV's rule on
  every target the two unit tests fail 16 of 154 and 8 of 96 checks and the
  probe fails on Windows. With no trap on any target they fail 16 of 154 and
  6 of 96, all of them the SysV checks.
- **abi_fuzz** (C mode, shape seeds 1–106 and identifier seeds 1–40, Julia
  1.12.7 and 1.13.2, which agree check for check), compared with f40496f's
  results: 57 checks go from GAP to PASS, every one an ABI-trap refusal, and
  no other status changes. 31 functions in 18 units are now calls: 22 take a
  float-bearing blob of 7 to 16 bytes, 1 returns an 8-byte one, and 8 take or
  return a 4- or 16-byte struct holding a mixed region. Their call and return
  checks compare every member with what the callee read or wrote. Totals go
  from 2237 PASS, 4 FAIL and 57 GAP to 2294, 4 and 0, and the 4 FAILs are C2.
  The 31 trap gap lines are gone. 8 `param-type` gap lines appear, all on
  newly callable functions: the trap had hidden the existing gap where a C
  `char` parameter is declared `::UInt8`. In identifier mode nothing changes
  status. In units 31n and 34n three stubs became calls ahead of the syntax
  errors that still refuse those wrappers, which moves the line number in the
  quoted parse error.
- **Hub**: the 19 C packages, re-wrapped without a rebuild and compared with
  wrappers from a clean export of f40496f. Under the SysV rules (generated on
  Windows from the same metadata) all 19 are byte-identical apart from
  timestamps. Under the Win64 rules only mpack changes: its 31 trap stubs
  become Tier 3 ccalls and gain their 31 `DISPATCH_TIER` entries, and nothing
  else in it moves. Every package's verifier passes against the Win64
  wrappers (17 `test_deep.jl`, curl's `test.jl`, and pcre2 loads). mpack's
  `test_deep.jl` calls none of the 31, so a separate live check called them
  against `libmpack.dll` (143 checks, all passing). It reads every returned
  tag through its fields and through the library's own pointer getters,
  checks equality and ordering of tags passed in, compares what
  `mpack_write_tag` encodes with the MessagePack spec byte for byte, reads tags
  back with `mpack_read_tag`, `mpack_peek_tag`, `mpack_expect_tag` and
  `mpack_node_tag`, and makes 400 000 calls under GC. Against f40496f's
  wrapper the same check fails 62 checks and errors 5.
- **Found on the way: a Tier-3 sret buffer had the Julia type's alignment.** A
  callee returning a record aligned above its stand-in may store it with
  `movaps`, and on Win64 that crashed. The returns this change makes callable
  are register-sized blobs, which come back in RAX, and mixed-region structs,
  whose Julia alignment is the record's own DWARF-derived one. Fixed by
  "a hidden return buffer has the record's alignment" above.
- SysV is covered by the unit tests; no SysV callee ran.

### Whether a record is packed comes from its member types' alignment, in C and C++ (2026-10-18)

- **`get_julia_aligned_size` is gone.** It decided whether a record was packed by
  laying the members out again with each member's size as its alignment, capped
  at 8, and comparing the result with the DWARF size. C's `is_c_lto_safe` and
  C++'s `_is_struct_unsafe` (the `is_ccall_safe` choice between ccall and a
  thunk) both used it. It called a record packed whenever a member's size was not
  its alignment (`short[3]`, `float[3]`, a nested 8-byte `Vec2`) and whenever a
  member was an enum, which the metadata records with size 0. Its C++ nested check
  looked one level down with no type table, so a record packed two levels down
  read as natural and reached ccall; on SysV its blob travels in registers while
  C passes it in memory.
- **`_record_natural_layout`** (Utils.jl) is now the one answer for both. A
  record is natural when each member, in offset order, sits at the first offset
  after the previous one that is a multiple of its type's alignment, the size is
  the members' end rounded up to the largest alignment, and every member record
  is natural too, at any depth. Unions, bitfields and members it cannot measure
  are not natural. Static data members and the `__clang_vtable` placeholder (no
  offset) are skipped. It reuses C1's member primitives (`_c_scalar_layout`,
  `_c_member_record`), which now also find C++ names through their `::` scopes and
  the `" >"` key artifacts.
- **GeneratorCpp keeps a byte blob of 16 bytes or less off the ccall path**
  (`_crosses_small_blob`). A natural record the struct emitter cannot prove (an
  enum member with size 0 is enough) is emitted as `NTuple{N,UInt8}`, which
  claims INTEGER for every SysV eightbyte, so a function crossing one now goes to
  the thunk. Above 16 bytes a record crosses in memory on both ABIs and the
  blob's bytes are exact. With the old size test such records happened to read as
  packed; with a precise one they would have reached ccall.
- **Hub, re-wrapped without a rebuild against the previous commit** (C++ against
  main): box2d, pugixml, tinyxml2, imgui, fmt, hello_world and 15 C packages are
  byte-identical apart from timestamps.
  - llamacpp: 15 extern "C" functions that take or return its parameter structs
    by value (`llama_model_default_params`, `llama_model_load_from_file`,
    `llama_context_default_params`, `ggml_opt_init`, …) go from Tier 2 to ccall.
    The structs are natural and 28 to 160 bytes, so even as byte blobs they cross
    exactly. They gain the `*_safe` RAII variants ccall'd functions get.
  - box2d3 (39), miniaudio (30) and raylib (16) functions returning natural
    records of 20 to 304 bytes go from the explicit sret to a plain ccall;
    tomlc17 (6) and miniaudio's `ma_job_init` go the other way, since their
    records hold a union. Above 16 bytes both forms pass the hidden pointer on
    both ABIs.
  - Tier 1 emits the same slices. `is_c_lto_safe` also filters its slicing
    candidates, which gain or lose record-returning functions (box2d3 +47,
    miniaudio +33/−1, tomlc17 −6), so the `tier1:` stats line moves (box2d3
    accepts 406 slices instead of 363). But Tier 1's shape gate never sends a
    record return to llvmcall: box2d3 still emits 26 slices and miniaudio 743, and
    no `TIER1_*` line changed.
- Tests: `test_record_natural_layout.jl` (runtests) covers the layout answer, C++
  routing, `is_c_lto_safe` and the blob guard through the C++ generator.
  `test_cpp_record_routing.jl` with `cpp_routing_test` (devtests) builds a C++
  library, checks each function's tier, and calls every function in both
  directions. Negative-checked through the exact method signatures: with the old
  size test the unit test fails 23 of 48 and the live test 6 of 24 (`CS3` and
  `Mass` back on Tier 2, `Top6` back on ccall); without the blob guard they fail 1
  and 2 (`EnumRec` rides a ccall as a blob).
- abi_fuzz, C and C++ modes, seeds 1–106, Julia 1.12.7 and 1.13.2: C mode
  changes no check against the previous commit on either Julia. C++ mode changes
  none on 1.13.2; on 1.12.7 two went from FAIL to PASS (59/cpp `ret/f1`, 77/cpp
  `ret/f2`), both among the 12 X2/X5 checks that read garbage and already
  differed between the baseline runs. The fuzzer's C++ functions have C++
  linkage and are not `noexcept`, so they reach Tier 2 whatever the record; this
  routing is exercised by `test_cpp_record_routing.jl`, not by the fuzzer.

### Tier 3: where C returns a record is decided per target, from real alignment (C1, 2026-10-18)

- **A small record returned by value could get a hidden return pointer the
  callee does not read.** GeneratorC decided that a record returns through
  memory by testing each member's offset against the member's SIZE, capped at
  8, as if that were its alignment. `{ char m1; short m2[3]; }` is 8 bytes and
  comes back in RAX on both ABIs, but its 6-byte array at offset 2 looked
  unaligned, so the wrapper passed a hidden sret pointer. The callee then read
  every argument one register late and the return was garbage, with no error.
  abi_fuzz found it (C1, seeds 3 and 36): `f4` read `p1.m1` as `0x62ffbc10`
  instead of `0x79aa7901`, and seed 3's `f2` crashed. The same test sat in the
  blob-parameter trap and the blob-return guard, and none of the three knew
  Win64, which returns 1, 2, 4 and 8 bytes in RAX whatever the members are.
- **Alignment comes from the field's type** (`_c_has_unaligned_field`): an
  array's element type, each field of a nested record at its offset from the
  outermost record (a packed member record can hold an unaligned field),
  every element of an array of records, and an enum's underlying integer. The
  size test never looked at nested records or enums at all, because the
  metadata records them with size 0. Bitfields are skipped, as clang skips
  them.
- **The return class is per target** (`_c_return_in_memory`): Win64 by size
  alone, SysV above 16 bytes or with an unaligned field. `_c_record_abi()` is
  the one place the C generator reads the target, and
  `generate_introspective_module_c` takes it as `abi`, so a test asks for
  either convention on any host.
- **The wrapper passes the hidden pointer itself only where Julia's lowering
  would not** (`_c_explicit_sret`): SysV with an unaligned field at 16 bytes or
  less, a rule Julia's lowering never applies. Win64 decides by size on both
  sides, so there Julia passes the pointer. Above 16 bytes the explicit form
  stays where it was. A first version sent every Win64 hidden-pointer return
  through the explicit form, and abi_fuzz showed that also widens C2: that
  branch never applies the `long double` trap, so units 58 and 61 refused the
  whole wrapper instead of one function. The explicit form now fires on Win64
  only where it did before.
- **Blob parameters** (`_c_blob_param_misclassified`): the SysV trap for a
  ≤16-byte blob whose record is MEMORY class uses the real alignment, and also
  refuses a record whose alignment cannot be proven. It no longer fires on
  Win64, where the record and its blob are passed the same way (1/2/4/8 bytes
  in a register, anything else by reference). The float-member trap is
  unchanged on both targets.
- **Blob returns**: a ≤16-byte float-bearing blob is exempt from the trap when
  C returns it through a hidden pointer on this target. On Win64 that makes the
  3, 5, 6, 7 and 9 to 16-byte ones callable; a 1, 2, 4 or 8-byte one is still
  refused, because the guard's SSE premise is SysV's.
- Tests: `test_c_sret_classification.jl` (runtests) checks the classifier and
  the emitted ccall for both ABIs on any host. `test_c_sret_abi.jl`
  (devtests) builds `c_sret_test`, calls every function and checks every
  argument and return member, then checks `_c_return_in_memory` against
  clang's lowering of the same file for `x86_64-unknown-linux-gnu` and
  `x86_64-w64-windows-gnu`. `test_c_generator_policies.jl` now checks the
  blob-parameter trap for both ABIs. Negative-checked by restoring the old rule
  through the exact method signatures: the unit test fails 52 of 114 checks,
  and the live test fails 23 of 36 (`f4` reads `0xfffffffff41fd5f0` for
  `0x79aa7901` and returns zeros, then `f2` crashes the child).
- **abi_fuzz on the first run's seeds** (shape seeds 1–106 and identifier
  seeds 1–40, C mode, Julia 1.12.7 and 1.13.2, which agree check for check):
  the four C1 FAILs (3/c and 36/c, `call` and `ret`) pass, and both saved
  repros pass all 8 checks. 19 ABI-trap GAPs become PASS on Win64. 9 of them
  are ≤16-byte packed or bitfield blob parameters with an unaligned field,
  which Win64 passes like the record; 10 are 15- and 16-byte float-bearing blob
  returns, which Win64 returns through a hidden pointer. Totals go from 2214
  PASS, 8 FAIL and 76 GAP to 2237, 4 and 57; the 4 FAILs left are C2. In
  identifier mode one check changed: unit 3n's `include` was a trap stub only
  because the size test called its packed parameter misaligned. As a real
  ccall it names `__x_s`, which the sanitizer declares as `_x_s` (the I6
  class), so the wrapper is now refused when it is written instead of failing
  to load on I5.
- **Hub**: the 19 C packages, re-wrapped without a rebuild, give wrappers
  byte-identical to unpatched HEAD's apart from timestamps, under the Win64
  rules and under the SysV rules (generated on Windows from the same
  metadata). Every package's verifier passes.
- SysV is covered by the unit test and by clang's lowering; no SysV callee has
  run.

### abi_fuzz: generated C shapes as a differential ABI test (2026-10-18)

- **`test/tools/abi_fuzz.jl`**, a hand-run tool wired into no suite. Each seed
  generates one C unit with structs, unions, bitfields, packed and
  `#pragma pack` records, anonymous members, enums, arrays, by-value and
  pointer parameters and spills, plus an exported `sizeof`/`offsetof` table. It
  wraps the unit as C (Tier 3) and the same text as C++ (Tier 2), and checks in a
  child: layout against the table (read through `cglobal`), the accessors, every
  argument member as the callee recorded it, and every member of each returned
  record against a formula. `--ident` swaps in identifier stress (Julia keywords,
  Base/Core names, the wrapper's own names, all-underscore names). Failures are
  delta-debugged into a minimal `.c` under the work directory.
- Negative-checked: with `GeneratorC._resolve_exact_layout`'s offset proof
  removed in-process (`--neuter=resolve_exact_layout`), 11 of 30 C units fail
  59 checks, the first at seed 3. The unpatched run fails none of them.
- It finds bugs and does not fix them. The first runs' findings went to the
  maintainer, not into this file.

### Switching toolchains rebuilds what the switch affects (2026-10-18)

- **A Tier 1 wrapper built on Julia 1.13 failed on Julia 1.12** at the first
  call, with "Failed to parse LLVM assembly: expected icmp predicate". Its slices
  are IR printed by 1.13's libLLVM 20, and `icmp samesign` does not parse in
  LLVM 18. A copy of Hub zlib built on 1.13 and loaded on 1.12 failed 18 and
  errored 59 of its `test_deep.jl` assertions; built on 1.12 and loaded on 1.13
  it passed.
- **Kernels keep their ccall body under another libLLVM major.** The Tier 1
  registry records `TIER1_LIBLLVM_MAJOR`, and every `@generated` kernel adds it
  to its generation-time doubts. Rebuilding under the running Julia brings the
  slices back.
- **The slice cache is per libLLVM major** (`Slicer._slice_cache_key`). A `wrap`
  after a Julia switch, with no rebuild, sees the same module text, and the cache
  served the other Julia's slices.
- **Every persisted build key carries the toolchain.** `_toolchain_identity` is
  Julia's libLLVM version for a C project (the JLL clang is pinned to it) and
  the system clang for a C++ one, plus the target triple. The project hash had
  no toolchain in it: a Julia switch rebuilt a project only because `Base.hash`
  hashes the same bytes differently in 1.12 and 1.13. The project hash and the
  per-file IR fingerprint are now SHA-256 (`_key_feed!`), stable across Julia
  releases, so a Julia switch rebuilds a C project and no longer recompiles a
  C++ one. The registry's `hash_config` carries the identity too, so `use()`
  under one Julia does not serve a build made under another.
- The first build after upgrading recompiles every file once: the fingerprint
  format changed.
- `test_toolchain_switch.jl` (runtests) covers the identities, both keys, the
  slice cache key, and a kernel run against the C runtime's `abs` with a slice
  that makes llvmcall and ccall disagree. Negative-checked: with the guard
  disabled the kernel took llvmcall under a mismatched major (777, not 5);
  without the toolchain the project hash did not move; without the major, the
  cache key did not either.

## v4.2.1 (2026-10-17, never registered; released in v4.3.0)

**LLVM.jl 10.** Patch. LLVM.jl compat widens to `9, 10`. Tier 1's Slicer and
static promotion read the names whose meaning LLVM.jl 10 changed through
`LLVM.API`, so they behave the same on both majors; nothing else needed a
change. A Slicer exception now demotes that one function to ccall instead of
failing the wrap. On Windows the Tier 1 suites run, and `[wrap.tier1]
allow_setjmp` is ignored with a warning, because a longjmp back into a JIT'd
slice frame ends the process there. CI runs runtests.jl on Julia 1.12 and 1.13,
on Linux and Windows. No API change, and a 4.2.0 wrapper keeps working. Tier 1
slice caches rebuild once (`SLICER_VERSION` 5). Verified on Windows (MSYS2
CLANG64, LLVM/MLIR 23.1.3): runtests.jl, the full devtests.jl and the three
Tier 1 suites on LLVM.jl 10.2.1 under Julia 1.12.7 and 1.13.2, and the Tier 1
suites and runtests.jl on LLVM.jl 9.13.2. Hub lua builds and wraps with Tier 1
(342 functions on llvmcall) and passes test_deep. Tier 2 was not re-run on
Linux.

### LLVM.jl 10 and Julia 1.13 in the support window (2026-10-17)

- `Project.toml` compat is `LLVM = "9, 10"`. Every other LLVM.jl call in
  RepliBuild (the C bucket's in-process link and opt, and the rest of static
  promotion) means the same on both majors.
- CI runs runtests.jl on Julia 1.12.7 and 1.13.2 on both hosts. It resolves
  fresh, so it now tests LLVM.jl 10; LLVM.jl 9 is checked only where an
  environment pins it.

### Tier 1: a Slicer throw demotes that function instead of failing the wrap (2026-10-17)

- Nothing caught on the way from `_tier1_slice_prepass` through
  `Slicer.slice_library` to `_extract!`, so one exception while slicing one
  function failed `RepliBuild.wrap` for the whole library. Two of the LLVM.jl 10
  breaks below did exactly that: the `TypeError` on any internal constant, and
  the verifier rejecting `noinline` + `alwaysinline`. Tier 1's doctrine is that
  any doubt resolves to ccall, and a Slicer exception is a doubt.
- **Per target.** `slice_library` runs `_extract!` in `try`/`finally`, so the
  clone is always disposed, and turns an exception into that target's refusal,
  tagged `:slicer_error` (`Slicer.errored`). The reason is one line naming the
  exception and the innermost `Slicer.jl` frame. An errored refusal is never
  cached, so a transient failure does not stick until the module or
  `SLICER_VERSION` changes. `InterruptException` still propagates.
- **Whole module.** A throw that escapes `slice_library` (reading or parsing the
  promoted module, stripping debug info, the `llvm.*` sweep) gives one `@warn`
  with its backtrace, and Tier 1 is off for that wrap. Every function uses
  ccall, as when the promoted module is missing.
- **Visible.** The `tier1:` summary line counts `errored` apart from `refused`,
  and one `@warn` lists each errored function with its reason. Each one is a
  Slicer bug.
- `SliceResult`, the cache format and `SLICER_VERSION` are unchanged.
- Tests, in the two quarantined suites (still unwired):
  - `test_slicer.jl` slices synthetic IR, ahead of the fixture build, whose
    target with `optnone` and no `noinline` fails `LLVM.verify`. The other
    targets still slice, and only verdicts are cached. It also checks that an
    interrupt propagates.
  - `test_tier1_dispatch.jl` ends with two real wraps of the fixture. One
    injects a throw for one target with a more specific `_extract!` method.
    The wrap succeeds and warns, that function dispatches through ccall, the
    others keep Tier 1, and no cache entry is written for it. The other wrap
    has an unparseable promoted module: the wrap succeeds with Tier 1 off.
  - Negative-checked by neutering, one at a time, the per-target catch, the
    no-cache rule, the interrupt rethrow and the whole-module catch.
- Verified on Windows (MSYS2 CLANG64) with LLVM.jl 9.13.2 and 10.2.1 on Julia
  1.12.7 and 1.13.2. `test_tier1_dispatch.jl` passes 294/294 on all four (254
  before, plus 40). `test_slicer.jl` gains 19 passes and otherwise gives what it
  gave before on Windows: 11 errors from its `ccall(:dlsym)` line, and the
  `st_guarded_div(1, 0)` assertion skipped by the driver it was run through,
  because that longjmp ends the process. runtests.jl passes (1995) on all four.

### Tier 1 on LLVM.jl 10: the Slicer and static promotion read what they read on 9 (2026-10-17)

- **LLVM.jl 10 changed four names that Tier 1 reads, at five call sites.** Two
  failed loudly in the Slicer: `local_unnamed_addr` is gone and `unnamed_addr`
  returns the `UnnamedAddr` enum (a `TypeError` on any internal constant), and
  `inline_asm!` is gone. Two were silent. An attribute's `kind` is a Symbol, so
  `_has_enum_attr` never matched the integer kind ID: a `returns_twice` callee
  lost its `:setjmp_family` hazard, and a `noinline` target also got
  `alwaysinline`, which the verifier rejects, so the wrap failed. And
  `isconstant(gv)` now asks whether a value is an LLVM `Constant`, which every
  global is. In the Slicer a mutable static took the constant branch, and was
  embedded when it carried `unnamed_addr` or `local_unnamed_addr` (the cJSON
  divergence class). In `_promote_statics_libllvm` no internal mutable static
  was promoted, so every C library built with LLVM.jl 10 exported fewer
  `__rb_*` symbols; only Tier 1 reads them.
- **On LLVM.jl 9 the Slicer never cleared module asm.** `inline_asm!(mod, "")`
  appends unless given `overwrite=true`. A slice with module asm is
  hazard-gated to ccall, so no wrapper shipped one.
- All five call sites read through `LLVM.API`, the C binding, which is the same
  in LLVM.jl 9.13.2 and 10.2.1 for Julia's LLVM 18 and 20, so there is no
  version branch. `SLICER_VERSION` is 5: a v4 cache entry written with LLVM.jl
  10 can lack `:setjmp_family`.
- `test_slicer.jl` and `test_static_promotion.jl` each open with a testset on
  synthetic IR, ahead of the fixture build, so it runs where
  `test/slice_test/replibuild.toml` is missing. Negative-checked on Julia 1.12
  and 1.13: with a read put back, its testset fails on LLVM.jl 10, and the
  module-asm one fails on 9 too.
- Verified on Windows (MSYS2 CLANG64) with LLVM.jl 9.13.2 and 10.2.1 on Julia
  1.12.7 and 1.13.2. The three Tier 1 suites give unpatched main's results on
  LLVM.jl 9, plus the new testsets. On Windows those results include failures
  that predate this change: `ccall(:dlsym)` and `nm -D` in `test_slicer.jl` and
  `test_static_promotion.jl`, and `test_slicer.jl`'s direct llvmcall of
  `st_guarded_div`, whose longjmp ends the process. runtests.jl passes. Hub
  zlib builds, wraps and passes test_deep 271/271 on all four; all 102 of its
  Tier 1 kernels compile to llvmcall, and LLVM.jl 9 and 10 give the same Tier 1
  surface, promoted module and byte-identical slices.

### Tier 1 suites pass on Windows; setjmp slices stay on ccall there (2026-10-17)

- **`test_static_promotion.jl` read the dynamic symbol table with `nm -D`, and a
  PE file has none**, so "Dynamic symbol table matches" errored before asserting
  anything. On PE the listing is now the export directory (`_pe_exported_names`),
  which holds names only. Each export's kind (`T`, `D`, `R`) comes from the COFF
  symbol table, restricted to the exported names: mingw links its C runtime
  statically, so that table also defines `DllMainCRTStartup` and friends. ELF
  still reads `nm -D`, and every assertion reads the listing unchanged. A
  fixture-free testset drives the listing with canned ELF and PE output on every
  host.
- **Both Tier 1 suites called `ccall(:dlsym, …, C_NULL, …)`, and Windows has no
  `dlsym`.** They now call `Wrapper._symbol_resolves_via(C_NULL, …)`, which is
  that same ccall on ELF and walks the loaded modules on Windows.
- **A longjmp back into a JIT'd slice frame ends the process on Windows**
  (STATUS_BAD_STACK, 0xC0000028). `test_slicer.jl` llvmcalls `st_guarded_div`'s
  slice directly, and with (1, 0) it took the rest of the file down. Julia JITs
  ELF objects on Windows and registers each function's unwind info for exactly
  `[start, end)`. The slice ends in `call longjmp`, so the call's return address
  is the function's end and nothing covers it; the COFF build of the same
  function pads the call with an `int3`. mingw's `setjmp` hands the C runtime a
  frame, so `longjmp` is an SEH unwind that has to walk back into that frame,
  and it stops there. In a probe, nulling `_setjmp`'s frame argument makes (1, 0)
  return -1, and so does a trap after the call. Neither rewrite is applied.
- **`[wrap.tier1] allow_setjmp` is ignored on Windows**, with a warning that says
  why. `_setjmp_slices_safe` holds the fact; `_tier1_allowed_hazards` and
  `test_slicer.jl`'s (1, 0) call both read it, and `test_windows_port.jl` drives
  it with both spellings. Before, the knob bypassed the hazard gate on Windows,
  and the pre-flight then demoted the slice by accident: GetProcAddress on the
  DLL's handle cannot see C runtime symbols such as `_setjmp`, and the warning
  blamed static promotion.
- Verified on Windows (MSYS2 CLANG64) on Julia 1.12.7 and 1.13.2, with LLVM.jl
  9.13.2 and with LLVM.jl 10.2.1 plus the Slicer and promotion fixes for it:
  `test_static_promotion.jl` 16/16 and 74/74, `test_slicer.jl` 153/154 (the
  (1, 0) call skipped) and 169/169, `test_tier1_dispatch.jl` 254/254, plus the
  testsets those fixes add. runtests.jl is 2006/2006 in all four configurations.
  Negative-checked: with the PE filter neutered, the fixture-free testset fails
  4 of 16; pointed at a promotion-less build, the PE listing misses all nine
  promoted names; with every kind faked as `T`, the data and read-only checks
  fail; the unpatched `test_slicer.jl` errors 11 times on `dlsym`; with
  `_setjmp_slices_safe` neutered, `test_slicer.jl` dies with 0xC0000028 and the
  policy testset fails 4 of 11.

## v4.2.0 (2026-10-16)

**LLVM 23 and Windows, end to end.** Minor. New: `[platform.<host>]` tables in
replibuild.toml, JSON 1.x, the JLCS dialect on LLVM/MLIR 23, and end-to-end
coverage of AOT thunks; LLVM.jl compat is 9. Nothing removed from the exports.
Behaviour changes: relative `[compile]` paths resolve against the project root,
codegen runs at `[link] optimization_level`, and a C++ package compiles its `.c`
files with the system clang. A 4.1.1 wrapper keeps working. Build-time fixes, the
libc++ exports among them, need a rebuild (delete `.replibuild_cache/project_hash`);
generator fixes need a re-wrap. Verified on Windows (MSYS2 CLANG64, LLVM/MLIR
23.1.3) with runtests.jl and the full devtests.jl. CI runs runtests.jl on Linux and
Windows; Tier 2 was not re-run on Linux for this release.

### discover runs without a system LLVM (2026-10-16)

- A C project needs nothing but Julia, yet `discover` raised "LLVM Toolchain not
  found" on a machine with no LLVM installed. Its dependency walk is optional and
  meant to skip when clang is missing, but `get_tool` raises, rather than
  returning `""`, when there is no toolchain at all, and `discover` then also
  warmed the toolchain for a later build. Both now degrade: the walk is skipped
  with a warning that says why, the config takes the scanned sources, and a build
  that needs system LLVM still raises its own error. The first GitHub CI run found
  it: the Ubuntu runner has no LLVM that RepliBuild accepts, and
  `test_registry.jl`'s c_test integration runs `discover` on a fresh clone.
  `test_discover_without_llvm.jl`, negative-checked.

### AOT thunks: an end-to-end suite, and a void thunk that threw no longer ends the process on Windows (2026-10-16)

- **`test_aot_thunks.jl` (devtests §5c).** The AOT path had no end-to-end
  coverage: stress_test/verify.jl hand-rolls its own link, and
  test_introspection.jl only checks that a failed AOT build leaves no stale
  library. The new suite builds `test/aot_test/` (C++, no STL) with
  `[compile] aot_thunks = true` through discover → build → wrap twice: cold, and
  again once `thunk_manifest.json` exists, when AOT must emit exactly the
  manifest's thunks (the cold build also emits thunks for Tier-3 functions,
  which no wrapper binds). Each pass checks the companion library and its
  exports, the manifest, and the wrapper (AOT slots, no JIT dispatch), then a
  child process calls through it: plain members, records by value at 8, 16 and
  24 bytes (argument and return, including a member returning one), virtual
  override dispatch, and a C++ throw for every return shape (i32, f64, pointer,
  sret, void, a non-`std::exception`), with no JIT engine created.
- **`JITManager._invoke_void`.** On Windows the dialect lowers `try_call` to a
  plain call, so a thunk does not catch; libJLCS's `jlcs_guard_*` does.
  `_invoke_call` (every non-void return) and the JIT `invoke` void form went
  through the guard. The AOT void forms (`invoke_aot` and `invoke_aot_ptr`
  without a return type) called the thunk directly, so a void C++ function that
  threw through an AOT thunk killed the process with no message (exit status
  0x20474343, the SEH code of an uncaught C++ exception), where the JIT wrapper
  raised `CxxException` for the same throw. All three void forms now share
  `_invoke_void`. Found by the suite's `throw_void` probe.

### LLVM 23 on Windows: libc++ members reach the export table; STL thunks bind only exported symbols (2026-10-16)

Found by running devtests on Windows (MSYS2 CLANG64, LLVM/MLIR 23.1.3) for the
first time since the toolchain moved.

- **libc++ 23 hides its own functions.** `__configuration/namespace.h` opens every
  `std` block with `#pragma clang attribute … push(__attribute__((
  __exclude_from_explicit_instantiation__, __visibility__("hidden"),
  __abi_tag__(…))), apply_to = function)`. It applies on COFF, where
  `_LIBCPP_HIDDEN` is empty, and no macro reaches it
  (`_LIBCPP_DISABLE_VISIBILITY_ANNOTATIONS` does not). On MinGW clang emits
  `-exclude-symbols:` for hidden definitions, so `std::vector<int>::vector()` and
  the rest were `T` in nm and absent from the DLL's export directory. stl_test had
  513 exports and passed 28/28 on LLVM 22; on LLVM 23 it had 222, and all seven STL
  testsets errored with "Symbol not found": one unbindable thunk failed the
  library's whole JIT module, `make_ints` included. `create_library` now makes
  hidden `std::__N` definitions default visibility in the IR before codegen, for
  C++ packages with `[types] templates` (`_unhide_libcxx_ir`), on the merged module
  and on the per-TU fallback. A package's own `-fvisibility=hidden`, clang's
  helpers and function-local entities keep their visibility. stl_test: 531
  exports, 28/28.
- **The STL method table takes only bindable symbols.** `extract_stl_method_symbols`
  read `nm -g`, which on PE is the COFF symbol table (an unexported member is still
  `T`), and also accepted local `t`/`w`. It is now gated by `_runtime_symbol_names`
  (the PE export directory, else `nm -D`), the same set `verify_wrap_surface` now
  reads through. An unbindable member drops out of its container's wrapper with a
  warning instead of taking the engine down, and a C1 constructor first in nm no
  longer shadows an exported C2.
- **Known limitation, unchanged.** Seven `std::basic_string<char>` members (`at`,
  `find`, `erase`, `insert`, `push_back`, `reserve`, the destructor) are
  explicit-instantiation copies that `libc++.dll` also exports, and lld does not
  auto-export a symbol whose `__imp_` twin is in an import library. The gate leaves
  them out and the warning names them, which matches Linux, where they are
  undefined in the library. With no destructor thunk `CppString` registers no
  finalizer, so a string grown past the small-string buffer leaks; nothing crashes.

`test_libcxx_exports.jl` (33 tests), both guards negative-checked. Hub fmt, the only Hub
package with `[types] templates`, needs a rebuild on Windows, not a re-wrap.

### Pre-release fixes: devtests runs to the end (2026-10-16)

- **`test_c_inprocess.jl` names the fixture's files absolutely.** It copies the
  discovered c_test config into a temp dir and changes only `root`. Since the
  portable-paths change `source_files = ["src/mathkit.c"]` resolves against that
  root, so clang got `<tmp>/src/mathkit.c` and three testsets errored, which also
  stopped devtests before the ten suites after it. Test-only; devtests had not run
  since that change. 14 passes plus the known skip for the LLVM-18 fallback tools.
- **`_pe_export_intent` closes what it opens.** It read IR with `eachline(path)` and
  returned from inside the loop. That iterator closes the file only once exhausted,
  so the handle stayed open until GC, and on Windows an open handle blocks deletion:
  runtests logged EBUSY cleaning a temp dir, and the same handle could hold IR that
  `clean` or a rebuild had to remove. It was the only early-exit `eachline` over a
  path in `src/`. `test_windows_port.jl`.
- **`deps/build.jl` stops telling Windows users the dialect is Linux-only.** Every
  `Pkg.add`/`Pkg.build` on Windows printed "RepliBuild's dialect is Linux-only",
  which has been false since 4.0.0, and the script looked for `libJLCS.so`. It now
  names the library by host extension and reports whether `libJLCS.dll` is built
  and loads. Otherwise it gives the CLANG64-shell build step, because `Pkg.build`
  does not run in one, and points at `check_environment()` for the package list
  rather than repeating it. install.md: the verified toolchain is 23.1.3 under
  CLANG64, and the WINDOWS_PORT.md link points at `docs/updates/`.

### Windows compatibility: per-host config, portable paths, the library's own free (2026-10-11)

Found by sweeping the Hub on Windows (Julia 1.12.7, MSYS2 CLANG64, LLVM 23).

- **`[platform.<host>]` overlays.** A replibuild.toml could only be right for one
  OS: sqlite, glfw, miniaudio, curl and llamacpp link `dl`/`rt`, which do not
  exist under mingw; lua builds with `-DLUA_USE_LINUX`; glfw excludes the win32
  sources. `apply_platform_overlay` merges `[platform.linux|windows|macos]` over
  the base in `load_config` before any section parser runs (tables key by key,
  everything else replaced, unknown names a hard error). `discover(force=true)`
  preserves the tables and registry staging reads through them. Older RepliBuild
  ignores the table and sees the base, so Hub configs keep the Linux base and
  override on Windows. `test_platform_overlay.jl`; config.md §2.15.
- **Config paths are portable.** Relative `[compile] source_files` /
  `include_dirs` reached clang as written, so they meant "relative to the process
  cwd"; they now resolve against `root` at load, which is what registry staging
  already assumed. `save_config` (so `discover`) writes paths under the project
  relative with `/` separators. Hub hello_world, generated by an older discover,
  carried `/home/…` paths and built on no other machine. `test_portable_paths.jl`;
  config.md §2.16.
- **`libc_free` in every wrapper.** Julia links `msvcrt.dll`; a CLANG64-built DLL
  allocates from the UCRT. mpack's deep test freed the growable writer's buffer
  with `Libc.free` and died with STATUS_HEAP_CORRUPTION. Both generators now emit
  `libc_free(ptr)` bound to the C runtime the library imports
  (`Compiler._pe_crt_dll`, read from its PE import table; `Libc.free` off
  Windows), and `[wrap.cstring_owned] f = "free"` routes through it instead of
  looking `free` up in a DLL that only imports it. mpack test_deep 171/171 on
  Windows with the Hub test using `P.libc_free`. `test_windows_port.jl`.

`runtests.jl` on Windows: 1918 passes, no failures. Each new test negative-checked.

### Windows: slice files survive case folding; link_dirs DLLs load without rpath (2026-10-11)

- **Slice file names.** Tier-1 slices (and the Slicer cache) were named by the raw
  symbol. NTFS folds case, so lua's value macro `LUA_YIELD` and function-like
  macro `lua_yield` shared `replibuild_shim_LUA_YIELD.ll`, the later write won, and
  `LUA_YIELD()` threw "Module IR does not contain specified entry function".
  `Slicer.slice_file_stem` appends 8 hex digits of SHA-1 to any name with an
  uppercase letter; all-lowercase names keep their file. `SLICER_VERSION` 4
  drops caches that may already hold one symbol's IR under another's name. Only
  file naming changed; no Tier-1 policy did.
- **`[link] link_dirs` on Windows.** ELF gets `-Wl,-rpath` per link dir; PE has no
  RUNPATH, so imgui linked against `packages/glfw/julia/libglfw.dll` and then
  could not load ("The specified module could not be found"), at the build's own
  load check first. `Compiler._link_dir_dlls` names the `link_libraries` DLLs found
  in `link_dirs`; the load check opens them first, and both generators emit the
  same preload in `__init__` (next to the wrapper first, then the build-time path).
  Windows binds an import to an already-loaded module of that name, which also
  keeps one copy of glfw's process-global state.

Hub on Windows with these: lua 103/103 + 189/189, imgui 97/97 + 202/202, glfw
38/38, sqlite deep 145/145. `runtests.jl` 1927 passes.

### Machine code from the link level, not -O0; SYSCONFIG.md hides the user's paths (2026-10-11)

- **Codegen opt level.** `create_library` handed clang the optimized IR with only
  `-shared -fPIC`, so every library came out of the `-O0` backend (FastISel and
  the fast register allocator), on every host. On LLVM 23 that backend crashed
  outright on llama.cpp ("Cannot emit physreg copy instruction" in
  `llama_kv_cache::find_slot`; reproduced on the extracted function at `-O0`,
  clean at `-O2`). `_codegen_opt_flags` passes `[link] optimization_level` with
  `-Xclang -disable-llvm-passes`, so codegen runs at that level without
  re-running the IR pipeline; the per-TU fallback gets the same flags.
  `test_codegen_flags.jl`.
- **SysConfigGen on Windows.** `SYSCONFIG.md` recorded the probe's checkout path,
  which on Windows is under the user profile
  (`C:/Users/<name>/AppData/Local/Temp/…`). `_display_path` writes `<tmp>` / `~`
  prefixes instead; the regenerate snippet names the real output directory rather
  than always `config`. Found harvesting curl's Windows config.

### One toolchain per module: a C++ package's `.c` files lost their DWARF (2026-10-11)

The C bucket was chosen per FILE: every `.c` compiled with the JLL clang 18, even
inside a C++ package whose modules are linked by the system llvm-link. LLVM 23's
verifier rejects clang 18's debug info ("Function-local variables are not allowed
in a DICompileUnit's global variables list"); llvm-link printed `warning: ignoring
invalid debug info`, stripped every `!dbg` from that module and exited 0. llama.cpp
had six C files and the linked module kept one C compile unit: 439 `ggml_*` and
all `quantize_*`/`dequantize_*` signatures fell back to `parameters_source =
"inferred"`, so `ggml_version` wrapped as returning `Cint` and `ggml_init` as
returning an integer. Only test_deep's version check noticed.

- The C bucket is a property of the package (`[wrap] language = "c"`). A C++
  package compiles its `.c` files with the system clang as well.
- `_assert_debug_info_kept` fails the build when llvm-link or the IR->library
  clang reports dropped debug info, naming the modules.
- `compute_compile_fingerprint` hashes the system clang's identity for C++
  packages, so an LLVM upgrade by the package manager invalidates the IR cache
  instead of serving the old compiler's IR to the new one's tools.

`test_codegen_flags.jl` ("one toolchain per module").

- **libJLCS drift.** `check_environment` reported "dialect compiled" whenever the
  file existed, so after a package-manager LLVM upgrade it certified Tier 2 on a
  library whose libLLVM import was gone. `build.sh` writes the llvm-config version
  to `src/mlir/build/jlcs_llvm_version`; the doctor fails libJLCS when that
  disagrees with today's llvm-config on major.minor, and otherwise confirms the
  library loads.
- **SysConfigGen and OBJECT libraries.** curl compiles its code into
  `libcurl_object` (CMake gives only SHARED targets `<target>_EXPORTS`, so it
  classifies static) and `libcurl_shared` compiles a stub; `main_target` picked the
  stub and `toml_fragment` proposed excluding all of `lib/`. Selection is
  unchanged, but the probe display and the fragment now say which target holds
  the code and name the `target=` override.
- Docs: the Windows install command includes `mingw-w64-x86_64-binutils` (GNU
  objdump, required for DWARF extraction) and the CLANG64 PATH requirement;
  `docs/updates/WINDOWS_PORT.md` records this pass.

### libJLCS builds against LLVM/MLIR 23 (2026-10-11)

MSYS2 CLANG64 moved to LLVM/MLIR 23.1.3, and `src/mlir/build.sh` failed in
`JlcsJIT.cpp`: LLVM 23's `LLJITBuilder::ObjectLinkingLayerCreator` takes
`(ExecutionSession &, jitlink::JITLinkMemoryManager &)`. RuntimeDyld brings its own
memory manager, so an adapter guarded by `LLVM_VERSION_MAJOR >= 23` accepts the
new argument and ignores it; LLVM 22 compiles the original path unchanged.

Verified on Windows (Julia 1.12.7, LLVM/MLIR 23.1.3): `MLIRNative.test_dialect()`
passes, `check_environment` reports both tiers, and Hub tinyxml2 builds, wraps and
passes `test.jl` (11/11) through JIT-mode Tier-2 thunks.

### Fixes salvaged from the quarantined internalize-symbol-tables branch (2026-10-11)

That branch (0399c6e) came off a compromised machine and is dropped unmerged. Its
symbol-table internalization (`ObjectReader`) is not taken: `nm` and GNU `objdump`
stay the authorities. The fixes it carried that do not depend on `ObjectReader`
were re-derived against main, reviewed line by line, and re-typed. Nothing was
cherry-picked.

- **Thunk manifest in JIT mode.** 1c4255b put `_write_thunk_manifest` inside the
  `aot_thunks` branch. A failed AOT link falls back to a JIT wrap, which then
  recorded nothing, so the next build emitted the same unfiltered thunk set and
  failed again. The write is unconditional now (`test_thunk_manifest.jl`).
- **PE vmethod gate.** `parse_vtables` took method addresses from `nm`. On PE a
  method the DLL does not export is still a global `T` in the COFF symbol table
  (ELF links the same hidden method as a local `t`), so the legacy vmethod pass
  emitted `thunk_*` calls PE cannot bind. `_gate_to_exports` filters them through
  the export directory (`_pe_exported_names`). ELF is unchanged.
- **ELF symbol-version suffixes.** The three `nm -D` readers
  (`verify_wrap_surface`, `_runtime_defined_names`, `_assert_aot_thunks_present`)
  kept `name@@VER`, so a library built with a version script looked as if it
  exported nothing DWARF named. They share one parser now,
  `Compiler._nm_dynamic_names`, which cuts the suffix. It takes mangled output
  only, since demangled names can contain `@`; `extract_symbols_nm` reads
  demangled output and is untouched.
- **mingw-w64-crt 14.** `__mingw_dll_do_global_ctors/dtors` join the PE
  static-runtime set in `test_symbol_hygiene.jl` (`dllcrt2.o` references them,
  `libmingw32.a` defines them; checked against crt 14.0.0.r426).
- `check_environment`'s Windows binutils advice named the CLANG64 package, which
  is llvm-tools. It names `mingw-w64-x86_64-binutils` now, matching
  `_no_dwarf_dumper_error`.

Each new test was negative-checked by neutering its fix. Windows, Julia 1.12.7:
`runtests.jl` 1871 passes, no failures. The PE gate and the suffix cut are tested
on fabricated `nm` output only; neither has been exercised on a real versioned ELF
library or a real C++ DLL yet, and `devtests.jl` was not run.

### JSON 1.x: one read path for every metadata file (2026-10-02)

`[compat] JSON` was `"0.21"`, and JSON.jl is at 1.10. In an environment that already
held JSON 1 — 176 General packages have a release requiring it — Pkg answered
`]add RepliBuild` with **2.0.3**, the last release that admitted JSON 1, and no
error; asking for RepliBuild 4 there was unsatisfiable. Widening the bound alone
would have traded that for a hard break: every metadata read was
`JSON.parsefile(path; use_mmap=false)`, JSON 1 has no `use_mmap` (`MethodError` in
`JSON.LazyOptions`), and its bare `parsefile` returns `JSON.Object`, not `Dict`. A
one-file C library compiled and linked, then `build` died at its first metadata
read. Several of those reads sit inside a `try`, so other paths would have fallen
back quietly instead of failing.

All twelve reads now go through `RepliBuild._read_json(path) =
JSON.parse(read(path, String); dicttype=Dict{String,Any})`. It never maps on either
major, so the Windows `clean()` fix holds, and it returns the same types on both.
Compat is `"0.21, 1"`. `test_json_mmap_hygiene.jl` refuses any other read entry
point in `src/` and checks the helper's types under whichever major resolved. It
was negative-checked three ways: a reverted call site is named; a reverted helper
is caught by its text on 0.21 and by text and types on 1.x.

Verified on JSON 0.21.4 and 1.9.0 (1.10.0 is not installed on the reference host),
with Tier 2 on MLIR/LLVM 22.1: `runtests.jl` 1847 and `devtests.jl` 1018 passes on
both, no failures. With the export-order fix below, the seven integration fixtures
rebuilt in one directory are byte-identical across the two majors, wrappers and
`.so` alike.

Writes are unchanged: `JSON.print(io, x, 2)` exists on both majors. As text, JSON 1
writes object keys in a different order and drops the trailing newline; the data is
equal. Two differences no RepliBuild-written file exercises today: JSON 1 refuses
NaN/Inf, where 0.21 wrote `null`, and reads an integer outside Int64 as `BigInt`,
where 0.21 silently wrapped it (`18446744073709551615` read back as `-1`). None of
the 113 metadata files on the reference host holds a float or an out-of-range
integer.

### Wrapper text no longer follows metadata key order (2026-10-02)

Found by A/B-ing the JSON change: rebuilt in one directory, six of the seven
integration fixtures' wrappers were byte-identical across JSON majors, and
`StressTest.jl` swapped two names in its `export` line. Both generators collect
struct and enum names into `Set`s filled from `struct_definitions`, which is read
back from `compilation_metadata.json`, so their iteration order was the file's key
order — and the two JSON majors write keys in different orders. Re-wrapping with
every metadata `Dict` rebuilt in four different insertion orders and capacities
also moved `StlTest.jl`'s export line, through GeneratorCpp's per-container STL
factory loop.

The type-export loops in both generators, and GeneratorCpp's STL factory section
(the per-container loop and its DWARF `byte_size` lookup), now iterate sorted keys.
Under the same four orderings all seven wrappers are byte-identical; without the
fix the same harness moves two of them. Export order carries no meaning to Julia —
this keeps the byte-identical regression diff honest. Expect a one-time reordering
of `export` lines (and of STL factories) on the next re-wrap.

The DWARF `byte_size` lookup itself never matched anything: STL records are not in
`struct_definitions` (0 hits across 57 metadata files), so every STL factory is
sized by `get_stl_container_size`'s table. Recorded in CLAUDE.md, not changed.

### LLVM.jl compat: `"9"`, not `"9, 10"` (2026-10-02)

`[compat] LLVM = "9, 10"` (since 2026-05-08) admitted a major that has never been
released — General's newest LLVM.jl is 9.13.2 — so the resolver was free to pair
RepliBuild with LLVM.jl 10 the day it is registered, untested. Now `"9"`. Every
`LLVM.*` / `LLVM.API.*` name used under `src/` is present in 9.8.2 and 9.13.2;
9.0–9.7 were not checked. This binds only the next release: General still records
`LLVM = "9 - 10"` for every registered 3.x and 4.x version, and capping those takes
a General PR.

### Test suite: one skip rule, one output convention, the audit's proofs in-repo (2026-09-27)

Test-only; nothing under `src/` changed.

- **No file can end devtests early.** Six toolchain files skipped with `exit(0)`
  when libJLCS was missing, and inside an `include` that ends the whole run with a
  success status. `test_mlir_templates.jl` ran first in the libJLCS group, so a
  machine without the dialect skipped most of devtests and reported green. They
  wrap their body in `if requires(...)` from the new `test/support/TestSupport.jl`,
  which records a skipped testset. `runtests.jl` refuses an include-time `exit` in
  any suite-included file, checked on the parsed AST (a subprocess driver in a
  string literal is not a hit). The guard was run against the old tree first and
  named all seven sites.
- **Crash- and hang-mode checks share one runner.** `run_isolated` runs a child
  julia with a SIGKILL timeout and output through a file, and `probe_verdicts`
  parses the `PROBE <name>: PASS|FAIL` protocol. The two probe parents had no
  timeout, and `test_jlcs_invariants.jl` ran whatever `julia` was on `PATH`.
- **`@test`, not prints.** A failed `@test` inside a testset does not throw, so the
  `println("  ✓ …")` after it printed on failure too. Removed from
  `test_mlir_templates.jl`, the fixture `verify.jl` scripts and the pass banners.
  One of them, "✓ NumberUnion (getters available)", had no test behind it at all;
  `c_test/verify.jl` now passes a C union by value both ways.
  `test_jlcs_invariants.jl` §C accepted every outcome ("record, don't presume");
  its answer has been known since 2026-07-16 and is asserted.
- **Retired and moved.** `stress_test/run_jit_test.jl` (a March `@assert` script, a
  subset of `stress_test/verify.jl`, pre-v4 tier numbering) and `c_test/debug_aot.jl`
  (a March debug script that wiped `c_test` when run) are deleted. The hand-run
  Hub tools move to `test/tools/`.
- **Audit gaps ported.** Eight 2026-09-26 fixes were proven only by the gitignored
  harness in `.claude/audit-2026-09-26/`. Each now has a test, and each test was
  negative-checked by neutering its fix:
  - F7, C-bucket pipe drain: `test_c_bucket_pipe.jl` (CI; a SIGKILL-bounded child
    with 4000 warnings; the old body is killed at the timeout).
  - F9, `__int128`/`_Complex` bind Base's types: `test_wrapper_type_bindings.jl`,
    driving both generators. The existing check asserted membership in
    `Wrapper._FOREIGN_BUILTIN_TYPES`, which no generator reads.
  - F15/F17, a local dependency compiles `.c` and resolves against the TOML, not
    the cwd: `test_dep_cache.jl`.
  - F16, `register` stages a relative-root project's inputs: `test_registry.jl`.
  - F20, SysV register exhaustion: `test_struct_abi.jl` §E against a clang++
    callee (65 instead of 84 with the dialect fix reversed in a scratch libJLCS).
  - F21, array members record their size: `test_dwarf_attribution.jl` (verbatim
    clang 22 readelf), plus `Arr3` in the `stress_test` fixture.
  - F22, C++ anonymous unions are inlined: `Variant` in `stress_test`.
  - F23, a failed AOT pass leaves no stale `_thunks` library: `test_introspection.jl`.
  - F25, global-scope constructors are emitted: `Span` in `stress_test`.

### Empty classes passed by value follow the host ABI (2026-09-27)

SysV drops an empty class: no register, no stack slot, and an empty return is
`void`. Win64 does not. clang for `x86_64-w64-windows-gnu` passes
`struct Unit {}` as `i8` and returns it as `i8`; `alignas(8)` widens that to
`i64`. The thunk used the SysV rule on both hosts, so
`unit_scaled(Unit(), 4, Unit(), 2)` — `x * 10 + y` — returned a garbage
register on Windows. A Win64 empty record of register width is now passed as
a zero of that width (the byte has no state). The thunk stays `void` on an
empty return, and the callee is declared with the `iN` clang actually emits.

## v4.1.1 (2026-09-27)

**The 2026-09-26 audit.** Patch. No new configuration keys, and nothing removed
from the exports. A wrapper generated by 4.1.0 is unchanged until it is
regenerated; the fixes below are in the generators and the DWARF reader.

### Inline static methods, and arrays of pointers (2026-09-27)

- An inline static method's signature lives on the abstract DIE (`DW_AT_inline`,
  no `low_pc`, no `DW_AT_object_pointer`). The concrete copy only has
  `DW_AT_abstract_origin` and the code. The object-pointer fact was read from
  neither, so the wrapper invented a `this` (`EdgeSegment::create`). The abstract
  DIE is now the definition that records it. The concrete copy is not, so an
  inline instance method stays an instance method.
- `NTuple{N, Ptr{T}}` is ordered before `T`, because Julia resolves `T` when the
  struct is defined. If that order is impossible, the field becomes
  `NTuple{N, Ptr{Cvoid}}` instead of failing to load (`DynArray<XMLNode*, 10>`).

### `long double` is an ABI trap, both directions (2026-09-27)

`long double` on x86-64 is the 80-bit x87 type. Julia has no type for it, and
`ccall` has no shape for it. A return comes back in the x87 register `ST0`, where
`ccall` never looks; the return mapper's `NTuple{2, UInt64}` read RAX:RDX and returned
plausible garbage (audit F5b). A parameter is X87 class, passed in memory; the
parameter mapper's `Any` was only caught by the Any-argument guard, which refused to
write the whole wrapper until the symbol was excluded (F5a).

- Both generators now emit such a function as an **ABI Safety Trap** that names
  what it crosses and how to keep it out (`_x87_crossings`, one predicate for both).
  The wrapper writes and loads, and every other function works. Tier-2 thunks
  already refuse it (`by_value_crossing` → `:opaque`).
- A `long double*` is an ordinary pointer and is unaffected.
- Tests: `test_by_value_crossing.jl` "long double is a trap in both generators", and
  `c_test` (`lerp_ld`, `ld_half`; devtests).
- Not built: a thunk could take the value in and out through `f80`
  (`fpext`/`fptrunc` against `Float64`) for C++, which already has Tier 2. The C
  bucket has no thunks, so there it stays a trap.

### Packed C++ structs hold the C layout (2026-09-27)

`__attribute__((packed))` and `#pragma pack` structs (audit F24) were worse than the
audit recorded ("pointer access only"). On a fixture of 12 calls, 7 were wrong.

- **GeneratorCpp emitted fields at natural alignment.** A packed `{char; int}` came
  out 8 bytes with the int at 4 (C: 5 bytes, int at 1). The thunk converted between
  that layout and the C one, so by-value calls worked. Everything else read the wrong
  bytes: pointers into C memory (`unsafe_load` of a C array), arrays Julia wrote for
  C, and any struct embedding one (`Holder { Pk; double }` was 24 bytes, C has 16).
- **A `#pragma pack(2)` struct has padding**, so StructGen did not treat it as
  packed. Natural alignment could not place its members, and it degraded to
  `!llvm.array<14 x i8>`. The SysV classifier never saw a struct, so it was broken
  by value in both directions.
- **The thunk read Julia's value at offsets guessed from `min(size, 8)`**
  (`get_julia_offsets`). That guess is also wrong for an ordinary padding-free struct
  with a byte array: `{char; char[3]; int}` was read at 0, 3, 8 instead of 0, 1, 4.

What changed:

- **GeneratorCpp proves each struct's Julia layout against DWARF.**
  `_prove_julia_layout` applies GeneratorC's exact-or-opaque rule to the fields it
  would emit. When those fields cannot reproduce the C layout, it emits the C-layout
  byte blob with offset accessors instead.
- **The thunk reads Julia's value at DWARF offsets**, and a truly packed return goes
  back as the packed value.
- **StructGen gives a struct natural alignment cannot place a packed body with
  explicit pads.** The classifier then sees the misaligned field and picks MEMORY,
  as clang does.
- **Blob accessors now cover struct and union members with plain names.** They
  used to require a template or scoped spelling.

The proof also found a pre-existing bug. A struct embedding a **named** union stored
it as a pointer, because named unions are `mutable struct`, so the struct was the
wrong size. box2d `b2ClipVertex` (16 bytes against 12) and `b2ManifoldPoint`, and one
fmt specs struct, are now C-layout blobs with every member readable. box2d's verifier
passes 15/15 on the re-wrap.

Measured:

- **Thunks.** Unchanged for all Hub metadata: no Hub package passes a truly packed
  struct by value.
- **StructGen.** 14 structs (llamacpp 2, onednn 12) get a packed body instead of an
  opaque array. Both have the same size and alignment; onednn's verifier passes
  141/141.
- **Re-wrap A/B.** box2d changes 2 structs and fmt 1; clipper2, msdfgen, pugixml,
  stl, tinyxml2 and onednn are identical.
- **Tests.** `test_packed_layout.jl` (CI, verbatim clang 22 readelf; each part goes
  red with its function neutered) and stress_test "packed structs hold the C layout".

### By-value records the thunk could not type (2026-09-27)

A by-value parameter or return whose record had no entry in `struct_definitions`
became `!llvm.ptr` in the Tier-2 thunk, from `map_cpp_type`'s fallback for a
non-identifier spelling or from `generate_jlcs_ir`'s rewrite of a bodyless
`!llvm.struct<"X">`. Its bytes were loaded as a pointer and passed in one register.
On a fixture of 13 such functions, 9 returned a wrong value and 1 segfaulted. The
other 3 were right by accident: `box_get(Box<double>)` returned whatever was already
in XMM0.

- An **empty class** (`struct Tag {}` has no members, so no entry) shifted every
  later argument one register. `with_tag(Tag(), 41)` returned 257, and a call that
  should throw returned instead. Returning one read RAX from a `void` callee: SIGSEGV.
- A **type only declared here** (constructor homing, F4) gave NaN or SIGSEGV.
- A **template or qualified spelling** was never looked up. `Box<double>` went in as
  a pointer and came back from RAX while the callee wrote XMM0. msdfgen's
  `BitmapSection<float, N>` (24 bytes, which belong on the stack), fmt's
  `basic_string_view<char>` and clipper2's `Point<long>` went in as pointers, and
  qualified enums (clipper2, onednn, pugixml, tinyxml2) did too.
- A **toolchain type** the provenance gate leaves out, such as pugixml's 22
  `std::string_view` overloads, passed a 16-byte view as one pointer.
- A **derived class with no members of its own** has no entry either.

What changed:

- **`record_abi` in metadata.** For every record a function takes or returns by
  value, it holds `byte_size`, `pass` (DWARF `DW_AT_calling_convention`: `value` or
  `reference`) and `empty` (no data member, no base). Toolchain types are included.
- **`FunctionGen.by_value_crossing` decides each crossing**, looking names up by every
  scope suffix. The thunk generator and GeneratorCpp act on the same verdict:
  - a record with a layout gets its DWARF type, template and qualified spellings
    included, and a qualified enum gets its integer;
  - an empty record is dropped from the callee's arguments (clang does the same) and
    its slot is skipped; an empty return makes the callee `void`, and the Julia
    function returns the singleton;
  - a record with no layout gets no thunk. The Julia function becomes an **ABI Safety
    Trap** that names the type and the fix (`-Xclang -fno-use-ctor-homing` or
    `-fstandalone-debug`, or `exclude_symbols`), and the module still loads.
- **The method dedup prefers a callable definition over a trap** for one Julia
  signature. pugixml's `append_child`, `set_name` and 20 more now bind the `const
  char*` overload, not the `string_view` one. pugixml's `test.jl` gives that collision
  as the reason it navigates positionally.
- **A record named after a Base binding** (`Pair`, `Vector`, `Type`, …) is emitted as
  `c_<name>`, and parameter and return annotations now use that name too. Before,
  `p::Pair` meant `Base.Pair`, and box2d's `b2Contact::AddType(…, b2Shape::Type,
  b2Shape::Type)` was annotated `::Type`.

### Non-trivial records by value (2026-09-27)

A class with a user destructor or copy constructor is non-trivial for the purposes
of calls. Itanium passes it as a pointer to a caller-owned temporary and returns it
through a hidden sret pointer, at every size. Only parameters of a class with an
emitted destructor were handled. `Owner make_owner(int)`, a 4-byte class, was read
from EAX while the callee stored the object through the register holding the `int`:
SIGSEGV. Above 16 bytes the size-based classifier picks sret anyway, which is why
this went unseen.

- A `pass: reference` return is lowered through an sret slot the thunk owns. The
  slot is the first argument, before `this`.
- A `pass: reference` parameter that has a layout and no destructor to run is passed
  by address. `invoke` already holds a private copy of the bytes.
- `is_ccall_safe` keeps any function with such a record by value off Tier 3.
- A `pass: reference` record with no layout is still passed by address as a
  parameter (the caller supplies a pointer to a real object). As a return it is a trap.

Measured, for both entries:

- **Thunks.** Old and new generator on current Hub metadata give 2,875
  byte-identical thunks across box2d, imgui, llamacpp, stl and hello_world. The
  changed thunks (fmt 219, msdfgen 43, pugixml 8, clipper2 3, onednn 2, tinyxml2 1)
  are all a by-value record or qualified enum that was `!llvm.ptr`. Trapped: pugixml
  22, and fmt 55, a count taken from pre-C4/D4 metadata.
- **Hub verifiers** against the new thunks, without a rebuild: pugixml 13/13,
  tinyxml2 11/11, msdfgen 24 + 1 broken (unchanged), onednn 141/141.
- **Re-wrap A/B.** Wrappers are identical except box2d `AddType`, pugixml's 22 dedup
  winners and fmt's traps.
- **What reaches a Hub package when.** JIT-mode packages get the layout and enum fixes
  at load, because thunks are generated from metadata. Traps and the name fixes need
  a re-wrap. Empty and non-trivial records need `record_abi`, so a **rebuild**.
- **Tests.** `test_by_value_crossing.jl` (CI, verbatim clang 22 readelf; each part
  goes red with its function neutered) and stress_test "by-value records without a
  scalar spelling". That second test fails with the old verdict (`unit_scaled` →
  12804, `cell_doubled` → 6.9e-310).

### The 2026-09-26 audit, continued

Silent-wrong and crash fixes from the re-verification harness. Each one is
the line the harness names.

- **`_Complex` is two types.** DWARF names both widths `complex`. The base-type
  byte size now rewrites that to `complex float` (8) or `complex double` (16)
  before the Julia map, so a wrapper is no longer refused because every complex
  argument was `Any`.
- **`__int128` no longer shadows `Base.Int128`.** The type map already said
  `Int128`; the generator then emitted `struct Int128 end` because that name
  was not in its builtin set. `Int128`, `UInt128`, `ComplexF32` and `ComplexF64`
  are builtins. A call with a real `Int128` reaches the ccall.
- **`NTuple{4, Ptr{Later}}` is not a type named `Ptr_Later`.** The forward-decl
  scan stopped at the first `}`. Brace matching peels it to `Later`, and a
  pointer array lays out as `NTuple{N, Ptr{Cvoid}}` (the width does not depend
  on the pointee, which may not be declared yet).
- **The C-bucket clang pipe no longer deadlocks** on more than ~64 KiB of
  diagnostics. Output is drained into an `IOBuffer` while the process runs.
- **A local dependency compiles `.c` files.** It already compiled `.cpp`.
- **`register` / `use` keep the project.** A relative `root` is resolved against
  the TOML file, not the caller's cwd, and `register` copies that project's
  relative include dirs and sources next to the stored TOML. `use()` of a
  package with `root = "."` no longer clones dependencies into the caller's
  directory or compiles against `/usr/include`. The registry build cache hashes
  include directories recursively. The per-file IR cache's compile fingerprint
  hashes those headers too, so a nested header edit is not linked from the
  previous IR. The wrapper file is loaded under `get_module_name`
  (`vec2d` → `Vec2d.jl`), not `titlecase`.
- **SysConfigGen proposals.** cmake command quotes are stripped
  (`-DMSDFGEN_PUBLIC=""` → `-DMSDFGEN_PUBLIC=`), every emitted string goes
  through `TOML.print`, and non-`-D` flags (`-std=`, `-fvisibility=`) are kept.
- **A failed AOT build deletes the previous `_thunks.so`.** Wrap, finding it
  gone, emits JIT dispatch from this build's metadata instead of binding the
  stale thunks by name.
- **Static members have no `this`.** A definition DIE with a body and no
  `DW_AT_object_pointer` records `has_object_pointer = false`. Both receiver
  gates honour that. A declaration, which never carries the attribute, does
  not record it, so out-of-line instance methods keep their receiver.
- **Global constructors are emitted.** `T::T` was skipped because the bare
  name equals the class; `ns::T::T` was not. The name is `T_T`.
- **Anonymous C++ unions are immutable byte regions**, so a parent struct
  inlines them instead of storing a pointer.
- **A float-array member records its size.** `float v[3]` had member size 0,
  so the return path treated the struct as unsizable and emitted an integer
  byte blob. The callee returns that struct in XMM; the blob was read from
  general-purpose registers.
- **SysV register exhaustion.** A register-class struct that does not fit in
  the integer and SSE registers still free is passed in memory, as one
  operand. It used to be split across the leftover registers and the stack.
- `long double` is still the x87 return the ccall ABI does not model. A
  parameter is refused by the `Any` guard; a return is still the wrong bits.
  A 0-byte by-value stub (constructor homing) is unchanged: the package-side
  fix is `-fstandalone-debug`, which is not the default because a merged
  module of that size exhausts clang's source-location counter. An
  attribute-packed C++ struct is still emitted at natural alignment. A byte
  blob of the C size does not match the thunk, which returns the aligned
  layout, so field reads move to the wrong offset.

### Constructors and destructors read their signatures from DWARF; `T&&` is a reference (2026-09-26)

- **Every constructor and destructor missed its DWARF.** clang writes the unified
  `C4`/`D4` spelling into `DW_AT_linkage_name`, while the symbol table carries the
  Itanium variants `C1`/`C2`/`C3` and `D0`/`D1`/`D2`. The exact-name join in
  `extract_compilation_metadata` never matched. Every structor was
  `parameters_source: inferred` from the demangled string, where a by-value struct
  is only a name, so it was typed `Any`. msdfgen's
  `LinearSegment(Vector2, Vector2, EdgeColor)` stored `p0=(1,3)` and garbage.
  `_structor_dwarf_key` now rewrites the symbol's marker to C4/D4 and accepts it
  only when DWARF has exactly that key. Measured on 8 Hub C++ packages rebuilt from
  scratch copies: all 559 structor symbols now come from DWARF (they had 0), with
  real parameter names and `this`. Verifiers are unchanged (tinyxml2 11, pugixml
  13, box2d 15, clipper2 233, stl 35, imgui 202). msdfgen's two `@test_broken` pins
  for this and the next item turned into unexpected passes, and are now plain tests.
- The `int` return some template-class destructors were given, from
  `infer_return_type` splitting the class on a `::` inside `<>`, disappears with
  this: destructors take `void` from DWARF.
- **`T&&` was unmodelled.** `DW_TAG_rvalue_reference_type` had no `type_refs` entry,
  so every move constructor's parameter resolved to `"unknown"`. The string mappers
  (`dwarf_type_to_julia`, `cpp_to_julia_type`, `TypesCpp.infer_cpp_type`) stripped a
  single `&`, which turned `T&&` into `Ref{Ref{T}}`. It now resolves to `T&&` and
  maps to one `Ref{T}`; it is an address at the ABI level, exactly like `T&`.
- Tests: `test_dwarf_attribution.jl` "rvalue references are references" (verbatim
  readelf), `test_symbol_hygiene.jl` for the C4/D4 key rewrite (all six variants, a
  template class, and refusal of an ambiguous pair), and a `geom::Segment2D(Point2D,
  Point2D)` constructor in the `stress_test` fixture, checked by metadata source and
  by the values it stores. The fixture test goes red with the join neutered.
- Found while doing this, not changed: GeneratorCpp skips a constructor when its
  bare name equals its **qualified** class, which only happens at global scope. So
  `ns::T::T` is emitted and `T::T` is not (logged in CLAUDE.md open problems).

### A throwing C++ function can no longer take the ccall path by sharing a name (2026-09-26)

Tier 3 (`ccall`) has no landing pad. A C++ exception thrown through it runs
`std::terminate` and the process dies (`terminate called after throwing …`, exit 134).
So a C++ function may take Tier 3 only if no exception can leave it. That was decided
by `_scan_noexcept_functions`, a regex over the sources that returns **bare** names.
Every function with one of those names was marked noexcept, so:

- `B::get(int)`, which throws, rode along with `A::get() const noexcept`;
- every constructor of a class with a `noexcept` move constructor was "noexcept",
  including the ones that validate and throw;
- `noexcept(false)` matched the regex too.

**Hub fmt shipped eight of these**: `fmt::file::file(path, flags)`,
`fmt::buffered_file::buffered_file(path, mode)`, `fmt::file::dup2(int)` (its
`dup2(int, std::error_code&) noexcept` overload supplied the name),
`fmt::ostream::ostream`, and their ABI-tagged twins. Re-wrapped from the Hub's current
metadata, `dup2(-1)` aborted with `std::system_error`. After the fix it raises
`CxxException` and the process lives.

- A name is now only a **candidate**. The proof is LLVM's `nounwind` on the function's
  own mangled definition in the IR the binary is linked from (`_nounwind_definitions`;
  clang stamps it on every `noexcept` definition). A definition that can unwind is
  never `nounwind`, so every false positive above is gone.
- Deliberately **not** widened: `nounwind` alone would also move every function the
  optimizer proved non-throwing to Tier 3. Tried on the Hub, that surfaced Tier-3
  emitter gaps the thunks tolerate: box2d `b2Contact::AddType`'s nested enum `Type`,
  and fmt `buffer<char>`'s constructor with an inferred `Any` parameter. Both were
  refused loudly by the wrapper guards, but that is a separate change. With the
  intersection, the routing can only lose Tier-3 functions, never gain them.
- The DWARF pass no longer sets `is_noexcept` whenever a function-level line contains
  the substring "noexcept", and the demangled-name substring check is gone. With no IR
  (ingest), nothing is noexcept, so all C++ goes to Tier 2.
- Measured on 8 Hub C++ packages rebuilt from scratch copies: only fmt's routing
  changed, where exactly those 8 functions left Tier 3 and none entered it. Verifiers
  are unchanged: tinyxml2 11, pugixml 13, box2d 15, clipper2 233, stl 35, imgui 202,
  msdfgen 21 plus 3 pinned broken.
- Tests: `test_noexcept_routing.jl` (CI; the rule tests go red with the name-only rule
  swapped back in by exact signature). The `callback_test` fixture gains
  `collide::{Quiet,Loud}::value` and `collide::checked() noexcept(false)`, asserted by
  tier and by a real throw in a subprocess, because a regression is an abort.

### `restrict`, `volatile` and `_Atomic` resolve; `Any` can no longer reach a ccall argument (2026-09-26)

The DWARF parser had no entry for `DW_TAG_restrict_type`, `DW_TAG_volatile_type` or
`DW_TAG_atomic_type`, so `resolve_type` answered `"unknown"` for every type behind
one. `restrict` sits on the pointer itself, so `int *restrict a` came out as a
parameter of type `Any` — and `Any` in a ccall argument tuple passes the Julia
object (a `jl_value_t*`), not the pointer. The call completed and returned a
plausible, wrong answer. `sum(a, 4)` over `[1,2,3,4]` returned a large garbage
integer; a `restrict` NULL check saw a non-NULL box.

- **Hub cglm shipped 58 of these** (`glmc_mat4_make(const float *__restrict src, …)`
  and every other `__restrict` parameter). On its Tier-1 path they raised
  `Malformed llvmcall`. On the ccall splice a precompiled consumer gets, they wrote
  garbage into `dest`.
- The three qualifiers now resolve straight through to their target type. They
  carry no ABI information, and adding a prefix to the type string would give
  every downstream mapper a spelling only some of them strip. A qualifier with no
  target qualifies `void` (`volatile void *` → `Ptr{Cvoid}`).
- **Measured across the Hub** by running the old and new parser on the same readelf
  dumps (33 packages; llamacpp and onednn not run): 860 function signatures and
  11 structs changed, and every change is `unknown` becoming a real type.
  Everything else was identical. The 11 structs are those with a `volatile` or
  `_Atomic` member (lmdb, lua, sqlite). Six now get typed fields instead of a byte
  blob, and all 11 still equal their DWARF `byte_size`. A/B rebuilds of lmdb, lua,
  sqlite, tinyxml2, pugixml and cglm pass their own verifiers unchanged
  (cglm test_deep 753/753).
- **Guard: `_assert_no_any_ccall_argument`**, the argument-side twin of
  `_assert_no_any_ccall_return`. The wrapper refuses to write if any foreign call
  declares an argument `Any` (`ccall` tuple, `@ccall` fixed arguments, Tier-1
  `llvmcall` `Tuple{…}`). It walks the parsed AST, because the return type in
  front of the tuple can contain commas. Variadic `@ccall` arguments are exempt:
  they are the user's own `[wrap.varargs]` declaration, and Hub lua passes a Julia
  object to `%p` on purpose. The guard also makes `long double` parameters loud,
  since they still map to `Any` (open, see CLAUDE.md). A library with one fails to
  wrap until the symbol is excluded, instead of shipping a silently wrong call.
  Before this change, a comment in `test_wrapper_type_bindings.jl` called
  argument-position `Any` "legitimate". That belief is how the cglm functions
  shipped, and the comment is corrected.
- Tests: `test_dwarf_attribution.jl` "restrict / volatile / _Atomic resolve through"
  (verbatim clang 22 readelf; it goes red with the pre-fix parser
  `include_string`'d back in), and `test_wrapper_type_bindings.jl` "Foreign call
  must not take Any". With the pre-fix parser, the guard alone refuses the audit
  fixture and names both `restrict` functions.

### Wrap-surface fixture reads the PE export directory (2026-09-24)

`test/test_wrap_surface_guard.jl`'s oracle ran `nm -D --defined-only`. That is
ELF's dynamic symbol table, and on a PE image GNU `nm` exits 1 with "File
format has no dynamic symbol table" — the same fact the guard itself already
handles by reading the export directory. The fixture check threw before any
assertion, which aborted `devtests.jl` after a green prefix. `dynsym` now
asks `_pe_exported_names` on Windows and `nm -D` elsewhere, so the oracle and
the guard read one table.

### Local entities and `decltype` returns get their own name and class (2026-09-24)

The build's `_qualified_name_parts` cut a demangled name at its first `(` outside
`<>`. Two GNU demangler shapes put a paren group in front of the function's own
parameter list, and both lost the real name. This closes the "still open" item
from v4.1.0 below.

- **Lambdas took the enclosing function's name.** In
  `fmt::v12::detail::write_fixed<…>(…)::{lambda(…)#3}::operator()(…) const` the
  cut fell on `write_fixed`'s parameter list. The call operator got name
  `write_fixed<…>` and class `fmt::v12::detail`, so lambdas #1 and #3 shared one
  Julia name and dispatch signature. Wrap reported 12 distinct entry points
  collapsed, and 10 of them were these lambdas. The survivors became extra
  methods on the real `write_fixed`, `write_int` and `do_write_float` functions.
  Class is now the demangler's prefix, enclosing signature included
  (`…write_fixed<…>(…)::{lambda(…)#3}`). The name is `operator`, which is the
  spelling every `operator()` already has.
- **imgui's lambda invokers gained a phantom `this`.** imgui_demo converts two
  lambdas to function pointers. Their static `__invoke` got class
  `ExampleDualListBox` and `ExampleAssetsBrowser`, which are real structs, so
  both receiver gates added a `this`. The shipped wrapper passes three arguments
  to `__invoke(self, idx)`, each one slot off. These are demo classes, not the
  ImGui API. The class is now the closure type, which is not a struct, and both
  gates say no. The imgui wrapper changes on its next rebuild.
- **A `decltype (…)` return type emptied the name.** `decltype ({parm#1}(0))
  fmt::v12::loc_value::visit<…>(…)` was cut at the decltype's `(`, which left
  `"decltype "`, and the return-type strip removed the rest. 8 fmt `visit`
  methods had name `""`, class `""` and `is_method` false. The wrapper named
  them by mangled symbol (v4.1.0). They are now
  `fmt_v12_loc_value_visit_fmt_v12_detail_loc_writer_char` and its siblings.
- **The fix.** `_param_list_paren` starts from the old answer. It skips a group
  that belongs to a `decltype`, or that is followed by cv/ref qualifiers and
  `::` (a local entity's enclosing function, or `(anonymous namespace)`). It
  ignores the `(` inside `{lambda(…)#N}`. Every other shape gets the old answer
  back. The return type is stripped from the outermost name only, because
  `A::f() const::Local::g()` has a depth-0 space that is not one. `_name_prefix`
  uses it too, so `is_method` agrees with the class. `parse_parameters`, the
  fallback when DWARF has no parameters, still takes the first group. DWARF
  supplies the parameters for all 47 functions below.
- **Only these functions moved.** The old and new derivations were run over
  every function in all 33 Hub packages' metadata. 47 changed (fmt 45, imgui
  2), all of them one of these two shapes. Both receiver gates agree on all
  3,087 method rows the new derivation produces. fmt was rebuilt twice from
  identical scratch copies, once with HEAD's derivation and once with the fix.
  The metadata differs only in `name`, `class` and `is_method` of those 45
  functions. Unreachable entry points went from 12 to 2. The wrapper gains 45
  names and loses 12: the 8 mangled fallbacks, plus 4 names that only a
  misnamed lambda carried (`write_ptr<…>` and `for_each_codepoint<…>`, whose
  real functions are not exported). Both wrappers load. The 2 collisions left
  are `detail::buffer<char>::data()` and its `const` overload, which differ only
  in the constness of `this`.

`test/test_local_entity_names.jl`.

## v4.1.0 (2026-09-24)

**Bounding the wrap surface.** A wrapper used to be whatever `nm` and DWARF
reported. For libraries that compile vendored internals into the same `.so`, that
made wrappers that did not load, or that exported symbols the loader could not
resolve. This release adds guards that refuse those builds, and knobs that narrow
the surface on purpose.

API changes. `RepliBuild.DAGDiff` is removed; it was exported. `[wrap] dag` is
now ignored with a warning. New keys, all opt-in: `[compile] visibility`,
`[wrap] exclude_symbols`, `[wrap] surface_types_only` and
`surface_types_extra`. `[link] link_dirs` now emits an rpath as well as `-L`.

### Function names are one derivation, and total (2026-09-24)

fmt 12.1 instantiates `detail::write_padded` on a lambda's closure type. The
GNU demangler spells that type `…::{lambda(fmt::v12::basic_appender<char>)#1}&>`.
The function-name replace-list had no catch-all, so `{`, `}` and `#` reached 58
definitions, and `_assert_wrapper_parses` refused the module. The Hub's fmt had
no `Fmt.jl` at all, with or without DAGDiff. This is the function-name spelling
of a failure class already fixed for types: DWARF's `(lambda at file.cpp:L:C)`
type spelling broke the llama.cpp wrapper in the same way (2026-08).

- **One derivation.** The list existed as four inline copies (C and C++, main
  and varargs), plus a shorter fifth one in GeneratorCpp for the names that
  proxies and deleters reference. The copies had drifted: C had no `@` or `~`,
  and the varargs paths had no `+ = - * /`. All five now call
  `_julia_function_name` (`Wrapper/Utils.jl`). It keeps the old list, then turns
  any character `Base.is_id_char` rejects into `_`. The lambda number survives,
  so distinct lambdas keep distinct names. `%`, `^` and `|` become `mod`, `xor`
  and `or`, because `_` would collapse all three onto `operator()`'s name.
- **Empty names were silent.** 8 fmt functions return `decltype ({parm#1}(0))`
  and arrive from the build with the name `""`. They were emitted as
  `function (this::Any, vis::Any)`. That is an anonymous function: valid syntax,
  so nothing refused it, and it binds nothing. They now take the mangled
  symbol, which is the name demangle failures already get. All-underscore names
  become `c__`. The 29 reserved words (`end`, `local`, …) get a `_` suffix. The
  parser is the reference here, not `Base.isidentifier`, which returns `true`
  for "end" on 1.13. Contextual words (`type`, `in`, `where`) are legal function
  names and stay as they are.
- **No shipped name changed.** The old and new derivations were run over every
  function in the metadata of all 33 Hub packages (11,670 functions, 74 of them
  varargs). Every name that was a valid identifier comes out byte-identical. No
  new name is invalid, and no names merged. Re-wrapped pugixml, box2d and lua
  are byte-identical apart from the timestamp and the baked path. fmt now wraps
  (12,202 lines) and loads. Its 362 "unbound export" drops are gone: they were
  an artifact of the body not parsing.
- **Still open, and not a sanitizer issue.** The build's `_qualified_name_parts`
  cuts the `…::{lambda(…)#N}::operator()` tail off a lambda's call operator. As
  a result, 10 fmt `write_fixed` lambdas share one name, and
  `_dedup_method_chunks` reports them as unreachable. The same function also
  produces the empty names. Verifying a fix there needs a rebuild, not a
  re-wrap.

`test/test_function_name_derivation.jl`.

### DAGDiff removed (2026-09-23)

`src/IRGen/DAGDiff.jl` is gone. Wrap consulted it in one decision, OR'd with
`is_ccall_safe`, and Build never called it. A static audit on 2026-09-23 over
all 10 C++ Hub packages (4,733 functions) found it flagging 28 functions
(fmt 24, pugixml 3, llamacpp 1). All 28 are already sent to Tier 2 by
`is_ccall_safe`, so 0 are flagged only by DAGDiff. That matches the 2026-08-08
audit (3 → 0). `is_ccall_safe` already sends every non-noexcept mangled C++
function to Tier 2. The Julia-side layout models natural alignment without the
generator's explicit `_pad_N`/`_pad_tail` fields, so ~93% of its ~24.6k
reported mismatches are gaps the emitted struct already corrects: the diff
compares DWARF against a layout the generator never emits.
`DAGDiffResult.lowering_order` is computed and read by nothing. The
`<project>/dag/` HTML/DOT renderer went with the module. `[wrap] dag` now warns
and is ignored.

### Linking a module too large for one clang process (2026-09-21)

`create_library` hands clang the linked module as one translation unit. Clang
gives every debug location a `SourceLocation` in a 32-bit offset space, and
Hub onednn's merged `-g -fstandalone-debug` module (3.9 GB of linked IR, 21.4M
metadata records) runs out of them: `translation unit is too large for Clang
to process: ran out of source locations`. This is one process's budget, not a
parallelism limit. Passing clang the IR vector instead is no fix, because that
is still a single `SourceManager`.

On that diagnostic, each per-TU IR file is now compiled to its own object in
parallel, under `build/obj/`. Objects newer than their input are reused. The
objects are then linked with the same flags. The trigger is the diagnostic,
not a size threshold, because the budget is spent by debug locations, not
bytes. Debug info is kept: stripping it would produce a `.so` the wrapper
cannot read. `compile_project` passes the unmerged list as `per_tu_ir`. A
direct `create_library` call without that list errors, since a merged module
cannot be split after the fact. No CI test covers this path; onednn's build is
the integration test.

### Enumerator named `_` no longer empties the module (2026-09-20)

oneDNN spells enumerators literally `_`. `_sanitize_cpp_type_name` collapsed and
trimmed that to `""`, and `_assert_wrapper_parses` refused a 271k-line wrapper
over two enumerators. All-underscore names now sanitize to `c__` in **both**
sanitizers. Plain `_` would parse, but Julia treats it as write-only, so the
member could never be referenced. The C sanitizer previously renamed such a
member to `_UnknownType`. C++ keeps `""` as the empty-name sentinel its callers
rely on. `test/test_enum_underscore_name.jl`.

### Identical enums alias instead of rebinding members (2026-09-20)

DWARF records `std::map` member typedefs (`key_type`, `value_type`) as separate
enums carrying the underlying enum's enumerators. The second `@enum` silently
rebound every member, so every ccall taking the real enum raised
`MethodError: Cannot convert … key_type` — while onednn's deep test stayed
green. An enum whose member set is identical to one already emitted is now
emitted as `const Alias = Canonical`, in both generators.
`test/test_enum_alias_collision.jl`.

### `[wrap] surface_types_only`, and unresolvable globals dropped (2026-09-20)

`surface_types_only = true` emits only the types reachable from exported
functions, method receivers (`class`) and globals present in the dynamic symbol
table. On onednn that is 79 of 2974 types, and it is what makes the module load:
internal nGEN types shadowed `Base.Integer` and emitted duplicate fields. The
option is **opt-in**. A reachability walk cannot see types used only through
function-pointer members (md4c) or constant-only enums (argon2), so
`surface_types_extra` (anchored globs) retains them. A pattern that matches
nothing is a hard error.

Independently and unconditionally, `_drop_unresolvable_globals!` now removes
globals absent from the dynamic symbol table before either generator runs. An
accessor for such a global could only fail at the call site. That was 656 of
onednn's 1006 functions, and every one of llamacpp's 4099 globals.
`test/test_surface_types.jl`.

### `[link] link_dirs` emits an rpath (2026-09-20)

`-L` answers where a library is at link time, not at load time. Linking against
another Hub package's `.so` recorded a bare `DT_NEEDED` that resolved to the
distro copy at runtime, so the process held two copies of process-global state.
Each `link_dirs` entry now also emits `-Wl,-rpath`, with `$ORIGIN` first. This
is skipped on Windows, where PE has no RUNPATH.

### `[wrap] exclude_symbols` (2026-09-20)

Anchored globs (`*`, `?`; every other character is literal, so `operator+`
means itself) matched against a function's name, demangled name and mangled
name, and against globals. They apply at wrap time on both wrap paths, so
changing the filter re-wraps without recompiling, and `compilation_metadata.json`
keeps the full picture. A pattern that matches nothing is a hard error (a stale
filter), as is filtering away every function. `test/test_exclude_symbols.jl`.

### `[compile] visibility` and `VisibilityProbe` (2026-09-15)

`-fvisibility=hidden` narrows the API to what a library annotates. For a library
that does not annotate its exports, or whose export macro is conditional and
inactive, it erases the whole API. `RepliBuild.VisibilityProbe.visibility_probe(toml)`
compiles the package's sources with the flag and reads visibility off the IR, so
you can measure before choosing. RepliBuild's own macro shims are excluded from
the verdict; counting them read lua as annotated. The verdict is per
configuration: cJSON annotates only with `CJSON_API_VISIBILITY` defined.
`[compile] visibility = "hidden"` is the declared form. It goes through
`get_compile_flags`, so it invalidates the IR cache. It also honours the legacy
raw flag, refuses a contradiction between the two, and survives
`discover(force=true)`. `test/test_visibility_probe.jl`,
`test/test_compile_visibility.jl`.

### Wrappable functions must be reachable at runtime (2026-09-15)

Metadata is correlated against `nm -g`, while the wrapper resolves through the
dynamic table (`nm -D` / PE exports). `verify_wrap_surface` runs before the
project hash is saved. It refuses an empty surface (R1) and any wrappable
function missing from the dynamic table under its mangled name (R2). Across 31
Hub packages R2 finds no offenders, which is what justifies a hard error. R1
originally applied only when static promotion had renamed symbols. That missed
the more common path — `-fvisibility=hidden` with promotion off, which is how
llamacpp shipped a zero-function wrapper — and it now fires on any empty
surface. `test/test_wrap_surface_guard.jl`.

## v4.0.1 (2026-09-13)

**Julia 1.13 / libLLVM 20 stability.** 4.0.0 shipped against Julia 1.12 and
libLLVM 18; 1.13 moved the bundled LLVM to 20, which broke the Slicer's
LLVMExtra calls, exposed a toolchain-discovery ladder that version-checked
nothing, and turned the C external hatch into a cross-major parse failure.
`Pkg.test()` also did not run at all. No API changes.

### C-bucket external hatch must not use a newer PATH opt (2026-09-13)

`[link] fallback = true` for C used to take PATH's `llvm-link`/`opt` when
`/usr/lib/llvm20/bin` was absent. On Windows that is MSYS2 LLVM **22** against
Julia 1.13's JLL clang **20**. `opt` wrote IR that `create_library` then
handed to clang 20, which died on `nocreateundeforpoison` (`unterminated
attribute group`) — a parse error, not a version error. Default C
(`fallback = false`, in-process libLLVM 20) was already fine.

`c_toolchain_bin_dir` now accepts a PATH `llvm-link` only if its major equals
`Base.libllvm_version.major`, and looks for `.exe`. A C fallback with no
matched bin is a hard error naming the hatch, not a clang parse. The
devtests hatch case `@test_skip`s when the bin is absent, so the rest of
the suite still runs.

### Unwind tables stop being a side effect of the landing pad (2026-09-13)

`setUwtableAsync` was called only inside the three `may_throw` lowerings, so a
thunk got an unwind table only if it also got a landing pad. Those are separate
questions: the table is what lets a throw *leave* the frame, which is prior to
who catches it. Windows proves the split — it lowers every `may_throw` to a
plain call and catches in libJLCS's `jlcs_guard_*`, reaching that frame only
because `.pdata` exists — yet on Windows `hasInvoke` is permanently false, so
the call never fired there at all.

The post-conversion walk in `JLCSPasses.cpp` and the matching one in
`JLCSCAPIWrappers.cpp` (AOT) now stamp `uwtable` on every `llvm.func` with a
body (`!isExternal()`), independently of the personality attribute, which stays
gated on an actual invoke. Restores gdb `bt` through non-throwing thunks;
stepping was never affected (that is `.debug_line`).

**The landing pads are NOT removable on top of this, and that was measured.**
`jlcs_guard_*` is reached through a `Sys.iswindows()`-gated path in
`JITManager`; on Linux Julia calls the thunk directly, so no C++ frame exists
to catch in and the in-thunk landing pad is the only catcher. Deleting them
with uwtable in place aborts — `terminate called after throwing an instance of
'std::runtime_error'`, SIGABRT. Un-gating the guard call path is the
prerequisite for that cleanup, and it puts a C++ frame in every Tier-2 call.

### Windows: three new CI tests made runnable on PE (2026-09-12)

`Pkg.test()` died on Windows in files that landed with Unix fixtures while the
same suite was green on Linux — three independent instances of "the assertion
is true of the Unix spelling of the fact". The fake `llvm-config` was a shebang
script, so `_llvm_major_of` always scored 0 and newest-wins never saw a usable
prefix (Windows now emits `.cmd` shims; Unix keeps the shebang). Toolchain
advice shelled to `sed`/`head` and compared Arch/Fedora/Debian lines against
`_LLVM_ADVICE`, which on Windows is the MSYS2 pacman stanza (the doctor now
names Unix and Windows copies separately). Project-hash scratch TOMLs wrote
`C:\Users\...` into a quoted string, and TOML reads `\U` as a unicode escape,
so every testset errored before hashing anything. `Pkg.test()` exit 0 on
Julia 1.13.0, Windows.

### Slicer: use LLVM.jl setters that exist on libLLVM 20 (2026-09-12)

Julia 1.13 ships libLLVM 20, where LLVMExtra's `LLVMSetInitializer2` and
`LLVMSetPersonalityFn2` were folded into the upstream C API. LLVM.jl 9.13 puts
those Extra names on `LLVM.API` only for older libLLVM, so on 20 they are
simply missing — zlib wrap hit it on the first reached global with
`UndefVarError: LLVMSetInitializer2`. Now calls `LLVM.initializer!` /
`LLVM.personality!`, which already pick the right symbol per version. Verified
on Julia 1.13.0 with Hub `test_deep.jl` 271/271.

### `Pkg.test()` actually runs now (2026-09-10)

The suite was green under `julia --project=. test/runtests.jl` and **failed
under `Pkg.test()`** — which is how CI invokes it. `Pkg.test()` builds an
environment from `[deps]` plus the `[targets]` test extras, and
`test_struct_layout.jl` imports `Logging`, which was in neither. It ran 21
testsets and died with "Package Logging not found in current path". Nothing in
the tree said which invocation was authoritative.

`Logging` added to `[extras]` and `[targets].test`. Guarded in `runtests.jl`:
every `using`/`import` in `test/*.jl` must name something in `[deps]`, the test
target, or the package itself, and every `[targets].test` entry must exist in
`[extras]`. It checks the *declaration* rather than shelling to `Pkg.test`,
which keeps it cheap and names both the package and the importing file. Two
guards against asserting into an empty loop: the scan must find `Test` and at
least five distinct imports.

### Project hash walks include dirs recursively (2026-09-10)

The include-dir walk was `readdir`, top level only, so a header one directory
down could be edited freely while the build reported "project unchanged"
against modified sources. `include/<lib>/<lib>.h` is the ordinary C layout —
SUNDIALS generates exactly `include/sundials/sundials_config.h` — so the
headers most likely to matter were the ones least likely to be seen. Now
`walkdir`, with the path hashed alongside the bytes so a rename (or two headers
swapping contents) is not invisible, and sorted descent so the key cannot
depend on enumeration order.

Recorded because the originally *reported* bug was not the one that existed: a
source edit does invalidate the project cache, verified twice. The earlier
symptom was `build()` having saved its hash inside the same process whose
`wrap()` then threw on the AOT assert — so the next run's "project unchanged"
was correct, and the `rm .replibuild_cache/project_hash` in that session was
cargo-cult. Seeding the thunk manifest was what actually unblocked it.

### LLVM prefix search: gate on version, prefer newest (2026-09-10)

The C prefix ladder listed `/usr/lib/llvm-20` down to `-15` — every entry
*below* the 21 minimum, with 21+ absent entirely — so a Debian box with LLVM 22
at `/usr/lib/llvm-22` had its only usable install walked straight past.
Auditing that turned up a worse defect underneath: **the loop version-checked
nothing.** It returned the first prefix carrying `clang++` and `llvm-config`,
so where the distro default `/usr` LLVM is too old, that was the answer, and
the failure surfaced later inside CMake naming a missing header instead of here
naming a version.

The list is now generated from `MIN_LLVM_VERSION..MAX_PROBED_LLVM_VERSION`, and
selection picks the newest candidate that *meets* the minimum. A prefix whose
`llvm-config` answers something unparseable scores 0 and is skipped rather than
accepted. `MIN_LLVM_VERSION` moved to `LLVMEnvironment` (loads first) with
`EnvironmentDoctor` importing it instead of declaring its own `= 21` — three
copies of that fact is how the ladder drifted below a minimum it did not share.

### Toolchain advice: one floor, one install hint (2026-09-10)

Removes the last copy of the LLVM floor, `LLVM_MIN_MAJOR=21` in
`src/mlir/build.sh`, which now **derives** it by reading `const
MIN_LLVM_VERSION` out of `LLVMEnvironment.jl`. No fallback literal when that
read fails — a default is exactly how the second copy comes back — so it errors
naming the file instead. Also removes a reassignment further down that was
silently clobbering the derived value with 21 again.

`build.sh` carried four install hints that disagreed: two spellings of the Arch
line, three of the Ubuntu line, one with `mlir-21-dev` hardcoded next to a
`${LLVM_MIN_MAJOR}` interpolation in the same file. Collapsed to one
`install_hint()` used by all three failure paths, matching the doctor's
`_LLVM_ADVICE`. `test_toolchain_advice.jl` (20 asserts, wired) holds the
invariant: `build.sh` must derive rather than restate the floor, pin no package
version, define exactly one hint with no package-manager line outside it, and
its Arch/Fedora package sets must equal the doctor's.

### Quadratic DWARF parse, a `wrap()` network reach, and the drop report (2026-09-09)

`parse_dwarf_dump` answered two per-struct questions ("which DIEs name me as
parent?") by rescanning all of `type_refs` each time — aggregates × DIEs × 2,
quadratic in the binary. Hub curl: 196,841 DIEs, 6,594 aggregates, 415s, and
nearly all of it two scans that found **nothing**, since curl is C and has zero
`DW_TAG_inheritance` and zero template params. Every C library paid the full
bill to build two empty arrays. One O(N) parent index up front:

```
liblua      203K lines     7.11s ->  1.35s
libcurl     873K lines   414.8s  ->  3.43s
llamacpp   5.02M lines              17.6s   (264MB dump, 71697 fns)
```

Byte-identical output, verified by SHA over sorted `struct_defs` on lua, curl,
and on tinyxml2/pugixml which carry real inheritance (8 and 10 structs with
`base_classes`).

### AOT bootstrap deadlock, and a doctor that certified untested tiers (2026-09-10)

A fresh C++ package with `aot_thunks = true` could not converge. AOT reads
`thunk_manifest.json` at BUILD to decide what to emit; only `wrap` can compute
that set — and wrap's `_assert_aot_thunks_present` threw **before** the manifest
write. So AOT emitted nothing, wrap demanded N, wrap died, the manifest stayed
stale, and the next build read the same stale file. The error's own advice
("rebuild so AOT sees the same symbols") was unreachable, because rebuilding
re-read the file wrap had refused to update.

Recording what wrap needs is not the same act as certifying the library
provides it. `_write_thunk_manifest` now runs first and returns a note the
refusal quotes, so the cycle converges in two passes with no hand-editing:
pass 1 refuses and updates 0 → 5, pass 2 builds clean. Verified on Hub
`hello_world` from a hand-reset empty manifest. One writer now — Generator.jl's
duplicate write is gone, since a write on the far side of the refusal is
exactly the one that never happened.

### First Windows run of the 2026-09-06 Linux work — and the port leftovers it surfaced (2026-09-07)

`julia 1.12.7`, MSYS2 CLANG64, system LLVM/MLIR **22.1.8**, `libJLCS.dll` present.
The STL half of that work was already correct here; the SysConfigGen half was
not, and nothing about it raised.

**SysConfigGen compared '/' paths against '\' ones and said no to every one.**
`capture_config`'s new classification and layout are the first code in that
module to *depend* on the path spelling rather than merely tolerate it, and its
two sources disagree on Windows: `compile_commands.json`, which cmake always
writes '/'-separated, and `walkdir`/`relpath`/`abspath`, which answer in the
host separator. Every comparison silently returned false.

- **The real generated TU was classified as try_compile scratch and dropped.**
  `compiled_gen` is keyed on the build-relative path off the compile line
  ('/'), `gen_sources` on the walk ('\'), so the set difference put *every*
  generated source in `scratch_sources`. On the cmake fixture `gen_table.c` —
  which the target compiles — was skipped by the capture and left out of
  `[compile] source_files`. The library would have linked without it.
- **`_is_cmake_internal` matched nothing**, so cmake's own
  `CMakeFiles/<ver>/CompilerIdC/CMakeCCompilerId.c` reached the classifier.
- **`_build_include_roots` and `_translate_includes` returned empty.**
  `abspath` spells the separator natively on one side of a `startswith` whose
  other side is '/'-joined. `include_roots` came out `[""]` instead of
  `["include", ""]`, so `:auto` collapsed to the build-tree layout and a header
  included as `<fixt/fixt_config.h>` landed where `-Iconfig` cannot resolve it
  — precisely the defect the layout work exists to fix.
- **`_rel_source` returned absolute paths, and that HUNG the process.**
  `_collapse_excludes` walks `dirname` until it is `""`, but `dirname` is
  idempotent at a filesystem root — `"C:\\"`, and `"/"` on POSIX — so the loop
  only ever terminated for a relative path. The suite spun a core with no
  output and no error. It now stops at the fixed point whatever it is handed,
  which closes the latent POSIX case with it.

Fixed at ONE seam rather than a branch per site: `_posix` normalizes wherever a
host path enters the module, and is `Sys.iswindows()`-keyed for the same reason
`Compiler._canon_path` is — a backslash is a legal POSIX filename character.
`_rel_source` and `_translate_includes` join through `_join_rel` rather than
`joinpath`, since their results are matched against `config_rel * "/"`
downstream — and `_join_rel` keeps `joinpath`'s empty-prefix behaviour
deliberately: `cmake_probe` defaults `clone_rel` to `""`, where a bare
`a * "/" * b` yields an ABSOLUTE path. Windows
now returns the Linux answers exactly on the cmake fixture: `generated_sources`
`["gen_table.c"]`, `scratch_sources` `["PROBE_TEST/ltest.c"]`, `include_roots`
`["include", ""]`, target files `["a.c", "b.c", "config/gen_table.c"]`.
`test_sysconfiggen.jl` **61/61**, the same count as Linux.

**The STL force-ctor fix is right on Windows; its assertions were libstdc++'s
spelling of it.** libc++ emits standalone `vector[abi:nqe220108]()` /
`map[abi:nqe220108]()` at `-O2` and `extract_stl_method_symbols` binds exactly
one constructor per container, the default one — the fix works as built. What
was red is the `-O2` emission probe: three `nm` regexes written without libc++'s
inline namespace (`std::__1::`) or its `_LIBCPP_HIDE_FROM_ABI` tag, and two
`full_signature` equalities against the untagged spelling. Restated as
invariants — optional inline namespace, optional `[abi:...]`, tag stripped
before comparing which ctor bound. Same lesson as `_canon_path`: a test that
states one host's answer instead of the invariant goes red on the other for a
correct build.

`_classify_stl_method`'s iterator guard had that shape in the CODE, not the
test: libc++ spells vector's iterator `__wrap_iter`, which `r"iterator"i` does
not match, so Windows bound `erase`/`insert` overloads Linux drops. Benign
today — only `CppMap.delete!` reads an `erase` thunk, and map's libc++ iterator
is `__map_iterator`, which the old guard does catch (verified against a real
`-O2` build, not assumed) — but the hosts now bind the same set instead of
resting on that. `test_stl_extract.jl` **56/56**.

**`[wrap.macros]` produced nothing on Windows, because `visibility("default")`
is not how PE exports.** Found by taking SysConfigGen past its own tests: a
pcre2 harvested and built entirely on Windows came out with **14 shims defined
by `nm -g` and 0 in the export directory**, which is the list the wrapper reads
on PE — so every `PCRE2_*` constant was missing from the module and 23 of the
package's 24 failures were `UndefVarError: PCRE2_CASELESS` and friends.
Reduced: `visibility("default")` and `__declspec(dllexport)` both DEFINE a
symbol in a PE, and only the second exports it. The shim TU now carries
`RB_SHIM_EXPORT`, keyed on `_WIN32` — the compiler's target decides, not the
host running RepliBuild — with the ELF spelling unchanged (it is load-bearing
there for `-fvisibility=hidden` projects like box2d3).

That fix alone would have been a worse bug than the one it closed. **A
`dllexport` anywhere turns mingw's auto-export off for the WHOLE image**, so
adding ours to a library that exports nothing explicitly ERASES its API:
measured on a two-function probe DLL, the export table went from
`{lib_a, lib_b, shim}` to `{shim}` — the wrapper would then emit the constants
and nothing else, with no error anywhere. `create_library` now asks
`_pe_export_intent` whether anything OTHER than a shim is `dllexport`ed,
reading it off the IR (LLVM prints the linkage beside the symbol name, so one
pass answers it, and it works on the LTO path where a filename test would not).
When ours are the only explicit exports it hands back `-Wl,--export-all-symbols`
— which is exactly what the auto-export default expands to, CRT still excluded
by ld's own list, so the link produces the set it always would have.

Measured both shapes on Windows:
- pcre2 (exports explicitly, via `PCRE2_EXP_DECL`) — export table **78 API +
  14 shims, zero CRT**; no `--export-all-symbols`, so its chosen surface is
  untouched. `packages/pcre2/test.jl` went **39 pass / 8 fail / 16 error →
  76 / 1 / 0**, the one remaining failure being the suite's own
  `endswith(lib, "libpcre2.so")`, i.e. Linux's file extension.
- a library exporting nothing of its own — all three symbols exported and all
  three wrapped, including the shim.

Guarded twice, both toolchain-free: the emission split in
`test_c_generator_policies.jl` (including a count, so one un-marked shim is a
failure rather than one silently missing constant), and `_pe_export_intent`'s
three decisions in `test_windows_port.jl`.

**Two port leftovers, both `/dev/null`-class, both older than this work:**

- **`test_win64_abi.jl` skipped on the only host that can execute the rules it
  pins.** Its oracle probe ran `clang --target=... -o /dev/null`, and `run` does
  not go through a shell, so clang got the literal path and resolved it as
  `\dev\null`. The probe concluded a CLANG64 clang "cannot target
  x86_64-w64-windows-gnu" — its own host — and the file `@test_skip`ped.
  Writing to a real temp file instead: **95/95 on Windows**, up from one skip.
  The table encoded on Linux as a specification is now checked against clang on
  a machine that can run it.
- **`test_jlcs_invariants.jl` §D ran `nm -D` on a PE**, which is a hard error
  ("File format has no dynamic symbol table"), not an empty answer — the same
  fact the port already recorded for the wrapper's three export sites, at a
  fourth site nobody converted. Nor is there anything for it to find: PE binds
  every symbol at link time, so a DLL still carrying an unresolved
  `mlir::jlcs::` reference cannot link. The RTLD_NOW probe above it is the whole
  check on Windows and is the stronger half. **16/16**, was 16 + 1 error.

### Three more tests that stated Linux's answer, and the objdump behind one of them (2026-09-07)

Each was red on Windows for a reason unrelated to what it tests, and each was
already red before the pull.

**`test_struct_abi` 28/2 → 30/30. Both failures were `long`.** §A's synthetic
metadata declared a member `c_type = "long"` and asserted
`!llvm.struct<packed (i64)>`; the generator emitted `packed (i32)`, which is
CORRECT — `C_LONG_MLIR` is `i32` under LLP64. §C's C fixture was
`typedef struct { long a, b, c; } B3;`, so 12 bytes on Windows, while the
hand-written MLIR beside it said `!llvm.struct<(i64, i64, i64)>` and the Julia
side read `NTuple{3,Int64}` — `b3_make(7, 8, 9)` came back
`(0x8_00000007, 0xFFFFFFFF_00000009, 4)`, three 32-bit values read as 64-bit.
The shape under test is MEMORY-class-by-sret, not the width of a `long`, so the
fixture and its metadata now say `long long` (8 bytes on both hosts) and every
trace describes one struct again. `test_llp64_widths.jl` owns the width
question and is 68/68 precisely because it asserts the invariant instead.

**`test_debug_inspection` 47/1 → 66/66, and 24 assertions that were never
reached now run.** Three defects stacked:

- The testset shelled to `` `timeout -s KILL 170 julia …` ``. On Windows that
  name resolves to System32's `timeout.exe`, which PAUSES rather than running a
  command (`ERROR: Invalid value for timeout (/T) specified`), so the child
  never ran and everything behind `if ok` was skipped. The kill is done from
  Julia now — `kill(proc, SIGKILL)` is TerminateProcess on Windows, so the
  "cannot be ignored" property the wrapper was chosen for still holds.
- With the child running, `Debug.disassemble` failed: it hardcoded `objdump`
  and passes `--disassemble=<symbol>`, GNU spelling that llvm-objdump rejects
  outright — and **in a CLANG64 shell the bare name IS llvm-objdump**, the trap
  `_dwarf_dumper` already exists for, at a site nobody had converted. New
  `Compiler._gnu_objdump()` screens with `_is_gnu_binutils` and knows MSYS2's
  GCC-flavoured trees; `Debug` resolves through it (memoised) rather than
  keeping a second answer. Kept separate from `_dwarf_dumper` on purpose: that
  one may legitimately return `readelf`, which cannot disassemble.
- Then `DW_AT_comp_dir`: llvm-dwarfdump prints it as a C string LITERAL, so on
  Windows every separator arrives doubled and a native-spelling `occursin`
  found nothing. Unescaped before matching, identity off Windows.

Guarded in `test_windows_port.jl`: `_gnu_objdump` must return an objdump that
PASSES `_is_gnu_binutils`, and `Debug._objdump()` must be the same answer.

**Still red on Windows, and NOT from this work — each confirmed identical at
`ddd2d7f` (the commit before the pull), fixtures and all:**

- `test_c_inprocess` **9/1** — and, unlike the rest of this entry, **NOT a
  Windows property**. The `[link] fallback = true` escape hatch runs the
  EXTERNAL optimizer, and system LLVM 22.1.8 writes debug RECORDS into textual
  IR (`#dbg_declare(ptr %2, !15, …)` — reproduced directly with `opt -O2 -S`);
  the `Clang_unified_jll` 18.1.7 that links the C bucket cannot parse that
  syntax and answers `expected instruction opcode`. That is version skew across
  the documented two-LLVM split, not an object format, so it should reproduce
  on Linux with the same pair — unverified there. The default in-process path
  is green.
- `test_struct_abi` and `test_debug_inspection` were on this list and are
  **fixed above** — both turned out to be tests stating Linux's answer, not
  library defects.
- `callback_test/test_exceptions.jl` aborts standalone with `0xC00000FF`, and
  `devtests.jl` still dies at `libunwind: pc not in table` after §4 with zero
  test failures. Same known SEH/COFF unwind-registration class already recorded
  under **Open on Windows**; running each remaining section in its own process
  is the way around it, and all of them were run that way for this entry.

### `capture_config` tells try_compile scratch from library code, and keeps a generated header's include form (2026-09-06)

Two defects in `SysConfigGen.capture_config`, both surfaced harvesting
SUNDIALS, both structural — reproduced on a hand-written cmake fixture with
the library out of the picture (`test/test_sysconfiggen.jl`
§"scratch classification + generated header layout", suite 61/61):

- **cmake `try_compile` scratch was captured as generated library source.**
  `check_c_source_compiles` hides its probe under `CMakeFiles/CMakeTmp/`,
  which `_is_cmake_internal` already drops, but a hand-rolled `try_compile`
  with its own bindir lands in plain sight — SUNDIALS' monotonic-timer probe
  leaves `POSIX_TIMER_TEST/ltest.c`, six lines with its own `main()`. Added to
  `[compile] source_files`, as the skill tells authors to do with generated
  `.c`, it plants a `main` symbol in the shared object. `CMakeProbe` now
  splits `generated_sources` from `scratch_sources` on one mechanical test —
  does any target in `compile_commands.json` compile the file — and
  `capture_config` skips the scratch, recording the skip in `SYSCONFIG.md`.
  With no `compile_commands.json` there is no evidence, so nothing is
  classified rather than guessed.

- **Captured paths were flattened to basenames, breaking any library that
  includes its config header under a subdirectory.** SUNDIALS generates
  `include/sundials/sundials_config.h` and includes it as
  `<sundials/sundials_config.h>` at 25 sites, so a flat `config/` with
  `-Iconfig` resolved nothing. Files are now laid out under the deepest
  build-tree `-I` root containing them, so the package reproduces the include
  form upstream compiles with. `flatten::Bool` is replaced by
  `layout::Symbol` (`:auto` default, `:flat`, `:build_tree`), and two files
  landing on one destination is now a hard error instead of a `@warn` plus a
  silent overwrite.

`_rel_source` shares the layout derivation, so `[compile] source_files` names
generated TUs at the path the capture actually wrote them to. Regression: the
pcre2 harvest restages **byte-identical** (its build tree generates everything
at the root, where `:auto` reduces exactly to basenames) and `packages/pcre2`
`test.jl` is **77/77 from clean**.

### STL default ctors survive `-O2`; `Class::method` split is paren-aware (2026-09-06)

Wrapping a templates-only package at `-O2` (no user TU that named `T t;`)
left `create_std_map_*` memset-zeroing a live `std::map`. Two defects,
both in `Compiler.jl`, both gated by `test/test_stl_extract.jl`:

- The generated force TU took `T&` and never default-constructed.
  `template class T;` does not emit the header-inline default ctor as a
  standalone symbol, and `noinline` on the force function is not enough —
  clang still inlines `vector()` *into* that caller at `-O2`. The force
  body now does `T c;`, and that generated TU alone compiles `-fno-inline`.
- `extract_stl_method_symbols` split demangled `Class::method(args)` on
  the last `::` at angle-bracket depth 0, so `std::allocator` in constructor
  arguments stole the split. The scan is paren-aware now. Only empty-paren
  `T()` classifies as `constructor` (the factory calls `T()` with no extra
  args). Iterator `erase` overloads, which the old split happened to drop,
  are skipped so `CppMap.delete!` keeps `erase(K const&)`.

Hub `packages/stl` rebuilt at `-O2` with its odr-use / `-O0` pin removed:
`test_deep.jl` **35/35**.

## v4.0.0 (2026-09-05)

**RepliBuild runs on Windows.** Target is `x86_64-w64-windows-gnu` — mingw under
MSYS2 CLANG64, a native host build, not a cross-compile from Linux and not MSVC.
All three tiers are live: the C bucket compiles and links, the JLCS dialect
builds and loads as `libJLCS.dll`, and MLIR AOT thunks work with C++ exceptions
crossing them intact.

Major for two reasons. The supported-platform set changed — the load-time gate
now admits two kernels instead of one, and `check_environment` answers for both.
And one generated-wrapper API changed shape: a C bitflag enum is emitted as an
integer alias rather than a closed `@enum`, so regenerating a wrapper changes how
its mask-shaped enums construct and print — 59 of the 544 `@enum`s across the
shipped Hub wrappers, concentrated in imgui.

Linux behaviour is unchanged. Every platform fix is either conditional on the
host or a correctness fix that was latent here — the SysV path is bit-identical,
and `runtests.jl` is green on the Linux reference host.

### The port found more than the punch list predicted

`WINDOWS_PORT.md` listed six blockers before the work started. Two of the six
were wrong, and most of the actual work was in things it did not name at all.
That document now records the outcome rather than the plan; the sections below
are the summary.

Wrong prediction #1: **there was no MLIR version skew.** The punch list expected
MSYS2 to ship MLIR 21.1.8 against the reference host's 22.1.8 and called that
"the first compile error in `src/mlir/build.sh`". MSYS2 CLANG64 ships 22.1.8.
The dialect compiled with two benign warnings and nothing else.

Wrong prediction #2: **the DWARF parser did not need replacing**, and routing PE
through `llvm-dwarfdump` — the prescription — would have been the harder path.
See below.

### DWARF on PE: swap the tool, keep the parser (2026-09-05)

`Compiler.parse_dwarf_dump` reads GNU readelf output and nothing else, and
readelf is an ELF-only reader. The obvious fix was to route PE through
`DWARFParser.jl`, which speaks llvm-dwarfdump — the portable dialect.

That was backwards. GNU `objdump` is BFD-based, reads `pei-x86-64`, and shares
binutils' `dwarf.c` printer with readelf: `objdump --dwarf=X` and
`readelf --debug-dump=X` are the same code emitting the same text. Verified
against a real PE DLL — **193/193 identical DIE lines** and an identical
`rawline` table. So the container was the blocker, not the debug info, and the
readelf-dialect parser is untouched. llvm-dwarfdump is a genuinely different
dialect; taking it would have required the parser rewrite this avoids.

`_dwarf_dumper()` picks readelf on Linux and objdump on Windows, and **requires
the candidate to identify as GNU binutils**. That is load-bearing rather than
defensive: in an MSYS2 CLANG64 shell, `objdump` on `PATH` *is* `llvm-objdump`,
whose output has no DIE level and no abbrev number. Accepting it would not fail
loudly — it would parse zero functions and ship a wrapper of inferred
signatures, which is the exact silent-guess failure the llvm-dwarfdump fallback
was deleted for. Identity is the string `GNU Binutils`, not a `GNU` substring:
llvm-objdump's own `--version` says "compatible with GNU objdump".

`ingest()` no longer refuses a `.dll` for its container either. Its DWARF
presence check ran `readelf -S` and reported "No DWARF debug info found —
rebuild upstream with `-g`", which on a mingw DLL is actively wrong: the DWARF
is there and readable, and rebuilding fixes nothing. The three outcomes —
binutils missing, container unreadable, ELF without `.debug_info` — are now
three separate errors.

### PE exports are the API (2026-09-05)

One root fact behind four defects: **mingw links its C runtime, startup code and
unwinder statically into every DLL**. So `nm -g --defined-only` reports
`snprintf`, `memcpy`, `atexit`, `fprintf` and `abort` exactly like the library's
own functions. On ELF that code lives in a shared libc and is only *referenced*,
so nm's answer and the library's API have always been the same list and nothing
ever had to tell them apart.

RepliBuild generated a wrapper for `snprintf` as an exported function of the
fixture library. All three symbol sites now read the **PE export directory**
(`objdump -p`), which is the strongest available authority: `GetProcAddress`
consults only that directory, so a symbol outside it cannot be reached through
the library even in principle.

Measured: c_test **115 nm symbols / 28 exports**, mi_test 133/43, vi_test
142/56, stl_test 691/513 — and zero CRT symbols in any export table.

The punch list named two `nm -D` sites and both were broken (`nm -D` on a PE is
not an empty answer but a hard error, *"File format has no dynamic symbol
table"*). The site that actually broke builds was a third one it did not list,
`extract_symbols_from_binary`. `nm` is kept where its `T`/`W`/`D` column is
needed — the export directory does not say whether a name is a function or a
global — and screened against the export set.

### ORC deadlocks on an unresolved symbol; it does not raise (2026-09-05)

The monolithic LTO path embeds the whole post-LTO module and `Base.llvmcall`s
it, so every symbol that module declares must resolve in the consumer's process
at first call. c_test's `mathkit.c` calls `snprintf` and `sqrt`; neither is
exported by anything in a Windows process. ORC printed
`JIT session error: Symbols not found: [ snprintf ]` and then **hung**.

That path had no pre-flight at all, though `_tier1_preflight!` has done exactly
this for per-function slices all along. `_lto_unresolved_symbols` now asks
before the wrapper is written and demotes the whole path to `ccall`, which is
always correct — only the zero-cost path is lost.

`_symbol_resolves_via` is what made the pre-flight reachable: it called
`ccall(:dlsym, …)`, and there is no `dlsym` symbol in a Windows process, so the
raw ccall raised "could not load symbol" instead of answering. `Libdl` is the
portable spelling, and the `RTLD_DEFAULT` arm walks the loaded-module list since
Windows has no null-handle lookup.

### libc++ is not libstdc++, three separate ways (2026-09-05)

CLANG64 ships libc++, and the STL extraction path assumed libstdc++ in three
places.

**ABI tags.** Nearly every inline member is `_LIBCPP_HIDE_FROM_ABI`, which
mangles a tag in *after* the name — `size[abi:nqe220108]() const`. Every test in
`_classify_stl_method` is a `startswith(sig, "size(")`, so every tagged member
was dropped: `std::vector<int>` came out of a real build with **one** method,
the destructor, which survived only because its test is on the leading `~`.

**A bare `startswith` on `basic_string`.** libc++'s nested helpers normalised to
the string itself, and dedup keeps the first match per method name — so
`~__annotation_guard()` was recorded as the string's destructor and the real
`~basic_string()` never got in. The symptom was an `EXCEPTION_ACCESS_VIOLATION`
inside `__is_long`. Now `$`-anchored, like the vector and map branches always
were.

**Explicit instantiation emits nothing.** `_LIBCPP_HIDE_FROM_ABI` also expands
to `exclude_from_explicit_instantiation`, so `template class std::map<int,int>;`
puts none of those members in the binary — they exist only where some TU
odr-uses them. There is no macro to switch it off; `__config` gates the
attribute on `__has_attribute`. The generated instantiation TU now carries a
never-called function per container whose only job is to name each member.
Every touch is guarded by `if constexpr` on whether the expression is valid at
all, so **one generic body covers vector, string, map, set, deque and list** —
`std::list` has no `operator[]`, `std::vector` no `key_type`, `std::map` no
`push_back`, and each drops out. The TU is syntax-checked before it is trusted
and falls back to the bare instantiations, so nothing that builds today can
regress.

stl_test went from 3/4 with access violations to **28/28**; extraction from 12
methods to 51.

### The C bucket had no libc (2026-09-05)

`.c` goes through `Clang_unified_jll`'s clang so its IR is version-locked to
Julia's resident libLLVM. That JLL already targets `x86_64-w64-windows-gnu` —
the triple was never the problem — but it is a bare compiler artifact with no
headers and no CRT, and its `InstalledDir` is a Julia artifact directory with
nothing to fall back to. Every C file died on its first system `#include`.

`_c_bucket_sysroot()` finds the MSYS2 CLANG64 prefix — `REPLIBUILD_C_SYSROOT`,
then the on-`PATH` clang's own prefix, then `MSYS2_ROOT` — accepting a candidate
only if it really holds `include/math.h`, since an MSYS2 install carries empty
`ucrt64/` and `mingw64/` trees that would otherwise be picked. A caller's own
`--sysroot` wins.

Linking needed a second fact: clang's mingw driver defaults to `-rtlib=libgcc`,
and CLANG64 is a compiler-rt/libc++/libunwind environment carrying no libgcc at
all. MSYS2's own clang is configured with `CLANG_DEFAULT_RTLIB=compiler-rt`; the
JLL is not and cannot be, so it is told here — asked of the sysroot rather than
the platform, since UCRT64 and MINGW64 are GCC environments where libgcc is
present and correct.

### MLIR AOT thunks: a load-order problem that read as a missing file (2026-09-05)

**PE binds every symbol at link time.** ELF lets a `.so` carry undefined symbols
and resolve them at `dlopen` through `RTLD_GLOBAL`; a thunks library on PE needs
the full link, naming both the main library and `libJLCS`.

And that link is what stopped AOT. Naming `libJLCS` turns it into a PE *import*,
resolved by the loader — which searches the loading module's directory and
`PATH`. `libJLCS.dll` lives in RepliBuild's own source tree, which is neither.
So every AOT thunks library failed to *open*, with `The specified module could
not be found`: a message naming the module that **was** found and not the
dependency that was not, so it reads as a missing thunks library while the
thunks library is sitting right there next to the wrapper. ELF never showed this
because `-Wl,-rpath` is in the link line — inside the `!Sys.iswindows()` branch,
because PE has no RUNPATH.

**The fix is ordering, not placement.** Vendoring a copy of `libJLCS.dll` beside
the thunks would satisfy the loader and silently break exceptions:
`jlcs_catch_current_exception` writes the message into libJLCS's *own*
`jlcs_exception_buffer`, and `_check_pending_exception` reads it back by
ccall'ing into `MLIRNative.libJLCS`. Two copies in one process is two buffers —
the thunk writes one, Julia reads the other, and every C++ exception crossing a
thunk disappears. `JITManager.open_thunks_library` opens the libJLCS that
`MLIRNative` names, by absolute path, *before* the thunks library, and both
generators route through it. The JIT path holds the same invariant by another
route, registering those symbols out of `MLIRNative.libJLCS` by hand.

Measured on hello_world: `libhello_world_thunks.dll` (16.5 KB) imports exactly
**one** symbol from `libJLCS.dll` — `jlcs_catch_current_exception`. Verified end
to end rather than "the DLL opens": thunks build, `_assert_aot_thunks_present`
passes against the PE export table, `dispatch_tier` reports `tier2` for all
three functions, calls return correct values, and a C++ `std::runtime_error`
thrown across a thunk arrives in Julia as
`CxxException("C++ exception: negative input: -7")` — message intact, which is
only true while one libJLCS holds one buffer.

### mingw unwinds with SEH (2026-09-05)

The personality function is `__gxx_personality_seh0`, not `__gxx_personality_v0`,
and the Windows C++ runtime exports only the former. The name was written down
twice in C++ (`JLCSPasses.cpp`, `JLCSCAPIWrappers.cpp`) and needed a third in
Julia. It is now `MLIRNative.CXX_PERSONALITY`, with `test_cxx_personality.jl`
pinning the two languages together — `test_mlir_templates.jl` had hardcoded the
Linux spelling, so correct Windows output failed the test.

### LLP64: two tiers disagreed about `long`, with nothing comparing them (2026-09-05)

C's `long` is 32 bits on Win64 and 64 on every Unix64 target — the one integer
whose width the word size does not settle. `Wrapper` got this right for free by
emitting Julia's `Clong`; the IRGen producers hardcoded `i64` in two separate
hand-filled tables (`TypeUtils.map_cpp_type`, `ArrayViewGen._AV_ELEM_MLIR`).

A disagreement raises no error anywhere. Tier 3 would say 4 bytes while the
Tier 2 MLIR thunk says 8, the thunk reads a different number of bytes than the
caller wrote, and the value is silently wrong. The width is one fact now,
`C_LONG_MLIR`, at package level for the same reason `INTERNAL_TYPE_BLOCKLIST` is
there: both sides of the tier boundary need it. `C_WCHAR_MLIR` follows for
`wchar_t` (UTF-16 on Windows, UTF-32 elsewhere), and the DWARF size table
follows `sizeof(Clong)`/`sizeof(Cwchar_t)` rather than restating them.

`test_llp64_widths.jl` asserts the **invariant**, not the constant: for every
spelling both tiers know, the two tiers agree on the width. That also catches the
next type added to one table and not the other, on whichever platform CI runs.
Negative-tested by reintroducing the bug — it names both offending types and
their byte widths.

### Windows paths are not string literals (2026-09-05)

`C:\Users` reaches a parser as `\U`. One bug class, three homes: both wrapper
generators baked `LIBRARY_PATH` into generated Julia by hand-quoting, so **every
generated wrapper on Windows failed to parse**; `ingest()` hand-rolled its TOML,
a second and disagreeing derivation of what `save_config` already did correctly;
and 11 test sites interpolated tempdirs into TOML. Now `repr()` and `TOML.print`.

### Smaller platform assumptions, each of which cost a session (2026-09-05)

- `FILE` is `struct _iobuf` under the UCRT, not `struct _IO_FILE`.
  `INTERNAL_TYPE_BLOCKLIST` named only the glibc spellings, so the screen caught
  nothing: a `FILE**` parameter came out as `Ptr{Ptr{_iobuf}}` and `_iobuf` was
  declared and **exported into the wrapper's API surface**. The UCRT locale and
  multibyte internals were added beside the glibc entries they mirror.
- `LLVM_CONFIG` was named in the "toolchain not found" error and read **nowhere**
  — following the advice changed nothing. Now honoured, and probed with `.exe`.
- Toolchain discovery looked for extensionless binaries, so a complete Windows
  install reported zero tools; llvm-config probing missed `.exe` and fell back to
  a hardcoded `"20.1.2jl"` *silently*, so a coherent LLVM 22 toolchain reported
  20 and warned about every tool in it.
- `PATH` was assembled with a Unix `:`, which does not fail loudly on Windows —
  it yields one unparseable entry and the prepended bin dir is simply absent.
- The shim-header collision guard compared with a hardcoded `/`, so the
  containment test never matched and the guard flagged the correctly-vendored
  header — failing the build for the packages it exists to protect.
- Generated `__init__` did `cglobal(:stdout)`, which is a glibc data symbol and
  not a symbol at all under the UCRT (a macro over `__acrt_iob_func`). Being in
  `__init__`, it took the whole module down. Now `@static`-branched and
  best-effort.
- `JSON.parsefile` defaults to `use_mmap=true` and Julia drops the mapping only
  at GC, so `clean()` failed on a tree RepliBuild had just built — and the file
  left behind was `compilation_metadata.json`, not the `.dll` anyone would have
  suspected. Free on POSIX, where a mapped file still unlinks.
- CMake names the dialect by host convention, so the build produced
  `libJLCS.dll` while `build.sh` verified `[ -f libJLCS.so ]` and printed
  "ERROR: not found" **after successfully linking it**. Both sites now follow the
  host; `MLIRNative` uses `Libdl.dlext`.
- `M_PI` is an X/Open extension. glibc exposes it from `<cmath>` anyway; the UCRT
  gates it behind `_USE_MATH_DEFINES`, so two stress-test fixtures failed to
  compile and took devtests' first testset with them.

### C bitflag enums are integer aliases, not closed `@enum`s (2026-09-02)

**This is the breaking change for existing wrappers**, and it needs a regenerate
to appear.

C spells two different things with one keyword. `enum { RED, GREEN, BLUE }` is a
closed set of alternatives and is exactly a Julia `@enum`. `enum { NULLTERM =
1<<0, STABLE = 1<<1, COMPOSE = 1<<3 }` is an **algebra** — callers OR members
together and pass a value that is not itself a member. Every enum took the first
shape, so the second could not be called at all: utf8proc's documented way to
request NFC is `NULLTERM|STABLE|COMPOSE == 11`, and `utf8proc_option_t(11)` threw
`ArgumentError: invalid value for Enum`. Reported from the Hub.

A bitflag enum now emits an integer alias plus named constants:

```julia
const utf8proc_option_t = Cuint
const UTF8PROC_NULLTERM = utf8proc_option_t(1)
```

Chosen over widening the call sites because **nothing else has to change**:
`Ptr{<name>}` resolves through the alias, a `ccall` argument typed `<name>`
resolves to the integer, and the alias and every member still reach `export`.
`|`, `&` and `~` become Julia's own. The cost, accepted: members print as
integers, and two masks over one underlying type are one Julia type.

Detection is the whole risk — a false positive strips a real enumeration of its
type and its named printing, a false negative just leaves the old behaviour — so
four rules are all required: at least three distinct single-bit members, no
contiguous runs, every value spelled only in declared bits, no negatives. The
fourth is bit **density**, and it is the one that earns its place: without it
libstdc++'s `_Ios_Seekdir` — `{0, 1, 2, 65536}`, beg/cur/end plus a sentinel —
passes every other test. A mask allocates consecutive bits; an enumeration that
happens to land on powers of two does not. Flags starting high are fine
(`ImGuiTabBarFlagsPrivate` occupies bits 20–22); gaps disqualify, offsets do not.

Blast radius measured over all **544 `@enum`s in the shipped Hub wrappers**, not
estimated: **59 reclassify, 485 unchanged** — the density rule is what took that
from 64 to 59. Every one of the 59 is a real mask: `ImGuiWindowFlags`,
`ma_sound_flags`, `mz_zip_flags`, `ggml_tensor_flag`, `chartype_t`,
`HUF_flags_e`. imgui carries most of them; existing wrappers keep their closed
`@enum`s until regenerated.

### A Windows-authored test was red on Linux (2026-09-05)

`test_windows_port.jl` asserted that `_is_system_decl_file` recognises MSYS2 and
WinSDK headers — spelled the way a Windows host writes them, `C:\msys64\…` and
`C:/Program Files/…`. `_canon_path` is deliberately the identity off Windows,
because a backslash is a legal character in a POSIX filename and POSIX paths are
case-sensitive, so three of those assertions could only ever pass on Windows.
The file was written on the port host and never run here.

Split into the two facts it was conflating. The **pattern list** is a plain
substring set and is now driven on every host with pre-canonicalised spellings,
so a Linux run still guards the Windows entries. The **canonicalisation** is
asserted as `== Sys.iswindows()`, which pins the host-conditionality as
deliberate instead of skipping it. 54/54 either way.

Same class as the vacuous-green failures this project keeps finding, rotated:
a test that states one host's answer rather than the invariant.

### Verified

**Windows** (`x86_64-w64-windows-gnu`, MSYS2 CLANG64, MLIR 22.1.8, Julia
1.12.7), measured on the port host: `runtests.jl` 31 testsets, exit 0.
`devtests.jl` reports **zero test failures** — Pipeline 12/12, Stress Test 4/4,
MI 43/43, VI 40/40, STL 28/28, c_test 72/72, C Abomination 15/15, Callbacks 3/3,
Ingest 8/8, MLIR Templates 87/87. The dialect builds and loads as
`src/mlir/build/libJLCS.dll` (46 MB).

Read that as "no fixture fails", not "one run printed all of it": the unwind
abort in **Open** below truncates some runs, so the last two figures come from
runs that got past it and from running those files directly.

**Linux** (reference host, current tree): `runtests.jl` **31 testsets, 1127
assertions, exit 0**. The SysV path is unchanged — `kHostAbi` selects SysV on
Linux and both rule sets always compile, so the inactive one cannot rot.

### Open

- **`libunwind: pc not in table`** aborts the `devtests.jl` parent process after
  the callback fixture, in some runs, before the last two sections. Zero test
  failures in every run — every assertion that executes passes — and it does not
  reproduce standalone (callback verify 3/3 over repeated runs) nor when the
  parent's build/wrap/spawn sequence is replayed on its own. It needs prior
  in-parent JIT activity, which points at SEH unwind-table registration for
  ORC-JIT'd frames on COFF rather than at anything in the fixture.
- **`test_abi_nested.jl` still states the SysV expectation** — a 16-byte all-float
  struct in XMM. On Win64 that inverts to sret. Latent: it passes today, and
  `xform_not_blob` is pinned so a Win64 sret blob cannot pass by accident.
- **PE inverts the export model** — `dllexport` is opt-in where ELF exports by
  default — which is a design problem for `__rb_*` static promotion. That is
  Tier 1, which is quarantined and which no shipped package takes, so it is
  deferred rather than solved.
- **macOS stays refused, for a real reason rather than an untested one.** The
  AAPCS64 classifier is unbuilt: `JLCSPasses.cpp` carries SysV and Win64 only and
  `#error`s on non-x86-64, so an arm64 Mach-O host has no struct-passing rules to
  apply. The specification half is provable from Linux today with the same
  clang-as-oracle method used for Win64.

## v3.3.4 (2026-08-30)

Patch, and mostly guards that were not guarding. A build-identity check that
returned on its first line for every package that had one; a docstring on every
generated function that Julia never attached; a virtual method the AOT path
built under a name no wrapper looks up; a `.ll → .so` step reaching for a
different clang than the one that emitted the IR. Also: `using RepliBuild`
stops publishing 221 names, and a `[wrap.varargs]` table now records the
upstream commit that proved it.

### The build-identity check never ran (2026-08-30)

Every generated C wrapper carried `BUILD_ID`, the GNU build ID of the library
it was generated from, and compared it at load. A build ID only exists if the
linker was asked to emit one, and RepliBuild never asks: the C bucket links
through `Clang_unified_jll` (`_clang_for_c_bucket`), which unlike the system
driver emits no note by default. So `BUILD_ID` interpolated empty and
`_check_build_identity` returned on its first line — for every C package built
after that routing landed.

Identity is the **SHA-256 of the library file** now. No linker flag, identical
behaviour for both buckets, and it also catches post-link modification. What it
gives up: a build ID survives `strip` and a file hash does not. The `binary`
stage strips before `wrap` runs, so the hash is taken of the already-stripped
file and the normal flow is unaffected — stripping a library *after* generating
its wrapper will now warn.

**The C++ bucket had no identity check at all**, despite its wrappers carrying
the same snapshot the C ones do — struct offsets, blob byte sizes, enum values,
sliced IR. It runs the same check now, in all three `__init__` variants.

**A second drift direction, because the hash cannot see it.** A file hash
catches a library that moved under a wrapper that was not regenerated. It is
blind to the reverse — the wrapper going stale against RepliBuild's codegen
while the `.so` matches byte for byte — and that is live here: struct layout,
dispatch tiers and ABI handling have all moved under existing wrappers this
year. `BUILD_GENERATOR` holds the generating version and is compared against
`pkgversion(RepliBuild)` at load. Neither check subsumes the other, so both run
separately with separate warnings.

`SHA` is re-exposed as `RepliBuild.SHA`: a wrapper vendored into a consumer
package cannot `using SHA` unless that package declares the dep, and routing
through RepliBuild — which the wrapper already imports — leaves the consumer's
Project.toml untouched.

### Every generated docstring was detached from its function (2026-08-30)

The doc heredocs end in a newline and every splice site emitted
`$doc_comment\nfunction …`, putting a blank line between the docstring and its
definition. Julia's docstring attachment does not survive that: the string is
evaluated as a no-op literal and the function ships undocumented, with no error
anywhere.

Measured across the shipped Hub wrappers by counting docstring closes, **11118
are followed by a blank line then `function`, against 1558 closing flush**. The
1558 are the generator's inline boilerplate — struct `setproperty`, the
`_cstring_wrapper_pair` `_ptr` siblings — which has always closed tight. That
asymmetry inside a single generated file is what makes this findable at all.

Chomped at all four splice sites: C, C++, and both vararg forms. Every existing
wrapper stays undocumented until regenerated.

### `long int`, `signed char` and 20 more spellings on the parameter path (2026-08-29)

DWARF emits the expanded C forms — `long int`, `short int`, `signed char`,
`unsigned`, `long long int` — and `_CPP_TO_JULIA_TYPE_MAP` carried only the
short ones, so those parameters resolved to `Any` while the return path typed
them correctly. 23 spellings were in `_DWARF_TYPE_MAP` and absent here; the 22
that are ordinary integers were added.

**`long double` is the 23rd and stays out, deliberately.** It is x87 80-bit,
SysV class X87, passed on the x87 stack — not in the integer registers an
`NTuple{2,UInt64}` would claim. The return map's answer is a storage size, not
a calling convention. Typing it here would convert a loud `Any` into a silently
mis-passed argument, which is strictly worse. It should stay the one gap until
the classifier grows an X87 path.

Also removed: `"char*" => "Cstring"` and `"const char*" => "Cstring"`, which
were unreachable — `cpp_to_julia_type` peels a trailing `*` before the lookup,
so a pointer never reaches a pointer-spelled key. Inert, but they read as if
this map unified the return and parameter mappings, which it must not: that
split is what `_cstring_wrapper_pair`, the `_ptr` siblings and
`_assert_cstring_policy` all rest on. The place someone would try to "fix" it
now says so.

Blast radius measured: across every Hub package exactly 11 parameters carried a
missing spelling — `long double` 6 and `__int128` 4 (both fmt, which has no
build artifacts), `signed char` 1 (llamacpp).

### The copy-constructor matcher never matched a namespaced class (2026-08-29)

`_collect_class_raii` tested `occursin("$(cls)::$(cls)(", demangled)`. A
constructor demangles as `<fully-qualified class>::<bare name>(` —
`pugi::xml_node::xml_node(…)` — so interpolating the class twice built
`pugi::xml_node::pugi::xml_node(`, which matches no real demangle. Every
namespaced class silently recorded no copy constructor, and the scope-RAII
producer never emitted the caller-owned temporary the Itanium ABI wants for a
by-value parameter of such a class. Non-namespaced fixture classes were
unaffected, which is why mi/vi/stl never caught it. Two copy constructors
gained across the Hub, both pugixml.

**STL container size was hardcoded twice.** `TypesCpp` used the word-boundary
aware `_stl_name_match` (added so `std::string_view` does not match
`std::string`); `TypeUtils` used bare `startswith` and answered 32 for
`std::string_view`. FunctionGen reads the TypeUtils one, so a by-value
`string_view` would have had a 32-byte blob thunk on the thunk side and "not a
container, size 0" on the wrapper side — thunk and wrapper disagreeing about a
buffer, the ImGui receiver-miss shape. Latent; no by-value `string_view` in the
Hub today. Now one table, in TypeUtils, because Wrapper imports IRGen and not
the reverse.

Both found by an audit of the "one fact, two derivations" class
(`docs/updates/2026-08-29-one-fact-two-derivations.md`).

### `using RepliBuild` published 221 names (2026-08-29)

Roughly 195 of them were implementation detail: every DWARF parser entry point,
the whole MLIR context/JIT lifecycle, the IR-gen thunk emitters, BuildBridge's
command runners, the config accessors, the LLVM toolchain helpers.
**`names(RepliBuild)` reports 31 now** — 13 verbs and the 18 submodules. The
verbs are the six pipeline steps
(`build`/`wrap`/`info`/`discover`/`clean`/`ingest`), the registry
(`use`/`register`/`unregister`/`list_registry`/`search`/`scaffold_package`) and
`check_environment`; the submodule names are the deliberate escape hatch every
Hub consumer reaches through.

**Removing an `export` removes no binding.** `RepliBuild.Compiler.compile_to_ir`
and `RepliBuild.parse_vtables` still resolve; only the namespace dump stops.
That matters because `execute`, `capture`, `lookup`, `search`, `info` and
`build` are all plausible names in a consumer's own code — the same
namespace-competition argument the generated wrappers already apply when they
withhold `error` and `stat`.

Measured before cutting: of the 221, only 59 appear as a bare word anywhere
under `test/`, `docs/` or the Hub, and the Hub's share turned out to be
entirely comments and prose (`lookup` in five files is the English word).

### A wrapper-bound virtual took the legacy thunk path on AOT builds (2026-08-29)

A virtual method the wrapper binds must go through the function-thunk pass:
only FunctionGen emits the `_mlir_ciface_<mangled>_thunk` convention that
`invoke`/`invoke_aot_ptr` looks up, and only it emits `jlcs.vcall`, so an
override is honoured instead of getting `p->Class::method()` static semantics.
The legacy vmethod-IR pass emits `thunk_<mangled>`, which no wrapper has looked
up since 2026-07-17.

`needed_symbols` is the routing key for that decision — not merely dead-thunk
elimination. JITManager passes the thunk manifest and gets the right answer;
`build_aot_thunks` passed nothing, so every virtual fell to the legacy pass.
AOT built a symbol the wrapper never asks for and omitted the one it does.

Two changes, because the manifest alone is not sufficient. ThunkBuilder reads
`thunk_manifest.json` and threads it through as JITManager does. And
`needed_symbols === nothing` no longer means "no virtual is wrapper-needed":
AOT runs at **build** and the manifest is written at **wrap**, so a cold build
has none, and the old default reproduced the bug on any fresh package. Absent a
manifest, routing falls back to metadata's function list — the collection
GeneratorCpp iterates when deciding what to emit. Virtuals outside it
(inherited `std::exception::what`, D4 deleting destructors, `std::type_info`
members) still take the legacy path; they are reached through the vtable
internally and never become API.

Verified on clipper2: all seven now define `_mlir_ciface_*_thunk`, zero legacy
`thunk__Z*` remain, wrap succeeds with 157 `invoke_aot_ptr` sites and 0 legacy
ccalls, and `Clipper2Exception::what` comes back as `Union{String,Nothing}` —
the Cstring policy applies, which it did not on the legacy path.

The diagnosis is `docs/updates/2026-08-29-virtual-branch-policy-audit.md`. It
also caught that the obvious fix — pointing the wrapper at `thunk_<mangled>` —
reverts the 2026-07-17 routing decision, drops override-honouring dispatch,
carries the wrong arity and skips the Cstring pair. That approach was
implemented, measured with `test/ab_virtual_dispatch.jl`, and abandoned on the
audit's evidence.

### A wrapper could bind AOT thunks its library does not define (2026-08-29)

The AOT pass (build, from compilation metadata) and the wrapper generator
(wrap, from the dispatch decision) can disagree about which thunks exist, and
nothing checked. A slot the thunks library does not define resolves to `C_NULL`
and raises on whichever call the user makes first, announced only by a
load-time warning — the silent-until-you-touch-it class.

Wrap already knows the exact slot list and the thunks library exists by then,
since AOT runs at build, so it can simply be asked what it defines.
`_aot_thunk_slot_names` derives the referenced set once and `_aot_thunk_symbol`
owns the `_mlir_ciface_<mangled>_thunk` spelling once, so the check and the
emitted `_THUNK_SLOTS` table cannot diverge.

Found clipper2's gap immediately — 7 of 156 — which the entry above fixes.
`test_introspection` 60 → 69, including a fires-on-a-real-library check against
libc rather than trusting the missing-file branch to stand in for it.

### `[wrap.varargs]` is pinned to the commit it was verified against (2026-08-27)

A varargs table is the one part of a `replibuild.toml` a rebuild cannot
re-derive. Sources, flags, headers and excludes all fail loudly when they stop
matching upstream — a missing file, an unresolvable header, a link error.
Variadic signatures do not: they are a human's reading of upstream's API, and
after a version bump they regenerate wrappers describing calls that may no
longer exist, reporting success either way.

```toml
[wrap.varargs]
proven_at = "7579fc9d7ed90240487251dfb69168f8e64e9294"
lua_pushfstring = [["Cstring"], ["Cint"]]
```

Enforced in `wrap_library` against the resolved `[dependencies.*]` commit —
the entry matching `project.name`, else the sole entry carrying one. Prefixes
match, so a short hash works. A mismatch is an error naming both commits and
the affected functions. **A pin with nothing to compare against is also an
error**: it reads as provenance and provides none. A varargs table with no pin
warns. Claimed only when the value is a `String`, so a C function genuinely
named `proven_at` still parses as an overload table.

Enforcement sits in `wrap_library` rather than `load_config` because wrapping
is the only stage that consumes varargs — a bare `build()` has nothing to go
stale — and because the config-surface guard correctly refused to count a field
read only inside its own parser. Seven Hub packages carry varargs tables and
will warn until pinned: curl, lua, box2d, box2d3, zlib, imgui, sqlite.

### The C bucket's final link used a different clang than its IR (2026-08-27)

The C bucket keeps every tool that touches its IR version-matched: JLL clang
emits it, Julia's resident libLLVM links and optimizes it. The final
`.ll → .so` step was not on that path — `create_library` and
`create_executable` shelled straight to system `clang`.

That breaks on any C source containing a weak-symbol NULL check. JLL clang 18
legally emits `icmp eq (ptr @weak_fn, ptr null)` as a constant expression, LLVM
19 removed icmp constexprs, and system clang 22 then rejects IR this pipeline
produced itself:

```
error: icmp constexprs are no longer supported
```

zstd's tracing hooks are the first Hub source to do it. `_clang_for_c_bucket`
is extracted and `create_library`, `create_executable` and
`compile_single_to_ir` all route through it.

Deliberately **not** `LLVMEnvironment.resolve_tool(name, :c)`: that looks for a
parallel system install, and Arch's `llvm18` package ships LLVM tools with no
clang binary at all — so it finds `/usr/lib/llvm18/bin`, misses clang, and
silently returns the bare name, landing back on the system compiler. It remains
correct for `llvm-link` and `opt`, which that package does ship.

Verified by rebuilding Hub zstd with its `-DZSTD_TRACE=0` pin **removed**: 26
`icmp eq (ptr @ZSTD_trace…)` constexprs present in the per-file IR and in the
assembled `zstd_abi.ll`, build succeeds at 4.2 MB with 4 `ZSTD_trace` symbols
in the `.so`. That pin can come out.

### gcc's `DW_OP_lit` spelling lost every virtual-base offset (2026-08-27)

Both DWARF parsers matched only clang's `DW_OP_constu N` when reading the
vbase-offset expression off a `DW_TAG_inheritance` edge. gcc emits the
single-byte `DW_OP_lit<N>` form for N ≤ 31, so every gcc-built library —
libstdc++ among them — failed to parse and silently lost the offset.

The two producers failed *differently*, which is why nothing caught it:
`Compiler.jl` (readelf) never set the key, so `_collect_upcasts!` saw `nothing`
and took its `@debug` branch; `DWARFParser.jl` (llvm-dwarfdump) left the pushed
default 0, and JLCSIRGenerator skips on `!= 0`. Either way the virtual-base
upcast helper was simply not emitted, and the only trace was an `@debug` line
invisible at default log level. No wrong pointers — a missing capability
announcing itself to nobody.

Both regexes accept either spelling now, and the `@debug` fall-through is an
error. A vbase-offset of 0 is structurally impossible — the entry always sits
below the vtable address point, so a parsed value is always negative — so both
`nothing` and 0 mean "unparsed" and stop the build naming the class and base.
An unhandled `DW_OP` form lands there instead of silently degrading.

Found while probing libstdc++'s iostream diamond. Neither path is reachable
from a supported config today (RepliBuild consumes only DWARF it generated with
clang, and `ingest` refuses C++), so the widened regex is defensive; the guard
is the part that earns its place now.

### Configure-time header generation is a build capability: `SysConfigGen` (2026-08-26)

A library whose headers come from feature detection cannot be *built* without
this — the compile has nothing to include — so it belongs in the builder, not
in RepliBuildTooling, which is for looking at what was produced.
`RepliBuildTooling/src/Introspect/CMakeHarvest.jl` moves to
`src/Builder/SysConfigGen.jl` as a proper module.

The lift was clean; the one thing the file took from its old host's namespace
was `execute`, now an explicit `using ..BuildBridge: execute`. That dependency
was invisible until the move and surfaced as an `UndefVarError` the first time
the end-to-end test ran in the new home.

Renamed while moving, because "harvest" reads as generated filler rather than
as what the code does: `harvest_config` → `capture_config`, `propose_toml` →
`toml_fragment`, `HARVEST.md` → `SYSCONFIG.md` (the emitted provenance file).
`cmake_probe`, `main_target` and `uniform` keep their names — those describe
the operation.

Tests moved into `test/test_sysconfiggen.jl`, wired at devtests §18 because the
end-to-end case shells to cmake; 31/31, driving a self-contained generated
CMakeLists, so no network and no vendored library. Tooling stays green at
97/97 with zero remaining references. Hub-side, pcre2's `harvest.jl` uses
`RepliBuild.SysConfigGen` and its checked-in `config/HARVEST.md` became
`config/SYSCONFIG.md` — which matters beyond cosmetics, since
`packages/pcre2/test.jl` asserts that file by name.

### One suite owns each test file, and the version is one number (2026-08-26)

The wiring guard's only rule was "included by *a* suite", which a file sitting
in **both** satisfies. `test_registry.jl` did exactly that: no suite owned it,
it ran twice for anyone running both, and nothing in the tree answered "is this
a CI test or a toolchain test?" — the same ambiguity that lets a toolchain
dependency drift into CI unnoticed. It is runtests-owned now, verified
toolchain-free rather than assumed (run with clang hidden from `PATH` it passes
6/6). `runtests.jl` asserts the two suites are disjoint, with a `SHARED` dict —
empty — for a deliberate exception, so an overlap has to be someone's decision
rather than nobody's accident.

`Project.toml` and `const VERSION` were two independent literals with nothing
reconciling them. **`VERSION` is derived from `Project.toml` now**, with an
`include_dependency` so editing Project.toml invalidates this module's
precompile cache — without it the old number stays baked into the `.ji` and the
derivation would be a fiction.

Not cosmetic: `VERSION` feeds `_generator_fingerprint`, which gates the
registry build cache, so a wrong version serves a stale-codegen wrapper instead
of rebuilding it — and it is stamped into every emitted wrapper as
`BUILD_GENERATOR`. Guarded in `runtests.jl` by three checks: it equals the
TOML, it equals `pkgversion(RepliBuild)` (an independent read through Julia's
own resolution), and the source still contains the derivation rather than a
re-introduced literal.

## v3.3.3 (2026-08-26)

Patch. A Tier-2 call spent most of its time re-answering a question settled at
load; a config key that never did anything now does; a fresh Linux clone is
verified by cloning rather than by reading `.gitignore`; and the Win64 struct ABI
classifier lands with its specification test wired in.

### Tier-2 calls resolved the same symbol on every invocation (2026-08-26)

`invoke_aot(handle, name, …)` went through a `ReentrantLock` and a `Dict` that
re-hashed a ~40-character symbol name **on every call**, to find an address that
cannot change after `__init__` dlopens the thunks `.so`.

Measured on hello_world, 1M calls, best of seven:

| stage | ns/call |
|---|---|
| raw `ccall` → C++ symbol (Tier 3) | 1.1 |
| `ccall` → thunk, fptr pre-resolved | 3.5 |
| `_lookup_aot` alone (lock + Dict) | 37.3 |
| `hello_message()` | 53.6 |

The MLIR thunk costs **2.4 ns over a bare `ccall`**. Symbol resolution was ~70%
of the call.

The laziness was inherited from the JIT path, where it is correct — a thunk's
address does not exist until the JIT compiles it. An AOT thunks library is fully
linked at `dlopen`, and the generator knows every thunk name at emission, so
neither the laziness nor the cache buys anything there. `__init__` now fills one
`Ref{Ptr{Cvoid}}` slot per thunk and each call site reads it through
`invoke_aot_ptr`. A `Ref` rather than a `const Ptr` because a raw pointer cannot
be serialized into a precompile image.

| | before | after |
|---|---|---|
| `hello_message()` | 53.6 ns | **17.8 ns** |
| `hello_message_ptr()` | 37.8 ns | **6.8 ns** |
| first call | 4 allocs / 528 B | **1 alloc / 32 B** |

**That first-call delta was never the String.** The 32-byte `unsafe_string` copy
is present in every call including the second; the extra three allocations were
the symbol cache's `Dict` allocating its backing arrays. The `_ptr` variant shows
it plainly — it allocated 3 on its own first call and 0 thereafter.

`_arg_marshal_plan`, `_invoke_call` and `_check_pending_exception` are shared
verbatim; only symbol resolution moves, which `JITManager`'s own comment already
names as the legitimate divergence between the two paths. Slots are derived from
the **final post-dedup wrapper text**, so a call site cannot read a slot no
`__init__` fills, and a `_FPTR_*` no emission site registered raises at wrap time
rather than becoming an `UndefVarError` on whichever call the user makes first.
Slot names are keyed on the **mangled symbol**, for the reason
`_slice_const_name!` records: `julia_name` is not injective over it, and two
functions sharing one slot would each call whichever thunk resolved last.

A missing thunk now warns **at load, naming every one at once**, and raises at
the call pointing back at that warning — rather than raising one at a time.

Verified: llamacpp re-wrapped (2280 call sites → 2271 slots; the nine-slot gap is
exactly its nine Tier-2 `char*` returns, whose `f`/`f_ptr` pairs share a slot),
`test_deep` 33/33 against a real 274 MB model and the native C oracle; box2d
15/15, tinyxml2 11/11, pugixml 13/13, imgui 202/202. A consumer-precompile probe
confirms `Ref` identity survives the pkgimage — the one way this design could
have failed silently.

### Generated MLIR did not travel with the AOT wrapper (2026-08-26)

`ThunkBuilder` called `parse_module` without `debug_base`, so every AOT package's
`.mlir` fell through to `tempdir()` instead of `<pkg>/.debug/mlir`. The JIT path
has passed it since the debugging work landed. AOT thunks are the ones that
actually ship beside the library, so gdb needs the co-location more there, and
`/tmp` clears on reboot. `DW_AT_comp_dir` now points into the package.

### `[ingest] extra_link_libs` did nothing, and the test could not tell (2026-08-26)

The key was parsed, documented as *"additional -l libs at load time"*, serialized
back out, and **read by nothing**. `test_ingest.jl` "covered" it by asserting the
value round-tripped through the parser — which is true whether or not the feature
exists. Same class as *a wrong harvested config does not fail the build*.

Now emitted as an `__init__` prologue in both generators, spliced **ahead of every
`dlopen`** — opened afterwards they resolve nothing.

New `test_config_surface.jl` (in CI, no toolchain) refuses the whole class: every
`RepliBuildConfig` field must be consumed or named in `RESERVED_UNUSED` with a
reason, and `extra_link_libs` is asserted by **executing** what the generator
emits. Nine of 81 fields were inert: `[binary] strip_symbols`, the whole
`[discovery]` section, `[wrap] enabled`/`style`, `[workflow] stages` (reachable
only via `is_stage_enabled`, which has no callers), `[project] uuid`, and
`[paths] source`/`include`/`cache`.

Getting the guard right took four wrong versions, each instructive: bare
field-name matching is unsafe (`enabled` exists on three structs, and the only
`.style` outside `ConfigurationManager` is `tooltip.style` in a JavaScript string
literal in DAGDiff); `save_config` touches every field there is, so counting
CM-internal reads makes the whole surface look live; and export lists wrap across
lines with only the first carrying the keyword, which is how an exported
zero-caller accessor read as consumed. The guard caught its own author on day
one — `getfield(config, :ingest)` is invisible to it.

**Prefer a full soname or path over an `-l` name.** `-l` is a link-time spelling:
on glibc ≥ 2.34 `m`/`pthread`/`dl`/`rt` are merged into libc and
`/usr/lib/libm.so` is a linker script, so `-lm` links while `dlopen("libm.so")`
fails. The wrapper warns and continues, correctly — there is nothing to preload.
The documented example was updated accordingly.

### A fresh Linux clone works, and that is now checked by cloning (2026-08-26)

Audited by `git clone --local` to a tempdir — tracked files only, no build
artifacts — rather than by reading `.gitignore`. `Pkg.instantiate()` resolves,
`runtests.jl` is green with **0 failures across 25 testsets**, `src/mlir/build.sh`
produces a 21.7 MB `libJLCS.so`, `MLIRNative.test_dialect()` passes, and
`check_environment()` reports both tiers live.

Five things that clone found:

- **`build.sh` had no LLVM version gate.** It printed the version and proceeded,
  so a too-old toolchain died inside CMake or TableGen naming a missing header
  rather than the version. Debian/Ubuntu's default `llvm-config` is 14–18, making
  this the common case. Now gates on major ≥ 21 with per-distro install lines,
  plus a **`mlir-tblgen` ↔ `llvm-config` major-version match** — several LLVMs
  side by side is the normal Ubuntu arrangement and `PATH` order can pick one of
  each, where the mismatch otherwise surfaces as unresolved symbols at `dlopen`
  rather than as a build failure — plus a check that `lib/cmake/mlir` exists under
  the LLVM prefix, since MLIR is a separate package on most distros.
- **`build.sh`'s success message named a file that does not exist**
  (`src/MLIRNative.jl`; it lives at `src/IRGen/MLIRNative.jl`) — the first thing a
  contributor runs after a successful build. Its size report also read `Size: 0`,
  `du` on the symlink rather than its target.
- **`check_environment()` called `ccall` "Tier 1".** It is Tier 3. The first
  command in the README taught the tier model backwards.
- **`gen_receiver_corpus.jl` hardcoded `~/Desktop/Projects/RepliBuild-Hub`**, so
  the corpus-regeneration tool was unusable by anyone else. Now the repo's sibling
  by default, `REPLIBUILD_HUB_PATH` to override.
- **`test_symbol_hygiene` went vacuously weaker on a fresh clone — 89 asserts
  there against 97 here, both green.** Its strongest testset read the built
  `mi_test`/`vi_test` `.so` and `continue`d when absent, so the check driving the
  real predicate over real `nm` output — the one guarding the Itanium-thunk
  SIGSEGV class — only ever ran on one machine. **That is the exact failure this
  project already recorded for the Hub sweep.** Symbols are vendored now
  (`test/fixtures/thunk_symbols.json`, regenerated by `test/gen_thunk_symbols.jl`);
  the behavioural assertions run everywhere (fresh clone 100/100, dev box
  102/102 — the two extra are a live-vs-vendored staleness cross-check that
  legitimately needs the artifact), `@test swept == 2` refuses to assert into an
  empty loop, and the generator refuses to write a fixture containing no
  `_ZTh`/`_ZTv` symbols.

Still failing from a fresh clone, deliberately: `test_slicer`,
`test_static_promotion` and `test_tier1_dispatch`, because
`test/slice_test/replibuild.toml` is gitignored and nothing regenerates it. They
are the quarantined Tier-1 three, unwired from `devtests.jl`, so no suite reaches
them.

### Win64 (Microsoft x64) struct ABI classifier (2026-08-24, landed 2026-08-26)

The struct classifier was x86-64 SysV only. It now selects between two
conventions behind `enum class AbiTarget { SysV, Win64 }`, with
`classifyWin64Struct` implementing Microsoft x64 as a separate and much narrower
algorithm rather than a variation on SysV. On Linux `kHostAbi` stays `SysV`, so
this changes no behaviour on the current host, and a non-x86-64 build is an
`#error` rather than a silent misapply of x86-64 rules to AAPCS.

`-DJLCS_FORCE_ABI_WIN64` compiles the Win64 rules into a Linux `libJLCS.so` that
cannot run anything — the JIT would emit Win64 calls into a SysV process — but
can be inspected. It is the only way to exercise the Win64 *lowering*, not just
the decision table, without a Windows host. Build it to a scratch path, never
over the working `libJLCS.so`.

Four pinned divergences from SysV, three of them silent: size is the only
criterion (1/2/4/8 bytes in a register, everything else indirect, **including**
the 9–16 byte band SysV splits across two registers); aggregates never reach XMM
(`{float,float}` is `i64` here, XMM0 under SysV); coercion is `iN` of the
struct's own size, not always `i64`; and indirect arguments take **no** `byval`
attribute.

`test_win64_abi.jl` (devtests §6b, 95/95) is a **specification** test and the
distinction is load-bearing. `test_struct_abi.jl` proves the SysV path against a
real `clang++` callee because a self-JIT'd callee shares the JIT's own convention
and cannot catch a mismatch — and that trick is unavailable here, since a Win64
callee cannot be loaded on Linux. The oracle is clang lowering the same
signatures for `x86_64-w64-windows-gnu`. **It catches an encoded rule that
disagrees with clang; it does not prove the lowering runs correctly on Windows.**
Only a Windows host does that.

### `exit(0)` inside an include ends the suite with a success status (2026-08-26)

Two test files skipped unavailable prerequisites by calling `exit(0)`. Run
standalone that is correct and indistinguishable from a skip. Run as an
`include` from `devtests.jl` it terminates the **entire suite with exit code 0** —
every section after it silently never runs, and the run still looks green. Both
(`test_win64_abi.jl`, `test_multilib_jit.jl`) are skipped testsets now, verified
by hiding the prerequisite and confirming execution continues past the include.

### `devtests.jl` runs to the end again (2026-08-26)

`test_multilib_jit.jl` §"one engine per binary" had been a standing red since
2026-08-20: `length(engines) == 2` evaluating `3 == 2`. Not a product bug — the
file passed 14/14 standalone and an A/B against the pre-session commit was
byte-identical. It asserted an **absolute count of a process global**
(`GLOBAL_JIT.engines`) inside a suite that shares one process, so it was only
valid while nothing before it touched the JIT, and some earlier file started
initializing a third engine.

The subject of that testset is "one engine *per binary*", which is a statement
about the **delta** from loading two libraries. It snapshots the engine set on
entry and asserts the delta, so it is now independent of every prior file — the
same fix, for the same reason, as `test_slicer`'s coherence testset. It also
`@info`s any pre-existing engines, so the next time suite order changes the
identity of the extra binary is reported rather than mysterious.

Because `devtests.jl` aborts the file at the first failing top-level testset,
everything after §13 had been unrun in-suite — and fixing it immediately surfaced
what had been hiding.

`test_debug_inspection.jl` §"MLIR sources and thunk enumeration" asserted that
`_ZThn16_N7DiamondD0Ev_thunk` and `_ZTv0_n32_NK7Diamond3tagEv_thunk` appear in
the generated thunk list. They have been **deliberately absent since 2026-08-13**:
Itanium adjustor thunks are vtable-slot entry points, never API functions, and
`_is_itanium_thunk` removes them at the source. The test was written before that
filter and never ran again to notice — it fails standalone too, so this was a
stale expectation rather than process-state leakage.

**Inverted rather than deleted**, the same treatment cjson's Tier-1 testset got:
it now asserts no `_ZTh`/`_ZTv`/`_ZTc` thunk is emitted, so a regression that
re-admits them fails loudly. Paired with an `nm` check that `vi_test.so` still
*defines* those symbols — otherwise the guard would pass just as happily against
a fixture that had quietly stopped exercising the class.

## v3.3.2 (2026-08-23)

Patch. Scale defects found by putting v3.3.1's AOT path on llamacpp
(3686 functions, 39 MB), none reachable at tinyxml2's 283 — plus one found by
putting it on hello_world's three.

### An AOT wrapper described itself as something it was not (2026-08-23)

`_dispatch_facts` classifies each emitted function by the tier it dispatches
through, reading the FINAL chunks rather than the generator's intent. It knew
two spellings. There are three:

| | shape | emitted for |
|---|---|---|
| 1 | `JITManager.invoke(…)` | JIT, any function |
| 2 | `JITManager.invoke_aot(THUNKS_HANDLE[], …)` | **AOT, ordinary function** |
| 3 | `ccall((:thunk_<mangled>, THUNKS_LIBRARY_PATH), …)` | AOT, virtual method |

Shape 3 is `GeneratorCpp`'s AOT virtual-dispatch branch and was always
recognised. **Shape 2 arrived with v3.3.1's `invoke_aot` work and the classifier
was never taught it**, so an AOT-dispatched ordinary function matched no branch,
fell past the Tier-3 test as well, and was dropped from `DISPATCH_TIER`
**entirely** rather than filed wrongly.

Omission is the worse failure. On a library with no virtual methods the only
rows left are whatever genuinely `ccall`s — which reads as a **uniform Tier-3
wrapper**, and `_dispatch_tier_chunk` renders a uniform table as a *sentence*:

```julia
# Every function in this module dispatches through Tier 3 (`ccall` straight into the library).
```

hello_world emitted that over four Tier-2 functions. **llamacpp emitted it over
2280 `invoke_aot` call sites.** `DISPATCH_TIER` and `dispatch_tier` vanished from
both, so a consumer asking got `UndefVarError` — loud, at least — while the
wrapper's own header stated a tier it did not use.

**Order in the tier test is load-bearing** and now says so: shape 3 contains
`ccall((:`, so the Tier-2 branch must precede the Tier-3 one. The first draft of
this fix *replaced* the `THUNKS_LIBRARY_PATH` term instead of adding to it,
which would have re-filed every AOT virtual method as a plain ccall — caught by
`test_introspection`'s existing AOT fixture, which is exactly what it was for.

**Guard: `_dispatch_facts` now refuses rather than returning a short table.** A
chunk naming `JITManager.` or `llvmcall` that matches no branch is a classifier
that has fallen behind emission, and it raises naming the functions. Keyed on
the dispatch machinery, not on `ccall`, so an ordinary helper that calls libc
stays unclassified in peace. Negative-checked by removing the `invoke_aot` term:
the guard fires on `aot_plain` before any assertion runs — the class is caught
at generation time, not merely in CI.

Covered by `test_introspection.jl` (46 → 49 asserts, no toolchain): shape 2 as
its own fixture — untested until now, and untested is how it broke — plus the
refusal and a must-not-flag helper.

### Generated wrappers now explain what a thunk is (2026-08-23)

`is_ccall_safe` routes anything not marked `noexcept` to Tier 2, so a C++
wrapper is mostly thunk calls: hello_world 4 of 5, llamacpp 2280 sites. The
first thing a C++ user meets is therefore `invoke_aot` at every call site, with
nothing on hand to say what it is — `docs/src/mlir.md` is the deep treatment and
is reached only after someone has already decided to trust the tool.

The dispatch section now opens with a short note — a thunk is the `extern "C"`
shim you would hand-write, generated and compiled; why `ccall` can't express the
call; AOT vs JIT; that the marshalling is compiled in rather than decided per
call; that gdb steps into it by file and line. Emitted only when the wrapper has
Tier-2 call sites, so a pure-`ccall` wrapper never mentions thunks.

### hello_world runs on AOT thunks (2026-08-23)

`[compile] aot_thunks = true`, as the smallest possible exerciser of the AOT
path — and the one that surfaced the classifier bug, since with no virtual
methods it hits shape 2 exclusively.

| | JIT | AOT |
|---|---|---|
| wrapper load | 3.712s | **0.128s** |
| JIT engines at load | 1 | **0** |

`libproject_thunks.so` is 16.5 KB, built in 2.3s. The 29× is entirely engine
init: the cost was never the thunk count.

### CLAUDE.md is tracked (2026-08-23)

The working-state log ships with the repo now. `runtests.jl`, `test_struct_abi.jl`,
`FunctionGen.jl` and the docs already cited it, so those references had been
dangling for everyone who cloned. Machine-local paths, the home directory in a
gdb transcript, and links into a private note store were scrubbed first.

### One symbol, two vtables, two definitions (2026-08-22)

`generate_jlcs_ir` emits virtual-method declarations and `thunk_<mangled>`
definitions by walking `vtinfo.classes` and, inside that, each class's
`virtual_methods`. **One symbol can be listed in more than one class's vtable**,
so both loops could emit it twice, and MLIR rejects the whole module:
`redefinition of symbol named '_ZN20llm_graph_input_dsv49set_inputEPK12llama_ubatch'`.
No thunks library, and the AOT path unusable on any library big enough to
contain such a symbol.

Both loops had a set sitting next to them that did not guard them. The
declaration loop consulted `fthunk_decls`, which only excludes the *other* pass's
symbols and says nothing about this loop repeating itself. The definition loop
**filled** `generated_symbols` and never read it — that set is consumed by the
function-thunk filter further down, so it stopped that pass duplicating this
one's work while doing nothing about this one duplicating its own.

`needed_symbols` was hiding it. With a thunk manifest most of these symbols land
in `fthunk_decls` and get skipped, so a repeat needs two vtable listings **and**
absence from the manifest. `build_aot_thunks` passes no manifest — it runs at
build time, before `wrap` has written one — so the AOT path met the whole class
at once.

Deduping by name was checked rather than assumed: llamacpp's two colliding pairs
are byte-identical declarations, same arity and same types. A genuine signature
conflict is a different bug and is now reported instead of silently collapsed.

After: 245 declarations and 3659 definitions, zero duplicates, module parses and
lowers, `libllamacpp_thunks.so` builds at 4.3 MB in 52s.

### A wrapper guard could not survive its own scale (2026-08-22)

`_assert_no_shadowed_ccall_types` matched `function … ccall(…)` with a single
regex spanning the whole wrapper, which needs
`(?:(?!^function )[\s\S])*?` to stop at the next definition — a negative
lookahead evaluated at every character of every body. A function containing no
`ccall` makes that scan run to the next `function` and backtrack, and a Tier-2
wrapper is mostly such functions. llamacpp exhausted PCRE outright:

```
ERROR: PCRE.exec error: JIT stack limit reached
```

That refused to write the wrapper at all — with `aot_thunks` on **or** off, so it
blocked llamacpp entirely, not just the AOT path. It now splits on the `^function`
anchor first and matches within each body: linear, and bounded per function.
Refusal and pass-through behaviour verified unchanged on both the shape the guard
exists for and the shapes it must not flag.

### An unmappable by-value return is refused at the call site, not the wrapper (2026-08-22)

`format[abi:cxx11]` returns `std::basic_string` by value. `cf09702` correctly
drops STL types from `struct_definitions`, so nothing can name it and the mapper
answered `Any` — which the generator emitted straight into a foreign call:

```julia
function format_abi_cxx11(fmt::Any)::Any
    return @ccall LIBRARY_PATH.var"_Z6formatB5cxx11PKcz"(fmt::Ptr{UInt8};)::Any
end
```

**This is not a regression.** That line shipped for as long as the function has
existed; `_assert_no_any_ccall_return` is newer and refused to write the wrapper
containing it. The guard was right — `Any` in a foreign return position tells
Julia the callee returned a `jl_value_t*`, so the result is dereferenced as a
Julia object. But refusing the wrapper takes 5,614 working functions down with
the one broken declaration.

Neither escape works. `Any` corrupts on dereference; `Cvoid` leaves a MEMORY-class
aggregate's hidden sret pointer unaccounted for, so the ABI is wrong rather than
merely lossy. The value cannot be discarded any more safely than it can be
returned.

So the function is now emitted as an **FFI Safety Trap** — the pattern the C++
generator already used for unmappable *parameters*, extended to returns. The
module loads, everything else works, and this one raises with an explanation if
called.

The fix lives in `generate_vararg_wrappers`, which is shared by both generators.
That placement is the actual finding: varargs functions `continue` past normal
wrapper generation entirely, so a fix applied at the ordinary return-type
decision never runs for them — and `_Z6format…PKc**z**` is varargs.

### A vendored thunks library loaded the build tree's copy of its own library (2026-08-22)

`build_aot_thunks` linked the companion library with only
`-Wl,-rpath,<build dir>`, an absolute path. The rest of RepliBuild resolves
**sibling-first** — `LIBRARY_PATH` and `THUNKS_LIBRARY_PATH` both prefer a copy
beside the wrapper — precisely so a generated set can be vendored into a
consumer. The thunks library's own `NEEDED libllamacpp.so` did not.

So a vendored copy loaded its sibling `.so` through the wrapper and the **build
tree's** `.so` through the dynamic loader: two copies of a 41 MB library in one
process, each with its own static state, both torn down at exit.

```
double free or corruption (!prev)
signal (6): Aborted
```

Then it **hung**, because Julia's crash handler tries to symbolize the abort —
`jl_print_native_codeloc` → `DWARFContext::create` → `operator new` — and that
deadlocks on the malloc lock the abort came from. The visible symptom was a load
that never returned; the abort scrolled past above it.

Every test had already passed at that point. `test_deep.jl` reported 33/33 and
exited 0 for the *package*, where both paths name the same file, so nothing
caught it until the artifacts were vendored into LlamaChat.

Now `-Wl,-rpath,$ORIGIN` ahead of the build directory. RUNPATH entries are
searched in order, so a sibling wins when one exists — matching the wrapper —
and the absolute path remains for a thunks library used where it was built.

**Read exit codes, not output.** Every earlier run of this piped through `tail`,
which reports the pipeline's status, not the program's. `33/33` and `275/275`
both printed cleanly from processes that then aborted on the way out.

### llamacpp on AOT thunks

With all three fixes, the whole point of the exercise is reachable:

| | JIT | AOT |
|---|---|---|
| wrapper load | 24.83s | **5.38s** |
| `test_deep.jl` | 33/33 in 35.4s | **33/33 in 1.0s** |
| JIT engines at load | 1 | **0** |

The testset collapse is the same saving counted twice — the engine was
initialising lazily on the first Tier-2 call, so the tests were paying for it
too. 2280 dispatch sites, `libllamacpp_thunks.so` at 4.3 MB.

## v3.3.1 (2026-08-22)

Patch. One release-hygiene fix that v3.3.0 needs, and one correctness fix to the
AOT thunk dispatch path.

### `RepliBuild.VERSION` did not move with `Project.toml` (2026-08-22)

**v3.3.0 as registered fails its own test suite.** `runtests.jl` has asserted
`RepliBuild.VERSION == pkgversion(RepliBuild)` since long before this release, and
the v3.3.0 bump edited `Project.toml` and left the constant at `v"3.2.0"` — so the
package reports one version to Pkg and another to anything reading
`RepliBuild.VERSION`, and the first testset goes red. Caught by that assertion,
which is what it is for. Both are `3.3.1` now.

### AOT thunk dispatch shares the JIT's marshalling and return convention (2026-08-22)

`config.compile.aot_thunks` compiles Tier-2 thunks at build time into
`lib<name>_thunks.so`, so loading a wrapper is a `dlopen` rather than building and
JITing an MLIR module in every process. It is off in every Hub package, and this
is why: the emitted dispatch was broken in two independent ways, the first
crashing early enough to hide the second.

The thunk is the same object either way — the generated MLIR for
`XMLDocument::Parse` is byte-for-byte identical between the two paths, which is
what localised this to the Julia side. Only the way its address is found should
have differed. Instead the AOT branch carried private copies of two decisions the
JIT path already made through `JITManager`, and both copies had fallen behind:

- **Marshalling.** It open-coded a `cconvert`/`unsafe_convert` pair per parameter.
  `_arg_marshal_plan` had since learned `AbstractString` and boxed `Ref`; the copy
  had not, so any string argument raised
  `unsafe_convert(Ptr{UInt8}, ::Cstring)` on a call the JIT wrapper accepted.
- **Return convention.** Scalar-vs-sret was chosen by testing the return type's
  **name** against a hardcoded list of scalar spellings. RepliBuild emits enums as
  real primitive types, so `isprimitivetype(XMLError)` is `true` while the string
  `"XMLError"` matches no entry and never could. An `i32 (void**)` thunk was then
  called as `void (i32*, void**)` — which reads `args_ptr` out of the register
  holding the return buffer. **Segfault inside the thunk, for every
  enum-returning function in every C++ package.**

Both are the same mistake: approximating, in generated text, a question the type
system answers exactly at the call site. Neither was fixable where it appeared —
these wrappers declare their parameters `::Any`, so the argument's real type is
knowable only per call site, which a `@generated` function can see and an emitter
cannot.

`JITManager.invoke_aot(handle, sym, T, args…)` is now `invoke` with exactly one
difference — it resolves the symbol with `dlsym` on the thunks handle instead of
asking the JIT engine — and the generator's AOT branch is a mirror of its JIT
branch. 89 lines of emission became a delegation, and the type-name list is gone.
`register_symbol`-style lookups are cached per (handle, symbol).

Measured on tinyxml2, same package and same verifier on both tiers: **11/11 AOT,
11/11 JIT**, load **5.0s → 1.0s**, and `GLOBAL_JIT.engines` is **0** on the AOT
path — no MLIR module is constructed at load at all.

**Removed:** the LTO/`llvmcall` variant of the AOT packed-args call site went with
the open-coded branch. It required `enable_lto` **and** `aot_thunks`, which no
package sets — and it carried both defects above.

## v3.3.0 (2026-08-22)

Minor, not patch. The theme is **C++ methods that were being called without their
`this`** — three independent defects in the two receiver gates, plus the DWARF
extraction feeding them — and the fixes change emitted signatures across every C++
package. Alongside: `char*` returns stopped escaping raw from Tier 2, all three
producer-less JLCS ops gained producers, Tier 2 accepts a `Base.Ref`, variadic
overloads accept the values callers actually write, and the wrapper writer grew
three more refusals. No exported API was removed since v3.2.0.

**Upgrade note — C++ packages need a REBUILD, not a re-wrap.** The scope a method
belongs to (`class` in `compilation_metadata.json`) is computed by
`extract_compilation_metadata` at **build** time, so re-running `wrap()` replays the
old scopes and reproduces the old signatures. Worse, the project content hash will
skip the rebuild and print `cache: project unchanged` — delete
`.replibuild_cache/project_hash` to force re-extraction while keeping the vendored
clone and the per-file IR cache. C packages are structurally unaffected: a C symbol
has no `::`, so `class` is always empty and none of this reaches them.

### The dialect builds at install time now, or says why not (2026-08-22)

`libJLCS.so` is not shipped and cannot be — it links the system MLIR and LLVM,
so a prebuilt copy is wrong on any machine whose LLVM differs. The consequence
used to land at the worst moment: `Pkg.add` succeeded, `using RepliBuild`
succeeded, and the first call that reached Tier 2 raised "JLCS dialect library
not found — build it first" naming a path inside a read-only depot.

A new `deps/build.jl` runs `src/mlir/build.sh` at install time when the machine
can, and otherwise explains what is missing. **It never throws.** A failing
`deps/build.jl` fails `Pkg.add` outright, and that would be the wrong trade:
RepliBuild without the dialect is still the whole product for C libraries, since
Tier 3 is plain `ccall`. Only Tier 2 — C++ member functions and by-value
aggregates — needs MLIR. A machine with no system MLIR should get a working
install and a clear account of what it does not have.

It also checks the existing library by **dlopening it**, not by `isfile`. That
is the case a rolling distro produces: `libJLCS.so` links
`libMLIR.so.<version>`, so an LLVM upgrade leaves a file that is present,
plausible, and unloadable. Asking the loader is what distinguishes "built" from
"built against an LLVM that is gone", and it triggers a rebuild instead of a
mystery at the first Tier-2 call.

`MLIRNative.check_library`'s error is still there and unchanged. It is a
backstop now rather than the only line of defence.

### The JIT engine explained its failures to nobody (2026-08-22)

Three defects in `JLCSCAPIWrappers.cpp` and its Julia bindings, found by reading
the JIT path rather than by anything failing. Two of them had the same shape: a
parameter accepted and then dropped, so an API promised something it had never
done. No behaviour changes on a healthy load — `initialize_global_jit` still
takes the same time and produces the same engine.

**MLIR's diagnostics were going to stderr and being discarded.** No
`ScopedDiagnosticHandler` was registered anywhere, so every failure — a parse
error, a failed lowering, a refused `ExecutionEngine::create` — reported itself
to the default handler, which prints and returns. Julia then raised `Failed to
parse MLIR module` with the explanation on a stream that, during a wrapper's
`__init__`, frequently is not attached to anything. The worst case was
`moduleTypesAreLLVMCompatible`: it calls `emitError` naming the offending op and
type, which is the entire reason it emits one, and that went to stderr too — a
refusal explained by nothing.

Diagnostics are now captured into a thread-local buffer and appended to the
Julia error. `MLIRNative.take_diagnostics()` reads and clears it. The handler
returns `success()` so MLIR does not also print: one report, delivered to the
caller that can act on it, rather than two with one of them into the void. It is
scoped per fallible call, not registered once at context creation, so a failure
cannot inherit diagnostics from unrelated work.

The locations are the point, not a bonus. A parse is named after the
content-keyed `.mlir` that `jit_source_path` already writes for gdb, so the
`loc("…":LINE:COL)` in the error text names the same file and line the debugger
opens when you break in the resulting thunk:

```
error: loc("/…/jlcs_7697cb4881e7.mlir":418:7): 'func.return' op has 0 operands,
       but enclosing function (@f) returns 1
```

**`attachHostDataLayout` could null-deref, and warn-and-continue was worse.**
`createTargetMachine` may return null and was dereferenced one line later — an
uncatchable SIGSEGV taking the host process with it, which is the exact failure
mode `moduleTypesAreLLVMCompatible` was written to prevent thirty lines below.
The `target` lookup above it was already guarded; this was not.

The bigger defect was the existing failure path. That attribute tells the LLVM
conversion passes how wide a pointer is and where struct fields land; without it
they fall back to a default layout and carry on. A wrapper whose entire job is
matching the host ABI would therefore lower, JIT, run, and return quietly wrong
answers, having printed a warning nobody reads. It now returns `bool` and
`jlcs_create_jit_with_libs` refuses to JIT without a host data layout. A guess
about the ABI is not a degraded mode of a thing that exists to get the ABI right.

**`register_symbol(jit, …)` took an engine and ignored it.** Both it and
`register_symbol_global` called one C entry point that unconditionally did
`DynamicLibrary::AddSymbol`, so the per-engine isolation the signature implies
had never existed. Two wrappers defining the same mangled name — two libraries
vendoring the same C++ class, or one library reached by two paths — shared a
single process-global slot, last registration winning, and the loser's thunks
dispatched into the other library's code.

A non-null engine now registers through `mlirExecutionEngineRegisterSymbol`
(already exported, never called). Null still means the global table, and that is
deliberate rather than residue: ORC resolves a symbol when it materialises the
code referencing it, so anything the engine must see during `create_jit` has to
be registered before an engine exists to hold it — which is precisely the window
`initialize_global_jit` uses for its `dispatch_` and EH helpers. `register_symbol`
now **throws** on a null engine instead of silently falling back, which is what
keeps the old claim from being makeable again.

`initialize_global_jit` still uses the global path, correctly. Moving it means
registering after `create_jit`, and whether ORC materialises anything during
engine creation — with the `dispatch_` symbols not yet present — is not
established. That is a load-order change, not a rename.

### Tier 1 is quarantined: experimental, unwired from the suite (2026-08-19)

Tier 1 — `Base.llvmcall` over per-function bitcode slices — is now explicitly a
**side project inside RepliBuild rather than a supported tier**. It still ships
and still works; nothing about the feature changed. What changed is that the
project stops pretending it is load-bearing.

The honest position, which the code already reflected: `[wrap.tier1] enable`
defaults to `false`, every Hub config pins `[link] enable_lto = false`, and so
**no shipped package takes a Tier-1 path by default**. Meanwhile nearly every
Tier-1 mechanism — the symbol pre-flight, the `@generated` output-mode demotion,
`_slice_const_name!`'s collision registry, the address-significance refusal, the
two portability guards emitted into every wrapper, `DISPATCH_TIER` vs
`dispatch_tier` — exists to make Tier 1 fall back to `ccall` safely. The doctrine
is that llvmcall is a passenger tier and never the driver.

**`devtests.jl` no longer runs its three suites** (`test_static_promotion.jl`,
`test_slicer.jl`, `test_tier1_dispatch.jl`). Each rebuilds `test/slice_test/`,
which is real compute for a path nothing takes.

They are **not orphaned**, and the distinction matters: `runtests.jl`'s "Every
test file is wired into a suite" testset — which exists because
`test_tier1_dispatch.jl` once shipped wired into neither suite and went unnoticed
until an audit — now carries an explicit `experimental` list naming all three,
plus two new assertions so the list cannot rot. One fails if a quarantined file
is deleted or renamed (a stale entry hides nothing while claiming to); the other
fails if a quarantined file is *also* wired (the quarantine leaked, and devtests
is paying for it while the list says otherwise). A **new** Tier-1 test file still
fails the guard until someone consciously adds it. Negative-checked: a bogus
exemption plus a re-added `include` fails exactly those two of the four asserts.

Run them by hand when working on Tier 1:

```bash
julia --project=. test/test_slicer.jl
```

Docs updated to match — `guide.md` had been calling `[wrap.tier1]` "the supported
path", which is exactly backwards; it now carries an experimental warning, as do
`config.md` and `index.md`. Improvements by PR are welcome, which is the point of
keeping it in the tree rather than deleting it.

Side effect worth noting: those three files were the only consumers of
`test/slice_test/replibuild.toml`, which is gitignored and regenerated by nothing
(`slice_test` is absent from `INTEGRATION_TESTS`). Unwiring them means the main
suite no longer depends on an untracked, machine-local config.

### `test_cache_invalidation.jl` was watching a file that never existed (2026-08-19)

The second of the two standing `devtests.jl` reds, and like the first it was the
test's fault. It failed **standalone** too, at 3/6.

It watched `build/m.ll` and compared mtimes across builds to prove that a
`[compile] flags` change invalidates the per-file IR cache. That path has not
existed since the cache was keyed: per-file IR lands at `build/m.c-<8hex>.ll`.
`mtime` on a missing file returns `0.0`, so `m3 > m2` was comparing `0.0 > 0.0`.

**Two hashes, answering different questions** — the thing to know before touching
this. The hash in the *filename* identifies the SOURCE and is stable across
compile-config changes; the compile fingerprint lives in the `.key` sidecar beside
it, and that is what gates the cache. Measured across the four builds, it moves
exactly as designed: `aebbc4e5` → `c101f5b1` when `-fvisibility=hidden` is added →
`aebbc4e5` when it is reverted. The testset asserts the sidecar now, including
that reversion restores the *original* fingerprint — a stronger statement than "it
recompiled", since an invalidation scheme that merely churned (a timestamp, a
counter) would satisfy the change case and fail the revert.

Its other assertion, `nsyms(so) == 1`, had become **unsatisfiable**. It counted
exported symbols to show `-fvisibility=hidden` took effect, but `internal_helper`
is external-linkage-and-hidden under that flag — the LUAI_FUNC shape — so static
promotion (2026-07-22, added after this test was written) correctly re-exports it
as `__rb_cachetest_internal_helper` with default visibility. Two symbols go in,
two come out, and only their *names* record that anything happened. Asserted by
name now, with the promoted name pinned explicitly so the next reader does not
have to re-derive why the count cannot move. 11/11.

**Also: `_assert_no_any_ccall_return` shipped guarded but ungated.** Its sibling
got a full testset in the same commit; this one had none, which is precisely the
shape that let `test_tier1_dispatch.jl` sit unwired and unrun. Now covered in
`test_wrapper_type_bindings.jl` — both call forms refused, and four must-not-flag
shapes that keep it narrow enough to be reachable: `::Any` in a Julia signature
(which the C generator emits for every unmodellable parameter), `Any` in a ccall
*argument* tuple, a `::Any`-annotated function with no foreign call in it, and a
well-typed `@ccall`. Plus the reachability check against the write path. CI 907.

### `test_slicer.jl` was red for two reasons, neither of them slicing (2026-08-19)

Both were the test's fault, and both made `devtests.jl` misreport — it aborts at
the first failing top-level testset, so this one file was hiding the ten after it.

**State leakage between suite files.** The coherence testset opened with
`t1_get_count() == 0`, commented "fresh process state", which is false in-suite:
`test_static_promotion.jl` (§7b) runs first over the same fixture in the same
process, and its single-copy proof *deliberately* writes absolute values —
`unsafe_store!(counter_ptr, 100)` then `st_bump(3)` leaves the counter at 103, and
`st_set_op(2)` leaves the op slot at `op_square`. Exactly 7 failures in-suite
against 154/154 standalone, reading as a Tier-1 regression when nothing was wrong
with the slices.

The subject of that testset is **coherence** — that a Tier-1 slice and a Tier-3
ccall address one datum — which is a statement about deltas, never about the
starting value. It asserts deltas now, which makes it independent of *every* prior
file rather than of one particular prior file. §7b's writes are not cleanup it
forgot; absolute stores are its proof mechanism, so the invariant belonged here.
The new opening assertion is strictly stronger than the `== 0` it replaces: that
one checked Tier 1 against a constant, this one checks both tiers against each
other before a single delta is taken.

**A core-engine test depended on another repo's build.** "Slicer: lua at scale"
read the RepliBuild-Hub lua build by absolute path, so it tracked whichever library
version happened to be built there. lua 5.5.1 turned `luaL_openlibs` into
`#define luaL_openlibs(L) luaL_openselectedlibs(L, ~0, 0)`; RepliBuild correctly
emitted `replibuild_shim_luaL_openlibs`, the plain symbol stopped existing, and the
slice was refused "function not found in module". Hub rebuilds are the integration
test — this file tests the mechanic.

Replaced by a self-contained fixture, `test/slice_test/src/slice_scale.c`: 64
leaves, 8 mids, one `st_sc_hub` whose transitive closure is the entire TU. It keeps
what lua covered (breadth, declarations-only under heavy fan-out, live `llvmcall`
against the same `.so` Tier 3 calls) and states it more sharply, because the
numbers are now knowable:

- The declarations-only property is **quantified** rather than gestured at — the
  hub's slice must be under 1/20th of the module it reaches all of, and under 60 KB.
- **The fan-out is asserted to be real.** `[link] optimization_level` is `"2"`, so
  without `noinline` the leaves fold into the mids and the mids into the hub, and a
  slice of an inlined-flat hub would satisfy "exactly one `define`" while testing
  nothing. Negative-checked: dropping `noinline` fails exactly the 9 fan-out
  assertions and nothing else.
- An **oracle independent of the other tier**. Tier-1/Tier-3 agreement proves
  coherence, not correctness — both tiers can be wrong together, which is how the
  eightbyte-coercion bugs survived. The fixture's closed form
  (`hub(v) = 192v + 8416`) is asserted alongside the cross-tier comparison.

Slicer 154/154 and scale 169/169, standalone and in §7b→§7c order.

### Two more ways a wrapper could kill its own module at include (2026-08-16)

`ccall` resolves its argument tuple and return type **eagerly, at method
definition**, so one bad type annotation takes the whole module down at `include` —
the class `_assert_wrapper_loadable` was built for in v3.2.0, when the name resolved
to nothing. libcurl found two more routes into it, plus a third shape that resolves
fine and crashes later.

- **A parameter can shadow a type its own ccall names.** `struct bufq *bufq` is
  ordinary C — the parameter and its struct share a name — and it emitted
  `function f(bufq::Any, …)` over `ccall(…, (Ptr{bufq}, …), bufq, …)`, where
  `Ptr{bufq}` resolves to the **local**. Julia refuses the method with "could not
  evaluate ccall argument type (it might depend on a local variable)". 26 functions
  over 5 type names (`dynhds`, `cshutdn`, `bufq`, `cpool`, `ssl_peer`), and **all
  1004 of libcurl's functions dead on it**. `_undefined_ccall_types` could not see
  it: `bufq` *is* declared by the module — it is merely unreachable from inside that
  one function. Fixed at the emission site by renaming the parameter, never the type
  (the tuple still has to reach it), and guarded by
  `_assert_no_shadowed_ccall_types`.
- **The `@ccall` form was never scanned.** `_undefined_ccall_types` matched only the
  classic `ccall((:sym, LIB), R, (T, …), …)` shape, and `@ccall` is what
  `generate_vararg_wrappers` emits — so **every variadic function was invisible to
  the guard**. libcurl's `curl_mfprintf(FILE *fd, …)` wrote `fd::Ptr{_IO_FILE}` out,
  Julia refused it at include, and the guard reported nothing wrong. Both forms are
  scanned now. The emission bug behind it is the same shape as the Cstring-policy
  one below: the variadic branch `continue`s past the emission loop, and
  `_resolve_forward_ptr` — the 2026-08-02 fix for exactly this class — lives inside
  the loop. Fixed parameters go through it before the varargs path sees them.
- **`Any` is not an emittable foreign return type; it is a crash.** In a foreign
  call `Any` declares that the callee returns a `jl_value_t*`, so whatever integer
  came back is dereferenced as a Julia object — SIGSEGV inside dispatch, on a later
  call, with a stack naming neither the wrapper nor the library. `Any` reaches a
  return position when the type mapper could not name the type; the C emission loop
  branches on that (it is the struct-return signal) and the variadic path did not,
  so it spliced the word straight into the `@ccall`. **libcurl shipped 18 — every
  `curl_easy_setopt`, `curl_multi_setopt`, `curl_share_setopt` and
  `curl_easy_getinfo` overload, i.e. the entire configuration API.** The variadic
  path now prefers the name sitting in the metadata's `c_type` when the module
  emitted it (`curl_easy_setopt` → `CURLcode`, which its non-variadic siblings
  already return), and falls back to `Cvoid` — discarding a value is recoverable,
  corrupting one is not. Guarded by `_assert_no_any_ccall_return`.

Both new guards run on the emitted **text**, from `_assert_wrapper_loadable`,
beside their sibling and for the same reason: the bug is the generator's
bookkeeping disagreeing with what it actually wrote. The shadowing guard is gated in
`test_wrapper_type_bindings.jl` — including the depth-aware parameter split, so a
`Union{AbstractString,Cstring}` annotation is not read as two parameters — and was
reproduced with no library in play, which is what makes it the generator's bug and
not curl's.

### Variadic overloads accept the values callers actually write (2026-08-16)

`f_Cint(fmt, 42)` did not work. Each variadic slot was annotated with its
**declared** type, so `va_1::Cint` rejected the `Int64` literal every caller writes
before the `ccall` was ever reached. The signature takes a **widened** type now —
`Integer`, `Real`, `Union{AbstractString,Cstring}`, `Any` for pointers — while the
`@ccall` keeps the declared one, where `cconvert`/`unsafe_convert` run and their
results stay rooted for the call. Widening the signature changes nothing about the
ABI, and it cannot introduce an ambiguity by construction: every overload is its own
named function (`f_Cint`, `f_Cdouble`), so no two of these signatures compete.

**The types that cannot legally name a variadic slot are now rejected at wrap
time.** C default argument promotion (C11 6.5.2.2p6–7) converts `float` to `double`
and every integer type of rank below `int` to `int` before the callee sees it, so
there is no ABI in which a caller writes 4 bytes into a slot read with
`va_arg(ap, double)`. Julia does not promote, and neither did this generator:
`va_1::Cfloat` wrote exactly `Cfloat`, the callee read 8 bytes where 4 were written,
and formatted whatever followed. **Wrong output, no crash** — the worst failure mode
a `printf` wrapper has, and one nothing downstream can catch, since the wrapper
loads and the `ccall` is well-formed. `Cfloat`/`Float32`/`Float16`,
`Cchar`/`Cuchar`, `Cshort`/`Cushort`, `Bool` and the sub-`int` sized integers now
error at wrap time, naming the type to use instead.

**Duplicate-method drops name what they dropped.** `_dedup_method_chunks` reported a
count, which cannot distinguish a D1/D2 destructor pair — where dropping one is
exactly right — from an `::Any`-collapsed overload pair, where a **distinct C++
entry point silently became unreachable** (imgui's `TreeNode(const char*, const
char*, …)` losing to the `void const*` form: same `(Any, Any)` signature, different
function). It now names the signature, the symbol dropped and the symbol that
shadowed it, reading the mangled name back off each chunk's own docstring rather
than threading it through. The same symbol on both sides means one C++ entry point
emitted two chunks, and prints without a shadower.

Fixed while here: `_method_sig_keys` split its parameter list on every comma, so a
type containing one — `Union{AbstractString,Cstring}`, `NTuple{8,UInt8}` — became
two arguments and silently changed the dedup key. It is depth-aware now.

### `class` is the demangler's prefix, not a scope — three ways to lose `this` (2026-08-13)

`class` in `compilation_metadata.json` is everything before the last `::` in the
demangled text preceding the first top-level `(`. That is a scope only when the
string is `Scope::name(args)`. Three cases where it is not, all found in one
session, all ending in a method wrapper called without its receiver — and **both**
receiver gates trusted it.

- **Itanium adjustor thunks** (`_ZTh`/`_ZTv`/`_ZTc`) demangle to `non-virtual thunk
  to Derived::~Derived()`, so the scope came out as the *phrase* `non-virtual thunk
  to Derived`. No aggregate is named that, so neither gate synthesized `this` and
  the wrapper exported a documented **zero-argument** function calling a method that
  needs `this` in rdi. Not latent: `ViTest.virtual_thunk_to_Diamond_tag()` cored the
  process — the virtual form dereferences the garbage `this` twice
  (`mov (%rdi),%rax; mov -0x20(%rax),%rax`) to read the vcall offset out of the vptr
  before it ever reaches the callee. Filtered at the source in
  `extract_symbols_from_binary`, beside the `__rb_*` exclusion, so it clears
  metadata, wrapper, manifest and `.mlir` in one place — **a thunk is a vtable-slot
  entry point, never an API function**; an override is reached through the vtable or
  after an explicit upcast, both already exercised by the fixtures. 12 symbols,
  fixtures only, 0 across the Hub.
- **Member function templates.** Itanium mangles a function template's return type
  into the symbol, so `bool gguf_reader::read<int>(…)` gave the scope
  `bool gguf_reader`. `gguf_reader` *is* a real class, so both gates declined and
  **every argument slid one register** — the silent direction. And template
  arguments contain `::`, so the flat split also cut inside them
  (`bool llama_model_loader::get_arr<std::vector<int, std`, with the function name
  coming back as `allocator<int> > >`); the comment on that split claimed "safe – no
  templates here". Class and name now derive from one depth-aware walker (angle
  **and** paren depth, clamped so `operator>`/`operator->` cannot drive it negative).
  The return-type strip bails on any prefix containing `operator` — a conversion
  operator is the only C++ name with a legitimate top-level space — degrading to the
  historical answer rather than to a new wrong one.
- **A constructor or destructor always has a receiver.** `struct_types` is not a
  complete list of a library's classes — a `.cpp`-local polymorphic class gets no
  type DIE — so when DWARF also stopped describing `this`, box2d's seven internal
  contact subclasses and imgui's eight `ImVector_*_destroy_ImVector` emitted
  zero-argument destructors. That is a fact about the debug info; "a dtor has a
  `this`" needs no table. Both gates test it first, and Hub-wide there are now
  **zero** zero-argument method wrappers.

**Validated by corpus diff before landing, not by eye**: old versus new over all
10,618 demangled names in the Hub and fixtures, every distinct change read. The
number that matters is the receiver decision — **62 methods gained `this`, 0 lost
it** (llamacpp 48, pugixml 8, box2d 4, tinyxml2 2). imgui's 29 class changes are
namespace→namespace and behaviourally inert, so counting class diffs alone would
have overstated the blast radius 2×.

**The same missing receiver had quietly gutted RAII.** The deleter scan inferred
"this function deletes a `Ptr{X}`" from `params[1]`, so when `this` disappeared the
`Managed` tables collapsed — box2d 30 → 1, tinyxml2 11 → 2, llamacpp 127 → 18. A
destructor names its own class, so the scan reads `class` now and never the argument
shape: tinyxml2 11/11, llamacpp 127/127, and **pugixml 2 → 10, imgui 8 → 79**, which
gained finalizers they should always have had. box2d ends at 29 rather than 30
because the missing one was a bug being removed: `Managedb2Fixture`'s finalizer
called `b2Body::DestroyFixture` passing the **fixture** as `this`, and qualified only
because the old metadata gave that method a single parameter.

The C++ gate is one function now, `_cpp_this_param`. Inlined in the emission loop,
the only way to test it was to re-implement it — a third copy of a decision that
already existed twice — and the first draft of the agreement test did exactly that
and reported 26 phantom disagreements, because it stripped template arguments where
the real gate keeps them. Gated by `test/test_symbol_hygiene.jl` (94 asserts, no
toolchain, in `runtests`), which drives **both real predicates** over every C++ Hub
package's metadata and fails on any disagreement — the assertion that would have
caught the ImGui incident, the thunks and these destructors, all three being gate
disagreements or shared blind spots. Negative-checked from four directions;
desyncing one gate reports 310 disagreements. Its own `checked > 1000` counter then
caught a bug in itself: a `try/catch` around `JSON.parsefile` swallowed
`UndefVarError: JSON`, so every package was skipped and the sweep proved nothing
while passing standalone.

All six C++ Hub packages rebuilt and green at baseline — box2d 15/15, tinyxml2
11/11, pugixml 13/13, imgui 202/202, llamacpp 33/33, hello_world loads — each with 0
undefined exports. mi_test 43/43, vi_test 40/40, stl_test 28/28. **pugixml is the
regression canary**: byte-identical apart from its timestamp, since full debug info
already supplied every `this`.

### All 14 JLCS ops have a producer, and liveness is computed now (2026-08-13)

`jlcs.dtor_call`, `jlcs.get_field` and `jlcs.set_field` were declared, lowered and
registered, and never emitted. This changelog and `docs/src/mlir.md` said otherwise
about `dtor_call` for months: `FunctionGen` builds `jlcs.scope(…) dtors([@sym, …])`
and `ScopeOpLowering::emitDestructors` emits `LLVM::CallOp` directly, so
`DestructorCallOpLowering` was registered and unreachable — and nothing could catch
it, because the destructor *tally* fires through the scope lowering and the suite
passed without the op existing.

- **`dtor_call`** — a destructor thunk is exactly this op's shape (one object
  pointer in, void out), so it stops going out as a generic `ffe_call`/`try_call`
  carrying SysV coercion a `(ptr) -> void` signature has no use for. It gained
  `may_throw` (UnitAttr plus invoke/landing-pad lowering, mirroring `vcall`'s) so
  the switch preserves EH exactly. **The arity gate is load-bearing, not
  defensive**: under Itanium a base-object destructor (D2) of a class with virtual
  bases takes a second **VTT** argument and `dtor_call` has no operand for it, so
  those keep the ffe/try path — converting them would drop the VTT silently.
  Negative-checked by relaxing `== 1` to `>= 1`, and the paired
  `_ZN2VbD1Ev`/`_ZN2VbD2Ev` fixtures prove the exclusion is arity, not name or class.
- **`get_field`/`set_field`** — the ciface hands a thunk a `void**`, so argument
  slot `i` is a field read at byte offset `8i`: one op instead of a constant plus a
  pointer-scaled GEP plus a load. `ArrayViewGen` also builds the `!jlcs.array_view`
  descriptor with one `set_field` per field — **the same terms the array-op lowering
  already reads it in**, where before it was a GEP chain on one side and byte
  offsets on the other with nothing tying them together.

**This changes what the IR says, not what it does, and that is proven rather than
argued**: all 188 symbols across `mi_test`/`vi_test`/`stl_test` compile to
byte-identical machine code across the switch, compared per function with `objdump`.
A text or even LLVM-IR diff proves nothing here — the IR differs in GEP element type
and `!dbg` numbering — so compare instructions, and `test_jlcs_producers.jl` §G pins
the per-shape equality permanently. The payoff is that the `.mlir` is the debugger's
source file, so `jlcs.get_field … {fieldOffset = 8}` is what gdb shows.

All three gained verifiers: the lowerings took a pointer operand on faith, which
ODS's `AnyType` accepts and LLVM translation then rejects far from the mistake.
`get_field`/`set_field` also reject a negative `fieldOffset`.

**Liveness is derived now, not asserted.** `test_jlcs_invariants.jl` §E reads the
mnemonics out of `JLCSOps.td`, greps `src/**/*.jl` for emission, and fails naming
any op whose tier moved — negative-checked against the previous state, where it
reports exactly `dtor_call, get_field, set_field`. That list had gone stale in the
docs three times; writing the guard is what stops a fourth.

Invariants 17/17, producers 57/57, templates 87/87, struct-ABI 30/30, multilib
14/14, mi 38/38, vi 33/33, stl 28/28.

### A dispatch tier decided a presentation policy: `char*` returns from Tier 2 (2026-08-12)

Calling `hello_message()` returned `Cstring(0x7fb608c37000)`. `use_mlir_dispatch`
emits its `invoke` and then `continue`s past the ccall branch, and the whole
`Cstring` policy lived below that line — so a Tier-2 `char*` return got **no
`Union{String,Nothing}` copy, no NULL check, no `_ptr` sibling, and its
`[wrap.cstring_owned]` deallocator silently discarded**. The reach is everything
C++: `is_ccall_safe` routes any function not marked `noexcept` to Tier 2, so only
`extern "C"` symbols kept the good path. **75 offenders, measured** — imgui 30,
tinyxml2 22, pugixml 13, llamacpp 9, hello_world 1 — **not one with a `_ptr`
sibling**. Not a memory-safety bug (the pointer was valid), and the leak risk was
latent, since both `cstring_owned` declarations in the Hub are C.

The fix is one derivation rather than a patched branch: `_cstring_wrapper_pair` owns
the policy wrapper, the `_ptr` sibling and the free, and a tier supplies only two
call-body strings and decides nothing else. Four emission sites consume it — C
ccall, C++ ccall, C++ Tier-2 JIT, C++ Tier-2 AOT. **Verified behaviour-preserving by
construction, not by eye**: re-wrapping cjson gives a byte-identical wrapper, and
box2d — 439 Tier-2 functions, no `char*` return — diffs **zero lines** against a
wrapper generated from unpatched HEAD. That diff is the real regression test for a
heredoc restructure.

`_assert_cstring_policy` refuses a wrapper where a `char*` return escapes as a bare
`Cstring` outside a `::Union{String,Nothing}` function and outside a `_ptr` variant.
**Its own first draft had the bug it exists to catch**: an unanchored
`@ccall .*::Cstring` matched an *argument* annotation and flagged all four of
box2d's void-returning `b2Log`/`b2Dump` overloads. Every pattern is anchored on the
return position now. Gated by `test/test_cstring_policy.jl` (53 asserts, no
toolchain, in `runtests`), including a check that the guard is reachable from
`_assert_wrapper_loadable`.

Separately and in the opposite direction: C++ docstrings advertised `-> Cstring`
while the ccall path already returned `Union{String,Nothing}`, so all 33 of
llamacpp's Union-returning functions were mis-documented. Both generators rewrite
the documented return now.

**The consumer fallout is the tell that the fix was right.** Three Hub drivers
hand-rolled a `cstr(x)` helper to undo the missing policy, and imgui's deep test
went 202/202 → 183 passing + 14 errored the moment the wrapper started returning
Strings. The ergonomic layer had been doing the wrapper's job. When a policy moves
into the generator, grep the consumers for the compensation before declaring
victory. Re-wrapped Hub-wide: policy-function count now equals `_ptr` count in every
package, **+77 `_ptr` variants**, and imgui deep is back to 202/202.

### Consumer compensation is a feature request: `dispatch_tier`, `struct_size` (2026-08-12)

A consumer written against a Hub wrapper hand-rolls a workaround for whatever the
generator failed to emit, and that workaround is executable evidence of a missing
feature. **The discriminator is recurrence** — one package is library ergonomics,
twelve is a gap. Two were mined out of `packages/*/test*.jl` and shipped:

- **`dispatch_tier(f)` and `DISPATCH_TIER`** — 12 files carried a helper reaching
  into the private `_TIER1_*` kernel to `code_typed` it and string-match
  `"llvmcall"`, 11 of them byte-identical. Nobody trusted `TIER1_FUNCTIONS`, because
  it records *intent* while the `@generated` kernel demotes at generation time. Both
  are emitted now: `DISPATCH_TIER` for the intent, `dispatch_tier` for the reality.
  Proven equivalent to the hand-rolled helper on all 84 of cjson's Tier-1 functions,
  0 disagreements — and the gap is real: move `julia/slices` away and `DISPATCH_TIER`
  still says `:tier1` while `dispatch_tier` says `:tier3` and the function still
  returns the right answer.
- **`struct_size` / `member_offset`, backed by `STRUCT_SIZES`/`STRUCT_OFFSETS`** —
  four packages re-parsed `compilation_metadata.json` for facts the generator held
  while emitting. Scoped to structs the module actually declares. It lands exactly
  on the recorded pain: `llama_context_params` is 160 bytes with `embeddings` at
  128, which callers had been patching through hand-rolled offset tables.

Both are derived from the final chunks post-dedup, same discipline as
`_tier1_emit_slices!`, and neither is exported — qualified access only, so they
cannot shadow a consumer's names.

**The self-audit of this feature found two silent-wrong-answer defects in it**,
which is the part worth remembering: a feature built to remove silent wrongness is
not automatically free of it.

- The layout table re-derived the type-name spelling instead of using each
  generator's own sanitizer, so a trailing underscore made
  `ImChunkStream<ImGuiTableSettings>` never match the emitted name and the type was
  **dropped silently**. Cost: 100 of imgui's 262 declared structs, 29 of tinyxml2's
  42, 17 of pugixml's 69 — precisely the templated types whose size a caller cannot
  compute any other way. After: imgui 162 → 248, tinyxml2 13 → 24, pugixml 52 → 62,
  llamacpp 434 → 1222.
- `DISPATCH_TIER` was last-write-wins over a non-injective key. One Julia name can
  carry methods on different tiers — a Tier-1 primary plus a Tier-3 convenience
  overload is the common shape — so the table answered confidently and wrongly for
  **48 names** (cglm 35, miniaudio 5, llamacpp 3, lz4 3, imgui 2). They are recorded
  `:mixed` now, which fails an ill-posed `=== :tier1` assertion loudly instead of
  satisfying it by luck.

**A third came from checking the JIT hot path**: `dispatch_tier` calls `code_typed`
on a `@generated` kernel, which **forces that kernel to generate** — it looks
read-only and is not. Runtime order is safe, measured both ways; output mode was
not. A consumer doing `const T = M.dispatch_tier(:f)` at module scope froze
`:tier3` into its pkgimage while the same function re-generates to `llvmcall` in the
next session — reporting the precompile worker, not the session that runs. It
returns **`:deferred`** in output mode now and does not probe at all, which also
keeps generation out of the one place the sliced-llvmcall deadlock class lives. And
`Base.ccall(...)` is `UndefVarError` — `ccall` is syntax, not a binding — the exact
opposite hazard to the Base-qualification rule the emitted helpers otherwise follow,
so the guard carries a comment saying so.

Hub sweep: all 20 packages re-wrapped, 21 call sites migrated, 12 helper definitions
deleted (3 of them already dead), 4 metadata re-parsers replaced by delegation. All
16 deep verifiers green at their recorded counts.

### Docs: the dialect page came back, and the TOML reference was wrong (2026-08-12)

`docs/src/mlir.md` had been dropped from git alongside pages that were genuinely
retired, and its `make.jl` entry went with it. The file survived untracked in the
working tree, so the loss showed only as a 404 at `/dev/mlir/` — the sidebar simply
had no Tier-2 dialect page. It is tracked and relisted, and rewritten as the
architecture thesis for the dialect: what `ccall` cannot express, why not a C shim
and why not libffi, the DWARF→JLCS→LLVM→ORC pipeline, the thunk contract with a
worked example carried from the Julia call site to the three instructions gdb shows,
a 14-op table with **producer and verifier status per op**, the SysV lowering, and
the failure classes the design exists to make loud.

`docs/src/config.md` was rewritten as the authoritative TOML reference. It needed a
rewrite rather than a patch because of what it *claimed*:

- The `[wrap.varargs]` example was wrong twice over — it showed C type names where
  the parser requires Julia ones, and included the fixed format argument when only
  variadic args are listed. Copying it produces a hard error at wrap.
- The preserved-keys list said 6; `Discovery.PRESERVED_TOML_KEYS` has 8. Same error
  in three other pages.
- `optimization_level` documented a default of `"2"`; the parser's absent-key
  default is `"0"`.
- `[dependencies].commit` was entirely undocumented, despite being in every Hub
  config and a hard error on mismatch.
- A dependency's default `type` is `"local"`, not `"git"` — so a `[dependencies.x]`
  with a `url` and no `type` silently never clones.
- `exclude` was described as glob-matched; it is `==` / prefix / suffix / substring.
- **Keys that are parsed and never consulted** are marked as such now: the whole
  `[discovery]` section, `[workflow] stages`, `[wrap] style`, `[binary]
  strip_symbols`, three `[paths]` keys, and `[project] version`. `extra_link_libs`
  is `[ingest]`-only and silently inert under `[link]`. Unknown keys get **no
  warning at all**, which the page now says outright.

Also corrected across the manual: the README claimed C++ multiple inheritance is not
modelled (MI and VI have both been built since 2026-07-17), `internals.md` said
`ThunkBuilder` shells to `llc` and described `JITManager` as a singleton engine, the
Tier-1 lua figures were stale everywhere, and the README linked four pages that have
never existed. The docs build exits 0 with **zero** link or xref warnings.

**The 2026-07-25 audit pattern held again**: everything wrong was a *derived* claim
— counts, defaults, key lists, links — never the prose explaining how something
works. Check derived claims first.

### Tier 2 accepts a `Base.Ref` argument without segfaulting (2026-08-09)

A thunk slot holds a pointer to a location containing the argument value — the
emitted thunk double-loads, slot → storage → value. `Ref(x)` gives that for an
isbits `x`, but a `Base.RefValue` **is already an indirection**, so wrapping it
again spends one level too many and the callee receives the struct's own first eight
bytes as an address.

That is the spelling a caller reaches for first: a C++ `T const&` parameter
generates `::Ref{T}`, and `Ptr{T} <: Ref{T}` means the annotation accepts a
`RefValue` silently with nothing to type-check it away. It presents as a raw SIGSEGV
with a C++ frame in the backtrace, so it reads as a thunk ABI bug rather than a
caller mistake. Found on `ImGui::ButtonEx` dereferencing `size_arg`; the blast
radius is every C++ package with by-reference struct params, and imgui is full of
them — `Button`, `Dummy`, `SetNextWindowSize`, every `ImDrawList` primitive.

It is flattened to a raw pointer first, exactly as `AbstractString` already was — a
case that exists for the same reason. The `!(<: Ptr)` term is load-bearing: a raw
pointer is already the flattened form, and re-flattening would strip the level the
thunk needs. Both `invoke` methods carried byte-identical copies of this prologue,
which is how a fix to one silently misses the other, so it is one
`_arg_marshal_plan` now.

Verified on a five-line by-reference fixture with no library in play — `Ptr`,
`RefValue`, two `RefValue`s and mixed — then at the original crash site:
`Button(label, Ref(ImVec2))` returns and the item rect measures 80×20, the exact
vector passed, so the bytes arrive rather than merely not crashing. runtests
626/626, imgui deep 202/202.

### DWARF extraction: real signatures, and no system-header types (2026-08-09)

Four defects, one root cause — information DWARF carries that nothing read.
Measured coverage before this was 23 of 36 tags and 14 of 60 attributes.

1. **`DW_AT_specification` was never followed** — 22.8k occurrences. An out-of-line
   C++ method definition carries neither `DW_AT_linkage_name` nor `DW_AT_name`, only
   a back-reference to its in-class declaration. Functions are keyed by linkage
   name, so the definition DIE was discarded whole, taking its named parameters with
   it; the declaration survived, and its parameters are unnamed.
2. **Typed-but-unnamed parameters were dropped.** A parameter's ABI identity is its
   type and position — the name is documentation. Requiring both dropped every
   parameter of every declaration-only DIE, **including the implicit `this`**.
   `DW_AT_artificial` marks that receiver, so it is named `this` rather than `argN`,
   which is what stops both generators from injecting a second one; either attribute
   order is handled, since the parameter context must not stay open past its own DIE
   (the 2026-07-26 phantom-parameter leak).
3. **C++ reference returns are pointers, not `Ref`s.** Both mappers render `T&` as
   `Ref{T}` — correct and ergonomic for a parameter, where Julia converts at the
   boundary. In return position `JITManager` allocates the buffer as `Ref{T}()`, so
   `Ref{Cvoid}` asks for `Ref{Ref{Cvoid}}()`: an `UndefRefError` raised before the
   call is even made, reported as `Ref{Nothing}` because `Cvoid === Nothing`, which
   reads as a void-return bug. `ImGui::GetIO()` died here.
4. **Types had no `DW_AT_decl_file` gate.** Functions are gated by
   `nm --defined-only`; types were not, so `hello_world.cpp` — which declares zero
   types — emitted six (`max_align_t`, `__mbstate_t`, `ldiv_t`, …) plus accessors
   and exports for them. A system-directory blocklist, deliberately not a
   project-root allowlist: dropping a type the project declares produces an
   undeclared name in a signature, while keeping a stray system type costs only
   noise.

`GeneratorCpp` additionally degrades a parameter annotation naming a type the module
never emitted to `Any`, since argument types resolve eagerly at method definition
and an unbound name kills the whole module at include. That was latent until (1)
recovered `xml_attribute::set_name(std::basic_string_view<…>)` — 44 uses, wrapper
dead at load.

Measured: ImGui arity warnings **3891 → 2**; methods disagreeing with their own
mangled signature **1103 → 0**; parameter names real (`Begin(name, p_open, flags)`,
was `arg1..arg3`). pugixml 0 warnings, 303 functions with a DWARF-supplied receiver,
407 signatures gaining real names. hello_world types 6 → 1 — only the compiler
builtin `__va_list_tag`, which has no `decl_file` — exports 7 → 4, and its dag-diff
line disappears.

**Expect `struct_definitions` counts to drop on rebuild**, which is this fix and not
a regression: llamacpp goes 2864 → 465, and every dropped name was classified —
**0 project types lost, all 292 `llama_*`/`ggml_*`/`gguf_*` retained**; the 2399
dropped are libstdc++ and libc (`basic_string`, `basic_ostream`, `cpu_set_t`,
`div_t`, `error_category`).

### MLIR thunks: no receiver for namespace-scoped functions (2026-08-09)

The Julia generator already gated `this` synthesis on the scope being a real
aggregate. The thunk generator did not — it keyed on `is_method` alone, which
upstream is `contains(demangled_prefix, "::")` and is therefore true for both
`Obj::get()` and `ImGui::GetVersion()`. Itanium mangles the two identically, so the
name cannot tell them apart.

The two sides then disagreed about the argument array: Julia correctly emitted a
zero-argument call passing an empty `Ptr{Cvoid}[]`, while the thunk loaded
`args_ptr[0]` and dereferenced it. SIGSEGV on the first Tier-2 call. **Dear ImGui:
788 thunked `ImGui::` functions, 174 of them zero-arg — immediate crash — and the
remaining 614 with every argument shifted one slot.**

Two generators deriving one decision independently, the same shape as `ffe_call` and
`try_call` each carrying their own SysV coercion. Note the aggregate table keys on
the bare name (`xml_document`) while `class` carries full scope
(`pugi::xml_document`), so every `::` suffix is tried, angle-bracket-depth aware —
matching the full name alone silently strips `this` from every namespaced class
method, which took pugixml's `load_string` from 3 args to 2 before it was caught.

`ImGui::GetVersion()` returns `"1.92.9b"` where it previously segfaulted. mi_test
38/38, vi_test 33/33, stl_test 28/28, producers 36/36.

**Two generators agreeing is necessary, not sufficient** — see the receiver-gate
entry above, where this fix brought both sides to a shared *wrong* answer on the
Itanium thunks they had previously merely disagreed about.

### DAG diff was reporting its own layout model as wrapper drift (2026-08-08)

`DAGDiff` compares the DWARF layout against the layout Julia would compute, and
routes any function returning or taking a divergent struct by value to Tier 2.
Auditing whether it still earns its keep turned up 209 functions forced to Tier 2
Hub-wide, of which **3 were flagged by nothing else** — all three
`RETURN_CONV_MISMATCH`, the class that produced the 2026-08-05 heap smasher.

All three were bugs in the model, not in the wrappers. Julia's own `sizeof` and
`fieldoffset` on the emitted structs match DWARF byte for byte:

- **Enum members sized 0.** Enums are keyed `"__enum__<name>"` in
  `struct_definitions` while a member's `c_type` names them bare, so the lookup
  missed every one. In `build_julia_graph` the running offset then never
  advanced, and every member *after* an enum reported as drifted — with
  `byte_size` still correct, the tail pad absorbing the difference. `b2BodyDef`
  presented as 80 bytes, 18 members, 8 wrong offsets.
- **Aggregates aligned to their size.** `min(size, 8)` is right for scalars and
  wrong for any struct wider than its alignment. `ma_vec3f` — three floats, 12
  bytes, 4-aligned — was treated as 8-aligned, pushing the next member from 36
  to 40 and `ma_spatializer_listener_config` from 48 bytes to 56. Julia reports
  `sizeof` 48 and `fieldoffset` 36.
- **Packed detection used the same rule**, so the same 4-aligned member at
  offset 36 read as "unnatural alignment" and the type was called packed, which
  propagates to every function returning it by value.

All three now go through `_type_alignment` and `_member_size`, one derivation
each. Hub-wide: mismatched types 902 → 710, functions forced to Tier 2 209 → 70,
and **functions where DAGDiff was the only reason: 3 → 0**.

That last number is the honest summary: on the current Hub, DAGDiff's entire
apparent unique contribution was its own false positives, and every genuine
mismatch it reports is also caught by `is_ccall_safe`. It is kept because the
class it uniquely covers — member drift with a matching `byte_size`, which the
struct-size guard cannot see — is the one that corrupts silently. A model that
cries wolf on 139 functions cannot be trusted to catch the one that matters.
Pinned by 11 new asserts including a genuinely-packed control, so narrowing the
screen cannot become disabling it.

**No wrapper bug was found.**

### Array-view thunks now honour the manifest and the type blocklist (2026-08-08)

`generate_function_thunks` has consulted the wrapper's `thunk_manifest.json`
since dead-thunk elimination existed. The array-view producer, added later,
never received it — so it emitted a get/set pair for every fixed-size array
member in the DWARF whether or not anything could call it.

Found by diffing what the JIT emitted against what the manifest asked for, which
is a comparison `RepliBuild.Debug` made possible earlier the same day:

```
emitted   2759          # llamacpp
manifest  2335
          ────
           424  all prefixed jlcs_av_, 212 pairs across 208 owning types
```

`grep -c jlcs_av_ julia/Llamacpp.jl` is **0**. Every one of them was lowered and
JIT-compiled on each load, reachable by nothing — 15% of the package's thunks.
Not a leak so much as the consumer side being unbuilt: `ArrayViewGen` produces
the thunks, and `GeneratorCpp` does not yet emit the Julia accessors that call
them (see the array-view roadmap entry). Gating on the manifest makes the cost
follow the feature — they return by themselves once accessors are emitted and
land in the manifest. `nothing` still means "no manifest, emit everything".

The type blocklist applies too, and separately: 7 of those pairs were over
`_IO_FILE` members. A wrapper never declares a type for a blocklisted internal,
so an accessor over one could not have been called even in principle.
`INTERNAL_TYPE_BLOCKLIST` therefore moves from `Wrapper` to package level —
`IRGen` loads first and could not see it, which is exactly why the second
producer went unscreened. `Wrapper._INTERNAL_TYPE_BLOCKLIST` is now an alias to
the same object, asserted identical in the tests rather than kept in step by
hand.

llamacpp: 2759 → 2335 thunks, MLIR 4.88 → 4.15 MB, object 3.21 → 2.86 MB.
Hub-wide the reachability gate currently reaches 4 of 16 packages — **only those
four ship a `thunk_manifest.json`**, and the rest take the documented
emit-everything fallback. Re-wrapping them writes a manifest and closes the
remaining 474.

### `RepliBuild.Debug` — read the emitted code without running anything (2026-08-08)

The gdb path from the entry below needs a live process stopped at exactly the
right moment. This is the same information from a file.

`enableObjectDump` was the one `ExecutionEngineOptions` debug field still at its
default — and `dumpObject` had been a parameter of `jlcs_create_jit`, and of
Julia's `create_jit`, since the JIT was written: threaded all the way down and
then dropped on the floor. The knob read as supported and did nothing. It is now
wired, plus a `jlcs_dump_object` export, so the engine's emitted object can be
written to disk.

`REPLIBUILD_JIT_OBJDUMP` turns it on. The object lands at `<pkg>/.debug/obj/<lib>.o`
beside the generated MLIR, and carries the same DWARF the JIT registers with gdb
— so `objdump -dS` interleaves dialect ops with the machine code they became,
with no debugger involved:

```
  %ret_val = "jlcs.vcall"(%val_1) { slot = 2 : i64, may_throw } : (!llvm.ptr) -> i32
     5db:  48 8b 07           mov    (%rdi),%rax
     5de:  48 8b 40 10        mov    0x10(%rax),%rax
     5ea:  ff d0              call   *%rax
```

The new `RepliBuild.Debug` module reads those artifacts: `thunks`, `mlir_body`,
`disassemble`, `dwarf`, and `walk` (one thunk, both views). It touches no live
state, so it answers about a package this process never built. Source resolution
needs no working directory — `DW_AT_comp_dir` is absolute.

Off unless asked for: the object cache retains every emitted object for the
engine's lifetime. It also cannot be enabled after the fact — MLIR needs the
cache to exist when the engine is created, and engines are cached per library
per process — so the environment is read before the engine exists rather than
offered as an argument nothing on that path could supply, and asking for a dump
without it is a hard error naming the recipe rather than an empty file.

Two things this pins that nothing else would have noticed, because thunks keep
working without them: that the DWARF still points at the generated MLIR, and
that `.debug_info` contains **only** a compile unit — no `DW_TAG_subprogram`, no
variable DIEs. That is what `LineTablesOnly` means here, and it is why `info
locals` and `p %val_1` come back empty in gdb while file and line work perfectly.
Asserted negatively in `test_debug_inspection.jl` (devtests §16, 43 asserts), so
raising `emissionKind` to `Full` announces itself as a failing test.

### JIT'd thunks are debuggable in gdb, at source level (2026-08-08)

Break on a mangled thunk name and gdb stops *inside the emitted MLIR*, by file
and line, with `list` and `disassemble /s` working:

```
Thread 1 "julia" hit Breakpoint 1, _ZNK5Base15get_aEv_thunk () at jlcs_83a242c27fb37885.mlir:126
126	  %val_ptr_1 = llvm.load %arg_ptr_1 : !llvm.ptr -> !llvm.ptr
Producer is MLIR.   Compiled with DWARF 4 debugging format.
```

Three pieces, each small:

- `jlcsModuleCreateParse` takes a `sourceName`. MLIR's parser stamps a
  `FileLineColLoc` naming its buffer onto every op; left unnamed, in-memory text
  gets `-` and the debugger asks for a file that cannot exist. Passing the extra
  argument to an older two-parameter build is harmless under x86-64 SysV, so a
  stale symlinked dialect degrades to unnamed parsing rather than misbehaving.
- `createDIScopeForLLVMFuncOpPass` runs last in the lowering pipeline — it
  operates on `LLVM::LLVMFuncOp`, which only exist after `ConvertFuncToLLVM`. It
  materializes the `DISubprogram` that every `DILocation` needs as a scope.
  Without it the object carries no DWARF at all, and the JIT event listeners
  have nothing to report.
- The module text is written to `<pkg>/.debug/mlir/jlcs_<sha256[1:16]>.mlir` —
  the file those locations point at. It is not diagnostic output, it is the
  debugger's source file. Content-keyed, so re-running a build reuses one path
  instead of accumulating a file per run. It sits beside the wrapper rather than
  in a tempdir so it travels with a vendored one; an unwritable install falls
  back to tempdir, losing co-location rather than the source view.

`clean()` now removes `.debug` alongside `build/` and `julia/`, and it is
gitignored — regenerated at the next JIT init from the module text, so the
capability is self-healing and a tracked copy could only ever be stale.

Two gdb flags are mandatory, not stylistic: `set breakpoint pending on` (the
thunk does not exist until the JIT emits it, so the breakpoint cannot resolve at
load) and `handle SIGSEGV nostop noprint pass` (Julia's GC uses SIGSEGV for
write barriers). `disassemble /s` interleaves dialect ops with the machine code
they became.

What it changes: eightbyte coercion, `byval` vs aggregate splitting, sret buffer
sizing and vtable slot arithmetic move from reasoned to observed. The 2026-08-05
heap smasher (`llama_context_params` emitting 200 bytes against a native 160)
would have been `break` → `finish` → `x/25gx` on the sret buffer.

### perf jitdump is opt-in; it had been writing to `$HOME` unasked (2026-08-08)

MLIR's `ExecutionEngineOptions` defaults **both** JIT listeners on, and
`MLIRExecutionEngine` is linked `--whole-archive`, so nothing in this repo ever
had to ask for it. LLVM hardcodes a `.debug/jit` suffix under `$JITDUMPDIR`,
which was never set — so every JIT'ing process dropped a jitdump in
`$HOME/.debug/jit` with nothing rotating or expiring it. 718 directories /
164 MB had accumulated unnoticed.

The perf listener is now behind `REPLIBUILD_JIT_PROFILE`, read in both places
that matter: the dialect decides whether to register it, and Julia points
`JITDUMPDIR` at `~/.replibuild/jit-sessions/session-<pid>/` (or at the variable's
value, if it looks like a path) before the **first** engine is created — LLVM's
perf listener is a process singleton, so the earliest setting wins. Filing the
dump per package would have been wrong: it is one file per *process* holding
every symbol from every engine, verified by loading two wrapped libraries in one
session and getting a single dump containing both.

The GDB listener stays on unconditionally. It has no filesystem side effects,
and it is what makes the entry above work.

## v3.2.0 (2026-08-08)

Minor, not patch: Tier 1 is un-parked, wrappers gained portability guards and
struct setters, anonymous unions are modelled, and `[dependencies]` grew a new
key. It also carries the Tier-2 struct-ABI fix below, which **requires re-wrapping
vendored wrappers** — a patch number would tell `~3.1` users this was safe to take
blindly. No exported API was removed since v3.1.0.

### Git dependencies can be pinned to an immutable commit (2026-08-08)

A git tag is a mutable ref. Upstream — or whoever takes over the account — can
force-push `v1.15` to different content, and `git checkout v1.15` fetches it with
no signal. Every dependency RepliBuild builds from was pinned that way, which is
the vector of the 2026 AUR supply-chain waves applied to C sources.

`[dependencies.<name>]` now accepts `commit = "<40-hex>"` beside `tag`. It is
verified after every clone and checkout, and a mismatch is a **hard error** that
refuses to build — a warning would let the compile proceed on unverified source,
which is the failure this exists to stop. The value is validated at config-parse
time (full 40-hex only; abbreviated shas are rejected as ambiguous against future
history) so a malformed pin cannot reach the resolver and read as "no pin", and it
round-trips through serialization so `discover(force=true)` cannot silently strip
it.

Separately, the `<name>.resolved` cache marker now records the resolved object
name from `git rev-parse HEAD`, so a cached checkout that drifted out from under
the marker is caught and re-resolved loudly rather than compiled. That layer dies
with `clean()`, which deletes the clone and the marker together — the declared pin
is the only one that survives the cold-rebuild path, which is exactly the path Hub
`test.jl` takes on every run.

Pins are optional; a recipe without one keeps the previous trust-the-tag
behaviour. All 19 RepliBuild-Hub recipes are now pinned. Note `git fetch --tags`
does not move an existing local tag without `--force`, so a warm cache is sticky
while a cold rebuild follows the move — deliberately asymmetric in the safe
direction, with the pin as the detector.

### libJLCS.so shipped ten undefined symbols for its entire life (2026-08-07)

`dlopen(libJLCS.so, RTLD_NOW)` refuses the library. Eight op `build()` bodies
(`TypeInfoOp`, `GetFieldOp`, `SetFieldOp`, `VirtualCallOp`, `LoadArrayElementOp`,
`StoreArrayElementOp`, `MarshalArgOp`, `MarshalRetOp`) and `ArrayViewType`'s
`getElementType()`/`getRank()` were declared and never defined. Two causes, one
shape — TableGen emits a declaration and expects the body in C++: for the ops it
is `skipDefaultBuilders = 1` with a bodyless `OpBuilder<(ins …)>`; for the type it
is `genStorageClass = 0`, where `CStructType`'s manual accessors were written and
`ArrayViewType`'s, ten lines away, were not.

It survived because `MLIRNative.jl` reaches the library through
`ccall((:sym, path), …)`, which binds **lazily** — an undefined symbol nothing
calls is never looked up — and because every producer builds IR as text and parses
it, so no call site ever existed. The library loaded, the dialect worked, and the
whole Tier-2 suite was green on a binary the loader would reject if asked to
resolve it eagerly. Surfaced only by an unrelated `RTLD_NOW` probe.

Guarded by `test_jlcs_invariants.jl` §D: a fresh **subprocess** `dlopen` with
`RTLD_NOW` (an already-open lazy handle would not be upgraded), plus an
`nm -D --undefined-only` sweep so a failure names every offender rather than the
first one the loader trips over.

### Export lists and type screens derive from emitted source, not intent (2026-08-07)

Two defects with one root: a generator deciding something by consulting its own
bookkeeping rather than the source it actually produced.

**Exports — 102 undefined names across the Hub.** The export list was built
independently of the definitions, and both generators computed it *before*
`_dedup_method_chunks` (the C one also before `_tier1_emit_slices!` and the Tier-1
registry). Names dropped after that point stayed on the export line, so `using`
offered bindings that raise `UndefVarError`. `_export_statement` now filters
against `_defined_names(module_body)` read off the parsed emitted source, and is
built below every step that can remove a definition. Measured: sqlite 64,
llamacpp 22, lua 12, miniaudio 2, zlib 2 → **0 everywhere**.

**Union accessors — 76 dropped, all valid.** The undeclared-type filter captured
`Ptr` out of `::Ptr{Cvoid}` — the *constructor*, not the type. No wrapper defines
`Ptr`, so every pointer-typed accessor was dropped whatever its pointee: sqlite's
`p4union` kept 1 member of 16, lua's `Value` 3 of 6. A `sqlite3_value` you could
not read a pointer out of. `_JULIA_TYPE_CTORS` joins the accepted set; the second
regex still extracts the pointee, so a genuinely undeclared one is caught as
before.

### Unmodellable structs report at `@debug`, not `@warn` (2026-08-06)

`StructGen` is reached from per-library JIT engine init, which runs inside a
generated wrapper's `__init__` — the **consumer's** load path, on their stderr. A
whole-library wrap reaches every system and STL type the headers dragged in
(llamacpp: 57 of 2864, almost entirely libstdc++ internals), so `using LlamaChat`
printed eleven paragraphs about `_BracketMatcher<…regex_traits<wchar_t>>` before
doing anything.

Nothing an application user can act on, and the degrade is safe by construction:
the region is emitted at its exact DWARF size, so the ABI is unaffected and only
field addressability from Tier-2 IR is given up. `JULIA_DEBUG=RepliBuild` opts
back in, and the full set stays inspectable as `StructGen._LAYOUT_WARNED` with no
logging configured. Also uncapped — at `@debug` you are only seeing these because
you asked, and a truncated list is the wrong answer to "show me every struct you
could not model".

### The dead llvm-dwarfdump fallback is gone — it was silently wrong (2026-08-06)

`extract_dwarf_return_types` tried readelf, then fell back to `llvm-dwarfdump`.
Both halves were dead. macOS is unreachable by construction (`__init__`
hard-errors on non-Linux), and the readelf-unavailable half was **worse than
dead**: `parse_dwarf_dump` is a readelf-format parser keyed on
`<level><offset>: Abbrev Number: N (DW_TAG_*)`, where the level is load-bearing —
closing DIE contexts on depth is what fixed the phantom-parameter leak.
`llvm-dwarfdump` prints neither a level nor an abbrev number, so it matches
nothing.

Measured on `libzlib.so`: readelf yields 198 functions / 17 structs / 5 globals /
51 typedefs; the same parser on a valid 1.4 MB dwarfdump of the same binary yields
**0 / 0 / 0 / 0** — at exit code 0, so the "Failed to read DWARF info" warning
never fired either. The build would continue, every function would fall back to
`parameters_source: "inferred"`, and the wrapper would ship with signatures
guessed from symbol names. A fallback that returns empty converts a missing tool
into a plausible-looking wrapper. Missing readelf is now a hard error naming
binutils, and a non-empty dump that parses to zero functions is a hard error
naming the dialect mismatch.

### ⚠ Tier-2 MEMORY-class struct ABI — re-wrap your vendored wrappers (2026-08-05)

**Action required.** If you vendored a generated wrapper for a library that
passes or returns structs by value, re-run `wrap()` and replace it. A wrapper
generated before this change can corrupt the caller's heap on a Tier-2 call,
silently, with every test passing.

A non-packed struct was closed with one trailing filler of
`byte_size - sum(member sizes)`. That double-counts: LLVM inserts the *interior*
alignment padding itself, and DWARF reports enum members with `size = 0`, so the
filler paid a second time for gaps the natural layout had already paid for.
Every non-packed struct with interior padding came out **larger than the C type
it models** — and because `llvm.emit_c_interface` stores a MEMORY-class result
straight into the caller's buffer, while `JITManager`'s `_invoke_call` sizes that
`Ref{T}` from the Julia struct (the true `byte_size`), every such call wrote past
a live Julia object.

Measured on llama.cpp: `llama_context_params` emitted 200 bytes against a native
160 and overran a 160-byte `Ref` by 34; `llama_model_params` 80 against 72, by 8.
**Every member offset held the right value**, which is why it presented as
intermittent corruption — a garbage `n_ctx` in one session, a SIGSEGV in the next
— rather than as marshalling, and why it was first misdiagnosed as "the 160-byte
return is broken, the 72-byte one is fine". Both marshalled perfectly and then
overran; only the amount differed. pugixml's `xml_parse_result` (24 B, three
members summing to 8) emitted 40 bytes and had been overrunning its `Ref` by 16
on every `load_string` **since it shipped**, with all 13 of its tests green.

Members are now laid out at their DWARF offsets with explicit padding, verified
against a Julia mirror of the dialect's own `abiSize`/`abiAlign` — one shared
derivation for all three body builders, since the buggy filler line had been
copy-pasted into each. A struct that cannot be laid out consistently degrades to
a `byte_size`-sized opaque region and warns: opaque, but never the wrong size.

Three further fixes on the same path:

- **MEMORY-class by-value ARGS now use `llvm.byval`** (closes a standing ledger
  entry). SysV passes a >16-byte by-value struct as a caller-owned copy in the
  outgoing stack argument area. The lowering did neither shape right: packed
  structs went as a bare pointer (by *reference* — the callee reads an address
  where it expects bytes), non-packed ones as an LLVM first-class aggregate (the
  backend splits it per element across registers, shifting every later argument).
  `llama_model_load_from_file(path, llama_model_params)` segfaulted on the
  second. Both now take one path — alloca + store + pointer with `llvm.byval(T)`
  and `llvm.align`, stamped on the call site *and* the declaration — emitting
  what clang emits. `ffe_call` and `try_call` had carried independent copies of
  the whole coercion; they share one `buildSysVCallShape` now.
- **Fixed-size array members** map to `!llvm.array` instead of falling through to
  the `!llvm.ptr` fallback, which claimed 8 bytes at align 8 for `int8_t[32]`.
  Every ggml quant block failed layout on this. Tested before the pointer branch
  so `char *[4]` does not match on the `*`; `uint8_t` and the signed/unsigned
  `char` spellings were missing from the scalar table too, invisible while arrays
  never looked at their element type.
- **Byte-blob structs got setters.** They had accessors in one direction only,
  and the only constructors are the zero-initializer and the raw-bytes inner one,
  so a param struct built *by* the library was read-only. On llama.cpp that is
  the only path in — an embedding model returns NULL unless `ctx.embeddings` is
  set, and callers were patching bytes through hand-rolled offset tables copied
  out of `compilation_metadata.json`. Now `setproperty(x, :f, v)` and
  `setproperties(x; f = v, …)`; immutability just means they return a new value.
  `Base.setproperty!` is defined only to replace Julia's "immutable struct cannot
  be modified" with a message naming the alternative.

### Generated wrappers no longer damage their consumer (2026-08-05 → 08-06)

A generated module is a namespace the **library** populates, and its export list
is harvested from every symbol that reached the debug info — libstdc++ included.
Two ways that reached out and broke code outside the wrapper:

- **`error` is rebindable by the library.** llama.cpp pulls in libstdc++'s
  `std::codecvt_base::result`, whose members include one named `error`, so the
  emitted `@enum` rebound it for the whole module: every failure path in the
  wrapper — including the long-standing `getproperty` "no field" branch — raised
  `MethodError: objects of type result are not callable` instead of its message.
  cJSON is a second, independent instance (a `struct error`). Nine emission sites
  are `Base.`-qualified now, and `_assert_base_calls_qualified` refuses to write
  a wrapper containing an unqualified one — keyed on a string-literal first
  argument, which is what separates the generator's own diagnostics from the
  library's, since a library owning the name legitimately emits `struct error`,
  `function error()` and `return error(Ptr{UInt8}())`.
- **Base-shadowing names are withheld from `export`.** The guard above protects
  the wrapper from itself; this protects whoever `using`s it. llamacpp exports
  `all`, `error`, `stat`, `symlink`; sqlite exports `Expr`, `Module`, `stat`;
  cjson exports `error` — so `using` such a module shadowed the caller's binding,
  and a bare `error("…")` in *their* code became an `UndefVarError`, invisible
  until their first failure path ran. Those names stay **defined and reachable**
  as `Mod.name`; only the `export` is withheld, and the wrapper carries a banner
  naming them. All three generators shared one emission line that had been
  duplicated three ways; it is one `_export_statement` now.
- **The load path is quiet.** `parse_vtables` ran four `println`s during a
  wrapper's `__init__`, i.e. into the *consumer's* stdout — enough to corrupt any
  program whose stdout is data. Now `@debug`; opt back in with
  `JULIA_DEBUG=RepliBuild`.

### Build pipeline + diagnostics hardening (2026-08-05)

Found by putting llama.cpp (195 translation units, a 252 MB DWARF dump) through
the pipeline; none of it is llama.cpp-specific.

- **IR outputs collided on basename** — 195 sources produced 190 `.ll` files.
  `splitext(basename(f))` keyed the output, so `src/llama.cpp` and
  `src/models/llama.cpp` shared one, as did `ggml.c` and `ggml.cpp` in the *same*
  directory. Damage at three layers, all silent: the second compile overwrote the
  first's IR (that TU vanished from the library), `ir_files` still had one entry
  per source so the survivor was handed to the linker twice, and
  `needs_recompile` compared one source's mtime against another's IR — with
  `Threads.@threads` able to tear the same file. One `_ir_output_path` keyed on
  the full source path, shared by both call sites that had their own copy.
- **Linking reported success with unresolvable symbols.** `ld -shared` permits
  them — that is what makes `DT_NEEDED` work — and wrappers dlopen `RTLD_LAZY`,
  so nothing failed at load either; the first sign was a call into the void.
  `_assert_library_resolves` dlopens `RTLD_NOW | RTLD_LOCAL` after the link.
- **Diagnostics.** A 73,570-line arity warning is capped at 20 plus a count, and
  `done: Ns` no longer omits the DWARF phase (`elapsed` was computed before step
  4 and printed after it — on llama.cpp it reported 73 s for a 19-minute build).
- **`parse_module` keeps the module text** when MLIR refuses it. The diagnostic
  is `loc("-":LINE:COL)` against a string that was then discarded.

### Wrapper emission: syntax, undeclared types, portability (2026-08-01 → 08-05)

- **Wrappers are parsed before they are written.** `_assert_wrapper_loadable`
  checks that ccall signatures name declared types, but a malformed *identifier*
  never gets that far — the file dies in the parser and one bad character kills
  the module. DWARF spells a lambda's type as
  `(lambda at ./src/llama-model-loader.cpp:1538:79)`; those parens, slashes and
  colons reached a struct field, and all 98,094 lines of the llama.cpp wrapper
  were a syntax error, discovered only on `include`. `_assert_wrapper_parses`
  now refuses to write it, naming the line and dumping the rejected source. It
  caught three further emitter bugs on its first run: an unsanitized global's
  type, an undeclared bare struct-field type, and union accessors screened
  against the generator's *intent* rather than what it emitted.
- **Undeclared types in signatures degrade to `Ptr{Cvoid}`.**
  `_INTERNAL_TYPE_BLOCKLIST` suppressed the *declaration* of libc internals that
  leak through DWARF, but nothing suppressed their *uses*, so a library with a
  `FILE*` in its surface emitted `ccall(…, (Ptr{Ptr{_IO_FILE}}, …), …)` against a
  type it never bound. `ccall` resolves its type tuple eagerly, so that is an
  `UndefVarError` at *include* — all 1178 of miniaudio's functions dead at once.
- **Anonymous struct/union support** in the C generator. An aggregate DIE with no
  `DW_AT_name` was dropped on export, so the member referencing it typed `Any`,
  failed `_resolve_exact_layout`, and degraded the whole enclosing struct to an
  opaque blob despite DWARF carrying the complete tree. tomlc17's `toml_datum_t`
  and `toml_result_t` came out with no named fields — you could parse a document
  but not read a value back.
- **DWARF DIE attribution fix + arity guard.** `free_opaque` (one parameter) was
  extracted with a phantom second one, emitting a two-argument ccall against a
  one-argument function. `check_param_arity!` compares every extracted signature
  against an independent count off the DIE tree; an over-count is now fatal.
- **Portability guards.** A generated wrapper is portable *source*, but its
  contents are a snapshot of one compilation — struct offsets, blob sizes, enum
  values and sliced IR all come from a specific build. Wrappers now dlsym-check
  their slice declares at load (an unresolved declare does not raise; ORC blocks
  forever on the first call) and warn on a build-ID mismatch.

### Tier-1 slice correctness (2026-07-28)

- **Slice constants are keyed on the mangled symbol, never `julia_name`**, which
  is not injective over it. Two functions shared one constant and the second
  silently won — no redefinition warning under Julia 1.12 binding partitions —
  and since `Base.llvmcall` resolves the constant at *codegen*, the loser broke
  on its first call rather than at wrap time.
- **The slice pre-flight is scoped to the library**, not the process. It resolved
  through `dlsym(RTLD_DEFAULT, …)` after an `RTLD_GLOBAL` dlopen it never closed,
  so wrapping B after A verified B's slices against **A's** exports — symbols
  absent from a consumer's process, so the slice shipped and deadlocked there.
- **Embedding an internal constant requires `unnamed_addr`.** Duplication is
  harmless only if the address is dead; otherwise it is the cJSON divergence
  class rotated from value identity onto address identity. Costs 18 of 208 lua
  functions, which demote to Tier 3.
- **Only slices a call site reads are written** — acceptance is strictly weaker
  than emission, and the gap shipped 19 orphan `.ll` files in the lua wrapper.

### Tier 1 un-parked: per-function `llvmcall` bitcode slicing (2026-07-22 → 07-25)

Tier 1 (`Base.llvmcall`) has been real but effectively parked: LTO embeds the
whole linked module *per call site*, which works for toy 1–2 function modules
and segfaults at library scale on Julia 1.12.6 (box2d3's 730 fns), so production
Hub configs set `[link] enable_lto = false` and everything fell back to `ccall`.
The fix is not a smaller module — it's a *different* module. A slice is
declarations-only: one function body, and every callee and global it reaches
left as a bare `declare`, resolved at JIT time against the `.so` the wrapper
already dlopen'd `RTLD_GLOBAL`. Size stops tracking library size and starts
tracking function size — `lua_gettop` goes 15.8 MB → 2.8 KB, and even
`lua_pcallk`/`luaL_openlibs` come out kilobyte-sized. Three pieces:

- **M1 — static promotion** (`_promote_statics_libllvm`, Builder/Compiler.jl).
  A slice can only bind a symbol that reaches the `.so`'s dynamic symbol table.
  Post-optimization, pre-codegen, every function or global that a slice may bind
  by `declare` but that cannot be dlsym'd is renamed to an exported
  `__rb_<lib>_<name>` with external linkage and default visibility, on the exact
  module that becomes both the `.so` and the slice source — one truth,
  bit-identical. Old→new map lands in `compilation_metadata.json` under
  `promoted_symbols`; `extract_symbols_from_binary` filters `__rb_*` so promoted
  statics never surface as wrappable API. This also kills the cJSON
  static-state divergence class by construction: there is exactly one copy of
  file-local mutable state, and Tier 1 and Tier 3 provably see it (the fixture
  writes through `dlsym` and reads back through the API, and inverse). Default
  on for the in-process C bucket; `[link] promote_statics = false` opts out.
- **M2 — the Slicer** (`src/IRGen/Slicer.jl`). `slice_library(abi_ll; targets,
  cache_dir)` parses the promoted module once and clones per target
  (`LLVMCloneModule`), then strips to declarations (`LLVMFunctionDeleteBody`,
  `LLVMSetInitializer2(gv, NULL)`), embedding internal constants — they have no
  symbol to bind and read-only data has no divergence class. Every slice is
  verified before it's returned. Anything it cannot slice *correctly* comes back
  as a refusal with a reason, never as silently-wrong IR: variadic target,
  `blockaddress` into a body being deleted, alias/ifunc, or an unpromoted
  module. Softer shapes surface as hazard flags for M3's gate
  (`:setjmp_family`, `:varargs_callee`, `:noinline`, `:weak`, `:inline_asm`,
  `:module_asm`). Content-hash cache under `<cache>/slices/`.
- **M3 — emission + dispatch gate** (`_tier1_slice_prepass`, Wrapper/C/
  GeneratorC.jl). New `[wrap.tier1] enable` (default off) runs the Slicer over
  every `is_c_lto_safe` non-varargs candidate, applies the policy
  (`max_slice_kb` = 64 as a tripwire rather than a tuning knob, `allow_setjmp`,
  `exclude`), writes `julia/slices/<mangled>.ll`, and routes accepted functions
  through `Base.llvmcall` on their slice. Non-accepted functions emit `ccall`
  exactly as before, and the wrapper carries a `TIER1_FUNCTIONS` registry of
  what actually got Tier 1.

**Slice symbol pre-flight** (`_tier1_preflight!`). An unresolved slice `declare`
does not raise: ORC prints `JIT session error: Symbols not found: [...]` and
then **blocks forever** on the first call — verified by killing a 180 s run at
the wall. So before any slice reaches disk, the pre-pass dlopens the `.so`
`RTLD_GLOBAL` and `dlsym(RTLD_DEFAULT, …)`-checks every name in
`SliceResult.declares` — the exact lookup ORC will perform. A miss demotes that
one function to `ccall` with a warning naming the symbol; a `.so` that won't
dlopen disables Tier 1 for the whole wrap rather than shipping unverified
slices. `declares` is recorded post-DCE (intrinsics excluded) and round-trips
through the slice cache. Converts "unresolved symbol → JIT deadlock" into a
clean fallback, same discipline as the macro-shim collision guard.

**Promotion covers hidden visibility, not just internal linkage.** The rule that
matters is "cannot reach the dynsym", and `default<O2>` runs no internalize
pass, so an external-linkage symbol marked hidden survives as `define hidden` /
`hidden constant`: invisible to `dlsym`, but read by the Slicer's boundary
policy as "a symbol exists" and bound by `declare`. Both halves of Lua's macro
vocabulary are this shape — `LUAI_FUNC` functions and `LUAI_DDEF` tables — and
the constant case additionally needed the const exemption narrowed to
*internal* constants only (`luaT_typenames_` cost four lua functions their
slices; `luaL_checktype` and `luaL_typeerror` regain Tier 1, while
`lua_typename`/`luaL_tolstring` stay out under the unrelated `Cstring` gate).
The hidden-const class was found by the new pre-flight, at lua scale, doing
exactly its job.

Gated by `test/test_static_promotion.jl` (69) and `test/test_slicer.jl` (127 +
22 at lua scale) over `test/slice_test/`, which now carries both hidden classes
(`st_hidden_scale` fn, `ST_HIDDEN_TABLE` const) as regression locks — reverting
either fix fails them, and reverting the promotion fix without the pre-flight
reproduces the deadlock. Live at scale on Hub lua: 227 slices accepted, 208
functions emitted Tier 1, zero demotions, wrapper exercised clean.

Remaining: M4 (perf characterization at scale — the M0 spike measured 0.4 ns vs
1.13 ns/call clobbered, and 0 ns in a pure loop via LICM through the FFI
boundary, but that is one function, not a library).

## v3.1.0 (2026-07-19)

### Introspection toolkit split into RepliBuildTooling.jl — breaking export change (2026-07-19)

The introspection & analysis subsystem (`Introspect`) moved out of the core into a
new companion package, [RepliBuildTooling.jl](https://github.com/obsidianjulua/RepliBuildTooling.jl),
the opt-in "extra" to the backend. It depends on RepliBuild (never the reverse) and
imports the five backend primitives it needs by name — `extract_symbols_from_binary`,
`extract_dwarf_return_types`, `execute`, `get_tool`, `with_llvm_env` (all already
public). The DAG engine and its renderer stay in core.

- **Core sheds five dependencies**, all Introspect-only: `BenchmarkTools` (a *dead*
  dep — declared, referenced nowhere), `CSV`, `DataFrames`, `Statistics`,
  `InteractiveUtils`. The backend's precompile path no longer pulls DataFrames/CSV.
- **Breaking — exports removed.** RepliBuild no longer exports the `Introspect`
  submodule or its API: `symbols`, `dwarf_info`, `disassemble`, `headers`, the Julia
  `code_*`/`analyze_*` functions, `llvm_ir`/`optimize_ir`/`run_passes`/…,
  `benchmark`/`benchmark_suite`/`track_allocations`, `export_json`/`export_csv`/
  `export_dataset`/`to_dataframe`, and the introspection result types. Migrate
  `RepliBuild.Introspect.foo(...)` → `using RepliBuildTooling; foo(...)`.
- **Docs:** the *Introspection Tools* page moved to the Tooling package; the core
  `architecture`/`internals`/`index` pages now point to it. `benchmarks.md` stays in
  core (it documents the core's zero-copy dialect) with its tool reference updated.
- `VERSION` const realigned to Project.toml (was drifting at `3.0.1` vs `3.0.2`);
  full CI suite green (409 tests) after the split.

### Wrappers are now application-grade: per-library JIT engines, precompilable wrappers (2026-07-19)

Dogfood pass: built a real Julia package (`RepliBuild-Hub/examples/BoxWorld`, a
physics sandbox on the box2d wrapper — Project.toml, ergonomic layer, 15-test
suite) instead of another verify script. Two production blockers surfaced
immediately; both fixed engine-side:

- **Per-library JIT engines.** `GLOBAL_JIT` was a single-engine singleton: the
  first wrapper's `__init__` won, every later `initialize_global_jit` silently
  no-opped, and the second library's ENTIRE Tier 2 died with a misleading
  "Symbol not found / complex C++ type" error (found live composing box2d +
  pugixml). JITManager now keeps one `LibraryEngine` per binary behind the
  existing lock-free symbol cache (thunk names are mangled-derived, unique
  across libraries; lookups search all engines). One library's init failure
  disables Tier 2 for that library only, and the missing-symbol error now
  names every engine searched plus any per-library init failures. Legacy
  single-engine fields mirror the first engine for compatibility. Pinned by
  `test/test_multilib_jit.jl` (devtests §13, 14/14) on the mi_test + vi_test
  wrappers.
- **Generated wrappers precompile inside packages.** Distinct C++ symbols can
  collapse to the same Julia name+signature (destructor D1/D2 pairs; overloads
  whose params all map to `::Any`). At script include() that's a last-wins
  warning — under package precompilation method overwriting is a hard ERROR,
  so no C++ wrapper could be vendored into a precompiled package. Both
  generators now deduplicate emitted definitions by dispatch signature,
  keeping the LAST (include()-identical semantics): box2d dropped 16
  duplicates, tinyxml2 59, pugixml 108 — all suites still green (13/13,
  11/11, 15/15). Also moved the C++ generator's stdout-unbuffering from
  module top level into `__init__` (top-level side effects run at PRECOMPILE
  time and never re-run at load in a precompiled package; the C generator
  already did this correctly).

New documentation page **"Using a Wrapper in Your Package"** (docs/src/
using-wrappers.md, wired into the manual) covering the vendoring layout, the
two-layer discipline (ABI layer vs ergonomic layer), precompilation rules,
the JIT lifecycle from a consumer's perspective, multi-library composition,
by-value handle conventions, finalizer-warming discipline, and the C++-isms
an app layer must encapsulate (ctor-only classes, header-inline defaults,
abstract-shape vtables) — all demonstrated live by BoxWorld.

Recorded findings for the ledger (not fixed here): ctor thunks are not
emitted for arg-taking constructors of factory-less classes (`b2World` needs
the raw-ccall pattern); header-inline ctors/accessors are unreachable by any
binding (defaults must be replicated at DWARF offsets — inherent, now
documented); planting compiler vtables for abstract-shape instances is
expert-level and could grow a generated helper.

## v3.0.1 (2026-07-18)

The inheritance-ABI + Tier-2-correctness release. The full C++ inheritance arc, shipped whole: non-virtual multiple inheritance, the vcall producer (overrides dispatch through the vtable), and virtual inheritance (dynamic vbase upcasts) — closing ledger entries open since 2026-05-29. On top of it, the Tier-2 ABI-correctness pass driven by pugixml: SysV small-struct register classification for `try_call`/`ffe_call` (≤16-byte struct returns/args no longer force sret), nested-packed-struct type inlining (the pugixml load segfault), and a JIT pre-flight type guard so an incompatible type degrades to "Tier 2 disabled" instead of killing the host process. Around those: the Tier-2 virtual-method thunk-routing fix (virtual instance methods were never callable through `invoke()`), the discover(force) user-intent TOML preservation fix (root cause of six weeks of silent stl_test red), the nested-type member-attribution parser fix (found wrapping box2d), the ingest honesty pass from the first outside-user report (issue #4), and the tinyxml2-era Tier-2 dispatch fixes. First C++ Hub package exercising all of it: box2d 2.4.1.

Verification state at release: CI 404, producers 26/26, invariants 10/10, templates 87/87, struct-ABI traces 15/15, mi_test 38/38, vi_test 33/33, stl_test 28/28, stress+c_test green, Hub tinyxml2 11/11, pugixml 13/13, box2d 15/15.

Sections below are ordered latest-first within the release.


### pugixml load segfault: nested packed structs, JIT pre-flight guard, SysV small-struct ABI (2026-07-18)

The pugixml wrapper SIGSEGV'd at module load inside `translateModuleToLLVMIR`
(`PtrLikeTypeInterface::getMemorySpace`) — uncatchable, killing the whole
process (docs/pugixml-jit-init-segfault.md). Root-caused via library-free
fixture (two hand-written structs + one thunk) and fixed three ways:

- **Nested packed structs (the crash).** A padding-free struct nested by value
  in a padded struct put its `!jlcs.c_struct` alias inside an `!llvm.struct`
  body; the type converter never rewrites inside already-legal LLVM struct
  bodies, so the foreign type survived lowering into LLVM-IR translation.
  `StructGen` now inlines the byte-identical `!llvm.struct<packed (…)>` literal
  instead of the alias (recursively) whenever a member's target is
  c_struct-classified. Not any of the suspected categories (function pointers,
  std:: members, system structs) — pure struct nesting, and tinyxml2 only
  dodged it by never nesting a padding-free struct by value.
- **JIT pre-flight guard.** `jlcs_create_jit_with_libs` walks all op, block-arg,
  and `llvm.func` signature types and refuses (null → catchable Julia error →
  "Tier 2 disabled" degradation) any module with a type failing
  `mlir::LLVM::isCompatibleType` — naming the type and op. A bad type can
  never again take down the host process at `ExecutionEngine::create`.
- **SysV small-struct return/arg ABI (found by the now-runnable pugixml
  verifier).** `try_call`/`ffe_call` lowering forced sret for EVERY packed
  struct return, but ≤16-byte aligned structs are register-class on x86-64 —
  native `pugi::xml_node::first_child()` returns `{void*}` in RAX, so the sret
  call shifted `this` into the sret slot and the thunk returned stack garbage
  (JIT code addresses as node handles). New `classifySysVStruct` classifies
  MEMORY (>16B or genuinely misaligned fields → sret/pointer, unchanged) vs
  register class (coerce one scalar per eightbyte: INTEGER→i64, SSE→f64,
  clang-style), applied to returns AND by-value args in both lowerings. This
  also fixes latent per-element splitting mismatches (`{int,int}` shares RAX;
  `{float,float}` shares XMM0) that LLVM's naive struct lowering gets wrong.

Pinned by `test/test_struct_abi.jl` (devtests §12): nesting fixture lowers+JITs,
guard throws catchably on the exact pre-fix crash IR, and the ABI matrix runs
against a REAL clang++-compiled callee (self-JIT'd callees share the JIT's own
convention and can't catch a mismatch). Verification: pugixml loads, its Hub
test passes 13/13 (first wrapper exercising 8-byte by-value handle returns);
regression sweep green — tinyxml2 11/11, templates 87/87, invariants 10/10,
producers 26/26, mi 38/38, vi 33/33, CI runtests full pass.

Still unbuilt (ledger): MEMORY-class by-value args keep their pre-existing
conventions (packed → raw pointer, non-packed → direct struct), neither of
which matches native stack-copy passing for trivially-copyable >16B structs —
no wrapper exercises that path yet.

### Ingest honesty pass (issue #4)

First outside-user report ([#4](https://github.com/obsidianjulua/RepliBuild.jl/issues/4)): ingesting a CMake-built C++ `.so` produced wrappers that don't parse, with no signal that C++ ingest was never supported. Ingest is a fallback, not a flagship feature — the docs oversold it and nothing guarded it. Now:

- **Guards at both entry paths**: `ingest(language=:cpp)` and `ingest_library` on a `language="cpp"` config warn loudly that the C++ API surface of an ingested binary is unsupported (dialect thunks require the source build; at best the `extern "C"` surface works) and point at the C-variant / source-build alternatives. `ingest` also validates `language ∈ (:c, :cpp)` and notes experimental status for `:c`.
- **README/docs de-oversell**: the pitch no longer claims "point it at a `.so`" as co-equal with the source build; the ingest section is labeled **EXPERIMENTAL, C only** with the real constraints (Tier-3 only, best-effort extraction, C++ unsupported); `why-replibuild.md`/`architecture.md` aligned; CLAUDE.md carries the status doctrine so docs edits don't re-inflate the claims.
- **New README section: "Using the generated wrapper"** — the `include` + `using .Module` pattern the issue explicitly asked for (docs described building wrappers but not using them).
- Fixed a latent v3.0.1 miss: `runtests.jl` hardcoded `VERSION == v"3.0.0"`; it now compares against `pkgversion(RepliBuild)` so version bumps can't desync it.

Remaining from #4 (not this pass): the C++ generator can still emit invalid identifiers for reference-carrying template type names (`&` survives `_sanitize_cpp_type_name`), and generation has no parse-gate — a generated wrapper should never fail `include` without a generation-time warning. Tracked for a generator-hardening pass.


### Nested-type member attribution fix (found wrapping box2d for the Hub)

Members declared AFTER a nested type definition inside a class silently vanished from extracted metadata: clang emits a nested enum/struct DIE between the member DIEs (at first reference — `Type m_type; float m_radius;` puts the `Type` enum's DIE, enumerators, and null terminator between the two members), and `Compiler.jl`'s flat `current_struct_context` flipped to the nested type for its children and never restored the enclosing class. Every subsequent member attributed to the enum and was dropped — box2d's `b2Shape::m_radius` was the live casualty.

Fix: **depth-aware parent attribution**. readelf DIE headers carry the tree depth (`<2><2331>:`), previously discarded; the parser now maintains a depth-indexed context map (`context_by_depth`), and member/enumerator/inheritance/template DIEs at depth d attribute to the type last seen at depth d−1, with `current_struct_context` as fallback. Reproduced library-free per the hub-wrap guard (`NestedEnumHolder` in the mi_test fixture — the enum-typed member must come FIRST or clang hoists the nested DIE past all members and the bug doesn't trigger), fixed, and pinned by mi_test verify (38/38). Generalization confirmed: c_test 70/70, vi_test 33/33, box2d re-wrap recovers `m_radius`.


### Virtual inheritance: dynamic vbase upcasts, diamond-proven

The last unbuilt piece of the inheritance ABI. A virtual base's offset is **not static** — a standalone `Left` and a `Left`-inside-`Diamond` place the shared `VBase` at different offsets, and only the object's vtable knows which (the vbase-offset entry below the vtable address point). The MI-era policy of detect-and-reject-loudly is replaced with actual support:

- **Extraction (both parsers):** the `DW_AT_data_member_location` on a virtual inheritance edge is a DWARF *expression* (`DW_OP_dup, deref, constu N, minus, deref, plus` = "this + \*(vptr − N)"), not a constant. Both parsers now parse it into `vbase_vtable_offset = −N` (readelf and llvm-dwarfdump renderings pinned empirically). Fixed in passing: the readelf constant-regex previously matched the "7" of "`7 byte block:`" on virtual edges — a bogus static offset 7, latent because consumers gated on `virtual=true`.
- **Wrapper: dynamic `<Derived>_as_<VBase>` upcasts.** The helper reads the object's vptr and the vbase-offset entry at runtime: `p + *(vptr + vboff)`. The *same* helper is correct for every dynamic type — the vi_test canary shows `Left_as_VBase` resolving +16 on a standalone `Left` and +32 on a Diamond-backed one. Transitive virtual bases compose (Diamond has no direct `VBase` edge in DWARF; `Diamond_as_VBase` static-adjusts to `Left` then goes dynamic). Non-virtual MI upcasts unchanged.
- **`jlcs.type_info` gained a virtual-base table**: `vbaseNames`/`vbaseVtableOffsets` paired ArrayAttrs carrying the vtable-relative coordinate (virtual bases never appear in the static `baseNames`/`baseOffsets` table); verifier extended for the new pair. The old omit-everything-and-warn policy is gone.
- **No dialect lowering changes needed** — the ledger predicted "vtable-resident offset reads in the dialect lowering", but the class-local-coordinates + caller-side-upcast architecture means the dynamic read lives in the Julia wrapper and everything else composes: the vcall producer needed **zero changes** for vbase-declared methods, overrides of vbase methods re-home into the derived primary vtable exactly like regular MI (empirically: `Diamond::tag` slot 3), and complete-object ctors/dtors (C1/D1, already preferred by the RAII resolver) handle vbase construction.
- Layout flattening still (correctly, by design) skips vbase members — their offsets are dynamic; access goes through the upcast + the base's own accessors.

Proven live in `test/vi_test/` (diamond fixture, wired into devtests, **33/33**): the 16-vs-32 same-helper canary; all three views of a Diamond (`Diamond_as_VBase`, `Left_as_VBase`, `Right_as_VBase∘Diamond_as_Right`) resolve the ONE shared `VBase` (single-copy proof, including tail-padding reuse `d@28` extracted faithfully); `VBase_tag` through the vbase vtable dispatches `Diamond`'s override (1007) from a pointer whose caller has zero derived-type knowledge, while the standalone `Left` gets `VBase::tag` (7) from the identical call; polymorphic delete through `Left*` destroys the Diamond. Dialect-level vbase table parse/verify in templates §8d (**87/87**).

Regression state: CI 404, producers 26/26, invariants 10/10, templates 87/87, mi_test 31/31, vi_test 33/33, stl_test 28/28.

### stl_test regression fixed: discover(force) no longer destroys user-intent TOML config

The KNOWN RED flagged below is closed, and the wrapper generator was never broken. Root cause: `discover(force=true)` regenerates `replibuild.toml` from scratch and `generate_config` emits the user-intent keys empty — so forced re-discovery silently destroyed `[types].templates`, killing the instantiation stub → DWARF → STL wrapper chain. Broken since `4117a8e` (2026-06-02) made devtests always force-rediscover fixtures. Full narrative: `docs/updates/2026-07-17-stl-test-regression.md`.

- **`discover` now preserves user-intent TOML keys across forced re-discovery** (`Discovery.PRESERVED_TOML_KEYS`: `[types].templates`/`template_headers`, `[wrap].varargs`/`macros`/`shim_headers`/`cstring_owned`). Regenerated non-empty values win; empty/absent slots get the preserved value; a `preserved: …` line reports what carried over. This was a systemic footgun for any user project with hand-curated wrap config, not just fixtures.
- **devtests seeds curated fixture config** (`CURATED_FIXTURE_CONFIG`, applied between discover and build) so fresh clones — where the gitignored TOML doesn't exist yet — are deterministic.
- New CI guard `test/test_toml_preservation.jl` (21 tests). Live proof both ways: fresh-clone seeding path and preservation-only re-discovery path each yield all 7 `create_std_*` factories and stl_test verify **28/28**. CI total now **404**.

### vcall producer: virtual methods dispatch through the vtable (overrides honored)

`jlcs.vcall` moves from "exercised only by hand-written test IR" to **emitted by the codegen pipeline** — the first production consumer of the op, built directly on the MI groundwork below. Wrapper Tier-2 calls to virtual instance methods previously direct-called the mangled symbol (`p->Base2::get_b()` static semantics — overrides ignored); their thunks now read the vptr, index the slot, and call indirectly, so **a base-class wrapper invoked on a derived object reaches the override**.

- **Dispatch coordinates are class-local, universally** — an empirically pinned Itanium/DWARF fact (dwarfdump, clang, 2026-07-17): `DW_AT_vtable_elem_location` is the slot in the *declaring* class's own primary vtable, and Itanium re-homes overrides of non-primary-base methods into the derived class's primary vtable (fixture: `Base2::get_b` slot 2 in Base2; the `Derived::get_b` override slot 3 in *Derived's* vtable, after the dtor pair and `get_a`). Since every `ClassName_method` wrapper takes a ClassName-relative `this`, the producer always emits `vtable_offset = vptr offset (0), this_offset = 0, slot = method's own slot` — MI correctness comes from the caller-side upcast (`as_Base2`) plus the this-adjusting thunks the compiler already planted in secondary vtables. No introducer-walk needed.
- **`jlcs.vcall` gained `may_throw`** (UnitAttr, absent = plain indirect call, pre-existing lowering unchanged). When present, the lowering emits an **indirect invoke + landing pad** with the same sentinel-continue EH model as `try_call` (`__cxa_begin_catch` → `jlcs_catch_current_exception` → `__cxa_end_catch`, zero-sentinel result), personality installed on the parent function. Built with the ODS indirect-invoke builder (null callee + `var_callee_type`), steering clear of the historical hand-rolled-operandSegmentSizes SIGSEGV. The producer sets it under the same `may_throw && !noexcept` rule as `try_call`.
- **Producer gating**: `generate_jlcs_ir` builds a mangled-symbol → (class, slot, vptr-offset) table from DWARF vtable info; FunctionGen swaps the direct call for `jlcs.vcall` only for instance methods with scalar/pointer signatures (the vcall lowering does no sret/packed coercion — struct-shaped signatures keep the direct-call path). **Destructors are excluded by design**: `Managed` finalizers and the scope-RAII producer require exact-class destructor calls, not dynamic dispatch.
- Proven live in `test/mi_test/` (31/31): `Base2_get_b` on an upcast `Derived` returns the override's value (1222, not the base's 222) through the secondary vtable's adjusting thunk; a C++-side `Base2*`-that-is-really-`Derived` (caller has zero derived-type knowledge) dispatches the override; mutation through a non-overridden virtual composes with override reads; non-virtual methods keep static semantics (the wrong-`this` canary pins unchanged); polymorphic deletion through the base pointer works. Dialect-level EH path JIT-proven in templates §8c (84/84): emitted LLVM carries `invoke`/`landingpad`/personality and dispatch+`this`-adjustment behave identically under it.

**Known issue (pre-existing, unrelated — bisected to before this work):** `test/stl_test` wrapper generation silently omits the STL factory section (`create_std_vector_int` etc. missing; verify errors 6/8). Reproduces on a pristine tree at the previous commit. **Resolved the same day — see the stl_test section above** (config destruction in discover, not codegen).

Regression state: CI 383, producers 26/26, invariants 10/10, templates **84/84**, mi_test **31/31**, stress_test + c_test green (stl_test red for the pre-existing reason above).

### Multiple-inheritance ABI: dialect, extraction, layout, upcasts

Non-virtual multiple inheritance is now modeled end-to-end ("Not Yet Built" ledger entry since 2026-05-29; closed 2026-07-17). Virtual inheritance remains unbuilt and is now *detected and rejected loudly* at every consumer instead of silently mis-handled.

**Dialect** (rebuilt against MLIR 22.1.6):

- **`jlcs.vcall` gained `this_offset`** (I64, default 0 — all pre-MI IR keeps its exact semantics). The lowering GEPs `args[0]` by `this_offset` bytes before the indirect call, so a method dispatched through a non-primary base receives a pointer to *its base subobject*, matching how secondary-vtable entries are compiled under Itanium. `vtable_offset` stays relative to the original pointer (reads the secondary vptr as before); both offsets equal the base subobject offset in the standard secondary-base case. Previously the vtable was read from the right offset but `this` was passed unadjusted — every secondary-base virtual call read the primary base's data.
- **`jlcs.type_info` gained a base table**: paired `baseNames`/`baseOffsets` ArrayAttrs (attr-dict, default empty — old IR parses unchanged) recording each base class and its static subobject offset. `superType` stays as the primary base for single-inheritance consumers.
- **Verifiers on both** (`VirtualCallOp::verify`, `TypeInfoOp::verify`): vcall requires the object-pointer operand; type_info rejects base-table arity mismatches and wrong element kinds — same idiom as the scope/marshal_arg verifiers.
- JIT-executed proof in `test_mlir_templates.jl` §8b against a hand-rolled two-vtable MI object: secondary-base dispatch with `this_offset = 16` reads the secondary base's member (222), the pinned pre-fix semantics (`this_offset` omitted) observably read the primary base's member (111) through the same vtable slot, and mutation through the secondary base lands at the right byte. Templates suite 56 → **71/71**.

**Extraction** (both DWARF parsers): `DW_AT_data_member_location` on `DW_TAG_inheritance` — the base subobject offset, previously dropped by both parsers (every base silently recorded at offset 0) — and `DW_AT_virtuality` (virtual-base flag) are now captured. `Compiler.jl`'s metadata gains `"offset"`/`"virtual"` per base and sorts `base_classes` by subobject offset (Dict iteration order was nondeterministic); `DWARFParser.ClassInfo` gains parallel `base_offsets`/`virtual_bases` vectors (positional 6-arg construction still works via a compat constructor).

**Consumers**:

- `JLCSIRGenerator.generate_type_info_ir` emits the base table (omitted with a loud warning for virtual-inheritance classes — recording a static offset for a vtable-resident quantity would be a lie).
- `GeneratorCpp.flatten_struct_members` rebases base-class member offsets by the base subobject offset when flattening derived layouts (previously base-relative offsets were used raw — correct only while every base sat at offset 0), including DWARF4 `data_bit_offset` bitfield rebasing; same-named members from different bases get deterministic collision renames. Virtual bases are skipped loudly.
- **`<Derived>_as_<Base>` upcast helpers** are emitted for every class with a non-zero-offset base: `Derived_as_Base2(obj)` applies the static Itanium adjustment (accepts raw `Ptr` or any `.handle` wrapper). This is what makes calling a secondary base's methods on a derived object *correct* — the method wrappers take base-relative `this`.

**Tier-2 virtual-method thunk routing fix** (pre-existing, exposed by the MI fixture — the first test to ever call a *virtual* instance method through the wrapper's Tier-2 path): generated wrappers dispatch via `JITManager.invoke("_mlir_ciface_<mangled>_thunk", …)`, but `generate_jlcs_ir` routed virtual methods to the legacy vmethod-IR pass, which emits `thunk_<mangled>` direct-call wrappers **nothing ever looks up** — every virtual instance method was uncallable through `invoke()` (`Symbol not found`). Virtual methods the wrapper's thunk manifest declares are now routed through the FunctionGen ciface pass like any other method. Note the resulting call has statically-named-class semantics (`p->Base2::get_b()`); override-honoring dispatch through the vtable is the future vcall producer, now unblocked by `this_offset` + the base table.

Live-verified end-to-end on a compiler-laid-out two-base fixture (`test/mi_test/`, wired into devtests): metadata carries `Base1@0`/`Base2@16` (with `extra` at `0x1c` — Itanium tail-padding reuse, extracted correctly), type_info base table parses verifier-clean, `Derived_as_Base2` == +16, and live calls prove the layout — primary-base call unadjusted, secondary-base non-virtual `double_b` returns 444 via the upcast (and the pinned wrong-`this` call observably returns 2×`a`), virtual `get_b` through the newly-routed Tier-2 thunk returns 222, mutation through `Base2` observed via `Derived::get_sum`. `verify.jl` 27/27.

Regression state: CI 383, producers 26/26, invariants 10/10, templates 71/71, mi_test 27/27, stress_test + c_test full pipeline green.

### Tier-2 C++ dispatch fixes (found live rebuilding tinyxml2)

Clean-rebuilding the tinyxml2 Hub package end-to-end surfaced three real defects in the C++ JIT dispatch path — none had a covering test because no Tier-2 wrapper had been driven through a full construct→call→destruct cycle with these argument/return shapes:

- **Enum-by-value returns crashed** (`XMLDocument::Parse → XMLError`). The C++ generator resolved an enum return (DWARF key `__enum__X`) to a single-member struct `!llvm.struct<"X",(i32)>`; MLIR's `emit_c_interface` then used the **sret** convention (`void ciface(T* sret, void** args)`), but the Julia side calls the `@enum` back as a scalar (`T ciface(void** args)`) — the args pointer landed in the sret slot and the call dereferenced garbage. `ir_gen/FunctionGen.jl` now lowers enum returns to their bare underlying integer (returns by value, ABI-identical to the `@enum`); `GeneratorCpp.jl`'s `Any`-return resolution checks `__enum__` before the struct branches so the concrete `@enum` type reaches `invoke`.
- **`String` arguments to JIT thunks crashed.** `JITManager.invoke` packed `Ref(::String)`, handing the callee a pointer to the String *object* rather than its bytes — segfault on first dereference inside the C++ function. Now marshals `Ref(pointer(str))` with the String GC-preserved across the call, for both the value- and void-returning `invoke` variants.
- **Unresolved `Any` return now fails loudly.** `_invoke_call(::Type{Any}, …)` used to take the struct-sret path with `Ref{Any}()` (an undefined reference the JIT scribbled into → `UndefRefError`/corruption). It now `error()`s with the actual cause (return type unmapped — stale wrapper or missing DWARF mapping).

Live-verified: tinyxml2 rebuilt from cleared caches, then construct (placement `XMLDocument` ctor thunk) → `Parse` (`XML_SUCCESS`) → `FirstChildElement`/`GetText` (reads "42", "hello hub") → `SetText` → non-deleting dtor thunk, all through Tier-2 MLIR dispatch. Regression state unchanged: dialect templates 56/56, invariants 10/10, producers 26/26, CI 383.


### DWARF-driven producers for the JLCS RAII and strided-array ops

The two producer-less op families in the dialect ("Not Yet Built" ledger since 2026-05-29) now have production emitters, verified executing through the real MLIR JIT (`test/test_jlcs_producers.jl`, 26/26, devtests §11):

**Scope-RAII producer** (`ir_gen/FunctionGen.jl` + `JLCSIRGenerator._collect_class_raii`). Per-class destructor (D1-preferred) and copy-constructor (C1-preferred, `(const T&)` signature) symbols are resolved from DWARF metadata once per wrap. Three effects:

- `jlcs.type_info` now carries the resolved `destructorName` (was always `""`).
- **By-value params of classes with an emitted destructor are non-trivial for the purposes of calls under the Itanium C++ ABI — the callee expects a POINTER to a caller-owned temporary.** The thunk generator previously passed such classes as raw bits per SysV classification, a silent miscompile. Thunks now alloca a temporary, copy-construct it inside a `jlcs.scope` (`jlcs.ctor_call` with the copy ctor when resolvable, byte-copy when the copy is trivial), pass its address, and destruct it at scope exit — reverse order for multiple params, arity co-generated with the managed-pointer list. `try_call`'s sentinel-continue EH model means the normal path is the only path, so scope-exit destructor coverage is total.
- Symbol presence is the gate (a trivial destructor is never emitted as a symbol), so trivially-copyable classes keep their existing by-value path unchanged.

**Array-view producer** (`ir_gen/ArrayViewGen.jl`, new). Every fixed-size primitive array struct member (`double vals[4]`, `int32_t ids[16]`, …) gets a zero-copy get/set thunk pair that materializes an `ArrayView` descriptor (data/dims/strides/rank) over the member in place and accesses elements through `jlcs.load_array_element`/`store_array_element`. Rank 1 today; the descriptor already carries what bounds-checking and rank ≥ 2 need. This is also the first time these ops have ever been *executed* (the invariants suite only proved parse+lower) — they run correctly.

Remaining wiring (ledger): `GeneratorCpp.jl` does not yet emit user-facing Julia accessors calling the array thunks; multi-dimensional members are skipped.

Also recorded: `StructGen.is_struct_packed` classifies any padding-free struct as "packed" (`sum(sizes) == byte_size`), sending aligned no-padding structs down the `marshal_arg` path unnecessarily — benign but wasteful; the scope-RAII gate deliberately takes precedence over it.

### First JLCS op verifiers: `jlcs.scope` + `jlcs.marshal_arg`

The dialect's two known lowering segfaults are now parse-time diagnostics. `ScopeOp::verify()` rejects managed_ptrs/destructors arity mismatches (the old crash: `emitDestructors` indexed `managedPtrs` by destructor position and walked off the end) and non-symbol destructor entries; `MarshalArgOp::verify()` rejects memberTypes/juliaOffsets arity mismatches (the field loop indexed offsets by member position) and wrong element kinds. Malformed IR that used to SIGSEGV inside `translateModuleToLLVMIR`-adjacent lowering now fails `parse_module` with a real diagnostic.

`test/test_jlcs_invariants.jl` is fully green for the first time — **10/10, zero `@test_broken`** (both A2/B2 probes flipped from "expected crash" to asserting `:parse` rejection). The producer suite doubles as the positive control: production-emitted scope/marshal IR passes verification (26/26). Dialect rebuilt against system MLIR 22.1.6, templates 56/56.

The remaining ops (`vcall`, `type_info`, `ffe_call`/`try_call`, field/array ops) stay verifier-less — no known crash paths — tracked in the ledger to grow verifiers as their producers mature.

Regression state: dialect templates 56/56, invariants **10/10 (no test_broken)**, CI suite 383, producers 26/26.

## v3.0.0

C-generator audit release (2026-07-10). Ownership and ABI edges of the ergonomic layer are closed: the struct-by-value convenience footgun is removed, variadic calls are formally correct on x86-64 SysV, `char*` returns get one ownership-aware policy (`[wrap.cstring_owned]`) plus raw `_ptr` variants, macro shims survive `-fvisibility=hidden`, two silent-corruption edges are trapped or fixed (misaligned ≤16B blob params, bitfield tail overrun), and the registry build cache stops serving wrappers generated by outdated codegen.

**Registry note:** the last version registered in General is **v2.5.7**. Internal versions v2.5.8 and v2.5.9 were never registered — their changes ship as part of this release (their sections below stand as historical detail). The version jumps to 3.0.0 because the generated-wrapper API changes shape (see below), and semver puts breaking changes in the major number.

### Breaking changes since v2.5.7 (last registered version)

Generated-wrapper API — wrappers regenerate automatically on the next `use()`/`wrap()` (the cache is fingerprinted, below), but *calling code* may need updates:

- **Struct-by-value convenience overloads are gone** (C and C++). `f(unsafe_load(p))` patterns must pass the pointer or a `Ref` instead — every such call was UB-adjacent (the callee saw a pointer to a temporary copy; frees and stores corrupted memory, crash-proven on `cJSON_Delete`).
- **`char*` returns are `Union{String,Nothing}` instead of `String`-or-throw.** NULL now returns `nothing`; code relying on the old "returned NULL pointer" error must check `=== nothing`. Every such function gains an exported raw `<name>_ptr` variant (additive).
- **Nested-member structs resolve to named fields** instead of one `_data::NTuple` blob (v2.5.8). Code reaching into `x._data` on affected types must switch to the named fields; documented accessors are unaffected.
- **Multi-byte bitfield accessors changed shape:** getters return the smallest `UInt` covering `bit_size` (previously sized by offset+width span); setters accept negative integers with wrapping semantics (previously `InexactError`).
- **Globals with unresolvable DWARF types no longer get a value getter** — only `<name>_ptr()::Ptr{Cvoid}`. The old getter read memory as a boxed Julia pointer (garbage or crash).
- **Misaligned ≤16B opaque-blob params by value now throw an ABI trap** instead of silently corrupting arguments (float-bearing blobs already trapped since v2.5.8; this closes the all-integer packed case).

Programmatic API:

- **`WrapConfig` gained a positional field** `cstring_owned::Dict{String,String}` (before `dag`) — code constructing `WrapConfig` positionally must add it. TOML users are unaffected.

Behavioral (same signatures, corrected semantics):

- Vararg wrappers lower as true variadic calls (`@ccall` semicolon form) — float varargs no longer depend on leftover AL.
- `use()` cache keys include the generator fingerprint: every registered package rebuilds once after upgrading RepliBuild.
- Wrappers resolve their library sibling-first via `@__DIR__`; macro shims are pinned to default visibility (so `[wrap.macros]` works under `-fvisibility=hidden`).

New TOML surface (additive): `[wrap.cstring_owned]` — `func = "free_symbol"` declares a malloc'd `char*` return; the wrapper frees it through that symbol after copying.

### Struct-by-value convenience overloads removed (double-free footgun)

Both wrapper generators (`GeneratorC.jl`, `GeneratorCpp.jl` — the block was duplicated verbatim) emitted a "convenience" overload for every function with a `Ptr{Struct}` parameter: `f(x::MyStruct)` taking the struct **by value** and passing `Ref(local copy)` to the ccall. For any C function that frees, mutates-and-retains, or stores that pointer, this is undefined behavior — the callee receives a pointer into a temporary Julia-owned copy. Crash-proven 2026-07-10: the generated `cJSON_Delete(item::cJSON)` overload aborts with glibc `double free or corruption`, because `cJSON_Delete` calls `free()` on Julia GC memory. Retaining functions (e.g. `cJSON_AddItemToArray`, which stores the pointer into the array) corrupt silently instead of aborting — worse.

The overload class is **removed entirely** rather than gated: ownership is not recoverable from DWARF, so any `delete/free/destroy`-style name blocklist is guaranteed incomplete (a store-the-pointer function like `AddItemToArray` matches no such pattern). Ergonomics loss is negligible — the base wrapper's pointer params are `::Any` and already accept `Ref(x)`, pointers, and (for arrays) `Vector`s directly.

Survivors, pinned by test: the `Vector{T}` convenience overload for input-array params (`Ptr{Cdouble}` etc. under `GC.@preserve`) stays, and its `Cstring` returns follow the base wrapper's policy (see *Cstring return policy* below) instead of leaking a raw `Cstring`. The surviving path also gains the base wrapper's struct-return sentinel guard on the C++ side (previously it emitted the boxed-`Any` ccall return, a latent segfault).

Guarded by `test/test_convenience_overloads.jl` + `test/convenience_overload_test/` (devtests §10): a library-free fixture with a `free()`-taking `grip_free(Grip*)` traces compile → DWARF → wrap in a subprocess and asserts no by-value method exists, a by-value call refuses loudly (MethodError, never reaching `free()`), the pointer lifecycle round-trips, and the Vector path survives with `String`-aligned `Cstring` returns.

**Upgrade note:** code that called the by-value overloads (`f(unsafe_load(p))` patterns) must pass the pointer or a `Ref` instead — every such call site was UB-adjacent even when it appeared to work (the callee saw a copy, so mutations were dropped and stores/frees corrupted).

### Variadic call ABI (`generate_vararg_wrappers`)

Typed vararg overloads — and the fixed-args base wrapper — called variadic C functions through a **flat non-variadic ccall type tuple**; the code comment claimed a "Vararg marker for proper ABI" but none was ever emitted. On x86-64 SysV the callee's `va_start` prologue gates its XMM0–7 spill on AL, and only a variadic call site sets AL: int/pointer varargs worked de facto, but **float varargs (`sqlite3_mprintf_Cdouble`, gzprintf's Cdouble overload, …) only read correctly when leftover AL happened to be nonzero**. A live probe passing proved nothing — the failure is nondeterministic by construction.

All vararg wrappers now emit the `@ccall` semicolon form, `@ccall LIBRARY_PATH.var"sym"(fixed::T…; va_1::Cdouble)::Ret`, which lowers to a true variadic foreigncall: the callee is declared variadic in LLVM IR (`call i32 (ptr, ...)`) and the backend emits the AL setup (`movb $N, %al` observed in `code_native`). The base wrapper keeps a trailing `;` with zero varargs — the callee is still variadic, so AL must be set (to the count of vector registers used by the *fixed* args) even then. `var"…"` hardens the symbol position against keyword-shaped C identifiers. Per-arg vararg types are preserved (the old tuple form couldn't have expressed heterogeneous varargs correctly anyway).

Fixed in passing: the `"varargs..."` placeholder skip compared the *sanitized* param name (which mangles to `varargs_`), so it never matched — metadata paths that include the placeholder leaked `varargs_::` into generated signatures. The raw name is checked now.

Verified: a variadic C fixture built through the full pipeline — generated overload IR shows the variadic callee, float/int/zero-vararg calls return correct values. Regression: `test/test_varargs_emission.jl` pins the emission strings and the macro-expansion property (`Expr(:cconv, _, nreq)` with `nreq > 0` = variadic; the bug was `nreq == 0`).

### Registry build cache: generator fingerprint in `hash_config`

`hash_config` hashed TOML + sources + headers + *project* git HEAD but **not RepliBuild itself**, so `use()` served cached wrappers from old generators forever — observed: May 3/May 31 pre-v2.5.8 wrappers still live in `~/.replibuild/builds`, one of which crash-loads because Tier-1 `llvmcall` was baked in at lua scale. The hash now mixes in `_generator_fingerprint()` — package version **plus RepliBuild's own git HEAD** (dev checkouts move per commit; the version alone demonstrably doesn't get bumped every release). Every pre-existing cache entry misses once and rebuilds with current codegen on next `use()`; stale entries are orphaned, not deleted.

### Wrapper library resolution: sibling-first, baked path as fallback

Generated wrappers baked an absolute `LIBRARY_PATH` (for registry builds: into the shared `~/.replibuild/registry/julia/`), which the next build of any package overwrites — stranding every cached wrapper in `~/.replibuild/builds/<hash>/` even though each per-hash dir holds its own `.so` copy that the wrapper ignored. C and C++ wrappers now resolve the library **next to their own file first** (`joinpath(@__DIR__, basename(baked))`) and fall back to the baked absolute path; same for `THUNKS_LIBRARY_PATH`. Verified: renaming the baked `.so` away and reloading the cached wrapper works — the sibling copy wins.

### Cstring return policy: NULL → `nothing`, `[wrap.cstring_owned]`, raw `_ptr` variants

`char*`-returning wrappers previously converted via `unsafe_string` and **threw on NULL** — but a NULL `char*` is a value in C APIs (`cJSON_GetErrorPtr` before any error, `sqlite3_column_text` on a NULL column), not an exception. Worse, for functions returning **malloc'd** buffers (`cJSON_Print`, `sqlite3_mprintf`) the pointer was dropped after copying — an unfixable leak per call, since the caller never saw the pointer to free it.

The policy is now defined once (`_cstring_policy_lines` in `Wrapper/Utils.jl`) and spliced into **every** emission site — base wrappers, the surviving array-convenience overloads, vararg base + typed overloads, C and C++ generators — so it cannot drift between sites again:

- Return type is `Union{String,Nothing}`: NULL → `nothing`, else a copied `String`.
- **Ownership is declared in the TOML**, not guessed: `[wrap.cstring_owned]` maps a function to its library's deallocator (`cJSON_Print = "cJSON_free"`), and the wrapper frees the C buffer through that symbol after copying. Ownership of a returned `char*` is not recoverable from DWARF — same law as the convenience-overload removal, resolved the same way the varargs gap is: per-library facts live in the TOML.
- Every `Cstring`-returning function also gets an exported **`<name>_ptr` raw variant** (same args, returns the `Cstring` unchanged, no copy, no NULL check, never freed) for lifetime-sensitive callers and owned returns without a declared deallocator.

**Upgrade note:** call sites relying on the NULL throw must check `=== nothing`; docstrings now show `Union{String,Nothing}`.

### Macro shims pinned to default visibility

`[wrap.macros]` shims (`replibuild_shim_<NAME>` in the generated `replibuild_shims.c`) carried default attributes, so a project built with `-fvisibility=hidden` turned every shim **local** in the `.so` — and since the wrapper's function list comes from `nm -g --defined-only`, all declared macros silently vanished from the module. Live config hitting this: box2d3 (4 `[wrap.macros]` entries + `-fvisibility=hidden`). Shims are now emitted `__attribute__((used, visibility("default")))` — `used` additionally survives LTO internalization.

### ABI trap for misaligned ≤16B blob params by value

A packed struct with a misaligned member is MEMORY class under SysV **even at ≤16 bytes** — passed on the stack — while its opaque `NTuple{N,UInt8}` blob image classifies INTEGER and travels in registers. A by-value crossing of such a param silently fed the callee garbage; the existing guard only trapped the float-bearing (SSE-class) case, and `is_c_lto_safe` only gates *returns* (returns were already correct via the explicit-sret branch). The `blob_abi_offenders` param scan now also traps ≤16B blob params with any misaligned member, regardless of float content. Aligned all-integer blobs (INTEGER on both views) and >16B blobs (MEMORY on both views) remain callable, as before.

### Bitfield multi-byte accessors: exact byte-span assembly

Multi-byte bitfield getters/setters loaded a power-of-2 container (`UInt16/32/64`) at the field's byte offset — which can overhang the struct tail when the container is wider than the spanned bytes (e.g. a 17-bit field starting in the struct's last 3 bytes). The getter read out of bounds; the **setter wrote out of bounds into a heap Vector**. Accessors now assemble exactly `ceil((bit_offset_in_byte + bit_size)/8)` bytes with plain tuple indexing (no pointers), clamped to the DWARF `byte_size` with a generation-time warning on inconsistent DWARF. Setters also accept negative values via wrapping conversion (`v % UIntN`) instead of throwing `InexactError`.

### C generator cleanups

- **Dead packed-struct branch removed** (~50 lines): every `!layout_verified` struct with positive `byte_size` already became an opaque blob in the preceding branch, so the packed detection could never be reached. A comment marks the invariant.
- **Unresolved-type globals fail safe:** a global whose DWARF type didn't resolve emitted `cglobal(..., Any)` + `unsafe_load` — reading memory as a boxed Julia pointer (garbage or crash). Such globals now get only a `<name>_ptr()::Ptr{Cvoid}` accessor; the value getter is emitted only for clean, resolved types.
- **Callback docs no longer guess:** when fuzzy name-matching found no `[function_pointer_typedefs]` candidate, the docstring fell back to **the first typedef in the table** — documenting an arbitrary `@cfunction` signature users would build crashing callbacks from. No positive match now means the DWARF signature or "signature unknown", never a guess.

### Version markers aligned

`Project.toml` (stale at 2.5.8), `RepliBuild.VERSION` (stale at 2.5.7), and the `runtests.jl` pin had drifted three ways; all now say 3.0.0. The fingerprint reads `Project.toml` via `pkgversion`, so keeping it bumped now has teeth.

## v2.5.9

Dialect fix for C++ virtual dispatch: `jlcs.vcall` now translates all the way to LLVM IR instead of segfaulting at emit.

### `jlcs.vcall` emit crash (operandSegmentSizes)

`jlcs.vcall` *lowered* cleanly (the conversion pass returned success), but emitting the result — `emit_llvmir`, and therefore `emit_object`, which calls it first — **SIGSEGV'd inside `translateModuleToLLVMIR`** (`OperandRange::split` → `DenseArrayAttr::getSize`). `VirtualCallOpLowering` hand-built the indirect `llvm.call` via a raw `OperationState` and set `operandSegmentSizes = {1, nArgs, 0}` — a **3-entry** array. But `llvm.call` carries `AttrSizedOperandSegments` with **two** operand groups (`callee_operands`, `op_bundle_operands`); for an indirect call the callee pointer is the *first element of `callee_operands`*, so the correct value is `{1 + nArgs, 0}`. It also omitted `var_callee_type`. During translation the 3-entry array was split against a 2-segment op and walked off the end.

The lowering now uses the dedicated indirect-call builder `CallOp(LLVMFunctionType, ValueRange)`, which sets `operandSegmentSizes` and `var_callee_type` correctly. Value- and void-returning calls both emit; the indirect call comes out as `call … %slot(ptr %this, …)`.

**Scope / why this was latent:** no production producer emits `jlcs.vcall` — `generate_virtual_method_ir` resolves each virtual method to a *direct* `llvm.call @<mangled>` from DWARF vtable data, so the C++ AOT thunk path never hit this code. The op is exercised only by hand-written IR, and the existing `vcall` tests stopped at parse+lower (the prior code comment even claimed the AOT path "works"). So this was a real but off-production-path defect in a test-only op. It was **not** version skew: verified against system LLVM/MLIR 22.1.6 with a library-free minimal fixture, and a control op (`scope`) emits through the identical translator in the same dual-LLVM process.

Guarded by a new emit regression in `test/test_mlir_templates.jl` §8 (value + void): lower → `emit_llvmir` → assert the indirect call is present. Unblocks — but does not implement — the multiple-inheritance `this`-adjustment (a secondary-base `vcall` still passes `this` unadjusted; tracked under "Not Yet Built").

## v2.5.8

ABI-correctness release for the C path. Headline: structs with struct-typed members now resolve to named Julia fields instead of opaque byte blobs, closing a silent by-value miscompile. Plus C-wrapper ergonomics, a library-free ABI trace test, and verified compatibility with system LLVM/MLIR 22.1.6.

### Nested-Struct Member Resolution (C path)

The C generator emitted an opaque `_data::NTuple{N,UInt8}` byte blob for **any** struct with a struct-typed member — even when every member was itself a resolved type. For a struct ≤16 bytes whose members are floats, that byte image misclassifies under the x86-64 SysV ABI: the real struct travels in SSE registers (XMM), the byte blob claims INTEGER registers. Consequence when such a struct crossed `ccall` **by value**: returns came back as garbage (register noise, e.g. `1e-13`), and arguments fed the callee garbage — which in practice aborted the process (e.g. Box2D's own `b2IsValidAABB` assert → SIGILL). On box2d3 this was 58 of 664 symbols (the geometry/query cluster: `b2Body_GetTransform`, `b2Body_ComputeAABB`, `b2Body_GetMassData`, `b2World_OverlapAABB`, the `b2Compute*`/`b2Collide*` families).

`GeneratorC.jl` now runs an **exact-layout proof** before falling back to a blob:

- Every member is typed with a Julia field of exactly known `(size, alignment)` — primitives, pointers, enums, `NTuple{N,·}`, and structs already emitted with verified named fields (topological emission order guarantees member-before-container).
- The emitter then **proves** Julia's natural layout (explicit align-1 `_pad_N` fillers across DWARF offset gaps + natural field alignment) reproduces every DWARF member offset *and* the DWARF total `byte_size`.
- Proof passes → named fields, and the struct is registered as eligible to be an inline member of later structs. Any doubt → keep the opaque blob.

**Why:** the root cause was a member-resolution bailout, not the ABI classifier — `b2Vec2`/`b2Rot` resolved fine, the generator just refused to compose them. The proof is the safety boundary: **exact or opaque, never approximate**. Packed structs (unaligned members) and bitfield structs still blob correctly. On box2d3 the blast radius drops from 58 to **0**; all 99 previously-opaque structs resolve to named fields, including the 96-byte `b2WorldDef` with correct padding.

### ABI Safety Trap for Residual Float Blobs

A ≤16-byte float-bearing struct that *stays* opaque (genuinely unreproducible layout — packed floats, bitfields, unresolvable member types) and would cross `ccall` by value now generates a loud `error()` stub instead of a silently-corrupting call. MEMORY-class returns (>16 bytes, or unaligned) are unaffected — they still route through the explicit-sret branch, which is byte-exact even for a blob. Register-class float blobs are the only unfixable case, and they now fail closed.

### C Wrapper Ergonomics

- **`Cfloat`/`Cdouble` parameters loosened to `::Real`** (mirrors the existing `::Integer` widening), with a checked convert at the call site. `step(w, 1/60, 4)` and integer-literal float args now work instead of throwing `MethodError` on the strict `Cfloat` slot.
- **`with(s; field=value, …)` helper** emitted in every generated C module — the idiomatic way to customize an immutable `*Def`-style struct (`with(DefaultWorldDef(); gravity = Vec2(0, -10))`). Not exported; call as `Mod.with(...)`.
- **Blob accessor GC-preserve fix** — `getproperty` on byte-blob structs now roots the `Ref(getfield(x, :_data))` temporary that actually holds the storage, instead of preserving the immutable value `x` (a no-op). Closes a latent use-after-free under GC pressure.
- **Docstrings** for struct-returning functions show the resolved struct name instead of the `Any` metadata sentinel.

### Library-Free ABI Trace Test

`test/test_abi_nested.jl` + `test/abi_nested_test/` — a self-contained C fixture (nested-float, nested-int, packed, and array-of-struct members) that traces compile → DWARF → wrap → live by-value crossings in a subprocess, so an ABI break can never take down the test session. Asserts named-field resolution, exact round-trips through registers, MEMORY-class controls, and that packed structs refuse by-value crossings loudly. Wired into `devtests.jl` as section 8. This is the structural-proof gate: the bug was reproduced library-free before any generator change.

### Per-File IR Cache Correctness

The per-file IR cache (`<file>.ll` under the build dir) was keyed on source mtime alone (`needs_recompile`). Changing `[compile].flags`, `defines`, or include dirs in `replibuild.toml` does **not** move any source mtime, so the cache reported a hit and silently reused IR built with the *old* configuration — the resulting `.so` looks fine but was compiled wrong. The only workaround was `rm -rf .replibuild_cache build`. The project-level content hash already saw the toml change and ran the pipeline, but the per-file gate then independently decided "source unchanged, skip" — the two layers disagreed.

`needs_recompile` now also checks a **compile fingerprint** — a hash of the compile flags, defines, include-dir paths, `Base.libllvm_version`, and target triple — stored in a `<file>.ll.key` sidecar. A mismatch (or a missing key, i.e. a cache from before this fix) forces recompilation; the fingerprint is computed once per build and threaded through the parallel compile path. Editing one source still recompiles only that file (the fingerprint excludes individual source content — that stays the mtime's job); a flag/define/include change correctly busts the whole set. Guarded by `test/test_cache_invalidation.jl` (devtests §9): a `-fvisibility=hidden` toggle must recompile with no manual cache clear *and* drop the now-hidden internal symbol from the export table.

### LLVM / MLIR 22.1.6 Compatibility

System LLVM/MLIR moved 22.1.5 → 22.1.6 (a patch release). The JLCS dialect (`src/mlir`) was clean-rebuilt against it with **zero source changes** — TableGen and all six translation units compile unchanged, and the binary links the same `libMLIR.so.22.1` SONAME. Verified functionally: `test_mlir_templates.jl` 50/50 (CStructs, sret, RAII ordering, virtual dispatch, TypeInfoOp), `test_jlcs_invariants.jl` 6 pass + 2 expected `@test_broken` (the known missing op verifiers). The C-bucket text-IR cleaning shims in `Compiler.jl` are keyed on the LLVM *major* version (e.g. `ptrtoaddr → ptrtoint`), so a patch bump introduces no new opcodes and needs no new shim.

### Upgrade Notes

No API breaks. Generated C wrappers change shape for libraries with nested-member structs: affected types now expose **named fields** instead of a single `_data::NTuple`, and their accessors move from `getproperty` byte-extraction to real struct fields. Code that reached into `x._data` directly (never the intended interface) must switch to the named fields; code using the documented field/accessor names is unaffected and gains correctness. If you updated system MLIR, rebuild the dialect: `cd src/mlir && ./build.sh`.

## v2.5.7

Stabilization release on top of the v2.5.6 DAG diff work. Focus: cross-LLVM compatibility, sret correctness on the C path, dialect op fixes, and wiring of orphaned test suites into CI.

### Per-Language LLVM Toolchain Routing

`LLVMEnvironment` now resolves toolchain binaries through a per-language bucket rather than a single global PATH lookup. The `:c` bucket targets the LLVM version that matches Julia's internal libLLVM (Tier 1 `llvmcall` + LTO bitcode must be ABI-compatible with what Julia loads), while the `:cpp` bucket targets the system LLVM/MLIR (currently 22+) needed for the JLCS dialect.

- `LLVMEnvironment.resolve_tool(name, language)` is the new entry point — replaces the unscoped form at every call site (Compiler.jl, ThunkBuilder.jl)
- IR sanitize pass on link to strip attributes/metadata that the older internal LLVM rejects when consuming bitcode produced by a newer system clang
- Documents the dual-bucket reality in README — system LLVM 21+ for the C/C++ pipeline, internal Julia LLVM (18–20) for `llvmcall` consumption, coexisting by design

**Why:** A single global LLVM version cannot serve both Tier 1 (must match Julia internal) and the C++ MLIR dialect (must match system LLVM 22). Buckets make the constraint explicit and let the C and C++ paths evolve at independent cadences. Ground for the upcoming C-path internalization (Julia 1.12.6 + LLVM 18, no system fallback).

### C sret Return Classification + Thunk Path Consolidation

Fixed the C generator returning structs by-value through `ccall` when the platform ABI requires sret (caller-allocated return slot passed as a hidden first pointer arg). Previously: silent layout corruption on structs >16 bytes returned from C. Now: routes through the consolidated thunk path that allocates and passes the return slot explicitly.

- `GeneratorC.jl` reduced ~170 lines, dispatch logic for sret unified with the existing C++ thunk emission
- `Compiler.jl` thunk plumbing collapsed into one entry point — was duplicated across C/C++

### dlsym/dlopen Returning `nothing` on Newer Julia

`Libdl.dlsym` / `dlopen` started returning `nothing` instead of throwing on newer Julia versions when symbols/libraries cannot be resolved. The JIT path's symbol resolver assumed a thrown error and crashed downstream with a less informative message. Fixed across `JITManager.jl` — explicit `nothing` checks at all 7 call sites with the same `init_error` surfacing pattern introduced in v2.5.5.

### MLIR Dialect Fixes

- **MarshalArg / RetOp missing assemblyFormat** — both ops parsed but failed to print, breaking round-trip and `mlir-opt` debugging. Added `assemblyFormat` to JLCSOps.td.
- **JIT selftest** added to verify the dialect loads and lowers cleanly on every build (catches missing op declarations before they hit a wrap call).
- **JLCSCAPIWrappers.cpp** — new file exposing C wrappers for dialect APIs needed by Julia bindings.
- **JLCSPasses.cpp** — internal cleanup, `getPackedSizeInBits` consolidation continued from v2.5.5.

### DAG Diff Tuning

~700 lines reworked in `DAGDiff.jl` based on stress-test feedback from v2.5.6:
- Tighter propagation rules — pointer-to-mismatched no longer propagates (only by-value containment does)
- DOT export polish, mismatch annotations more readable
- Query API stabilized

### Test Infrastructure

- Wired three orphan test suites into `runtests.jl` / `devtests.jl`: DAGDiff (1336 lines), MLIR templates (736 lines), exception handling (101 lines)
- `.gitignore` patches to exclude per-project `dag/` exports and build artifacts
- `test/c_test/verify.jl` updated to match consolidated thunk path
- `test/stress_test/verify.jl` removed (188 lines) — replaced by `test_introspect.jl` + `introspect_demo.jl` which cover the same ground via the public API

### Misc

- README dual-toolchain clarification
- MLIR documentation pass
- Stress-test introspect demos use `joinpath(@__DIR__, "..", "..")` so they activate the right project regardless of where they're invoked from
- `src/mlir/build.sh` apt hint corrected to `mlir-21-dev`

### Upgrade Notes

No API breaks. If you were calling `LLVMEnvironment.resolve_tool(name)` directly (not part of the public API but possible in downstream tooling), you must now pass a language: `resolve_tool(name, :c)` or `resolve_tool(name, :cpp)`.

## v2.5.6

### New: DAG Diff — Structural Mismatch Detection Between C++ and Julia IR

Added a DAG-based structural diff algorithm that compares C++ layouts (DWARF ground truth) against Julia's inferred alignment rules. This extends the existing per-function heuristics in `DispatchLogic.jl` — heuristics catch the obvious cases (packed returns, unions, STL), while DAGDiff catches what point-wise checks miss: transitive layout drift through by-value containment chains.

**Algorithm:**
1. Build C++ graph from DWARF metadata (struct sizes, member offsets, containment edges)
2. Build Julia graph by computing `min(sizeof(field), 8)` aligned layouts from the same members
3. Parallel walk — match nodes structurally, record size and per-member offset mismatches
4. Propagate mismatches transitively through by-value containment (if Inner is packed and Outer contains Inner by value, Outer is also mismatched)
5. Flag functions that pass or return mismatched types by value
6. Topo-sort (Kahn's algorithm) all thunk sites for safe lowering order — types before the functions that depend on them

**Integration:**
- `DAGDiff.needs_dag_thunk(symbol, result)` queries the mismatch map — wrapper generators check this alongside existing heuristics, routing to MLIR thunks if either fires
- Backward compatible: `needs_dag_thunk(_, nothing)` returns `false` when DAG diff is not computed
- Wired into both C and C++ generator dispatch sites in `GeneratorC.jl` and `GeneratorCpp.jl`

**Visualization:**
- `export_dot(result, path)` — Graphviz DOT export with mismatch color-coding (red = layout mismatch, orange = function needs thunk, gray = safe)
- `render_dot(result, path)` — renders DOT to SVG/PNG/PDF via the `dot` command
- Per-member offset annotations, containment edges, propagation edge coloring
- Three view modes: `:diff` (both graphs overlaid), `:cpp` (DWARF only), `:julia` (inferred alignment only)

**TOML configuration:**
```toml
[wrap]
dag = true   # exports DAG graphs to <project_root>/dag/
```

When enabled, the wrap stage automatically exports `diff.svg`, `cpp.svg`, `julia.svg`, and `diff.dot` to a `dag/` folder in the project root.

**Files:**
- `src/IRGen/DAGDiff.jl` — New module (~780 lines): graph types, builders, diff algorithm, topo-sort, query API, DOT visualization
- `src/Builder/ConfigurationManager.jl` — Added `dag::Bool` to `WrapConfig`
- `src/Wrapper/Generator.jl` — DAG diff computed before wrapper generation; graphs exported when `dag=true`
- `src/Wrapper/C/GeneratorC.jl`, `src/Wrapper/Cpp/GeneratorCpp.jl` — Dispatch sites augmented with `needs_dag_thunk` check
- `test/dag_test/` — 178 tests covering graph building, structural diff, transitive propagation, topo-sort, query API, DOT export, and a rendered gallery of 7 scenarios

**Stress test results (73 functions, `test/stress_test/`):**
- 25 mismatches detected: 14 types (vtable offsets on polymorphic classes, compound struct padding, bool alignment, STL internals), 5 functions routed to thunks (`compute_lu`, `compute_qr`, `compute_eigen`, `solve_ode_rk4`, `solve_ode_adaptive`)
- Transitive propagation working: `uniform_real_distribution<double>` flagged solely because it contains `param_type` by value

## v2.5.5

### Refactor: Module Hierarchy — Flat Source → Organized Subsystems

Replaced the flat `src/*.jl` layout (14 top-level files, ~12k lines) with a three-subsystem hierarchy. Each subsystem has a thin orchestration shim that controls include order — all implementation lives in subdirectories.

**Top-level shims:**
- **`Builder.jl`** — Build mechanics: config, environment, compile, link, DWARF, package registry
- **`IRGen.jl`** — MLIR/JIT: native bindings, IR generation, JIT execution
- **`Wrapper.jl`** — Julia binding generation: type mapping, dispatch routing, codegen
- **`Introspect.jl`** — Analysis tooling: binary, Julia code, LLVM IR, benchmarking

**Subsystem layout:**
```
src/
  RepliBuild.jl            ← module root, exports, public API delegation
  Builder.jl               ← shim: includes Builder/*.jl
  Builder/
    LLVMEnvironment.jl, ConfigurationManager.jl, BuildBridge.jl,
    DependencyResolver.jl, ASTWalker.jl, Discovery.jl, ClangJLBridge.jl,
    Compiler.jl, DWARFParser.jl, EnvironmentDoctor.jl, PackageRegistry.jl,
    ThunkBuilder.jl
  IRGen.jl                 ← shim: includes IRGen/*.jl
  IRGen/
    MLIRNative.jl, JLCSIRGenerator.jl, JITManager.jl
    ir_gen/  (FunctionGen.jl, StructGen.jl, STLContainerGen.jl, TypeUtils.jl)
  Wrapper.jl               ← shim: includes Wrapper/**/*.jl
  Wrapper/
    Utils.jl, TypeRegistry.jl, Symbols.jl, FunctionPointers.jl,
    DispatchLogic.jl, Generator.jl
    C/    (GeneratorC.jl, TypesC.jl, IdentifiersC.jl, UtilsC.jl)
    Cpp/  (GeneratorCpp.jl, TypesCpp.jl, IdentifiersCpp.jl, UtilsCpp.jl, STLWrappers.jl)
  Introspect.jl            ← shim: includes Introspect/*.jl
  Introspect/
    Types.jl, Binary.jl, Julia.jl, LLVM.jl, Benchmarking.jl,
    DataExport.jl, Project.jl
```

- **`RepliBuild.jl`** is now a pure delegation layer — loads the four subsystem shims, `using`s their modules, and re-exports the public API. No implementation logic remains at the top level.
- **`ThunkBuilder.jl`** extracted from `Compiler.jl` — bridges Builder and IRGen (needs `Wrapper.is_c_lto_safe`), loaded after Wrapper to satisfy the cross-subsystem dependency.
- **`PackageRegistry.jl`** moved from `Hub/` into `Builder/`.
- Stable path constants (`PROJECT_ROOT`, `SRC_DIR`) in `RepliBuild.jl` replace `@__DIR__` in submodules so file moves don't break paths.
- Net deletion: ~11,900 lines of duplicated top-level files removed.

### Fixed: Wrapper Generator Bug Audit (23 bugs)

Comprehensive audit and fix pass across C, C++, and shared wrapper subsystems. Full report in `BUG_AUDIT.md`.

**HIGH (8) — Crashes, memory corruption, silent wrong codegen:**
- **C-1/C-2/CPP-9**: sret llvmcall passed `Ref{T}` (GC addrspace 10) where `Ptr{T}` (raw addrspace 0) was needed — address space mismatch crashes. Fixed with `Base.unsafe_convert` to raw pointer before llvmcall. sret path now also applies integer widening and `Ref→Ptr` conversion matching the main llvmcall path.
- **C-3**: Use-after-free in bitfield/packed struct accessor — `pointer(collect(s._data))` created a GC-eligible temporary. Wrapped in `GC.@preserve`.
- **CPP-8**: C++ llvmcall missing `cconvert` for pointer params — ported the C generator's `Ptr` conversion logic.
- **CPP-10**: Debug `println` statements left in template codegen — removed.
- **U-1**: `_resolve_forward_ptr` flattened `Ptr{Ptr{T}}` to `Ptr{Cvoid}` — now only collapses bare unknown struct names, preserves nested pointer indirection.
- **D-1**: `is_ccall_safe` used uncleaned return type (with `const`) for DWARF lookup — changed to `cleaned_ret`.

**MEDIUM (11) — Incorrect output in edge cases, misrouting:**
- **C-4**: Convenience wrapper DWARF lookup used `"__struct__" * name` prefix that doesn't exist — switched to bare name lookup.
- **C-5/L-4**: `_sanitize_c_type_name` stripped spaces (`" " => ""`), destroying multi-word types like `"unsigned int"` → `"unsignedint"`. Changed to `" " => "_"`. Same fix applied to C++ side in `_sanitize_cpp_type_name`.
- **C-6/L-3**: `is_c_enum_like`/`is_enum_like` were identical to their `is_struct_like` counterparts — any uppercase type got dual-classified. Now return `false`; real enum detection uses DWARF `__enum__` keys via `_is_enum_type()`.
- **C-7**: `long double` mapped to `Float64` (8 bytes) but x86-64 ABI uses 16-byte slots — changed to `NTuple{2, UInt64}` and removed from `_CCALL_SAFE_PRIMITIVES` to force struct safety checks.
- **CPP-1/L-1**: `make_cpp_identifier`/`make_c_identifier` lowercased before keyword check — `"Begin"` incorrectly matched `"begin"`. Removed `lowercase` call (Julia keywords are case-sensitive).
- **CPP-2**: Operator replacement ordering hit single-char operators before compounds — `operator<<` became `op_lt<` instead of `op_lshift`. Reordered longest-match-first.
- **CPP-3/4/5**: STL type detection used `startswith` prefix matching — `std::string_view` false-matched `std::string`, `std::set_difference` matched `std::set`. Added `_stl_name_match()` with word-boundary awareness (requires `<` or ` ` after prefix). Also reordered `unordered_map`/`unordered_set` before `map`/`set` in size lookup.
- **CPP-6**: Safe wrapper used `ccall_args` (containing converted names like `a_c`) instead of original `param_names` — generated code referenced variables that didn't exist in scope.
- **CPP-7**: Template this-pointer checked sanitized name against `struct_types` but DWARF stores raw names (e.g. `"Box<double>"` not `"Box_double"`) — now checks both `bare_class` and `safe_class`.

**LOW (4) — Cosmetic, minor edge cases:**
- **L-2**: `_sanitize_c_type_name` could return empty string from all-special-character input — now returns `"_UnknownType"` fallback.
- **U-2**: `_parse_int_or_hex` missed uppercase `0X` prefix — added `|| startswith(s, "0X")` check.

### New: C++ Exception Catching via `jlcs.try_call`

Added `TryCallOp` (`jlcs.try_call`) to the JLCS MLIR dialect — a variant of `ffe_call` that emits LLVM `invoke` + landing pad to catch C++ exceptions at the ABI boundary.

- **`jlcs.try_call`** — On exception: catches via `__gxx_personality_v0`, extracts the `std::exception::what()` message, stores it in a thread-local buffer via `jlcs_set_pending_exception()`, and returns a zero/null sentinel. The Julia caller checks `jlcs_has_pending_exception()` after return and throws a `CxxException` if set.
- **`CxxException <: Exception`** — New Julia exception type in `JITManager.jl`, wrapping the C++ error message string. Thrown automatically by Tier 2 thunks when the callee raises.
- **Dispatch routing** — `DispatchLogic.jl` updated to route functions marked `noexcept=false` through `try_call` instead of `ffe_call`.
- **C API wrappers** — `jlcs_create_try_call_op`, `jlcs_set_pending_exception`, `jlcs_has_pending_exception`, `jlcs_get_pending_exception`, `jlcs_clear_pending_exception` added to `JLCSCAPIWrappers.cpp` and `MLIRNative.jl`.
- **Lowering** — `TryCallOpLowering` in `JLCSPasses.cpp`: emits `llvm.invoke` to the callee with a landing pad that calls `__cxa_begin_catch`, extracts the `what()` string, calls `jlcs_set_pending_exception`, then `__cxa_end_catch`. Non-exception path falls through normally.
- **Callback test suite** — Extended with C++ functions that throw (`throw std::runtime_error`), verifying that exceptions propagate as `CxxException` on the Julia side.

### Refactor: JIT Symbol Cache — Atomic Copy-on-Write

Replaced the lock-free Dict read pattern in `JITManager.jl` with a proper atomic copy-on-write scheme:

- `compiled_symbols` field is now `@atomic` on `JITContext`.
- **Fast path**: reads an atomic snapshot of the Dict reference — no lock, no race.
- **Slow path**: creates a new Dict copy with the added entry, then atomically swaps the reference.
- Added `init_error` field to `JITContext`; initialization failures are stored and surfaced via `_jit_not_initialized_error()` at all 7 call sites.

### Refactor: Code Cleanup

- **Eliminated `map_cpp_type_to_mlir`** — Deleted the duplicate in `JLCSIRGenerator.jl`, replaced the one call site with `map_cpp_type` from `TypeUtils`.
- **Fixed cross-module reach-through** — Moved `get_stl_container_size` into `TypeUtils.jl`, replaced `Main.RepliBuild.Wrapper.get_stl_container_size` with a direct call.
- **Extracted `getPackedSizeInBits`** — Moved to a static free function in `JLCSPasses.cpp`, removed from both `FFECallOpLowering` and `TryCallOpLowering`.
- **Removed `JL_SubtypeInterface` dead code** — Deleted `JLInterfaces.td`, removed its include from `JLCS.td`.
- **Moved `ASTWalker.jl`** → `Wrapper/ASTWalker.jl`, **`STLWrappers.jl`** → `Wrapper/Cpp/STLWrappers.jl`.
- **MLIR API migration** — All `rewriter.create<Op>(...)` calls in `JLCSPasses.cpp` updated to LLVM 21's `Op::create(rewriter, ...)` builder pattern.

### Removed: Rust Wrapper Generator

Deleted `src/Wrapper/Rust/` (GeneratorRust.jl, TypesRust.jl, IdentifiersRust.jl) and `compile_rust_project()` from Compiler.jl. The experimental Rust generator required `extern "C"` + `#[repr(C)]` on everything, making it effectively a C-ABI wrapper with extra steps. Would need a julia/rust contributer to help with rust because I dont understand the borrow checker enough to deal with it hands on.

### Changed: LTO Global Variable Deduplication

`sanitize_ir_for_julia` now converts externally-visible global variable definitions to `external` declarations in the LTO bitcode. Prevents "Duplicate definition" JIT errors when the shared library is also loaded via `dlopen`.

### Changed: Exports Reorganization

Reorganized `RepliBuild.jl` exports into categorized sections (Core Build Orchestration, Configuration, Compiler Tooling, DWARF Analysis, etc.) and exported additional compiler utility functions for advanced use.

## v2.5.3

### New: STL Map Support (`std::map`, `std::unordered_map`)

Full wrapper generation for `std::map<K,V>` and `std::unordered_map<K,V>` containers, matching the existing `CppVector{T}` and `CppString` pattern.

- **`CppMap{K,V} <: AbstractDict{K,V}`** — New mutable wrapper type in `STLWrappers.jl` that holds an opaque pointer to the C++ map. Lifetime managed by GC finalizer. Supports `getindex`, `setindex!`, `haskey`, `delete!`, `length`, `isempty`, and `empty!` via JIT-compiled MLIR thunks.
- **`CppUnorderedMap{K,V}`** — Type alias for `CppMap{K,V}` (same thunk interface).
- **Map-specific thunk signatures** — `map_at` (key by const ref → value ref) and `map_subscript` (key by const ref → value ref) added to `STLContainerGen.jl`, distinguishing map key-lookup semantics from vector index-lookup.
- **`_classify_stl_method`** — Now accepts an optional `container_type` parameter. `operator[]` and `at()` are classified as `map_subscript`/`map_at` for map containers vs `subscript`/`at` for vectors.
- **Wrapper codegen** — `GeneratorCpp.jl` emits `create_std_map_*()` factory functions for map templates, mirroring the existing vector factory pattern. Template args are parsed via `_split_template_args` to extract K and V types.
- **`_normalize_stl_elem_type`** — Extracted from inline type mapping into a shared helper in `UtilsCpp.jl`. Used by both vector and map factory codegen.
- **`_is_stl_internal_type`** — Expanded blocklist with 13 additional libstdc++/libc++ internal types (`_Alloc_node`, `_Node_handle`, `_Map_base`, `_Insert`, `_Rehash`, `pair<`, `Select1st<`, etc.) that leak through DWARF when wrapping map containers.
- **DWARF byte_size lookup** — Improved container size resolution: uses `get_stl_container_size` first, then fuzzy-matches DWARF keys (now also matches stripped `std::` prefix).

### New: Hub Search (`RepliBuild.search`)

- **`RepliBuild.search(query="")`** — Search the RepliBuild Hub (community package registry) for available packages. Matches against name, description, tags, and language. Shows install status for locally registered packages.
- **`_fetch_hub_index()`** — Fetches and parses `index.toml` from the hub URL via `Downloads.jl`.
- **`REPLIBUILD_HUB_URL`** — Environment variable override for private registries/mirrors.
- Added `Downloads` to `Project.toml` dependencies.

### New: STL Map Test Suite

- `test/stl_test/` — Extended with `std::map<int,int>` coverage: `make_int_map`, `map_lookup`, `map_size` C++ API functions, `CppMap` lifecycle tests (create, insert, read, haskey, delete, empty), and map-passing tests through `const std::map<int,int>&` parameters.

### Changed: Test Directory Consolidation

Reduced the test directory from 14 subdirectories + 8 top-level files to 6 subdirectories + 3 top-level files. All test content preserved through merges:

- **`c_test/`** — Absorbed `basics_test` (PaddedStruct, PackedStruct, NumberUnion, globals, variadic `sum_ints`) and `jit_edge_test` (identity, write_sum, make_pair, PackedTriplet). Pure C with LTO.
- **`stress_test/`** — Absorbed `vtable_test` (Shape/Rectangle/Circle virtual dispatch), `raii_test` (Tracker ctor/dtor), and all standalone MLIR test files (`test_mlir.jl`, `test_mlir_safety.jl`, `test_aot.jl`, `test_raii.jl`). New `verify.jl` covers numerics, vtable dispatch, and conditional MLIR/AOT/RAII sections.
- **`devtests.jl`** — Rewritten to reference the consolidated 6-test suite. Removed duktape setup and standalone MLIR includes.
- **`runtests.jl`** — Added `search` to API surface check.
- **`test_registry.jl`** — Registry integration test updated from `basics_test` to `c_test`.
- **Deleted:** `lua_test/`, `duktape_test/`, `mydir/`, `rust_demo/`, `basics_test/`, `jit_edge_test/`, `vtable_test/`, `raii_test/`, `pugixml_test.jl`, `test_mlir.jl`, `test_mlir_safety.jl`, `test_aot.jl`, `test_raii.jl`.

### Refactor: Dispatch Logic

- **`DispatchLogic.jl`** — Extracted routing logic (`is_ccall_safe`, `is_c_lto_safe`) into a dedicated module, decoupling it from `Utils.jl` and `Generator.jl`.
- **C-Specific LTO Safety** — Introduced `is_c_lto_safe()` for fine-grained C dispatch gates, routing functions with packed struct or union returns to sret thunks while preserving direct `ccall` for safe returns.

### Improved: Cross-Platform DWARF & Target Detection

- **Target Triple Detection** — Added `_detect_target_triple()` in `Compiler.jl` to gracefully determine the host target via `clang -dumpmachine` with a fallback to `Sys.MACHINE`.
- **Robust DWARF Parsing** — `extract_dwarf_return_types` now searches for `llvm-readelf` and `llvm-dwarfdump` as fallbacks when the system `readelf` is missing, improving cross-platform reliability.
- **Return Type Inference** — Added `infer_return_type()` to fallback to demangled C++ function name patterns (e.g. `is_*` -> `bool`, `create_*` -> `void*`) when DWARF debug info is unavailable.

### Refactor: Core API Exports

- **Organized Exports** — Completely reorganized `RepliBuild.jl` exports into categorized sections (Core Build Orchestration, Configuration, Compiler Tooling, DWARF Analysis, LLVM Environment, etc.) for better module discoverability.

## v2.5.2

### New: RAII Dialect Operations

Added C++ constructor, destructor, and scoped lifetime operations to the JLCS MLIR dialect — encoding RAII semantics directly in the IR rather than relying on ad-hoc `llvm.call` emission.

**New operations:**

| Operation | Mnemonic | Purpose |
|-----------|----------|---------|
| `ConstructorCallOp` | `jlcs.ctor_call` | Call a C++ constructor with `this` pointer + parameters |
| `DestructorCallOp` | `jlcs.dtor_call` | Call a C++ destructor with `this` pointer |
| `ScopeOp` | `jlcs.scope` | Region-based RAII scope that guarantees destructor calls at exit |
| `YieldOp` | `jlcs.yield` | Terminator for `jlcs.scope` regions |

- **`jlcs.ctor_call`** — Takes a `FlatSymbolRefAttr` callee and variadic arguments. First argument is always the object pointer (`this`). Lowers to a direct `llvm.call`.
- **`jlcs.dtor_call`** — Takes a `FlatSymbolRefAttr` callee and a single object pointer. Lowers to a direct `llvm.call`.
- **`jlcs.scope`** — Takes managed object pointers as operands and an `ArrayAttr` of matching destructor symbols. Contains a single-block body region. During lowering, body ops are inlined and destructor calls are emitted in **reverse order** (C++ destruction semantics). Not `IsolatedFromAbove` — body can reference values from the enclosing scope.

```mlir
jlcs.scope(%ptr : !llvm.ptr) dtors([@_ZN4BaseD1Ev]) {
  jlcs.ctor_call @_ZN4BaseC1Ev(%ptr) : (!llvm.ptr) -> ()
  // ... use object ...
  jlcs.yield
}
// destructor called automatically here
```

### Changed: `TypeInfoOp` — Destructor Metadata

- `jlcs.type_info` now accepts a fourth argument `destructorName` (default `""`), storing the mangled C++ destructor symbol for the class. IR generators updated to emit the new format.

### New: RAII Test Suite

- `test/test_raii.jl` — 26 tests covering parsing, lowering, and JIT execution of all RAII ops against a compiled C++ test library (`test/raii_test/tracker.cpp`). Validates constructor side effects, destructor side effects, parameterized constructors, scoped lifetime with automatic cleanup, and multi-object scopes with reverse destruction order.

## v2.5.0

### New: Rust Introspective Wrapper Generator

Introduced full support for Rust C-compatible libraries via a dedicated DWARF-based introspective wrapper generator (`src/Wrapper/Rust/`).

- **New `language = "rust"` configuration:** Automatically selects the `rustc` compiler and the Rust generator backend.
- **Topological Struct Ordering:** Autonomously sorts custom structures by dependency, handling pointers (`Ptr{X}`) as soft dependencies to seamlessly emit idiomatic `mutable struct` forward-declarations.
- **DWARF Standard Library Filtering:** Actively identifies and strips out deep internal compiler/stdlib types (like `core::fmt`, `alloc::string`, `std::io::error`, and closure environments) that "leak" through the DWARF metadata, ensuring the Julia wrapper only exposes your public API.
- **Native Enum Resolution:** Correctly infers the underlying primitive types (`Int32`, `UInt32`, `UInt64`, etc.) from DWARF representations, successfully converting signed negative DWARF enum values into their corresponding unsigned native values.
- **ABI Safety Requirements:** Currently, only C-compatible Rust endpoints are supported. Functions must be marked with `extern "C"` and `#[no_mangle]`, and structures/enums must use `#[repr(C)]` or `#[repr(u32)]` to lock their layout for FFI. True native Rust ABI integration (via compiler AST injection) is planned for a future release.

## v2.4.3

### Bug Fix: `WrapConfig` constructor mismatch in Discovery

Fixed a `MethodError` when calling `discover()` caused by the `WrapConfig` constructor in `Discovery.jl` missing the `macros` and `shim_headers` fields added to the struct definition. Empty defaults are now passed for both fields.

## v2.4.2

### Refactor: Wrapper Modularization

The monolithic `src/Wrapper.jl` (~4600 lines) has been split into a structured `src/Wrapper/` package with separate C and C++ sub-packages. `src/Wrapper.jl` is now a thin re-export shim.

**New module layout:**

| File | Lines | Role |
|------|-------|------|
| `src/Wrapper/Generator.jl` | 727 | Top-level `wrap_library()` API; routes to C or C++ generator based on `config.wrap.language` |
| `src/Wrapper/TypeRegistry.jl` | 99 | `TypeRegistry` struct and `TypeStrictness` enum (`:strict`/`:warn`/`:permissive`) |
| `src/Wrapper/Symbols.jl` | 193 | `ParamInfo` and `SymbolInfo` structs for structured symbol representation |
| `src/Wrapper/FunctionPointers.jl` | 77 | DWARF function-pointer signature parser → Julia `@cfunction`-compatible type strings |
| `src/Wrapper/Utils.jl` | 69 | Shared identifier escaping and keyword utilities |
| `src/Wrapper/C/GeneratorC.jl` | 2060 | Full C introspective wrapper generator |
| `src/Wrapper/C/TypesC.jl` | 281 | C type heuristics (`is_c_struct_like`, `is_c_enum_like`) and base type mapping |
| `src/Wrapper/C/IdentifiersC.jl` | 35 | C identifier sanitization |
| `src/Wrapper/C/UtilsC.jl` | 21 | C-specific utilities |
| `src/Wrapper/Cpp/GeneratorCpp.jl` | 2806 | C++ introspective wrapper generator |
| `src/Wrapper/Cpp/TypesCpp.jl` | 428 | C++ type mapping including STL, template, and reference types |
| `src/Wrapper/Cpp/IdentifiersCpp.jl` | 81 | C++ identifier sanitization (namespace stripping, operator handling) |
| `src/Wrapper/Cpp/UtilsCpp.jl` | 44 | C++ utilities |

The C and C++ generators are now fully independent — no shared mutable state, no conditional branching on language inside generation loops. Each generator emits correct stdout-unbuffering preamble, LTO/thunks blocks, struct definitions, and function wrappers for its language.

### Improved: Compiler — JLL-First C Compilation

- C source files (`.c`) are now compiled via `Clang_unified_jll.clang` when available. This produces LLVM IR that exactly matches Julia's internal LLVM version, guaranteeing `Base.llvmcall` compatibility for LTO-enabled C projects. Falls back to system `clang` if the JLL is unavailable.
- `create_library()` and `create_executable()` now select `clang` vs `clang++` based on `config.wrap.language` (previously always used `clang++`).
- `clang --version` probe in metadata extraction also respects `config.wrap.language`.

### New: `wrap.language` Configuration Field

A new `language` field in the `[wrap]` section of `replibuild.toml` selects the generator and compiler toolchain for the project. This field is designed as an extensible language dispatch key — `"c"` and `"cpp"` are the first two targets, with more languages planned.

```toml
[wrap]
language = "c"   # or "cpp" (default)
```

- **`"c"`** — Selects the C generator, compiles with `clang`, and defaults `enable_lto = true` so pure-C libraries get zero-cost `llvmcall` dispatch automatically.
- **`"cpp"`** — Selects the C++ generator (existing behavior), defaults `enable_lto = false`.
- `discover()` auto-detects language from the scanned source files and sets this field accordingly.

### New: C Abomination Stress Test

`test/c_abomination_test/` — a C stress test deliberately constructed to exercise the hardest edge cases the C wrapper generator must handle:

- Deeply nested anonymous structs and unions (3 levels)
- Bitfield members (`uint8_t f1 : 1`, `f2 : 3`, `f3 : 4`)
- Multi-dimensional arrays of structs
- Nested function pointer typedefs (`OuterCallback` returning `InnerCallback`)
- Flexible array members
- Opaque pointer lifecycle (`init_opaque` / `destroy_opaque`)
- Multi-file C project (header + source, pure C, LTO enabled)

### Changed: `.gitignore`

- Added `*.bak` to suppress editor backup files.
- Added `__pycache__/` and `*.pyc` to suppress Python bytecache from helper scripts.

## v2.4.1

### Improved: LTO Pipeline — Bitcode-First Loading

- LTO artifacts now ship as LLVM bitcode (`.bc`) instead of text IR (`.ll`). Julia parses `.bc` substantially faster, reducing wrapper module load time for large libraries.
- The generated wrapper reads bitcode as `UInt8[]` (`read(LTO_IR_PATH)`) — `Base.llvmcall` accepts both text and binary IR.
- `LTO_IR_PATH` and `THUNKS_LTO_IR_PATH` now point to `.bc` files; the `.ll` text files are retained as build-time intermediates only.
- AOT thunks pipeline (`_build_aot_thunks`) also emits `.bc` alongside the `.ll` sanitized IR.

### Improved: LLVM 21+ IR Compatibility

Seven additional LLVM 21 attribute and instruction forms stripped from the sanitized LTO IR to prevent Julia's (potentially older) internal LLVM from rejecting the bitcode:

- `allocptr` pointer-attribute keyword
- `samesign` qualifier on `icmp` comparisons
- `range(...)` return-value attribute
- `nuw`/`nsw` qualifiers on `trunc` instructions
- `nneg` qualifier on `zext` and `uitofp` instructions
- Multi-range `initializes((...), (...))` attribute (previous regex only handled single-range form)
- Complete attribute block replacement: all `attributes #N = { ... }` blocks are now reduced to `{ alwaysinline }`, eliminating future breakage from `allockind`, `allocsize`, `memory(errnomem:...)`, and similar LLVM-version-specific keywords

Both the main LTO path (`link_optimize_ir`) and the AOT thunks path (`_build_aot_thunks`) apply the full set of transforms.

### New: `assemble_bitcode` — JLL-First Bitcode Assembly

- New exported `Compiler.assemble_bitcode(ll_path, bc_path)` function replaces inline `llvm-as` calls throughout the pipeline.
- **Strategy**: first attempts `Clang_unified_jll.clang -emit-llvm` to produce bitcode using the exact same LLVM version Julia uses internally, guaranteeing `llvmcall` compatibility. Falls back to system `llvm-as` if the JLL path is unavailable.

### Improved: C Source File Compilation

- `.c` files are now compiled with `clang` instead of `clang++`. This prevents C code from being parsed with C++ semantics (implicit `extern "C"`, C99 restriction differences, etc.) and silences spurious `clang++` warnings on pure-C projects like SQLite and Duktape.

### Fixed: Wrapper — Forward Declaration Robustness

Three independent bugs corrected in `Wrapper.jl`, validated against SQLite (269 functions), cJSON, http-parser, Duktape, and the full 81-test CI suite:

- **Parameter/return type scanning for opaque structs** — Forward declarations previously only scanned struct members. Types like `sqlite3_blob` that appear exclusively in function signatures (never as struct members) were missing their `mutable struct Foo end` forward declarations, causing `UndefVarError` at module load time.
- **Enum names excluded from forward declarations** — Enum types defined via `@enum` were receiving duplicate empty-struct forward declarations that shadowed the enum. The forward-declaration pass now skips any name already registered as an enum.
- **Union accessor type sanitization and deferred emission** — Union member type names now go through `_sanitize_julia_type_name()` to match the actual emitted struct names (e.g. `__pthread_mutex_s` → `_pthread_mutex_s`). Unknown `Ptr{X}` inner types fall back to `Ptr{Cvoid}`. Accessor functions are now emitted after all struct definitions, eliminating forward-reference errors.

### Fixed: Wrapper — Struct Dependency Ordering

- Introduced `_JULIA_BUILTIN_TYPES` constant — a comprehensive set of all Julia/C interop scalar types that should never trigger a forward declaration or a hard dependency.
- New `_resolve_forward_ptr(julia_type, defined_names)` helper: for any `Ptr{X}` (including nested `Ptr{Ptr{X}}`), replaces `X` with `Cvoid` when `X` is an as-yet-undefined custom struct. This avoids forward-reference errors while preserving correct ABI (all pointers are pointer-sized).
- Struct topological sort now treats `Ptr{X}` as a **soft** dependency (ordering hint only) and `NTuple{N,X}` / `Ref{X}` as **hard** dependencies (inline embedding requires the full definition). Pointer-heavy C++ headers no longer trigger topological sort failures.
- `infer_julia_type` internal-type blocklist check is now applied before any other type dispatch, ensuring compiler-internal types (`__va_list_tag`, `ldiv_t`, etc.) never reach struct or function generation.

### Fixed: Wrapper — Template Struct Member Sanitization

- Union and struct member types containing `<>` (C++ template syntax) are sanitized before emission: `Ptr{stl_internal<char>}` → `Ptr{Cvoid}`, bare template types → size-based `NTuple{N,UInt8}` or `Ptr{Cvoid}`.
- Prevents syntax errors in generated wrappers for libraries that expose STL types in their public interface (tested against Duktape and ImGui configs).

### Improved: Metadata — Absolute Include Paths

- `include_dirs` in `compilation_metadata.json` are now stored as absolute paths. This prevents `wrap()` from failing when called from a working directory different from the project root.

### New: Test Suite

- **Registry test suite** (`test/test_registry.jl`) — 494-line isolated test covering the full `register`/`unregister` lifecycle, content-addressed deduplication, TOML hash normalization, build artifact caching, environment-check TTL, index persistence, and error cases. Uses isolated `REPLIBUILD_HOME` via temp dirs to avoid polluting the user's real registry.
- **Duktape integration test** (`test/duktape_test/`) — Wraps the Duktape JS engine (pure C amalgamation, ccall tier, LTO off). Tests heap lifecycle, `duk_eval_string`, stack push/pop, and string/number/boolean round-trips.
- **Developer test runner** (`test/devtests.jl`) — New script for developer machines that runs the full integration suite (Lua, SQLite, cJSON, Duktape, vtable, JIT edge cases, registry). Separated from CI to keep `runtests.jl` fast.
- **CI cleanup** — Removed ~15 outdated standalone test directories (`benchmark_test`, `custom_test`, `hello_world_test`, `lto_benchmark_test`, `stdlib_test`, `stl_test`, etc.) that were superseded by the unified stress-test suite.

### Changed: Documentation Layout

- `docs/ARCHITECTURE.md` → `docs/architecture.md`
- `docs/DEEP_TECHNICAL_ANALYSIS.md` → `docs/technical-reference.md`
- `benchmark_results.md` (repo root) → `docs/benchmark_results.md`
- Removed `docs/TECHNICAL_INDEX.md` and `docs/TECHNICAL_SUMMARY.txt` (content superseded by architecture and technical-reference docs)
- `*.code-workspace` added to `.gitignore`

## v2.4.0

### New: Global Package Registry

- **`RepliBuild.use("lua")`** — One-call wrapper loading: looks up the registry, resolves git/system/local dependencies, checks the environment, builds if needed, wraps, caches artifacts, and returns a loaded Julia module.
- **`RepliBuild.register(toml_path)`** — Hash (SHA256) and store a replibuild.toml in the global registry at `~/.replibuild/registry/`. Auto-called by `discover()`.
- **`RepliBuild.list_registry()`** — Print all registered packages with hash, source, build status, and registration date.
- **`RepliBuild.unregister(name)`** — Remove a package from the registry and clean cached builds.
- **Global build artifact caching** in `~/.replibuild/builds/<hash>/` — repeated `use()` calls load cached builds instantly.
- **Environment check caching** in `~/.replibuild/toolchain.toml` — avoids re-probing LLVM/Clang on every call (24h TTL).
- `discover()` now auto-registers the generated TOML in the global registry.
- `scaffold_package()` pulls TOML from registry when the name matches a registered package.
- Scaffold.jl merged into PackageRegistry.jl — single unified module for package management.
- Respects `REPLIBUILD_HOME` env var for custom registry location (default: `~/.replibuild/`).

### Fixed: Enum Extraction

- Replaced regex-based enum extraction with Clang.jl AST walker — correctly ignores Doxygen comments, handles `enum class`, hex values, and namespaces.
- Complete Julia keyword escaping (`in`, `and`, `or`, `not`, `isa`, `where` etc.) via shared `_JULIA_KEYWORDS` set.
- Internal type blocklist (`__va_list_tag`, `ldiv_t`, etc.) filters compiler internals from exports.
- Auto-detects enum underlying type (`UInt32`/`Int64`) for values exceeding `Int32` range.
- Eigen wrapper: 1507 → 1106 lines, all 14 verify.jl tests pass.

## v2.3.0

### New: Environment Diagnostics ("Doctor")

- **`RepliBuild.check_environment()`** — Comprehensive toolchain validation that checks for LLVM 21+, Clang, mlir-tblgen, CMake, and the compiled JLCS dialect. Prints a colorful, readable diagnostic report with per-OS installation instructions when tools are missing.
- Automatically runs before `build()` — if the toolchain is incomplete, users get actionable fix instructions instead of cryptic cmake/ccall failures.
- Returns a `ToolchainStatus` struct for programmatic use (`status.ready`, `status.tier1_ready`, `status.tier2_ready`).

### New: Standardized Package Scaffolding

- **`RepliBuild.scaffold_package("MyEigenWrapper")`** — Generates a complete, distributable Julia package structure for RepliBuild wrappers: `Project.toml`, `replibuild.toml`, `src/` stub, `deps/build.jl` hook, and `test/` skeleton.
- Standardizes how wrapper packages are structured and distributed. Users edit `replibuild.toml` and run `Pkg.build()`.

### New: Automatic JLCS MLIR Dialect Compilation

- **`deps/build.jl`** — Automatically compiles the JLCS MLIR dialect (`libJLCS.so`) when RepliBuild is installed via `Pkg.add`. Detects CMake, LLVM, and MLIR, runs the build, and caches the result with a source-content hash.
- Graceful degradation: if the MLIR toolchain is missing, Tier 1 (ccall) builds still work; only Tier 2 (MLIR JIT) is unavailable.

### Improved: Aggressive Hash-Based Caching

- **Project-level content hashing** — The build cache now hashes `replibuild.toml` content, all source file contents, all header file contents, and the git HEAD of the project root. If the hash matches the cached artifacts, `build()` returns in sub-second time without invoking any compiler.
- Replaces the previous mtime-only file cache (which is still used for per-file IR caching) with a project-wide fast-exit path.

### Improved: README Philosophy Section

- Added a "Philosophy" section explaining the source-based approach vs JLLs/BinaryBuilder, framing the heavy toolchain requirement as a deliberate design choice for zero-overhead, zero-edit bindings.

## v2.2.1

### Fix: Wrapper Generator — C++ Namespace & Operator Correctness

Seven bugs fixed in `Wrapper.jl` that caused the generated wrapper to fail parsing or crash at runtime when wrapping real-world C++ libraries (validated against pugixml 1.15):

- **Template type sanitization on `Ptr{}`-wrapped builtins** — `Ptr{xml_stream_chunk<char>}` was skipping angle-bracket sanitization because the outer `Ptr` triggered `is_builtin`. Now also sanitizes when `<>` are present, regardless of `is_builtin`.
- **STL-internal type check on wrapped inner types** — `_is_stl_internal_type` was called on `Ptr{char_traits<char>}` (starts with `Ptr{`), always returning false. Now extracts the inner type before checking.
- **Destructor finalizers use mangled symbol** — Finalizers generated `ccall((:~ClassName, lib), ...)` which is a syntax error at Julia parse time. Now uses the mangled C++ symbol (`_ZN...D2Ev`) from `deleters_mangled`.
- **`this` parameter namespace prefix stripping** — When a class is `pugi::xpath_query`, the Julia struct is `xpath_query` (no namespace). Now correctly strips the namespace prefix by scanning for the last `::` at angle-bracket depth 0.
- **Namespace-only "class" guard for free functions** — Free functions in a C++ namespace (e.g. `pugi::get_memory_allocation_function`) were parsed with `class="pugi"` and received a spurious synthesized `this` parameter. Now only synthesizes `this` if the bare class name is a known struct type.
- **Operator function name `>` depth confusion** — `operator>=` / `operator>` contain `>` which corrupted angle-bracket depth tracking, producing garbled type names. Now heavily sanitizes `safe_class` and falls back to `Cvoid` for any `operator…` class.
- **Parameter `::` sanitization** — Namespace-qualified types in DWARF parameter lists (e.g. `pugi::xml_attribute`) were emitted verbatim. Added a second sanitization pass to convert `::` and remaining non-identifier characters.

### New: Build Orchestration & Dependency Resolution
- **Zero-Boilerplate Git Dependencies** — `DependencyResolver.jl` introduces native `[dependencies]` blocks in `replibuild.toml` to automatically fetch, filter (via `exclude`), and inject raw external C/C++ git repositories into the Clang compilation pipeline.
- Bypasses the need for BinaryBuilder / JLL packages for local development, guaranteeing full DWARF extraction on arbitrary upstream code.

### New: Cross-Language LTO (Link-Time Optimization)
- **Zero-Cost Abstractions via `Base.llvmcall`** — When `enable_lto = true`, the compiler now emits an LLVM Bitcode payload (`_lto.bc` and `_lto.ll`). The generated Julia wrapper intercepts safe primitive/pointer FFI boundaries and dynamically loads the LLVM IR at parse-time, routing the execution through `Base.llvmcall` instead of `ccall` to allow Julia's JIT to inline C++ code directly into Julia hot loops.

### New: MLIR Ahead-Of-Time (AOT) Thunks
- **Static C++ Vtable Dispatch** — Introduced `aot_thunks` flag in the configuration to statically compile MLIR JLCS thunks directly into `.o` artifacts, linking them into a native `_thunks.so` companion library during the `build()` phase.
- Generated `Wrapper.jl` now conditionally emits purely static `ccall` bindings that bypass the `JITManager` runtime entirely for zero-overhead, statically-verifiable polymorphic execution.

### New: Automated Template Instantiation
- **Declarative Template Resolution** — Added `templates` and `template_headers` to the `[types]` config. The compiler automatically generates dummy C++ source files to force Clang to instantiate the requested types (e.g. `std::vector<int>`), guaranteeing they appear in the DWARF debug metadata for MLIR processing and FFI wrapping.

### Improved: Wrapper Ergonomics
- **Idiomatic Julian Classes** — The wrapper generator now semantically clusters factory functions (`create_circle`), destructors (`delete_shape`), and instance methods from the DWARF metadata to emit high-level, idiomatic `mutable struct` wrappers.
- **Julian Multiple Dispatch** — C++ instance methods are automatically proxied via multiple dispatch (e.g., `area(c::Circle)`) passing the raw C pointers via `Base.unsafe_convert`.
- **Automatic Garbage Collection** — C++ object lifecycles are now safely and natively managed by Julia's GC via implicitly registered finalizers on the generated structs.

## v2.1.0

### New: MLIR JIT Compilation Pipeline

- **JITManager.jl** — New module managing MLIR JIT lifecycle with lock-free symbol cache and arity-specialized `invoke` methods (1-4 args, zero heap allocation)
- **Tiered dispatch** — Functions auto-classified as ccall-safe (Tier 1) or JIT-required (Tier 2). Packed structs, unions, virtual dispatch, and large struct returns route through MLIR JIT transparently
- **ir_gen/ submodule** — `TypeUtils.jl`, `StructGen.jl`, `FunctionGen.jl` for modular MLIR IR generation with topological struct sorting and packed struct marshalling

### New: Wrapper Generator Capabilities

- **Union support** — `mutable struct` with `NTuple{N,UInt8}` backing + typed getter/setter accessors
- **Bitfield support** — Bit-shift extraction for single-byte, `unsafe_load`-based for multi-byte fields
- **Variadic function support** — Typed overloads from `[wrap.varargs]` config
- **Global variable accessors** — `cglobal` + `unsafe_load` wrappers
- **Automatic finalizer generation** — Detects destructors/deleters, generates `ManagedX` types with GC-traced finalizers and `Base.unsafe_convert`
- **Virtual method dispatch** — Generates JIT thunk wrappers for virtual functions
- **Forward declarations** — Opaque/circular struct references handled via forward-declared empty structs
- **Base class member flattening** — Inherited fields prepended in struct definitions
- **Struct padding** — Explicit `_pad_N::NTuple{K,UInt8}` fields for correct memory layout

### Improved: DWARF Parser

- Union, bitfield, global variable, typedef extraction from debug info
- Varargs and virtual method detection
- Robust state-machine rewrite (`parse_dwarf_output_robust`) replacing fragile implicit tracking
- Struct member data — `MemberInfo` with offsets now propagated through the pipeline

### Improved: Compiler

- Multi-level pointer resolution (`T**` -> `Ptr{Ptr{T}}`)
- Reference type resolution (`T&` -> `Ref{JuliaType}`)
- Expanded type map — `ssize_t`, `ptrdiff_t`, `intptr_t`, `int8_t`..`uint64_t`, etc.
- Library search path (`-L`) support
- Const/volatile stripping uses word-boundary regex (no more mangling `"constructor"` -> `"ruor"`)

### Improved: MLIRNative

- JIT execution engine — `create_jit`, `destroy_jit`, `lookup`, `jit_invoke`, `invoke_safe`
- Module cloning, function introspection, type predicates
- `lower_to_llvm` pass pipeline

### Changed: Dependencies

- **Added**: `BenchmarkTools`, `Libdl`
- **Removed**: `Distributed`, `RepliBuildPaths.jl` (451-line directory management system)
- **Julia minimum**: 1.9 -> 1.10
- **Clang compat**: now accepts 0.18 + 0.19

## v2.0.3

- Initial public release with DWARF-based wrapper generation
- Clang.jl integration for header parsing
- Introspection toolkit (binary analysis, benchmarking, data export)
- MLIR/JLCS dialect foundation
