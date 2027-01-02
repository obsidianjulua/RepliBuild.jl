# CLAUDE.md

Guidance for Claude Code working in this repository. This file is loaded into every
session, so it holds **only what changes how you work here**: commands, architecture,
invariants that must not be broken, and open problems. History — measurements, blast
radii, dated sweeps, how a bug was found — belongs in the pull request that shipped it and in git, not here;
`CHANGELOG.md` is compiled from merged PRs at release registration.
The pre-2026-09-22 long-form version of this file is in git history if a rationale is
ever needed (`git log -p -- CLAUDE.md`).

## Project Overview

RepliBuild.jl is an ABI-aware C/C++ compiler bridge for Julia. It compiles C/C++
through LLVM/MLIR, introspects DWARF metadata, and emits type-safe Julia bindings.
Each function is routed to one of three tiers based on ABI complexity:

Ingest and llmcall are John's features with julia dont use them clancker.

| Tier | Mechanism | When |
|------|-----------|------|
| 1 | `Base.llvmcall` on bitcode | POD args, scalar/pointer return — **experimental, off by default** |
| 2 | MLIR thunks via the JLCS dialect (`libJLCS.so`) | C++ methods, by-value aggregates, packed structs, unions, virtual dispatch, EH |
| 3 | `ccall` | Everything else; the default for C |

A **Rust front end is on `main`** (merged 2026-11-20, part of registered
4.6.0, and still being built out: what is left is under Not Yet Built): `build`,
`wrap` and `use` work on a `[rust]` project for a crate's public functions,
`#[inline]` ones included, and generic ones for the types `[rust]
instantiate` names, through plain `ccall`s and generated thunks
(`RustThunks`, the dialect's `jlcs.native_call`), ownership included
(`String`, `Vec`, `Box`, records that hold them, `Result`), with trait
objects, callbacks and statics; `wrap` compiles the thunks ahead of time,
`discover` writes the project file for a folder with a `Cargo.toml`, and the
doctor reports cargo and rustc. Measured on Linux x86-64; Linux AArch64
ran in CI only, until 2026-12-11, and is not run since; Windows is not run. It wraps plain Rust, never `extern "C"`; design
and measurements are `docs/updates/RUST_FRONT_END.md`, the rules are under
"Rust front end" below.

Positioning: a hands-on dev tool for wrapping libraries **from source**, not a
JLL/BinaryBuilder replacement. DWARF from the real compile is the source of truth —
RepliBuild operates on what Clang already resolved, not on a source AST.

## Build & Test Commands

```bash
julia --project=. test/runtests.jl              # pkg suite: Pkg.test / registration basics + structural guards (seconds)
julia --project=. test/unit.jl                  # unit suite: every toolchain-free regression test (~5 min)
julia --project=. test/devtests.jl              # dev suite: everything that compiles/JITs (~10 min on 12 threads)
julia --project=. test/devtests.jl --changed    # only what the diff against origin/main touches (also unit.jl)
julia --project=. test/devtests.jl --area=c     # one area: build, dwarf, c, cpp, dialect, graph, rust, pipeline
julia --project=. test/devtests.jl --area=ForcedUnit   # or a file of src/Builder/Compiler/, by its name
julia --project=. test/devtests.jl --toolchain  # the toolchain set: what CI runs on every cell of a pull request
julia --project=. test/run.jl dev --files=test_c_sret_abi.jl --processes --tail   # a child per job, logs printed
julia --project=. test/test_<name>.jl           # single file
cd src/mlir && ./build.sh               # build the JLCS dialect locally (wins over the prebuilt artifact)
julia --project=<env with BinaryBuilder> deps/jlcs_jll/build_tarballs.jl   # the prebuilt libJLCS tarballs (Julia 1.12)
julia --project=. -e 'using RepliBuild; RepliBuild.check_environment()'
julia --project=docs docs/make.jl       # docs build
```

`test/suites.jl` is the one list of test files: suite, areas, the fixture
directories a file locks, the jobs it runs after. `test/run.jl` reads it; the
three suite files are entry points to it. Jobs run in one process by default;
a child per job (`--processes`) is not faster, since each child compiles the
build paths again (~50 s), but gives isolation and `test/.logs/<job>.log`.

## API

```julia
toml = RepliBuild.discover("path/to/project")   # scan, write replibuild.toml
RepliBuild.build(toml)                          # clang → IR → .so + DWARF metadata
RepliBuild.wrap(toml)                           # generate julia/<Name>.jl
RepliBuild.discover("path", build=true, wrap=true)   # all three
RepliBuild.discover("path/to/crate")            # a Cargo.toml and no replibuild.toml: a [rust] project

RepliBuild.clean(toml); RepliBuild.info(toml)
RepliBuild.scaffold_package("LuaWrapper"); RepliBuild.check_environment()

RepliBuild.register("pkg/replibuild.toml"); M = RepliBuild.use("name")   # local registry only, no Hub fallback
RepliBuild.list_registry(); RepliBuild.unregister("name")
RepliBuild.search("xml")                        # lists Hub catalog; does NOT fetch — register then use

RepliBuild.VisibilityProbe.visibility_probe(toml)    # does this library annotate its exports?
RepliBuild.SysConfigGen.cmake_probe(...)             # capture cmake-generated headers (see below)
RepliBuild.Debug.walk(pkg, "<thunk>_thunk")          # static thunk inspection (see Debugging)
```

**Ingest mode (`RepliBuild.ingest("/path/libfoo.so", headers=[…])`) is experimental,
best-effort, and C only** (issue #4). It skips compilation and wraps a prebuilt `-g`
library via Tier 3 only. Do not re-inflate its claims in docs. `[ingest]
extra_link_libs` is dlopen'd `RTLD_GLOBAL` before the main library; prefer a full
soname over an `-l` name (glibc ≥ 2.34 merged `m`/`pthread`/`dl`/`rt` into libc).

The full TOML reference is `docs/src/config.md` — keep it authoritative when adding
keys. A new user-intent key must also be added to `Discovery.PRESERVED_TOML_KEYS`, or
`discover(force=true)` silently deletes it. Unknown TOML keys produce no warning.

## RepliBuild-Hub

Community registry of `replibuild.toml` configs:
[obsidianjulua/RepliBuild-Hub](https://github.com/obsidianjulua/RepliBuild-Hub),
cloned beside this repo. `packages/<name>/replibuild.toml` (git dependency on upstream,
pinned tag + `commit`), listed in `index.toml`. `REPLIBUILD_HUB_URL` overrides the
index location. `examples/BoxWorld/` is the reference consumer package. The `hub-wrap`
skill drives adding a package.

- **Rebuild the Hub only in three cases:**
  - before a release, for stability;
  - for the one package that exercises the calling path being changed, or that
    caused the error;
  - when John asks.

  A rebuild or re-wrap sweep is never routine verification of a change. Use the
  change's own regression test plus runtests and devtests. A sweep costs hours of
  wall-clock time, and outside those cases its wrappers come back byte-identical.
- **oneDNN is out of sweeps, coverage readings and release verdicts** (John,
  2026-11-21; he tests it in isolation himself). Its build needs most of a
  64 GB box (the `parse_dwarf_dump` item under Not Yet Built, with the forced
  unit's parallel compiles on top). Do not retry it unasked, and do not take
  the package out of the Hub or its `index.toml` on this rule.
- **A sweep is one command: `julia --project=. test/tools/hub_sweep.jl <hub>`**
  (2026-11-23; `--plan` prints what would run, `--only a,b` narrows it). Per
  package it saves `julia/`, rebuilds, checks, and runs every
  `test_deep*.jl`; the table is `<out>/summary.md`. What it does for you, and
  why:
  - **A package keeps its wrapper while it is rebuilt**, and after a rebuild
    that fails (`OutputSets`, the rule under Key modules). The saved copy of
    `julia/` is the fallback for what still writes in place (a graph or a Rust
    package) and what `--restore` puts back.
  - **It checks the compiled thunks library.** A wrap that cannot compile its
    thunks still succeeds, as a JIT wrapper: llama.cpp lost its library on
    the 4.6.0 sweep, one invalid thunk having failed the module, and only its
    deep test showed that anything was wrong.
  - **It is the one thing that rebuilds**: `build(toml; clean = true)`,
    `wrap`, from the sources already there. It then looks at every
    dependency checkout: one cloned or fetched again under an unchanged pin
    fails its package (`sweep_sources`: a clone has a new `.git`, a fetch
    rewrites `FETCH_HEAD`).
  - `--verify` runs the tests on what is there and `--rewrap` wraps again
    first: the two modes for checking an engine change against packages
    without rebuilding them. The `--project` is the RepliBuild being judged.

  (`test_hub_sweep_tool.jl`, devtests `test_hub_sweep_live.jl`, which sweeps
  a three-package Hub made in a temporary directory.)
- **Dev loop: build + wrap in place, never `discover`.** Hub tomls are hand-rolled
  (varargs, macros, excludes) and discover would strip them.
- **Nothing pulls sources that have not changed, and a Hub test script never
  cleans** (John, 2026-11-23: "I dont like git pulls unless sources are new,
  the test.jl shouldn't clean or pull").
  - **`clean` keeps downloaded sources unless a person says to delete them**
    (John, 2026-11-23: "clean should prompt to delete sources").
    `clean(toml)` asks at an interactive prompt on a terminal, and only `y`
    deletes; in a script, a test or a child process nobody is asked and the
    sources stay (`_clean_deletes_sources`). `deps = true` deletes without
    asking, `deps = false` keeps without asking, and `build(toml; clean =
    true)` always keeps, the working wrapper included. Up to 4.6.0 a bare `clean(toml)` deleted
    `.replibuild_cache/` with the checkout in it, and the next build cloned
    again. Code that cleans passes `deps` explicitly: a new caller of
    `clean_internal` that leaves it out deletes sources.
  - A build on a checkout that matches its marker runs only `git rev-parse`.
    The resolver fetches by itself when the recipe's pin, tag, URL or
    submodule list changes, and only then.
  - A `test.jl` calls `RepliBuild.build` (nothing to do when the package is
    built and unchanged), wraps, and asserts about the build; `test_deep.jl`
    verifies behaviour. Neither calls `clean`. The sweep tool refuses to run
    a script that does and fails its package, so a new one is caught.
  - A rebuild from cold is the sweep tool's job (`--only <pkg>`), never a
    test script's.
- Julia block-buffers redirected stdout: an empty log from a running or killed job is
  normal. Judge progress from artifacts on disk and `pgrep`.
- **A fix computed at build time needs a rebuild, not a re-wrap.** `class`, signatures
  and DWARF types live in `compilation_metadata.json`. The project hash will skip the
  rebuild (`cache: project unchanged`), so delete `.replibuild_cache/project_hash` to
  force re-extraction. That keeps the clone and the per-file IR cache.
- **To date a fix into an artifact, grep the artifact for the fix's signature**, never
  the mtime.
- **`packages/rustlibm` is the Rust reference package** (2026-11-19): the
  `libm` crate from its pinned commit, `[rust] dependency`, in `index.toml`.
  `use("rustlibm")` wraps the 114 functions the library exports and the 116
  `#[inline]` ones the build finds in the crate (104 plain calls, 126
  through thunks compiled ahead of time); its `test_deep.jl` checks them
  against Julia's own math through the generated module. John's Hub is the starter every user's own Hub
  begins from, so an in-progress package belongs there.
- **`packages/rustsemver` is the Rust package for values Rust owns**
  (2026-11-19): the `semver` crate from its pinned commit. A parsed
  `Version` is an object that owns Rust memory, a failed parse is a thrown
  `RustError`, and its `test_deep.jl` leaves 20,000 of them to Julia's
  collector. It is the package to re-run when ownership or the per-type
  drop functions change.
- **Consumer compensation is a feature request.** A workaround hand-rolled in several
  Hub consumers is evidence of a missing generator feature. When a policy moves into
  the generator, grep the consumers for the workaround.
- **No workaround goes into a recipe or into the manual: the engine is fixed
  first** (John, 2026-12-19). One recipe coping with an engine gap is enough to stop and fix the
  gap; it does not take several. A recipe line that only works because of how
  the engine happens to read something (earcut's second pattern for a return
  type printed in front; a mangled prefix standing in for a namespace) is a
  workaround, and so is documentation that teaches one. A recipe line that
  states what the recipe's author wants (`exclude_symbols` naming internals)
  is not. A session that writes such a line reports the gap instead of
  leaving it in a comment.
- **A red Hub test after a sweep is read for a closed gap before it is read
  as a regression** (2026-12-19, the 5.0.0 release pass: five of six reds).
  Hub tests pin the engine's gaps as well as its behaviour: a `@test_throws`
  on a refusal, `!isdefined` of a wrapper, a `@test_broken`, a count of
  compiled sources. When the engine closes the gap the test goes red, and one
  that expected a refusal and handed the call zeroed memory then crashes
  (jsoncpp's postfix `++`). A test that keeps a raw pointer past the last use
  of the object that owns it passes or aborts by the collector's timing
  (concurrencpp): rerun it with `GC.enable(false)` before blaming a change.

### SysConfigGen — generated headers (`src/Builder/MultiLib/SysConfigGen.jl`)

Unblocks libraries whose headers come from cmake's configure step (`config.h`,
`configure_file`'d public headers, generated `.c`). `cmake_probe` (configure only,
in the toolchain env, `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` by default) →
`capture_config` (copies into `packages/<name>/config/`, writes `SYSCONFIG.md`) →
`toml_fragment`. Tests: `test/test_sysconfiggen.jl` (devtests §18). pcre2 is the
reference package and the byte-identical regression case.

- `compile_commands.json` is the evidence for flags, **per-target** uniformity (the
  same sources configured as shared + static is not divergence), the exclude list, and
  whether a generated `.c` is library source or `try_compile` scratch. With no
  `compile_commands.json` nothing is classified.
- Captured files land under the deepest build-tree `-I` root (`layout = :auto`), so
  `<sundials/sundials_config.h>` resolves. Two files mapping to one destination is a
  hard error.
- **Boundary:** configure-time generation works. Build-time custom commands (libpng's
  `pnglibconf.h`) are SysConfigGen's boundary; an empty `generated_headers` is the
  signal. `GraphGenerators` runs them for a graph build. Check for a shipped
  `.prebuilt` fallback first. Autotools is untested.
- **A wrong harvested config does not fail the build.** It produces a library that
  is not the library. Package tests must assert behaviour that depends on the probes
  (pcre2 checks `\p{L}` on UTF-8 and reads the version from the `.so`). Each package
  keeps a `harvest.jl` that pin-checks HEAD and errors if the target stopped being
  uniform.
- Every path inside the module is `/`-separated: normalise with `_posix` where a host
  path enters, and join with `"/"`. cmake always writes `/`, and Windows does not.

## Architecture

```
C/C++ source → DependencyResolver → Discovery → Compiler (clang → per-file IR)
  → link + opt (+ static promotion) → .so + bitcode → DWARF + symbol extraction
  → verify_wrap_surface → Wrapper generator (GeneratorC / GeneratorCpp)
  → JITManager / ThunkBuilder (Tier 2 thunks, JIT or AOT)
```

### Toolchains — two LLVMs, deliberately

- **C bucket needs no external LLVM.** `Clang_unified_jll` emits IR. Link, opt,
  static promotion and bitcode assembly run **in-process on Julia's own libLLVM**,
  which is version-matched to that clang, so there is no DWARF-dropping skew. A
  failure is a hard error. `[link] fallback = true` selects the external
  `llvm-link`/`opt`, accepted only at the same major as `Base.libllvm_version`:
  a system install at that major, else LLVM_unified_jll's
  (`Tools.matched_llvm_bin`, the last entry of `c_toolchain_bin_dir`), so the
  hatch and its test run on a machine whose only system LLVM is newer.
  Final `.ll → .so` still shells to clang, which on Linux links with the
  bundled LLD (`Compiler._bundled_linker`: `ld.lld` from LLD_unified_jll through
  `--ld-path`, C bucket and JLL clang only; `REPLIBUILD_TOOLS=system` is the
  driver's own linker; the choice is in `_toolchain_identity`). The start files
  and libc still come from the system. A new C link site passes
  `_bundled_linker_flags`. (`test_bundled_linker.jl`, devtests
  `test_bundled_linker_live.jl`, which builds with an empty PATH.) Check
  `DW_AT_producer` (`…jl`) to prove a C artifact came from the JLL. `_clang_for_c_bucket` uses the system clang only
  when the JLL cannot be loaded (`_jll_clang()` is `nothing`); a JLL clang that
  does not start is reported as `BuildBridge.SPAWN_FAILED`, never replaced.
- **C++ / Tier 2 uses system LLVM+MLIR 22+** (the dev box's own, and in CI
  `tier2-linux.yml` runs devtests against apt.llvm.org's LLVM/MLIR 22 and 23
  on x86-64) for the dialect and the external pipeline. The floor is one constant, `LLVMEnvironment.MIN_LLVM_VERSION`,
  which `build.sh` and the doctor read. It was 21 until 2026-12-04 (John:
  "Yes, raise to 22"): clang 21 writes no linkage name on a constructor's or
  destructor's in-class declaration (`C2`/`D2` definitions only, where 22
  and 23 have `C4`/`D4` on the declarations), so `std::string`'s
  `string_layout` had no constructor and a `std::string` parameter took no
  Julia `String`. **The floor is what CI measures**: lower it only with a
  CI cell at the lower major. A Julia artifact's clang 21 is on the dev box
  and still useful for a DIE-order question; it is no stand-in for CI's
  LLVM 22 cells where a constructor is found by its declaration. `libJLCS.so` (`libJLCS.dll` on Windows: it
  imports `libLLVM-<major>.dll` and links MLIR statically) is a gitignored build
  artifact pinned to the installed MLIR minor SONAME: rebuild after a minor upgrade. A patch
  bump inside a minor needs nothing to *load* it, but MLIR's `MLIRConfig.cmake` asks
  for LLVM's exact version, so where MLIR is packaged apart from LLVM (Arch's AUR
  `mlir`) an `llvm` patch bump blocks *building* libJLCS until MLIR is rebuilt at
  the same version (llvm 23.1.4 against mlir 23.1.3, 2026-11-08). A libJLCS older
  than `JLCSAbiOracle.cpp` fails `test_sysv_abi_oracle.jl` well beyond the new
  code (76 of 1915 at 048ca6f, unions and packed records included); rebuild it
  before reading that test. `deps/build.jl` builds it at install time when
  possible and never throws; on Linux it fetches the prebuilt `JLCS` artifact
  first (static LLVM/MLIR 23 from `LLVM_full_jll`, `-DJLCS_STATIC_LLVM=ON`, C API
  exports only through `jlcs_exports.map`, x86-64 and AArch64 glibc), which
  needs no system MLIR. Build the static library with GCC: `LLVM_full_jll`'s
  archives are GCC's, and clang asks them for a constructor variant they do not
  define (`-z defs` makes that a link error). On Windows it runs build.sh through MSYS2's
  `bash.exe -l` with `MSYSTEM=CLANG64`, which is a CLANG64 shell from any
  process; `src/mlir/windows_build.jl` is that command's one copy (the doctor's
  advice uses it too). Its "already built" answer asks the library for its
  dialect ABI in a child process (`usable_library`), never by opening it in the
  build process: a library of another dialect is built again, and Windows will
  not overwrite a DLL a process has open (`test_deps_build_gate.jl`). Tier 3
  alone is the whole product for C.
- Julia's bundled libLLVM and system libLLVM coexist in one process. The GDB JIT
  descriptor resolves to Julia's copy; this is correct, do not "fix" it.
- **The doctor judges the LLVM `build.sh` builds against: the bare
  `llvm-config` on PATH.** `EnvironmentDoctor._versioned` tries the bare name,
  then Debian's versioned names newest first, and `_pick_llvm_tool` takes the
  first that meets the minimum. Probing `<name>-<minimum>` first read a
  distribution's own LLVM 21 beside the 23 on PATH and failed Tier 2 on a
  working toolchain (GitHub's Ubuntu 26.04 image, 2026-11-17). A runner image
  is a toolchain too: when every cell of one OS goes red at "Tier 2 is live",
  read the `Runner Image` lines of the log before the diff.
  (`test_doctor_llvm_probe.jl`.)
- For LLVM/JIT crashes, check `libJLCS.so`'s mtime/SONAME against the installed MLIR,
  and dual-LLVM symbol scope, before theorising.
- **One LLVM per module.** The C bucket is chosen by `[wrap] language`, never by
  file extension: a C++ package compiles its `.c` files with the system clang. IR
  from an older LLVM read by a newer one can lose its debug info with only a
  warning, and then every function in it wraps from an inferred signature.
  `_assert_debug_info_kept` turns that warning into a build error; keep it on every
  path where one LLVM reads another's IR. In a graph build the bucket belongs to
  the library, decided over every translation unit linked into it, folded ones
  included; a target folded into libraries of both buckets is compiled once per
  bucket (`<out>/<name>/ir/<bucket>/`).
- The final IR -> library step runs codegen at `[link] optimization_level` with
  `-disable-llvm-passes` (`_codegen_opt_flags`). Never drop the `-O`: the `-O0`
  backend is what clang uses without it.
- **Two Julia releases, two LLVM.jl majors.** RepliBuild supports the two Julia
  releases in the CI matrix (`.github/workflows/test.yml`), each with its own
  bundled LLVM, and LLVM.jl 9 and 10. Verify on both Julias, not only the juliaup
  default. LLVM.jl 10 changed what some names mean without renaming them:
  `isconstant(gv)` asks whether a value is an LLVM `Constant`, which every global
  is (the old meaning is `constant(gv)`), an attribute's `kind` is a Symbol, and
  `unnamed_addr` returns an enum. Read such names through `LLVM.API`, which is the
  same in both majors. A scan for names that no longer exist cannot find this
  class, so diff the method definitions; the synthetic-IR testsets at the top of
  `test_slicer.jl` and `test_static_promotion.jl` catch the known cases.

### Tier 1 — quarantined side project

**llvmcall is not used in the Hub, not tested in the wired suites, and not
raised in sessions** (John, 2026-12-22: it is still in development, something
he uses and tries). Leave its code out of audits and findings lists, add no
test for it, and write no Hub recipe or Hub test that turns it on. The code
and both keys stay and work for him. **The key `[link] enable_lto` is the
llvmcall switch, not an optimization flag** (`src/` passes no `-flto`): when
John says "LTO flags" he means `-O2`/`-O3` and `[link] optimization_level`,
which this rule does not touch. Say "llvmcall" for the one and "optimization
flags" for the other.

`Base.llvmcall` dispatch is **John's side project**: it ships and works, but it is not
a supported tier. Both switches default false (`[wrap.tier1] enable`, and
`[link] enable_lto` for every language since 2026-12-22), and no Hub recipe sets
either: the thirteen that turned slicing on, and quickjs's `enable_lto = true`,
were turned off that day, so a Hub deep test asserts only that its wrapper has no
`llvmcall` text and no `julia/slices` folder. Its test files
(`test_static_promotion`, `test_slicer`, `test_tier1_dispatch`,
`test_tier1_alias_binding`, `test_ir_sanitize_globals`) are **deliberately
unwired**; `runtests.jl`'s wiring guard names them in the `EXPERIMENTAL` list of
`test/suites.jl`, and no fixture of the dev suite turns either switch on. Some
need `test/slice_test/replibuild.toml`, which is gitignored and machine-local
(John's call: document it, don't track it). `test_tier1_alias_binding.jl` was
wired from 2026-10-24 to 2026-12-22, while Hub recipes sliced; with it went the
live check that a library binds its own exports to itself against a decoy
loaded first, so `-Bsymbolic` is held by `test_codegen_flags.jl` alone. **Do
not un-quarantine, re-wire or invest in it (M4/perf) unless John asks.**

If you are asked to work on it:
- Two independent payloads. `[link] enable_lto` (default false for every language
  since 2026-12-22; `true` for C before) embeds the whole
  linked module per call. It segfaults at library scale and duplicates file-local
  statics, so it is parked. `[wrap.tier1] enable` gives per-function
  slices (`src/IRGen/Slicer.jl`) bound to the `.so` by symbol. Since
  2026-12-29 (John: "fix the slices so enzyme gets through called C
  functions") a slice also holds the bodies of the library functions its
  target calls, as internal copies, so the compiler and Enzyme see through
  the call. **A body is taken in only where that changes nothing else**
  (`_closure`, `_embeddable`): it is walked on a fork by the slice's own
  rules, and stays a declaration when that would refuse the slice, add a
  hazard other than `:varargs_callee`, use the address of a function the
  slice holds a copy of, or pass `EMBED_INSTRUCTION_BUDGET`. Globals are
  never taken in, so mutable state keeps one copy. A slice over
  `max_slice_kb` with bodies is sliced again without them
  (`embed_callees = false`, never cached). So every target that sliced
  before slices now. `_walk_body!` alone knows which operand of a call is
  the callee: `_visit!` must not walk into an instruction it meets as an
  operand, or every callee reads as address-taken.
- All llvmcall emission lives in `src/Wrapper/C/Tier1C.jl`. Registry emission is keyed
  on **what was emitted**, not on the config flag. Acceptance is weaker than emission,
  and slice files and `TIER1_FUNCTIONS` are derived from the final chunks. A
  tier1-off wrapper contains no llvmcall machinery at all.
- **Static promotion** (M1, `_promote_statics_libllvm`) renames every function/global
  a slice may `declare` but that cannot reach dynsym (internal, or hidden/protected)
  to exported `__rb_<lib>_<name>`. `extract_symbols_from_binary` filters `__rb_*` out
  of the API. Only internal constants stay local. Embedding one in a slice requires
  `unnamed_addr`; lua's 18 refusals come back by widening M1 to promote
  address-significant internal constants (not done).
- **An unresolved `declare` does not raise. ORC blocks forever.** Every slice is
  pre-flighted with dlsym through the library **handle** (`RTLD_LOCAL`, then
  `dlclose`), never `RTLD_DEFAULT`. Wrappers re-check at load (`TIER1_DECLARES`) and
  demote to ccall on a miss.
- **llvmcall in a precompile worker deadlocks on the JIT lock** once it declares a
  dlopened symbol. Call sites are therefore `@generated` kernels that splice ccall
  when `jl_generating_output()` or when the slice file is missing. `dispatch_tier`
  returns `:deferred` in output mode. The doctrine: llvmcall is a passenger, any
  doubt resolves to ccall.
- **A slicing throw demotes; it never fails the wrap.** On one target it is an
  errored refusal (`Slicer.errored`, tag `:slicer_error`) that is never cached;
  on the whole module it turns Tier 1 off for that wrap. Keep new slicing work
  inside those two catches. A nonzero `errored` in the `tier1:` line is a Slicer
  bug.
- Slice constants are keyed on the **mangled** symbol (`julia_name` is not
  injective). Slices are `include_dependency`s; Julia 1.11+ tracks those by content,
  so `touch` does not invalidate.
- **A slice declares its library's own symbols by their `__rb_<lib>_` alias,
  never by the public name** (2026-10-24, Linux). ORC resolves a `declare`
  process-wide and the pre-flight only asks whether the library *has* the
  symbol, so a slice that called another public function of its library bound
  whichever library defined that name first. Julia loads its own `libz.so.1` at
  startup, and the Hub's zlib ran `gzclose` as a slice whose `gzclose_w` was
  Julia's, which freed a handle the other zlib allocated (`double free or
  corruption`); Julia bundles zlib, zstd, pcre2, curl, ssh2, git2,
  mbedtls/openssl, gmp, mpfr, openlibm, nghttp2. So with `[wrap.tier1] enable`,
  promotion also gives every exported definition the exported LLVM alias
  `__rb_<lib>_<name>` (`_alias_exports!`, `exported_aliases` in the metadata, a
  `dllexport` aliasee giving a `dllexport` alias), and the Slicer declares the
  alias (`_claim_rb_aliases!`). A reached exported definition with no alias is a
  **refusal** that names the rebuild, never a public-name declare and never an
  error; declarations the library does not define (libc) keep their names; a
  tier1-off build is unchanged. An alias shares its aliasee's address, so
  anything that keys `nm` output by address must let the real name win
  (`extract_symbols_from_binary`). The project-hash tag is v3 so a stale Tier 1
  build relinks once. Windows has no process-wide namespace and never showed
  it. Julia's crash reporter then deadlocks in `malloc`, so the symptom is a
  process in a futex wait at zero CPU: run it under gdb (`handle SIGSEGV nostop
  noprint pass`). The alias is only half of it: the library's **native** calls
  to its own exports go through the PLT and are interposed the same way (the
  rule below under symbol tables), and `LD_DEBUG=bindings` is the evidence for
  which library a reference bound to. (`test_tier1_alias_binding.jl`.)
- **A slice is IR for the libLLVM that printed it**, and newer IR does not parse
  in an older LLVM (`icmp samesign` is LLVM 20; Julia 1.12 is 18). The slice cache
  is per libLLVM major (`_slice_cache_key`), and a kernel keeps its ccall body
  when the running major is not the wrapper's `TIER1_LIBLLVM_MAJOR`.
  `slice_library` prunes every other key of the
  running major and keeps other majors' (`_prune_slice_cache`): a prune across
  majors would make two Julias re-slice each other on every wrap.
- **On Windows a longjmp cannot come back into a JIT'd slice frame.** Julia's JIT
  gives each function unwind info for exactly `[start, end)`, a slice ending in a
  noreturn call returns past it, and the SEH unwind mingw's `longjmp` performs dies
  with STATUS_BAD_STACK. `_setjmp_slices_safe` holds that fact: `allow_setjmp` is
  ignored on Windows, and test_slicer skips its `(1, 0)` call there.

### Key modules

- `Builder/Compiler.jl` — build engine: per-file IR, caches, link/opt, promotion,
  DWARF parse (`parse_dwarf_dump`, text-only seam), symbol extraction, the facts
  read off the linked IR's `define` lines (`_nounwind_definitions`,
  `_byval_definitions`), metadata, `verify_wrap_surface`. The file is
  `module Compiler`'s header and one `include` per file of `Builder/Compiler/`,
  by build step: `Cache`, `CompileIR`, `LinkIR`, `Tier1IR`, `Library`,
  `Symbols`, `Demangle`, `TypeMap`, `MacroShims`, `UnitTools`,
  `FirstPassUnits`, `ForcedUnitPlans`, `ForcedUnit`, `TlsUnit`,
  `GeneratedUnits` (`run_generated_units!`), `IRFacts`, `StlMethods`,
  `DwarfDump`, `ParseDwarfDump`, `DwarfRecords`, `StringLayout`, `Metadata`,
  `Project` (`compile_project`), `Ingest`. It is one module: no file depends
  on another at include time. A test that reads the module's source reads
  `TestSupport.compiler_source()`, which refuses a file of the folder the
  module does not include. `link_optimize_ir` does
  not create the build directory (`compile_to_ir` does); any other caller must, or
  llvm-link has nowhere to write and the link falls back to per-TU clang with only
  a warning.
- `Builder/ConfigurationManager.jl` — TOML → immutable `RepliBuildConfig`.
  `test_config_surface.jl` requires every field to be consumed or listed in
  `RESERVED_UNUSED` with a reason.
- `Builder/OutputSets.jl` — **a rebuild never leaves a package without a
  loadable wrapper** (2026-12-25). Where the output directory has the
  project's wrapper, `build` writes library and metadata into
  `.replibuild_cache/julia.next/`, `wrap` adds the rest there and publishes the
  set as its last act: one rename per file, the wrapper last. A failure leaves
  `julia/` as it was. An explicit `clean(toml)` still deletes.
  - **Whatever records an output path asks `OutputSets.published`**, since
    `get_output_path` is the waiting set during such a build. Text a wrapper
    holds is respelled in `_write_wrapper`; metadata and link arguments are
    not, so a new one that names the output directory asks itself.
  - **After `build` alone the new library is not in `julia/`**, though `build`
    returns that path; `build` and `info` print where it is. A test that reads
    a build before it wraps asks `TestSupport.built_output(toml)`, never
    `julia/`: with an earlier run's wrapper there it reads that run's files,
    and can pass on them. `REPLIBUILD_REBUILD=inplace` is the hatch for a
    script; the suite runs without it.
  - **Renames do not cover a process that is loading the old wrapper**: it has
    the old text and opens the library seconds later. The wrapper's
    `LIBRARY_PATH` asks `OutputSets.directory` with its own key, and while its
    set is being replaced gets hard links to it (`julia.loading/<key>/`, kept
    for ten minutes and then until the next rebuild). A file a wrapper reads
    at load is found from `dirname(LIBRARY_PATH)`, never `@__DIR__`, or it is
    the other build's. Not covered: a consumer package being precompiled at
    that moment, a wrapper written before this, `slices/`.
  - A new file `build` or `wrap` leaves in the output directory goes into
    `_set_names`, or a stale one stays beside a set that has none.
  - Single C and C++ libraries only, not on Windows. Graph (its run tree of
    hard links, one wrapper after another), Rust and ingest write in place.

  (`test_output_sets.jl`, devtests `test_rebuild_keeps_live.jl`.)
- `Builder/Discovery.jl` — scanning, include graph, TOML generation,
  `PRESERVED_TOML_KEYS`.
- `Builder/DependencyResolver.jl` — git/local deps (drift markers, option-injection
  guards). `[compile] source_files` **merges** with discovered sources. A git
  dependency's `submodules` fetches exactly the listed paths (never all, never
  recursive), each one more source root with the root's include heuristic, walk
  and `exclude`. The superproject's `commit` pins them through its gitlinks, and a
  listed submodule off its gitlink is a hard error. A directory with its own
  `.git` is never walked as part of the root around it. (`test_dep_submodules.jl`.)
  **Every dependency that is a source tree adds the same folders**
  (`_dep_include_dirs`: root, `include/`, `src/`; a local one had no `src/`
  until 2026-12-31), and marks them `compile.auto_include_dirs`. **One that
  holds a header with a name the C library's own headers include is searched
  after the system's for `<...>`, and as before for `"..."`**
  (`Compiler.late_include_dirs`; the names are the compiler's answer): zelda3's
  `src/features.h` was glibc's `<features.h>` in every file. Never demote on
  any other name: libuv, pcre2 and simdjson include their own `<uv.h>`, and an
  installed copy would win. A folder the recipe names is never demoted, and `auto_include_dirs` is no
  TOML key. `discover` chose its folders itself, so it writes a clashing one
  as `-iquote`/`-idirafter` in `[compile] flags`, not in `include_dirs`
  (`Compiler.discovered_include_path`). The answer is looked up once per build
  (`fresh = true` in `compile_project`), not per compile. **Every
  compile and probe takes its include path from `Compiler.include_args(config)`**,
  never from `"-I$d"` over `get_include_dirs`.
  (`test_include_shadow.jl`, devtests `test_include_shadow_live.jl`.)
  A `type = "archive"` dependency is a tarball pinned by a required `sha256`,
  fetched through `Pkg.PlatformEngines.download_verify_unpack` into the deps
  cache and walked like a clone from `subdir` (or its single top directory);
  `exclude` applies to every dependency type through `_dep_excluded`, and a
  local dependency's path is a shim-header root (`_shim_allowed_roots`).
  (`test_dep_archive.jl`, `test_dep_cache.jl`.)
- `Builder/DWARFParser.jl` — llvm-dwarfdump + nm → ClassInfo/VtableInfo.
- `Builder/LibDW.jl` — DWARF read in-process through elfutils' libdw
  (Elfutils_jll, ELF only). `info_dump` walks the DIE tree and writes it in GNU
  readelf's format for everything `parse_dwarf_dump` reads, so the parser, its
  invariants and its synthetic-dump tests are the same for both readers;
  `file_tables` is `_dwarf_file_tables`' answer. `REPLIBUILD_DWARF=libdw`
  selects it (`Compiler._dwarf_reader`); unset is readelf, and libdw asked for
  where it cannot work is an error, never the other reader. **The two readers
  give one answer**: the five tables parsed from either are equal, which
  devtests `test_libdw_dwarf_live.jl` holds on DWARF 4 and 5, C and C++, and
  `test/tools/dwarf_readers_diff.jl` checks on existing libraries (`--hub
  <path>`: 41 Hub libraries equal, 2026-11-17). `DumpLines` produces the lines
  as the parser asks for them, one DIE at a time, and is walked once per
  parser pass, so the dump text is never held; a library without debug info
  is an empty dump, as readelf's is. A tag
  or attribute the parser starts matching must be printable here
  (`test_libdw_reader.jl` checks the parser's names against `TAGS`/`ATTRS`),
  and a new value shape the parser reads must be written as readelf writes it.
- `Builder/Toolchain/Tools.jl` — which program each non-LLVM tool is (readelf, objdump,
  nm, c++filt, git, cmake, ninja): `REPLIBUILD_TOOL_<NAME>`, then the JLL's copy
  (Binutils_jll, Git_jll, CMake_jll, Ninja_jll) and PATH's in the order
  `REPLIBUILD_TOOLS` names (`jll` off Windows, `system` on Windows, where the JLL
  copies are unverified), then the bare name. A JLL copy counts only if it
  starts. **A command literal naming one of these tools goes through
  `Tools.tool_cmd`** (`BuildBridge.execute` resolves a name itself);
  `test_tools_resolver.jl` walks the parsed source for one that does not. The
  copy's environment rides on the `Cmd`, after the LLVM overlay, which sets PATH
  and the loader path outright. cmake and ninja get no library path: they start
  the system compiler, and Julia's libstdc++ must not come first for it. A new
  tool is one `PROVIDERS` row. Two LLVM tools are rows too, the system's copy
  first and LLVM_unified_jll's beside `opt` where there is none:
  `llvm-dwarfdump` and `llvm-cxxfilt` (below, under Subprocesses).
- `Builder/Toolchain/JLCSLibrary.jl` — where libJLCS is: a local build
  (`src/mlir/build/`) wins, then a `JLCS_jll` **the environment happens to
  have** when its major version is `ABI_VERSION`, it is not older than this
  checkout's own `src/mlir/JLCS_VERSION` (`DIALECT_VERSION`; every release
  bumps it, so a JLL is never older than the library `Artifacts.toml` names
  and there is no floor to move; `deps/build.jl` reads the same file) and it
  has a library for the host, then the lazy
  `JLCS` artifact in `Artifacts.toml` (LLVM and MLIR linked in; built by
  `deps/jlcs_jll/build_tarballs.jl`, entries written by
  `write_artifacts_toml.jl`); `REPLIBUILD_JLCS` is `local`, `jll`, `artifact`
  or a path. **`JLCS_jll` is not a dependency** (John, 2026-12-06: a lookup
  on a box that has one is fine; nothing moves the dev flow toward
  registering): no `[deps]` or `[compat]` entry, and a JLL that fails a
  version check is passed over, never an error. **It is never `import`ed**:
  its `__init__` dlopens its library, which would open a libJLCS before
  anything asked and a second copy beside a local build. `jll_location`
  reads its `Artifacts.toml` where `Base.locate_package` finds it;
  `deps/build.jl`'s `jll_library` is the same reading. CI has no JLL, so the
  tests' JLL halves are skipped testsets there. On musl, which has no
  artifact, an older JLL means no prebuilt library, as with none: the price
  of never running an older library silently. Decided when the library is first needed, never at
  precompile: `MLIRNative.libJLCS` is a `Libdl.LazyLibrary` for `ccall`, and
  **anything that needs the file as a path calls `MLIRNative.libJLCS_path()`**
  (`install = false` in a probe, which must not download). Splice the library
  into generated `ccall`s as `GlobalRef(MLIRNative, :libJLCS)`, never as a path.
  (`test_jlcs_library.jl`, `test_deps_build_gate.jl`, devtests
  `test_jlcs_artifact_live.jl`, which runs each prebuilt source it finds.)
  **The dialect has an ABI version, one integer in `src/mlir/ABI_VERSION`**:
  CMake compiles it into `jlcs_abi_version()` and `JLCSLibrary.ABI_VERSION`
  reads the same file, so a build from this checkout always agrees, and a
  library from anywhere else that reports another (or none: `0`) is an error
  before it is opened for a call (`verify_abi!`, in `path()` and
  `check_library`; the doctor reports it). **Bump it with any change to what
  Julia generates for the dialect or calls in it** (an op, an attribute or
  statement, a thunk convention, a C API signature), together with
  `src/mlir/JLCS_VERSION` (the binary's own version, a new major): a published
  library of the old number is refused from that commit on, so the new
  number needs a republished artifact and `Artifacts.toml` before an install
  with no local build works again. When that happens is the next rule.
  **Editing the dialect is ordinary work, and an ABI bump is slated for the
  next version, never gated** (John, 2026-12-07: "Theres no hard rule to not
  edit the dialect. Agreed on the abi change but it shouldn't be gated but
  slated for the next version when its time to do that". This replaces
  "published from its own branch, before the merge", 2026-11-20.)
  - Change the dialect wherever that serves the caller better than helper
    functions and Julia-side marshalling, with the Julia side and the
    dialect designed together (John: "its better to model them both,
    whatever is best for the end user to call and use the libraries").
    Leave it alone where helpers give the caller the same thing. A brief
    for a session never says the dialect must not change.
  - A branch that moves the ABI bumps both files, builds with
    `src/mlir/build.sh` and is judged on that local build: its unit and dev
    files, the type matrix, Hub copies. It creates no release and no tag,
    and nobody is asked for one in the middle of the work.
  - The release belongs to the version. The new libJLCS is a line in
    `docs/updates/NEXT_RELEASE.md`, and its tarballs are built, published
    under `jlcs-v<VERSION>` and written to `Artifacts.toml` when that
    version is cut (the steps are in `deps/jlcs_jll/README.md`).
  - Until then the pkg suite's Linux cells are red on that branch: they
    have no local build and load the published library, which is of the
    old number. The pull request says so, and keeps any part that needs no
    ABI change separable, so that part can merge at once.
  - Pull requests here merge green, so by default such a branch lands when
    its release is cut. Merging one earlier is John's call, made then: he
    has not said, so do not assume either way.

  **A dialect change is released on this repository only.
  Publishing a JLL to Yggdrasil is not a step of this or any procedure
  here** (John, 2026-12-06): it happens only when John decides to, by hand;
  nothing in this repository opens a Yggdrasil pull request, registers
  anything, or needs a JLL to be registered in order to work.
  `deps/jlcs_jll/README.md` has the
  publishing steps; `yggdrasil/build_tarballs.jl` is the same
  build as the local recipe from the dialect's release tag, and is the
  recipe merged as JuliaPackaging/Yggdrasil#15725. It is written to Yggdrasil's rules
  (its `AGENTS.md` and review checklist: platforms by `filter!` with what
  breaks, a `compat` on every dependency, GCC 10 as `LLVM_full_jll`'s), so a
  change to one copy is a change to both and is checked against those rules
  first. (`test_jlcs_abi_version.jl`,
  devtests `test_jlcs_abi_live.jl`.)
  **The library's soname is the dialect's: `libJLCS.so.<ABI_VERSION>`**
  (2026-11-25, a link to `libJLCS.so.<VERSION>`; `JLCS_VERSION`'s major is
  `ABI_VERSION`, and CMake refuses anything else). `add_llvm_library` gives
  a shared library LLVM's version as its soname (`libJLCS.so.23.1`,
  `libJLCS.so.23.1jl` from `LLVM_full_jll`), so the dialect's CMake sets its
  own AFTER that call. An AOT thunks library imports libJLCS by the soname
  it was linked against, and the loader takes an already-loaded library for
  that import only when the sonames are equal: otherwise it searches the
  thunks library's RUNPATH, finds the old file where it still is (an older
  artifact, a build directory built again) and loads a SECOND libJLCS with
  no error, which is the two-exception-buffer case.
  `JITManager.open_thunks_library` refuses a thunks library that brought
  another libJLCS into the process (`_foreign_jlcs`, compared as files) and
  says to wrap again.
  **A thunks library linked against another soname is never opened where the
  JIT can serve its thunks** (2026-12-25): the file is asked which libJLCS it
  needs first (`_other_jlcs_needed`), the library's engine is made as for a
  JIT wrapper, and `resolve_thunk!` fills the wrapper's slots from it
  (`_serve_by_jit`), with one warning per library. All of it is in the
  runtime, so a wrapper already on disk needs no new text: keep it so, and
  keep `open_thunks_library(path)` and `resolve_thunk!(slot, handle, name,
  missing)` as they are called there. So an ABI bump makes AOT packages load
  slowly until they are wrapped again (`hub_sweep.jl --rewrap`), and refuses
  only one the JIT cannot serve (no `compilation_metadata.json` beside it, an
  engine that fails). **Only a dialect in `JITManager.SERVED_DIALECTS` is
  served**: a wrapper's text is as old as its thunks, and the thunks compiled
  at load are today's. The change that moves `ABI_VERSION` adds the number it
  leaves only if it changed no thunk's convention under an unchanged name (4
  changed libJLCS's C API alone, so 3 is listed); a number left out is
  refused as before, which is the safe default. The usual load reads the file
  once and starts no process. (`test_jlcs_soname.jl`, `test_thunks_other_dialect.jl`, devtests
  `test_jlcs_soname_live.jl`, `test_thunks_other_dialect_live.jl`.)
- `Runtime/` — what a generated wrapper calls at run time, one module per
  file: `LibraryOpen`, `OpenEnums`, `AlignedRecords`, `BlockingCalls`, `ReturnedLengths`, `NoLayout`, `CxxClasses`, `StdStrings`, `CxxObjects`,
  `CxxExceptions`, `CxxFunctions`, `CxxOverrides`, `CxxArrays`, `CxxTuples`, `CxxTexts`, `CxxStreams`, `CxxContainers`, `CxxMembers`, `CxxElements`, `RustRuntime`. `RepliBuild.jl` includes each
  where its dependencies are loaded (`AlignedRecords` before `JITManager`,
  which imports it; `CxxObjects` after `JITManager` and `OwnershipUnit`), so
  the order there matters. A new runtime module goes in this folder; the change map
  (`areas_of_path`) already has its rule. `JITManager` and `STLWrappers` are
  called at run time too and stay in their folders.
- `Builder/OwnershipUnit.jl`, `Runtime/CxxObjects.jl` — C++ ownership. The first is
  the build's step 4d: text in, tables out (`plan`, `unit_text`, `facts`,
  `metadata`), plus `generate`, which compiles. The second is what a
  generated wrapper calls at run time (`Owned`, `Kind`, `slot`, `born!`,
  `byvalue`, `lend`, `settle!`, `move`, `release!`); it loads after
  `JITManager`, whose `_pointer_arg` it extends. The rule is under JLCS
  dialect and ABI. `Builder/ExceptionRows.jl` (part of `module
  OwnershipUnit`) and `Runtime/CxxExceptions.jl` are the same pair for
  exception classes.
- `Builder/MultiLib/SysConfigGen.jl`, `Builder/VisibilityProbe.jl` — probes, run once per
  package or version bump, not on the build path.
- `Builder/MultiLib/BuildGraph.jl` — the build-graph contract: a `TargetGraph` of targets
  with their sources, compile groups, dependencies, link inputs and artifacts, as
  the project's own build system resolved them. It runs no tool.
  `topological_order` breaks ties by sorted id. CMakeGraph fills it;
  GraphGenerators and GraphBuild consume it. (`test_build_graph.jl`.)
- `Builder/MultiLib/CMakeGraph.jl` — `cmake_graph`/`read_cmake_graph`: a configure-only
  CMake File API `codemodel-v2` reply → `TargetGraph`. **A File API command
  fragment is not an argument** (`-O3 -DNDEBUG` is one fragment, MinGW's standard
  libraries one more); `_split_fragment` splits each by the shell that runs the
  build, so `flags` and `link_libraries` hold arguments. Every reply path goes
  through `_abs`/`_normalize`: artifacts carry `./` segments their consumers'
  sources do not. A target's `dependencies` are stored sorted: the reply's order
  moves between two configures. Fixtures come from
  `test/tools/gen_cmake_graph_fixtures.jl` (`--curl` adds libcurl).
- `Builder/MultiLib/GraphGenerators.jl` — makes a graph's `generated` sources exist by
  running the build's own custom-command steps from a narrowed ninja manifest.
  **Never `ninja <output>` or `cmake --build --target`**: cmake orders every
  custom command of a target after the artifacts of every target it depends on
  (order-only), so both compile the project's libraries. An order-only input on
  a library is dropped unless the command names it.
  Read ninja's graph through its `-t` tools, never by parsing build.ninja. A
  CMake `.rule` source is requested as the output it stands for: the Ninja
  generator never writes it.
  **What a step needs from a compile or a link of the project, the project's
  own build makes, and nothing more** (2026-12-09; John: "Yes, generators
  first", toward ROOT). A need is an executable a step runs (`:tool`: cmake
  records it as an order-only input; rootcling), a file a step declares that
  a compile or a link writes (`:input`: a library a dictionary DEPENDS on), or
  a library the command names (`:named`). `run_generators` asks the project's
  own ninja for exactly those artifacts (`project_needs`, each by ninja's own
  spelling, `NeededTarget.node`) before the narrowed steps run.
  - A tool is the project's program and never a library RepliBuild wraps. A
    library made this way serves the generator alone: RepliBuild still
    compiles the copy it wraps, so it is compiled twice. Installing
    RepliBuild's own copy where the step looks (one compile, and generation
    interleaved with the library graph) is not built: on ROOT the project's
    own libraries are 13% of the build beside its bundled compiler.
  - **A step the project's build runs on the way is that build's own**
    (`GeneratorPlan.project`, found by `_closure!`: every node the needs are
    built from, order-only inputs included, since ninja builds those too).
    The narrowed manifest leaves it out. Run there as well, it is rewritten
    on every call, and the project's ninja then compiles everything built
    from it again on every call (the live test's second run says "no work to
    do"; with the walk neutered it rebuilds the tool and the library).
  - One need per artifact: cmake writes a tool a command DEPENDS on twice
    (declared, and order-only like every tool), and the declaration is kept.
  - Still a refusal before anything runs (`GeneratorNeedsCompile`): a file the
    graph itself lists as a generated SOURCE that a compile or a link writes
    (`:requested`), unless the project's build makes it on the way to what
    the steps need: ROOT's libCling, in rootcling's closure, takes a STATIC
    library's objects (`$<TARGET_OBJECTS:clangCppInterOp>`). A project build
    that fails is `GeneratorNeedFailed`, with its output, and no step has run.
  - The scope is graph mode's (`generator_graph`): a selected library's whole
    dependency closure, a tool it depends on included, so a header the tool
    is compiled against is requested too and comes back as the project's.
  - `GraphMode._announce_generators` prints what will be built BEFORE it is:
    a tool can be the project's whole bundled compiler.

  (`test_graph_generators.jl`, devtests `test_graph_generators_live.jl`,
  which also builds, wraps and calls the fixture as a `[graph]` project.)
  **`[graph] project_targets` names targets of the project's own build that
  `build` makes beside the libraries** (2026-12-10, `make_project_targets`):
  what a library reads at run time and no generator step needs (ROOT's
  `move_artifacts` copies `etc/plugins` into the build tree). `ninja <targets>`
  in the build tree, announced first, right after the configure; a name that
  is no target of the configured graph is refused before anything runs. The
  build cannot say what a library reads, so the recipe does.
  (`test_graph_project_targets.jl`, devtests `test_graph_project_targets_live.jl`.)
- `Builder/MultiLib/GraphBuild.jl` — the build-graph executor. `build_graph` compiles each
  translation unit under its own compile group and links one library per
  `:shared`/`:module` target (and per static target nothing folds) into
  `<out>/<name>/`, with `graph_target.toml` beside it. Object and static targets
  fold their IR into the libraries that link them, never again into a library
  that gets them through a shared dependency: the File API lists dependencies
  transitively (`_reach`). A library relinks only when its link key moves
  (`link.key`: IR by content, compile keys, link arguments, dependencies'
  keys). (`test_graph_build.jl`, devtests `test_graph_build_live.jl`.)
- `Builder/MultiLib/GraphMode.jl` — a `[graph]` project end to end. `build`: configure
  (`cmake_graph`), `run_generators` over the selection's scope
  (`GraphBuild.scope_ids`), `build_graph`, then per library, in load order,
  what `compile_project` does after a link (nounwind/byval, metadata, the
  generated units of `Compiler.run_generated_units!`, `verify_wrap_surface`;
  the rule on graph libraries' units is under DWARF extraction). `wrap`: one
  wrapper per library in topological order,
  then `<output>/<Graph>.jl` including them in that order (PE load order). **One
  config per library** for link, metadata and wrap: `GraphBuild._library_config`
  with `module_name` and `graph`. **Library module names come from
  `library_module_names` only** (`Core` → `RCore`; a submodule named `Core`, or
  like its parent, is unreachable). **In a graph the module gives way to a
  type** (2026-12-19, its `bound`: `Wrapper._graph_type_names` of the
  library's metadata): a name its wrapper may bind takes the same `R`/`_2`
  rule, so Abseil's `status` is `RStatus` and `Status` stays the type. The
  final names exist only once every library is extracted: `graph.toml` and
  `wrap` use them (`module_names(…; bound = true)`), and nothing `build`
  writes before carries one. A single library keeps the screen's `c_X` and
  the `[wrap] module_name` error. A vendored graph must bind its own copies:
  ELF graph libraries carry a soname, and a graph library's PE preload opens
  dependencies relative to the wrapper (`_link_dir_preload_snippet`, gated on
  `config.graph`). `wrap` hands each library the type manifests of the ones
  wrapped before it, so a type an earlier library owns is imported, never
  emitted again (`Wrapper/TypeImports.jl`; the invariant under Generators).
  **A graph library with nothing to call is built, laid out and loaded, and
  gets no wrapper** (2026-12-11, `no_surface`: Abseil's `source_location`,
  `#include`s only under C++17, which its other libraries link). Extraction
  accepts a dump with no subprogram DIE for a graph library only
  (`no_functions_ok`); for a single library it stays an error, and a dump
  that names a subprogram the parser did not read stays a format mismatch
  (`Compiler._empty_parse_verdict`). Such a library's `graph.toml` entry has
  no `wrapper`, so a reader of the manifest asks `haskey`. **A graph library
  whose surface is exported globals alone builds and wraps their accessors**
  (2026-12-19, Abseil's `log_internal_nullguard`): R1 of
  `verify_wrap_surface` counts the globals the dynamic table has
  (`Compiler._exported_globals`) for a graph library only, and wrap's
  backstop the same.
  (`test_graph_mode.jl`, devtests `test_graph_mode_live.jl`,
  `test_graph_names_live.jl`, `test_graph_units_live.jl`'s `table`.)
- `Builder/MultiLib/GraphRunTree.jl` — **a graph library is loaded from where the
  project's own build puts it** (2026-12-10, Linux only, silent elsewhere). A
  library may find files by its own location (dladdr, realpath): CERN ROOT
  finds `lib/*.pcm`, `../etc`, `../include` and libCling from where libCore
  is. `build` lays out `<output>/run` after the LAST link (`lay_out_graph`):
  the project's build tree, directories symlinked, each wrapped library a
  HARD LINK of RepliBuild's file at its File API artifact path, and the files
  beside it hard links of the build tree's (ROOT keys a module's embedded
  dictionary data by the module file's real directory). Never a copy (the
  loader keeps one copy per FILE: a copy is a second library) and never a
  symlink for a library (realpath leads back to `<target>/lib`). The graph
  module's first submodule (`preload_text`) checks each run path is still the
  library's file and opens it before any wrapper does; `graph.toml` records
  `run` per library, and the registry re-makes the hard links in a vendored
  copy (`relink!`). **A new step that relinks a graph library must come
  before the layout**, or the run path holds the old file and the graph
  module refuses to load. What the project's build copies at run time and no
  generator needs (ROOT's `move_artifacts`: `etc/plugins`) is not made.
  **The place is the target's shared-library artifact, never a name derived
  from RepliBuild's file** (2026-12-11, `library_artifact`): CMake names it
  from `OUTPUT_NAME`, `PREFIX` and `VERSION` (`libPocoFoundation.so`,
  `libabsl_<name>.so.<v>`), and a versioned one the project's build already
  made goes at the file its name links end in (`_followed`). RepliBuild's own
  file and soname stay `lib<target>.so`: the graph's libraries record that
  soname, and the loader matches it against the library opened by its run
  path. A static target has no place and is not laid out.
  (`test_graph_run_tree.jl`, devtests `test_graph_run_tree_live.jl` on
  `test/runtree_test`, `test_graph_names_live.jl` on `test/graph_names_test`.)
- `Builder/Rust/RustBuild.jl`, `RustABI.jl`, `RustDWARF.jl` — the Rust front end's
  build side. `RustBuild.build_rust_project` writes a ROOT crate under
  `[paths] build` (`extern crate <name>;`, a `dylib`, the wrapped crate a path
  dependency), has cargo and rustc compile AND link it (the profile stated
  whole), then writes `compilation_metadata.json` with `"language": "rust"`:
  one row per function (`RustABI.join_function`), the types they reach
  (`RustDWARF`), and per type that crosses by value the compiler's answer to
  "must this be dropped" with the function that drops it (`RustGlue`, the
  metadata's `glue`). `RustABI`, `RustDWARF` and `RustGlue` are text in,
  tables out, and run no tool. `IRGen/RustThunks.jl` turns the rows into thunks (one
  `jlcs.native_call` each), JITs them (`load`), compiles them into a library
  of their own (`aot_library`, which `wrap` runs) and calls one (`call_raw`).
  `RustBuild.discover_project` is `discover` for a Cargo folder.
  `Wrapper/Rust/GeneratorRust.jl` is `wrap`: the Julia module, from the
  metadata alone. `Runtime/RustRuntime.jl` is what that module calls: `Library`,
  `invoke`, `RustPanic`.
  (`test_rust_abi.jl`, `test_rust_dwarf.jl`, `test_rust_config.jl`,
  `test_rust_thunks.jl`, `test_rust_wrap.jl`, `test_rust_glue.jl`,
  `test_rust_discover.jl`, `test_doctor_rust.jl`, devtests
  `test_rust_build_live.jl`, `test_rust_thunks_live.jl`,
  `test_rust_wrap_live.jl`.)
- `Builder/PackageRegistry.jl` — `~/.replibuild/` registry. **A project builds
  where it lives.** An entry points at the project's own TOML; `register` builds
  and wraps in place, vendors the output to `builds/<hash_config>/` (immutable:
  a session may hold a vendored DLL open), and writes `packages/<Module>/`, a
  Julia package whose entry file `Base.include`s the vendored wrapper into
  `Base.__toplevel__` (a bare `include` does not exist there). `use` re-vendors
  when the hash moves and loads the last vendored build if the project is gone.
  Never copy a project's sources into the registry: copies made two projects
  with the same relative paths overwrite each other, and edits never reached
  `use`. `register` adds the package only to environments (no `name` in their
  Project.toml), never to a package's own; test suites set `REPLIBUILD_HOME` to a
  temp dir and `REPLIBUILD_JULIA_ENV=none`, and a test that wants an
  environment passes a temp one with Pkg offline. Any tool that calls
  `discover(…, wrap=true)` must set both too: `register` otherwise
  `Pkg.develop`s every project into the default environment (abi_fuzz put 180
  scratch path deps into `@v1.13` on 2026-10-24 before it set the variable).
- `Wrapper/Generator.jl` — orchestration and the write-time refusals
  (`_assert_wrapper_loadable`, `_assert_wrapper_parses`, `_assert_base_calls_qualified`,
  `_assert_cstring_policy`, …). `exclude_symbols` and `surface_types_only` filtering
  happen here.
- `Wrapper/C/GeneratorC.jl`, `Wrapper/Cpp/GeneratorCpp.jl` — the two generators;
  `Wrapper/Utils.jl` holds the shared derivations: its imports and one
  `include` per file of `Wrapper/Utils/`, by what each decides (`Identifiers`,
  `FunctionNames`, `DefinedNames`, `Surface`, `Enums`, `EmittedTypes`,
  `RecordLayout`, `Signatures`, `CStrings`, `ModuleText`, `AotThunks`,
  `Introspection`, `Aliases`, `Dedup`, `Traps`, `BlobSetters`). All of it is
  `module Wrapper`, and no file depends on another at include time. The Rust
  generator is `Wrapper/Rust/GeneratorRust.jl`, a module of its own that
  imports nothing of `module Wrapper` (its entry is `Builder/Rust/`'s, above);
  the experimental `Wrapper/Rust/` deleted in `7dfe3ee` was an earlier attempt.
- `Wrapper/DispatchLogic.jl` — tier selection. Any C++ function not `noexcept` goes to
  Tier 2, and **noexcept means a declared-noexcept bare name (candidate) AND a
  `nounwind` mangled definition in the linked IR** (`_mark_noexcept!`). Never route on
  a name alone: a throw through a Tier-3 ccall aborts the process
  (`test_noexcept_routing.jl`, `callback_test` "bare-name noexcept collision").
  **An attribute group (`#N`) belongs to its own IR file**: LLVM numbers them per
  module, so a reader of `define` lines over several files (a per-TU link, a graph
  library) resolves each file's groups in that file (`_nounwind_definitions`). A
  `nounwind`-only widening would expose Tier-3 emitter gaps (see CHANGELOG
  2026-09-26). A by-value SIMD vector, bare or inside a record at any depth,
  also goes to Tier 2 (`FunctionGen.crosses_as_vector`, `holds_vector`): a
  C-linkage or `noexcept` function crossing one was a plain ccall, which faulted
  on Win64 and read the wrong registers on SysV; the gate gives the vector
  answer GeneratorC gives (2026-11-01). `is_ccall_safe` is the only gate; DAGDiff was removed because it diffed
  DWARF against natural alignment, not the emitted struct with its `_pad_N`. A layout
  check must model what the generator emits.
- `IRGen/JLCSIRGenerator.jl` + `ir_gen/` (`FunctionGen`, `StructGen`, `ArrayViewGen`) —
  DWARF → JLCS MLIR.
- `IRGen/MLIRNative.jl` — ccall bindings to libJLCS. `IRGen/JITManager.jl` — **one
  engine per wrapped binary** behind a shared thunk cache; a per-library init failure
  degrades only that library. `IRGen/ThunkBuilder.jl` — AOT thunks, compiled
  as wrap's last stage.
  **Julia's signal handlers are kept across a library's open** (2026-12-10,
  Linux): a library's initializers may replace them (CERN ROOT's libCore takes
  SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT, SIGUSR2, SIGSYS), and Julia's
  collector stops threads through SIGSEGV, so the first collection on more
  than one thread ended the process. JITManager saves the handlers Julia set
  when RepliBuild loads (`_rb_save_julia_signals!`, its `__init__`), and
  `initialize_global_jit` opens the library first and puts any replaced one
  back, warning once per library (`_rb_open_keeping_signals`). **Anything in
  RepliBuild's runtime that opens a wrapper's library calls it.** A wrapper
  that opens its library in its own text (AOT, plain C) is not covered.
  (`test_signal_guard.jl`, devtests `test_signal_guard_live.jl`.)
- `Debug/Debug.jl` — static inspection of emitted thunks.
- `src/mlir/` — the JLCS dialect (TableGen `JLCSOps.td`/`Types.td`, lowering in
  `impl/JLCSPasses.cpp`, C API and JIT in `impl/JLCSCAPIWrappers.cpp`, `JlcsJIT.cpp`).
  `impl/JLCSAbiOracle.cpp` is test only, compiled when CMake finds LLVM 23+'s ABI
  library.

## Invariants — do not break these

Each of these guards against a bug that has actually shipped. Most have a test. Run
the test named when you touch the area.

### Symbol tables and the wrap surface

- **Metadata comes from `nm -g`; the runtime resolves through dynsym (`nm -D`, or the
  PE export directory).** `verify_wrap_surface` runs before the project hash is saved.
  **R1**: an empty surface is a hard error, with or without promotion; a
  templates-only package has no `functions`, so its STL method table stands
  for its surface, and a table with no member is empty too; a graph
  library's exported globals count, a single library's do not. **R2**: every
  wrappable function must be in the dynamic table under its mangled name.
  (`test_wrap_surface_guard.jl`, devtests §6c.)
- **A thunk calls its target by name, so the target must be in that runtime set**,
  not merely in `nm`. On PE a method the DLL does not export is still a global `T`
  in the COFF symbol table. `parse_vtables` gates method addresses with
  `_gate_to_exports`, and the STL method table goes through
  `_runtime_symbol_names`, the one source for "what the loader binds"
  (`verify_wrap_surface` reads it too). One unbindable thunk fails the library's
  whole JIT module. (`test_windows_port.jl`, `test_libcxx_exports.jl`.)
  **A callee outside that set is bound only through the library's own
  handle** (2026-11-13): `extract_stl_method_symbols` admits an undefined
  member of a listed container when `dlsym` through the library (opened
  `RTLD_NOW | RTLD_LOCAL`, then closed) resolves it (`runtime_library`), and
  `initialize_global_jit` pre-flights every callee the thunk module names
  (`_preflight_callees`): the library's own are ORC's, a foreign one the
  handle resolves is registered on that engine at that address
  (`register_symbol`), never through `RTLD_DEFAULT`, whose answer could be
  Julia's own libstdc++ (the zlib lesson), and one the handle cannot resolve
  gets no thunk, since ORC blocks on an unresolved symbol instead of raising.
  (`test_jit_runtime_symbols.jl`, devtests `test_jit_runtime_symbols_live.jl`.)
- **libc++ 23 hides its own functions** with a `#pragma clang attribute` in
  `__configuration/namespace.h`. It applies on COFF too, and no macro opts out. On
  MinGW clang turns hidden into `-exclude-symbols:`, so those members never reach the
  export directory. `create_library` un-hides hidden `std::__N` definitions in the IR
  for `[types] templates` packages (`_unhide_libcxx_ir`), on both codegen paths.
  Members `libc++.dll` exports itself are never auto-exported by lld (their `__imp_`
  twin wins) and stay unbound.
- `nm -D` output is parsed only by `Compiler._nm_dynamic_names`, which cuts ELF
  `@VER`/`@@VER` suffixes. Mangled output only: demangled names can contain `@`.
- **A symbol's mangled and demangled names are paired by position, never by
  address** (`_pair_nm_outputs`, 2026-11-13): `extract_symbols_from_binary`
  takes both `nm` listings with `-p` (the symbol table's own order; nm's
  default sort collates demangled names under `-C`) and reads them line by
  line. Several symbols share an address: Tier 1's `__rb_` aliases, and
  clang's constructor and destructor aliases (`-mconstructor-aliases`; at
  `-O1` and above a derived class's trivial destructor is its base's D2), so
  an address map gave tinyxml2's `~XMLComment` the symbol of `~XMLNode`. The
  map stays only as the fallback for listings that do not line up. The
  ORDER of the metadata's functions, which every wrapper follows, is still
  nm's sorted demangled listing (`_order_like_listing`): it is a locale
  collation (`en_US.UTF-8` folds case and skips punctuation) that nothing in
  Julia reproduces, so a third `nm -gC` call supplies it, with D1 before D2
  among aliases so the dedup keeps the variant it always kept.
  (`test_symbol_hygiene.jl`, `test_cpp_finalizers.jl` and its live twin.)
- **AOT thunks are compiled by wrap's last stage, never by build.** Only the C++
  generator knows which thunks a wrapper binds. It writes that set to
  `thunk_manifest.json` on **every** wrap, JIT included (JITManager compiles only
  what it lists), then hands the same set to `ThunkBuilder.build_aot_thunks`
  (`wrap_library`'s `aot_compile` stage), and `_assert_aot_thunks_present` checks
  the library's exports. The thunks library has the container methods' thunks as well,
  which `create_std_*` factories call by name: `JITManager._lookup_cached` looks in the
  open thunks libraries (`_AOT_LIBRARIES`) after the engines (2026-12-31). Build ran before
  the set existed and had to guess it, so
  a new AOT package took two build-and-wrap passes. A stage that writes no library
  (`AOTStageFailed`) gives a JIT wrapper. **A failed stage is the wrap's, not a
  generation's**: the stage runs in the first generation only, so what it logs
  is kept beside the name screen's held logs (`_recorded_aot_stage`) and said
  once after them, with its reason, in `wrap`'s last lines and the JIT
  wrapper's header (`_report_aot_failure`); held in the generation, it was
  dropped whenever the screen generated again (yamlcpp). (`test_thunk_manifest.jl`,
  `test_aot_thunks.jl`.)
- **`-fvisibility=hidden` erases the API of a library that does not annotate its
  exports**, or whose export macro is conditional and inactive. cJSON's `CJSON_PUBLIC`
  needs `CJSON_API_VISIBILITY`; ggml/llama need their `*_SHARED`/`*_BUILD` defines.
  Check that the macro is **active** (`clang -E` with the defines), not just present.
  Measure with `VisibilityProbe` before choosing hidden; the verdict is
  per-configuration. RepliBuild's own macro shims must not count toward the verdict.
- `[compile] visibility` is consumed in `get_compile_flags` because that list feeds
  `compute_compile_fingerprint`. Fold a flag in downstream and the IR cache serves the
  wrong visibility.
- `[wrap] exclude_symbols` uses anchored globs (`*`, `?` only, everything else is
  literal), applied at wrap time on both wrap paths. A pattern matching nothing is a
  hard error, and hit counting must not short-circuit. The build reads it once too,
  so a dropped symbol seeds no toolchain record; the glob dialect lives at package
  level (`_glob_matcher`) so both sides compile a pattern the same way. A
  forced-unit row a pattern drops is in neither the library nor the metadata,
  so its plan's skipped row carries the spellings matched (`excluded`,
  `_excluded_spellings`) and `_apply_symbol_filter!` counts them as hits
  (2026-12-12, tomlplusplus's `path::begin*`; `test_exclude_symbols.jl`,
  devtests `test_exclude_inline_live.jl`).
  **A recipe that hides its internals names them here, and the engine adds no
  rule for it** (John, 2026-12-19, chosen over having `surface_types_only`
  keep such records out of the forced unit). `visibility = "hidden"` does not
  keep the forced unit's rows out: it writes and exports the constructors and
  members of every class the debug information describes, a library's
  internal helpers included, each becomes a wrapper function, and its class
  comes back into the surface. The Hub's boostmath excludes
  `"boost::math::detail::*"`.
- **A pattern is tried on a function's own signature, never on the
  demangler's raw text** (`Compiler._own_signature`, 2026-12-19). The Itanium
  ABI writes a return type into the symbol of a function template's instance
  and of no other function, and the demangler prints it in front
  (`ns::detail::traits<double>::type ns::bessel<double>(double)`). Matched
  raw, `boost::math::detail::*` dropped `cyl_bessel_j`, `cyl_bessel_k` and
  `cyl_neumann` for their return type, and a namespace's own function
  templates needed a second pattern (earcut's `"* mapbox::detail::*"`).
  - Every place that tries a pattern on a function asks the one function:
    `_apply_symbol_filter!`, the no-metadata wrap path in `Generator.jl`,
    `_without_excluded_symbols` (the build, the forced unit's plans),
    `_excluded_spellings`, and `test/tools/cpp_thunk_coverage.jl`. A new
    reader of the list does too, or the build and the wrap disagree about
    what a pattern took.
  - A pattern that matches nothing and would have matched a raw spelling is
    reported as one written for a return type (`return_type_only`,
    `_return_type_pattern_note`), since it matched up to 4.6.x.
  - The cut is `_qualified_name_parts`' own, so a function is matched by the
    name it is given; text with no parameter list is left as it is.

  (`test_exclude_symbols.jl`, devtests `test_exclude_inline_live.jl`.)
- `[wrap] surface_types_only` is **opt-in and must stay default-off**. The reachability
  walk cannot see types used only through function-pointer members (md4c) or
  constant-only enums (argon2). `surface_types_extra` is the hatch, and an unmatched
  pattern is a hard error. Seed the walk from method `class` and from globals that are
  **in dynsym**. `_runtime_defined_names` returns `nothing` when it could not look, and
  callers must fail safe on it. **Check public enums by hand** when a package enables it.
  **The walk follows a kept record's base classes, virtual ones too, and finds
  each through `_base_struct_key`** (2026-12-31, `Utils/Surface.jl`, the one
  GeneratorCpp asks): a dropped base cost the derived struct its inherited
  fields and its by-value class (a trap). A spelling no key names gives the
  types inside it (`_surface_inner_spellings`: a container's or smart
  pointer's arguments, a function's types); one that is a key is read through
  its members alone, so a policy or a tag is not pulled in. A new fact a
  generator reads off another record's entry is a new edge of this walk.
  **A spelling reaches a key in every dress** (`_surface_core_spellings`: `const
  T&`, `T*`, `Ref{T}`/`Ptr{T}`/`NTuple{N, T}`, and `ns::T` with the scope cut at
  depth 0 of the template arguments), because a key keeps its template arguments
  and no identifier token equals `normal_distribution<double, policy<…> >`; before
  that, boostmath's five distributions were emitted as empty structs (2026-10-25).
  A new way a signature spells a record goes into that function, never into a
  second resolver. **The keep patterns are matched against every key, reachable
  or not**: `matches` is the hit counter, and a short-circuit on reachability
  read a pattern for a reachable type as "matched nothing" (2026-10-31). So a
  pattern that a longer reach makes redundant stays a hit, and its recipe wraps.
  (`test_surface_types.jl`, `test_surface_bases.jl`, devtests
  `test_surface_bases_live.jl`.)
- `_drop_unresolvable_globals!` removes globals absent from dynsym before either
  generator runs, unconditionally.
- **A global is keyed by the symbol the loader binds** (2026-11-18,
  `Compiler._library_variables`): `DW_AT_linkage_name`, else the DWARF name.
  Keyed by the bare name, `cfg::depth` and `Stat::count` were looked up in
  dynsym as `depth` and `count` and dropped. A static member's definition has
  no name of its own: it takes name, type, scope and access from the
  declaration its `DW_AT_specification` names (`DW_TAG_variable` in DWARF 5,
  an external `DW_TAG_member` in DWARF 4, kept in `static_member_decls`
  because pass 1 files a member as a field). An entry carries `symbol`, `name`,
  `scope` and, when not public, `accessibility`; anything that asks the symbol
  table about a global reads `_global_symbol` (the key, for older metadata),
  never the bare name. GeneratorCpp names the accessor by the qualified name
  (`cfg_depth`, `geo_Vec3_live_count`; an unscoped global keeps its name byte
  for byte) and emits a value accessor only for a type the module can hold
  (`std::string` gets `_ptr` alone). A private or protected static member gets
  no accessor (`_drop_nonpublic_globals!`); a `constexpr` member has no symbol
  and is listed in the metadata's `global_constants`, bound nowhere. A
  variable whose scope chain is unknown is skipped, never bound by its bare
  name. C keys are already the symbol and C wrappers are unchanged. Needs a
  rebuild. (`test_cpp_globals.jl`, devtests `test_cpp_globals_live.jl`.)
- **An instance of a variable template is named from its symbol** (2026-12-31,
  `Compiler._variable_template_args`, `_global_accessor_name`). clang gives
  every instance, and every one of a static data member template, the
  template's bare DWARF name, so `slot<A>` and `slot<B>` were one `ty_slot()`
  that read an arbitrary one, and the dedup's report called the rest destructor
  variants (a global's chunk names no symbol). Never name or compare globals
  by `scope` and `name` alone. Two instances of one Julia name are bound by
  neither, a global that is no instance keeps the name
  (`_unbound_template_instances`), and a thread-local instance is refused in
  the plan: declared by its bare name it is an undefined variable, and the link
  that fails costs every thread-local global its accessor. Names reach a
  package on a re-wrap. (`test_variable_templates.jl`, devtests
  `test_variable_templates_live.jl`.)
- **A thread-local global is read through an accessor the build compiles**
  (2026-11-23, `compile_project`'s step 4c). `cglobal` resolves once, in the
  thread that calls first. The linked IR says which variables are
  `thread_local` (`_thread_local_definitions`: the same on every target; `nm`
  prints `D`/`B`, and clang writes no DWARF location for one on COFF), and a
  generated unit (`replibuild_tls.<ext>`, `_tls_unit_text`) declares each
  with an incomplete type of its own in its namespace and exports
  `replibuild_tls_<symbol>` returning its address: the compiler computes it,
  and a C++ use goes through the variable's wrapper, which runs a dynamic
  initializer. The unit's IR must name each symbol (`_tls_rows_checked`).
  The wrapper calls the accessor on every use (`_thread_local_global_chunk`,
  both generators); a static data member (`record_member`) and a variable
  the library does not export get refusals naming the reason
  (`tls_refused`). Metadata without `thread_local` keeps `cglobal`. The
  accessors, `_ZTH` and `_ZTW` are not API (`extract_symbols_from_binary`);
  on PE the accessors are `dllexport` and count as shims in
  `_pe_export_intent`. Needs a rebuild. (`test_tls_globals.jl`, devtests
  `test_tls_globals_live.jl`.)
- `extract_symbols_from_binary` filters `__rb_*`, Itanium adjustor thunks
  (`_is_itanium_thunk`: `_ZTh`/`_ZTv`/`_ZTc`, while keeping `_ZTV`/`_ZTI`/`_ZTS`/`_ZTT`)
  and the templates TU's own `replibuild_force::` helpers (`ref<T>`, `tag<T, N>`),
  which exist to be named, not called. A thunk wrapped as an API function is a
  zero-arg call that segfaults. (`test_symbol_hygiene.jl`, `test_stl_table_matching.jl`.)
- `[link] link_dirs` emits `-Wl,-rpath` (`$ORIGIN` first) alongside `-L`. `-L` alone
  loads the distro copy at runtime, giving two copies of process-global state. This is
  what makes Hub packages composable.
- **The shim file is written when `[wrap.macros]` or `[wrap] shim_defines` has
  entries** (`generate_macro_shims`). A check for the file asks both
  (`verify_shim_headers`); a check for shim functions asks `macros` alone, since
  only macros emit `RB_SHIM_EXPORT` (`create_library`'s PE export gate). The
  defines go into that file and no other: in `[compile] flags` they reach every
  file, and a second file that includes an stb-style header defines its whole
  implementation again. (`test_shim_defines.jl`, devtests
  `test_shim_defines_live.jl`.)
- **A library binds its own exported symbols to itself.** On ELF a library's own
  PLT calls and GOT loads resolve through the global scope first, so a library
  loaded earlier with the same names takes them: the Hub's zlib called Julia's
  `libz.so.1` from its own `gzclose` (2026-10-24). Every library `create_library`
  links passes `_self_binding_link_flags` (`-Wl,-Bsymbolic` on ELF, nothing on PE,
  where a DLL never imports its own symbols). A new link site must pass it too, and
  a Tier 1 slice, being code outside the library, needs the `__rb_` aliases on top
  (Tier 1 section). `LD_DEBUG=bindings` says which file a reference bound to.
  (`test_codegen_flags.jl`; `test_tier1_alias_binding.jl`, unwired.)

- **Every open of a wrapped library asks for `RTLD_DEEPBIND`, and takes its
  flags from `LibraryOpen`** (2026-12-31, `src/Runtime/LibraryOpen.jl`:
  `flags` for RepliBuild's own opens, `text` for a wrapper, which calls `flags`
  when it loads, `inline` for code with no RepliBuild: the build's load check
  and the wrapper of a library with no metadata). Without it
  the process's global scope answers the library's imports before the
  libraries it was linked with, and Julia's `libopenlibm` is in that scope: a
  C wrapper's library, and a C++ one's with compiled thunks, got other last
  digits than in C and no `errno`, while a JIT C++ wrapper's library was right.
  - **The first open decides**, for the library and for every dependency it
    maps: a later open with the flag does not repair it. So anything new that
    opens one, in text or at run time, asks `LibraryOpen`, and a library a
    wrapper opens ahead of its own (`extra_link_libs`, the thunks library)
    counts.
  - The thunks library is opened the same way: it names the wrapped library as
    its first dependency, so a thunk calls that one's function and not that of
    a library loaded before it (the live test's `decoy`).
  - A library that imports `expf` and does not name libm as a dependency still
    gets Julia's: it has no dependency to answer. The recipe's `link_libraries`
    says it.
  - **The flag is left off where another allocator stands in front of the C
    library's** (`interposer`; jemalloc preloaded, one linked into the program):
    the library would not see it while glibc's own `strdup` does, and
    `free(strdup(s))` in the library aborts. The loader is asked, once per
    process and never at wrap time: the program's `malloc` against
    `libc.so.6`'s. Never `LD_PRELOAD`'s text, and not through `RTLD_DEFAULT`,
    which searches from the caller, a precompiled file. libJLCS is opened by
    the same answer (`library_abi_version`): it frees what `__cxa_demangle`
    allocated.

  (`test_library_open.jl`, which refuses an open in `src/` that spells its own
  flags; devtests `test_library_open_live.jl`.)
- **The build does not load the library it built** (2026-12-02). A load
  runs the library's static initializers, and a library may refuse a second
  one in a process: ggml's installs a terminate handler and asserts it was
  not its own already, which fails when one file is unloaded and loaded
  again at the same address. The session that builds a library goes on to
  load its wrapper, so any load by the build is that first one.
  - **The check that every symbol resolves loads in a child process**
    (`_assert_library_resolves`, `_load_check_verdict`): a plain Julia that
    opens the `preload` list and then the library (`RTLD_NOW`, else as its
    wrapper will) and prints one verdict line, which is what the build reads, not how the
    child ended. It sets the Windows error mode itself (a file that is not
    an image is a modal box otherwise) and has a time limit. A library
    whose initializer ends the process is a build error with its output. No
    child to start: the check is skipped with a warning, never made in
    process.
  - **A question about a built library is read from symbol tables**
    (`_reached_through_handle`): its dynamic table
    (`_runtime_defined_names`) for what its own handle gives, and on ELF,
    where a handle also searches dependencies, the C++ runtimes it names as
    `DT_NEEDED` (`_needed_cxx_runtimes`, opened by soname: the copy the
    process has). The STL table's undefined members
    (`_resolved_through_library`) and `std::string`'s constructor
    (`_resolves_for_wrapper`) both ask it. A name only another dependency
    defines is "not found", and the build then compiles its own function or
    binds nothing: never a symbol the wrapper will not find.
  - How it was found: #174 asked the constructor question by opening the
    library at every metadata extraction, right after the check had closed
    the same file, and every build of llama.cpp ended in `abort()`. Twelve
    CI cells and a Windows run were green: no fixture had such an
    initializer, and the Hub packages rebuilt for that change were not
    llama.cpp. **A change to what the build does to a C++ library is run on
    llama.cpp and one small package before it merges** (`hub_sweep.jl
    --only llamacpp,pugixml` on a copy).
  - Still a load in the wrapping process: Tier 1's pre-flight
    (`Tier1C.jl`, the quarantined tier), so a session that wraps a
    `[wrap.tier1] enable` package and then loads it loads that file twice.

  (`test_load_check.jl`, `test_std_strings.jl`, devtests
  `test_single_load_live.jl`, whose fixture ends a process that loads one
  file of it twice and which builds, wraps and calls in one process.)

### DWARF extraction

- **`class` is the demangler's prefix, not a scope.** Both `class` and name come from
  `_qualified_name_parts`: cut at the function's own parameter list
  (`_param_list_paren`, which skips a `decltype (…)` return and a local entity's
  enclosing `f(…)::`), strip the return type (template functions mangle it in;
  bail on `operator`), then split on `::` at depth 0 (template args contain `::`).
  A lambda's class therefore carries its enclosing signature, and its name is
  `operator`, like every `operator()`. A vector type's `__vector(N)` is
  stepped over like an operator's token (`_vector_token_end`, 2026-12-12): a
  function template returning one prints it first, and cut there each was
  named `__vector` with no class (eigen's packet math, one Julia `_vector`).
  (`test_local_entity_names.jl`, devtests `test_vector_return_names_live.jl`.)
- Readelf DIE context must close on depth (`Abbrev Number: 0`). Signatures are snapshot
  with `copy`. Parameters must be **direct children** of the subprogram.
  `check_param_arity!` hard-errors on an over-count, since that would emit a wrong
  ccall. (`test_dwarf_attribution.jl`.)
- **A definition finds its declaration wherever it is in the dump.** An
  out-of-line definition has no name, only `DW_AT_specification: <offset>`,
  and the parser assumed the declaration came first. It need not: clang 22
  linked `test/default_arg_test` with the class and its declarations in the
  SECOND unit and the definitions in the first, each naming an offset ahead
  of it, so every definition was dropped whole (no parameter names, no
  `has_object_pointer`, a static member wrapped with a receiver). Clang 18
  and 23 put the class first, so only CI's LLVM 22 cells showed it
  (2026-11-15). `linkage_by_offset` is now filled by a pass over the dump
  before the walk, and a definition's parameters (`definition_params`) are
  kept when its declaration is read afterwards. A parser assumption about
  DIE ORDER is a toolchain fact: test it with the order reversed.
  (`test_dwarf_attribution.jl`.)
- **A later declaration does not erase a definition's fact.** A function's
  entry is rebuilt by every DIE of its key that has a return type, a later
  compile unit's in-class declaration included; `has_object_pointer` is
  carried across that rebuild. It was not: a static member with a non-void
  return, declared again by a unit after the one defining it, lost its
  `false` and got a receiver from the class heuristic. Unit order follows
  the IR files' names (a hash of the directory is in them), so the same
  source wrapped right on one host and wrong on another, and CI's LLVM 22
  cells were the ones that showed it (2026-11-15). Any other fact a
  definition DIE records outside that `Dict(...)` needs the same carry.
  (`test_dwarf_attribution.jl`, both link orders vendored.)
- **A member's access is what its class's definition declares, and the link
  can lose it** (2026-12-31, `_restore_member_access!`). An optimized unit
  that only calls a member makes a declaration of it with no access;
  llvm-link keeps the first one it reads, so the library's DWARF can hold that
  one alone and a public member of a `class` read as `private`. The DWARF
  cannot tell the two apart; the IR can (a call's has no `scopeLine`), so such
  a member's access is read from the units' own IR, before the link. Where no
  unit states it (a class with virtual functions, described by the one unit
  that calls the member first) the row is `access_unstated` and still reads
  as the class's default: only a plan whose rows the compiler judges may ask
  about it (`_default_argument_plan`; a private member's row does not
  compile). A new
  caller of `save_compilation_metadata` passes `linked_ir` and `unit_ir`.
  Several declaration DIEs of one member are merged, in any order
  (`_merge_declaration_facts`). Needs a rebuild. (`test_call_site_decl.jl`,
  devtests `test_call_site_decl_live.jl`.)
- **A subprogram is the context of its own children** (2026-12-10,
  `set_ctx_at_depth!` in the type pass). Only type DIEs set one before, so
  a function template's parameters (`replibuild_force::del<T>`'s `T`) were
  filed under the record last seen at the subprogram's depth, and a
  record's `template_params` followed the order of the compile units
  (`test_determinism_fixture.jl`, once the forced unit gave it a fourth
  unit). Needs a rebuild.
- **A `static` function describes no exported one** (2026-12-30,
  `Compiler._subprogram_linkages`). A C function's key is its bare name, so a
  subprogram with no `DW_AT_external` and no mangled name is recorded under no
  key: another file's `static int half(int)` gave the exported `double
  half(double)` its signature (in C++, a member of a function's local type did
  it to an `extern "C"` export). The question is asked before the walk
  (`external` follows `type` in the DIE), and a new write to a table keyed by
  function name takes the key from `open_function_key`. A per-file IR fact
  has the same rule (`_externally_defined`). Needs a rebuild.
  (`test_static_shares_export.jl`, devtests
  `test_static_shares_export_live.jl`, both file orders.)
- **A function stays open across a subprogram nested in it** (2026-12-03).
  A function's DIE can hold another subprogram: the `operator()` of a
  lambda's closure class, a member of a local class. Where that local type
  sits among the function's children is the compiler's choice: clang 21 and
  22 write one that is a template argument (a lambda handed to
  `std::thread`) in front of the formal parameters, and clang 23 does the
  same for other shapes. The walk had one function open at a time, so the
  nested subprogram ended the enclosing one and the parameters after it
  belonged to nothing: the function was described from its demangled name
  (`parameters_source: inferred`, `arg1`, a by-value record typed `Any`),
  or a member's definition was dropped and its declaration's unnamed
  parameters stood. A nested subprogram now sets the enclosing function
  aside (`enclosing_functions`) and its close opens it again.
  - **A new piece of per-function state in the walk is saved and restored
    there** (`suspend_current_function!`, `resume_enclosing_function!`), or
    a nested subprogram resets it for the function around it.
  - It was not one compiler's defect: read on the Hub's libraries built
    with clang 23, the old walk had lost parameters there too. A DIE-order
    assumption found on one LLVM is checked against dumps from the others
    before it is called theirs.
  - Needs a rebuild.

  (`test_dwarf_attribution.jl`: every position of a local type among the
  parameters, a member's definition, two levels of nesting.)
- **A type's parts are collected in pass 1, before pass 2 resolves any signature.**
  That includes a subroutine type's parameters (its direct-child formal parameters,
  then `...` for `DW_TAG_unspecified_parameters`): clang emits a type after the
  first function that uses it. `resolve_type` gives each branch of a signature its
  own cycle guard (`copy(visited)`); a shared one made the second `int` of
  `int (*)(int, int)` a cycle. (`test_dwarf_attribution.jl`.)
- **A SIMD vector is not an array.** DWARF spells one as the array of its lanes
  (`float[4]`), and the metadata marks it `vector_size` on the member, parameter
  or return (`_vector_size`). Anything that classifies a by-value crossing reads
  that, never the spelling: SysV classifies a vector by its size (`<1 x float>`
  is INTEGER, `<4 x float>` one XMM register), and the `NTuple` standing in for
  it is classified lane by lane. Metadata without the key must fail safe. A
  parameter or return spelled as an array is a vector (`crosses_as_vector`).
  A member aligned to its own size is refused on SysV until a rebuild, because
  an `aligned` array type has the same shape; the parser marks that array
  `vector_size: null`. (`test_simd_vectors.jl`, devtests
  `test_simd_vectors_live.jl`.)
- By-value aggregate returns through a typedef are repaired in a post-pass (type and
  size). Do **not** swap the return mapper for the parameter mapper: it maps `char*`
  differently and would dismantle the Cstring policy.
- **An array DIE keeps its own `DW_AT_byte_size`**, and `_die_byte_size` prefers
  it to lanes × element: clang writes it only when the lanes do not fill a
  vector (`ext_vector_type(3)` of float is 16 bytes, not 12), and SysV
  classifies the vector by that size. (`test_simd_vectors.jl`.)
- **A record over 16 bytes that is one SIMD vector at any depth is `:unknown`**
  on SysV (`_sysv_sole_vector`): with `-mavx` clang passes
  `struct { struct { v8f v; } in; }` in a YMM register like the one-level
  record, and the metadata does not say how the callee was built.
- **A DIE with no `DW_AT_type` is `void`**, pointed at or qualified: a
  target-less pointer is `void*`, a target-less `const` is `const void` (clang's
  `const void *`), and the transparent qualifiers (`volatile`, `restrict`,
  `_Atomic`) give `void`. `resolve_type` never answers `unknown` for one; that
  spelling once reached 1257 parameters in llama.cpp's metadata. A target-less
  typedef is `void` too (`enable_if<c, void>::type`, `std::void_t`, an alias
  template), and a return that resolves to a qualified `void` is a plain
  `void` return: answered with the typedef's name, 77 of Boost.Multiprecision's
  `void` functions were refused as returning a record `type` (2026-12-12).
  (`test_dwarf_attribution.jl`, devtests `test_void_typedef_live.jl`.)
- **Every defined library record has a `struct_definitions` entry, members or
  not** (2026-11-14, `_memberless_record_entry`): `kind`, `byte_size`,
  `members = []` and its `base_classes`. A derived class adding only methods
  (Bullet's `btBoxShape`, `btQuaternion`), a stateless functor, an interface.
  Nothing lays it out in the metadata: GeneratorCpp flattens the non-virtual
  bases into fields (a non-virtual base is a hard dependency of the struct
  order, or a memberless record sorts first and its inherited fields come
  out as bytes), the SysV classifier reads the bases' leaves, StructGen
  pads the thunk body to `byte_size`; flattening the entry would delete the
  `base_classes` the upcasts, `has_subclass` and `graph_subclassed` read. An
  EMPTY class now has a one-byte entry too, so `by_value_crossing` asks
  `record_abi`'s `empty` before `:layout` (dropped on SysV, a register pad on
  Win64/AAPCS64) and `is_ccall_safe` sends that crossing to the thunk. Left
  out: a declaration (no `byte_size`), GNU C's size-0 struct, an anonymous
  record, a lambda's closure type. A toolchain record keeps the
  `_laid_out_from_bases` rule. (`test_memberless_records.jl`, devtests
  `test_memberless_live.jl`.)
- **An inline constructor the library declares and defines nowhere is
  defined by the build** (2026-11-15, `generate_inline_constructors`). After
  the first link `_inline_constructor_plan` takes declared minus defined:
  every library record's declared constructors
  (`record_abi[name]["constructors"]`: the `C4` keys with the declaration
  DIE's `accessibility`, `deleted` and `artificial`) less those the symbol
  table has a `C1`/`C2`/`C3` for. A generated unit (`replibuild_ctors.cpp`,
  `-fno-inline` like the templates TU) includes each record's header and
  explicitly instantiates `replibuild_force::ctor<T, A...>`, whose placement
  new odr-uses the constructor; `compile_project` compiles it, relinks and
  extracts again, and the metadata's `inline_constructors` carries each
  row's outcome for the wrap report. The class and the parameters are
  spelled from the demangled `C4` key (`_demangle`: `__cxa_demangle` from
  Julia's own C++ runtime, then `llvm-cxxfilt` for what it refuses; the rule
  under Subprocesses), never from DWARF `c_type`s: a
  declaration's parameters carry no names, so the parser keeps none, and a
  bare name cannot qualify `btRigidBody::btRigidBodyConstructionInfo`.
  Skipped and named: a constructor template (its instances are the recipe's to
  name: the rule on functions with no address, below), a deleted, private or protected
  one, an implicit one, a conflicted name, a record with no header, an
  unspellable name, one `exclude_symbols` drops, a header that does not
  compile on its own; the unit's guard (`is_abstract`, `is_constructible`)
  declines an abstract class silently and the report says so. A hidden
  definition is made exportable at link (`_forced_exportable_ir`: `hidden`
  dropped on ELF, `dllexport` added on PE with `--export-all-symbols` asked
  for on the shims' terms). The pass sees only a definition some CU's DWARF
  carries: under constructor homing a class whose constructors are all
  inline and unused is declaration-only everywhere, and `-fstandalone-debug`
  (Bullet, box2d) is what makes it appear. A constructor row whose
  definition needs a symbol defined nowhere is skipped by the rule on
  inline members below (ROOT's `TProtoClass(TProtoClass*)` cost Core all
  2,295 rows, 2026-12-10). **Never the unit's IR alone**: a library built
  with hidden visibility defines its constructors out of line and keeps
  them out of the dynamic table, the plan forces them, and the unit's link
  makes them exportable (llama.cpp binds 105 that way; a first version of
  the rule dropped them).
  **An `always_inline` constructor gets a whole call of its own** (2026-12-12,
  `_inlined_constructor_rows`): the attribute beats `-fno-inline`, the helper
  inlines it and no `C1`/`C2` comes out (reactphysics3d's 17
  `RP3D_FORCE_INLINE` math constructors), so where the unit's IR has the
  guard's accepted `go` for a row and no variant of its constructor, the row
  becomes a `replibuild_default::d<id>` row with nothing omitted (`inlined`),
  bound under the constructor's name like any default-argument row (a
  trivial constructor, which leaves nothing to call either, takes the same
  row); one the unit only declares is the library's (defined out of line,
  kept hidden) and gets none, and one that is emitted keeps its symbol and
  its row. (An
  `always_inline` member needs nothing: taking its address emits it.)
  Graph mode runs it for each library (the rule on graph libraries' units,
  below).
  (`test_inline_constructors.jl`, devtests `test_inline_ctors_live.jl`,
  `test_always_inline_ctors_live.jl`.)
- **An inline member function the library declares and defines nowhere is
  defined by the same unit** (2026-11-15, `_inline_method_plan`,
  `generate_inline_definitions`). The parser writes every member function a
  record declares to `record_abi[name]["methods"]` (the constructor rows'
  facts plus `virtual`); the plan forces the public, non-virtual ones no
  symbol defines, spelled from the demangled name (`_method_spelling`: the
  LAST paren group is the parameter list, the name is cut at the last depth-0
  `::` or at `::operator`, a depth-0 space before it is a return type and so
  a member template). The unit takes each address through
  `replibuild_force::args<A...>::m` / `mc` (the overload taking exactly those
  parameters, `const` or not, a static through the function-pointer overload,
  the return type deduced because a mangled name does not carry it) into a
  `used` constant; the symbols join the sidecar and the export rewrite.
  - **Every row is one line of the unit**, and a compile failure is traced to
    rows by the lines its diagnostics name (`_unit_bad_lines`, a note
    belonging to the error before it). A constructor's error sits in the
    placement-new helper and names no row, so constructors alone fall back
    to compiles of their own: in groups first, halved where one fails
    (`_alone_verdicts`), so only a row tried alone is ever given an error,
    under the file name it always had (the error line can name it). Keep a
    new row kind on one line.
    **Every row kind has its turn alone before the unit is given up**
    (2026-12-23, `alone`'s kinds): constructors, then members, then the
    default-argument, `new` and `del<T>` rows. An implicit definition's error
    (a defaulted copy over a `std::vector` of a move-only type, a protected
    destructor under `del<T>`) names no row of any of them, and one spdlog
    `new` row cost the library the whole unit. A new row kind is added there.
  - **The include block is compiled by itself before any row is judged**
    (2026-11-16). A header that is half of a pair (Jolt's
    `WrapShaderBegin.h` opens namespaces its partner closes; a class
    declared through the pair has the opening half as its `decl_file`)
    leaves every header after it inside its scope, so the errors land on
    rows that are fine: 1,944 of Jolt's constructors were skipped as "does
    not compile". Row tracing is only sound once the includes are, and a
    block that compiles has no header at fault, whatever a row's error
    (2026-12-23).
    **A block that fails loses the fewest headers, and none for failing by
    itself** (2026-12-31, `_settle_include_block`, in all three units): each
    is judged in its place, after the ones before it; one that fails there
    goes behind the others (concurrencpp's `errors.h`, whose macro another
    header defines) and leaves only when it fails there too. Judged alone,
    `result.h` left with it, and `result<bool>` its constructors and its
    `Managed` type.
    - **A new kind of row puts the headers only it brings in a group of its
      own, after the others** (`header_groups`: the rows, then the
      destructors', then the implicit constructors'), and where the unit
      cannot be settled with such rows they leave (`drop_added!`). A block
      that compiles as planned is written as planned.
    - The block compiles from then on (`_unit_block!`): where a row that left
      took the header another one compiles after, the last block stays.
    - What is left out is said: the header by the build, its classes in
      `wrap:` lines, those with no `Managed<X>(args...)` too (`lost_heap!`,
      `_report_unasked_classes`).

    (`test_header_order.jl`, devtests `test_header_order_live.jl`.)
  - **A row whose definition reaches, through the unit's own definitions, a
    symbol nothing the library loads with defines is skipped before the
    relink** (2026-12-10, `_unit_reach` over the probe's IR, against
    `_library_provides`: the library's linked IR and its built file, hidden
    definitions included, and the dynamic tables of its whole `DT_NEEDED`
    closure, read from files and never loaded). It asks for every row kind:
    a constructor the unit only declares (ROOT's
    `TProtoClass(TProtoClass*)`), an inline member calling one defined
    nowhere (MathCore's `IntRndm()` calling `IntRndm_impl()`), a
    default-argument call of such a member. Each such row cost its library
    the whole unit: the relink's load check failed and the build fell back
    without it. That fallback stays the last line, and its warning names
    the rows that reach the undefined symbol (`_forced_rows_reaching`).
    Where the closure cannot be read (PE: imports resolve at link) the
    relink is the check.
  - **A member the unit only `declare`s is skipped whatever the library
    has**: it has no body in its header, and one the library defines out
    of line and keeps hidden is not its API. Taken as provided, llama.cpp's
    445 hidden members were bound and `llama_model::size()` took
    `llama_model_size(model)`'s Julia name and signature: ten C API
    functions called internals instead (the Hub check of 2026-12-10). A
    default-argument row likewise needs its member in the symbol table or
    defined by the unit. A constructor is different: a hidden one the
    library defines is provided, and the unit's link exports it, which is
    how llama.cpp's classes are built (as on `main`). The probe compiles to
    IR for this, not `-fsyntax-only`.
  - **A member defined `inline` outside its class, in another header, is
    found from the DWARF's definition** (2026-12-13,
    `member_definition_files`; yaml-cpp's `YAML::Node` in `node/node.h`,
    its members in `node/impl.h`, which declares no type). The definition
    DIE names its declaration (`DW_AT_specification`) and carries a
    `DW_AT_decl_file` of its own, concrete at `-O0` and an abstract
    instance (`DW_AT_inline`) at `-O2`; the type pass collects them
    (`_MemberDefScan`) beside `decl_files`, headers only, toolchain and
    the class's own left out. Both units ask `_record_unit_headers` (the
    ownership unit through `_record_headers`); the include block puts a
    header that only defines members last (`_include_block`, `_late_headers`:
    `impl.h` sorts before `node.h`), and what such a header
    defines is judged after its class's headers (`_header_context`). Where no unit of the
    library uses a member of that header the DWARF has nothing, and the
    skip reason names the declaring header and says to name the umbrella
    header in `[wrap] shim_headers` (`_no_body_reason`); a definition
    header the unit had to leave out is named there instead. A delete row
    (`del<T>`) that reaches a destructor defined nowhere leaves the unit
    (`dels_bad`). Needs a rebuild.
  - A virtual member comes with the vtable and is never forced. A member of
    a class template's specialization is `[types] templates`' to
    instantiate (`_TEMPLATE_MEMBER_SKIP`): forced, Bullet's
    `btAlignedObjectArray<T>` and allocator members were 2,990 of 4,999.
    Private, protected, implicit and deleted members are passed over
    silently; the rest are named in `inline_methods` and the wrap report.
  - Metadata without `methods` rows plans nothing: a package gets its inline
    methods on a rebuild, not a re-wrap.
  - **A member beside a function template of its name is named through a
    call** (2026-12-12, `_pick_definition`). C++ deduces nothing from the
    address of an overload set that holds a function template, so
    `args<A...>::m(&C::f)` fails for the plain member too ("no matching
    function for call to 'm'"; eight of the Hub's C++ libraries). Such a
    row is marked `by_call` and written again: a helper whose first overload
    is the row as it was and whose second converts the address to `R
    (C::*)(A...)`, `R` the type of a call with arguments of exactly `A...`
    (a template instance can only tie with the plain member, and a tie goes
    to the plain one; a call where it would reach another function finds no
    function of that type and the row fails). Only rows that failed so are
    rewritten, and the helpers go only into a unit with such a row, so
    every other unit is byte for byte as before. The default-argument rows'
    `nonstatic`/`plainfn` deduce the same way and are not changed.
  - A skipped row's reason says what is true (`_method_skip_reason`): never
    a helper's name the reader cannot know.
  - **A member's ref-qualifier is part of its address's type** (2026-12-23;
    simdjson's `parser::parse(…) &`). `_method_spelling` returns it (`ref`),
    a row states `ref` only where there is one, and such a row is written
    through `refargs` (`_REF_MEMBER_PREAMBLE`), a block only a unit with such
    a row has: `args`, `instance` and `nonstatic` are part of every other
    unit's bytes and are not widened. A `&&` member is forced too; beside its
    twin for an object that is no temporary the wrapper calls the twin
    (`_rvalue_member_shadowed`: every object Julia holds is an lvalue, and
    nm lists `value() &&` after `value() const &`, so the dedup kept the one
    that empties it).
  - **A class only the library's source declares takes the recipe's headers**
    (2026-12-23, `_adopt_umbrella_headers!`; simdjson's amalgamation). The
    debug info names no header, and including the source would define the
    library twice. Where `[wrap] shim_headers` or `[types] template_headers`
    declare the name with the library's size, which the compiler says in one
    compile, the record gets them as `umbrella_headers`, which
    `_record_unit_headers` answers with when it has nothing else, for every
    unit. Any other such class is refused, and the reason says what to add
    (`_NO_HEADER_ADVICE`).
  - **An ABI tag is part of a symbol, never of a spelling** (2026-12-12).
    On libstdc++ every function returning `std::string` whose parameters do
    not name one is tagged (`text[abi:cxx11]() const`,
    `_ZNK2tg5Label4textB5cxx11Ev`), and an explicit `abi_tag` tags a member
    or a class. The plans spell members and constructors without the tags
    (`_method_spelling`, `_without_abi_tags`) and clang puts them back into
    the symbol a row is keyed by; refused, every inline getter returning a
    string was skipped (yaml-cpp's `Node::Scalar()`, 73 members of POCO). A
    short call keeps the member's tagged name (`_short_call_demangled`), so
    it is bound under the member's Julia name. Every function or constant a
    generated unit names by row and the build reads back from IR is read
    with the tags after its name (`_forced_row_function`,
    `_forced_row_constant`, over `_source_name_at`): a static member's
    short call, a heap row of a tagged class and an `instantiate` constant
    all carry one. A new row kind is read through them, never a regex
    ending in `E`. `_constructor_spelling` itself still refuses a tag: the
    thunk generator's copy/move reading asks it.
  - **A template argument the demangler writes as a cast is spelled as
    printed** (2026-12-12, `_class_spellable`, `_NTTP_CAST`): an
    enumerator, a `short`, a `char` demangles as `(ns::E)1`,
    `(short)-16382`, `(char)65`, and a C-style cast of an integer literal
    names the same specialization, its type included (`template <auto>`).
    Both spellers refused every `(` in a class name, so Boost.Multiprecision's
    `number<…, (expression_template_option)0>` had none of its 360 inline
    constructors, and its 1,866 members were "cannot be named", constructors
    among them, where the template rule above is what applies. A `(` anywhere
    else (a local type, an anonymous namespace, `decltype(nullptr)`, a
    floating-point argument's bits, a function type) is refused as before;
    a local or anonymous argument says so (`_LOCAL_TEMPLATE_ARGUMENT_SKIP`),
    a private one fails its row's compile. A demangled spelling read back
    and matched against a row's is cut of GNU's `> >` space: `del<T>`'s was
    not, and no class template's specialization made with `new` had a
    deleter, so none had a `Managed` type. Needs a rebuild.

  (`test_inline_methods.jl`, `test_abi_tagged_inline_methods.jl`, devtests
  `test_member_gaps_live.jl`, `test_source_declared_live.jl`,
  `test_inline_methods_live.jl`, `test_heap_row_alone_live.jl`, `test_overload_template_live.jl`,
  `test_abi_tagged_inline_methods_live.jl`, `test_enum_template_args_live.jl`;
  the cast spellings in `test_inline_constructors.jl`.)
- **The forced unit includes headers, and a header can define things**
  (2026-11-21). An implementation header defines functions or variables with
  external linkage and is meant for ONE translation unit: fmt's
  `format-inl.h` without `FMT_HEADER_ONLY` (a forced record is declared
  there), clipper2's `clipper.export.h` (in the recipe's `[wrap]
  shim_headers`, so first in every generated unit). The library's own unit
  includes it; the forced unit including it again defined each symbol twice,
  the relink was "multiple definition of", and neither package BUILT on the
  4.6.0 release sweep. Every compile of the unit had succeeded: nothing read
  what it defined.
  - **The unit's IR is read for strong definitions that are not its own**
    (`_foreign_strong_definitions`: external linkage, not `linkonce_odr`,
    `weak_odr`, `internal` or a declaration; the unit's own are the
    `replibuild_default::` entry points). Only when there is one, each
    header is compiled alone to IR (an umbrella header by itself, a row's
    header beside the umbrella), the ones that define such a symbol leave
    the umbrella or every row's list (`drop_defining_headers!`), a row left
    with no header is skipped with that reason, and the rows are judged
    once more. A unit that still defines one is not linked at all.
  - **A header that does not compile in that check is not judged by it,
    never cleared** (2026-12-23, `_defining_headers_in_block`, the forced and
    the ownership unit alike): spdlog's `thread_pool-inl.h` compiles only
    after another class's header, was taken to define nothing, and refused
    both units whole. Where the unit still defines something, the prefixes of
    its own include block are compiled and bisected, and the header that
    brings a definition leaves.
  - **A relink that fails with the forced unit falls back to the library
    without it** (`_forced_unit_refused`): the unit is RepliBuild's own
    addition, and the project's library builds without it. Every row is
    reported with the linker's line. The FIRST link is the project's own
    and stays a hard error.
  - A new kind of row, or anything else the unit includes, must keep the
    unit free of strong definitions other than `replibuild_default::`, or
    `_is_forced_unit_own` has to learn it.

  (`test_forced_unit_definitions.jl`, devtests
  `test_defining_headers_live.jl`, `test_inl_header_live.jl`.)
- **A header `[compile] header_sources` names is compiled once, by itself,
  and included by no other generated unit** (2026-12-02,
  `generate_header_sources`). Such a header defines functions with external
  linkage (Clipper2's `clipper.export.h`); the build writes
  `replibuild_header_sources.<c|cpp>` including the entries in order and
  compiles it in the first pass with the project's flags. Known up front, so
  the after-the-fact repair above never has to find it: `[wrap]
  shim_headers` and `[types] template_headers` may not list one (by
  spelling at load, `_check_header_sources`; by file at build,
  `_header_source_overlap`), and the forced and ownership units take it out of
  every row's headers (`_is_header_source`), a forced row left with none
  skipped with that reason. A new generated unit that includes a record's
  `decl_files` filters them the same way. (`test_header_sources.jl`, devtests
  `test_header_sources_live.jl`.)
- **A call that leaves default arguments out is a function the forced unit
  compiles** (2026-11-15, `_default_argument_plan`). A default exists only in
  the header (no `DW_AT_default_value` from clang, and the mangled name
  spells every parameter). For each public constructor and member function
  of a library record and each proper prefix of its parameters, one row in
  namespace `replibuild_default` makes that call on `Class* self`; a call
  the header has no defaults for is a compile error on its row and is
  dropped SILENTLY (most rows; Bullet tries 4,150).
  - **That a row compiles does not make the call the member's** (2026-12-11,
    `_row_selects_its_member`). With fewer arguments than the member has
    parameters without defaults, the member is not viable, and another
    overload the shorter call reaches by an implicit conversion takes it:
    Imath's `half(FromBitsTag, unsigned short)` less one compiled as
    `half(float)`, tinygltf's `Value(const unsigned char*, size_t)` less one
    as `Value(bool)`. A row is kept only when the probe's IR (`-O0`) shows
    its body calling the member: a constructor row (and a heap row that
    leaves arguments out) one of its constructor variants, a static row the
    member. A member row's own call may be virtual and name nothing, so the
    probe text gives it a twin on the same line making the same call
    qualified (`replibuild_check::c<id>`, `self->Class::f(…)`: the same
    lookup and overload resolution, never virtual), and the twin is read;
    the unit the library is built from has no twin. Two members sharing a
    prefix each get the row, and the IR keeps the one the call is. A member
    an always-inline attribute inlines even at `-O0` reads as not called,
    and its short calls are dropped. A prefix a sibling declares in full is
    never generated: that call is the sibling's. Needs a rebuild.
  - A row is kept only when the member it calls is defined, by the library
    (`defined` in the plan) or by the unit (`_ir_defined_declared`; not a
    definition only a probe twin's call made): a call to a member defined
    nowhere would not load.
  - **The function takes the member's identity in the metadata, not a
    clone's.** Its symbol's demangled name is rewritten to `Class::f(prefix)`
    before `parse_function_signatures`, and
    `_apply_default_argument_identity!` names its first parameter `this` and
    sets `has_object_pointer`, so both receiver gates, `_julia_function_name`,
    `[wrap.rename]` and `exclude_symbols` treat it as the method with fewer
    parameters; the parameters and return type are the function's own DWARF.
    An entry carries `default_arguments` (`of`, `omitted`). A function taking
    `Class*` first is called as a member is on Itanium, mingw included. Its
    names are the member's declared ones, read through `_declared_parameters`
    with the heap identity (2026-12-12): a base-object constructor of a class
    with a virtual base lists its VTT (`artificial`) after `this`, and read
    position by position POCO's short stream constructors were `(this, vtt)`.
  - **A member's short call has two rows, and the unit decides which is
    its own, not DWARF**: the call on an object (`d<id>(Class* self, …)`)
    names `&Class::f` through `replibuild_force::nonstatic<full
    parameters>`, which has no plain-function overload, and the call on no
    object (`s<id>(…)`, `Class::f(prefix)`, 2026-12-10) names it through
    `replibuild_force::plainfn`, which has no member-pointer overload: for
    any member exactly one compiles. The static one takes the identity of
    the static member with fewer parameters (no `this`,
    `has_object_pointer` false; `default_arguments.static`), so ROOT's
    `TFile::Open(path)` is a call. `has_object_pointer` on the member's
    definition is only a second guard: clang 22 does not record it for
    every static member, and CI's LLVM 22 cells bound one (the LLVM 23
    cells and the dev box did not). A check that reads a DWARF fact needs a
    toolchain-independent twin, or a test on both LLVMs. A function of no
    parameters reads as `parameters_source: inferred` however it was read,
    so a static call that leaves out every argument is taken as described
    when its return type was read from DWARF.
  - `replibuild_default::` must stay OUT of `extract_symbols_from_binary`'s
    filter (`replibuild_force::` is in it): these are API.

  (`test_default_args.jl`, devtests `test_default_args_live.jl`.)
- **A class that is not plain data is made from Julia with `new`, and owned
  by its `Managed<X>`** (2026-12-10, `_heap_constructor_plan`, John's terms:
  by value when a Julia user changes and passes the object back, else a
  handle to an object that stays in the library). For each public
  constructor and each prefix of its parameters the forced unit has one row,
  `replibuild_new::n<id>(…) { return new T(…); }`, so the class's own
  `operator new` runs (ROOT's TObject marks an object on the heap there).
  - **Plain data is the compiler's answer, never a name's**: the row's
    return type is `replibuild_force::heap_object<T>::replibuild_heap_type`, whose
    `static_assert` refuses a class trivially copyable and trivially
    destructible with the message `replibuild_plain_data`; that class is a
    Julia value (`heap_constructors.plain`). One class's rows go together:
    the assertion fires once per class.
  - Rows otherwise follow the forced unit's rules (one line, compile or
    drop, a prefix with no defaults dropped silently, a shorter call kept
    only when the IR shows it calling its own constructor, the reach rule), are
    API like `replibuild_default::`, and take the identity
    `_rb_new_<Class>(prefix)`: a free function, `heap_constructor`
    (`_apply_heap_identity!`).
  - **One owning type, the existing one**: `Managed<X>(args...) =
    Managed<X>(_rb_new_X(args...))`, one forwarding method, so dispatch is
    the raw function's overload rules. `X` stays the record: `X()` is the
    zeroed record and a by-value return is `Owned{X}` of it, which a
    mutable owning `X` would break. Only where the deleter is `delete` (D0,
    or the build's `replibuild_force::del<X>` for a class with no virtual
    destructor, `heap_constructors.deleters`); a class whose library has a
    deleter function of its own gets none, since that frees what the
    library allocated its way.
  - **The export list leaves the `_rb_` names out when it is first copied**
    (`generate_introspective_module_cpp`): the enum exports go in at a
    position taken then, and only appends follow. Filtered after it, ROOT's
    Hist (1,037 rows) indexed past the end and every other wrapper with
    `new` rows exported its enums out of place.
  - A base pointer conversion of `Managed<X>` names no factory class's
    struct that is defined after it (`_base_defined_here`): pv.h's `Dog`
    under `Animal` refused the whole wrap. Through a thunk the object still
    passes.
  - **A base's spelling is its bare name, which can be another type's key**
    (2026-12-11, `_base_struct_key`): `nlohmann::detail::exception :
    std::exception` names its base `exception`, the class's own key, and its
    `Managed` type converted to `Ptr{exception}` twice (tinygltf and
    nlohmannjson had no wrapper). The build writes each base entry's `scope`
    (`_stated_scope` of the base's DIE); a key that is the class itself, or
    whose scopes do not hold the base's, is not the base: no conversion, no
    members, no dependency, and a `wrap:` line. GeneratorCpp's conversions,
    `has_subclass`, struct order and flattened fields go through it; the
    upcast helpers and the IRGen readers (`SysVRecordABI`, `FunctionGen`)
    still resolve a base by name. Needs a rebuild for the scope; the
    class-is-its-own-base half works on a re-wrap.
  - **The build's `del<X>` owns only what `Managed<X>(args...)` made**: it
    gives a class a `Managed` type, and never an `<f>_safe` wrapper that
    adopts a pointer a library function returns (`_managed_safe_wrapper`
    reads the deleter `delete` as step 3's). On llama.cpp it made
    `llama_model_get_vocab_safe`, which would delete the vocabulary the
    model keeps (the Hub check of 2026-12-10; `graph_units_test`'s
    `gu_shared_label`).
  - **A class whose source declares no constructor is asked about too**
    (2026-12-31, `_implicit_constructor_rows`; concurrencpp's `async_lock`).
    The debug info has nothing for an implicit default constructor until the
    library's code makes an object, so the row (`new T()`, marked `implicit`,
    no `symbol`) names the class by scope and name, one per class a caller
    could use an object of (`_classes_worth_making`). Such a row is a guess
    the compiler answers: what it refuses is dropped without a word, a header
    only such rows bring goes last in the include block, and where the unit
    cannot be settled with them they leave (`drop_added!`), never another
    row. In a graph the first library that describes the class makes it.
    A class Julia can implement that has no virtual destructor keeps refusing
    a raw pointer: the `delete` such a row brings is not its deleter.
    Needs a rebuild. (`test_implicit_ctor.jl`, devtests
    `test_implicit_ctor_live.jl`.)
  - Every `Managed<X>` ends once: `RepliBuild.release!(x)` deletes and
    nulls the handle, the finalizer skips a null handle, and passing a
    released object is an `ArgumentError` (`_rb_released`). A class made
    with `new` also passes at `Ref{X}` (`_by_address_ctype`'s
    `managed_ref`, in the loop and the overload prediction) and, on a plain
    call, at a pointer to a base it begins with (`_primary_bases`); a
    second base under multiple inheritance takes `X_as_Base(x)`.
  - Internal names are `_rb_`: the raw functions are not exported.

  (`test_heap_objects.jl`, devtests `test_graph_units_live.jl`'s
  `made_with_new`.)
- **`[types] records` makes a class no source mentions visible** (2026-11-15,
  `generate_visible_records`). Debug info describes the types a unit uses, so
  a header-only class nothing in the library mentions (Bullet's
  `btDefaultMotionState`) has no DIE, standalone or not, and the
  inline-constructor pass has nothing to force. Each entry is instantiated
  as `replibuild_force::record<T>(T*)` in `replibuild_records.cpp`
  (`[wrap] shim_headers`, then `[types] template_headers`), compiled in the
  FIRST pass beside the templates TU so the first extraction sees the class.
  Its body takes `sizeof(T)`: an entry that does not compile (a typo, a
  declared-only name, a missing header) is a build error naming it, found by
  compiling each entry alone; one that compiles and has no
  `struct_definitions` entry (constructor homing under plain `-g`) is a
  warning naming it (`_report_invisible_records`). That check asks the
  compiler which type an entry names, never the entry's text (2026-12-12):
  the probe compile adds `replibuild_force::spelled<k, T>(T*)` per entry
  (never linked), and its debug information's name and scope for `T`
  (`_record_spellings`, the `replibuild_records.json` sidecar) are matched
  to the scoped key, then the bare one (`_record_defined`); read by text,
  an alias (`cpp_int`), `Out<In<int>>` or a bare name two scopes split was
  "no definition" for a class the wrapper had. Never `template class T;`,
  which is invalid for a non-template and is why `[types] templates` could
  not do this. (`test_visible_records.jl`, devtests
  `test_visible_records_live.jl`.)
  **A C library has the key too** (2026-12-31, `_generate_visible_c_records`;
  libuv's `union uv_any_handle`): `replibuild_records.c`, one `static T *const`
  per entry, checked and compiled by the C bucket's clang. Nothing in that unit
  has external linkage. The parser gets the entries as `named`: a type of a
  SYSTEM header they name keeps its layout (a seed of
  `_promote_toolchain_records!`) and its typedef's name, which a C++ entry does
  not; a library record they name seeds nothing, or what it holds would bring
  system types in. `surface_types_only` keeps them (`_c_record_keys`). In a graph
  a C library's table takes `records` and `template_headers`; `[rust]` and
  `[ingest]` refuse the key (`_check_records`). (`test_visible_records.jl`,
  devtests `test_c_records_live.jl`.)
- **`[types] instantiate` makes the build emit a function the headers
  define** (2026-12-02, `generate_instantiated_functions`): a function
  template's instance, a member of a class template's instance, an inline
  function nothing calls. One line per entry in `replibuild_instantiate.cpp`
  (`[wrap] shim_headers`, then `[types] template_headers`), compiled in the
  FIRST pass: the function's address in a `used` internal constant
  (`replibuild_instance_<k>`), through `replibuild_force::instance<A...>`
  when the entry has a parameter list, so the return type is never written.
  The symbol each row names is read off the unit's IR (`_instance_symbols`)
  and written beside it, and `create_library` makes those definitions
  exportable with the forced unit's (`_instantiated_symbols`): they are
  inline and hidden under `-fvisibility=hidden`. The constant's name carries
  the ABI tags of its type after the row number
  (`replibuild_instance_0B5cxx11` for any function naming `std::string`
  under libstdc++); a reader of the unit's names allows for them
  (2026-12-11: read without, every such entry was refused as a virtual
  member). A new link site unions
  them the same way, and the templates unit's too (2026-12-13,
  `record_template_instance_symbols!`): its `weak_odr hidden` definitions,
  read off its IR (an explicit instantiation; what it instantiates on the
  way is `linkonce_odr` and stays local), less `replibuild_force::` and the
  standard library's, which are `_stl_exportable_ir`'s; under hidden
  visibility no listed specialization's member reached the dynamic table.
  Everything wrong with an entry is a BUILD ERROR naming
  it (it is the recipe's own line, as for `records`), never a skipped row;
  C and Rust projects refuse the key at load, and a graph recipe the whole
  section (`_check_instantiate`; its libraries have `[graph.types.<target>]`).
  An entry's symbols are API in ANY namespace (2026-12-12): every
  standard-library screen between the symbol table and the wrapper asks
  `_stdlib_screened` with the sidecar's set, by symbol, so
  `std::make_shared<T, A...>` and a library's `std::numeric_limits<T>::max`
  are wrapped; an entry the metadata cannot offer is a build warning and one
  the wrapper does not call a `wrap:` line, each naming it
  (`_report_unbound_instances`, `_report_uncalled_instances`, from
  `replibuild_instantiate_entries.json`).
  An entry whose overload set also holds a function template is named
  through a call, as a forced member is (the rule on inline member
  functions): the unit is compiled as written, the rows that failed to
  deduce a return type are written again, and whether each is called on an
  object is the compiler's answer (`_instance_kinds`: `ns::f` and `C::f`
  are spelled alike). This also takes a function template's arguments that
  C++ deduces from the parameter list (`ns::twice(double)`).
  **A function with no address to take is named by a use** (2026-12-23,
  `_use_line`, `_next_form`): a function of the unit, never called, makes the
  call, and the compiler says what the entry means.
  - A constructor template's instance is `ns::C::C(params)`, written as C++'s
    own explicit instantiation (`template ns::C::C(params);`), so the compiler
    deduces the template arguments and checks the list. C++ has no spelling
    for a constructor's template arguments, and an entry with them is an
    error saying so: one spelling, not two. The use is in the probe alone, and
    that probe is compiled without LLVM's passes, or an `always_inline`
    constructor is gone from it. The heap rows take such an instance
    (`_heap_constructor_plan`'s `instantiated`), so `Managed<X>(args)` works.
  - A friend defined in its class is spelled as any function of its
    namespace; the unqualified call is tried only where no address compiles.
    That a call compiles is not enough: the function it reaches has to have
    the entry's name, namespace and exactly its parameters
    (`_use_row_symbols`), or the entry is refused naming what it reached.
    Its use stays in the unit, `optnone`, so the friend is not inlined into it.
  - Friends are not found without an entry: clang writes no DWARF for one.
  - A constructor template's instance is a constructor to
    `_structor_bindings`, whose `C1` is bound; named `Box<int>` it was not,
    and the dedup kept its `C2`.
  (`test_instantiate.jl`, devtests `test_instantiate_live.jl`,
  `test_overload_template_live.jl`, `test_member_gaps_live.jl`.)
- **A `[types] templates` entry with a member that is an error for its
  arguments is compiled member by member** (2026-12-23,
  `_ill_formed_instances`; Eigen's `Matrix`, `simdjson_result`,
  Boost.Multiprecision's `number`). `template class T;` compiles every member,
  so one `static_assert` stopped the build. Only when the bare unit does not
  compile is each entry asked by itself: one whose class is fine is used
  (`replibuild_force::whole<T>`) and left to the forced unit
  (`_inline_method_plan`'s `by_member`), which drops the bad member with the
  compiler's message; `build` names each. One of the standard library's, whose
  members the forced unit never compiles, keeps the odr-use statements that
  compile. The unit is then compiled with `-fno-use-ctor-homing`, since it
  emits no constructor of the class. A project whose unit compiles is written
  and compiled as before. (`test_inline_methods.jl`, devtests
  `test_partial_templates_live.jl`.)
- **A graph library gets the units a single library gets, from the same
  function** (2026-12-10, `Compiler.run_generated_units!`): steps 4b (the
  forced unit), 4d (ownership) and 4c (thread-local accessors), each planned
  from the last extraction, compiled, relinked and extracted again. Each
  caller passes how it compiles and relinks (`GeneratedUnits`):
  `compile_project` its own, graph mode `GraphBuild.units_ir` and
  `GraphBuild.relink`. A change to a step, or a new step, is made there
  once; moving the steps out of `compile_project` left its libraries and
  metadata byte for byte as they were.
  - **One unit group per library** (`GraphBuild.unit_group`): the library's
    own group in its bucket's language that compiles the most of its units
    (a folded target's only when it has none), its include path first, then
    every other directory of the library. The library's config carries it
    as `[compile] flags` (`unit_compile_flags`), which is what the units'
    probes read (`_unit_probe`). A row that does not compile under it is
    skipped with the compiler's message.
  - **A probe that reads compiler diagnostics compiles with colour off**
    (`GraphBuild.UNIT_FLAGS`, with `-w -Wno-error`). CMake projects ask for
    `-fdiagnostics-color=always` (ROOT does), `_unit_bad_lines` then read no
    row, and one header that did not compile failed the whole forced
    unit: every row of the fixture's `shapes` was lost.
  - **What a linked library exports is left to it** (`_left_to_linked`,
    `GraphMode.provided_symbols`, the plans' `linked`): a dependent's debug
    info describes its dependencies' classes too, and their rows forced
    again were a second copy the wrapper's cross-library rule drops. And
    **the ownership unit plans with the linked libraries' records** for a
    class this library only declares (`_with_linked_records`): constructor
    homing puts a class's definition in the library that compiles its
    constructors, so a dependent returning one by value had no facts. A
    constructor the linked library binds through a whole call (no symbol of
    its own) is named in `provided` by its `C4` key, read off that library's
    metadata (`_whole_call_constructors`, 2026-12-19): asked by its variants
    alone, Abseil's `int128()` was planned again in each dependent.
  - **No two libraries of a graph give one name to two functions**
    (2026-12-19, `GraphMode.row_base`, `Compiler._rows_from`). The forced
    unit names its functions by row (`d<id>`, `s<id>`, `v<id>`, `n<id>`),
    and numbered from 0 in every library, Abseil's `replibuild_new::n0()`
    was five classes' constructors in eight libraries: the wrap drops a
    function an earlier wrapper binds by symbol, and the thunk cache is
    keyed by name. Each C++ library of a graph numbers from its own base
    (`ROW_ID_STRIDE` ids, in library-id order; the first from 0, as a
    single library), part of its metadata key. A new generated function
    named by a per-unit counter takes the base too, or is internal.
  - **Libraries go in load order**, so a dependency's units ran before its
    dependents read its exports. `metadata.key` is `metadata_key(link key)`
    (with `METADATA_STEPS`); a library whose key does not match is linked
    again from its own units first (`_forget_unfinished_links`): its
    library on disk may be a relink, and the steps start from the first
    link. A graph built before this relinks each library once.
  - **The first pass's `[types]` units are per library too** (2026-12-23,
    `[graph.types.<target>]`, `GraphConfig.types`). One function writes them
    for both builds (`Compiler.generate_type_units`); `GraphBuild.type_units`
    compiles them under the unit group before any link, so they are in the
    library's FIRST link, its link key and its first extraction. The table
    reaches everything else as the library config's own `config.types`
    (`LibraryPlan.types`, `_library_config`): a reader of `config.types`
    needs no graph case, and a message about an entry names its table
    through `Compiler._types_table`, never a literal `[types]`.
    - `GraphBuild.library_types` alone says which library a table is for
      (`find_target`, as `[graph] targets`) and refuses the rest, before the
      generators run. A top-level `[types]` with entries is refused at load.
    - The link key takes the entries as written beside the units' IR
      (extraction keys the STL table by an entry's text), and nothing at
      all for a library with no table: its key must not move.
    - A template instance is declared, by the DWARF, in
      `replibuild_templates.cpp`: `TypeImports._tu_local` leaves that unit
      out, or a dependent emits its own copy of the type.

    (`test_graph_types.jl`, devtests `test_graph_types_live.jl` on
    `test/graph_types_test`.)
  - Not in a graph: `[compile] header_sources`.

  (`test_graph_units.jl`, devtests `test_graph_units_live.jl` on
  `test/graph_units_test`.)
- Anonymous structs/unions get synthesized names (`Parent_u`, `Parent_anonN`), which
  must be pre-sanitized. They are deduplicated across CUs and emitted as aligned
  opaque regions; C11 anonymous members are injected as fields. One named after a
  parent the provenance gate drops is dropped with it (`drops_type`): that is a
  lambda's closure, declared in the project but named after libc++'s
  `__func<(lambda at <path>:<line>:<col>)>`. **A C++20 coroutine's frame is
  dropped there too, with every record declared inside it**
  (`_compiler_made_record`: the name LLVM writes, `<linkage name>.coro_frame_ty`,
  AND every member `DW_AT_artificial`; 2026-12-12), and is never a toolchain
  record a by-value crossing could bring back; a wrap of metadata built before
  drops them by that spelling (`_drop_coroutine_frames!`).
  (`test_coroutine_frames.jl`, devtests `test_coroutine_frames_live.jl`.)
- **A type is keyed by its name, with its scope where one bare name is defined
  differently in two scopes** (2026-12-10, `_scope_shared_names!`). DWARF names a
  type by its bare name. Before any name is read, every record and enum whose bare
  name has two or more shapes over two or more known scopes is renamed
  `<scope>::<name>` in `type_refs`, declarations included, keeping `bare_name`. A
  shape is what one Julia type standing for them would have to be (`_die_shape`:
  size, alignment, call convention, each member's name, place and TYPE, each
  base; an enum's integer type and enumerators), and the pass runs to a fixed
  point, since a record holding a split type differs only once that type is
  split: compared at bare names, two `Row`s holding `ints::Cell` and
  `reals::Cell` were one entry that crossed by value with the wrong member type
  and no trap. A split entry's `scope` is `""` (`_stated_scope`: scope and name,
  joined, spell the type); one at global scope keeps the bare name.
  - Left as before: two shapes in ONE scope (C's two `struct state`s; two units'
    anonymous namespaces), a type of unknown scope (local to a function), and the
    toolchain's types (`_dropped_by_provenance`: the string reader and the STL
    paths find their parts by DWARF name). In C++ two units' GLOBAL types of one
    name are merged into one DWARF type by the link (LLVM uniques C++ types by
    mangled name), so the DWARF is wrong for one unit and nothing can tell.
  - What one name still covers keeps the old rule: `_canonical_definition` keeps
    one by content and marks `conflict` when layouts differ, with every
    definition's size in `conflict_sizes`; the same type spelled differently by C
    and C++ units (`_Bool`/`bool`, `_anon1`/`data`) is one entry.
  - A pass that lets one DIE win iterates `_die_order`, never `type_refs`, whose
    hash order moves with the Julia release and every offset shift.
  - A split name contains `::` with no `<>`: a reader that takes a spelling for
    an identifier must accept `ns::T` (`_library_field_type`,
    `_record_name_as_emitted`), or the type falls to bytes.
  - The entry the old rule kept carries `legacy_name` (`_legacy_picks`, which
    also keeps the old `Row` with the old `Cell`): the wrapper binds the bare
    name to it (Generators). A bare name that keeps a global definition of its
    own spells that one now; `_mark_shared_names!` prints each such name.

  Needs a rebuild. (`test_scoped_names.jl`, `test_emission_determinism.jl`,
  devtests `test_scoped_names_live.jl`, `test_determinism_fixture.jl`.)
- **No call passes a conflicted name by value**, nor a record holding one by value
  at any depth. An enum crosses as an integer of its width, so it traps only when
  its `conflict_sizes` differ. `FunctionGen.conflicted_within` is the one walk:
  `by_value_crossing` returns `:conflict`, `is_ccall_safe` sends a C++ function to
  BRANCH 1's trap, and GeneratorC and the shared varargs path trap with
  `_conflict_trap_body`. Since scoped names, what is conflicted shares its scope
  too, or has none known, and `_CONFLICT_TRAP_NOTE` says so. (`test_conflicted_names.jl`, devtests
  `test_conflict_trap_fixture.jl`, whose C++ same-scope types are in anonymous
  namespaces.)
- **A constant GNU readelf prints from four or eight bytes is hex**
  (`DW_AT_count : 0x10000`; one or two bytes print in decimal). Read it with
  `_dwarf_count`, never `(\d+)`, which takes the `0`: an array of 65536
  elements or more had no elements and no size (lz4, miniz, pcre2, box2d,
  libjpeg-turbo and three more Hub libraries), and a bitfield 8 KiB into its
  record had offset 0. A fix here reaches a package on a rebuild.
  (devtests `test_libdw_dwarf_live.jl`.)
- **A declaration file is an absolute path, whatever the DWARF version.**
  `_dwarf_file_tables` reads each table by its own column header (DWARF 4 and
  earlier print `Entry Dir Time Size Name`; read as DWARF 5's shape, every name
  of a `-gdwarf-4` build came out as `0\t0\t<name>`), and `parse_dwarf_dump`
  resolves a relative name against the unit's `DW_AT_comp_dir`, which DWARF 4's
  table does not carry. (devtests `test_libdw_dwarf_live.jl`.)
- **Two parsers, two dialects.** `Compiler/ParseDwarfDump.jl` parses **GNU
  binutils** output only (readelf on Linux, GNU objdump on Windows;
  byte-identical). `DWARFParser.jl` parses
  llvm-dwarfdump. Never copy a regex between them, and never route the readelf
  parser to llvm-dwarfdump.
  The two dumpers also spell tags differently: binutils writes
  `DW_TAG_template_type_param`, llvm-dwarfdump `…_parameter`. The readelf parser
  matches the short spelling, a prefix of both; a new tag match must be checked
  against a real readelf dump, not against llvm-dwarfdump's
  (`test_dwarf_attribution.jl`).

- **A pointer or reference to an enum is an address** (2026-11-18,
  `cpp_to_julia_type`: `E*` is `Ptr{E}`, `E&` `Ref{E}`; only by value is it the
  enum). Mapped to the enum, `void out(enum E *)` took the value and C wrote
  through it. A generator set built by scanning emitted text for type names
  adds `_pending_enum_type_names(enum_chunks)`: the enum section is pending
  records, not text. A parameter or return still `Any` after the mapper is one
  trap stub naming the C type (`_unmapped_crossings`), on every ccall-emitting
  path of both generators. An enum defined with no enumerators has an entry
  (`std::byte`), a toolchain one only where the exported surface names it, and
  such enums skip the member-set dedup. An enum only DECLARED, and defined by
  no unit (Abseil's `enum class FormatConversionChar : uint8_t;`), has none: a
  record member of one is spelled as the integer of the declaration's
  `DW_AT_byte_size` (its `DW_AT_type` where written, else unsigned) and marked
  `declared_enum` (`_declared_enum_member!`, 2026-12-12, needs a rebuild), and
  without a size it stays a refusal saying so. (`test_type_mapping.jl`,
  `test_by_value_crossing.jl`, devtests `test_type_mapping_live.jl`,
  `test_declared_enum_members_live.jl`.)
- **A reference to a pointer is the address of a pointer** (2026-12-12):
  `X*&`, `X* const&` (DWARF: `const X*&`) and `const X* const&` are
  `Ref{Ptr{X}}`, on both call paths. The mapper strips the reference before
  counting stars; GeneratorCpp's `_ccall_param_type` re-types older metadata's
  `Ref{X}` from the C spelling (`_reference_to_pointer_type`) and spells each
  level of a nested `Ref{Ptr{…}}` on its own, never sanitizing the inner
  `Ptr{ns::X}` whole (`Ptr_ns_X` is bound nowhere, and the module did not
  load). (`test_pointer_references.jl`, devtests
  `test_pointer_references_live.jl`.)
- **A constructor's marker can carry ABI tags** (2026-12-01):
  `C4B9nqe230104E…` is a libc++ constructor (`_LIBCPP_HIDE_FROM_ABI` tags
  every member libc++ keeps out of its ABI with its release). Find a marker
  with `_structor_marker`, which reads each tag by its length
  (`_after_abi_tags`), and derive variants with `_constructor_variants` and
  `_complete_object_constructor`, never with a `C[124]E` regex: that one
  dropped every libc++ constructor from `record_abi`, `std::string`'s
  included. Destructor matching still reads `D[124]Ev$`; no tagged
  destructor has been seen. (`test_std_strings.jl`.)
- **A base-object variant's VTT is that variant's own parameter** (2026-11-18):
  the definition with one parameter more than its declaration gets an entry
  under its own symbol, the VTT marked `artificial`, and the unified C4/D4 key
  keeps the declared list in any DIE order. An artificial parameter after
  `this` is not the test: an implicit copy constructor's source is artificial
  too. (`test_structor_variants.jl`.)
- **A symbol no DIE describes is never called with a guessed signature**
  (2026-11-18). It takes the signature of a described exported function at its
  address (`_alias_signature_key`, `alias_of`), or stays `return_type_source:
  inferred`, which both generators emit as `_no_debug_info_stub`. An alias of a
  `static`, hidden or `__rb_`-promoted function is refused: a local name is no
  key into the function table. `parameters_source: inferred` alone (K&R) is
  still called. (`test_alias_signatures.jl`, devtests
  `test_alias_signatures_live.jl`.)

### Generators

- **The STL screen is asked with the record's definition.** `_is_stl_internal_type`
  matches bare names, which is all DWARF keys records by, and screened
  `boost::core::basic_string_view<char>` like `std::string_view`. Every record
  definition carries `scope` (the parser's `_scope_of`, from namespace DIEs that
  set the depth context like records), and GeneratorCpp asks
  `_is_stl_internal_record(name, dwarf_structs)` through its `_stl_internal`
  closure: outside `std`/`__gnu_cxx`/`__cxx*` a record is never STL-internal; with
  no scope, or inside `std`, the name decides as before. A record marked
  `"toolchain"` (promoted, above) is never STL-internal either. Never call the
  name-only screen in the generator. The key needs a rebuild.
  (`test_record_scope.jl`, `test_toolchain_records.jl`.)
- **A `[types] templates` entry is matched to the compiler's spelling, never to
  its own text.** The templates TU instantiates `replibuild_force::tag<T, N>(T*)`
  per entry, and `_stl_methods_from_nm` reads the demangled `T` off the symbol
  table to key the STL method table by the entry as written
  (`std::vector<Clipper2Lib::Point64>` reaches `vector<Point<long>>`'s members;
  the entry's `container` field carries the canonical spelling). Only
  `_STL_TABLE_CONTAINERS` get a table; any other template is instantiated for
  its DWARF alone. An entry that yields no table is a `@warn` from
  `_stl_table_gaps`, never silence, and a vector factory whose element has no
  Julia layout in the wrapper is a `@warn`, never `CppVector{Any}`.
  (`test_stl_table_matching.jl`, `stl_test/verify.jl`'s `Pt64` testset.)
  **That holds for an entry as written too** (2026-12-11,
  `_is_stl_table_entry`): a library class template listed there
  (concurrencpp's `lazy_result<bool>`) got a table, the STL pass thunked its
  destructor and `count()` beside the function-thunk pass, and the
  redefinition failed the library's whole thunk module. The STL pass also
  leaves out any symbol another pass of the module wrote (`generate_stl_thunks`'
  `declared`, for metadata built before), and the JIT and the AOT stage
  refuse a module that defines one function symbol twice, by name
  (`duplicate_symbols`). A new pass that writes `func.func`s asks
  `module_symbols` of what is written before it. (`test_template_dtor_thunks.jl`,
  devtests `test_template_dtor_thunks_live.jl`.)
- **Integer parameters are `::Integer` unless an overload set disagrees on their
  width.** `_integer_width_overloads` predicts each wrapper's name and dispatch
  signature the way the function loop builds them and marks the positions a set
  of distinct symbols differs on; those keep the C type so dispatch separates
  `f(int)` from `f(long long)`. A width is the type the alias names on this host
  (`_concrete_ctype`): `int` and `long` are one width on LLP64, `long` and `long
  long` on LP64, and a set that differs only in spelling stays `::Integer`.
  `_method_sig_keys` keys by the same concrete types, so two spellings of one
  width dedup instead of defining one signature twice, which precompilation
  refuses. A change to how the loop types or names a function
  must move the prediction with it. (`test_integer_width_overloads.jl`.)
  **The same rule types a pointer and an enum** (2026-11-13): a pointer
  parameter is `::Any` (a `Managed` object, a `Ref`, a `String` pass through
  `unsafe_convert`) and an emitted enum relaxes to `::Any` too (an `Integer`
  still passes), unless the set disagrees on the position, which then takes
  `_strict_param_spelling`: the pointer's target as a `Union` of what callers
  pass (`_CHAR_POINTER_UNION` for a `char*`; `Ptr{T}`, `Ref{T}`,
  `AbstractVector{T}` and the owning types for a record; `Any` for `void*`
  and for a target nothing emits), the enum as itself, never `Union{E,
  Integer}`, which would take an integer overload's arguments. The
  prediction and the loop spell a strict position through that one function.
  A `T&&` overload beside its `const T&` twin is not emitted at all
  (`_rvalue_shadowed`): both are one Julia signature and the kept one used
  to be whichever came last, a move where the caller meant a copy. The thunk
  manifest is the set the FINAL text calls (`_thunks_named_in_text`), so a
  chunk the dedup dropped leaves no thunk; the 87 it left across the Hub
  were compiled for nothing. (`test_tier2_typed_dispatch.jl`.)
- **A Julia string goes to the `std::string` overload where a `const char*`
  one stands beside it** (2026-12-19, `_string_beside_char_pointer`). A
  strict `const char*` position (`_CHAR_POINTER_UNION`) and
  `_STD_STRING_PARAM` both name `AbstractString`, so where a third overload
  makes the position strict (jsoncpp's `Value(ValueType)`) a string was an
  ambiguity; where the position is `::Any` the `std::string` method already
  won. Read off the FINAL text, after the dedup: two `function` definitions
  of one name and arity, equal (`_concrete_sig_type`) at every position but
  one, there `_CHAR_POINTER_UNION` and a built `std::string`
  (`_builds_std_string`); the first takes `_CHAR_POINTER_BYTES` there, in
  its definition and its docstring's line. Only then: a string call was
  ambiguous or went to a third method, so nothing that worked moves. A pair
  told apart by another position (`f(const char*, int)` beside
  `f(const std::string&, double)`, two text positions) is left alone, since
  narrowing it turns working calls into `MethodError`s. A kept-string
  position (`_kept_string_positions`) then refuses the string with its
  `ArgumentError`; an unbuilt `std::string` is not `_STD_STRING_PARAM` and
  changes nothing. **A rule that takes a type away from a position is
  decided on the methods as Julia sees them, and shows each call it moves
  was an ambiguity** (the test calls every combination of argument kinds,
  before and after). Reaches a package on a re-wrap.
  (`test_string_beside_char_pointer.jl`, devtests
  `test_overload_dispatch_live.jl`.)
- **A receiver beside a parameter makes the parameter strict, and the
  receiver stays `::Any`** (2026-12-10, `_integer_width_overloads`; John:
  "fix the member static overload"). A member `Text name()` and a static
  `const char* name(Kind)` are, to Julia, one-argument functions of one name:
  the object, or the enum. Both were `name(::Any)`, since the receiver is
  never a strict position and the prediction skipped any position where one
  member of the set had `this`.
  - Where one function of the set has its receiver at a position and another
    has a parameter there, the parameter takes `_strict_param_spelling` (the
    enum as itself, a pointer as the Union of what callers pass for its
    target). The receiver is still `::Any`: every caller passes it a
    `Ptr{Cvoid}` or an owning object, and tinyxml2's two destructor entries
    differ only there.
  - Not where that spelling is `Any` (a `void*`, a name nothing emits), nor
    where it is what a receiver of the set is (a static taking a pointer to
    the class itself): one signature to Julia, and the dedup keeps one and
    names the other.
  - Only a receiver the metadata lists (`this` as the first parameter). One
    the loop injects is not in the prediction's parameter list, so such a
    member and a static of its name are still not compared.
  - **The dedup drops a chunk when ANY of its functions is taken, not only
    when all are** (`_dedup_method_chunks`). A chunk is one C++ function and
    may define several Julia functions (`f` and `f_ptr`, `f` and `f_held`).
    Kept for the free ones, it defined the taken one twice, and
    `_assert_no_duplicate_methods` refused the whole wrapper: ROOT's Core,
    190,000 lines, for `TDataType::GetTypeName()` (returns a `TString`)
    beside the static `GetTypeName(EDataType)` (returns a C string, so it
    brings `_ptr`). No wrapper that wrote before had such a chunk: the guard
    would have refused it.
  - **A new emitter that puts a second function in a chunk relies on that**:
    the siblings of a dropped function go with it.
  - **Where a member's receiver is, a parameter takes no untyped pointer**
    (2026-12-11, `_receiver_overload_positions`, `_untyped_pointer_dropped`).
    The receiver is `::Any` and an object made with `Libc.malloc` is a
    `Ptr{Cvoid}`; a parameter of a static of the same name and as many
    arguments whose spelling also takes `Ptr{Cvoid}` (a `std::string`'s
    `_STD_STRING_PARAM`, an array's or `std::function`'s strict spelling
    with no typed pointer) is more specific, and Julia gave it the object:
    POCO's `RegularExpression::match(re, s)` ran the static `match(subject,
    pattern)` with the object read as a `std::string`. Such a position
    drops `Ptr{Cvoid}`, in the prediction and the loop alike. Not by the
    relaxed key: the two methods were never one signature, so no
    disagreement pass saw them. **A spelling that admits `Ptr{Cvoid}` beside
    a sibling's `::Any` position is a dispatch question, whether or not the
    two collide.**

  - **Members of DIFFERENT classes under one name and signature each take
    their own class's object** (2026-12-12, `_receiver_collision_groups`).
    `[wrap.rename]` of `A::get` and `B::get` to one name gave one
    `get_value(this::Any)`, and the dedup's survivor ran on the other
    class's objects (Boost.Multiprecision lost 90 members so). There every
    receiver is strict, through `_strict_param_spelling` with `derived` (the
    emitted classes that begin with the class, `_primary_bases`, so a
    derived object reaches its base's member and the derived class's own
    member is the more specific method), in the prediction and the loop
    alike; an injected receiver is position 0 (`_injected_receiver`). Only
    members of different classes (`_receiver_class`, the demangler's
    `class`): one class's entries keep `::Any` and no other wrapper moves. A
    receiver the spelling cannot tell apart (`Any`: a class with no type;
    one spelling for two classes) is refused by symbol in the dedup
    (`refuse`), BEFORE the name rule, which would pick a keeper by spelling,
    and before `distinct`, which sees only chunks that collide; one stub per
    signature names every member of the set. A method proxy whose raw
    function's receiver is strict hands it `obj`, not `obj.handle`.
    `_crossings_differ` still never compares two receivers (a base's
    destructor symbol under a derived class's entry).
    (`test_member_receivers.jl`, devtests `test_member_receivers_live.jl`.)
  - **A reference to a class others derive from takes their objects at the
    base's part** (2026-12-12, `_class_ref_name`, `JITManager.ClassRef`). A
    `T&` or `const T&` (never `T&&`) to a class the module derives others
    from (`_ancestor_offsets`, through `_base_struct_key`) is `::Any`, or
    where a set disagrees `_strict_param_spelling` with `derived` (here the
    classes at a STATIC offset, `_sig_ref_derived`; a receiver's stays
    `_primary_bases`), in the prediction (`class_ref`) and the loop
    (`_object_param_spelling`) alike. Both paths check with
    `pointer_arg(ClassRef{T}, x)`: the thunk's body, and the plain call's
    conversion (`<p>_c`), which `ccall` passes at `Ref{T}`. It moves the
    address by `base_offset(T, X)`, which the wrapper writes for the bases
    its text names (`_base_offset_chunk`); a virtual or ambiguous base is an
    `ArgumentError` naming `<D>_as_<B>`, an unrelated object a `MethodError`
    as the old `Ref{T}` signature gave, an untyped `Ptr{Cvoid}` passes (the
    caller's word, as at `T*`). **Never an unadjusted address at a base not
    at offset 0.** Not where a sibling takes a pointer to `T` or a derived
    class there (`_class_ref_overlaps`): both unions would hold `Ref{T}`, an
    ambiguity where the reference was the method before. `T*` positions are
    unchanged (any `Ptr` as is). The upcast helpers take what a caller
    holds through `JITManager.object_address` and return the typed base
    pointer. (`test_derived_refs.jl`, devtests `test_derived_refs_live.jl`.)

  Reaches a package on a re-wrap. (`test_member_static.jl`,
  `test_overload_dispatch.jl`, devtests `test_member_static_live.jl` on
  `test/member_static_test`, `test_overload_dispatch_live.jl` on
  `test/overload_dispatch_test`.)
- **A C++ `double` or `float` takes any real number no overload beside it takes**
  (2026-12-25, `RealsCpp.jl`, `_real_levels`): `::Base.Real`, converted in the
  body as an integer is (`_integer_arg_conversion`).
  - Beside an integer, a `bool` or a strict enum it takes any but integers. So
    the two share no value at that argument, and no other argument can make a
    call ambiguous. Never `Base.Real` there because `::Integer` is more specific:
    `f(::Integer, ::Any)` beside `f(::Base.Real, <a string>)` is an ambiguity.
  - It keeps the C type beside the other floating type (`long double` included)
    and beside a position that takes numbers as something else: an enum at
    `::Any`, an optional. What a position takes is `_real_kind`'s answer, on the
    spelling the overload prediction gives.
  - **A new kind of position that takes a Julia number says so there**
    (the `anything` of the `_real_param_levels` call, for one spelled `Any`), or
    a `double` beside it takes the calls it has.
  - The method proxies and a factory class's constructors ask the same function;
    each converts before it calls on, so it reaches the raw function it always did.
  - `const double&` and a union member's setter keep the C type.

  Reaches a package on a re-wrap. (`test_real_params.jl`, which calls every
  overload set with every kind of argument before and after, devtests
  `test_real_params_live.jl`.)
- **A C++ `unsigned char`, `signed char` or `intN_t` takes any `Integer` only where
  no other function of its name and arity takes an integer there as anything
  else** (2026-12-31, `_fixed_integer_positions`, by `_real_kind`). The metadata
  spells these `UInt8` to `Int64`, and they are never added to `_INTEGER_CTYPES`:
  beside `f(int)` that makes both positions strict, and `f(5)`, the `int` one's
  call, reaches neither. Beside another width, a `bool`, an enum or an optional it
  keeps its exact type. Method proxies and factory constructors keep the C type of
  every integer. Reaches a package on a re-wrap. (`test_integer_params.jl`, before
  and after as above, devtests `test_integer_params_live.jl`.)
- **A C wrapper's integer parameter takes an enum too** (2026-11-15,
  `_C_INTEGER_PARAM`, `Union{Integer, Base.Enum}`): C converts an enumerator
  silently and raylib's `IsKeyDown(int key)` is called with `KEY_SPACE`, an
  open enum that is not an `Integer`. GeneratorC and the C arm of the varargs
  path's fixed parameters spell it through that constant; C++ keeps
  `::Integer`, where `f(int)` may stand beside `f(E)`'s `::Any` method. The
  relaxed types are `_C_INTEGER_PARAM_CTYPES`: the C aliases and the
  fixed-width types (`int32_t` is `Int32` in the metadata), one list for
  both paths. (`test_c_generator_policies.jl`, `c_test/verify.jl`.)
  **The converse holds too** (2026-11-18): a C wrapper's by-value open-enum
  parameter is `Union{E, Integer}`, converted with `E(x)`
  (`_open_enum_type_names`; the varargs path reads the parameter's
  `open_enum` mark). Pointers to enums and graph-imported enums are
  unchanged, and C++ keeps the enum strict inside an overload set.
  **A bitmask enum's parameter is an integer parameter** (2026-12-06,
  `_bitflag_enum_type_bases`): `_C_INTEGER_PARAM`, converted by
  `_integer_arg_conversion` to the integer the alias names, so a value that
  does not fit is an `InexactError`; the varargs path's fixed parameters read
  the `bitflag_base` mark. Typed as the alias (`const VTermModifier = Cuint`)
  it took exactly `UInt32`, and libvterm's `vterm_keyboard_key(vt, KEY_ENTER,
  0)` was a `MethodError`. C++ was left: its relaxed spelling of the position
  is `::Any`, which `ccall` converts and range-checks itself, and inside an
  overload set the enum stays strict. (`test_bitflag_enum_params.jl`.)
- **A padded struct also takes its members alone, and Julia's constructor with
  every field stays** (2026-12-31, `_member_constructor_chunk`, both
  generators). Consumer code calls the positional constructor, so the padding
  fields are never dropped for this; the second method fills them with zeros.
  Which fields are padding is recorded where the struct is written
  (`struct_member_fields`), never read off a name. No method is added where
  the final text has another of the struct's name that takes as many
  arguments. An enumerator goes into an integer field through `OpenEnums`'
  `Base.convert`, and a `char[N]` member's text is `RepliBuild.text`: the field
  keeps its tuple type. (`test_struct_values.jl`, devtests
  `test_struct_values_live.jl`.)
- **A by-value `char` is the host's `char`, and a bitfield has its declared
  type's sign** (2026-11-18). The metadata spells `char` as `UInt8` (pointer
  positions rely on it), so a by-value `char` parameter was `zeroext` and a
  `Cchar` argument a `MethodError`; `_char_param_ctype` respells it `Cchar`
  (and `signed char` as `Int8`, since `Cchar` is `UInt8` on AArch64) inside
  both generators' `_ccall_param_type`, so a re-wrap fixes old metadata.
  Every integer argument is converted through `_integer_arg_conversion`
  (both generators' ccall bodies, the C varargs arm, `_tier2_invoke_args`),
  which takes -128..255 for a `char`. `FunctionGen._narrow_int_extension`
  reads the C spelling before `julia_type` for the same reason. Inside a C++
  overload set a `char` position is `::Cchar`, so a `UInt8` reaches it only on
  a host whose `char` is unsigned. A signed bitfield reads sign-extended as
  the type `_bitfield_signed_type` gives (the declared type, an enum's
  underlying type, `Cchar` for plain `char`) and its setter takes exactly the
  field's range (`_bitfield_sign_extend`, `_bitfield_signed_store`); unsigned
  and `bool` fields emit what they did. A test here states its expectation
  through `Cchar`, never `Int8`. (`test_char_bitfield_emission.jl`, devtests
  `test_char_bitfield_live.jl`.)
- **A thunk extends an integer narrower than `int` to 32 bits, and an enum is
  an integer** (2026-11-16, `_enum_mlir_int`, `_narrow_int_extension`). The
  x86-64 convention as compilers implement it has the CALLER extend such an
  argument, and clang's callees read it 32 bits wide (`i8 zeroext`). A
  by-value enum took the record path, `!llvm.struct<"E", (i8)>`, which is
  coerced to a whole register read from one byte of storage, so the bytes
  above were stack garbage: Jolt's `GetNumActiveBodies(EBodyType)` (`enum
  class : uint8`) indexed an array with it. An enum now crosses as its
  underlying integer by `byte_size`, never through `map_cpp_type(julia_type)`
  (a struct for `Int8`, `UInt16`), and any `i1`/`i8`/`i16` argument is loaded
  at its width, extended (`llvm.zext`/`llvm.sext` by the parameter's or the
  enum's signedness; plain `char` follows `Cchar`) and passed to a callee
  declared `i32`. A real one-member record is still a record: its callee
  reads only its bytes. (devtests `test_narrow_args_live.jl`, whose child
  segfaults on the old lowering.)
- **A Tier 2 argument is converted to its C width in the emitted body.** A
  thunk loads the C parameter's width from the argument's storage, so a
  Julia integer narrower than the C type was read past its box
  (`as_int(attr, Int8(-1))`: garbage, pugixml 2026-11-03). `_tier2_invoke_args`
  spells every `::Integer` parameter through `_integer_arg_conversion`
  (`Ctype(name)`, with `char`'s wider range) and an emitted enum as its base
  type; a new scalar kind in a Tier 2 signature must go
  through it. (`test_tier2_scalar_widths.jl`, devtests
  `test_cpp_record_routing.jl`'s `scalar_widths`.)
- **Two generators, one answer.** C and C++ duplicate type sets by design, for
  isolation. Shared decisions must still agree, so put the derivation in
  `Wrapper/Utils/` rather than copying it. Agreement is necessary, not sufficient.
- **One Julia type per C++ type across a graph** (2026-11-10,
  `Wrapper/TypeImports.jl`, design `docs/updates/CROSS_LIBRARY_TYPES.md`).
  Every wrap writes `type_manifest.json` beside its library, derived from the
  FINAL text: the types it defined as its own, with Julia name, kind, size,
  `scopes`, layout signature, field layout, `Managed` type, strongly defined
  members, and the symbols the wrapper binds. In graph mode `wrap` goes in
  topological order and `_resolve_type_imports` decides each type against the
  earlier manifests: the first earlier library that emitted it owns it when
  the scopes meet, the layout signatures agree where both have one (unequal in
  one scope is a wrap ERROR, never a silent pick) and no member is defined
  strongly in both (an error; skipped on PE). **A name marked `conflict` on
  either side is never imported and never an error** (2026-12-10): it is
  several types in that library, one kept for the name, and nothing says the
  kept one is the other library's. ROOT's Core has `TDirectory::TContext` and
  `TVirtualPad::TContext` and kept the pad's; RIO's `TContext` is the
  directory's, so "one scope, two layouts" refused RIO's whole wrap for what
  is no ODR violation. The type stays the importing library's own, reported. Scope unknown keeps the type
  own, reported; a name reached only by declaration imports on the bare name.
  `_apply_type_imports!` gives the entry the owner's body marked `"imported"`,
  so every layout reader sees the owner's definition, and **every per-type
  emission loop in both generators asks `_emits_type`** (forward declarations,
  structs, enums, `Managed`, factory structs, upcasts, setters, the layout
  table). An imported type is one `const` naming the owner's through
  `Base.parentmodule(@__MODULE__)` (`..Owner.X` is import syntax, not an
  expression), emitted before the enums, and an imported enum brings one more
  per enumerator, aliasing the name the owner's text BINDS (the manifest's
  `enumerators`: `[base, bound, value]`), with the owner's collision rule
  applied against the importer's own names (`World.Happy === Hello.Happy`; the
  Hub's hello_world report, 2026-11-11); `_assert_no_imported_redefinition`
  refuses a text that defines one. The owner's `Managed`, factory struct and
  `<f>_safe` are the owner's alone; `has_subclass` is widened with
  `graph_subclassed`; a function an earlier wrapper binds is dropped; a
  placeholder of a later owner gets the owner's `unsafe_convert`. The thunk
  side reads `type_imports.json` through `JLCSIRGenerator.apply_type_imports!`
  (JIT and AOT), whose RAII rows are `imported_raii` and get no thunk. The
  metadata keys `scopes` and `decl_files` are collected BESIDE the definitions
  (`_record_provenance!`), never inside them, or a header path would decide
  which definition `_canonical_definition` keeps. A single-library wrap has
  no earlier manifests and stays byte-identical. **A name one library split by
  scope and the other did not is one type** (2026-12-10): Core has
  `TDirectory::TContext` (split, `bare_name`), RIO only `TContext` of scope
  `TDirectory`. With no owner on the key, `_scope_alternates` gives the other
  spelling (a bare key needs exactly one known scope), `_is_scoped_twin` checks
  the owner's entry is that type, the scope check compares scopes as the keys
  spell them (`_effective_scopes`: a split entry lists `""`), and every other
  check is the same; the importer binds its own name and the owner's
  (`TContext` and `TDirectory_TContext`), `type_imports.json` names
  `owner_key`, and the owner's `legacy_name` is not copied. **The owner's owning
  type passes where the importer takes the class by reference or by pointer**
  (2026-12-23, `_imported_owners`; before, only at an untyped pointer, and a
  `const X&` was a `MethodError`). The manifest's `managed_ref`, read off the
  owner's text, says whether that type converts to `Ref{X}` (made with `new`):
  a reference position asks it, never the name, and an owner's manifest
  without the key changes nothing. The importer aliases the type
  (`const ManagedX = ….ManagedX`) and never emits one. Which names are free is
  known only when the text is whole, so a signature is written with a mark
  that `_name_imported_owners` replaces: by the alias, or, where the module
  binds that name itself (a function, an enum, an enumerator), by the owner's
  own name, with a `wrap:` line. (`test_cross_library_types.jl`,
  devtests `test_cross_library_types_live.jl` on `test/xlib_test/`.)
- **Receiver (`this`) gates**: `FunctionGen._has_receiver` and GeneratorCpp's
  `_cpp_this_param` must agree (corpus test in `test_symbol_hygiene.jl` over the
  vendored `test/fixtures/receiver_gate_corpus.json`; regenerate with
  `test/tools/gen_receiver_corpus.jl`). A ctor/dtor always has a receiver. A definition
  DIE's `DW_AT_object_pointer` is recorded as `has_object_pointer`, and `false` (a
  static member) overrides the class heuristic in both gates. Declaration DIEs never
  carry the attribute, so a missing key must keep the heuristic.
  `_cpp_innermost_scope` keeps `<…>` and `_bare_type_name_cpp` strips it; they are
  not interchangeable.
- Generated wrappers precompile inside consumer packages: dedup methods by dispatch
  signature, and put all process side effects in `__init__`.
- **A finalizer frees what it owns.** `Managed<X>` and the struct a factory
  function makes call the class's deleter by mangled symbol: the library's
  deleter function (no receiver by `FunctionGen._has_receiver`, one `X*`, named
  delete/destroy/free), else C++ `delete` where the class has a D0 (the rule
  below). D1 and D2 end the lifetime without freeing
  and are `<X>_destroy_<X>`; D0 is `<X>_delete_<X>` (2026-11-14,
  `_is_deleting_destructor`, decided in `_julia_function_name` by the symbol
  alone), with a docstring that says it frees through the class's `operator
  delete`. Named `destroy_` too, a class whose only destructor is D0 (an
  implicit virtual destructor at -O2: 93 of Bullet's 259) ran `delete` under
  the non-freeing name, and the Hub's Bullet run freed the box twice. The wrap
  report names such classes. A class with neither a deleter nor D0 gets no
  owning type. A factory struct's D0 also needs a class nothing in the library derives
  from, and a factory makes the class its pointer names, or a subclass its name
  names. **A method proxy keeps `obj` alive across the call** (`GC.@preserve
  obj X_method(obj.handle, …)`): the owner is dead once its handle is read,
  and a Tier 2 invoke allocates before C++ runs, so its finalizer could delete
  the object under the call (2026-11-10). Anything that passes a handle out of
  an owning type into Julia code, rather than straight into a `ccall`, needs
  the same. (`test_cpp_finalizers.jl`, devtests `test_cpp_finalizers_live.jl`.)
- **An object is ended through its own destructor, by a call the build's
  compiler makes** (2026-12-31, `Compiler._virtual_destructor_plan`; leveldb's
  `DB`). `X`'s `D0` or `D1` called by its symbol runs `X`'s destructor whatever
  the object is: a derived class's was skipped, and an abstract class's `D0`
  is a trap clang writes.
  - DWARF has no vtable slot for a destructor, so the forced unit has the
    calls (`_destructor_line`: `delete self`, `self->~X()`), rows of the
    default-argument list marked `virtual` and `ends`. They stand for the
    destructor's symbol (`virtual_dispatch`), so names, `[wrap.rename]` and
    `exclude_symbols` are the destructor's. A protected destructor is reached
    through a class the row derives.
  - **Whatever deletes an object asks `deleters_mangled`, whatever ends a
    temporary asks `_collect_class_raii`**, which skips these functions: a
    temporary is exactly its class. A new
    emitter never picks a `D0` by its symbol itself.
  - With no such function (a private destructor, a class no header declares,
    metadata to rebuild) the symbol is called as before, and the wrap names
    the classes others derive from; an abstract class's is a refusal
    (`_abstract_destructor_refusals!`), and it has no `Managed` type. The
    metadata's `default_arguments.destructors` has each reason.
  - Needs a rebuild; a re-wrap alone takes `del<X>` or `replibuild_over_end_<n>`
    for the owning type where the library has one.

  (`test_delete_base.jl`, devtests `test_delete_base_live.jl` on
  `test/delete_base_test`.)
- **A factory class a record's field names is defined before every record**
  (2026-11-18, `_idiomatic_early_type`). The owning `mutable struct X` a
  factory makes was written after every record while the struct loop counted
  it defined at its DWARF position, so `struct Cage { Animal *pet; }` emitted
  `pet::Ptr{Animal}` above `Animal` and `using` was `UndefVarError`. For a
  class a field names (`Ptr{X}`, `Ptr{Ptr{X}}`, `NTuple{N, Ptr{X}}`), the type
  goes in a slot ahead of the struct definitions with one inner constructor
  that only stores the handle (`X(::Base.Val{:_rb_adopt}, ::Ptr{Cvoid})`), and
  its factory constructors are OUTER constructors in the idiomatic section,
  after every type: a constructor's argument types are evaluated where it is
  defined, and a factory may take the record holding the pointer, so moving
  the whole struct earlier only moves the failure. A class no field names
  keeps its inner constructors byte for byte. **Julia evaluates a field type,
  a type parameter's bound and a method's argument types at definition**:
  `_assert_types_defined_before_use` (inside `_assert_wrapper_loadable`)
  refuses a wrapper that names, in one of those positions, a type the module
  binds only further down. A new emitter that writes a type or a typed
  signature must place it after what it names. (`test_factory_field_order.jl`,
  devtests `test_factory_field_order_live.jl`.)
- **One method per dispatch signature, everywhere** (2026-11-18). An
  emitter's dedup keys on the dispatch signature (`_concrete_sig_type`, as
  `_method_sig_keys` does), never on the parameter text: factory
  constructors keyed on text with the names in it defined `Animal(::Cint)`
  twice for `make_animal(int legs)` and `make_animal_doubled(int half)` (the
  later replaced the earlier silently, and a precompiled consumer refused to
  load), and dropped one of two factories whose parameter text was equal
  (`finalizer_test`'s `Rect`, `vi_test`'s `Left`). A signature exactly one
  factory has keeps its plain constructor byte for byte; one several share
  is none of theirs: each is `X(Val(:<factory>), …)`, the tag being the
  factory's `_julia_function_name`, in the inner and the early (outer) form
  (`_factory_ctor_plan`), with the struct's docstring and a `wrap:` line
  naming them. **Never a silent pick between two different C++ functions.**
  Method proxies are keyed the same way and collapse only onto one raw
  target. `_assert_no_duplicate_methods` (in `_assert_wrapper_loadable`)
  refuses a wrapper whose parsed text defines one method twice.
  (`test_factory_ctor_collisions.jl`, devtests
  `test_factory_ctor_collisions_live.jl`, `test_cpp_finalizers.jl`.)
  **Two functions of one signature that read an argument as different C++
  types bind neither** (2026-12-11, `_dedup_method_chunks(…; distinct)`,
  `_crossing_identities`, `_crossings_differ`). The dedup's "last wins" kept
  tinygltf's `Value(const Array&)` for `Value(const Object&)`, both `::Any`,
  and the kept one read a `std::map` as a `std::vector`. The claim and every
  chunk it took the signature from go; one stub raises naming them
  (`_overload_refusal_stub`, a trap) and a `wrap:` line lists them;
  `[wrap.rename]` on a symbol binds it under a name of its own. What a
  position reads is the demangler's spelling with cv, spaces and one
  declarator cut, an integer by its width on this host, any `char*` one, a
  `void*` anything; two receivers are never compared. A collapse whose
  functions read the same types (`f(T*)` beside `f(const T&)`, `int` beside
  `long` on LLP64) and one beside a trap stub are the dedup's as before.
  **The shared-name rule runs first** (`_refuse_shared_names!`, between
  DIFFERENT C++ names): a chunk it leaves out claims and collides with
  nothing, so `distinct` is asked only of what is left, and never stubs a
  keeper for a function that rule left out or a signature it refused. An
  earlier-name forwarder has no `Mangled symbol` line and is never a party.
- **Of a `const` member and its twin that is not `const`, the wrapper calls
  the twin** (2026-12-07, `_const_shadowed`; John: "Yes, fix it"). Both are
  one Julia signature (`T& at(int)`, `const T& at(int) const`), and the dedup
  kept the last, which was always the `const` one: the metadata follows nm's
  sorted listing, where `f(int) const` sorts after `f(int)`. C++ calls the
  other on an object that is not `const`, which is every object a Julia
  caller holds. jsoncpp's `Value::operator[](key)` adds a missing member and
  its `const` twin hands back the library's one shared null value, so from
  Julia `root["key"]` never added a member, and a write through the result
  changed what every later missing key read (the Hub's jsoncpp audit).
  - **A twin is the same member, read off the demangled symbols, never
    symbol arithmetic** (2026-12-12, `_member_form`): qualified name without
    return type or ABI tag, parameters as the demangler spells them,
    qualifiers other than `const` (`&`, `&&`). Dropping the `K` of `_ZNK…`
    missed a member function template, whose symbol mangles its return type
    (yaml-cpp's `Node::operator[]<Key>`: `m[1] = 5` raised "invalid node"),
    and a class parameter by value beside the same by `const&`
    (nlohmann/json's `operator[](key_type)`: a missing key aborted), which
    `_twin_param` reads as one parameter; a scalar, a pointer and an enum
    (`is_enum` of the row's Julia type) by `const&` stay another Julia
    method and are no twin. A default-argument entry point follows the
    member it calls (`default_arguments`: `of`, `omitted`).
  - **The `const` one stays where it hands Julia a value and the twin does
    not hand one of the same kind** (`kind` in `_const_shadowed`, ranked
    native > record > address). Native: a scalar or an enum by value, and
    what the wrapper reads (`_reads_value`: text from a `std::string` by
    value or `const&`, a vector from a `std::vector<T>` by value or
    `const&`, a fixed array as a tuple). Record: a record by value, decided
    by `FunctionGen.by_value_crossing` of the return against
    `dwarf_structs` and `record_abi`, never the spelling. Address: a
    pointer, a reference the wrapper does not read, `void`. So a native
    value beside an address (`float operator[](int) const` / `float&`) or
    beside a record (the proxy: `bool operator[](size_t) const` /
    `reference operator[](size_t)`), and a record beside an address
    (bullet3's `getOverlappingPairs`), keep the `const` one; two of one kind
    (`const_iterator` / `iterator` in toml++ and jsoncpp, `const Node` /
    `Node`, two scalars, two addresses) are a pair, and the twin is called.
    Until 2026-12-12 any two return types kept the `const` one; the record
    pairs' Julia return type moved (`ConstIter` to `Iter`).
  - It also stays where the twin is not emitted (`_rvalue_shadowed`,
    `_array_const_shadowed`), where the wrapper refuses the twin and not it
    (`callable`: `thunk_crossings`' trap, a record with no layout), and
    where the two have different Julia names: a `[wrap.rename]` key on the
    `const` twin's symbol is how a recipe keeps both.
  - **A rule that picks one of two C++ functions for one Julia signature
    asks what a Julia caller holds** (an lvalue, a vector that is not
    `const`, an object that is not `const`) and is a pre-pass whose set
    leaves both the function loop and `dispatch_functions`. Never the
    dedup's "last wins": its order is nm's collation.

  Reaches a package on a re-wrap. (`test_const_twins.jl`,
  `test_const_twin_shapes.jl`, devtests `test_const_twins_live.jl` on
  `test/const_twin_test`.)
- **A type's constructor keeps its name over a function of that name**
  (2026-11-18, `NameScreen._constructor_clashes`). C gives struct tags a
  namespace of their own, so a global or a no-argument function named like a
  struct (curl's `const struct Curl_ssl *Curl_ssl;`, `struct pool
  *pool(void);`) defined the same Julia method as the struct's
  zero-initializer `T()`: the later replaced the earlier silently, and
  `_assert_no_duplicate_methods` then refused the whole wrap. The name
  screen lets a function stand beside a type of its name, since methods
  beside a type are its constructors; that is wrong only when the type's own
  emitted text already defines that signature. `_screen_verdict` now moves
  such a kept function to `name_` (reason `:type_constructor`, through the
  one existing mechanism, `_function_alternative`) and the wrap's `names:`
  report says so; `T()` stays the zeroed record for every struct, union,
  byte blob and bitfield record, in both generators. It reads the text with
  the guard's own `_method_definitions`, and only when a kept function shares
  a name with a type. A global's `<name>_ptr` accessor is named from the
  library's spelling and screened on its own, never derived from the moved
  value accessor: `conf_ptr()`, `Dict_ptr()`, not `Dict__ptr()`.
  `[wrap.rename]` still chooses a function's name first; it does not reach
  global accessors. **The same holds for the implicit field constructor**
  (2026-11-23, `_field_constructor_clashes`, reason `:field_constructor`): a
  kept function with a method of as many positional arguments as a struct of
  its name has fields (`_field_constructor_arities`: no inner constructor, not
  only `NTuple{N, UInt8}` fields) moves, since `pair(::Integer, ::Integer)`
  is more specific than Julia's converting `pair(a, b)` and took
  `pair(1, 2)`; no text defines that method twice. A byte blob, a bitfield
  record or a union is built from its bytes and moves nothing.
  (`test_type_name_collisions.jl`, devtests
  `test_type_name_collisions_live.jl`, `test_field_ctor_shadow_live.jl`,
  `test_name_screen.jl`.)
- **A pointer or reference return is typed from its declaration**
  (`_typed_pointer_return`, both generators): `T*`, `const T*`, `T&`, `T**` give
  `Ptr{T}`/`Ptr{Ptr{T}}` when `T` is a type the module emits
  (`_typed_return_names`, read off the emitted text), opaque `struct T end`
  handles included. A **mutable** record stays `Ptr{Cvoid}` (X5: a typed return
  invites `unsafe_load`), and so do `void*`, function pointers and unknown names;
  `char*` is the Cstring policy's. Typing is not ownership: a return typed only
  this way never gets the `_safe`/`Managed` wrapper (`newly_typed_return`), since
  `GetIO()` returns memory the context owns. A handle that appears only in returns
  has no `struct T end` (forward declarations come from parameters) and stays
  `Ptr{Cvoid}`. A function pointer is the type's own `(`, read outside the
  template arguments (2026-11-24): read over the whole spelling, a
  `const std::function<int (int)>*` return stayed `Ptr{Cvoid}` and did not
  pass where a `const std::function&` is taken.
  (`test_typed_pointer_returns.jl`, `test_placeholder_references.jl`.)
- **A reference to a smart pointer also takes a `Ref` of the bytes one is
  returned as** (2026-11-24, `_value_ref_bytes`, spelled by
  `_by_address_ctype` in the loop and in `_integer_width_overloads`'
  prediction). A `std::shared_ptr` or `std::unique_ptr` is a placeholder
  (`struct shared_ptr_Node end`, in `placeholder_struct_names`) with no value,
  and returned by value it is its bytes. A reference parameter typed
  `Ref{shared_ptr_Node}` took only a pointer already typed that way, so
  `sp_read(Ref(sp_make(5)))`, the manual's way for a returned container, was a
  `MethodError`. The position is now `Union{Ref{P}, Base.RefValue{NTuple{N,
  UInt8}}}`, `N` from `stl_value_bytes`, the size the by-value return has; on
  the plain-call path its `ccall` type is `Ptr{Cvoid}`, which only those two
  reach.
  - **Never `::Any` there.** That was tried first: any `Ptr` then passes
    (`pointer_arg`'s rule for a pointer position), and a `@cfunction` pointer
    given where a `const std::function&` is taken was read as the object and
    the process died. An untyped pointer is anything; a reference to a
    placeholder takes a typed pointer, or bytes of the one size.
  - A reference to any other placeholder (a `std::function`, a stream, a
    class only declared) is `Ref{P}` as before. A `std::ostringstream*` at a
    `std::ostream&` still needs the pointer converted by hand.

  (`test_placeholder_references.jl`, devtests
  `test_placeholder_references_live.jl`.)
- **The library populates the wrapper's namespace.** Generated diagnostics must call
  `Base.error(...)` (enforced by `_assert_base_calls_qualified`), and helpers must
  qualify `Base.get`/`Base.string`/…. `ccall` is syntax: `Base.ccall` is an
  UndefVarError.
- **`Any` is never a foreign-call type**, in either position: as a return it
  dereferences an integer as a Julia object, and as an argument it passes the box
  (`jl_value_t*`) instead of the value. `_assert_no_any_ccall_return` and
  `_assert_no_any_ccall_argument` refuse both. **There is no exemption**
  (2026-12-06): a variadic `@ccall` argument was one, as the recipe's own
  `[wrap.varargs]` line, and the Hub's lua listed `["Any"]` for
  `lua_pushfstring`'s `%p`, which printed the box's address and never the
  pointer. `_validate_vararg_type` refuses `Any` by name and says
  `"Ptr{Cvoid}"`; a hard refusal, not a deprecation (a recipe with the line
  does not wrap until it is changed). `::Any` in a Julia signature is normal.
  (`test_wrapper_type_bindings.jl`, `test_varargs_any_refused.jl`.)
  On the Tier 2 path GeneratorCpp resolves an `Any` return through the
  cv-stripped C spelling (`FunctionGen._strip_top_cv`; DWARF spells
  `key_value_pair::key()`'s return `const basic_string_view<char>`), and a
  return still `Any` after that is emitted as an ABI trap stub
  (`_unresolved_return_trap_msg`), never as `invoke(…, Any, …)`, which the JIT
  refuses only at the call. A parameter the metadata spells `Ref{Any}` or
  `Ptr{Any}` (a reference to `long double` or `__int128`) is `Ptr{Cvoid}`: the
  address of a caller's buffer, since `Ref{Any}(x)` points at a box slot.
  (`test_cpp_return_resolution.jl`.)
- **A Tier-3 by-value record is classified per target, from its fields' type
  alignment, never a member's size** (C1: `{ char; short[3]; }` got an sret
  the callee never reads).
  - `_c_return_in_memory`, `_c_explicit_sret`, `_c_blob_param_misclassified` and
    `_c_register_class_misstated` are the answers, and `_c_has_unaligned_field`
    is the walk. `_c_record_abi()` is the only place GeneratorC reads the target.
  - Register-class traps (a float-bearing blob, a mixed float/integer region) are
    SysV's only: Win64 crosses a record by size alone on both sides. And they
    fire only where the record's eightbyte classes, read off its DWARF facts
    (`sysv_record_abi`, the Tier 2 classifier, through `_rec_sysv_classes`),
    include an SSE eightbyte or padding C passes nowhere: a float member alone
    makes nothing SSE, since INTEGER wins the merge of an eightbyte's members,
    so a union of an integer and a double (mpack's `mpack_tag_t`) or a float
    beside a bitfield (`BF12`) is INTEGER, INTEGER and the blob travels as C
    does (2026-11-10, the last 31 Hub C misses). A record whose facts cannot
    be read keeps the refusal.
  - **Win64 passes a record over 8 bytes by reference to a copy aligned as the
    record is, and Julia's copy is aligned as the stand-in.** So
    `_c_byval_param_shape` under `:win64` carries a record aligned above 8
    whose size is a multiple of 16 in `_RB_ByVal16{N}`, refuses one whose size
    is not, and asks no `exact` (a copy aligned more than the callee reads is
    harmless). 16 is all Julia can give: an AVX callee's `vmovaps ymm` is not
    covered. A bare SIMD vector is passed the same way there: 8 bytes or less
    is refused (ccall would put the tuple in a register; it faulted), 16 and up
    is carried when the tuple has the vector's size. (`test_simd_vectors.jl`,
    `test_c_sret_classification.jl`, devtests `test_simd_vectors_live.jl`,
    `test_c_sret_abi.jl`.)
  - Whether a record is packed at all is `_record_natural_layout`, the one answer
    for `is_c_lto_safe` and `_is_struct_unsafe`.
  - GeneratorCpp sends to Tier 2 a function that crosses by value a ≤16-byte
    byte blob, or a record whose fields put bytes over a `float` or `double`,
    because bytes classify INTEGER (`_crosses_small_blob`).
  - BRANCH 0 runs only when no refusal fired.
  - **Both emission paths take one verdict.** `_c_byvalue_verdict` (the
    register-window refusals, the stack slots and their carriers, `long
    double`, BRANCH 0's return shape) is computed once per function and
    consumed by the plain path and by the `[wrap.varargs]` branch, which
    hands `generate_vararg_wrappers` its `trap`, `sret` and per-parameter
    `byval_carrier`. A guard added to one path and not the other is W5 again.
  - **Padding the emitter writes as bytes is a field to Julia and nothing to
    C** (2026-11-28, `_c_padding_misstated`, `explicit_pads`,
    `pad_offenders`). A struct of fields keeps its members at their DWARF
    offsets with `_pad_N::NTuple{k, UInt8}` between them and `_pad_tail`
    after. `ccall` classes an eightbyte from every field in it, and bytes
    are INTEGER, which wins the merge; C classes it from the members alone.
    So `struct { float a; double b; }` by value went with its float in RDI
    where C reads XMM0, and a record whose last eight bytes no member is in
    (`int : 7` at the end) was passed in one register too many: wrong
    values, no error, on registered 4.6.0. The verdict compares the byte
    ranges the emitter padded (a member's own included) with the record's
    classes from its facts (`_rec_sysv_classes`: one per eightbyte a member
    covers) and refuses the crossing where a padded eightbyte is not INTEGER
    to C; in a return, a padding-only eightbyte is let through (C leaves the
    register unset, and nobody reads the padding). SysV at 16 bytes or less
    only: Win64 passes by size, AAPCS64 by size unless every member is one
    floating type, which has no padding.
  - **Such a struct leaves its padding fields out where Julia's alignment
    makes the gaps** (2026-11-29, `_c_padding_fields_dropped`,
    `_c_natural_layout`). `fd` above is `a::Cfloat; b::Cdouble`, and the
    call is made and right. It takes a struct whose own padding the rule
    above calls misstated, whose layout `_resolve_exact_layout` proved, and
    whose fields' Julia layouts give every member offset, the size and the
    record's alignment (`_c_record_align`) with no padding field. Every
    other struct keeps its fields byte for byte, and a gap Julia's alignment
    does not make (the twelve-byte record, an over-aligned one) keeps its
    bytes and the refusal. A record holding one is then right too: a
    member's own padding reaches `explicit_pads` only while its type keeps
    it. **The field list is decided by SysV's rule on every host**
    (`_sysv_classes_any_host`, never `abi`): consumer code names fields and
    calls the positional constructor, so the same metadata gives the same
    struct wherever it is wrapped. No Hub C struct is affected (none has
    misstated padding). GeneratorCpp still writes the padding fields.
  - **A named union is in the tables the verdict asks** (2026-11-28,
    `blob_struct_sizes`, `blob_float_risk`; not `blob_struct_names`, whose
    accessors are a blob's). It is bytes to Julia like a blob, and was
    passed by value with no check: one with a `float` in an eightbyte of its
    own, or with an unaligned member under `#pragma pack`, was sent in
    general registers. A union an integer member decides
    (`union { int i; float f; }`) is called as before.

  Tests: `test_c_sret_classification.jl`, `test_c_sret_abi.jl`,
  `test_record_natural_layout.jl`, `test_varargs_emission.jl`,
  `test_padding_class.jl`, devtests `test_padding_class_live.jl`.
- **A hidden return buffer has the record's alignment.** Julia's own sret
  buffer is aligned to the stand-in (a byte blob: 1), and the callee may store
  with `movaps`. `_c_record_align` is the record's (the parser records
  `DW_AT_alignment` on records and members as `alignment`, a vector member's as
  its size), and BRANCH 0 passes a buffer it aligned itself wherever that
  exceeds the stand-in's and 8 (`_c_sret_buffer_align`). The metadata needs a
  rebuild to carry it. The same `_c_record_align` above 8 routes C++ to Tier 2
  (`_is_struct_unsafe`), never the record's own `alignment` alone: a member's
  `alignas` puts DW_AT_alignment on the member only, the record holding it, and
  any record holding that, name none and have natural layouts, and a ccall read
  such a by-value record from the wrong stack slot (2026-11-10). A member with
  no byte offset and no bits (a C++ static) counts for nothing there.
  (`test_record_natural_layout.jl`, devtests `test_cpp_record_routing.jl`.)
- **A by-value MEMORY record's stack slot is placed by the compiler's `byval`
  alignment, never by DWARF.** Julia's `ccall` writes no alignment on its
  `byval`, so the backend uses the stand-in's (8), and a record C aligns to 16
  lands one slot early behind any stack-resident argument (W2: a plausible
  wrong value). The build reads each definition's `byval(...) align N` off
  the linked IR (`Compiler._byval_definitions`, beside `nounwind`) into
  `byval_params`; GeneratorC matches them to the parameters its classifier
  calls MEMORY (`_c_byval_facts`: counts and names must agree, else no fact)
  and `_c_byval_param_shape` decides. An exact 16 on a record over 16 bytes
  and a multiple of 16 crosses inside `_RB_ByVal16{N}` (chunks of `<2 x
  double>`, whose LLVM type is 16-aligned); anything else above 8 is an ABI
  Safety Trap, including an alignment DWARF alone asserts (metadata without
  the key: the trap says to rebuild) and 32 and above (Julia's allocas and
  heap are 16-aligned at most, and a `<4 x double>` carrier faults in the
  byval copy). Where the IR says 8 and DWARF says 16, the IR is right: a
  `packed` record with naturally placed members has the unpacked record's
  DIEs. `_c_record_align` over-estimating is harmless for a return buffer and
  wrong for a slot, so it never chooses a carrier. Win64 marks no `byval`.
- **A record C aligns to 16 bytes or more is placed by `AlignedRecords`
  where Julia's placement falls short** (2026-12-10; the Hub's xxhash, where
  a caller's struct holding `XXH3_state_s` put it 8 past a multiple of 16 and
  the library's `movdqa` faulted). No storage Julia makes is aligned past 16
  (a type can claim 64 through `VecElement`s; its heap objects and stack
  slots still start at 16), and every `Ref`, array and stack slot it makes is
  at 16; a field of a struct is placed at the struct's Julia alignment. The
  record keeps its struct, and the wrapper writes one
  `RepliBuild.AlignedRecords.@over_aligned T A` line per such record after
  the structs (`_over_aligned_chunk`, both generators): every address of a
  `T` a `ccall` takes as `Ptr{T}` or `Ref{T}` is checked (`Checked`,
  `checked`), so one that is not a multiple of `A` is an `ArgumentError`
  before the library runs; a Tier 2 call checks the same in
  `JITManager.pointer_arg`. Above 16, `Ref(x)`, `Ref{T}()` and `Ref{T}(x)`
  are also an `AlignedRef` at `A`.
  - **Which records is `_record_storage_align`, never `_c_record_align`**:
    alignments DWARF states (the record, a member, a held record at any
    depth, a base class) and what a scalar member measures (`long double`,
    `__int128`), nothing for a member it cannot measure. `_c_record_align`'s
    stand-in for one (the largest power of two dividing the size) would call
    a 576-byte record 64-aligned and refuse the library's own pointers to it.
  - **At exactly 16 only a struct whose Julia struct is aligned less is
    declared** (two `double`s: 8; a byte blob: 1; Jolt's `Vec3`, box2d3's
    `b2Vec2W`), with the checks alone: its `Ref` stays Base's, which Julia
    places at 16 (measured: heap objects, `alloca … align 16`, arrays).
    One Julia aligns to 16 itself (an `Int128` field, at any depth:
    `_julia_aligned_16`, read off the field lines) and a `mutable struct`
    (a heap object of its own) are not. Declaring is always safe: a check
    refuses only an address that is not aligned. Asking Julia for 16
    instead takes a field type it aligns so, which changes what users read
    and construct: a zero-size field raises no struct's alignment.
  - The methods are written per argument family (`Ptr`, `Ref`, `Array`,
    `GenericMemory`, a value): Base has `cconvert(::Type{Ptr{T}}, x::C{T})`
    for several containers, and one for any `x` is ambiguous with each. A
    view of an array of `T` converts as Base converts it, through its
    parent, whose address is what is checked, for the view's bytes too:
    above 16, `write(io, view(v, 2:3))` can be refused.
  - **Only a position that takes the record is checked** (2026-12-23). Base's
    own code asks for the same conversions: `reinterpret(UInt8, v)` converts
    `v` at `Ptr{T}` and then asks for a `Ptr{UInt8}`, and `write`, `read!`
    and `unsafe_copyto!` go through `pointer(v)`. So `Checked` converts to a
    pointer of another element type unchecked, and `pointer` of an array or
    a `Memory` of `T` is unchecked; the `Ptr{T}` it gives is checked at the
    call that takes it.
  - A `mutable struct` record keeps Base's `RefValue` (a function that fills
    `Ref(u)` fills `u`); its address is still checked.
  - Code that takes the address of a `Ref` reads it with `unsafe_convert`,
    never `pointer_from_objref` (`JITManager.slot_address` is defined for
    `Base.Ref`): `Ref{T}()` is not a `RefValue` for such a `T`. `AlignedRef`
    is immutable over a mutable box so that `pointer_from_objref` raises on it
    instead of reading the box as the value (the routing probe's `bytes`
    helper did, and read garbage, before it was immutable).
  - `AlignedRef` keeps the value's offset in its buffer, never its address:
    a precompiled `const R = Ref(x)` comes back elsewhere, and the first use
    moves the value to the aligned place there.

  Reaches a package on a re-wrap. Below 16 nothing is declared: no
  instruction a compiler emits for an ordinary access faults on an address
  misaligned for one (atomics aside). (`test_over_aligned_records.jl`,
  devtests `test_over_aligned_records_live.jl` on `test/over_aligned_test`,
  whose last case is the `movaps` fault without the fix, at 64 and at 16.)
- **A signature spells a record or enum the way it is declared**, which is
  `_sanitize_c_type_name` of its C name. GeneratorC re-spells every return and
  parameter type through `_as_declared`, a table of the names the sanitizer
  changes. A raw keyword (`baremodule`) in a ccall type position fails the parse
  (abi_fuzz I1). (`test_c_sret_classification.jl`.)
  **The declaration follows the same rule, for an enum too** (2026-11-28).
  GeneratorC declared an enum under the library's spelling while every use
  spelled the sanitizer's: an enum named `quote` or `__` did not parse or
  load, and one whose name the sanitizer only shortens
  (`ma_dr_wav__metadata_parser_stage`) left its uses naming an empty stand-in
  struct. So four enum types of the Hub changed name on a re-wrap (curl's
  `_socket_type`, miniaudio's and raylib's `…_metadata_parser_stage`, sundials'
  `SUNErrCode`); their enumerators did not. A bitfield record's getters spell
  a member's type through the same table (`_as_declared` in GeneratorC, the
  key's sanitized name in GeneratorCpp), and a new emitter that writes a
  member's or a parameter's type does too. (`test_identifier_names.jl`.)
  **The old spelling stays bound** (2026-11-29, `_legacy_enum_type_aliases`):
  where GeneratorC declares an enum under another name than the library's
  spelling, `const <spelling> = <declared>` follows the enum section and is
  exported (`const SUNErrCode_ = SUNErrCode`), because 4.6.0 declared and
  exported the type there and `docs/src/support.md` promises that a wrapper
  name which changes keeps its old name working. Only for a spelling that is
  a plain identifier Julia binds, that a module which has bound nothing does
  not know, and that nothing else in the module binds (`__init__`); an enum
  the name screen moved reaches the generator under its new key and has
  none, since that name never loaded. **A change that renames what a C
  wrapper declares keeps the old name as an alias, or says in its pull
  request why the old name never worked.** (`test_enum_legacy_names.jl`.)
- Only **ccall type positions** resolve eagerly, so an undeclared type there kills
  the module; `_assert_wrapper_loadable` checks exactly those, and refuses a C
  array spelling (`float[4]`, a vector's DWARF name) there like an undefined
  type. Unknown leaves degrade
  to `Ptr{Cvoid}` via `_resolve_forward_ptr`, gated on types **actually emitted**.
- A type constructor (`Ptr`) is not a type name. Names bound in Base/Core must never
  be rejected by a screen (`_assert_no_bound_name_rejected`).
- **Cstring policy has one derivation**, `_cstring_wrapper_pair`. Each tier supplies
  only the call body. `char*` returns become `Union{String,Nothing}` plus a `_ptr`
  sibling on every tier. (`test_cstring_policy.jl`.)
- **Only a pointer to plain `char` is a C string** (2026-11-18), in a
  parameter and in a return; `_points_to_plain_char` decides, for every tier
  (Tier 2's `_pointer_arg_type` asks it too). Every `ccall` path (GeneratorC,
  GeneratorCpp's `ccall` path, the `[wrap.varargs]` fixed parameters) binds
  such an argument through `JITManager.cstring_arg` (`_cstring_param_arg`) and
  KEEPS the byte-pointer `ccall` type: a string then has `Cstring` semantics
  (a `SubString` is copied and NUL-terminated, where it was read to its
  parent's end; an embedded NUL is an `ArgumentError`, where it truncated),
  while a `Ptr`, a `Ref` and a byte buffer still pass, which a `Cstring`
  ccall type would refuse. The conversion is bound to a name (`<p>_c`), which
  the llvmcall path derives its own temporaries from. A `signed char*` return
  is `Ptr{Int8}` with no `_ptr` sibling: the build maps it so, and
  `_signed_char_returns!` corrects older metadata at wrap from the return's
  `c_type`, rewriting only a spelling that names `signed char`. A typedef of
  `char*` the metadata records under its own name keeps what it had.
  (`test_cstring_params.jl`, devtests `test_cstring_params_live.jl`.)
- **A `Cstring` is a pointer at a `void*`, on both call paths** (2026-12-31,
  `JITManager.void_pointer_arg` through `_cstring_param_arg`, and `pointer_arg`):
  it is what a `<name>_ptr` function returns, and C gives it back so
  (`leveldb_free`). An object's, an `int*`'s or a function's position refuses one.
  (`test_cstring_params.jl`, `test_tier2_pointer_args.jl`, devtests
  `test_cstring_void_live.jl`.)
- **A wrapper for a `const char*` holds no GC root when it is given a
  `String`** (2026-11-21, `JITManager.cstring_arg(::String)`). Some C functions
  never return to their caller: `luaL_error`, `png_error` and libjpeg's
  `error_exit` leave by `longjmp`, and a Julia callback calls them to raise
  the library's error. The Julia frames between the jump and its landing are
  abandoned with their GC frames still linked, so a wrapper that rooted
  anything across the call leaves the task's GC stack pointing into dead
  stack memory, and the next collection reads it: the Hub's lua died in the
  collector on every run of its deep test (found by the 4.6.0 release sweep;
  #130's conversion had inlined Base's `Cstring` check, whose `throw` builds a
  message, and that gave the whole wrapper a frame). So the `String` method
  inlines to one `memchr` and the argument itself, with the refusal
  (`_refuse_embedded_nul`) out of line. **Anything a generator adds to a
  ccall wrapper's argument path must compile to no GC frame for the
  argument types a C caller's idiom uses** (a `String`, a `Ptr`, an integer):
  read `code_llvm` for `gcframe`, as the test does. A `SubString` is copied
  and its copy rooted, and Base roots a `Vector`'s memory across any `ccall`,
  so neither is safe at a function that longjmps. (`test_cstring_arg_roots.jl`,
  devtests `test_longjmp_wrappers_live.jl`.)
- **A text argument is held until a returned `char*` is a Julia `String`, and
  that costs no GC frame** (2026-12-24, `_text_arguments`, on the plain
  `ccall` path of both generators and on the varargs path). `strchr`,
  `strstr`, `strcpy` return a pointer into an argument, and `unsafe_string`
  allocates before it copies: read after the call, the argument (the copy
  `cstring_arg` made of a `SubString`, or a `String` the caller has no more
  use for) was freed under it, a segfault with a large string (5.0.0). The
  body is `GC.@preserve <args> begin ptr = ccall(…); … unsafe_string(ptr) end`,
  through `_within_call`, as a thunk's is.
  - **This and the rule above pull against each other, and the next change
    keeps both.** `GC.@preserve` satisfies both because it holds exactly what
    the `ccall` roots already: the same values, a little longer. A wrapper's
    own argument is its caller's to root, and an inlined wrapper adds no slot
    its caller did not have. Hold nothing the call itself does not take, and
    make no object to hold it in (a `Ref`, a tuple, a closure).
  - What is held is every argument passed at a byte pointer
    (`_is_byte_pointer`: a typedef of `char` and `unsigned char*` take a string
    too), a `char*` buffer included, and a variadic tail's string, which
    is converted to a named copy first (`va_1_c`).
  - A function with no such argument keeps its text, and `<name>_ptr` returns
    the address and holds nothing.

  Reaches a package on a re-wrap. (`test_cstring_arg_roots.jl`, devtests
  `test_cstring_return_live.jl`, `test_longjmp_wrappers_live.jl`'s
  `returns_text`.)
- **A `String` holding a NUL is refused at every `const char*`, one that
  travels with a length included** (John, 2026-11-21: "Keep refusing").
  `mpack_write_str(w, "a\0b", 3)` and `lua_pushlstring(L, "a\0b\0c", 5)`
  passed all their bytes before #130 and are an `ArgumentError` since: DWARF
  cannot tell `(const char*, length)` from a C string. `codeunits(s)` or a
  byte vector passes, the error says so, and a Hub test that sends bytes with
  a NUL spells them that way. Do not relax the refusal for a parameter that
  looks like it has a length beside it.
- **A Julia string is refused at a `char*` that is not `const`** (John,
  2026-11-23: "refuse a string but it needs to remain functional"). The
  function may write through it, and a `String` is immutable and shared (a
  literal is one object for every run of its line: `upcase("abc")` left the
  method's literal `"ABC"`). `_points_to_writable_char` decides from the
  spelling before the last `*` (`_strip_top_cv` drops a leading `const`);
  every `ccall` path binds such an argument through
  `JITManager.char_buffer_arg` (`_cstring_param_arg`) and Tier 2 tells
  `pointer_arg` `JITManager.CharBuffer`. A `String`, `SubString`, `Symbol`
  and `codeunits` of a string are an `ArgumentError` saying to pass a byte
  buffer; everything else passes exactly as `cstring_arg` passes it, so the
  function stays callable. The refusal is out of line, like
  `_refuse_embedded_nul`, so no `Ptr`, buffer or integer argument gets a GC
  frame (`test_cstring_arg_roots.jl`). `char* const` is a buffer;
  `char *const` is no C string to `_points_to_plain_char` at all
  (`_strip_top_cv` reads the one spelling and not the other) and stays as it
  was. (`test_cstring_params.jl`, `test_tier2_pointer_args.jl`, devtests
  `test_cstring_params_live.jl`.)
- **A record held as bytes gives its members as a struct of fields does**
  (2026-12-31, `Utils/BlobAccessors.jl`, both generators; the Hub's capstone and
  tree-sitter).
  - **An array of an enum has a layout** (`_field_layout`, `_dwarf_member_align`):
    a question asked of an array's element knows every kind of element the bare
    member's knows, or one member turns its record and every record around it
    into bytes. A C record that stopped being bytes this way keeps what it had
    as them (`_holds_enum_array`: `setproperty`, `_data`, a constructor from its
    bytes); one that changes kind for another reason has to as well.
  - An array is one load of the whole tuple (`_blob_array_branches`), an element
    that is a `mutable struct` of its bytes built from them. A nested byte blob is
    loaded whole too: through `ntuple` a 1768-byte one took 50 us.
  - **A pointer is typed after every struct is written** (`_blob_pointer_mark`,
    `_type_blob_pointers!`), by `_typed_return_names`: never a mutable record,
    the rule for returns. Text is `Ptr{UInt8}`, never `Cstring`, which compares
    unequal to `C_NULL`.
  - **A member answers to its C name and to its field's name**, however its
    record is held (`_member_respellings`): in `getproperty`, `setproperty`, C's
    `with` and the layout table.

  Reaches a package on a re-wrap. (`test_blob_accessors.jl`, devtests
  `test_blob_accessors_live.jl` on `test/blob_accessors_test`.)
- **So does a union, and an anonymous member's names are the record's around
  it** (2026-12-31, `Utils/BlobAccessors.jl`, both generators; tree-sitter,
  capstone, glm).
  - A union's accessors have one emitter (`_union_accessors`, over
    `_blob_store_expr` and `_blob_array_branches`); each generator only says
    what a member that is no array is read as (its `_leaf`). One that is a
    `mutable struct` of its bytes is built from them, never `unsafe_load`ed.
  - A kind of member that newly gets an accessor goes into
    `added_union_accessors`: it gives way to a library function of its name and
    number of arguments, whose calls `u::T` would take.
  - What names an anonymous member exposes, and where, is `_exposed_members`
    alone: reads, `setproperty`, C's `with`, `member_offset`, `propertynames`.
    In C++ the text that reaches one is a `reach` (`UtilsCpp.jl`). A union's
    field `data` stays its bytes.
  - Not answered: a bitfield, here as elsewhere, and a named union's own
    anonymous member's names (`get_U__anon1(u).x`).

  Reaches a package on a re-wrap. (`test_union_members.jl`, devtests
  `test_union_members_live.jl` on `test/union_members_test`.)
- Blob structs get `setproperty`/`setproperties` built in the same loop as the getters.
  `with()` forwards to them. C++ field structs get `setproperty` too
  (`_field_setter_chunk`), so a record keeps its setters when it stops being a blob.
  **A C wrapper that has `setproperties` has it for every record `with` works on**
  (2026-12-31, `_member_setter_chunk`; capstone): a new way C emits a record pushes
  one onto `member_setters`. It refuses an unknown name with `with`'s own
  `ArgumentError`, since `with` asks the setter about a name that is no field. A
  library with no record that needs a setter keeps `with` alone: no new name in
  its module. `propertynames` lists a member's C spelling beside its field's
  (`_listed_names`). (`test_record_setters.jl`, devtests
  `test_record_setters_live.jl` on `test/record_setters_test`.)
- **A bitfield record's other members are read and written like any record's**
  (2026-12-30). C: the record goes through the byte blob's accessor loop, so
  a member kind added there reaches it, and its `get_<m>`/`set_<m>` call those
  properties (`_bits_member_accessors`). C++: `set_<m>!` changes the mutable
  record (`_bits_member_store_chunk`), none for a member marked `nontrivial`.
  A library function of the same signature keeps the name
  (`_drop_shadowed_member_accessors!`). A `bool` bitfield stores `v != 0`, as
  C converts it (`_bitfield_store_prelude`, both generators); an unsigned one
  keeps the low bits. (`test_bitfield_members.jl`, devtests
  `test_bitfield_members_live.jl`.)
- **Function names come from `_julia_function_name` only.** That covers both
  generators, both varargs paths, and GeneratorCpp's proxy and deleter
  references. It is total: a catch-all after the curated list, an empty name
  falls back to the mangled symbol, and a reserved word gets a `_` suffix.
  Never inline a replace-list again. The curated part is frozen, because
  consumers call those names. **`[wrap.rename]` is applied inside it**
  (`_RENAMES`, set by `with_renames` around the generator run in
  `wrap_library`), keyed by mangled symbol or derived name as anchored globs,
  so the overload prediction, both varargs paths and the proxy and deleter
  references see the chosen name; a reference to a function must pass its
  mangled symbol to the derivation (the proxy's short name is the one call
  with `rename = false`). `_check_renames` then refuses an unmatched key and
  a chosen name another function derives or the wrapper binds otherwise. The
  old name is bound nowhere. (`test_function_name_derivation.jl`.)
- **`[wrap.rename_types]` is one table both type sanitizers answer from**
  (2026-12-31, `Wrapper/Utils/TypeRenames.jl`, `_TypeNamePlan.renames`). Resolved
  once per wrap against the metadata, before the name screen; each mistake is in
  one error.
  - **An emitter that names a type asks the sanitizer, or `_chosen_spelling` where
    it reads a metadata spelling as Julia's** (a `Ptr{X}` field, the struct order).
    One that uses the raw name is right until the type is renamed, and then a field
    is `Ptr{Cvoid}` or a struct comes out as bytes. To find them: wrap a library
    with every type renamed and compare with the plain wrapper, names replaced.
  - A member function's prefix, and its constructor's and destructor's own name,
    come from `_renamed_member` inside the function name plan; a static member's
    accessor asks `_renamed_type`. Names made of type arguments go through
    `_with_renamed_types`.
  - **The older names are bound nowhere**: an alias section for an earlier name
    skips `_is_chosen_type`. A new one does too. A library's typedef name stays.
  - A type named as the metadata spells one of C's (`struct Bool`) is renamed in the
    metadata by the name screen, which moves it there anyway. The screen never moves a chosen name:
    it refuses the wrap.
  (`test_type_renames.jl`, devtests `test_type_renames_live.jl`.)
- **Two C++ names never share a Julia name because the curated pass dropped
  underscores** (2026-12-12, `_function_name_plan`). The pass collapses `__`
  and strips a trailing `_`, so spdlog's `logger::flush()` and its helper
  `flush_()` were one name and the dedup kept the helper. Each generator
  entry point runs inside `with_function_names`: functions are grouped by
  curated name, and where keeping each C++ spelling's own underscores
  (`_kept_spelling`, class and member spelled apart) tells a group apart, the
  one it spells exactly keeps the name and the others take the kept spelling
  (`logger_flush_`, `os__thread_id`). A function with no such sibling is
  named byte for byte as before. A `[wrap.rename]` key on the old shared
  name still matches both. **What still comes out as one name and one
  signature from two C++ names is the one whose own spelling the name is**
  (`_refuse_shared_names!`, the same principle measured on the whole
  qualified name): the fewest runs of punctuation (`_punctuation_runs`)
  keeps it, the global `ns_f` beside `ns::f`, the member `get_bool` beside
  `get<bool>` (simdjson's accessors); the others are left out and named in a
  `wrap:` line. A tie (`a::b_c`, `a_b::c`; `end`, `end_`) is bound by
  neither. Names only, never order; not a name `[wrap.rename]` chose; a
  forwarder (below) is never a keeper. **The old shared name keeps working
  where it was unambiguous** (`_underscore_legacy_aliases`, run just before the dedup):
  each renamed function gets a forwarder per Julia function its chunk defines
  (`inflateInit(strm, v, n) = inflateInit_(strm, v, n)`, `f_ptr` for
  `f__ptr`), left out where anything else defines that signature (the
  keeper's `flush()`), and where two functions' forwarders would share one
  (both left out, a `wrap:` line); not for `_rb_` names or a renamed one.
  `_dispatch_facts`' `forwards` gives the old name its target's tier and
  kernel. A new caller of the derivation passes the symbol, or the proxy's
  `keep_underscores`, or it names the function the old way.
  (`test_underscore_names.jl`, devtests `test_underscore_names_live.jl`.)
- **Two types, or two enumerators, never share a Julia name because a
  sanitizer dropped underscores** (2026-12-31, `_type_name_plan`,
  `Wrapper/Utils/TypeNames.jl`; the function rule's twin). `struct pt_s` and
  `struct pt__s` were one Julia type with the larger one's fields, and nothing
  was bound twice for a guard to see: the generators keep one definition per
  Julia name before they emit (`best_dwarf_key`).
  - The name spelled so keeps it, its siblings keep their own spelling, a tie
    is bound by neither and reported (`_report_type_names`). A name with no
    sibling does not move.
  - Both sanitizers read the plan (`_TYPE_NAMES`), so whatever spells a type
    outside a generation runs inside `with_type_names`: the name screen and
    the type manifest do. An enumerator is spelled through
    `_sanitize_enumerator`, never a type sanitizer. Never collapse `_+` again
    on a sanitizer's answer.
  - The names a wrapper bound while two shared one stay bound: an enumerator's
    prefixed name (`_underscore_enumerator_aliases`), a class constant's, and
    the `c_X`, `c_c_X` the name screen gave a set with an enum in it
    (`_underscore_type_aliases`).

  Reaches a package on a re-wrap. (`test_type_underscores.jl`, devtests
  `test_type_underscores_live.jl` on `test/type_underscore_test`.)
- **A record or enum also answers to the library's typedef names of it**
  (2026-12-31, `_typedef_aliases`, both generators; libuv's `uv_loop_t`). The
  alias gives way to every other name of the final text, enumerators and older
  names included, so it is decided last; never move it ahead of the enum section.
  Which names is the build's `type_typedefs` (`Compiler._type_typedefs`: every
  target, typedefs of a file or a namespace alone), never `typedef_table`, which
  keeps one of several targets by content. A name with two targets, or of a
  `conflict` type, is bound to none and said in a `wrap:` line. Needs a rebuild.
  A typedef of a number or a pointer (`uv_thread_t`) is bound by the same
  function to the type the generator's own `_ccall_param_type` gives a parameter
  of it (`_typedef_value_type`), never to one of a second table; not a function
  pointer, an array or `void`, nor a standard name the library declares again
  (`uint32_t`).
  (`test_typedef_names.jl`, `test_typedef_values.jl`, devtests
  `test_typedef_names_live.jl` on `test/typedef_name_test`,
  `test_typedef_values_live.jl` on `test/typedef_value_test`.)
- **An operator's name is a function of the operator alone** (2026-11-18).
  Which operator a function is comes from its symbol (`_operator_spelling`,
  demangled in-process), never from `Class_name` text: `Cls_foo_operator` is
  `Cls::foo_operator` or `Cls_foo::operator()`. An operator whose curated
  spelling was shared or made from its parameters takes its word from
  `_OPERATOR_WORDS` (`operatorless`, `operatorlessless`, `operatorcall`,
  `operatorindex`, `operatorminusgreater`, `operator_new_array`, …); every
  other keeps its curated name, `<=>` (`operator_assign`) and `~`
  (`operatordestroy`) included. `()`, `[]` and `,` stay bound under the old
  shared `Class_operator` as well, as copies placed before the dedup
  (`_operator_legacy_aliases`), and a `[wrap.rename]` key on the old name
  still matches; the factory proxy's bare `operator` is not kept. **Any scan
  of demangled text that tracks `<>` depth steps over an operator's token**
  (`Compiler._operator_token_at`): the `<` of `operator<` read as a template
  bracket is what left the parameter list in the name, and an operator
  template's return type in its class. Names reach a package on a re-wrap,
  an operator template's class on a rebuild.
  (`test_function_name_derivation.jl` "operators", `test_local_entity_names.jl`.)
- **A pure virtual member function has a row and no symbol** (2026-11-18,
  `Compiler._is_vtable_only`). The build writes a `vtable_only` function row
  for every public pure virtual a library record declares and no symbol
  defines (`_vtable_only_plan`: linkage name, DWARF signature and
  `vtable_slot` from the declaration DIE's `DW_AT_vtable_elem_location`, in
  front of the symbols' rows so a defined function still wins the dedup;
  the metadata's `vtable_methods` names what was passed over: a destructor,
  a private or protected member, a variadic one, a class with internal
  linkage). Its `mangled` names no symbol, so **every reader that takes a
  row's name for a symbol asks the predicate first**: `verify_wrap_surface`
  (R2 skips the row, and R1 does not count it as a surface),
  `JITManager._module_callees`, `VisibilityProbe`. Its thunk is one
  `jlcs.vcall` with no callee declared, JIT or AOT; GeneratorCpp never sends
  it to `ccall` or the varargs interception. Where the op cannot carry the
  signature (a record by value), both sides take
  `JLCSIRGenerator.vtable_only_refusal`'s verdict, which runs the thunk
  generator on the one row, and the wrapper is a refusal. Only PURE virtuals
  get a row: a non-pure virtual with no exported symbol may be hidden on
  purpose. **The constructor of a class with a pure virtual left is a
  refusal** (`record_abi[class]["pure_virtuals"]`, `_mark_abstract_records!`,
  `_abstract_constructor_refusals!`): the base-object constructor on storage
  of its own leaves an object whose pure slots hold `__cxa_pure_virtual`, and
  a library method that calls one ends the process. Abstractness is claimed
  only where the DWARF settles it (not behind a virtual base, which the VTT
  rule refuses already, nor for a declared-only base or a bare name two
  scopes define). An inherited pure virtual is overridden by any member of
  its name, parameter types and qualifiers, whether or not its DIE says
  `virtual` (2026-12-12): clang at -O2 can leave `DW_AT_virtuality` off an
  override's declaration (concurrencpp's `final` `manual_executor`, members
  defined through a using-declaration), and a member of another signature
  only hides. Needs a rebuild. (`test_pure_virtual_methods.jl`, devtests
  `test_pure_virtual_live.jl`, `test_virtual_classes_live.jl`,
  `test_override_virtuality_live.jl`.)
- **A C enum is open: any value of its underlying type is a value of the enum**
  (2026-11-08). Never emit `@enum`, which refuses undeclared values: libvterm's
  `VTERM_KEY_FUNCTION(n)` is `VTERM_KEY_FUNCTION_0 + n`, and `VTermKey(257)` was an
  ArgumentError. `_open_enum_chunk` emits `primitive type E <:
  RepliBuild.OpenEnums.OpenEnum{T} <width> end`, the `enumerators` table, and one
  `const` per enumerator; `OpenEnum <: Base.Enum`, so integer conversion, `ccall`
  passing and `Cuint(e)` in a Tier 2 body are Base's. A declared value prints as
  an `@enum` member did (`namemap`, defined only while Base has it), an
  undeclared one as `E(v)`. A bitmask enum stays an integer alias
  (`_is_bitflag_enum`). Wrappers name `RepliBuild.OpenEnums`, so the header's
  `import RepliBuild` must precede the enum section. (`test_open_enums.jl`.)
- **The bitflag test is total over any enumerator value** (2026-11-16):
  `_is_bitflag_enum` works in `Int128`, because a 64-bit unsigned enum holds
  values `Int64` cannot (Jolt's `EIterationStatus : uint64`,
  `0xffff000000000000`), and `Int64(v)` on one threw and ended the whole
  wrap. An enum screen answers `false` for what it cannot judge, never an
  exception: one enum is not worth the module. An enum with more values of
  several bits than of one is no mask (2026-12-12): abseil's `StatusCode`,
  0..16 and a reserved 20, passed every other test; over the Hub this flips
  only enumerations (POCO's `Facility`, oneDNN's `Opcode`, `ConditionModifier`).
  (`test_c_generator_policies.jl`, devtests `test_wide_enums_live.jl`.)
- **An enumerator's value is read through `_enumerator_value`** (2026-11-17,
  both generators). `Project.toml` allows two JSON majors and they read an
  integer above `typemax(Int64)` differently: 1.x gives a `BigInt`, 0.21 an
  `Int64` wrapped modulo 2^64, with no error. The metadata on disk was right
  and the wrapper bound `Status(-281474976710656)` on an `OpenEnum{UInt64}`,
  so the live test above was green or red by which JSON the gitignored
  Manifest had resolved. The repair is made where the width and signedness
  are known: a negative value of an 8-byte unsigned enum is the value plus
  2^64, and nothing else moves (a signed enum's negative enumerator is a
  value). `_read_json` itself stays lossy on 0.21 for such integers, so a new
  metadata integer that can exceed `Int64` needs the same kind of repair at
  its reader, or to be written as a string; and a test that reads metadata
  back must pass on both majors. (`test_enumerator_values.jl`.)
- Enums with identical member sets emit as `const Alias = Canonical`, not a second
  enum type. An all-underscore name sanitizes to `c__` in **both** sanitizers. C++
  `""` stays an empty-name sentinel; do not harden it.
- **An enumerator never rebinds another top-level name.** Julia 1.12+ lets
  `struct object` silently replace `kind::object` bound by an earlier `@enum`
  (Boost.JSON, 2026-11-01). Both generators hold the enum section back as
  `_PendingEnum`s and `_render_enum_chunks` renders it last, against
  `_toplevel_names` of the rest of the wrapper's text: an enumerator whose name
  is also a record, function, global, constant, enum type or another enum's
  enumerator is bound as `<enum>_<name>` (both enums move when two share a
  member), the rest keep their names byte for byte. One exception: an enum
  emitted only because a bare name was split by scope (`_split_new_enum_names`,
  the `fresh` keyword) gives way, so an enumerator it shares with exactly one
  enum that is not fresh stays that enum's, bare. ROOT's Core lost
  `kCanDelete` and six more of `ROOT::EObjBits` to the newly emitted
  `TObject::EStatusBits` until this (2026-12-10). `_enumerator_julia_name` is
  the one derivation, and the export list carries the names the enum's `const`s
  bind. Never push enum text into `enum_chunks` directly, and never bind a
  top-level name twice from any emitter: `_assert_no_duplicate_toplevel_names`
  refuses the wrapper (methods overload, one type takes constructors, nothing
  else coexists). (`test_enumerator_collisions.jl`.)
- **A class-nested type also answers to the name its functions carry**
  (2026-11-15, `_nested_type_aliases`, GeneratorCpp only). A record is keyed
  and emitted by its bare name (`ClosestRayResultCallback`) while its
  functions are `btCollisionWorld_ClosestRayResultCallback_…`; the wrapper
  adds `const <sanitize(scope::name)> = <name>` after the layout tables and
  keys `STRUCT_SIZES`/`STRUCT_OFFSETS` by both. Additive only: the bare
  name never changes, since consumers use it. An alias needs exactly one
  scope, no `conflict`, and a scope whose innermost component is a record of
  the metadata (a namespace alone gives none), and is dropped when the
  module binds the name already (a free function `World_Mark`). A type the
  build split by scope (`_scope_shared_names!`) is keyed by its scoped name
  and needs none. (`test_nested_type_aliases.jl`, devtests
  `test_nested_type_aliases_live.jl`.)
- **A bare name split by scope stays bound to what it named** (2026-12-10,
  `_shared_name_aliases`, GeneratorCpp only; John's terms, 2026-12-10: a name
  that worked keeps working, never a silent pick between two C++ things, the
  scoped name always, the bare one only where unambiguous). Up to 4.6.x the types that
  shared a bare name were one type under it. The entry the old rule kept
  carries `legacy_name` (also where the bare name stays an entry of its own,
  and then no alias is made), and the wrapper binds and exports `const <bare>
  = <scoped>` (`const Context = sn_Pad_Context`). `STRUCT_SIZES` is keyed by
  the old name as well. The old name is the sanitizer's reading of the bare
  name, as it was then (`c_Tuple`). An enumerator name the old wrapper bound
  stays bound by the enum that bound it: the enums the split newly emits give
  way in the collision rule (`_split_new_enum_names`, derived from
  `legacy_name`; the enumerator invariant above). A member of a kept enum that
  the rule still prefixes also answers to the old prefix
  (`_legacy_enumerator_aliases`: ROOT's `ELogLevel_kUnset` is
  `ROOT_ELogLevel_kUnset`, the bare `ELogLevel` being the global enum's now).
  In a graph the same holds for imports: an import that exists only because of
  a split (a split entry here, `split_here`, or one matched through the other
  spelling) gives way in the import section to the imports and own enums that
  are not (`_type_imports_chunk`'s `reserved`; RIO's `kSTLstring`), and
  `_apply_type_imports!` keeps this library's own `legacy_name` on the import.
  What no alias can keep, ROOT's `EEditMode` family in RIO, follows the bare
  name's meaning (the open problem). The header enum walk names
  an enum by its bare name, so `Generator.jl` drops a header enum whose bare
  name a split DWARF enum has: emitted, it was a third `Mode`. Taking the
  type aliases out is `_shared_name_aliases` and its call sites.
- **No Julia name holds the directory of the build** (2026-12-31). clang spells
  a type with no name by its file, `(lambda at /…/x.cpp:3:7)`, and the build
  calls a closure by the first typedef that names it, libstdc++'s included
  (`type<(lambda at …), …>`). A record so spelled that no exported function
  reaches gets no struct and is counted in a `wrap:` line
  (`_drop_unnamed_type_records!`); one that is reached keeps its struct under
  the file's own name (`_planned_name` in both sanitizers; where two files
  share a name, their path below the directory they share, `_place_files`). A
  new emitter or a build step that makes a name of a type's spelling goes
  through a sanitizer or `_without_directories` (`_without_build_directory`
  under the wrap's plan). (`test_closure_names.jl`,
  devtests `test_closure_names_live.jl`, which builds in two directories.)
  - **A variable whose own name holds such a type** (a static member of a class
    template over a closure, `callable_vtable<(lambda at …)>::s_vtable`) has an
    accessor only where C++ code can name the type: the symbol says the closure
    initialises a variable (`_names_local_type`), or a function a user can name
    spells or reaches it. The others, and two kept ones with one spelling, are
    left out and named in a `wrap:` line (`_drop_unnamed_type_globals!`).
  - **`wrap` warns about any top-level name that holds the project's, a
    dependency's or an include directory's path**, read off the final text
    (`_names_holding_directory`). A warning and no refusal: the function is
    right, and one name is not worth the module. (`test_closure_globals.jl`,
    devtests `test_closure_globals_live.jl`.)
- Emitted introspection (`DISPATCH_TIER`/`dispatch_tier`, `STRUCT_SIZES`/
  `STRUCT_OFFSETS`/`struct_size`/`member_offset`) is derived from the final chunks, is
  unexported, and uses each generator's own sanitizer. `_vptr$X` member names must be
  sanitized, because `$` in a const table breaks the load. **A member is keyed by
  the field the emitted struct has** (2026-12-06): `_layout_chunk` reads the
  fields off the final text (`_emitted_struct_fields`) and takes the
  generator's own field namer (`make_c_identifier`, `make_cpp_identifier`) as
  `field_name`. Keyed by the C spelling, cjson's `member_offset(:cJSON, :type_)`
  was refused for the field `fieldnames` shows. Where the two differ the C
  spelling stays a second key of the same offset (it worked up to 4.6.1) and
  `STRUCT_MEMBER_C_NAMES` says which, so the error lists the struct's own
  names; with no such member the text is what it was. A byte blob or union is
  read by `getproperty` at the C spelling and keeps it. **Every name a blob's
  accessors, setters or docstrings write goes through `_blob_member_name`**
  (2026-12-12): the C spelling where it is a plain symbol, else the field
  namer's (`_vptr$Base` is `_vptr_Base`; `s === :_vptr$Base` was a call of `$`,
  and every member of concurrencpp's polymorphic blobs was `UndefVarError: $`),
  and `_assert_wrapper_parses` refuses a `$` outside a string or a quote.
  (`test_member_offset_names.jl`, `test_blob_member_names.jl`, devtests
  `test_member_offset_names_live.jl`, `test_vptr_blob_live.jl`.)
- Build identity: wrappers carry `LIBRARY_SHA` (sha256 of the file — not a build ID,
  which an ELF link carries only when asked) and `BUILD_GENERATOR`, and warn on drift.
  **Links are reproducible**, so the same IR gives the same `LIBRARY_SHA`: every link
  of a shipped binary passes `_reproducible_link_flags` (on PE, lld and GNU ld write
  the clock into the header otherwise). A new link flag must keep the output a
  function of the inputs: no clock, no temporary path, no randomness
  (`test_reproducible_link.jl`).
- **Emitted text must not depend on Dict or Set order.** A Dict's iteration order
  is the hash order of its keys, which differs between Julia releases, and for
  metadata read back from JSON it also follows the file's key order. That holds for
  a Dict the generator builds itself as much as for metadata. Iterate sorted keys
  wherever order reaches the wrapper or picks a winner (export lists, STL
  factories, `Managed` blocks, header enums, globals; the struct topo sort breaks
  ties with `sort(ready)`), and a lookup with several matches takes the smallest key
  (`_fuzzy_struct_lookup`, `_fuzzy_dwarf_lookup`). Otherwise the byte-identical
  regression diff below breaks, and a wrapper changes with the Julia release.
- **Supplementary header enums are the project's own.** The Clang.jl walk in
  `ClangJLBridge._extract_enums_via_ast!` keeps an `EnumDecl` only when its file
  lies under a named header's directory or an include dir. Clang.jl's libclang is
  the running Julia's LLVM generation, so anything it pulls in from system
  headers (libstdc++'s `errc`) would make the wrapper follow the Julia release.
  **A value is read signed or unsigned as its enum's integer type is**
  (2026-12-06, the walk's `enum_value`, from the canonical type of
  `getEnumDeclIntegerType`), never through `Clang.value`, which read a
  negative enumerator of an `int` enum as unsigned (`-1` as 4294967295).
  (`test_header_enum_provenance.jl`.)
  **A C project's headers are parsed as C, and one nothing was read from is
  said** (2026-12-31): the language is `[wrap] language`, never the file's
  name; a header C refuses by itself is then tried as C++, as all were up to
  5.1.0, so none that was read is lost. `_report_unread_headers` names the
  rest in a `wrap:` line with the first error. (`test_c_header_walk.jl`,
  devtests `test_c_header_walk_live.jl`.)
  **An anonymous enum's constants are bound** (2026-12-06,
  `anon_enum_constants`, `_anon_enum_constants_chunk`, both generators).
  `enum { A, B = 4 };` has no type to emit; the walk keeps its constants in
  declaration order, each a `Cint` (C's type for an enumeration constant)
  when every value of its enum fits one, else the integer type Clang gives
  the enum (`getEnumDeclIntegerType`), a value past `Int64` as `Int128`.
  Never the compiler's type for a small enum: it is a host's choice
  (`unsigned int` on Linux for an all-positive enum, `int` on Windows), so
  one header's constants would differ by host. They are bound after the enum section, against
  everything bound by then: a name taken (by a record, a function, an enum
  type, another enum's member) is left out and named in the wrap report,
  never moved and never rebinding, so a named enum's member keeps its name;
  a name the screen refuses is left out the same way. A typedef'd anonymous
  enum is spelled by its typedef and stays a named one; an enum nested in a
  struct is not walked, as for named ones. Not exported, like every header
  enum. **An unnamed enum declared inside a class gives constants too**
  (2026-12-10, C++ only: ROOT's `TObject`'s `kIsOnHeap`): the build reads them
  from the DWARF onto the class's entry (`_collect_class_anon_enum!`,
  `anon_enum_constants`, value as decimal text, the type by the same rule), and
  GeneratorCpp binds them after the header's (`_class_anon_enum_constants`):
  each ALWAYS as `<Class>_<name>` (C++'s `Class::name`), and as `<name>` too
  only where every class constant of that name has one value. Two classes
  that give one name different values give it to neither: no silent pick
  between two C++ constants (John's terms, 2026-12-10). A taken name, bare or
  qualified, is left out and reported. Needs a rebuild. (`test_anon_enum_constants.jl`,
  devtests `test_header_enums_live.jl`, `test_scoped_names_live.jl`.)
- **The wrapper file is `julia/<module name>.jl`, and the module name has one
  derivation**, `ConfigurationManager.module_name_for` (`[wrap] module_name`, else
  CamelCase of `[project] name`), behind `get_module_name` and
  `wrapper_module_name(toml_path)`. Anything that must find the file wrap writes
  asks that, never the package name: a scaffold's `[project] name` is lowercased
  and a registry TOML names the library. Windows folds case and hides a guess.
- **What a docstring says of a callback has one derivation, for a function's
  parameter and a record's member** (2026-12-30, `_callback_signature`): a
  `@cfunction` line a user can paste, or the C signature as text and the reason
  there is no line. Both generators write parameters through `_param_docs!` and
  records through `_callback_member_docs_chunk`, a docstring on the type's name.
  - The signature is DWARF's (`_dwarf_callback_parts`: one pointer stripped, split
    at depth 0, each type through the generator's own `_ccall_param_type`). A
    header typedef's text is read only for metadata without
    `function_pointer_parameters`: cut by regular expressions, it gave
    `void (*)(void)` a `Cvoid` argument and libuv's `struct sockaddr*` a type no
    module has. Never a name match. A line names only types the module or Base
    has (`_callback_type_spelling`).
  - No line where it would not work: a variadic callback, a pointer to one, a
    type the module lacks, and a value `@cfunction` would place otherwise than C
    does. `_CallbackTypes.misplaced` is each generator's verdict on a plain call
    crossing the same types; a new by-value refusal has to reach it.
  - A type that has a docstring loses the field list Julia's help shows, so ours
    lists the fields.

  (`test_callback_docs.jl`, `cfunction_examples` in TestSupport, devtests
  `test_callback_docs_live.jl`.)
- Validate generated or bulk-edited Julia with `Meta.parseall` **and** check for
  `head in (:incomplete, :error)`. It does not throw on an unterminated file.
  `module 3x` parses as a module named `3`, so `_assert_wrapper_parses` also
  requires the module name to be a Symbol, and `get_module_name` never starts
  one with a digit (abi_fuzz M1).
- **A template change that is meant to be whitespace only is shown so on
  regenerated wrappers**: the parsed text with every line number removed,
  `remove_linenums!` AND the one each macro call (`@doc`, `GC.@preserve`)
  keeps as its second argument, is equal before and after. Comments do not
  reach the parse; a docstring does, so a docstring change is not formatting.
  `__init__` is written from its steps through `_init_function` (both
  generators), never by interpolating snippets into a template at their own
  columns; a snippet spliced into a body is brought to column 0 first
  (`_column0`) and indented there. (`test_wrapper_text_layout.jl`.)

- **No generated function returns more than `MAX_READER_TYPES` (63) types by a
  name it is given** (2026-12-31, `Wrapper/Utils/WideReaders.jl`). Julia numbers
  the types of a returned Union in seven bits: from 128 on (1.12 to 1.14) the
  caller gets another type's value or the process ends, with no error, for any
  shape of function, its own `getfield(x, s)` included. GLM's swizzle vectors
  have a thousand. `_split_wide_readers` runs over the final struct text of both
  generators and writes such a record's `getproperty` and `setproperty` as one
  method per name (`_rb_member(x, Val(s))`, `_rb_set_member`); a body reads
  another member of its own record by that method, never by `getproperty`,
  which inference then meets twice and answers `Any`. A record under the limit
  keeps its text. `_assert_no_wide_readers` refuses any other emitter's; the Rust
  generator is not asked. (`test_wide_readers.jl`, devtests
  `test_wide_readers_live.jl`.)
- **A constructor from the values behind an anonymous union is added only where
  one list of members can be meant** (2026-12-31, `_scalar_constructor_chunk`).
  The scalars listed first cover the record's bytes exactly, no union allows as
  many scalars of other types, and no function of the name takes as many
  arguments; else `wrap` names the struct. Its arguments are typed
  (`_RB_SCALAR`), or it would replace Julia's own constructor from the fields.
  (`test_scalar_constructors.jl`, devtests `test_scalar_constructors_live.jl`.)
- **Every top-level name a wrapper binds from a library identifier passes the
  name screen** (2026-11-18, `Wrapper/NameScreen.jl`). It asks Julia
  (`_function_name_refusal`: syntax, a binding every module owns such as `eval`
  and `include`, a Base type whose constructor a method would extend) and the
  wrapper's own text (`_name_uses`), and keeps no list. A function moves to
  `<name>_`, a record to `c_<name>` in the metadata the generators read
  (`_screen_records`; never in a type sanitizer, since the metadata spells a
  library `struct Bool` and C's `bool` alike), an enumerator to
  `<enum>_<name>`; a module name the text uses is a wrap error naming `[wrap]
  module_name`. The first generation is a probe and a second may follow, so a
  generator must not modify its metadata. `[wrap.rename]` wins. Text the
  generators write calls Base as `Base.f`: a bare `f(` takes that name from
  every library that has one. A new emitter goes through
  `_julia_function_name` / `_screened_function_name`, never around them.
  (`test_name_screen.jl`, devtests `test_name_screen_live.jl`.)
  What it also asks and reads since 2026-11-28 (abi_fuzz's identifier mode;
  `test_identifier_names.jl`, devtests `test_identifier_names_live.jl`):
  - **A name Julia lets no module bind** (`_bindable_name`: `ccall`,
    `cglobal`, as a constant, a struct or a primitive type) moves in any
    text: an enumerator to `<enum>_<name>`, a record or enum to `c_<name>`.
  - **A record or enum named like a Julia type of plain bits moves in any
    text** (2026-11-30, `_record_name_refusal`, reason `:scalar_type`:
    `Float64`, `Int32`, `Bool`, `Cint`, `Cstring`). The metadata spells a C
    scalar by such a name (`julia_type: "Int32"`), and the generators measure
    a member by the spelling (`_C_PRIM_FIELD_LAYOUT` and the tables like it).
    A library `struct Float64` kept under its name was eight bytes of
    `double` wherever another record held one, so the holder got a
    `_pad_tail` C does not have and every member after it the wrong offset;
    an `enum Int16` in an array was two bytes an element. The text of such a
    wrapper never says `Float64`, so no verdict on the text moved it. The
    question is Julia's (`isbitstype` of what a fresh module binds), so a
    spelling a new table reads is covered already; a type that is not plain
    bits (`Tuple`, `String`, `Dict`) is still the verdict's.
    - **A wrong layout can be right on one host by an accident of sizes.**
      The fuzzer's `struct Float64` is 8 bytes on Linux, as Julia's is, and
      16 on Windows (MinGW lays an unnamed `long long` bitfield out the
      Microsoft way), so identifier seed 38 failed there alone, as C. A
      fixture for a name collision gives the type a size its Julia namesake
      does not have.
  - **A docstring on a method names `Tuple`, `Union` and `Any` in the module
    it is in** (`_doc_signature_refs`, read off the expansion of `Core.@doc`):
    no reading of the text shows them, and a library `struct Tuple` or an
    enumerator `Union` made every documented function an error at load.
  - **A type beside a function of its name that is the wrapper's own moves**
    (`_own_function_clashes`: the function comes before the type, or the type
    is an enum, or one method is defined twice). `_own_binding_beside` lets a
    function stand beside a type because a method beside a type is its
    constructor; `struct _check_build_identity` showed where that is wrong. A
    helper written after a struct with a signature of its own
    (`struct_size(name)` beside a `struct struct_size`) is left: both answer.
  - **A function's own argument or local must not be the name of a type it
    writes** (`_local_type_shadows`, the uses' `shadows`): in
    `getproperty(x::T, s::Symbol)`, `Ptr{x}` is the argument. The type moves
    (`union x_`, declared `x`, becomes `c_x`), also where the sanitizer had
    named it (`_NameScreen.respelled`). The accessor emitters' own arguments
    are `x`, `s`, `u` and `v`, so a library type of one of those names is
    what this moves. No Hub wrapper has such a function. A type is written
    in braces, after `::`, as a call's head (`x(bytes)`, a C++ byte blob
    building a member that is a named union) and, where it is an argument
    of the function, as `convert`'s first argument (2026-11-29); a local
    assigned a function is called, not constructed, and one assigned a
    value may hold a type on purpose (`_rb_setfield_copy`'s `ft`). An
    emitter that writes a type in another position adds that position
    there.
  - The name a moved type is reported and declared under is the sanitizer's
    reading of `c_<name>`, and one more `c_` while that is taken: a trailing
    `_` does not survive the sanitizer.
- **A C++ field names a record or enum the way the module emits it**
  (2026-11-29, `_library_field_type` in the struct loop, ahead of
  `_usable_field_type`'s reading of Julia spellings). The metadata spells a
  member of a record type by the record's C name (`julia_type: "NTuple"`),
  and `_sanitize_cpp_type_name` emits a record or enum it renames under
  another (`c_NTuple`; `c__` for Bullet's `enum _`). The loop read the
  spelling as Julia's before asking whether it named a record: a member of
  a library `struct NTuple` or `enum NTuple` was a field of Base's `NTuple`
  (another size, layout tables that contradicted the struct), and one of a
  `union x_` or `std::__cow_string` was its bytes. The name is looked up by
  its key and the emitted name taken from the sanitizer once, never
  re-sanitized: `c__` reads as `c_`. A bare name, `Ptr{…}` of one and an
  array's element; a record keeps its bytes where its emitted type cannot
  be measured, and a struct holding a named union is a byte blob, as for
  any other union. (`test_identifier_names.jl`, devtests
  `test_identifier_names_live.jl`.)
- **A field the generator adds takes a name beside the library's members, and
  a member's name is one Julia parses** (2026-11-28). C lets a member be
  called `_pad_0`, `_pad_tail` or `baremodule`. The padding fields go through
  `_own_field_name`; `make_c_identifier` and `make_cpp_identifier` keep their
  word lists as they were (consumers read those field and argument names) and
  ask `_reserved_word` for what the lists lack. The build's made-up name for a
  nameless member (`_anon1`) steps aside the same way for a member of that
  name (`Compiler`, needs a rebuild); generators find such a member by its
  `anonymous_member` mark, never by the name.
  **Two members the namer gives one field name each have a field**
  (2026-12-31, `_twin_member_fields`; oneDNN's `_` and `__`): the one that
  spells the name keeps it, the others take their C spelling. The struct
  loops, `_layout_chunk` and `emitted_pad_ranges` read that one answer
  (`blob_member_keys`); a new reader of a struct's field names does too. A
  record with no such pair is named as before. (`test_member_twins.jl`,
  devtests `test_member_twins_live.jl`.)
- **A parameter's name is one its function can be written with**
  (2026-11-28, `Wrapper._argument_name`, `_argument_reads_as_itself`). Inside
  a wrapper function the library's parameter name means the argument, so
  `int f(int ccall)` and `int f(int _)` gave a module that did not load, and
  `int f(int Base)`, `int f(int Ptr)` or `int f(int LIBRARY_PATH)` a function
  that failed when called, the argument being read where the body meant the
  module, the type or the library. The rule asks Julia and keeps no list: a
  name Julia will not parse and lower as an argument, or one bound in `Core`
  or `Base` to anything but a function (types, modules, constants: what a
  body names bare), or `RepliBuild`, or the wrapper's own `_BODY_OWN_NAMES`,
  gets a `_`; an all-underscore name is `arg<i>`. Everything else is kept byte
  for byte, `in`, `where` and `isa` included (Hub packages have those and
  they work).
  - Every emitter that writes a signature from the library's parameter names
    asks it: both function loops, the `[wrap.varargs]` path, factory
    constructors, method proxies. A new one does too.
  - **An emitter tells the rule what only it knows its body is written
    with**, through `avoid`: the types the function's own call names
    (GeneratorC's `_ccall_type_names`, GeneratorCpp's `own_type_names`), a
    method proxy's receiver `obj` and the raw function it calls, the factory
    a constructor calls and `finalizer`. A new bare name in a body written
    for a library's function is either one the rule refuses already or goes
    into that emitter's `avoid`; a Base function is called as `Base.f`.
  - The docstring's "Arguments" list keeps the library's own names: it
    describes the C declaration.

  (`test_argument_names.jl`, devtests `test_argument_names_live.jl`;
  `abi_fuzz.jl --ident` is the broad instrument.)
- **A Tier 2 body converts every pointer argument and `this` with
  `JITManager.pointer_arg(<declared type>, x)`** (2026-11-18). The positions
  stay `::Any`, and `_arg_marshal_plan` cannot tell a pointer position from a
  value's, so a struct value, a Julia function or a `Vector` was boxed and read
  as an address. `_pointer_arg_type` names the position (`Ptr{T}`,
  `Ptr{Cvoid}`, `Cstring` for a pointer to plain `char`, `Ptr{Declared{…}}`,
  `Ptr{Code}`, `ByValue{V}` for an STL container taken by value, which the
  thunk takes by address; where the build described the type, the body
  makes a temporary with `CxxObjects.byvalue` instead and passes its
  address); `pointer_arg` alone says what is accepted, and the
  rest is its `MethodError`. A new owning type defines
  `Base.unsafe_convert(::Type{Ptr{Cvoid}}, x)`; a by-value parameter the thunk
  takes by address is spelled through `_by_address_ctype` in the function loop
  AND in `_integer_width_overloads`. The `ccall` path of a C++ wrapper does not
  use it. (`test_tier2_pointer_args.jl`, devtests
  `test_tier2_pointer_args_live.jl`.)
- **An object of one class is refused where C++ takes another**
  (2026-12-24, `Runtime/CxxClasses.jl`; simdjson's `iterate(std::string&)` ran
  on a `padded_string`). An owning object converts to `Ptr{Cvoid}`, so any
  object of any class passed at every pointer, reference and `this`.
  - The wrapper lists its classes (`_RB_CLASSES`, `_class_table_chunk`: C++
    name, bases with their offsets, bases with no struct here), and a position
    with no Julia type carries the C++ name (`Ptr{Declared{:var"…"}}`,
    `_declared_pointer`; `Ptr{Opaque}` only where there is no name).
    `CxxClasses.relation` is the one answer; `pointer_arg`,
    `CxxObjects._position_address` and by-value `named_value` ask it. A new way
    of converting an object at a pointer position asks it too.
  - **Only a certain "neither" is refused.** No table (an older wrapper, a
    user's own type), a class only declared, a base nothing describes: passes
    as before.
  - **A raw `Ptr` passes whatever its element type**, on both call paths. It is
    no evidence: `Ptr{Outer}(p) + offset` keeps the type, and is how the Hub's
    Jolt reached an object held inside another. What is refused carries its
    class with certainty: an owning object, and a `Ref` of another struct or of
    a number (an empty class, an allocator, takes any). Never put the check
    back on `Ptr`.
  - An owning object (`Managed`, `Owned`) or a `Ref` of a derived class
    passes at its base's part, a second base included; a virtual base names
    the upcast. A `Ptr` is never adjusted.
  - A RepliBuild type that is a C++ object says which (`object_names`:
    `StdString`, `CppString`, the streams). A new one adds its method.
  - The plain-call path asks only at a `Declared` position (it was a bare
    `Ptr{Cvoid}`): at a `Ptr{T}` one `ccall` refuses another class's object.
  - **A string object goes to `f(std::string&)`, a Julia string to its
    `const&` twin** (`_string_object_twins!`, off the final text): a temporary
    and an lvalue, as C++ chooses. Neither overload is dropped, unlike
    `_array_const_shadowed`, since a Julia string cannot be written back.

  Reaches a package on a re-wrap. (`test_foreign_objects.jl`, devtests
  `test_foreign_objects_live.jl` on `test/foreign_ref_test`.)
- **`[wrap] blocking` names the functions that wait, and only their call changes**
  (2026-12-31, `Wrapper/Utils/BlockingCalls.jl`, `Runtime/BlockingCalls.jl`). A
  plain `ccall` keeps Julia's collector from running, so a function that waits
  for a thread needing a collection hangs. A named one is called with `gc_safe`.
  - **Empty by default, and a recipe without it wraps byte for byte as before.**
    Never on by itself: a plain call guarantees nothing is collected while it
    runs, and callers lean on that (`pointer(x)` with no `GC.@preserve`).
  - **A function that never returns stays a plain call, whatever names it**
    (metadata `noreturn`, read off the linked IR like `nounwind`: declared, or
    proven by LLVM). A `longjmp` out of a safe call skips its end: the thread
    stays marked as in C, and another thread's collection runs while it is in
    Julia code. One that jumps only sometimes is not recognised; the state is
    right again where the call it lands in was a safe one itself (`"*"`).
    Needs a rebuild; `wrap` says so on older metadata.
  - **One derivation, by symbol, over the finished text**
    (`_with_blocking_calls`, called once for both generators): `ccall` goes
    inside `BlockingCalls.@gc_safe(…)`, `@ccall` gains `gc_safe = true`, a thunk
    is called by `BlockingCalls.invoke`/`invoke_aot_ptr`, a `Kind` gets `waits!`.
    An emitter that writes a call of a library function in another form is added
    there; `test_blocking.jl` walks a `"*"` wrapper for a call it missed. What
    has to know earlier asks `_is_blocking` (such a function is no `llvmcall`).
  - The `ccall` text stays inside the macro, so every reader of `ccall((:f, LIB)`
    (the write-time checks, the manifest scan, the two coverage tools) reads it.
    A reader of `@ccall LIB` allows the option in front of `LIB`.
  - **A named destructor covers every way the wrapper ends an object of the
    class** (`_blocking_enders!`): its variants, what `Managed<X>` and a factory
    class call (`emitted_facts["deleters"]`), an object held by value, a held
    smart pointer to one. A new way of ending an object joins that list. The
    record's destructor is matched even where the library has no symbol for it.
  - A pattern that reaches no call is an error saying which of three it is; in a
    graph it is judged over all the libraries (`_check_blocking_calls`).
  - The safe call takes no GC frame the plain one does not, for a `String`, a
    `Ptr` or an integer (`test_blocking.jl`).

  Reaches a package on a re-wrap. (`test_blocking.jl`, devtests
  `test_blocking_live.jl` on `test/blocking_test`.)
- **`[wrap.lengths]` names the parameter that holds how long a returned pointer's
  data is, and one derivation serves every path** (2026-12-31,
  `Wrapper/Utils/ReturnedLengths.jl`, `Runtime/ReturnedLengths.jl`). `<name>`
  returns a copy of exactly that much; `<name>_ptr` is the call as it was.
  - **The entry is a fact on the function's row** (`counted`, put there by
    `_match_lengths!`); a function without one is emitted as it always was. Code
    that calls a function by its wrapper's name with the metadata's parameters
    takes the row through `_without_filled_count` (the method proxies do), or
    leaves such a function out (factories, `_safe`, the array convenience).
  - **The count the function fills is a `Ref` under the argument's own name**, so
    both functions have the same conversions and call text.
  - The copy is made inside the call (`_within_call`), with every pointer argument
    held: the pointer may be into one. On a plain call that is what the `ccall`
    roots already, and gives no GC frame (`test_lengths.jl`).
  - **Left without its count, a function may be called as another of its name**:
    `_check_counted_overloads` refuses the wrap before the dedup can pick one. The
    build's own row for the call that leaves a last, defaulted count out is the
    same function and is dropped.
  - An entry nothing reads is an error (`_check_lengths`, over the finished text
    by `_lengths_marker`; over all the libraries of a graph). A new emitter for
    such a function writes that marker.

  Reaches a package on a re-wrap. (`test_lengths.jl`, devtests
  `test_lengths_live.jl` on `test/lengths_test`, `test_graph_mode_live.jl`.)
- **`<X>_<X>` is the complete-object constructor (C1) and `<X>_destroy_<X>` the
  complete-object destructor (D1)** (2026-11-18, `_structor_bindings`). C2/D2
  stand in only for a class with no virtual base; with one and no C1/D1 the
  wrapper is a refusal. The other variant gets no chunk and no thunk, so
  nothing may rely on the order of variants in the metadata, and a consumer
  that names a thunk reads the name from the wrapper. (`test_structor_variants.jl`,
  devtests `test_virtual_classes_live.jl`.)
- **A function with C linkage in a C++ library reaches `ccall` only when its
  definition is `nounwind` in the linked IR** (2026-11-18, metadata `nounwind`
  from `_mark_noexcept!`, `DispatchLogic._is_nounwind`). `extern "C"` changes
  the name, not what the body throws, and a throw through `ccall` is
  `std::terminate`. No key is "not proven" and takes the thunk, so a C++
  package's C API runs through thunks until it is rebuilt. Its `<f>_safe` is
  emitted on either path (`_managed_safe_wrapper`). Only a per-file `-O` moves
  the count, never `[link] optimization_level` alone. A synthetic C-linkage
  function in a test that means the ccall path states `"nounwind" => true`.
  (`test_c_linkage_unwind.jl`, devtests `test_c_linkage_unwind_live.jl`.)
- **A C++ wrapper's variadic call passes only scalars, enums and addresses
  by value** (2026-11-29, `vararg_crossing_refusals`). `[wrap.varargs]` is a
  plain `@ccall` and nothing else: the dialect makes no variadic call. So a
  fixed parameter or return the non-variadic path would send to a thunk (a
  record, a union, an empty class, a class passed through a temporary, a
  standard-library container, a SIMD vector, a 128-bit integer, a type the
  table does not lay out) is a refusal naming the type and why, under every
  name the path defines, on every host. The reasons the gate shares are one
  function, `_plain_call_refusal`, which `is_ccall_safe` asks too: a new kind
  of value no plain call carries goes there, and both paths see it. The
  variadic path proves no record, so it refuses even one a plain call would
  carry; no Hub C++ variadic function crosses one. A function crossing only
  scalars, enums and addresses is emitted byte for byte as before.
  (`test_cpp_varargs_byvalue.jl`, devtests `test_cpp_varargs_byvalue_live.jl`.)
- **A C++ function crossing a small record whose padding the Julia struct
  holds as bytes takes its thunk on SysV** (2026-11-29, the padding question
  in `_plain_call_refusal`). GeneratorCpp emits `struct fd { float a; double
  b; }` with `_pad_0::NTuple{4, UInt8}`, which `ccall` classes INTEGER where C
  has SSE: a `noexcept` `take_fd` returned 0.0 for 17.5. The gate asks the C
  generator's own question, `_c_padding_misstated` (in `GeneratorC.jl`; both
  generators call it, so it stays callable by that name), of the padding the
  emitted text holds (`emitted_pad_ranges`: the structs read off
  `struct_chunks`, a held record's padding added at its member), against the
  record's eightbyte classes (`sysv_record_abi`), for a return and a
  parameter, at 16 bytes or less. Win64 and AAPCS64 pass these by size and
  are not asked. Only the tier moves: no struct changes, and a struct with no
  padding field where the record has a gap is a plain call again. Without
  `pad_ranges` the gate does not ask, so a new C++ call site of
  `is_ccall_safe` passes it. A union by value, or a record holding one, was
  already the thunk's (`_is_struct_unsafe`). No Hub C++ function moved.
  (`test_cpp_padding_class.jl`, devtests `test_cpp_padding_class_live.jl`.)

### JLCS dialect and ABI

- **Thunk arg slots hold a pointer to the argument's storage.** One load gives the
  storage and a second gives the value; pointer args double-load. Callers put `&struct`
  in the slot, not `&Ref`.
- **A pass-by-reference return is built in the caller's buffer** (2026-11-13).
  When `FunctionGen.returns_in_caller_buffer` holds (a `DW_CC_pass_by_reference`
  return, either a `:layout` record or an STL container by value on its own
  `:direct` path, whose byte-blob return LLVM's backend demoted to a hidden
  pointer to its own temporary), the thunk is `thunk_symbol(m, true)`
  (`<m>_thunk_inplace`), returns void, and takes the caller's buffer in argument
  slot 0, passed like any pointer argument (so the other arguments start at slot
  1); it forwards that pointer as the callee's hidden return pointer and never
  allocas or reads the return. C++ builds such an object where it will live and
  never moves it bytewise; the old thunk built it in its own frame and MLIR's
  C-interface wrapper copied the bytes out, which left any object that points
  into itself (`std::string`'s short buffer) dangling. Every call site asks the
  same predicate and name (GeneratorCpp allocates the buffer with
  `JITManager.return_slot`, calls the void `invoke`/`invoke_aot_ptr` with
  `slot_address` first under `GC.@preserve`, and returns `slot_value`, so the
  Julia return type does not change; a type that has to be ended is held in
  that storage instead, the rule below); an AOT slot's table entry is the thunk it
  resolves (`_aot_fptr_const_name!`'s `thunk`), and the manifest scan maps both
  spellings back to the mangled symbol (`_thunks_named_in_text`). The new name
  makes a stale wrapper fail as a missing thunk, with a message saying to
  re-wrap, instead of passing arguments where the buffer goes.
  (`test_by_value_crossing.jl`, devtests `test_sret_in_caller_buffer.jl`.)
- **A C++ object that has to be ended is held where C++ built it, ended
  once, and copied only by its own copy constructor** (John, 2026-11-27: "by
  value and whatever best supports that").
  - **The compiler answers, never a shape.** `compile_project`'s step 4d
    (`Builder/OwnershipUnit.jl`) writes `replibuild_own.cpp`, one row per
    type a function returns or takes by value through an address
    (`FunctionGen.owned_key`: a pass-by-reference record with a layout, an
    STL container, a record with no layout taken by the caller's object's
    address). The compiler states the type's size, alignment and whether it
    is trivially destructible, copy- and move-constructible, in the NAME of
    an instantiation (`replibuild_force::own_facts<n, size, align, flags>`,
    read off the unit's IR), and compiles `replibuild_own_end_<n>`,
    `_copy_<n>` and `_move_<n>`. The metadata's `ownership.types[key]`
    carries both.
  - **A type is named four ways, best first** (`OwnershipUnit.plan`):
    `decltype` of the member that returns it, a by-value parameter's
    spelling in a demangled name, `decltype` of a free function, and last
    its own name: the scope its definition was read in (the `scope` fact
    of `record_abi`, absent where two scopes declare the name) plus its
    DWARF name, with the standard headers its `std::` names are declared
    in (`STD_HEADERS`). The last is the one way for a library whose
    functions no header declares, and it is always among the candidates.
    The compile judges every line, and a size other than DWARF's refuses
    it (`checked!`): a spelling is never trusted on its own. A class
    DEFINED in a source file has no line at all (no unit can include it,
    and including the source would give its statics a second copy), so it
    gets no facts. An instance `[types] templates` made is declared, by the
    DWARF, in `replibuild_templates.cpp` and no header, so its lines take
    `[types] template_headers` (`_record_headers`, 2026-12-12: nlohmann's
    `basic_json` returns were byte copies nothing ended). The rule is
    `Compiler._record_unit_headers`, which the forced unit's five plans ask
    too (2026-12-13): every generated unit that names a record by its
    headers asks it, never `_inline_ctor_headers_of` alone.
  - **The unit is written with the include block its rows were judged
    with** (`judged_with`), never the winners' headers alone: a row can
    compile only because another candidate's header declares what it
    names, and without that header the unit did not compile and the
    library was built without it (found 2026-11-27 on `sret_inplace_test`).
    The rest is the forced unit's rules: one row per line, the include
    block compiled first and settled where it fails (the headers only an
    exception class's or a member's row brings after the others), no strong definition but its own helpers, and a
    relink that fails falls back to the library without it (`refused!`).
    Before that, a row whose helpers reach a symbol nothing the library
    loads with defines (`unreached`: `_unit_reach` over the probe's IR,
    against `_library_provides`) is refused ALONE, naming the symbol; one
    such type (yaml-cpp's `Node`, whose destructor is in a header no unit
    included) used to cost every type the unit described. The helpers are not API (`extract_symbols_from_binary`) and are shims
    to `_pe_export_intent`.
  - **The shared `PREAMBLE` is part of every C++ library**: a change to it
    moves the unit's debug lines, so every library's bytes and every
    wrapper's `LIBRARY_SHA`. C++ that only some units need is a block of
    its own, written only into those (`STRING_PREAMBLE`, 2026-12-01).
  - **A copy or a move that does not compile costs the row that function
    alone** (`OwnershipLosses.jl`, `row_lost`). A type trait can be wrong:
    `is_copy_constructible` says yes for a `std::vector<std::unique_ptr<T>>`
    and for every class holding one, and compiling the copy is the error. The
    line of `PREAMBLE` the diagnostics lead through says which function it is
    (`_PART_LINES`, never a message's words): a change to those lines of
    `own<T>` changes that table and `own_less`. The row is compiled again with
    the lost helper answering 2 and its fact 0, so no convention moves. A row
    whose KIND's functions do not compile is demoted to an object that is
    copied and ended (`demote_containers!`, every kind). A clang error inside
    one instance is printed once per file, so rows that share an uncopyable
    type are asked apart (`blamed_alone`). What does not end cannot be held:
    a failing `end` still costs the row.
  - **A return the facts say `ends` is a `CxxObjects.Owned{T}`**: the
    storage the call built into (`slot`, then `born!` once the call has
    returned, so a call that throws leaves nothing to end), whose finalizer
    runs the type's destructor. `T` is what the return was
    (`NTuple{N, UInt8}` at the compiler's size, or the wrapper's immutable
    struct); the C++ object is the Julia object's first bytes, and Julia
    does not move it. A type with nothing to end is the plain value it was.
    So is every return with no facts: older metadata, a graph library, an
    alignment above 16, a record emitted `mutable`, a factory class. Never
    guess a destructor. Where the build asked and the wrapper still cannot
    hold a return that has to be ended, the body says so in a comment with
    the build's reason and `wrap` lists the functions (`unheld_note`,
    `unheld_returns`); metadata with no `ownership` key gets neither, so an
    old package wraps byte for byte as before.
  - **A by-value parameter gets a copy where C++ can copy.**
    `CxxObjects.byvalue` (a container, or a record with no layout: the
    wrapper makes the temporary with the copy constructor and passes its
    address) and `CxxObjects.lend` (a library class with a layout: the THUNK
    makes the temporary, `value_temporary`, from the object where it is) are
    settled in a `finally` (`settle!`): a copy is ended, and an object the
    call took (a type C++ cannot copy, or `RepliBuild.move(x)`) is ended and
    marked spent, after which every use is an `ArgumentError`. Never lend
    the caller's object to a by-value parameter of a copyable type: the
    callee may move out of it. A library class whose temporary the thunk
    cannot make (no copy or move constructor symbol a caller may use: an
    implicit one nothing in an `-O2` library called) is `byvalue`'s too
    where the facts say it copies or moves (`_caller_temporary`,
    `class_raii`'s `"caller"`, GeneratorCpp's `:made`): the thunk passes the
    address it is given, and makes and ends nothing (2026-12-12, tinygltf's
    `SetURICallbacks`).
  - **One spelling for the signature**: `_by_address_ctype` (`owned_value`,
    `owned_ref`, `owned_class_ref`) in the loop and in
    `_integer_width_overloads`' prediction, and `_sig_owners` at a strict
    pointer position. The `Kind` constants (`_RB_OWN_<n>`) are derived from
    the final text (`_ownership_kind_chunk`); their three functions are
    found in the library at first use, per process (`CxxObjects.resolve!`),
    never at wrap or precompile.
  - Metadata without `ownership` wraps exactly as before: a package gets
    these rules on a rebuild, not a re-wrap.

  (`test_ownership_unit.jl`, `test_cxx_objects.jl`, devtests
  `test_ownership_unit_live.jl`, `test_cxx_objects_live.jl`; `test_uncopyable.jl`,
  devtests `test_uncopyable_live.jl` on `test/uncopyable_test`.)
- **A held object passes at a pointer position only as what it is, and a
  smart pointer as the object it points at** (2026-12-12,
  `CxxObjects._position_address`). A held `std::shared_ptr<Box>` went to
  `Box::get()` as `this` through `pointer_arg`'s last method, which asks only
  whether `unsafe_convert(Ptr{Cvoid}, x)` applies, and the method read the
  smart pointer's bytes as a `Box` (the Hub's concurrencpp hung or crashed,
  every spdlog logger was the wrong object).
  - **`pointer_arg(Ptr{X}, x)` for an `Owned{T}`**: `X === T`, its address;
    `X` the class its kind points at or a base that class begins with, the
    object it points at (null is an `ArgumentError`); `X` a struct with
    fields and `T` bytes, an `ArgumentError` naming both; at any other
    type `CxxClasses` answers (the rule on an object of one class where C++
    takes another), and what it cannot tell passes its address as before. A plain call's
    `Ptr{X}` takes only the pointee case. A new way of converting a held
    object at a pointer position goes through `_position_address`.
  - **What a smart pointer points at is the compiler's answer**: a key that
    is `shared_ptr<…>`/`unique_ptr<…>` by name, or a record whose public
    declarations have `get()` or `operator->()` (`OwnershipUnit.may_point`),
    is a `pointer` row (`PTR_PREAMBLE`), which states in instantiations'
    names whether either gives a pointer to an object of a class and which
    (`ptr_facts`, `ptr_types`) and compiles `replibuild_own_ptr_<n>`, the
    stored pointer. The metadata's `ownership.types[key]["pointee"]`; the
    wrapper writes one `CxxObjects.points_at!` line per such kind after its
    structs (`_pointee_chunk`: the struct, and the bases at offset 0 from
    `_primary_bases`), since the `Kind` constants sit ahead of them. The
    wrapper never reads a smart pointer's layout.
  - `RepliBuild.pointee(x)` is the user's way to the address (`Ptr{X}`).
  - **It passes at `T&` too, where that moves no other call**
    (`_smart_ref_wants`, `_smart_ref_forms`; `Wrapper/Cpp/TakenBeside.jl`). A
    reference spelled `Ref{T}` gets the held forms of every smart pointer to
    `T`, or to a class with a static `T` part, through `_by_address_ctype`
    (`smart_forms`), in the loop and the prediction. A held smart pointer is
    bytes to Julia, so two classes' smart pointers at one position are one
    type, and neither position takes it: `pointee(x)` passes there.
  - **`_positions_taking_more` is the question for any position that is a
    method of its own and is to take one more kind of value.** It asks every
    sibling's FINAL spelling (`_integer_width_overloads`' `spellings`, asked
    before the change), and refuses beside `::Any`, a receiver, a sibling that
    takes or would take the value, and one that already overlaps the
    position without being narrower (`T&&`, a strict `T*`): widened, the
    position is no longer the more specific of the two. Functions with the
    same C++ type there decide together.
  - A smart pointer whose class has no struct here, or one the name screen
    renamed (the compiler's name does not find the key), gets `points_at!`
    with no type: `pointee(x)` is a `Ptr{Cvoid}`, and a laid-out position
    refuses the smart pointer. Needs a rebuild; a wrapper without the lines
    refuses as above.

  (`test_cxx_objects.jl`, `test_ownership_unit.jl`, `test_taken_refs.jl`,
  devtests `test_smart_pointee_live.jl` on `test/smart_pointee_test`,
  `test_taken_refs_live.jl`.)
- **One smart pointer is made from another by the library, never read as it**
  (2026-12-31, `Builder/OwnershipConversions.jl`, `CxxObjects.converts_from!`). A
  `std::shared_ptr<Derived>` given where a `std::shared_ptr<Base>` is taken by value,
  by `const&` or by `&&` goes through `replibuild_own_conv_<n>`: the base may be at an
  offset, and the owners are shared.
  - A pair is asked about only where a target some parameter takes and a smart pointer
    a wrapper can hold have related classes in the metadata's base lists; the
    compiler says whether it converts (`conv_facts`).
  - A pair's row is no type: a reader of the plan's rows, or of `skipped`, leaves
    `conversion` and `convert_only` rows out (`_is_conv_key`). A target taken only by
    reference is in `ownership.conversions` alone, never in `types`, or the positions
    of an overload set would widen.
  - At a reference the position takes the held object only where
    `_positions_taking_more` says no overload loses a call; that function takes its
    thunk.
  - `CONV_VERSION` and `CxxObjects.CONVERSION_VERSION` are one number. Needs a rebuild.

  (`test_smart_upcast.jl`, devtests `test_smart_upcast_live.jl` on
  `test/smart_upcast_test`.)
- **A `std::function` is made, called and described by the build's compiler**
  (2026-12-02, `CxxFunctions`, `OwnershipUnit.FN_PREAMBLE`). A wrapped
  function that takes one by value, `const&` or `&&` takes a Julia function;
  one returned by value is held (`Owned`) and called with call syntax, as is
  a typed pointer to one.
  - **A row in every position, and the compiler says what it is.**
    `FunctionGen.std_function_key` reads only the NAME (a library may have a
    `function<…>` of its own), so step 4d gives every such type a row, by
    value or not, with two more functions (`replibuild_own_fnmake_<n>`,
    `_fncall_<n>`). `fn<T>` is specialized for `std::function<R(A...)>`
    alone: the unit states in an instantiation's name (`fn_facts`) whether
    the row named one and what its call returns and takes, as codes
    (`CxxFunctions.c_type`). Never read a signature off a spelling, and
    never the type's layout. A caller acts on the `function` facts filed
    under the key (`_std_function_plan`), never on the key alone.
  - **A key is a spelling, and the compiler says which keys are one type**
    (2026-12-03). A function whose parameters the DWARF did not give is
    described from its demangled name, which writes `std::function<int
    (int)>` where the DWARF writes `function<int (int)>`, and inside the
    arguments puts `const` and names a string differently: no cut of the
    name makes the two equal. Each `function` row states its type in an
    instantiation's name (`fn_type<n, T>`, read by `OwnershipUnit.fn_types`);
    `merged` keeps one row per type, the key a DWARF signature spells before
    one only a demangled name spells, and the metadata files the other keys
    with that row's answers and `same_as`. A reader of `ownership.types`
    takes the type's name from `same_as` (`_kind_from_facts`,
    `_std_function_facts`), so one C++ type is one type of the wrapper on
    every compiler. Only CI's LLVM 22 cells showed the second key, as two
    rows and two C functions for `int(int)`: a function with a lambda in it
    had lost its DWARF parameters there (fixed since in the parser, the
    DWARF-extraction rule on nested subprograms; any other function with no
    DWARF parameters still takes this path). A count in a live test prints
    what it counted.
  - **`OwnershipUnit.FN_VERSION` and `CxxFunctions.CONVENTION` are one
    number**: what `fnmake` and `fncall` take, the context's three words,
    the C function's signature, what a code means. Change one of those and
    the number moves, in both. A runtime serves `CxxFunctions.SERVED`: 2 is
    1 plus text, and a unit built at 1 states no text, so a library built
    before text keeps working with no rebuild. A change that is not such a
    superset drops the old number from `SERVED`. Metadata of a version
    outside it is refused at wrap, by name (`_std_function_plan`), never at
    load, where the `Signature` constructor would stop the whole module.
  - **Text in the call is copied by the unit's own C++, and a string is
    known by what it has** (2026-12-04). A `std::string` by value, `const&`
    or `&&`, and one returned by value, is kind 14 (`CxxFunctions.Text`). C++
    lends its characters for the length of a call (`fn_str`) and takes
    characters through a function that copies (`fn_sink`), both ways: a
    Julia function C++ calls gets a `String` and gives back any string
    (`fn_lend`, `fn_put`, `callback`'s `_julia_arg` and `_put_text`); Julia
    calling a held function passes any string and gets a `String`
    (`fn_read`, `fn_store`, `_boxed`, `_take_text`). Nothing in Julia reads
    a `std::string`, so libc++ and a string with its own allocator are the
    same code.
    - **A text result is never the C function's return value**: the string
      would have to outlive the call that made it. The entry takes a sink in
      front of the arguments and returns nothing, and the Julia string is
      handed over while its frame still holds it.
    - **The unit includes no header for it** (the rule below): a row that
      names a string has brought its own. `fn_owns_text` asks for
      `traits_type`, `allocator_type`, `data()`, `size()` and `char`, and
      for a constructor from characters and a count only where the
      allocator can be made from nothing (`fn_from_chars`: an error in a
      default argument is no substitution failure).
    - Not text, on purpose: a view (no allocator; built from Julia's
      characters it would outlive them), and a string the callee writes
      (`std::string&`), which stays an address, written through the module's
      `std_string(address)`. Without that second guard the row does not compile.
  - **Two `std::function` types can have one Julia name**
    (`_sanitize_cpp_type_name` drops `&` and `&&`: `function<void (T&)>`
    beside `function<void (T&&)>`). `P(f)` and `(f::Ptr{P})(args...)` are one
    method each, so they are defined only where one carried type has the
    name (`_std_function_shared_names`); otherwise neither, with a comment
    beside each type and a `wrap:` line. As merged in #177 both were
    defined twice and the whole wrap was refused. A Julia function still
    goes where either type is taken.
  - **`FN_PREAMBLE` includes `<cstddef>`, `<exception>`, `<functional>` and
    nothing else.** Under `-fstandalone-debug` a header's types reach the
    library's DWARF and from there every wrapper: `<atomic>` and `<memory>`
    bound `memory_order`'s and `_Lock_policy`'s enumerators (`release`,
    `acquire`) in the module, and `<stdexcept>` moved unrelated wrapper
    text. The counts use the compiler's `__atomic_*` builtins and the
    exception is the unit's own type. A helper there is also kept out of
    the API by its MANGLED name (`16replibuild_force`): a demangler older
    than the compiler leaves a pack of non-type parameters (`TpTn`)
    unread, and one such instantiation was wrapped as a function.
  - **No closure is made a C function** (the Rust rule): one plain function
    per signature in the wrapper (`_rb_fn_entry_<id>`), which takes the
    holder's address first; its address is taken at run time
    (`_rb_fn_pointer_<id>`), never baked.
  - **The release stores a word, and runs nothing.** The last C++ copy may
    be destroyed on a thread Julia did not start, or after Julia shut down.
    The callable counts its copies in the context and counts `released` up
    once; Julia reads it when its collector runs (`_on_collect`, a
    finalizer that re-arms itself) and at `sweep()`. Never give C++ a Julia
    function to call for a release, and never a libuv handle to signal: one
    used after Julia's exit hooks aborts the process.
  - **A Julia error never unwinds through C++, and the Julia side decides
    which of two things happens** (`CxxFunctions._failed`; John confirmed
    this over always keeping the error, 2026-12-02: "Yes, keep it"). THROW: the
    error is kept under a number (`JITManager.keep_julia_error`), the
    callable throws a C++ exception whose text carries it, and the frame
    that catches (`_check_pending_exception`, `CxxFunctions.call`) throws
    the Julia error (`throw_cxx`). KEEP: C++ gets a zero, the function is
    not called again, and the call that passed it throws on return
    (`checked`): where the wrapped function is `_is_nounwind` (the body's
    fifth argument to `function_arg`), on a thread of the `:foreign` pool,
    and for a unit compiled without exceptions. An error nobody can throw
    is printed with `Core.println`, never `@error`: no task switch there.
  - **While C++ holds a Julia function, every thunk call is
    collection-safe** (`JITManager.SAFE_CALLS`, `_safe_ccall` in
    `_invoke_call` and `_invoke_void`). A library thread calling back while
    the Julia thread waits in C++ otherwise never returns from its first
    collection (measured, Julia 1.13 and 1.14). A new way of calling a
    thunk makes the same choice. Only while one is held, never always
    (John, 2026-12-02: "Yes, only then"; "it is the narrowest change"). The
    Windows forms go through libJLCS's guard and are not done.
  - **A returned `std::function` is built in the caller's buffer and only
    held there** (`FunctionGen.returned_std_function_bytes`: `:indirect`
    with a size, by name a `std::function`, and since 2026-12-23 a
    `variant<…>`, which is read there and ended; every other record returned
    through a hidden pointer keeps its refusal). Where the build did not
    describe the type GeneratorCpp refuses the call: copied out by its
    bytes it may point into the buffer it left (libc++).
  - **The position is `::Any`**, so anything callable goes there, and where
    an overload set disagrees on it, `_std_function_strict`; the loop and
    `_integer_width_overloads` (`function_param`) spell it through the one
    function. A non-`const` `&` and a pointer take an existing object, as
    before, and an untyped pointer by reference is refused in
    `function_arg`: a `@cfunction` pointer is one.
  - Measured limits, both stated in `docs/src/std-types.md`: a function the
    wrapper calls with a plain `ccall` (C++ declares it `noexcept`) that
    blocks while a library thread's callback needs a collection hangs unless
    `[wrap] blocking` names it; a kept function that throws when called from inside a `noexcept` function
    ends the process, as any C++ callable that throws there does.
  - **A string given back as a `const char*` is kept by the function that gave
    it** (2026-12-31, `CxxFunctions.Texts`: one per `Holder` and per
    `CxxOverrides.Slot`), each different text once, until C++ lets go of the
    function. Never replace or free one at a later call: C++ compares two
    results, keeps one, and calls from several threads. At a `char*` that is
    not `const` and at `unsigned`/`signed char` a string is refused.
    (`test_override_text.jl`, devtests `test_override_text_live.jl`.)
  - Metadata without `function` facts wraps as it did: a package gets this
    on a rebuild, not a re-wrap.

  (`test_std_function.jl`, `test_std_function_calls.jl`, devtests
  `test_std_function_live.jl` on `test/std_function_test`.)
- **A C++ exception crosses as its message, its class's name and the object
  itself** (2026-12-23, `CxxExceptions`, `ExceptionRows.jl`).
  - **One function records what was caught**: `jlcs_catch_current_exception`
    in libJLCS, which a thunk's landing pad calls, and the `jlcs_guard_*`
    frames (what catches on Windows) and `jlcs_jit_invoke` too. It keeps
    `std::current_exception()` and the class's demangled name in the same
    per-thread slot as the message. A new frame that catches calls it, never
    `jlcs_set_pending_exception`, which drops the object.
  - **Whoever takes the exception owns it**: `take_pending_exception` empties
    the slot, `CaughtException` releases it once (finalizer or `release!`),
    and `throw_cxx` releases one that stood for a Julia error before it
    throws that error. One nobody took goes with the next, or with the clear.
  - **The object is seen as a class by the library's own compiler, never by
    its bytes.** `replibuild_own_excas_<n>` rethrows the kept exception and
    catches it as `const T&`: the address of the `T` part (a base need not be
    first), or null. The unit's rules hold (one row per line, `EXC_PREAMBLE`
    only in a unit with such a row), and the row's key is `exception:<class>`,
    apart from the class's by-value row.
  - **Which classes: what a compile knows, and no recipe key.** Nominated by
    a base in `std` (DWARF) or by a `__cxa_throw` in the linked IR, with the
    bases of the thrown ones; the compiler says which is a `std::exception`,
    and a class that is none and is thrown nowhere gets nothing. One no
    header declares has a line with the reason (`NoClassRow`).
  - **An `ExceptionObject` at another class's position asks C++ again**
    (`_position_address`), so a whole `FileError` passes at `Error*` by the
    right part; a class with no row takes the address as it is.
  - Not carried: an exception from a held `std::function` called from Julia
    (`fncall` hands over text alone, and `type` is `""`), and a `what()` past
    1,023 bytes, which the buffer still cuts.
  - The class and the message need no rebuild; the rows need one.

  (`test_exception_objects.jl`, devtests `test_exception_objects_live.jl` on
  `test/exception_object_test`.)
- **A class's virtual functions are implemented in Julia through a subclass the
  build compiles** (2026-12-23, `OverrideUnit`, `CxxOverrides`,
  `Wrapper/Cpp/VirtualOverrides.jl`; design in
  `docs/updates/JULIA_VIRTUAL_OVERRIDES.md`). `Managed<X>(args...; f = g)` makes
  one, for every library class a unit can derive from. No recipe key.
  - **The compiler lays out the object and its vtable, and says what may be
    overridden.** Nothing in Julia reads or writes a vtable. One class member is
    one line of the unit, compiled or dropped with its message; a function no C
    call carries keeps the class's version, and a pure one refuses the class.
    A parameter type the demangler names and no source can (`va_list`'s
    `__va_list_tag*`) is respelled by `Compiler._source_types`, which every
    line of this unit and of the forced unit takes its parameters through.
  - **The call is the `std::function` unit's** (`FN_PREAMBLE`, included whole,
    and `CxxFunctions.c_type`): no second copy of the text, error or code
    rules. `OverrideUnit.VERSION` and `CxxOverrides.CONVENTION` are one number,
    and a change of `FN_VERSION` moves it.
  - **Such an object is deleted by `replibuild_over_end_<n>`, never by the
    class's D0**, which the wrapper calls by symbol: it would skip the subclass
    and leave the functions held. The owning type's `made` field says which.
  - **What the unit makes clang emit is not the library's API**
    (`brought!`, `own!`): deriving from a class emits its inline virtual
    functions, destructors and vtable. Unfiltered they were new wrapper
    functions, virtual ones called by symbol. The unit's functions are
    `nodebug` (`RB_OVER_ND`) but for the ones that make an object, no cast
    names a typedef of its own (a cast's type goes to the DWARF, filed under
    its bare name: `entry`, `CR`), and its text is not scanned for `noexcept`.
  - **A smart pointer that owns such an object is made by the unit, never from
    its address in Julia** (`SMART_PREAMBLE`, `held_by!`, `RepliBuild.shared`): a
    `std::shared_ptr` takes the subclass's delete, a `std::unique_ptr` only a class
    with a virtual destructor. A `Managed` object at a by-value smart pointer is
    given away (`Kind.takes`) or refused (`_refuse_owner`): read by its address,
    it was taken for the smart pointer's bytes.
  - `<Class>_<f>_base` (`base_calls`) is the class's own version of a function
    that is not pure; it is a member to every reader (`virtual_base`) and is not
    exported.
  - A kept error is thrown by the running thunk call (`JITManager.KEPT`, asked
    in `_check_pending_exception`), since no argument of that call names the
    object. A new way of calling a thunk goes through both.
  - The words the destructor counts are Julia memory of the `Object`
    (`CxxFunctions._free_context`), so its owner may read them at any time.
  - Metadata without `overrides` wraps as it did: a package gets this on a
    rebuild, with its virtual classes' `Managed` types changed.

  (`test_virtual_overrides.jl`, devtests `test_virtual_overrides_live.jl` on
  `test/virtual_override_test`.)
- **A `std::basic_string<char>` returned by value is a Julia `String`**
  (2026-11-13, `StdStrings`). It is read where C++ built it (the caller's buffer,
  above) and ended there, never from a copy: libstdc++'s short string points
  into itself. The build records, on the string's `record_abi` entry,
  `string_layout` (`Compiler._string_layout`: leaves with dotted paths and
  absolute offsets through nested records, unions and non-empty bases, the
  character type, and the destructor declared in the record, which pass 2 files
  by the DIE open a level up); `StdStrings.string_reader` recognises libstdc++'s
  `_M_p`/`_M_string_length` and libc++'s `__l`/`__s` with the `__is_long_` bit
  and refuses anything else; GeneratorCpp's `_string_return_plan` emits
  `StdStrings.take_string!` or keeps the bytes with a comment naming the type
  and the reason (old metadata says rebuild; another character type is `CxxTexts`'). The destructor (`D1`) is found per host at first use,
  never at wrap time: through the wrapped library's handle, which on ELF also
  searches its dependencies (libstdc++ defines it when the library does not),
  and on PE the C++ runtime by name (`cxx_runtime_libraries(abi)`). None found:
  the bytes, and a warning naming the function once. libstdc++ homes
  `_Alloc_hider` behind its constructors, so a unit that emits no
  `basic_string` constructor (Ubuntu 24.04's libstdc++ 13 at `-std=c++17`;
  16 emits one) has it as a declaration-only DIE and `_M_dataplus` stays a
  leaf: the reader takes that leaf, of that type and spanning exactly a
  pointer (a declaration has no byte_size, so the span is the distance to the
  next leaf), as `_M_p`, and refuses any other span. Never decode by hardcoded
  offsets or sizes. **Without constructor homing the string is described two
  more ways, and both read** (2026-12-12, `-Xclang -fno-use-ctor-homing`; the
  runtime declares the instantiation `extern`). `std::allocator<char>` can be
  only declared, so an allocator of a library's own over it (`Arena<char>`)
  has a base with no definition, and every string's `_Alloc_hider` is one bare
  name, so that one can be the definition another string's walk reads: a
  record its members cover whole is not walked into its bases
  (`_string_layout`). Optimized, the
  class is only declared: a `basic_string` an exported function or a library
  record names gets a `declaration_only` entry, and
  `_describe_declared_strings!` takes the whole entry from a probe unit of the
  same compiler and flags with `-fstandalone-debug`, linked into nothing
  (`_string_probe`), and says in one line when it cannot.
  **A `std::string` PARAMETER (`const&` or by value) takes
  a Julia string** (2026-11-15): the build records on `string_layout` the
  declared constructor that builds from `(const char*, size_type[, const
  allocator&])` (`_string_constructor`, from the record's `C4` declarations,
  never a hardcoded mangling), GeneratorCpp's `_string_param_plan` types the
  position `Union{AbstractString, Ptr{Cvoid}, STLWrappers.CppString}`
  (`_STD_STRING_PARAM`, one spelling, read by the loop
  and by `_integer_width_overloads`' prediction through its `string_param`
  predicate, so a `const char*` sibling stays its own method) and the body
  builds the object in a slot (`StdStrings.string_arg`, the constructor found
  per host at first use like the destructor), passes its address (the thunk
  takes both spellings as a pointer; `DW_CC_pass_by_reference` makes by-value
  the caller's temporary too) and ends it in a `finally` (`release!`). A
  pointer or a `CppString` passes through unended (stl_test's
  `string_len(CppString)`). Such a function takes Tier 2 even when
  `noexcept`. No constructor on the host is an error naming the function,
  never bytes it did not build. **Where no image exports that constructor,
  the build compiles one** (2026-12-01). libc++ keeps `basic_string(const
  char*, size_type, const allocator&)` out of its ABI
  (`_LIBCPP_HIDE_FROM_ABI`: inline, ABI-tagged `C4B9nqe230104E…`, in no
  `libc++.dll`). Every extraction asks whether a wrapper would find its `C1`
  at run time and records `constructor_bound`. The answer is read from
  symbol tables, never by loading the library (`_resolves_for_wrapper`: the
  library's dynamic table, then `cxx_runtime_libraries`, then on ELF the C++
  runtimes the library names as `DT_NEEDED`; the rule is under Symbol
  tables);
  where it is `false`, step 4d's row for the type also compiles
  `replibuild_own_string_<n>` (a placement new from `(p, n)`, the overload
  the compiler picks: `OwnershipUnit.string_keys`, `STRING_PREAMBLE`) and the
  wrapper builds through it (`StdStrings.Builder`), ending the object with
  the DWARF's `D1` as before. A constructor that is found is never replaced:
  libstdc++ exports its own, so Linux calls it by symbol and its wrappers do
  not move. (`test_std_strings.jl`, devtests `test_sret_in_caller_buffer.jl`.)
- **Where C++ deletes the overload for a temporary, a Julia string is
  refused, and a lasting `std::string` is what passes** (2026-12-12). The
  temporary `string_arg` builds is ended in the `finally`, so a function
  that keeps `s.data()` keeps freed memory. The sign is the class's DELETED
  twin (`f(const std::string&&) = delete`, or `std::string&&`), the same
  name, qualifiers and other parameters, read from
  `record_abi[class]["methods"]`'s `deleted` by demangling both symbols
  (`_kept_string_positions`; a default-argument or `new` row asks about the
  member its `of` names). There, the body's first line is
  `StdStrings.kept_string(x, fname, "<Module>.std_string")`, whose refusal
  of an `AbstractString` is an `ArgumentError` out of line (no GC frame on
  the argument path); the signature does not move, so a pointer, a
  `CppString` and a `StdString` still pass.
  - **Only that sign, never a name or a class's shape** (a class the compiler
    proved a view of characters aside, below). A free function's
    deleted overload leaves no DIE, a DWARF 4 build has no `DW_AT_deleted`,
    and a function that keeps a view with no twin (simdjson's
    `padded_string_view(const std::string&)`) says nothing: all three still
    take a Julia string, and `std-types.md` says so.
  - `StdStrings.StdString <: AbstractString` is the lasting string: built
    by `lasting` through `string_arg` (the same constructor or `Builder`),
    ended once by `_end_lasting!` (finalizer and `RepliBuild.release!`),
    its characters read from the object on every use (`_characters`). At a
    string position it passes as itself (`string_arg(::StdString, …)`, only
    where the position's destructor is its own), at a pointer position by
    its address (`CxxObjects`' `_pointer_arg`), at `const char*` as a copy
    of its text. **It is copied at a by-value position**, as C++ copies a
    named string there: the body wraps only that argument in
    `StdStrings.by_value` (its text, so `string_arg` builds and ends a
    temporary as for a Julia string), and a callee that moves out of its
    parameter leaves the caller's string as it was. `const&` lines are not
    touched. Never lend the object by value.
  - The setup lines are written by `_string_setup_text`, a function of
    its own, which finds the kept and by-value parameters by walking
    `params` once into sets, never by indexing a vector pushed beside
    `string_plans`. Written inside the generator's loop body, a neutered
    `_kept_string_positions` made Julia 1.13.4 compile the generator wrong:
    a BoundsError at an index the vector had, then, without the vector, a
    wrapper whose string parameters passed the raw argument with no error.
    Keep new per-parameter logic of that loop in small functions.
  - **It is an `AbstractString` so that no signature moves**: the position
    keeps `_STD_STRING_PARAM`, and the more specific methods take it before
    the `AbstractString` ones. A new runtime arm that takes `AbstractString`
    and builds a copy must not catch it where the object is wanted.
  - **`std_string(address)` is the string at that address, which is C++'s**
    (2026-12-31, `existing`): what a virtual function's or a `std::function`'s
    `std::string*` / `&` is written through. Never ended by Julia, never a copy;
    `s[] = text` ends the old text and constructs the new one in place, with the
    type's own two functions, so it is for the standard string alone (another
    allocator could hold something). The argument itself stays a `Ptr{Cvoid}`.
    (`test_override_text.jl`, devtests `test_override_text_live.jl`.)
  - Each module with a parameter naming a buildable, readable string type
    gets `std_string(text)` (`_string_maker_plans`, `_string_maker_chunk`;
    another allocator's type `std_string_<type>`, a library name
    `make_<name>`), not exported: that is the only text every such wrapper
    gains. Metadata without `string_layout` gets neither. Reaches a package
    on a re-wrap.

  (`test_string_keep.jl`, devtests `test_string_keep_live.jl` on
  `test/string_keep_test`.)
- **A `std::string` member is read from the object in place, never from a
  copied struct** (2026-12-04, `CxxObjects.text_members`, `member`). The
  struct keeps the member as a field of bytes. GeneratorCpp finds the reader
  the build recorded for the member's type (`_string_member_reader`: the
  `string_layout` of its `record_abi` entry, any allocator, since only the
  characters and their count are read) and writes one `text_members(::Type{T})`
  method per struct that has one. `Owned`'s `getproperty` (`o.name`) and
  `RepliBuild.member(x, path...)` (an `Owned`, or a `Ptr{T}` the library
  returned; a path goes through records held by value) read at the object's
  address plus the field's offset, the Julia struct being the C layout.
  - **A struct VALUE keeps the bytes, on purpose** (`unsafe_load(p)`, a field
    that is a record). libstdc++'s string points at its own characters, into
    itself for a short one: a copy of the bytes is stale as soon as the
    string changes or its object ends, and reading through it is a read of
    freed memory. Never read text out of a copied value, and never give that
    field a type that reads itself.
  - Not text here: an array of strings, a pointer or reference to
    one, and a member whose size is not the record's. (A wide string or a path is
    `CxxMembers.Chars`.)
  - The reader is `StdStrings`' own, which the by-value return has used
    since 2026-11-13: metadata with `string_layout` gets this on a re-wrap.

  (`test_string_members.jl`, devtests `test_string_members_live.jl` on
  `test/string_members_test`.)
- **Any member of a live object is read and written where it is, by a form the
  wrapper names for it** (2026-12-23, `Builder/OwnershipMembers.jl`,
  `Runtime/CxxMembers.jl`, `Wrapper/Cpp/MembersCpp.jl`). `RepliBuild.member` reads,
  `RepliBuild.setmember!` writes; `CxxObjects.members(::Type{T})` says per member
  where it is and how (`Text`, `Elements`, `Container`, `Cell`, `Pointer`, `Field`,
  `Object`, `ReadOnly`). `text_members` stays as it was, for wrappers built before.
  - **A member never changes a call.** Its type is nominated by the functions a
    position uses (`member_kind`); a type a function names shares that row, marked
    `member`, and any other gets one whose key starts with `member ` and whose answers
    are filed in `ownership.members` alone. A row that stops compiling with what the
    member adds loses that first (`demote_containers!`), and a unit whose rows were
    lost with the members' headers, or that does not link, is made again without them
    (`generate_beside_members`, `without_members`).
  - **Two C++ types under one name are told apart by the member's own scope**
    (`type_scope`): a library's `vector<int, …>` is never read with the standard one's
    functions, nor the other way round.
  - **Which members are not plain data comes from the parser** (`_member_type_facts`:
    `readonly`, `nontrivial`), walked over the DIEs, since `T *const` and `const T *`
    have one spelling. The three keys take no part in `_canonical_text`. Never write a
    member's bytes without them: a field with no entry is plain only in a wrapper whose
    build marked the others, and one held as bytes is refused.
  - **A struct with nothing but plain members gets no line**, so a library with no such
    member keeps its wrapper byte for byte. That is why `setmember!` refuses a
    `char[16]` of a struct that has nothing else to say, and why a `const` member of a
    wrapper from before this is not known to be one.
  - A write makes the value first and has C++ assign it (`ctrassign`, `setobj`, a
    string's own `assign`, `store`); a temporary is ended either way. A smart pointer is
    never written. One is not guessed from `operator->` alone: an iterator has it, and
    asked at the end of a range it can end the process.
  - `RepliBuild.memberptr` is a member's address, typed by its field, or by
    `CxxObjects.member_classes(::Type{T})` where the field is bytes or the member a
    reference (whose address is what it refers to, never its own bytes). A
    `std::string`'s stays `Ptr{Cvoid}`: a string parameter takes no other pointer.
    That method reaches a package on a re-wrap.
  - `MEMBER_VERSION` and `CxxMembers.CONVENTION` are one number, refused by name at wrap.
  - Needs a rebuild.

  (`test_members.jl`, devtests `test_members_live.jl` on `test/members_test`.)
- **A container is read in place by a view that keeps no address** (2026-12-23,
  `Runtime/CxxElements.jl`, `Wrapper/Cpp/MakersCpp.jl`: `RepliBuild.elements`).
  - **A view holds a place (`Root`, `Inner`, `Entry`) and asks the object at every
    read**: the library may have resized it, and an address kept from before is freed
    memory. An inner view asks its outer one first (bounds included); a part of an
    entry is found again by its key (`ctrfind`), else by looking for its address
    among the elements there now. New code here never stores what `_where`,
    `_element_address` or `_words` answered past the statement that uses it. A loop
    over a container that is no block takes its values in one go at the start,
    because a step runs the caller's code.
  - **An object element is a `Ptr`, never its bytes.** An element is written only
    where it is plain data and `why` is empty; `why` comes from the member's
    `ReadOnly`, `At{false}`, or a class whose `data()` gives out `const`.
  - **What a type is a container of is said by the wrapper**: `holds!` on the kind
    for an `Owned`, `contents(::Type{T})` for a pointer. A `T&`/`T*` return of a
    described container with no struct here is `Ptr{_RB_AT_<id>{W}}`
    (`_returned_container_pointers`), and a strict position lists that type beside
    `Ptr{Cvoid}` (`_array_pointer_type`), or the pointer would stop passing there.
  - **What C++ cannot copy is read in place and never converted** (`uncopied` on
    a container's node; `_in_place_plan`): every call-site question goes through
    `_container_plan`, which refuses it, and only `elements`' section, a member's
    form and a returned pointer's type ask the other. Metadata without
    `in_place` on the entry wraps as it did.
  - **Contiguous is asked of the object, each time** (`ctr_block`): `data()` alone
    can be the first of several blocks. No lookup by a linear scan: a type with no
    `find` is refused.
  - **A maker (`std_vector_int(x)`, `make_Bag(x)`) returns an ordinary `Owned`**,
    named from the C++ type without the arguments the standard library fills in
    (`_maker_type`); two types of one name have none (`_container_makers`), one type
    under two spellings has one. A class of the library's is held as the wrapper's
    struct of it, which `CxxObjects._byvalue` takes at a position of its bytes.
  - **A container only a pointer parameter names has a row and a maker** (2026-12-31,
    `FunctionGen.pointed_container`, `behind` in `OwnershipUnit.plan`): nothing is
    converted at the position, which takes what it took. Asked last, and only for a key no
    other position found, so a library whose types a reference names has the unit it had.
    (`test_pointed_containers.jl`, devtests `test_pointed_containers_live.jl`.)
  - `CONTAINER_VERSION` is 2: 1 and the two functions `ctrdata` and `ctrfind`. A
    library built at 1 is served, without lookup and with no index into a
    `std::vector` of objects.

  (`test_held_elements.jl`, devtests `test_held_elements_live.jl` on
  `test/held_elements_test`.)
- **A view of characters is known by what it has, and the build's compiler
  builds it** (2026-12-05). A parameter by value or by `const&` whose type
  is one takes a Julia string: `std::string_view`, fmt's
  `basic_string_view<char>`, a library's own.
  - **A name only nominates.** `FunctionGen.text_view_key` picks the types
    worth asking about: `basic_string_view<char, …>` by name (a toolchain
    record has no member rows here), and a record whose own declarations in
    `record_abi` have a public constructor from `(const char*, size_t)` and
    public `data()` and `size()`. Step 4d gives each a `view` row
    (`OwnershipUnit.VIEW_PREAMBLE`), and the compiler states in an
    instantiation's name (`view_facts`) whether the type is built from a
    pointer and a count, gives them back as exactly `const char*` and a
    size, and is trivially copyable and destructible. Only then is it in
    the metadata's `ownership.views`, with `replibuild_own_view_<n>`, the
    function that builds one. A class that owns its characters (text of another kind, `FunctionGen.text_key`), a view of
    `unsigned char` and a plain record of a pointer and a number all fail
    it. A caller acts on the `views` entry, never on the key.
  - **The view is over the Julia string's own bytes, for the call**
    (`_view_param_plan`, `StdStrings.view_arg`, `TextView`): nothing is
    copied, no NUL is needed and none is refused. The wrapper holds the view
    and the string across the call (`GC.@preserve`), and there is nothing to
    end. By reference the call is given the view's address
    (`view_pointer`); by value its bytes read as the position's own struct
    (`view_value`), so a by-value position needs that struct emitted at the
    compiler's size. Anything that is no string passes as it always did.
  - **One spelling for the signature**: `_view_param_spelling` (what the
    position took, or a string) in the loop and in
    `_integer_width_overloads`' prediction, through its `view_param`
    predicate, which the routing asks too (`_view_plan`: by the function's
    symbol and the parameter's place in its metadata).
  - **A view takes no string where another overload of the name takes text
    at that position** (`_text_overload_positions`: a `const char*`, a
    `std::string` the wrapper builds, another view; same Julia name, same
    number of parameters). The string goes where it went before there were
    views, and the view keeps its struct. Two methods that each named
    `AbstractString` at one position are ambiguous for a `String`: pugixml's
    `append_child(const char*)` is told from `append_child(xml_node_type)`
    by `_CHAR_POINTER_UNION`, and beside `append_child(std::string_view)`
    every `append_child(node, "x")` became a `MethodError`. Found by calling
    the rebuilt pugixml, not by any test of the change. **A position that
    newly takes a Julia value is checked against the STRICT spelling of
    every sibling overload, not only the relaxed one**, and on a Hub package
    that has such overloads.
  - **A view gives way only where a string would have two functions, or was
    another's** (2026-12-31, `_views_taking_strings`; toml++'s `parse`, two
    views at one position, took no string at all). Asked once every argument
    is spelled, and the prediction is made again with the answer: overloads
    that take the SAME view the same way decide together (a string tells them
    apart as the view does), and beside any other text a view takes the
    string only where another argument keeps every call from both, read with
    every waiting view as if it took strings already. Two different views, or
    one by value and by `const&`, still leave the string to neither.
    (`test_view_overloads.jl`, which calls every combination of arguments
    before and after, devtests `test_view_overloads_live.jl`.)
  - A function with such a parameter takes its thunk even when `noexcept`,
    like one taking a `std::string`: one body builds a view.
  - `VIEW_PREAMBLE` is its own block, written only into a unit with a view
    row, and includes `<cstddef>` alone (the rule for `PREAMBLE` and
    `FN_PREAMBLE`).
  - **One C++ hands to Julia is a `String`** (2026-12-23): returned by value or by
    `const&` (`_text_view_return_plan`, `ViewsCpp.jl`), or held by an object
    (`member_kind`'s `:view`, `CxxMembers.Characters`). The unit's own function
    (`replibuild_own_viewread_<n>`) asks the type's `data()` and `size()`; never read the
    struct's fields, whose names and order are each library's.
    - **It is read before anything the call was given ends** (`_text_view_read`, through
      `_within_call`, with every argument preserved): `trimmed(s)` is a view of the string
      the wrapper made for `s`. Read after the `finally`, it is freed memory.
    - What the function returned before is `<name>_struct`, or `<name>_ptr` for a `const&`,
      left out where the library has a function of that name. It takes its thunk even when
      `noexcept`.
    - A member is not written: the view would point at a Julia string after the call. A
      member C++ does not copy as its bytes (`nontrivial`) is no view.
    - A name with no traits (fmt's `basic_string_view<char>`) and no scope on record is
      not guessed to be `std`'s.
  - `VIEW_VERSION` and `StdStrings.VIEW_CONVENTION` are one number, 2: 1 is the builder
    alone and names no `version`. It is served: such a library's functions return the struct,
    with a comment saying to rebuild.
  - Metadata without `ownership.views` wraps as it did: a package gets this
    on a rebuild.

  (`test_text_views.jl`, devtests `test_text_views_live.jl` on
  `test/text_views_test`, whose `Owner` and `Bytes` are the types that only
  look like a view, and `test_text_views_back_live.jl` on `test/text_views_back_test`.)
- **A class the compiler proved a view of characters is one in its own
  members too** (2026-12-31, `ViewsCpp._view_class`: the `ownership.views`
  entry, never the class's name or shape).
  - `data()`, `begin()`, `end()` and `c_str()` are read to the end the object
    gives, never to a NUL (`_view_characters_plan`,
    `StdStrings.view_characters`, the `text` of `_cstring_wrapper_pair`), and
    take their thunk even when `noexcept`. A pointer outside the view's
    characters is a C string.
  - Its constructors and `operator=`, `assign`, `set`, `reset`
    (`_view_keeping`) keep what they are given, so nothing made for the call
    goes there: a Julia string at a string object, or one a `const char*`
    takes as a copy, is an `ArgumentError` (`kept_by_view`,
    `kept_characters`). A view is plain data in the caller's `Ref`, so no
    owner could hold the string. A member that only reads a string
    (`consume`) takes one.
  - An entry with no reader (convention 1), or none: as before. Re-wrap.

  (`test_own_view.jl`, devtests `test_own_view_live.jl`.)
- **A string with an allocator of its own is built and ended by the build's
  functions, never by a symbol** (2026-12-05). `_string_constructor`
  recognises only the standard allocator, on purpose: the constructor takes
  the allocator, and the wrapper's stand-in for one is a byte, which is
  right for an empty class and wrong for any other. So where the layout has
  `constructor: nothing`, `OwnershipUnit.string_keys` gives the type a
  `string` row (the unit's `own_string<T>::from` makes the allocator in
  C++), `_string_param_plan` builds through `string_symbol` and ends through
  the row's `end_symbol`, and `_string_return_plan` ends a returned one the
  same way. The destructor's own symbol is not asked for: it is an inline
  instantiation, clang calls the base-object `D2` and emits no `D1`, and
  `take_string!` then returned the bytes and freed nothing (found on the
  fixture, 2026-12-05). The standard string keeps the C++ runtime's
  constructor and destructor, and its wrappers do not move.
- **A `const std::string&` return is a `String`, with the address under
  `<name>_ptr`** (2026-12-05, `_string_ref_return_plan`,
  `_string_ref_wrapper_pair`): read where the library keeps it, by the
  reader the build recorded, any allocator. It is presented like a `char*`
  return, and for the same reason: which tier makes the call does not decide
  it, so such a function takes its thunk even when `noexcept`. The address,
  as before: a reference that is not `const`, a pointer (it may be null, or
  an array), a wide string (`CxxTexts` reads it), a layout `StdStrings` does not decode. Metadata
  with `string_layout` gets this on a re-wrap, and a caller that used the
  returned address now has a `String`.
- **Text beside `std::string` is known by what it has, and its encoding by the size of its
  character** (2026-12-25, `Builder/OwnershipTexts.jl`, `Runtime/CxxTexts.jl`,
  `Wrapper/Cpp/TextsCpp.jl`): wide and UTF strings and their views, `std::filesystem::path`, a
  class of the library's that owns its characters.
  - **A name or a declaration only nominates** (`FunctionGen.text_key`; a class of the library's
    where the debug information says C++ passes it by reference; where it says nothing, as for one no
    function crosses by value, the row asks as a view first and as text next, `ask_as_text!`). The compiler states
    whether it is text (`data()` and `size()`, else those of `native()`), a view, built from
    characters, and the unit's size (`text_facts`): 1 UTF-8, 2 UTF-16, 4 UTF-32. No code says
    what `wchar_t` is. A caller acts on `ownership.texts`, never on the key.
  - **A Julia string becomes an ordinary held object (`Owned`), and then goes the way a held object
    goes at that position** (`text_arg`, then `given`, or `taken`: `move` of it, by value). A new
    way of taking an object needs nothing here.
  - The conversion is `transcode`, with a malformed byte an `InvalidCharError` in UTF-16 as it is
    in UTF-32 (`units`).
  - **A position takes no string where a sibling does already** (`_text_positions`, `_took_text`):
    narrow text, a `void*`, an input stream that takes text, a container of strings; nor where the
    sibling is text of another type. One that newly takes text adds itself to `_took_text`.
  - **A `Ref` of a string is what a reference the function writes takes**, `std::string&` too
    (`string_inout`, `text_inout`): copied in, called, `written!` when the call returned, ended in the
    `finally`. A bare string is refused, out of line (`_refuse_bare_string`): never build one and drop
    what the function wrote. The twin rule reads the body for a string object's position
    (`_string_object_twins!`), so a change to how it is spelled there moves that pattern.
    A constructor takes no `Ref` (`kept_ref`): its object keeps the reference, as a stream's does.
  - A return moves to `String` only for the standard library's types, whose object no function
    of a library reads; a library's own class comes back as itself (`String(x)` reads it).
  - **The elements of an array, a view or a list that are views of characters are a `texts` row's**
    (`_add_text_element_rows!`): one call per level makes the views over Julia's own strings, which
    `ViewsArg` holds across the call, and one reads them. The array crosses as it did, its views the
    elements. A return is read inside the call where the call was given anything (`inside`).
  - `TEXT_VERSION` and `CxxTexts.CONVENTION` are one number, refused by name at wrap. The block is in
    a unit with such a row only and includes `<cstddef>` alone.
  - `std::string&` needs a re-wrap, the rest a rebuild.

  (`test_text_positions.jl`, devtests `test_text_positions_live.jl` on `test/text_positions_test`.)
- **An array is known by what it has, and its elements are copied by the
  build's functions** (2026-12-07, `CxxArrays`, `OwnershipUnit.ARRAY_PREAMBLE`).
  A `std::vector` of plain data taken by value, by `const&` or by `&&` takes a
  Julia vector; one taken by a reference that is not `const` takes a Julia
  `Vector` and is written back into it; one returned by value or by `const&`
  is a Julia `Vector`.
  - **A name only nominates.** `FunctionGen.array_key` picks a `vector<…>` by
    its name in those positions (a library may have a `vector` of its own);
    `OwnershipUnit.plan` nominates a parameter by value or by any reference,
    so a type a library names only where it writes one has its row.
    Step 4d gives each an `array` row, and the compiler states in an
    instantiation's name (`arr_facts`, `arr_leaf`) whether the type is a
    contiguous array (`data()` of a const one gives a pointer to objects,
    `size()` a count), how many LEVELS of arrays it is (an element that is
    itself such an array and not trivially copyable is one more:
    `std::vector<std::vector<T>>`, `std::vector<std::string>`), the size of an
    object of each level, the last level's element (the LEAF: size, alignment,
    kind, and its type), whether the leaf is trivially copyable, whether the
    last level is text, and whether one can be built. Only then is it in the
    metadata's `ownership.arrays`; a type the compiler refused is in
    `not_arrays`. `std::vector<bool>` has no `data()` and is refused there,
    never by its name (it is a container of values, below). A caller acts on the `arrays` entry (`_array_plan`),
    never on the key.
  - **Two functions per row, and no layout read anywhere.**
    `replibuild_own_arrmake_<n>(d, p, len)` builds one from elements: the last
    level by the type's own constructor from a pointer and a count or from two
    pointers, a level of arrays as that many default elements each then
    move-assigned, the elements of such a level handed over as one `arr_in`
    (pointer, count) each. `replibuild_own_arrdata_<n>(o, level, out)` gives
    where the elements of the object at `o` are and how many, at any level.
    **A constructor is believed only as far as the object confirms it**: after
    building, `size()` is asked, and an object that does not hold what it was
    given is ended and refused (status 2).
  - **`OwnershipUnit.ARRAY_VERSION` and `CxxArrays.CONVENTION` are one
    number**: what the two functions take, what `arr_in` is, what the flags and
    codes mean. Metadata of a version outside `CxxArrays.SERVED` is refused at
    wrap, by name (`_array_plan`), never at load.
  - **The Julia type at a call site says the shape** (`Vector{Int32}`,
    `Vector{Vector{Point64}}`, `Vector{String}`), and the constant
    (`_RB_ARR_<id>`, a `CxxArrays.Shape`) names no wrapper type, so it sits
    with the ownership kinds ahead of the structs. `_array_shape_chunk` is
    derived from the final text and must be seen by `_ownership_kind_chunk`,
    whose kinds it names.
  - **A class leaf is a struct of this module of the compiler's size**
    (`_array_leaf_struct`): found by the leaf's C++ name, emitted as a plain
    struct (`_value_struct`), DWARF size equal to the size the compiler
    stated. Anything else is described and not carried, with the reason in a
    `wrap:` line (`array_refusals`).
  - **The elements are copied each way**: C++ owns its storage. A parameter is
    built before the call (`CxxArrays.array_arg`, into storage that is born
    there, `_built`: a later argument that throws while it is being prepared
    leaves the collector to end it) and ended in the `finally`
    (`CxxObjects.settle!`); a by-value
    return is built in the caller's buffer, read and ended
    (`CxxArrays.take!`); a `const&` return is read where the library keeps it
    (`CxxArrays.read`). A leaf vector of the right element type is passed
    where it is; any other is converted element by element (`_element`: an
    integer that does not fit is an `InexactError`, an enumerator is its
    integer). **`CxxArrays.is_object` says which `AbstractVector` is a C++
    object and not elements**: `CppVector` is one. A new wrapper type that is
    an `AbstractVector` over a C++ handle defines it, or its elements are
    copied into a temporary.
  - **What the position took still passes** (`array_arg`'s last two arms): by
    value what `CxxObjects.byvalue` takes, by reference what
    `JITManager.pointer_arg` takes with the position's own declared type.
  - **One spelling for the signature**: `_array_param_spelling` where no
    overload set disagrees (what it was, mostly `::Any`), `_array_strict`
    where one does (a vector of exactly the element type, a pointer, the held
    forms by size), in the loop and in `_integer_width_overloads`' prediction
    through its `array_param` predicate. So `f(std::vector<int>)` and
    `f(std::vector<double>)` are two methods told apart by `eltype`.
  - **An array takes no Julia vector where another overload of the name takes
    a vector of the same elements at that position as something else**
    (`_array_overload_positions`: a pointer to them, whose strict spelling
    names `AbstractVector{T}`; another array TYPE of one Julia vector type,
    compared through `_concrete_sig_type`). The vector goes to the pointer, as
    it did. The rule for text (`_text_overload_positions`), for the same
    reason. **The same array type at one position of two overloads is no
    disagreement**: clipper2's `Execute(…, Paths64&)` beside `Execute(…,
    PolyTree64&, Paths64&)`, and both take a Julia vector there. Flagged, as
    first written, they took none.
  - **An out-parameter is copied in, called, and copied back** (John,
    2026-12-07: "Have it continue with its recommendation.";
    `CxxArrays.array_inout`, `written!`, `settle!`, the body's `_rb_o<i>`).
    A non-`const` `std::vector<T>&` is built from the caller's `Vector`, and
    after the call the caller's own vector is resized and overwritten
    (`_write_back!`).
    - `written!` wraps the call's value, so it runs only when the call
      returned: a call that throws writes nothing back, and `settle!` in the
      `finally` ends the temporary either way.
    - Only a `Vector`, or a `Ref` of one, is written back. A range or a view
      is an `ArgumentError` saying to `collect` (`_refuse_out`): it cannot be
      resized. A `Vector` of another element type has the result converted to
      its own type FIRST, so a result that does not fit raises with the vector
      untouched.
    - One Julia vector at two such positions of one call is an
      `ArgumentError` before anything is built (`distinct_outputs`, the
      body's first statement, written only where a function has two): C++
      would see one object and the wrapper would pass two copies. The same
      vector at a `const&` and at an out position is allowed, and the function
      reads the copy made before the call.
    - What the position took still passes and is not copied (`array_inout`'s
      last arm: `pointer_arg` with the position's declared type).
    - **Where the function also returns an object built in the caller's
      buffer, the return is made a Julia value before the write-back**
      (`_placed_return`: the call and the `born!`, `take!` or `take_string!`
      are one expression, the argument of `written!`, inside the `try`).
      Written back first, a result that did not fit the caller's vector
      raised with the returned object never ended: 1063 bytes a call on the
      fixture's `widen`, measured with glibc's `mallinfo2`, which the probe
      now reads. A body with nothing written keeps its two statements, so no
      other wrapper's text moves. Anything else that can raise between the
      call and the return's `born!` has the same hole: `CxxFunctions.checked`
      (a kept Julia error) is in that position, by reading, and is not
      changed here.
  - **A return read through an address is read inside the call, before
    anything built for an argument ends** (2026-12-24, `_within_call`).
    `const std::string& pick(const std::string& a, …)` returns its argument,
    which from Julia is a temporary: read after the `finally`, the text or
    the elements were freed memory, with no error (5.0.0). One rule for every
    such return: a string, an array, a fixed array or any other container by
    `const&` (`_reference_body`), a `char*` (`_cstring_block`), and what is read
    from the bytes a call returns, a view of elements or of characters and a
    container of plain data (`_value_return`).
    - The order is: the call, a kept Julia error thrown (`checked`), the
      read, an array written back (`written!`), the temporaries ended. The
      read is under the same `GC.@preserve` as the call, so characters inside
      a view of a Julia string, or a tuple's own copy, are covered too.
    - **A new return kind that reads C++ memory gives `_within_call` its
      read as a block; nothing is read after `_with_strings`.** The block is
      an expression and never leaves the function (`return`), or the
      write-back is skipped. A new local a call is built from goes into
      `held`, and into `ends` if it is ended.
    - A call that builds nothing keeps its text.
    - What the wrapper does not read stays an address or a view: `<name>_ptr`,
      `<name>_struct`, a `const int&`, a `T&` or `T*` to a container. Into an
      argument made from a Julia value it is not good after the call; the caller
      passes an object that lasts (`std_string`).

    (`test_ref_returns.jl`, devtests `test_ref_returns_live.jl` on
    `test/ref_return_test`, whose types write over their memory when they end.)
  - **A function that reads a vector is not emitted beside its twin that
    writes it** (`_array_const_shadowed`: `f(const std::vector<T>&)` beside
    `f(std::vector<T>&)`, every other parameter equal). Both are one Julia
    signature; C++ gives a vector that is not `const` to the second, and a
    Julia vector is never `const`. The `T&&` rule's shape (`_rvalue_shadowed`),
    with a `wrap:` line counting them.
  - **The return type changed, and the object stays reachable**: a by-value
    return also has `<name>_held` (the old body: the `Owned` object), a
    `const&` return `<name>_ptr`, neither where the library has a function of
    that name (`library_function_names`).
  - A function with such a parameter or return takes its thunk even when
    `noexcept`, like one taking a `std::string`.
  - `ARRAY_PREAMBLE` is its own block, written only into a unit with an array
    row, and includes `<cstddef>` alone. **An array row's line leaves
    `<memory>` out** where a container's own header is among its headers (the
    header defines the allocator the name spells): under `-fstandalone-debug`
    `<memory>` brought `_Lock_policy` and its enumerators into the wrapper.
  - Not changed: a pointer to a vector takes what it took.
  - **The two functions are the design, not a way around the dialect.** The
    constructor from elements is an inline template member: a library has it
    only where one of its files instantiated it, and exports it only by its
    visibility. An op that built the temporary in the thunk would call the
    same compiled function, and the caller's call and result would be the
    same. Measured on the fixture (`.claude/arrays/bench_calls.jl` of the
    branch's worktree, AOT thunks): a 3-element Julia vector at a `const&`
    costs 120 to 150 ns against 25 for the object passed, which is what C++'s
    own by-value copy of the object costs (95 to 115); for a large vector the
    cost is the copy of the elements. Move it into the dialect only for
    something a caller would see.
  - Metadata without `ownership.arrays` wraps as it did: a package gets this
    on a rebuild.

  (`test_vectors.jl`, devtests `test_vectors_live.jl` on `test/vectors_test`,
  whose `vec::vector<int>`, `std::vector<bool>` and `std::vector<Token>` are
  the types that only look like an array of plain data.)
- **A container whose elements have no address is read by copying its values**
  (2026-12-25, `Builder/OwnershipValues.jl`, `Runtime/ContainerValues.jl`).
  `std::vector<bool>` is the first case and no code names it: going through one gives
  values or a stand-in for one, and neither `arrdata` nor `ctrwhere`, which say WHERE
  elements are, can describe it.
  - **The question is put in a unit of its own, and a "no" changes nothing**
    (`ask_values!`, `values_question`): of the types the compiler said are no array
    and no container, and of the classes inside one, each once. Only a yes marks the row
    `values` and brings `VALUES_PREAMBLE` into the library's unit. A new question about
    types already asked about goes the same way, or every library's bytes move.
  - It is a `container` row otherwise: the same plan, tree, positions, makers, members and
    dispatch, one part of the class `PART_VALUE`, and three functions of its own.
    **`VALUES_VERSION` is a number of the containers' series** (3), so that a RepliBuild
    without it refuses the row by its number; `CONTAINER_VERSION` stays 2 and the next
    change to either takes a number neither has used.
  - **`iterator_category` is not asked** (an iterator that gives no reference may not call
    itself a forward one); `size()` is, and a read that finds another number is an
    error. A stand-in class with no `value_type` named anywhere is refused: it is
    trivially copyable and points into the container.
  - It must be buildable from values, or a range that computes them would be one; and what
    was built is asked for its count and, where it keeps an order, its values
    (`val<T>::holds`): `insert(true)` on a set of indices compiles.
  - Beside a list of initial values or a view of elements, a `std::vector` of any kind
    takes the Julia vector, since those give way to it (`_taken_before_lists`): a container asks them only where
    its own key is no `vector<…>`. Each gave way to the other before, and neither took it.
  - Needs a rebuild. Metadata without such an entry wraps as it did.

  (`test_value_elements.jl`, devtests `test_value_elements_live.jl` on
  `test/value_elements_test`, whose `Plain`, `Countdown` and `Latch` only look like one.)
- **A fixed array is known by what it has, and is a Julia tuple** (2026-12-08,
  `OwnershipUnit.FIXED_PREAMBLE`, `CxxArrays.fixed_tuple`). A `std::array<T,
  N>` of plain data, as the element of a `std::vector`, where a function
  takes one by value, `const&`, `&&` or `&`, and where one returns one by
  value or `const&`.
  - **A name only nominates.** `FunctionGen.fixed_array_key` picks an
    `array<…>` at a parameter or a return; an array row whose key names one
    is `leaf_fixed`. The compiler states in an instantiation's name
    (`fixed_facts`, `fixed_leaf`) whether a value it makes at compile time
    has its first element at its own address (`data()`, else `[0]`) and says
    how many (`size()`), and whether the type's size and alignment are
    exactly those elements': then the count per level and the leaf. A class
    with one more member, `std::span` (its elements are elsewhere), a
    zero-length array, and anything in a C++11 unit (no constexpr `data()`
    or `[0]`) are none. A caller acts on the metadata's
    `ownership.fixed_arrays`, an array entry's `leaf.fixed` (`false`: asked,
    and none) and `not_fixed_arrays`, never on the key. The rows are for
    their facts alone (`fixed_only`, out of `types`).
  - **The Julia type is an `NTuple` per level around the leaf**
    (`_fixed_julia_type`): a scalar, `Bool`, `Ptr{Cvoid}`, an enum's
    integer, or a plain struct of this module of the compiler's size. A
    vector of them goes through `CxxArrays` unchanged: `_checked` takes any
    isbits leaf of the stated size, and `_element` converts a tuple element
    by element (`fixed_tuple`).
  - **A position takes a tuple or a `Ref` of one, beside what it took**, one
    spelling for value, `const&`, `&&` and `&` (`_fixed_param_spelling`), so
    twins that differ there stay one signature: by value `fixed_value`, by
    reference `fixed_arg` (a converted copy, or a `Ref` of exactly the type),
    written through `fixed_out` (a `Ref` of exactly the type, in place; a
    tuple or any other `Ref` is an `ArgumentError` naming the type). Such a
    function takes its thunk even when `noexcept`. Where two overloads take
    a tuple of as many elements of different types, each takes its own exact
    tuple (`_fixed_overload_positions`).
  - **One returned is its tuple** (`_fixed_return_wrapper_pair`, through
    the thunk): by value `Base.reinterpret` of the struct the call returns,
    which has to be a plain struct of this module of exactly the array's
    size; by `const&` `unsafe_load` of the address, a null address an error.
    What it returned before is `<name>_struct` and `<name>_ptr`, not
    written where the library has a function of that name. A struct the
    facts call a fixed array gets a `Base.convert` to its tuple and one
    from exactly that tuple back, by its bytes (`_fixed_convert_chunk`):
    the second is what a `Vector` of the struct at a rewritten
    `std::vector<std::array>&` needs (`CxxArrays._write_back!` converts the
    result to the vector's own type). Nothing reads its one field, whose name
    is the standard library's (`_M_elems`, `__elems_`). A member is still
    the struct's field (John's call).
  - **An element's name is matched modulo spaces and an integer literal
    suffix's case** (`_same_type_spelling`: `2ul`, `2UL`), except an
    `array<…>` element in metadata from before fixed arrays, matched as it
    was so that a re-wrap is byte for byte; its reason says to rebuild.
  - `FIXED_PREAMBLE` is a block of its own, written only into a unit with
    such a row; it compiles no function and includes `<cstddef>` alone.
    `FIXED_VERSION` is what its codes mean.
  - **What a question's body needs of the type stands in its declaration**
    (`decltype` in `fixed_count`, `fixed_first_by_*`; 2026-12-31): the element
    is asked too, and an error in a body is no substitution failure, so a class
    with `[0]` and no `size()` (`glm::vec`) refused the array around it. An
    array whose row did not compile is a `wrap:` line (`_unanswered_fixed`).
    (`test_array_of_class.jl`, devtests `test_array_of_class_live.jl`.)
  - Metadata without `fixed_arrays` wraps as it did: a package gets this on
    a rebuild.

  (`test_stdarray.jl`, devtests `test_stdarray_live.jl` on
  `test/stdarray_test`, whose `sa::array<double, 2>` holds one more than it
  counts.)
- **A view of elements is an array's row that owns nothing, and a Julia vector's own
  memory goes behind it** (2026-12-23, `OwnershipViews.jl`, `CxxViews`, `ViewsCpp.jl`). A
  `std::span<T>`, abseil's `Span<T>`, a library's own, by value, by `const&` or by `&&`;
  returned by value it is a `Vector` copy, the view under `<name>_struct`.
  - **A name or a declaration only nominates** (`FunctionGen.element_view_key`): `span<…>`,
    or a record with a public constructor from a pointer, `data()`, `size()` and a pointer
    among its members (one with its elements inside it is no view). A view of characters is
    `text_view_key`'s, first. The compiler's `ARR_VIEW` decides (`_elem_view_refusal!`): a class
    that owns its elements has every declaration a view has. A key some function crosses
    through an address (`by_value`) is not asked, nor a class with `begin()` and `end()`
    whose `pass` fact is not `value` (Jolt's `Array`): that is a container's
    (`_elem_view_nominee`), and a row has one kind.
  - **The row is an `array` row** (`elem_view`), the same two functions and `ARRAY_VERSION`; its
    entry is moved from `arrays` to `ownership.element_views` (`file_elem_view!`), so nothing that
    reads `arrays` meets a view. A wrap refuses another version through `_array_plan_of`.
  - **Viewed where it is only when Julia can say it is one block of exactly `T`**
    (`CxxViews._block`: `Vector`, `Memory`, a contiguous view of one; never any `DenseArray`: a
    GPU array and a string's `codeunits` are). Else a converted copy, or an `ArgumentError`
    where the library writes through the view (`ARR_WRITES`). Nothing is ended.
  - **The length of a `span<T, N>` is checked in Julia** (`_view_extent`, from the name): its
    constructor is undefined for another count, and libstdc++ aborts on one in an
    unoptimized build.
  - **It crosses as a list does, and is spelled as one** (`_list_param_spelling`,
    `_list_overload_positions`, without the tuple), and it gives way to a list, an array, a
    container and a pointer to the same elements. A position that a container or an input
    stream shares with it is told so (`_elem_view_taken`, `_takes_text_or_bytes`).
  - Metadata without `element_views` wraps as it did: a package gets this on a rebuild.

  (`test_element_views.jl`, devtests `test_element_views_live.jl` on
  `test/element_views_test`, whose `Owner` and `Inline4` only look like a view.)
- **Which C++ type is a `std::complex` has one answer, `_complex_julia_type`**
  (2026-12-25, `Wrapper/Cpp/ComplexCpp.jl`): the full name the compiler states
  for an element, or a record's own scope and name in the DWARF, and the size of
  two reals, whose layout the C++ standard fixes. Lists, arrays, views,
  containers, parameters and members ask it; no second rule.
  - **A wrapper's struct that is a Julia type's bytes says so with
    `CxxArrays.twin`**, beside its `convert`s: `ComplexF64` for a
    `std::complex`, the tuple for a `std::array`. `setmember!`, a writable view
    and an array's elements read it. A new such struct gets the three lines.
  - **What a function returns stays the struct.** Where the module has no struct
    for the element (`f(const std::vector<std::complex<double>>&)` alone), the
    array's plan is `given_only`: parameters take Julia's numbers, and every
    reader of a RETURN asks `_array_read`, never `_array_of`.
  - A scalar one goes through the fixed array's path (`_fixed_param`), and takes
    a number only where no sibling could: `_complex_overload_positions` answers
    `:none` beside anything but a real number or another `std::complex`. A
    vector of them goes on going to a `void*`, a `double _Complex*` or a
    `std::list` of them beside it (`_number_overload_positions`, asked once
    `container_overloads` is known).
  - A `std::array` only a member names is a row of facts (`:fixed`,
    `member_only`: `RB_OWN_SEEN_ROW` and the facts on one line), filed in
    `ownership.members.types` and never in `fixed_arrays`. One the module has
    no struct for reads as bytes and is written from its tuple
    (`CxxMembers.Bytes`).
  - The members need a rebuild; the rest is a re-wrap.

  (`test_complex_members.jl`, devtests `test_complex_members_live.jl` on
  `test/complex_members_test`.)
- **A pair or a tuple is made element by element where the compiler says each is,
  never by a field's name and never by its bytes** (2026-12-25,
  `Builder/OwnershipTuples.jl`, `Runtime/CxxTuples.jl`,
  `Wrapper/Cpp/TuplesCpp.jl`). A `std::pair` of plain data takes a `Pair` or a
  tuple of two, a `std::tuple` a tuple, by value and by any reference.
  - **A name only nominates** (`OwnershipUnit.tuple_key`). A `tuple` row states
    facts and compiles nothing: `tup_facts` has each element's offset, asked of a
    value the compiler makes at compile time. Its key is never a type's
    (`tuple `, `member tuple `), so the row a crossing gave the type is not
    touched. C++ copies one as its bytes where it is trivially
    copy-constructible: neither standard type is trivially copyable, and
    libstdc++'s tuple is passed by address.
  - **It has no `CxxArrays.twin`**: a `Tuple`'s bytes are another order. The
    struct says `CxxTuples.layout`, and whatever takes a struct's Julia value
    asks that too (`CxxMembers._value`).
  - A written one is copied in and back (`CxxTuples.Out`, one of `out_syms`),
    into the `Ref`'s own type, once the call has returned.
  - **A position takes a value only as `_tuple_positions` leaves it**, asked of
    every argument as it is spelled without them (`spellings`), after which the
    overload question is asked again. A new kind of position that takes a Julia
    tuple in a way its strict spelling does not say is added to `tuples_at` there.
  - `TUPLE_VERSION` and `CxxTuples.CONVENTION` are one number, refused by name at
    wrap outside `SERVED`. Metadata without `ownership.tuples` wraps as it did:
    a package gets this on a rebuild.

  (`test_tuples.jl`, devtests `test_tuples_live.jl` on `test/tuples_test`, whose
  `tp::pair`, `tp::tuple` and `std::tuple<int&, int&>` only look like one.)
- **A list of initial values is known by what it has, and the object says
  which of its two words is which** (2026-12-23, `OwnershipUnit.LIST_PREAMBLE`,
  `CxxArrays.list_arg`). A `std::initializer_list<T>` taken by value, by
  `const&` or by `&&` takes a Julia vector or tuple.
  - **A name only nominates.** `FunctionGen.list_key` picks an
    `initializer_list<…>` in those positions; the compiler states in an
    instantiation's name (`list_facts`, `list_elem`) whether the type is one
    (`begin()` of a const one gives a pointer to const, `size()` a count, made
    from nothing, trivially copyable, exactly two words) and what its element
    is. A caller acts on the metadata's `ownership.lists`; a type the compiler
    refused is in `not_lists`. A name signatures spell in two scopes (the DWARF
    gives none) is two types under one key, and neither is asked about.
  - **`replibuild_own_listmake_<n>` writes the words and asks**: `begin()` has
    to be that pointer and `size()` that count, else the other order, else
    status 2 and an error with nothing called. Never write a list in Julia, and
    never assume libstdc++'s order: no one outside that function knows it.
  - **The elements are a block Julia holds for the call** (`ListArg`), always a
    copy, never the caller's memory: plain values (`CxxArrays._element`),
    strings built in place by the row's `string_symbol`, or copies made in place
    by the type's copy function (`CxxObjects.copy_into!`, which takes what
    `byvalue` takes), or the two words of a made inner list, whose own block
    `ListArg.inner` holds (any depth, ragged). Never build one elsewhere and move its bytes in. Each
    is ended once: by `list_end!` in the `finally`, at once when a later
    element cannot be made, by the finalizer when no call was made.
  - **What a list holds is nominated with it** (`nominate_elements!`): the
    string, the inner list, or the class (`FunctionGen.list_class_element`).
    A class nothing crosses by value is a `list_elem` row, filed in
    `ownership.elements` and never in `types`: `types` decides what every
    other position holds and takes, and a list changes none of those. Only
    `_list_plan` reads `elements`. Plain data and what C++ cannot copy get no
    entry. An element is refused on `copy` before anything else is asked: a
    class that deletes its copy constructor can still be trivially copyable.
  - **An element's entry in `types` or `elements` is found by name and believed
    only where its size, alignment and ending are what the compiler said of
    the list's element** (`_list_plan`). A list of `basic_string<char, …>` gives
    the string a `string` row of its own, named by the list's spelling, so
    lists of strings use no symbol of the C++ runtime.
  - **How a position is spelled is decided against every sibling overload**
    (`_list_overload_positions`, one answer for the loop and the prediction,
    arguments counted with the receiver). No vector where a sibling takes any
    (an array type, whatever its elements, since it converts; a `void*`; a
    pointer to pointers) or takes one of the list's own elements
    (`_pointer_vector_types`); a vector of exactly the element's type where a
    sibling takes vectors of another; no tuple beside a `std::array`; beside
    another list each takes exactly its own, and neither where Julia sees one
    element type. A new kind of position that takes a Julia vector or tuple is
    added to that function's questions.
  - A function with such a parameter takes its thunk even when `noexcept`.
    `LIST_VERSION` and `CxxArrays.LIST_CONVENTION` are one number, refused by
    name at wrap outside `LIST_SERVED`. `LIST_PREAMBLE` is its own block, in a
    unit with such a row only, and includes `<cstddef>` alone; the row leaves
    `<memory>` out as an array's does.
  - Metadata without `ownership.lists` wraps as it did: a package gets this
    on a rebuild.

  (`test_init_list.jl`, devtests `test_init_list_live.jl` on
  `test/init_list_test`.)
- **A standard stream by reference takes a Julia `IO`, through a string
  stream the build's functions make and end** (2026-12-23, `CxxStreams`,
  `OwnershipUnit.STREAM_PREAMBLE`, `Wrapper/Cpp/StreamsCpp.jl`). `std::ostream&`
  takes an `IO`; `std::istream&` an `IO`, a string or bytes.
  - **A name nominates, the function's own spelling is the key, and the
    compiler decides.** The DWARF gives `lk::basic_ostream<char>` and
    `std::ostream` one bare name, so `OwnershipUnit.stream_keys` files a
    position under the type its DEMANGLED name spells; with C linkage, under
    the scope a definition was read in, else `std::`. The build and the
    generator ask that one function. `strm<T>` does something only for the two
    standard types; every other type is in `ownership.not_streams` with why.
  - A `stream` row has five functions of its own (`STREAM_HELPERS`) and none of
    the three other rows have; its key starts with `stream `, so it is never a
    type's. Naming either standard stream gives both a row: a module makes
    lasting ones of both.
  - **`STREAM_VERSION` and `CxxStreams.CONVENTION` are one number.** Only
    addresses and counts cross: no `std::string`, no callback, no layout or
    size of a stream in Julia.
  - The block includes `<sstream>`, and only a unit with a row has it. Measured
    under `-fstandalone-debug` on a library that does not include it: the
    wrapper gains the makers and constants and no type, enumerator or export;
    the metadata gains `typedef_table` entries. The live test holds the first.
  - **Written back once the call has RETURNED** (`written!` around the call,
    outside `CxxFunctions.checked`), ended in the `finally`. A return built in
    the caller's buffer is made a Julia value first (`_placed_return`): an `IO`
    may refuse the write. A returned address that is the temporary's is the
    caller's `IO` (`returned`), never the address, returned by reference or by
    pointer (`std::ostream*`).
  - **The position is a `Union`, never `::Any`** (`_stream_param_spelling`, in
    the loop and the prediction): it always was `Ref{P}`, a method of its own
    beside a `const char*`'s `::Any`; as `::Any` the two would be one signature
    and the sibling, spelled strictly, would lose what it took (a `Symbol`).
    Text and bytes only where no sibling of the name and arity takes text,
    bytes or a `void*` there, or has its receiver there
    (`_stream_text_positions`).
  - **A constructor takes no temporary** (`_is_stream_keeping_constructor`:
    its own wrapper, a default-argument row, a `new` row and so
    `Managed<X>(io)`, an inherited one). One that takes a stream nearly always
    keeps it, and C++ gives no sign (no deleted twin, as for a string), so the
    body's first line is `CxxStreams.kept_output` / `kept_input`: an
    `ArgumentError`, out of line, for what `stream_arg` would make a temporary
    for. The signature does not move. Any OTHER function that keeps the stream
    is still given a temporary; the docstring and the manual say to pass
    `std_ostringstream()` / `std_istringstream(x)`.
  - **A string stream's own class** (`std::ostringstream&`,
    `std::istringstream&`, `const` too) is a row of its own (`STRING_STREAMS`,
    `STRING_STREAM_PREAMBLE`, in a unit with such a row only): the same five
    functions and convention, with `base` the string stream itself, so the
    compiler gives its address and a stream made by either row passes at both
    (`CxxStreams._address_as`). Its positions are decided after the overloads
    beside them are known (`_string_stream_positions`, `_positions_taking_more`):
    an `IO` and the lasting stream, the lasting stream alone (`lasting`,
    `lasting_arg`), or what it was. A `const std::ostringstream&` is always the
    second.
  - Metadata without `ownership.streams` wraps as it did: a rebuild.

  (`test_streams.jl`, `test_taken_refs.jl`, devtests `test_streams_live.jl` on
  `test/streams_test`, `test_taken_refs_live.jl` on `test/taken_refs_test`.)
- **Any other container is known by what it has, and is a Julia collection**
  (2026-12-23, `Builder/OwnershipContainers.jl`, `Runtime/CxxContainers.jl`,
  `Wrapper/Cpp/ContainersCpp.jl`; the design is `docs/updates/CONTAINER_MAPPING.md`).
  A map is a `Dict`, a set a `Set`, a sequence and the `multi` forms a `Vector`, an
  optional a value or `nothing`, a variant the value it holds; a `std::vector` of
  what is not plain data is one of these too.
  - **No container has a rule of its own.** A name, or a library class's own
    declarations (`FunctionGen.container_key`), nominates; the compiler states the
    kind and what each part is (`ctr_facts`, `ctr_types`). A type that needs a line
    in `src/` naming it is a question the unit does not ask yet: ask it there.
  - **What is inside a container is never read off a spelling.** The unit is
    compiled, `add_parts!` gives each part the compiler named a row
    (`ctr_part<k, …>`), and it is compiled again, to any depth. An `array` row whose
    elements are neither plain data nor text becomes a `container` row there.
  - **Three functions per type, and no layout anywhere**: `ctrwhere` writes the
    elements' addresses (a part that is text: where its characters are and how
    many), `ctrmake` builds one from columns of elements, `ctrassign` assigns one.
    A built object is asked how many it holds: a set or map that found two equal
    is ended, and the call not made.
  - **One C call per level.** Text, plain data and a map's two parts come with the
    level that holds them. A part that would need a call per element is a new kind
    of word in `ctr_out`, not a loop of calls. A level of plain contiguous data
    stays `CxxArrays`'.
  - **`CxxContainers.read(J, shape, p)` is the one reader**, wherever the address
    comes from; `assign!` the one writer. The members step uses both. The type `J`
    a call names has the tree's form: `Opt{J}` and `OneOf{T}` stand for a union,
    since a `Union` cannot say which part `nothing` belongs to.
  - **A library's own class is one only where it can be built from its elements**
    (`_container_node`): one that also iterates (a scene, a document) stays what it
    is. A type that is its own element is none.
  - **A plan has an array plan's fields** (`_container_plan`), so `_array_of`,
    `_array_reads`, `_array_writes` and the twin rules serve both; what differs asks
    `_is_container`. The text of a body and of a return is ContainersCpp's.
  - **An object that is an element is a held copy** (`Owned`), with the kind the
    type has where a function returns it, found by name in `ownership.types`.
    `_construct!` ends every element it built, whether C++ took it or not.
  - **A position is `::Any` where no other function has its name and as many
    arguments, and keeps what it was everywhere else** (`_container_overload_positions`).
    An `Any` stays `Any` at a strict position unless the sibling is a container too
    (`_container_strict`): narrowed, a pointer that reached it reached nothing. A
    container gives way to anything that took the value (`_container_beside`), and
    beside a sibling it takes its own form alone (`CxxContainers.formed`): any
    iterable would be converted for whichever overload dispatch left it to.
    `test_containers.jl` asks Julia for every kind of argument, before and after.
  - **Between two sequences the element types pick, an array (`CxxArrays`) and a
    container alike** (2026-12-24, `_types_meet`, `:apart`): a sequence gives way to a
    `std::vector` only where one value may be of both. An array whose vector goes to
    a pointer takes its own objects alone there (`_array_objects`). A type that owns
    an object (`Managed<X>`) is an element wherever a held one is
    (`_ContainerContext.owners`).
  - **What does not say which overload it is for calls neither**
    (`_container_overlap_stubs`, `_undecided_vectors`; one refusal naming them): an
    untyped pointer beside an array or a container, bare bytes of a size both have, a
    vector whose element type could hold either's elements (`Any[]`). An object Julia
    holds does say: `CxxObjects.overload` reads the C++ type it was built as and the
    stub calls that one. A new position of either kind files its `_ArgumentKind`.
  - **A position that is `::Any` now and named its type before refuses what it had no
    method for** (`CxxContainers.given`, the type it took as `took`).
    `JITManager.pointer_arg` takes a `Ref` of any plain data, and `Ref(5)` read as a
    `std::optional<int>` is a wrong value with no error; a `Ref` of a value is the
    value (what a caller wrote around the returned struct).
  - **Beside a stream** (one body): containers are built before the stream, whose
    input `IO` is read to its end when it is made, so a refused element leaves it
    unread; both are written back only when the call returned, the container first.
    At one position of two overloads, a container that a string or a vector may be a
    value of takes text and bytes from an input stream
    (`_container_takes_vectors_or_text`): the `IO` alone is the stream's.
  - **A `std::variant` of plain data by value** (`variant<int, double>`) crosses as
    the toolchain record it is, in registers or memory by its laid-out members (the
    JLCS invariant on toolchain records); a parameter's object is one `ctrmake`
    built, and a return is read by `ctrwhere`, never by its layout.
  - **The unit must not instantiate a ref-qualified member of a `std` class**
    (`std::optional::operator*`): `_is_stdlib_internal` does not know the
    `_ZNKRSt` prefix and the wrapper bound it as the library's. `ctr_optional` asks
    `operator->` first.
  - `CONTAINER_VERSION` and `CxxContainers.CONVENTION` are one number, refused by
    name at wrap outside `SERVED`. `CONTAINER_PREAMBLE` is in a unit with such a row
    only, and includes `<iterator>` beside `<cstddef>`: whether an iterator can be
    walked twice is `std::forward_iterator_tag`'s to say.
  - An enum element is the wrapper's enum, in a `std::vector` as here
    (`_enum_julia_name`); integers still go in, and out into a `Vector` of them. A
    strict position takes both unless a sibling has the integers (`plan.integers`).
  - Metadata without `ownership.containers` wraps as it did: a package gets this on
    a rebuild.

  (`test_containers.jl`, devtests `test_containers_live.jl` on `test/containers_test`,
  whose `Table`, `IdSet` and `Maybe` are the library's own, and `NoEnd`, `Once` and
  `Scene` only look like one; `test_container_overloads_live.jl`.)
- **One struct-ABI rule set per convention, chosen by the host, in two places
  that must agree.** `RepliBuild.host_record_abi()` (`:sysv`, `:win64`,
  `:aapcs64`) is the one place Julia reads the host; every classifier takes it
  as `abi`, and `generate_jlcs_ir` / `generate_function_thunks` take it too, so
  a test generates another host's module here. `AbiTarget` / `kHostAbi` in
  `JLCSPasses.cpp` is the C++ twin (`#error` for any other host, by name). A
  module states ONE convention's facts: `sysv_args`/`sysv_ret`, or
  `aapcs64_args`/`aapcs64_ret` for an AArch64 host (`record_statement`,
  `record_statement_attrs`); the dialect reads its target's and falls back to
  the body. The probe seams (`jlcs_probe_sysv_call_shapes`,
  `jlcs_probe_aapcs64_call_shapes`) run the real `buildCallShape` under an
  explicit target on any host; `-DJLCS_FORCE_ABI_WIN64` / `_AAPCS64` (CMake
  options) build another host's LOWERING for inspection, never over the
  working libJLCS.
- **AAPCS64 (Linux AArch64)** (`ir_gen/AAPCS64RecordABI.jl`,
  `classifyAAPCS64Struct`; rules read off clang 23): an HFA (at most four
  leaves of one floating type, no padding, nested records and arrays
  flattened, a union's members once per position, empty bases skipped) goes
  in floating registers at ANY size; otherwise 16 bytes or less in general
  registers, `i128` (an even pair) when the alignment is 16, where an
  ARGUMENT reads the unadjusted alignment (members' and nested records' own,
  never the record's own `aligned`: `_sysv_record_align(…; own = false)`) and
  a RETURN the adjusted one, a return of 8 bytes or less `iN` of its size;
  over 16 bytes a pointer to a copy with no `byval`, or sret. Field alignment
  never matters. The coerced block is ONE `regs` entry (`i64`, `[2 x i64]`,
  `i128`, `iN`, `[N x fT]`), stored and reloaded through a 16-aligned slot:
  an array or `i128` keeps the backend's registers consecutive where a
  literal struct would not, and the backend spills a block whole, so the SysV
  register-count demotion stays SysV's. A C++ empty record is one `i64` in
  and nothing out (`by_value_crossing`'s `ret`). A record holding a SIMD
  vector is refused (HVA not modelled). `long double` is
  `C_LONG_DOUBLE_MLIR` (`f128` there). GeneratorC: `_c_class_window` (16 / 64
  / 0) replaces the literal 16 of the register-window refusals;
  `_c_return_in_memory` is never `true` on AAPCS64 (an HFA over 16 bytes
  returns in registers; Julia's lowering decides from the stand-in's fields);
  `_c_register_pair_misplaced` is its one trap. **RuntimeDyld on AArch64 ELF
  needs `setAutoClaimResponsibilityForObjectSymbols`** (`JlcsJIT.cpp`): the
  `.eh_frame` personality goes through a per-object `DW.ref.__gxx_personality_v0`
  slot the MC layer emits after the IR layer listed the symbols, and unclaimed
  it is "Symbols not found" for every thunk of the library (first arm64 run,
  2026-11-09). **A hidden return pointer needs `llvm.sret` there**: AArch64's
  indirect result register is x8, not the first argument register, so the
  generator states a pass-by-reference record's slot (`sret:<bytes>`) and
  `buildCallShape` stamps the attribute on it and on its own sret slots,
  under AAPCS64 alone (x86-64 IR unchanged; `Ticket` came back as garbage). (`test_aapcs64_record_abi.jl`, devtests
  `test_aapcs64_abi_spec.jl` against clang's aarch64 IR.) **Nothing runs on
  AArch64 since 2026-12-11**: John took the three AArch64 cells out of CI
  (`test.yml`'s two, `tier2-linux.yml`'s one) as compute not worth spending.
  The two test files above still run on x86-64, through the `abi` argument
  and the dialect's probe seam; the lowering on a real AArch64 machine, the
  JIT fixes and the Rust front end there are unverified from that date. The
  host is shelved since 2026-12-19 (Hosts): to run it again, add
  `ubuntu-24.04-arm` back to both workflows' matrices and move its verdict
  in `host_support` and its row in the manual with them.
- **A 16-byte vector is (SSE, SSEUP) and merges like any class** (2026-11-16,
  the `:vec16` leaf). The classifier refused any record holding one as "one
  SSE register no call statement states", which is true of a vector alone.
  In a union the merge decides, and clang agrees: beside the array of its
  lanes (Jolt's `Vec3`: `union { __m128; float[4]; }`) SSEUP against SSE is
  SSE, so (SSE, SSE), two registers, `{ double, double }` in clang's IR;
  beside integers (`UVec4`) it is (INTEGER, INTEGER). Both are `regs:`
  statements the dialect already acts on, and about 1,000 Jolt functions
  were traps for nothing. Only where (SSE, SSEUP) survives the merge (a
  vector alone, or beside a member covering one eightbyte) is the record one
  XMM register and `:unstated`. Read what clang emits for the shape before
  believing a description of it: the Hub's report said "one SSE register".
  AAPCS64 refuses a `:vec16` leaf as it did `:unstated`.
  (`test_sysv_abi_oracle.jl`, devtests `test_simd_union_live.jl`.)
- **A record's SysV class comes from its DWARF facts, never from the body it
  crosses as.** `FunctionGen.sysv_record_abi` (`ir_gen/SysVRecordABI.jl`)
  classifies members at their offsets, bitfields by bit range, nested records
  and unions recursively, `long double` as X87, `_Complex` as two halves,
  `__int128` as two INTEGER eightbytes, with the record's alignment from
  `DW_AT_alignment` or its members'; the generator states the verdict on every
  `ffe_call`/`try_call` (`sysv_args`, one per operand, and `sysv_ret`:
  `mem:<align>`, `regs:int,sse`, `regs:none,sse`, `ignore`) and
  `buildCallShape` acts on it under the SysV target. A body cannot carry these
  facts: StructGen's pad arrays are bytes, a tiled body spells a nested record
  or a union as bytes, a bitfield sits in its unit's whole type, and no body
  is aligned above 8. `classifySysVStruct` (the body reading) stays only for
  IR with no statement, which is hand-written test IR. Register-class records
  coerce one scalar per eightbyte; MEMORY-class by-value args use alloca +
  `llvm.byval(T)` **on the call site and the declaration**, at the stated
  alignment. `ffe_call`/`try_call` share one `buildCallShape`. Win64 is a
  separate `classifyWin64Struct` behind `AbiTarget` and never reads the
  statement. A `long double` record returned by value is refused on SysV
  (`sysv_trap_reason`: st0), so is a record of 16 bytes or less whose
  member kinds DWARF does not settle; `thunk_crossings` reports both as
  `abi_trap`, which GeneratorCpp explains apart from a missing layout. A
  `long double` or `__float128` scalar by value is `:opaque` like an untypable
  record, and `thunk_crossings` keeps it apart as `scalar_trap`, by position
  (`UNHELD_FLOAT_SCALARS`, `_thunk_trap_msg`): explained as a missing layout,
  it sent users to `-fstandalone-debug` (`test_unheld_float_traps.jl`).
  A member's or base's spelling loses only the qualifiers of the type itself
  (`_sysv_norm`): a `const` inside template arguments is part of the name
  (`Ptr<const double>`, Eigen's `TransposeImpl<const M, Dense>`), and cut
  there it named no record and refused the holder (2026-12-12; a re-wrap).
  **A declarator is read outside the template arguments there too**
  (2026-12-31, `_sysv_array`, `_sysv_type_leaves!`, both through
  `_outside_template_args`). A `(` anywhere made a spelling no array, and an
  enumerator argument is spelled as a cast, so `vec<4, float,
  (glm::qualifier)0>[4]`, every GLM matrix, was no type at all: refused at 16
  bytes or less, and `mem:8` where a SIMD member aligns it to 16 (a value from
  the wrong stack slot, a misaligned return buffer). `Slot<int (*)(int)>` by
  value was read as the pointer in its arguments, and `function_ptr(…)*[2]`
  as one pointer there and in the thunk's body (`map_cpp_type`), both with no
  error. A member that cannot be read costs a record over 16 bytes its
  alignment silently, so a new spelling is checked there, not only at 16 or
  less.
  (`test_sysv_record_abi.jl`, `test_sysv_live.jl`, devtests
  `test_const_tmplarg_records_live.jl`, `test_tmplarg_array_live.jl`.)
- **`test_sysv_abi_oracle.jl` diffs the SysV classification against LLVM's ABI
  library** (`llvm/ABI`, LLVM 23+; skips elsewhere). `jlcs_probe_sysv_call_shapes`
  and `jlcs_abi_oracle_sysv` are test seams: nothing on the JIT or wrap path
  calls them, and the oracle must stay optional so libJLCS builds against 22. CMake takes the component from `libLLVMABI.a` where one exists, else
  link-probes the LLVM dylib for it (Arch ships only the dylib, and it carries
  `llvm::abi`); a dylib without it means the test skips, never a build error.
  Every disagreement fails; `SAO_CURATED` says `:trap` only where the
  refusal is the right answer (the `long double` return). A change to the
  classification that moves a verdict must move that table and
  `test_sysv_live.jl`'s expectations in the same change. `thunk_crossings` asks
  `sysv_trap_reason` for the host's ABI, so a module generated on Windows keeps
  records a SysV host refuses; the test applies the SysV answer.
  (`test_struct_abi.jl`: only a system-clang callee catches a mismatch, because
  self-JIT'd callees share the bug. `gap_probe` is the discriminating case.)
- **Emitted struct size must equal DWARF `byte_size`.** StructGen lays members out at
  DWARF offsets with explicit padding (`_apply_dwarf_layout`). When natural alignment
  cannot place them (packed, `#pragma pack`), the body is PACKED with explicit pads
  (`_packed_dwarf_layout`), so the classifier sees the misaligned field. That check
  measures each member as the body emits it: an alias `!Struct_X` has X's alignment,
  not the 1 of its bytes, or a `#pragma pack` body comes out unpacked (abi_fuzz X8).
  Only what no body can model (overlaps, unmeasurable members) degrades to an opaque
  `byte_size` region — never to the wrong size, which smashes the sret buffer.
  A member's type is spelled by `StructGen._member_mlir_type`, never `map_cpp_type`
  directly: that answers `!llvm.ptr` for a template spelling (`Vec<int, 3>`,
  `pair<int*, int>`), and every record holding one shrank. A tiled body
  (`is_struct_packed`) is measured too: emitted members that do not add up to
  `byte_size` fall to the offset-driven layout (`_apply_dwarf_layout`), since a
  member spelled to the wrong type tiles by its DWARF size and was returned short.
  A synthetic fixture that sizes `long` at 8 is LP64-only: `long` is i32 on Win64,
  so the measurement re-lays it out there (Windows CI, PR #72); size 8 is `long long`.
  To check a StructGen change for that without Windows, rebind
  `RepliBuild.C_LONG_MLIR` to `"i32"` with `Core.eval` and run the file.
  (`test_struct_layout.jl`, `test_packed_layout.jl`, `test_thunk_byte_regions.jl`,
  `test_template_members.jl`, `test_toolchain_records.jl`.)
- **The Julia struct IS the C layout.** GeneratorCpp proves each struct's fields
  against DWARF (`_prove_julia_layout`) and emits a C-layout byte blob when they
  cannot reproduce it; GeneratorC does the same (`_resolve_exact_layout`). So the thunk
  reads a Julia value at DWARF offsets (`_dwarf_member_offsets`), never at offsets
  derived from alignment rules. A bitfield has no DWARF byte offset, so it is read
  where the tiled body puts it. `is_struct_packed` (member sizes summing to
  `byte_size`) admits a tiled body only when every member and every bitfield's bits
  sit where the tiling says: Itanium can sum without tiling (abi_fuzz X9,
  `test_thunk_byte_regions.jl`). A named union is `mutable`, so it embeds as a pointer;
  any struct holding one is a blob, checked by type: an 8-byte union at an aligned
  offset fits the proof's pointer measure. In GeneratorCpp a field takes a type only when
  the proof can measure it and it has the member's DWARF size (`_member_field`);
  otherwise the field is the member's bytes. A member with no offset (a static,
  `__clang_vtable`) is not a field. A forward declaration never reuses an emitted
  enum's name: Julia 1.12 lets `struct X end` replace `@enum X`.
- **A named union or bitfield record moves by value only through its bytes.** Both
  are a `mutable struct` whose one field is the C bytes.
  - `_invoke_call` allocates one for a Tier 2 sret return. `Ref{T}()` is an
    undefined reference for a mutable `T` (abi_fuzz X1).
  - An accessor builds one from bytes (`jl_byte_records`), never with
    `unsafe_load(Ptr{T})`, which reads C's bytes as a reference (X5).
  - A bitfield accessor gathers exactly the bytes the field spans, into an integer
    wide enough for them (X6).
  - **A C++ byte blob's getter reads through a `Ref` it holds and preserves**
    (`buf = Ref(getfield(x, :_data)); GC.@preserve buf …`, as the setter
    does; 2026-11-29). It read `pointer_from_objref(Ref(x._data))` under
    `GC.@preserve x`, which preserves nothing the pointer points into, and
    `x._data` is a call of the same `getproperty`, which infers as a Union
    once a member is a mutable record. Compiled code then read a dead stack
    slot: box2d's `b2ClipVertex.v` was garbage from any function on Julia
    1.13 and 1.14 and right at top level, where every check had run. Any
    `pointer_from_objref` a generator writes is of a local it preserves, and
    a check of an accessor calls it from a compiled function. A bitfield
    record's getter for a plain member reads the same way: it read
    `pointer(collect(s._data))`, an array nothing held once `pointer` had
    returned. The same goes for `pointer` of anything a generated body makes:
    bind it, and load under `GC.@preserve` of that binding.

  (`test_cpp_mutable_records.jl`, devtests `test_identifier_names_live.jl`.)
- `!jlcs.c_struct` must never appear inside an `!llvm.struct` body; inline the literal.
- `jlcs.marshal_arg`'s `memberTypes` are the packed body's own fields, read off
  that type. Spelled from the C types, a record, enum or array-of-records member
  does not type-check, and the module fails to translate, taking every thunk in
  the library with it (`test_jlcs_producers.jl` §H).
- **A by-value record crosses a thunk with its layout, as nothing, by address, or not
  at all.** Nothing means an empty class, which SysV gives no class. By address means
  DWARF `DW_CC_pass_by_reference`, and such a return goes through the caller's
  buffer (above), first argument, before `this`. Not at all means an ABI trap on the
  Julia side.
  `FunctionGen.by_value_crossing` is the one verdict; the thunk generator and
  GeneratorCpp both act on it. `record_abi` in metadata carries the DWARF facts. A
  record must never fall to `!llvm.ptr`: that is how empty classes, declared-only
  types, `string_view` and every template spelling were mis-passed. **A `*` or
  `&` inside template arguments is not the type's declarator**: every test for a
  pointer, reference, function or array spelling reads
  `FunctionGen._outside_template_args(t)` (`_table_entry`, `_sysv_record_of`,
  `is_ccall_safe`), because `pair<key_value_pair *, bool>` and `result<T &, E>`
  classed as pointers returned a 16-byte record in a register, which on Win64
  lacks its hidden pointer (Boost.JSON `object::emplace`, access violation,
  2026-11-01). The converse holds for the thunk's return type: a `*` or `&`
  on the type itself makes the return `!llvm.ptr`, whatever it points at, and
  the STL-size fallback in `generate_function_thunks` never measures the
  container behind a reference (`path::native()` returned a stack slot).
  (`test_by_value_crossing.jl`, `test_cpp_return_resolution.jl`.)
  **The build reads the name the same way** (2026-11-23,
  `Compiler._by_value_record_name`): it decides which records get
  `record_abi` facts, and it read the declarator characters over the whole
  spelling, so `unique_ptr<int[], default_delete<int[]>>`, `vector<Node *>`,
  `function<int (int)>` and an empty `Tag<int *>` had none. With no `pass`
  fact a `std::unique_ptr<int[]>` was returned as eight bytes in a register
  while the callee wrote through the first argument register, and a class
  with a destructor (`Holder<int *>`) was returned and passed in registers.
  Needs a rebuild.
  (`test_template_arg_records.jl`, devtests
  `test_template_arg_records_live.jl`.)
  **So does the plain-call path's return** (2026-12-11,
  `_aggregate_return_spelling`, both generators and the varargs trap): it
  asked `contains(c_type, "*")`, so a `noexcept` member returning
  `std::vector<T>::iterator` (`__normal_iterator<T *, …>`, laid out) was
  neither a struct return nor a trap, the `ccall` declared `Any`, and the
  wrap refused the module (toml++). Reaches a package on a re-wrap.
  (`test_iterator_returns.jl`, devtests `test_iterator_returns_live.jl`.)
- **A record C++ takes by value through the caller's object's address, with
  no layout here, is a pointer position** (2026-11-23,
  `FunctionGen.takes_object_address`: `:indirect` and no table entry, a
  `std::function` by value). The thunk's slot holds the object's address, so
  GeneratorCpp spells the position as a pointer (`_by_address_ctype`, in the
  loop and in `_integer_width_overloads`' prediction through its
  `object_address` predicate) and converts the argument with
  `pointer_arg(Ptr{Opaque}, x)`. Spelled by its own name the position took
  only a value of the empty struct that name is bound to; passed as it came,
  a Julia function was boxed and the box read as the object. An STL
  container keeps `ByValue`, and a record with a layout crosses as its
  bytes.
- **A toolchain record the library reaches by value keeps its layout**
  (2026-10-29, merged 2026-11-08). The provenance gate keeps a record declared in a
  toolchain header out of `struct_definitions`, so `std::pair<double, double>`
  returned, `std::string_view` taken, or a library `Span { std::pair<int, int>; … }`
  had no layout and every crossing trapped. The gate now sets those definitions
  aside, and `Compiler._promote_toolchain_records!` puts back what an **exported**
  function or global crosses by value (the dynamic-symbol gate, read with
  `_runtime_defined_names`, which lives in the Builder for this; constructors
  through `_structor_dwarf_key`; less `_is_stdlib_internal`, since libstdc++'s
  `namespace std` has default visibility and its instantiations are in dynsym
  even under -fvisibility=hidden), and what each record so reached holds by value,
  library records included, transitively; marked `"toolchain" => true`, **only
  when the whole by-value closure has a layout**. Ungated, ggml-vulkan's hidden
  C++ promoted 123 Vulkan-Hpp records, `vk::Event` and `vk::Semaphore` among them
  (Base names), and with dynsym alone 55 `_Rb_tree_iterator`-class records; gated,
  llama.cpp promotes 0 and boostmath exactly `pair<double, double>`. A library record nothing exported crosses by value promotes
  nothing, and neither does a symbol `[wrap] exclude_symbols` drops: the exported
  set loses it first (`_without_excluded_symbols`, matched as wrap matches, and a
  global on its exported name because `symbols` is code only), or glfw's exported
  `_glfw` state global kept glibc's `pthread_mutex_t` and friends. It never promotes an STL
  container (`stl_container_size`; those keep their own path) or an
  `INTERNAL_TYPE_BLOCKLIST` name, and a library record of the same name keeps its
  entry. **A toolchain record is laid out from its bases** (2026-11-13,
  `_laid_out_from_bases`): libstdc++'s `tuple` and `optional` have no member of
  their own, so the parser gives a toolchain record whose bytes come from
  non-virtual bases an entry (a library record still gets none), and promotion
  puts every non-empty base's members, at depth, at the base's offset, in
  place of the base; a shared name is numbered (`_M_head_impl_1`), and a member
  that is a 1-byte empty record is dropped: it has no class, and a byte of its
  own is padding (`_Storage`'s `_Empty_byte`, the memberless union that ends
  `std::variant`'s chain, a fixed-extent `std::span`'s extent, laid over its
  pointer, a `std::monostate`; in a struct, a library's own empty record is
  kept). A union with no member is an empty record too. **A record C++ passes
  by its address gains no layout by such a drop, its own or a part's**
  (`owes`, `by_reference`): a variant that is not plain data is held as its
  bytes, and a layout would send it down the path of a library class
  (`_lend`). Ask the record laid out, never the union inside, which is plain
  in the C++17 mode of libstdc++ 14 and older (what CI has; the dev box's 16
  differs). Readers then
  see members at offsets, as for any record. A record that stays out though it is
  defined here says which part stopped it (`record_abi`'s `layout_stopped`), and
  its refusal repeats that (`thunk_crossings`' `unlaid_trap`) instead of advising
  a flag. `complex` is sized by the parser
  (`_complex_base_name`). `std::complex<long double>` is callable on both
  conventions: MEMORY (sret) on x86-64 SysV, an HFA of two `f128` on AArch64
  (`long double` is a quad there), so a test reading one back reads it in C++,
  never by decoding x87 bytes. A 1-byte empty base (`__pair_base`, a library `Tag`) is marked
  `"empty"` on the base entry (a `std::monostate` in a library's own record, on the
  member) and the SysV classifier skips it; unmarked, every
  record deriving from one trapped, the library's own included. Whether a member
  is held by value reads `_outside_template_args` (`pair<int*, bool>` is a
  record). `stl_container_size`, `_scope_suffixes` and `_outside_template_args`
  live at package level because the Builder asks them too.
  (`test_toolchain_records.jl`, `test_variant_layout.jl`, devtests 8g
  `test_toolchain_byvalue_live.jl`, `test_variant_value_live.jl`, which reads the
  classes off the compiler's own `define` lines.)
- **A type the wrapper cannot lay out is a `RepliBuild.NoLayout.Record`, and a
  system struct an exported function takes by pointer is laid out**
  (2026-12-31; libuv's `struct sockaddr_in *addr`). As `struct T end`,
  `Ref(T())` was the address of no bytes and C wrote over other objects.
  - Both generators write a placeholder through `_placeholder_chunk`, never
    `struct T end`, except for a record with no bytes in C either (a tag:
    `std::nothrow_t`), whose `T()` is how a caller passes one. The refusals are
    methods on the supertype (`src/Runtime/NoLayout.jl`), none per type.
  - **Storage of one is refused at every pointer, whatever its element type**: an
    array converts to any `Ptr{P}`, and asked at `Ptr{T}` alone a
    `Vector{sockaddr_storage}` went to a `struct sockaddr *`. A `ccall` refuses by
    dispatch (`_Storage`, `_Held`: one, or a tuple with one in its first four), a
    thunk by the type (`NoLayout.check_storage`, at any depth). A struct of the
    caller's own that holds one passes a plain call: no method can name it. A new
    `cconvert` method for a wrapper's type that takes a container needs a twin for
    `_Storage{<:_Held}` (`@over_aligned` has them), or the two are ambiguous.
    (`test_no_layout_storage.jl`, devtests `test_no_layout_storage_live.jl`.)
  - Which system structs is `Compiler._pointee_records`: exactly one pointer, a
    parameter, declared outside `std`, no template, not passed by address, whole
    by `_promote_toolchain_records!`'s own rule. They are the metadata's
    `pointee_records`, never `struct_definitions`, so no thunk, unit or by-value
    rule sees them; every other one named has its size there (`struct_size`).
    Needs a rebuild; the refusal alone comes on a re-wrap.
  - **They change no record of the library**: `_adopt_pointee_records!` marks
    them `"pointee"`, and a library record that holds one is measured without it
    (`_library_records`, `field_layouts`). A new reader of a member's layout in
    either struct loop asks those two. Nor a name: what stands beside the
    type is screened as when it was a placeholder (`_screen_records`).
  (`test_pointee_records.jl`, devtests `test_pointee_records_live.jl`.)
- **A qualifier is cut before a C spelling reaches `map_cpp_type`**
  (2026-11-21). `map_cpp_type` is a table of exact spellings, and anything it
  has no entry for is `!llvm.ptr`: `const int`, `const double`, `const Kind`
  and `volatile int` all were. Three places handed it a qualified spelling,
  and each was a different failure:
  - a record MEMBER (`StructGen._member_mlir_type`, which cut the qualifiers
    for its template checks and then passed the uncut spelling on): eight
    bytes for a four-byte member, so the body failed its own size check and
    the record fell to a byte region. 70 of llama.cpp's 951 records.
  - a by-value PARAMETER and a RETURN (`generate_function_thunks`): a
    definition's DWARF keeps the qualifier (`double scaled(const double x,
    const int n)`), the callee was declared `(ptr, ptr) -> f64`, the double
    went to an integer register, and `scaled(2.5, 4)` was 0.0 with no error.
  A pointer's or reference's spelling maps the same with or without them, so
  the cut is `_strip_top_cv` at the call, never inside the table: the
  `jlcs.type_info` bodies (`JLCSIRGenerator`, dumper names) still pass
  qualified names and get `!llvm.ptr`, and a named ref there with no
  definition would not parse. **A new caller of `map_cpp_type` with a C
  spelling from the metadata cuts the qualifiers first.**
  (`test_const_members.jl`, devtests `test_const_members_live.jl`.)
- **A field-by-field crossing asks what StructGen emitted, not what the
  metadata says** (2026-11-21). `is_struct_packed` reads the metadata (the
  members tile the record). The body can still be a byte region: StructGen
  measures what it emitted, and one member it cannot type (a bit-precise
  integer, anything the table lacks) sends the whole record there. Both
  crossing paths took the body as the "packed" type and emitted
  `jlcs.marshal_arg` / `jlcs.marshal_ret` on it; on `!llvm.array<N x i8>`
  neither verifies, and one such thunk loses the library's whole module:
  llama.cpp's Tier 2 did not initialise on the 4.6.0 release sweep
  (`LLM_TN::operator()` returning `LLM_TN_IMPL`, an inline method the forced
  unit defines). A byte-region body crosses as `_byte_blob_type(N)` on the
  packed branch too, as it always did on the other.
  (`test_const_members.jl` "B", devtests `test_const_members_live.jl`.)
- **A container's by-value size is the DWARF's, then the table's**
  (2026-11-23, `FunctionGen.stl_value_bytes`). `stl_container_size` keys on
  the template's name and one name has several sizes: `std::vector<bool>` is
  40 bytes in libstdc++ where every other `std::vector` is 24, and libc++'s
  containers are not libstdc++'s. The thunk side already read the size from
  `record_abi` (`_record_abi_bytes`) while GeneratorCpp sized its return
  buffer and its `ByValue{NTuple{N}}` from the table, so a returned
  `vector<bool>` was built 40 bytes long in a 24-byte buffer. Every place
  that sizes a container VALUE asks `stl_value_bytes(c_type, record_abi)`;
  `stl_container_size` alone answers only "is this a container". The table
  is the fallback for metadata with no fact and must never be smaller than
  the object (`vector<bool>` is 40 there). The `create_std_*` factories
  still size from the table: they have no `record_abi` entry to read (Not
  Yet Built). **`std::vector<bool>` gets no `CppVector` factory**
  (`_is_bool_vector_element`, a warning naming it): it is bit-packed, its
  `operator[]` returns a proxy and `push_back` takes a `bool` by value, so
  made as a `CppVector{Bool}` `push!` stored wrong bits and indexing read the
  proxy as an address. (`test_template_arg_records.jl`, devtests
  `test_template_arg_records_live.jl`.)
- **A register-class record's stack slot covers the record, not only its
  registers** (2026-11-29, `coercionSlotType` in `JLCSPasses.cpp`). The
  record is stored whole into the slot (an argument) or loaded whole from it
  (a return). A record can be longer than its registers: on SysV an
  eightbyte no member is in has no class, so `struct { int a; char b[4];
  int : 7; }` and a record aligned beyond its members are 12 and 16 bytes
  stated `regs:int` or `regs:sse`. Sized by the registers, the store ran
  past the slot onto a callee-saved register's spill, and the caller crashed
  or not by what it kept in that register: three CI cells green, the Julia
  1.13.2 one red. A slot in the lowering is sized from what is stored AND
  what is loaded.
  - A fix in `src/mlir` reaches only a local build. An install with no
    local build loads the published artifact, so the fix needs a new
    release of the library (same dialect number) before a registration,
    and an AOT thunks library keeps the old code until it is wrapped again.
  - A stack overrun in a thunk shows as a crash in the CALLER, after the
    call returned, on some hosts only. Read the thunk's machine code
    (`REPLIBUILD_JIT_OBJDUMP`, `objdump -d`) for a store above its frame
    before reading the test.

  (devtests `test_register_slot_live.jl`, which reads the module's LLVM IR.)
- **A byte region never crosses a thunk as an array.** A record with no
  field-by-field body (a union, a bitfield record, overlapping members) is
  `!llvm.array<N x i8>` to StructGen, and LLVM splits an array argument into one
  register per element (abi_fuzz X2). By value it crosses as `_byte_blob_type(N)`,
  a packed struct of the same bytes, and its SysV class comes from the record's
  facts, not the bytes (`sysv_record_abi`): a float union of 16 bytes or less,
  once refused as unclassifiable, is INTEGER like C's. (`test_thunk_byte_regions.jl`.)
- `dtor_call` has no VTT operand. Its arity gate (exactly one final arg) is
  load-bearing for D2 destructors of classes with virtual bases.
- vcall uses class-local coordinates (`vtable_offset = this_offset = 0` plus own slot).
  MI callers upcast via `as_Base`; virtual-base upcasts are dynamic and wrapper-side.
  Destructors stay direct calls.
- **Every declared builder/accessor must be defined.** `libJLCS.so` must `dlopen` with
  `RTLD_NOW` (`test_jlcs_invariants.jl` §D, run in a subprocess). Match `4mlir4jlcs`,
  not `_ZN`, since const members mangle `_ZNK`. Op producer liveness is computed from
  `JLCSOps.td` (§E). Verifier coverage is not yet computed.
- The C++ personality (`__gxx_personality_seh0` on mingw, `_v0` elsewhere) is one fact
  in three spellings (`JLCSPasses.cpp`, `JLCSCAPIWrappers.cpp`,
  `MLIRNative.CXX_PERSONALITY`); `test_cxx_personality.jl` holds them equal.
  `uwtable` is stamped on every function with a body, independent of landing pads.
  The landing pads are still required on Linux.

- **A by-value class parameter's temporary is made from the class's
  declarations, and the module declares what it calls** (2026-11-18).
  `_collect_class_raii` (keyed by the `struct_definitions` key) and
  `FunctionGen.value_temporary` decide: copy constructor; move constructor
  where C++ has no copy; bytes only where the copy is trivial; else
  `:uncopyable` and a trap. A symbol's absence never means "trivial", and a
  temporary is ended by D1, or D2 where it takes no VTT, never by D0. A copy
  or move that is the forced unit's whole call of a constructor it emitted
  nothing for (`default_arguments.inlined`, `:copy_ctor_of`,
  `_trivial_whole_call`) is still the bytes where the class copies as its
  bytes (`= default`), and the call only where it does not (an
  `always_inline` copy over a member with a copy of its own). Every
  callee a `jlcs.scope` or `ctor_call` names is declared once by
  `generate_function_thunks`, only where nothing else declared it (a second
  `func.func private` kills the module), and pre-flighted
  (`lifetime_callees`). `undeclared_callees` refuses a module before the JIT
  and the AOT stage: MLIR's translation dereferences null for an undeclared
  callee, which killed the process at `using`. A new op that names a callee
  must be read by it. (`test_byvalue_class_temporaries.jl`, devtests
  `test_byvalue_class_live.jl`.)
- **Every virtual method with a slot is a `jlcs.vcall`** (2026-11-18). The
  class gate is `_has_type_info` (a size, and members or virtual methods; `[]`
  is not a field list the dialect parses), `DWARFParser._merge_class_dies`
  keeps a class's definition when a later unit only declares it, and
  GeneratorCpp sends every `virtual` row of `record_abi[...]["methods"]` to
  Tier 2, `noexcept` or not: a `ccall` is a static call. (`test_virtual_dispatch.jl`.)
- **A virtual member whose signature the vcall does not carry is called by a
  function the forced unit compiles** (2026-12-12, `_virtual_dispatch_plan`).
  `jlcs.vcall` carries scalars and pointers; with a record by value either
  way the thunk called the member's symbol, `p->Class::f()`, which runs the
  class's own version whatever the object is (simdjson's
  `get_active_implementation()->name()` gave the base's name, no error), and
  a pure one was a refusal. Which members is the thunk generator's own answer
  (`JLCSIRGenerator.static_virtual_call`: given a slot, does it still call
  by symbol), asked at the first extraction. Each gets a row of the
  default-argument list that leaves nothing out, marked `virtual`, written as
  `replibuild_virtual::v<id>(Class* self, params…) { return self->f(…); }`
  (ids after the default rows', so theirs do not move); it follows every
  rule of those rows (one line, the qualified twin, compile or drop, the
  reach rule), except that the member need not be defined. An ABI tag is cut
  from the member's spelling (`_without_abi_tags`) and stays on the
  function's symbol (`v0B5cxx11E`): a reader of the unit's names allows for
  it. The second extraction marks the function `virtual_dispatch` (`of`: the
  member); GeneratorCpp names it by the member's symbol (`_NAME_SYMBOL_OF`,
  read first in `_julia_function_name`, so operator words and
  `[wrap.rename]` keys on the member's symbol still apply), binds it, and
  leaves the member's own row out of the loop and the overload questions
  (`virtual_shadowed`). A member the unit cannot reach (a class template's
  member, a class no header declares, a row that did not compile, metadata
  to rebuild) keeps the call by symbol, and the wrap says so: a `wrap:` line
  naming each, and `_STATIC_VIRTUAL_DOC` in its docstring. Never silent.
  Needs a rebuild. (`test_virtual_record_dispatch.jl`, devtests
  `test_virtual_record_dispatch_live.jl`, `test_pure_virtual_live.jl`.)
- **A call through the vtable refuses an object whose vtable pointer is
  null** (2026-12-31, `JITManager.virtual_object`, written by
  `_virtual_object_text`): `X()` is the zeroed record, and the call ended the
  process. Every `jlcs.vcall` and every `replibuild_virtual` function's body
  asks, a destructor's included (`delete` of null passes). A new body that
  makes a virtual call does too. Not a member that is not virtual, nor a
  `const X&` argument: the library's own code may still make a virtual call
  on such an object. (`test_implicit_ctor.jl`, devtests
  `test_implicit_ctor_live.jl`.)
- **`ccall` passes `Int128`/`UInt128` as two halves**, which is C's placement
  only while both get registers (2026-11-18). `_c_int128_misplaced` traps in
  the C generator, `is_ccall_safe` sends C++ to the thunk (`i128`), and
  `thunk_crossings` refuses it under Win64, on a reading of clang's MinGW
  output no Windows host has run. (`test_type_mapping_live.jl`.)
- **A name that is a record of the library is that record**
  (`map_cpp_type(t, records)`): the scalar map also answers Julia's spellings
  of C types (`Bool`, `Cint`, `UInt8`), and a `struct Bool` by value was a
  one-byte thunk return. An array's element is read the same way
  (2026-11-29, `_map_cpp_type` hands the records on): `struct Cint
  length[2]` was `[2 x i32]` in the thunk's body, and the tail padding made
  up the record's size, so the body passed its size check and the call
  moved only the first eight bytes. A body's size proves nothing about a
  member that is short and followed by padding. (`test_name_screen.jl`,
  `test_identifier_names.jl`.)

### Subprocesses

- **The toolchain environment rides on the `Cmd`, never on `ENV`.**
  `LLVMEnvironment.llvm_cmd` attaches it for `BuildBridge.run_command`, `run_tool`
  and Discovery's include scan. `run_command` runs concurrently (`Threads.@threads`
  for the IR compile, `asyncmap` for objects). Overlapping `with_llvm_env`
  save/restore cycles deleted the user's `LD_LIBRARY_PATH`/`CPATH` after a parallel
  C++ build. `with_llvm_env` is lock-serialized but still global, so it must not be
  called anywhere in `src/`. A key the toolchain maps to `""` is a force-clear: the
  child must get it empty, not inherit the parent's value. On Windows the merge is
  case-insensitive (`_overlay_env`). (`test_llvm_env_isolation.jl`.)

- **A closure a generated unit runs in several threads assigns only
  variables of its own** (2026-12-31). The units judge headers in parallel
  (`Threads.@threads` in `drop_headers!`, `Compiler._each_verdict`,
  `_defining_headers_in_block`, `_alone_verdicts`), each compile made by a
  closure of the unit's `generate`. In Julia a closure that assigns a name
  its enclosing function also assigns shares that one variable, so with
  every thread: the ownership unit's `definitions_of` wrote `(ok, _) = …`,
  `generate` has an `ok` further down, and a header was judged by another
  header's compile. The Hub's GLM lost `std::vector<vec3>`,
  `std::array<vec2, 3>` and `std::string` on some builds and not on others
  (8 of 20 runs of its reproduction on 8 threads, none on 1); registered
  5.1.0 has the defect. A closure reachable from a threaded loop declares
  what it assigns `local`, or uses names the function does not.
  `test_threaded_closures.jl` walks the parsed source of the three units for
  one that does not: a new unit with a threaded check is added to its list,
  and a new helper that runs its argument in threads to `PARALLEL_CALLS`
  there. A build that describes fewer types on one run than on another is
  this class before it is anything else: rerun with `JULIA_NUM_THREADS=1`.

- **`llvm-dwarfdump` is the system's first, and a bundled copy only from
  LLVM 20** (2026-11-17, `Tools.PROVIDERS`: `system_first`, `min_llvm`).
  `DWARFParser` reads the type NAMES the dumper prints, and they reach the
  thunk IR (`jlcs.type_info` bodies and base names). LLVM 18 prints a typedef
  without its scope (`__to_type` for `std::ctype_base::__to_type`): on the
  Hub's 42 libraries Julia 1.13's bundled LLVM 20 dumper gave a system LLVM
  23's classes exactly, and Julia 1.12's LLVM 18 differed on 11, with
  different IR for 9 of 10 C++ packages. So the dumper of the LLVM that
  compiled the library wins wherever it is on PATH, the bundled one is what a
  machine with no LLVM has, and on a Julia whose LLVM is older there is none.
  A tool that reads DWARF is not version-free because DWARF is: check what it
  PRINTS at each bundled LLVM, on both supported Julias, before making a
  bundled copy the default. (`test_tools_resolver.jl`, devtests
  `test_bundled_dwarfdump_live.jl`.)

- **A C++ symbol the in-process demangler refuses goes to `llvm-cxxfilt`,
  in one batch, and the answer is spelled as the in-process one spells**
  (2026-12-12, `Compiler._demangle`, `_demangle_many`,
  `_fallback_demangle_many`). `__cxa_demangle` (Julia's libstdc++) and GNU
  `nm -C`/`c++filt` are libiberty, older than the compiler: clang 17+'s `Tn`
  (a non-type template parameter of dependent type, the `enable_if` idiom)
  is "invalid" to them, and such a function was named by its symbol (imath's
  `Vec3<T>::length`, spdlog's fmt, tomlplusplus). `_demangle` asks the
  fallback only about a name the in-process demangler refuses, so no name it
  reads moves; the metadata's rows `nm` printed back unread go through
  `_demangle_unread` after the order is taken, and the forced unit's member
  symbols are read in one batch first (`_warm_demangler!`).
  - **Never a process per symbol.** `_demangle` is asked per symbol at build
    and at wrap: a caller with many names asks `_demangle_many`, and the
    fallback keeps every answer, `nothing` included, per process.
  - **The text is normalised** (`_normalize_llvm_demangling`): `>>` is
    `> >`, `'lambda'(…)` is `{lambda(…)#1}`, `'unnamed'` is
    `{unnamed type#1}`, `T vector[N]` is `T __vector(N)`, `std::nullptr_t`
    is `decltype(nullptr)`, `operator<<int>` is `operator< <int>`, and a
    local entity's enclosing function loses the return type LLVM prints.
    Over the Hub's 74,517 symbols both read, 96% of the texts are then
    equal and all but 49 of the derived Julia names; what differs is libiberty's own
    inconsistency (`>>` after an empty pack), expression spellings in
    `decltype`/`enable_if`, and inheriting constructors (`CI1`/`CI2`: LLVM
    names `D::D`, libiberty `D::B`). A reader of demangled names reads both
    dialects, never one.
  - **No copy is no error**: with neither `llvm-cxxfilt` on PATH nor a
    bundled one, a refused name is `nothing` as before, and the doctor says
    so (`_check_llvm_cxxfilt`, optional). A name still read by nobody is the
    WHOLE symbol to the name derivation (`_symbol_as_name`): the curated pass
    dropped its trailing `_`.
  - Reaches a package on a rebuild. (`test_demangle_fallback.jl`, devtests
    `test_tn_names_live.jl` on `test/tn_template_test`.)

### Caching

1. Per-file IR cache (`.replibuild_cache/`), keyed on a compile-fingerprint `.key`
   sidecar. The hash in the IR filename identifies the source, not the flags.
2. Project content hash (`.replibuild_cache/project_hash`): TOML, sources, include
   dirs (recursive), git HEAD, and the toolchain (`_toolchain_identity`: Julia's
   libLLVM for C, the system clang for C++, plus the triple). A Julia switch
   rebuilds a C project and leaves a C++ one built.

**A marker names what was built.** `compile_project` hashes the project once,
before anything reads it, and saves that value. On a fast-path miss it removes
the marker before building, so a build that fails after its link leaves no
marker. A build that waits for its `wrap` has a marker that says so
(`OutputSets.WAITING`), which never vouches for the library in `julia/`.
A compile counts only on exit 0 with its output present, and the old
IR and `.key` go first (`compile_single_to_ir`, `GraphBuild._compile_one`): a
compiler that never started deletes nothing. A new build path keeps all three
(`test_project_hash.jl`, `test_compile_never_ran.jl`,
`test_build_markers_live.jl`).

Every persisted key (these two, the registry's `hash_config`, the IR file name's
directory digest `_ir_dir_key`, the templates TU's `.key` fingerprint, and graph
mode's `link.key` and `metadata.key`) is
SHA-256 fed through `_key_feed!`, never `Base.hash`, which differs between Julia
releases.
3. Registry build cache (`~/.replibuild/builds/<hash>/`, gates `use()`). It includes
   `_generator_fingerprint`: RepliBuild version, HEAD, **and a dirty digest of
   `src/` and `Project.toml`** (`_GENERATOR_DIRTY_PATHS`), so uncommitted generator
   edits miss while a dirty CLAUDE.md or CHANGELOG.md does not re-vendor every
   build. `_store_build` copies directories.

`RepliBuild.VERSION` is derived from `Project.toml`; never reintroduce a literal. It
feeds the fingerprint and `BUILD_GENERATOR`. To check what is registered in General,
read `R/RepliBuild/Versions.toml` from the tarball that `path =` in
`~/.julia/registries/General.toml` names: `General.tar.gz` (`tar -xzOf`) or
`General.tar.zst` (`tar --zstd -xOf`), depending on the Pkg version. A tarball
beside it that `path =` does not name is stale and lacks recent versions. 3.3.2
is a permanent hole there. Registration is manual and
outward-facing, so ask first.

**The gate for the next registration is `docs/updates/NEXT_RELEASE.md`**
(2026-11-27): a list of boxes, each checked by the pull request or run that
makes it true. Nothing is registered while one is open unless John strikes
it, and a pull request that completes a box checks it there. **C's stable
surface is the `ccall` path** (John, 2026-11-27: "c stable is ccall"):
`[wrap.tier1]`, `[link] enable_lto` and `ingest` are outside the claim, and
evidence for it is a run on plain calls.

### Rust front end (in progress)

- **A Rust project never enters the C/C++ pipeline.** `compile_project`, the
  generators and ~30 sites in `module Compiler` take any language that is not C
  for C++ (`language == :c ? a : b`). `[rust]` selects the front end
  (`config.rust`, like `config.graph`), `build` branches on it, and
  `compile_project` and `wrap_library` refuse a Rust config. Anything that
  copies a `RepliBuildConfig` carries `config.rust`: `resolve_dependencies`
  runs before the branch.
- **rustc's ABI is read, never predicted.** The call is the function's
  `define` line in the IR of THAT build (`RustABI.definitions`), read as text;
  rustc's IR is never loaded into an LLVM. DWARF says what each parameter is,
  and `join_function` matches the two: every option (`ignore`, `direct`,
  `pair`, `cast`, `indirect`) is checked against the IR types it would take,
  and a function whose IR parameters are not all accounted for in exactly ONE
  way is a refusal with its reason, never a guess. A new way rustc passes
  something goes into `_options` and the return arm together.
- **`ccall` is right for a Rust function only where every IR type is a scalar
  or a pointer.** A two-scalar return (`{ i32, i32 }`: `Option<i32>`) is wrong
  through `ccall` and right through a thunk that states the define line; on
  SysV some pairs come out right by coincidence, which is not evidence. A
  hidden return pointer is the first argument on x86-64 only (AArch64: x8).
  A Rust panic through `jlcs.try_call` segfaults: the catching frame must be
  Rust's (`catch_unwind`), outside a thunk that makes a plain call.
- **The surface is exported ∩ defined in the crate's IR ∩ the crate's own.**
  "The crate's own" is the root of the v0 mangled path (`RustABI.v0_root`,
  which parses the name: an `impl` block's path is not in the demangled
  text), or a name rustc did not mangle. Never the crate's name appearing in
  a symbol: an instantiation of `core`'s generic carries it as a suffix. A
  Rust library exports the standard library (1,743 symbols for 17 functions)
  and its DWARF holds std's too.
- **A function the optimizer merged into another stays a function of its
  own** (`RustBuild.MERGED_FUNCTION_FLAGS`, two LLVM options through
  rustc's stable `-C llvm-args`). Above opt-level 1 LLVM keeps one of two
  functions with the same code; rustc's default leaves the other as an IR
  ALIAS, with no `define` line and no DIE, so its Rust types are nowhere
  (`flip(Side)` came out typed as `flag(bool)`, and `string_ref_len(&String)`
  as taking a `Secret`). With the options the other is a function that jumps
  to the kept one, with its own `define` line and debug info. They are
  LLVM's options: an LLVM without them refuses to start
  (`_unknown_llvm_argument`), and the build then runs without them. So the
  alias path stays (`RustABI.aliases`, row key `alias_of`,
  `own_debug_info: false`: the call is right and the types are the
  TARGET's), and a generator must not present such a row's types as the
  function's own. A one-byte value that is only 0 or 1 (a `bool`, a
  two-variant enum, `Result<(), E>`) is `i1` in the call.
- **An optimized build keeps incremental compilation on.** Above opt-level 0
  rustc gives a small `pub fn` no symbol unless incremental is on (4 of 17
  kept one at opt-level 3; 17 of 17 with it). `cargo_args` states the whole
  profile (`codegen-units=1`, so exactly one `<crate>-<hash>.ll`); changing
  one setting there needs the surface re-measured. **The profile is not the
  last word on a setting, so what the build depends on is pinned where
  nothing overrides it**: `CARGO_INCREMENTAL` and `CARGO_BUILD_INCREMENTAL`
  override every profile and are removed from cargo's environment (`_cargo`;
  GitHub's runners set `CARGO_INCREMENTAL=0`, and every optimized build in CI
  lost a third of its symbols, 2026-11-20), and `build.incremental` in a
  configuration file does too, so it is stated on the command line. Before
  relying on a cargo setting, ask what overrides it.
- **Where rustc writes a crate's files is cargo's business, and it is read
  from the names cargo reports** (`_output_dirs`, `root_ir`, `_crate_ir`).
  Through cargo 1.99 every crate's files were in `target/debug/deps/`; from
  1.100 each unit has `target/debug/build/<package>/<hash>/out/`, and the
  build, which looked for the root crate's IR beside the wrapped crate's,
  failed on its first line with a new cargo. A hashed file name cargo reports
  (the `.rlib`, or the `.rmeta` beside the unhashed copy it makes for the
  user) gives the directory and the hash; the root crate's IR is beside the
  file the reported library is a copy of, since a profile directory keeps
  one unit per set of flags. Never join `deps` to a path.
  (`test_rust_config.jl`.)
- **The Rust toolchain is the user's and moves under the tests.** CI uses
  the runner image's Rust (`tier2-linux.yml` prints it), which is newer than
  a dev box's. Run the three live Rust tests on the newest stable as well as
  the installed one before calling a Rust change done:
  `RUSTUP_TOOLCHAIN=<version> CARGO_INCREMENTAL=0 julia --project=.
  test/test_rust_<build|thunks|wrap>_live.jl` (`rustup toolchain install
  <version> --profile minimal` puts one beside the default). An `#[inline]` function
  has no symbol at any level: the library has it only because the build
  names it in the root crate (below).
- **A TOML entry only for what no compile of the same code can say** (John,
  2026-11-19, "same with c and cpp"). So `[rust] instantiate` exists, for a
  generic function nobody instantiated: nothing in a compile of the crate
  says which type a user wants. And nothing else about a crate has an entry:
  its `#[inline]` functions are the compiler's to list, and are found
  (`RustBuild.unexported_functions`: a second compile of the wrapped crate
  alone with `-C link-dead-code`, into the same target directory, linked
  into nothing; the normal build stays up to date). Before proposing a
  `[rust]` key, ask whether a compile could answer.
- **A function with no symbol is NAMED in the root crate, and that is all**
  (`rb_glue.rs`: `pub static __rb_fn_<n>: __RbAddr = __RbAddr((<expr>) as
  *const ());`). rustc then compiles it there; the root crate's IR
  (`deps/<root>.ll`) says which function each static points at
  (`RustGlue.address_table`), and its `define` line and DIE are read like
  any function's. Never state such a function's signature in generated
  Rust. Its metadata row has `address` (the static) and `instance`
  (`"inline"` or `"instantiate"`), and **it is called by address, never by
  name**: the module reads the static with `cglobal` and hands the value to
  a plain call or to the function's thunk (`RustThunks.callee_addresses` is
  the same answer for `call_raw`). Anything that takes a row's `symbol`
  for a name the loader binds must ask for `address` first.
- **A found function's path is spelled like a type's** (`function_expression`,
  then the probe's chosen paths), and one with no public path is not the
  crate's API: it is left out without a word, and only counted
  (`instances.not_public`). An `instantiate` entry that does not compile is
  the project file's own line: a build error with the compiler's message.
- **A type no path spells is taken from a function that returns it**
  (`RustGlue.positions`, `__rb_dropfn_<n>`): a `const fn` given the function
  has the compiler pick `__rb_drop_owned::<T>` or `__rb_drop_plain::<T>` for
  its return type, or for the `Ok`, `Err` or `Some` inside it. Which of the
  two is "is this type dropped"; the picked function's DIE names `T`, which
  is checked. Such a `glue` entry has `by_address`. Spelling is tried first
  (it also gives a `Vec` its two functions).
- **A function pointer and the signature it points at are two types**
  (`RustDWARF`: the pointer is `fn(i32) -> i32`, its target `{fn} fn(i32) ->
  i32`). rustc names the pointer and leaves the signature unnamed; keyed
  alike they were one entry marked `conflict`, and every function taking a
  callback was refused from the first build side on (found 2026-11-19).
  A key built from a spelling must not be one rustc also uses as a name.
- **A Rust function pointer is never made outside Rust.** How one is called
  is the compiler's business. Per kind taken (`RustGlue.callbacks`), one
  line of `rb_glue.rs` is a Rust function of that signature (the library is
  given THAT, through `__rb_cb_at_<n>`), which calls on to an `extern "C"`
  function in a slot (`__rb_cb_set_<n>`). The C function is a plain function
  of the module, one per kind (`_rb_cb_<k>`, the "Callbacks" section), which
  calls the Julia function the wrapper holds in `_RB_CB_F_<k>` for the length
  of the call: the holder and the slot are set under `_RB_CALLBACKS` and put
  back in a `finally`. **Never `@cfunction(\$f, …)`**: a closure is made a C
  function only on some platforms, and on AArch64 every callback failed with
  "closures are not supported on this platform" (first AArch64 run,
  2026-11-20; `test_rust_wrap.jl` refuses one in a module's text). An error
  in the Julia function is kept and thrown
  after the call returns: it must not unwind through Rust. An `extern "C"
  fn` parameter takes Julia's C function directly. A callback carries only
  what C does (`emit_function`'s callback arm); anything else is a stub with
  the type named. The slot holds for the length of the call: a callback the
  library keeps is not built.
- **A reference to a trait object is written by the library**
  (`__rb_dyn_<n>(p: *const T, out: *mut &dyn Trait)`, one per implementing
  type): the second pointer is the type's table of methods, which only the
  compiler has. Which traits, types and methods comes from the paths of the
  functions the build describes (`RustGlue.trait_objects`: `<T as
  Trait>::method`), and the function's DIE says what its line named
  (metadata `dyn`). A trait's method through a trait object is the
  compiler's shim, named `<dyn Trait as Trait>::method` like any function
  with no symbol (`instance: "dyn"`, Julia name `Trait_method`). `&mut dyn`
  refuses a plain Julia value (`_rb_dyn_mut_<Trait>`): the change would be
  made to a copy.
- **A static is read where it is, each time** (`_emit_statics`: `NAME()`,
  `NAME_ptr()`): never copied into the module, since a `static mut` or an
  atomic changes. The statics are the crate IR's exported globals
  (`RustABI.statics`) that a variable DIE describes.
- **A destructor is never offered as a function** (`<T as
  core::ops::drop::Drop>::drop`): Rust refuses a direct call of one, and a
  value dropped that way would be dropped again by its owner.
- **What the project file asks for is part of the metadata key**
  (`_metadata_key`'s `asked`): `instantiate` changes the library only once
  a build acts on it, so a key of the library and IR alone served the old
  metadata for a changed list.
- **The library is a generated root crate; the wrapped crate is its
  dependency** (`root_files`, `<[paths] build>/rust/root`). A `#![no_std]`
  crate cannot be the end of a link (libm: "`#[panic_handler]` function
  required"), a pinned checkout must not be written into (the lock file is
  the root's, seeded from the crate's), and the Rust RepliBuild must supply
  itself (the catching frame, the drop functions) needs a crate to live in.
  Consequences
  to keep: the flags reach EVERY crate through `CARGO_ENCODED_RUSTFLAGS`
  (`rustflags`; what follows `--` reaches the root alone), with
  `--cap-lints=warn`, because a crate that denies its own warnings stops
  building when rustc grows one and cargo does not cap a path dependency;
  the crate's IR is `deps/<crate>-<hash>.ll`, named from the `.rlib` cargo
  reports for the crate's own manifest (`find_artifacts`); cargo runs from
  the crate's directory, where rustup reads `rust-toolchain.toml`.
  (devtests `test_rust_build_live.jl`, the `nostd` fixture.)
- **`[rust] dependency` is the Hub's shape**: the manifest is relative to a
  `[dependencies]` checkout (`RustBuild.manifest_path`,
  `ConfigurationManager._checkout_relative`, shared with `[graph]`), and
  everything in `RustBuild` takes the located config (`_located`), never
  `config.rust.manifest`.
- **`jlcs.native_call` is the Rust front end's op and nobody else's.** It
  lowers to exactly the call it states: operand and result types as given,
  `arg_attrs` (one dictionary per operand, the LLVM dialect's names) copied
  to the call site and the declaration, no `CallShape`. With no `callee`
  attribute the first operand is the function's address and the call goes
  through it (`arg_attrs` is then one dictionary per ARGUMENT, which the
  address is not): the form `RustThunks` emits. Anything added to its
  lowering is a second ABI rule. The C and C++ generators must never emit it
  (`test_jlcs_invariants.jl` §E), and a new op must be in the conversion
  target's illegal list, or a failed lowering pattern is not a failed pass.
- **A Rust thunk is `void thunk(void **args, void *ret)`** (`RustThunks`):
  one slot per IR parameter holding a pointer to that parameter's value (a
  `ptr` parameter is stored as a pointer, no exceptions), the hidden return
  pointer left out because it is `ret` itself, a returned pair stored at the
  offsets DWARF gives its two scalars, a `bool` a byte in storage. Only the
  attributes that change how an argument is passed go on the op (`_arg_attrs`:
  zeroext, signext, inreg, sret, byval, and `align` with those two).
- **A thunk names no function: its last slot is the function's ADDRESS**
  (itself, not a pointer to it), and the thunk calls through it. So a thunk
  module declares nothing and has nothing for a loader or a JIT to resolve
  (ORC waits forever on a symbol it cannot find; there is none to find), the
  same text is JIT'd or compiled ahead of time, and a function the library
  exports and one it has no symbol for are called the same way. Never put a
  callee's name back into a thunk: the ahead-of-time library is linked
  against nothing and would not load. What the slots hold is a named
  convention (`RustThunks.CONVENTION`, `rust-thunk-2`): the module passes it
  to `RustRuntime.Library`, and a module written for another (or for none: a
  wrapper from before this) is refused there, before any call, since its
  slots would be read wrong. Change what a slot holds and the name changes
  with it.
- **`wrap` compiles the thunks, and there is no key for it**
  (`GeneratorRust.compile_thunks`, `RustThunks.aot_library`,
  `lib<name>_thunks.<ext>` beside the library). Which functions call through
  a thunk is the generator's answer, so the stage runs on a first
  generation's report and the text naming the library is a second one, with
  the same calls. The library depends on NOTHING, by design: it is linked
  `-nostdlib` with the C bucket's clang and linker, so a thunk must stay
  loads, stores and one call (anything that makes LLVM ask the C runtime for
  a function would be an undefined symbol; `test_rust_thunks_live.jl` reads
  `NEEDED` and the undefined symbols). A DLL must name an entry point and
  MinGW's lld has no switch for none, so on Windows the link also compiles
  `RustThunks.AOT_DLL_ENTRY`, a `DllMainCRTStartup` that does nothing
  (`_aot_link_args`, `test_rust_thunks.jl`). A stage that writes no library
  (no libJLCS, no `llc`: `MLIRNative.emit_object` starts it) is a JIT
  wrapper and never a failed wrap; an older thunks library is removed first.
  The module bakes the file's hash, and `RustRuntime` uses the file only
  when it is that file, else the JIT.
- **A Rust value crosses as its bytes** (`GeneratorRust`). A record, tuple
  or enum with data is a Julia struct of `_rb_bytes` with a property per
  field at its DWARF offset; a by-value argument is encoded into a byte
  buffer and the call's IR arguments are read from that buffer where the
  join says (`pass`, and the leaves' offsets for a pair). Never a Julia
  struct of fields: the compiler reorders fields and fills niches. The
  generator's own calls into Base are qualified (`Base.convert`): a crate's
  function names fill the module (`test_rust_wrap.jl` holds the list).
- **A Rust function is a plain `ccall` only when every type of its `define`
  line is a scalar or a pointer AND it is `nounwind`** (`emit_function`'s
  `plain`); else its thunk, and inside the catching frame when it is not
  `nounwind` (`RustRuntime.invoke`, `guarded`). A panic through a bare
  `ccall` or an unguarded thunk ends the process. One bit (`i1`) and a
  hidden return pointer are the thunk's, never a `ccall`'s.
- **Only Rust ends a Rust panic.** The root crate carries `__rb_catch` and
  `__rb_panic_message` (`RustBuild._CATCH_FRAME`): RepliBuild's own
  functions, so `extern "C"` and unmangled, and never part of the surface
  (the surface is the WRAPPED crate's IR). Its panic hook records a panic
  only inside `__rb_catch` and passes any other on to the previous hook.
- **Whether a type is dropped is the compiler's answer, never its shape's**
  (`RustGlue`, the metadata's `glue`). A record of one integer is dropped
  when its author wrote `impl Drop` (the fixture's `Guard`), and a record
  with a raw pointer is plain data when they did not (`View`). The root
  crate has one generated line per type that crosses by value
  (`rb_glue.rs`): `__rb_drop_<n>(p: *mut T, _owns: *const [u8;
  needs_drop::<T>() as usize])`. The build reads that function's DWARF for
  which type `p` points at (a spelling that named another type is refused)
  and for the array's length (1: dropped, 0: plain). `GeneratorRust.owns` is
  only the fallback for a type with no answer (`unmovable`): such a type is
  moved only when its shape shows nothing it could own, and a function that
  would move one that may is a stub with its reason in `UNSUPPORTED`.
  Nothing is left out silently.
- **One row of `rb_glue.rs` is one line, and no two rows have the same
  code.** A compile error names its line (cargo runs with
  `--message-format=json`; `RustGlue.error_lines`), the row is dropped and
  the rest built again (`_plan_glue!`). Each drop function returns its own
  number for a null pointer: functions with identical code are merged and
  the merged one loses the DIE this is read from (measured before the
  constant: 3 of 14 had none). Keep a new per-type function either unique
  or unread.
- **A type is spelled by a path that resolves, found by a probe compile.**
  DWARF names a type where it is DEFINED (`rb_fix::inner::Token`); source
  can name it only where it is public (`rb_fix::Token`). Every candidate
  (`RustGlue.candidates`: the path, then with less of its middle) is one
  `use` line; rustc reports all the lines that do not resolve in one pass.
  The trailing `alloc::alloc::Global` is cut (`source_name`): it cannot be
  named in stable Rust. A type with no path has no line and says why
  (`glue_refused`). Never write a type into Rust source from its DWARF name
  directly.
- **A `String`'s and a `Vec`'s layout is never spelled in Julia.** The root
  crate reads and builds them with the standard library's own functions
  (`__rb_string_view`, `__rb_string_new`, per `Vec` type `__rb_vec_view_<n>`
  and `__rb_vec_new_<n>`). A `Vec`'s buffer is a pointer to bytes in DWARF;
  its element type is the type's first template parameter (`params`,
  `RustGlue.vec_element`).
- **A value has one holder** (`GeneratorRust.decode`'s `take`). Taken (a
  return): a `String` or a readable `Vec` is copied and Rust's dropped there;
  anything else that is dropped becomes the Julia object that holds its
  bytes, with `RustRuntime.drop!` as its finalizer. Not taken (a field, an
  element): copied when it can be, and NOT READ when it owns something that
  cannot be, since a second holder would drop it again. Written by value
  (`encode`), an owning object is moved: `_rb_take!` empties it, and its
  address or a second move is then an error. A blob copy of a type the
  compiler did not call plain is never made for the same reason.
- **A fieldless enum is stored as the integer its DWARF names**
  (`_enum_base`, `underlying`): `core::cmp::Ordering` is a signed byte and
  `Less` is -1, and `@enum` checks its values when the module loads, so an
  unsigned enum of it made every module reaching an `Ord` impl fail to
  LOAD. A wrapper that parses has not been shown to load: `test_rust_wrap.jl`
  evaluates the types section, and a survey of real crates must load each
  module (`.claude/rust-probe-2026-11-19/survey_wrap.jl` in the working
  checkout, hand-run, network).
- **`Option` and `Result` are read by the discriminant DWARF gives**, niche
  values included (`_option`'s `:niche`, `_result`): a value that may not
  fit `Int64` arrives as a decimal string, and `_discr_literal` writes it as
  a literal of the discriminant's width. A returned `Result` is its `Ok`
  value or a thrown `RustError` of its `Err`; anywhere else it is a value
  like any enum.
- **`rb_glue.rs` belongs to one compiler, crate and feature set**
  (`rb_glue.json`, `_glue_identity`, the file's hash): a file that does not
  match its record is replaced by an empty one before any compile, and a
  build that fails with lines in the file (of either kind: a type's or a
  function's) is tried once more without them, so a crate that changed
  under its lines still builds.
- **A wrapper JITs nothing at load.** `RustRuntime.Library` opens the
  library and, when there is one, its thunks library; a thunk session is
  created only at the first call of a thunk that library does not have, and
  never while Julia is generating output. A wrapper of plain calls needs no
  libJLCS, and neither does one with its thunks library (devtests
  `test_rust_wrap_live.jl` asserts libJLCS is never loaded in that child).
- **The doctor's Rust probes are optional, and a Rust project is asked only
  about them** (`EnvironmentDoctor.rust_ready`: cargo, rustc, a `c++filt`
  that reads one of rustc's v0 names, the DWARF and symbol readers). `build`
  decides which question to ask from the project file
  (`ConfigurationManager.is_rust_toml`) before it loads the configuration;
  a status with no probes (the registry's cache) is not ready, so the
  registry skips its own check for a Rust project and `build`'s runs.
  (`test_doctor_rust.jl`.)
- **`discover` asks cargo and scans nothing** (`RustBuild.discover_project`):
  a folder with a `Cargo.toml` and NO replibuild.toml is a crate, and the
  file written is its name and `[rust]`. An existing `[rust]` project is
  kept byte for byte, with `force` too (the scan is for C and C++ sources).
  cargo answers for the whole workspace from any member's manifest, so
  `discovered_crate` takes the manifest's own package first, lets only the
  workspace ROOT stand for its members, and refuses several library crates
  with the file to write. (`test_rust_discover.jl`.)
- **The registry hashes a Rust project's own inputs** (`hash_config`'s rust
  branch: `RustBuild.input_files`, `source_identity`, `toolchain_identity`):
  `[compile] source_files` is C and C++ and would miss every `.rs`.
  `PackageRegistry` is included after the Rust modules for this, so
  `RustBuild` takes the generator fingerprint from its caller.
- **The dialect's ABI version is 4 (2 with `native_call`, 3 with its address
  form, 4 with the kept C++ exception, 2026-12-23), and the published
  libJLCS is 4.0.0 at that number** (release `jlcs-v4.0.0`, 2026-12-24, the
  one `Artifacts.toml` names; its two tarballs' hashes are the file's; soname
  `libJLCS.so.4`, so every AOT thunks library is wrapped again). `JLCS_jll`
  in General is 3.0.2+0, of number 3: an environment that has it is passed
  over (`JLCSLibrary`). Release `jlcs-v3.0.0` is what registered 4.6.0
  downloads and must stay, and `jlcs-v3.0.2` is what registered 5.0.0
  downloads (2026-12-20) and must stay too; the published 3.0.1 and 3.0.0
  both fail `test_register_slot_live.jl`. The next change to the dialect's
  ABI is slated for the next version: its release is cut then, and until
  then its branch's Linux pkg cells are red (`JLCSLibrary` above).
- **`RustDWARF` builds a unit's DIE tree only when the unit names a wanted
  symbol**, and resolves after the tree is built, so DIE order cannot matter.
  Types are keyed by SCOPED name (`core::option::Option<i32>::Some`); two
  layouts under one key are marked `conflict` and have no shape. A constant
  that may not fit `Int64` (a niche discriminant) is carried as a decimal
  string; `_number` answers `nothing` for a location expression.
- `rust_metadata.key` gates re-extraction (library, IR, toolchain, generator
  fingerprint) and is removed before one. `_generator_fingerprint` does not
  see the contents of UNTRACKED files: while a new `src/` file is untracked,
  delete the key to re-extract.
- `src/` parses JSON in two places only: `_read_json` (a file) and
  `_parse_json` (text a tool printed). `test_json_mmap_hygiene.jl` holds both.

## Debugging Tier 2 thunks

Start here for any ABI question: register state is observable.

- **Static (preferred):** set `ENV["REPLIBUILD_JIT_OBJDUMP"]="1"` **before** the wrapper
  loads (engines are created once per library per process), then
  `D = RepliBuild.Debug; D.thunks(pkg); D.walk(pkg, sym); D.disassemble(pkg; symbol=s);
  D.dwarf(pkg; section="line")`. Debug info is line-tables-only, so there are no locals.
- **gdb** stops in the emitted `.debug/mlir/jlcs_<hash>.mlir` at source level (ORC's
  GDB listener plus MLIR's FileLineColLoc; nothing extra to build):
  ```bash
  timeout -s KILL 175 gdb -batch -nx -ex 'set pagination off' -ex 'set confirm off' \
    -ex 'handle SIGSEGV nostop noprint pass' -ex 'set breakpoint pending on' \
    -ex 'break <mangled>_thunk' -ex run -ex 'bt 1' -ex 'info source' -ex 'disassemble /s' \
    --args julia --project=. test/mi_test/verify.jl
  ```
  Pending breakpoints and SIGSEGV pass-through are both mandatory; Julia's GC uses
  SIGSEGV.

## Testing rules

- **Every `test_*.jl` is listed in `test/suites.jl`, in exactly one suite**
  (`:unit`, toolchain-free; `:dev`, compiles or JITs), or in its `EXPERIMENTAL`
  list. `runtests.jl` enforces it, and that no suite file `include`s a test
  file itself. A new file is wired by adding one line there: its `areas`
  (which parts of `src/` it exercises, so `--changed` can pick it), `locks`
  (every fixture directory it builds in or reads from: under `--processes`
  two jobs sharing a lock never run at once) and `after` (the
  `fixture:<name>` jobs whose wrapper it reads; a file that runs after a
  fixture must lock it too). A dev file must stand alone in a fresh process
  (`using Test`, `using RepliBuild`, `REPLIBUILD_HOME` set if unset, the
  fixture it reads named in `after`) and assert deltas, since a selection
  runs only some of its neighbours.
  `areas_of_path` is the change map; a source file no rule knows selects
  everything, so a new `src/` directory needs a rule there.
  **Each file of `src/Builder/Compiler/` is an area of its own, named as the
  file is** (`:ForcedUnit`; 2026-12-13), and a change to one selects the
  files that list it and `:pipeline` (the fixture jobs), no longer every
  file that builds something. A file lists such an area when a function of
  `module Compiler` it names can reach code in that file: the pkg suite
  computes that from the sources and refuses an entry that leaves one out,
  naming the file and the area ("A test lists the Compiler files its calls
  can reach"). `PARSER` and `PIPELINE` are the two large cases, held equal to
  what `parse_dwarf_dump` and `compile_project` reach. A live file lists what
  its unit half names and the step it was written to hold, by hand; a file
  that pins a call site through `compiler_source()` lists that file. A new
  file in the folder needs a test that lists it, or the pkg suite fails. The
  selection is the fast local check, never the verdict: CI's full cell runs
  the whole dev suite on every pull request. `test/suites.jl`
  selects everything too, except where only entries of `TESTS` were added or
  edited (`suites_entries_changed`, read as parsed code against the merge
  base): those select their own files, so a fix that lists its new test no
  longer runs every job under `--changed` (2026-12-13).
  CI's `pull_request` path filters take all of `src/` (`src/**`), never a
  list of its folders: `src/Runtime/` was in no list and started no dev
  suite (2026-12-11). The pkg suite matches every source file, every listed
  test file and `Project.toml` against both workflows' filters.
- **A pull request runs the whole dev suite on one CI cell and the toolchain
  set on the others** (2026-12-13, `tier2-linux.yml`). The full cell is the
  newest LLVM with the newest Julia of the matrix (`FULL_LLVM`, `FULL_JULIA`);
  the other cells run `devtests.jl --toolchain`: the fixture jobs and the dev
  files `test/suites.jl` marks `toolchain = true`. A push to `main` and a
  manual run are the whole suite on every cell.
  - The two kinds of cell answer different questions. A red toolchain cell
    beside a green full cell points at the compiler, the dumper, the
    demangler or the dialect's LLVM; a red full cell points at the change.
  - **A pull request's green is one cell's full verdict.** A failure of an
    unmarked test that only another LLVM or Julia shows appears on `main`'s
    run after the merge: read that run before calling a change done on every
    cell, and before a release.
  - Mark a new dev file `toolchain = true` only when its verdict depends on
    what the cell's compiler, DWARF dumper, demangler or linker emits, or on
    the dialect built against that LLVM: a new DIE shape the parser reads, a
    lowering, a symbol-table fact. A file that would pass or fail alike on
    every cell stays unmarked; the pkg suite holds the set under half the
    dev files.
  - When a Julia or LLVM version of the matrix moves, `FULL_LLVM` and
    `FULL_JULIA` move with it; the pkg suite fails a full cell that is no
    cell of the matrix.

- **No test may read the Hub or a home-directory path.** Grep for the shape
  (`homedir()`, `expanduser`, `"/home/`), not the string. Vendor fixtures instead,
  with a generator script that refuses to write a vacuous fixture. Hand-run tools live
  in `test/tools/` (`gen_receiver_corpus.jl`, `gen_thunk_symbols.jl`,
  `ab_virtual_dispatch.jl`) and are the only files allowed to touch the Hub. Hub
  rebuilds are the release integration test; RepliBuild-Hub says when to run one.
  `test/tools/abi_fuzz.jl` (unwired, touches no Hub) generates a C unit per seed,
  wraps it as C and as C++, and checks both tiers against the compiler's own
  `sizeof`/`offsetof` and the values each callee records. Its header says how to
  run it and how to minimise a failure.
- **Guard against vacuous green.** Assert that the loop actually ran
  (`checked == expected`). Never wrap corpus loading in a bare `try/catch`.
  Negative-check a new guard by neutering the fix, using the exact method signature
  (a less specific override loses dispatch and proves nothing).
- **Never `exit()` in a file a suite includes.** It ends devtests with a success status
  and silently skips everything after it. A file that needs libJLCS or a tool wraps
  its body in `if requires("what", :libJLCS, :clangxx) … end # requires`
  (`test/support/TestSupport.jl`), which records a skipped testset. `runtests.jl`
  refuses an include-time `exit` on the parsed AST. A `struct` a `ccall` names must be
  declared **above** that block: the block is one top-level expression, and `ccall`
  resolves its types before it runs.
- **A crash or a hang runs in a child**: `run_isolated` (SIGKILL timeout, output
  through a file, echoed on failure). A probe script prints one `PROBE <name>: PASS|FAIL
  …` line per case and `PROBE_DONE`; assert on `probe_verdicts`.
- **Output is `@test`, not prints.** A failed `@test` inside a testset does not throw,
  so a `println("✓ …")` after it prints on failure too. `@info` only for what the
  summary cannot show (which platform arm ran).
- A file aborts at its first failing top-level testset, so one red hides an
  unknown number of unrun tests in that file. Put cheap probes early. The
  other files still run: run.jl nests each job in one testset, so a failing
  file no longer ends the suite.
- Assert **deltas** on process-global state (JIT engines, fixture counters), not
  absolutes, because files share one process. Assert **names**, not counts, downstream
  of static promotion.
- A background command's exit code is the wrapper's. Write `echo "EXIT=$?" >> log` and
  read that. Under `--processes` the runner's own logs are `test/.logs/<job>.log`
  and `test/.logs/summary.tsv`.
- A test that states one host's answer instead of the invariant is wrong for the
  other conventions, and only Linux x86-64 runs now (Hosts), so no CI cell shows
  it. Drive host-conditional code with every spelling, through the `abi`
  argument, never `Sys.iswindows()`.
- A regression check for a generator change is the change's own regression test plus
  runtests and devtests. For ABI work, also run `test/tools/abi_fuzz.jl` on the same
  seeds before and after.
  - Re-wrap a Hub package and diff it against a wrapper from unpatched HEAD only when
    the change exercises that package, or before a release. pugixml has full debug
    info; box2d also works.
  - The re-wrap should be byte-identical apart from timestamps.
  - For dialect changes, compare machine code, not IR text.
- Fixtures: `c_test/`, `stress_test/`, `stl_test/`, `mi_test/`, `vi_test/`,
  `callback_test/`, `c_abomination_test/`,
  `convenience_overload_test/`, `aot_test/`, `slice_test/` (Tier 1) are
  discover-driven projects. The first seven are the dev suite's
  `fixture:<name>` jobs (`test/support/fixture.jl`): `discover(force=true)`
  regenerates the toml, the fixture's `curated` config in `suites.jl` is
  re-seeded after, then build, wrap and its `verify.jl` in a child
  (`test_aot_thunks.jl` sets its own `aot_thunks = true` the same way).
  `abi_nested_test/` and `c_sret_test/` are projects whose test writes the toml
  and runs build + wrap.
  `struct_abi/`, `jlcs_producers/`, `mlir_templates/` and `jit_unwind/` are
  single-file clang++ fixtures their test compiles directly; `fixtures/` holds
  the vendored JSON corpora and `fixtures/cmake_graph/` the vendored File API
  replies. `graph_build_test/` (a graph described by hand, no cmake),
  `graph_generators_test/` (configured with cmake and Ninja) and
  `graph_mode_test/` (a CMake project; its test writes a `[graph]` TOML into a
  copy, since `test/*/*.toml` is untracked) are graph mode's live fixtures.

- Rust: `test/rust_test/crate` is the live fixture crate (one directory
  deeper than the others: `test/*/*.toml` is untracked and would take its
  `Cargo.toml`) and `test/rust_test/nostd` a second one (`#![no_std]`,
  `#![deny(warnings)]`); `verify.jl` (plain `ccall`) and `verify_thunks.jl`
  (thunks) are the child-process probes. A real crate's check clones from
  the network, so it is a Hub package's file, never a repository test.
  `test/fixtures/rust/lean_o{0,3}.*` are vendored from `lean.rs` by
  `test/tools/gen_rust_fixtures.jl` (IR lines as `.ir.txt`: `*.ll` is
  ignored). `owned_o3.metadata.json` is the ownership half of the fixture
  crate's own metadata (`test/tools/gen_rust_owned_fixture.jl`, which needs
  cargo): regenerate it when `METADATA_VERSION` or a row's meaning moves.
  The thunk probes run twice, through the JIT and through the thunks library
  `wrap` compiles; a probe script says which it used (`PROBE thunks_from`),
  so a pass through one cannot stand for the other.

- **A test that pins emitted text pins the part it is about** (the thunk and
  the return type, the type of one position), not a whole call. Six tests went
  red at one integration because another change respelled an argument
  (2026-11-18). A clean textual merge says nothing: run the merged suites
  before calling a set of branches done.
- `.debug/mlir/` files are named by content and never rewritten: a test that
  reads the module empties the directory first, never takes the newest by
  mtime.

## Hosts

**Linux x86-64 is the one supported host. Windows x86-64 and Linux AArch64
are shelved** (John, 2026-12-19) until C++ calling and wrapping have settled
on Linux. macOS is refused at load (Mach-O plumbing and Apple's arm64 PCS,
see Not Yet Built).

- **The shelving ends when John says so, and not before.** Do not bring
  either host back, add a Windows or AArch64 CI cell, change a verdict in
  `host_support`, soften "paused" in the manual, or put a Windows or AArch64
  run back into `NEXT_RELEASE.md` unless he asks. "Until C++ has settled" is
  his reason, not a condition a session judges met; a change that happens to
  look portable is no cause either. Do not propose it unasked.
- **Shelved means not run and not claimed, with nothing deleted.** No CI
  cell, no box in `NEXT_RELEASE.md`, and the manual says "paused"
  (`docs/src/support.md`). `RepliBuild.host_support` is the one verdict
  (`:supported`, `:paused`, `:unsupported`): `__init__` warns on a paused
  host and refuses an unsupported one. `test_host_support.jl` holds the
  verdict, `test.yml`'s host list and the manual's table equal, so a host
  comes back, or another is paused, in one change to all three.
- **New work is designed, run and judged on Linux x86-64.** It adds no
  Windows or AArch64 arm that nothing can run, and "not run on Windows" is
  not open work for a change or a release. Where a feature would need new
  host-specific code, leave it out and add a line under Not Yet Built.
  Shared code that already answers for every host (a link flag through
  `_self_binding_link_flags`, a path through `_posix`, a classifier's `abi`
  argument) is still called the same way: that costs nothing.
- **The arms that exist stay**: the Windows code paths, the AAPCS64
  classifier and its lowering, the `[platform.<host>]` overlay, the prebuilt
  AArch64 libJLCS. A change that has to edit one keeps it consistent by
  reading; never remove one to simplify a change. The tests that reach
  `:win64` and `:aapcs64` through an `abi` argument or the dialect's probe
  seams run on Linux x86-64 and stay green.
- Last runs: every suite on a Windows machine on 2026-11-30
  (`NEXT_RELEASE.md`, section 1), and CI's pkg and unit suites there until
  2026-12-19, so nothing merged after that run has compiled or called a
  library on Windows; CI on AArch64 until 2026-12-11.

## Windows (`x86_64-w64-windows-gnu`, MSYS2 CLANG64) — v4.0.0 to 2026-12-19, shelved

The rules the Windows code was written to, kept for the code that is there
and for the day the host comes back (Hosts, above). Setup and full findings:
`docs/updates/WINDOWS_PORT.md`.

- `check_environment` judges the MSYS2 environment by where `clang++` lives, never
  by `MSYSTEM`: Julia usually runs outside any MSYS2 shell, and Git Bash sets
  `MSYSTEM=MINGW64`. A `libJLCS.dll` that will not load is a missing
  `clang64\bin` PATH entry as often as a gone LLVM (`_clang64_bin_off_path`).
  JIT C++ wrappers run `llvm-dwarfdump` at load (`DWARFParser.parse_vtables`),
  resolved by `Tools` (below, under Subprocesses); the doctor reports that copy.
- DWARF dumper: GNU `objdump` on Windows. `_is_gnu_binutils` must reject llvm-objdump
  (on PATH in CLANG64), which otherwise parses **zero functions** silently. Use
  `Compiler._gnu_objdump()` wherever GNU objdump specifically is needed. The
  identity is `GNU Binutils` or a line opening `GNU <program>` for any binutils
  program: Fedora prints `GNU nm version 2.46.1-1.fc44`, with no `Binutils`
  (issue #68). The candidate list is `_dumper_candidates`, and the doctor
  reports each candidate's first line when none is accepted.
- The API is the **PE export directory** (`objdump -p`), not `nm`. mingw links the CRT
  statically into every DLL. Shims need `__declspec(dllexport)` (`RB_SHIM_EXPORT`,
  keyed on `_WIN32`). One dllexport disables auto-export for the whole image, so
  `create_library` adds `--export-all-symbols` only when shims are the only exports.
- C bucket needs a sysroot (`_c_bucket_sysroot`: `REPLIBUILD_C_SYSROOT` → clang prefix
  → `MSYS2_ROOT`) and `-rtlib=compiler-rt`.
- libc++ ABI tags (`size[abi:…]()`) and `exclude_from_explicit_instantiation` shape the
  STL path. Anchor `basic_string` matches.
- LLP64: `long` is 4 bytes. Use `C_LONG_MLIR`/`C_WCHAR_MLIR` (`test_llp64_widths.jl`).
- **A Windows compile asks for DWARF 5** (`ConfigurationManager.dwarf_version_flags`,
  in `get_compile_flags`, so in the compile fingerprint, and in GraphBuild's
  `_compile_args`), unless the project names a version. clang's default for a
  mingw target is 4, which has no `DW_AT_deleted` and no `DW_AT_defaulted`: a
  deleted copy constructor looked callable and a class that can be neither
  copied nor moved was passed by value (2026-11-28). A fact read from DWARF
  must exist in the version every host emits; other hosts keep their default,
  since the flag there would only move every fingerprint.
  (`test_dwarf_version_flag.jl`; live, `test_byvalue_class_live.jl` and
  `test_inline_ctors_live.jl`.)
- **An open handle keeps the file, and its folder.** `for l in eachline(path)`
  left by `break` or `return` holds the file until the iterator is collected,
  and a `dlopen` with no `dlclose` holds the DLL: Linux unlinks either, Windows
  deletes neither, and `clean` then fails on the folder. Read through
  `open(path) do io … eachline(io)`, and a test closes what it opened before a
  child builds the same project (`hub_sweep.jl`'s `sweep_generators`, which made
  every Windows sweep's `clean` fail; `test_defining_headers_live.jl`).
- **A probe's open of a file that may not be a library goes through
  `JLCSLibrary.dlopen_quiet`.** The loader raises a hard error for a file that
  is not an image, and a process with the system's default error mode shows
  it as a modal "Bad Image" box and waits for a click. A process Julia
  started has that mode; one started from an MSYS or Git shell inherits the
  shell's and shows nothing, which is why it never appears by hand. The dev
  suite's `test_jlcs_abi_live.jl` sat behind the box until its runner killed
  it (2026-11-28). `library_abi_version` (the doctor, `verify_abi!`) sets the
  thread's error mode for the open, and `deps/build.jl`'s child sets its own.
  An unexplained Windows timeout with an empty log: enumerate the desktop's
  windows for a `#32770` dialog owned by `csrss` before reading the test.
  (`test_jlcs_library.jl`, `test_deps_build_gate.jl`.)
- **The C++ runtime is libc++ here, and a test that spells libstdc++'s answer
  is red.** Its names are `std::__1::…`, its members `__data_`/`__size_` where
  libstdc++ has `_M_len`/`_M_str`, a `string_view` is {pointer, length} and a
  `tuple` keeps its elements in order, and no name carries `[abi:cxx11]`. Find
  a record by what it is and build it by field type
  (`test/stress_test/verify.jl`). The same goes for a library's file name
  (`Libdl.dlext`), a C path (`/`), and `long`. A weak alias is `T` in a MinGW
  DLL's symbol table and absent from its export directory, so it is not API
  here (`test_alias_signatures_live.jl`), and `clang`'s `__clang_vtable`
  placeholder member sits on different classes.
- ORC deadlocks on unresolved symbols, so the LTO path has
  `_lto_unresolved_symbols`. There is no `dlsym` in a Windows process.
- JIT `.pdata` is registered with `RtlAddFunctionTable` in the dialect-owned LLJIT
  (`JlcsJIT.cpp`). Never call `__register_frame` on COFF; it poisons unwind
  process-wide.
- AOT thunks reach libJLCS: on ELF the thunks library links it (the exception
  buffer); on PE it imports only the wrapped DLL and the CRT, and libJLCS is the
  caller's guard (below). `JITManager.open_thunks_library` opens libJLCS by
  absolute path first. **Never vendor a second copy** — two exception buffers swallow
  every C++ exception.
- **Thunks do not catch on Windows**, JIT or AOT: the dialect lowers `try_call` to a
  plain call there, and libJLCS's `jlcs_guard_*` is the frame that catches. Call a
  thunk only through `JITManager._invoke_call` / `_invoke_void`; a bare
  `ccall(fptr, …)` lets a throw unwind into Julia and ends the process
  (`test_aot_thunks.jl`, probe `throw_void`).
- **Two C runtimes in one process.** Julia links `msvcrt.dll`; RepliBuild-built DLLs
  allocate from the UCRT. Never `Libc.free` library memory, in generated code or
  in a Hub test: wrappers define `libc_free` (bound via `Compiler._pe_crt_dll`).
  Generated code that `Libc.malloc`s storage must also be the code that frees it.
- **A library handle resolves only that DLL's own exports.** On Linux a name looked
  up through libjulia's path reaches libc through its dependencies; on Windows
  `could not load symbol`. A test whose wrapper really calls a libc function names
  the C runtime there (`Libdl.dlpath("msvcrt")`, `test_open_enums.jl`).
- Per-host config lives in `[platform.<host>]`, merged by `apply_platform_overlay`
  inside `load_config`. Anything else that reads a replibuild.toml for build inputs
  must go through it too (registry staging does). Keep Hub bases correct for Linux
  and override on Windows: older RepliBuild ignores the table.
- Relative `[compile]` paths resolve against `root` at load; `save_config` writes
  paths under the project relative with `/`. Never write a machine path into a
  tracked TOML.
- Windows filesystems fold case. Any file named after a C identifier goes through a
  case-safe name (`Slicer.slice_file_stem`); `LUA_YIELD` and `lua_yield` collided.
  A file in a directory the dialect compiles with `-I` (`src/mlir`,
  `src/mlir/IR`) is never named like a C++ standard header in any case:
  `src/mlir/VERSION` was libc++'s `<version>`, and no translation unit of
  libJLCS compiled on Windows (2026-11-28; the file is `JLCS_VERSION`).
  (`test_windows_port.jl`.)
- PE has no RUNPATH. `[link] link_dirs` DLLs are opened before the library, at the
  build's load check and in the wrapper's `__init__` (`_link_dir_dlls`,
  `_link_dir_preload_snippet`).
- A command line holds 32,767 characters. A command that takes one argument per
  translation unit goes through `_args_with_response_file`, which passes a long
  input list as `@file` (llamacpp + Vulkan, 384 TUs, needed ~39,000). llvm-link
  reads the file by Windows rules and clang by GNU rules, where `\` escapes, so
  inputs are written quoted with `/`. A program that never started returns
  `BuildBridge.SPAWN_FAILED`, not 1: check it before blaming the tool
  (`test_response_files.jl`, devtests §19).
- `FILE` is `struct _iobuf`. Bake paths into generated Julia with `repr()` and into
  TOML with `TOML.print`. Read JSON only through `_read_json` (`JSON.parsefile` mmaps
  on 0.21, which blocks deletion, and rejects `use_mmap` on 1.x;
  `test_json_mmap_hygiene.jl` enforces it). `_canon_path` is identity off Windows.
  `/dev/null` passed to `run` is not a path.
- Before believing any "open on Windows" note, check `git log -S` on the symptom.

## Fresh clone

Verified 2026-08-26 by cloning to a tempdir: `Pkg.instantiate`, `runtests.jl` green,
`build.sh` builds, `check_environment` reports tiers. `build.sh` gates on LLVM ≥ 22 (`MIN_LLVM_VERSION`),
`mlir-tblgen`/`llvm-config` major match, and `lib/cmake/mlir` presence. Redo the clone
check before claiming portability again; reading `.gitignore` does not settle it.

## Performance

Where the time goes was measured on Jolt, the largest Hub package
(2026-11-17), and the method is the rule:

- **Measure on a scratch copy, old code and new in the same directory.** A
  `git archive HEAD` checkout beside the worktree runs the old code. Output
  paths are baked into the metadata, the wrapper and the forced unit's skip
  reasons, so two directories never compare equal. Delete
  `.replibuild_cache/project_hash` between runs; the IR cache stays warm.
  The proof of an optimization is the same `LIBRARY_SHA`, the same metadata
  apart from `timestamp`, and the same wrapper and manifests apart from the
  wrapper's two time lines (`# Generated:` and `"generated_at" =>`). An AOT
  thunks library also embeds the path of libJLCS's
  directory in its RUNPATH, so its hash follows the checkout.
- **Julia's profiler does not sample a task waiting on a process**, and its
  counts are thread snapshots, not seconds. Stage wall time comes from
  timestamps on the build's own log lines.
- **A helper asked once per type or per symbol must not scan every function
  or symbol.** Index once and ask the index (`_strong_member_index`,
  `children_by_parent`); `_forced_exportable_ir` asks the symbol set about
  each definition's name. Each of these was quadratic at Jolt's size
  (13,882 functions, 1,306 types, 12,000 forced symbols) and invisible on a
  fixture.
- **A record is looked up by name through one index per wrap, and classified
  once** (2026-12-31, `TypeUtils.with_record_index`, `record_memo`). Both
  generators' entry points (`with_generator_scope`) and `generate_jlcs_ir` run
  inside it; `_fuzzy_struct_lookup` answers from it, and what is derived from
  a record's entry alone (`_table_entry`, `sysv_record_abi`, its alignment,
  `holds_vector`, `conflicted_within`) is kept there. So the record table must
  not change while a generator runs, and a new walk of a record per function
  goes through `record_memo`. (`test_record_index.jl`, which counts reads.)
- A compile of the forced unit parses the library's whole include block:
  count compiles. Rows may be tried together (`_alone_verdicts`); headers
  may not, since one that fails alone can compile after another.
- `parse_dwarf_dump` is linear, about 3 µs a line (llama.cpp: 7M lines,
  21 s). Its cost at oneDNN's size is memory (Not Yet Built), not the scans.
- The first `build` in a process spends about 25 s compiling RepliBuild's
  own code and the first `wrap` about as long, whatever the library's size.
  Neither is precompiled. `precompile(Compiler.compile_project,
  (RepliBuildConfig,))` and `precompile(build, (String,))` recover the
  build's share, at that cost per precompile of the package; a directive on
  `wrap` recovers nothing (the generators are reached by dynamic dispatch),
  so wrap would need a workload that runs one. Not done: John's call.
- **The wrapper-load path is precompiled** (2026-12-19,
  `src/PrecompileWorkload.jl`). Loading a C++ wrapper runs
  `JITManager.initialize_global_jit`, and its Julia half (the JSON read,
  `JLCSIRGenerator`, the checks on the module text) was compiled from nothing
  in every process: about 10 s on Julia 1.13 and 3.4 s on 1.14 per test child
  and per user session, which is why CI's 1.13 dev cells ran 1.5 to 2 times
  longer than the 1.14 ones. The workload runs that half at precompile time
  on vendored metadata (`src/precompile/`, written by
  `test/tools/gen_precompile_workload.jl` from a built fixture) through
  PrecompileTools, which also keeps the JSON reader's specializations; the
  half that calls libJLCS is `precompile`d without being run. It adds 5 to
  7 s to every precompile of the package (about 14 s before).
  - It swallows its own errors, so it can never fail a precompile, and
    `test_precompile_workload.jl` is what says when the vendored set has
    stopped generating. A change to the metadata's format that breaks it
    regenerates the set.
  - It needs no libJLCS, compiler or library, and must stay that way: it runs
    wherever the package precompiles.
  - Measure a change to it in fresh child processes
    (`julia --project=. -e 'import RepliBuild; include(wrapper)'`), on both
    Julias: the test process itself shows nothing, and the two Julias cache
    different things.
  - What a loaded wrapper still compiles is its own generated code, and code
    of RepliBuild that the wrapper's method definitions invalidate (marked
    `# recompile` under `--trace-compile`): about a second on 1.13, not
    looked into.
- **A function that only sometimes calls `build`, `wrap` or `register` must
  not make them part of its own compile** (2026-11-19). `discover` ends in
  `_build_and_wrap`, whose calls were known at compile time, so the first
  `discover` of a session compiled all three before it ran: 87 s to keep a
  file or to write one. They go through `Base.invokelatest` there (6 s, the
  scan's own code). Measure the first call of an entry point with a runtime
  argument (`f(dir, force) = discover(dir; force)`): a literal keyword lets
  the compiler prune the branch and hides the cost.
  (`test_rust_discover.jl`.)

## Open problems

- **C ccall coverage** is measured by `test/tools/c_ccall_coverage.jl` (reads the
  Hub's wrappers and `.so`s as they are; rebuilds nothing; pass the Hub's path
  from a worktree). 2026-11-22, 4.6.0 wrappers after the release sweep, 30 C
  packages: 99.97% net of recipe exclusions, 99.99% with the two
  sibling-reached names counted (zlib's `gzgetc` and mpack's
  `mpack_expect_cstr_match`, callable under their names through a sibling
  symbol), the one miss left being micropython's `mp_decimal_exp`, a trap;
  the same as the 4.5.0 wrappers before it, and 98.6% over 17 packages in
  August. The varargs misses went
  with `[wrap.varargs]` (`@ccall` is a call) and mpack's 31 `mpack_tag_t` stubs
  with the register-class rule (the record's eightbyte classes, not the
  presence of a float). Count `ccall` targets in parsed code, not emitted
  names: a trap stub is not coverage, and a name a recipe's `exclude_symbols`
  drops (glfw's `_glfw*`) is excluded, not missed. Not an open problem any
  more; kept for the method. Read again 2026-12-19 on the 5.0.0 release
  pass's swept copy: 99.98% of 10,747 over 30 packages, the same two names
  left. Read again 2026-11-28 on a copy rebuilt with
  `main`: the same numbers per package, and the thirteen recipes that then
  turned slicing on read the same with it off. No recipe turns it on since
  2026-12-22.
- **Identifier stress** is measured by `abi_fuzz.jl --ident` (a library
  whose records, enums, enumerators, members, functions and parameters are
  named with Julia's keywords, Base's names, the wrapper's own names and the
  names the generators make up). Seeds 1 to 120, as C and as C++: no
  failing check since 2026-11-29 (5,512 checks), where registered 4.6.0
  had 39 of 60 C units and 37 of 60 C++ units of seeds 1 to 60 that did not
  load. On Windows the same seeds are 5,508 checks, first run 2026-11-30:
  one unit failed (38 as C, a library `struct Float64` measured as
  Julia's), and none since the name screen's `:scalar_type`. **The same
  seeds on another host are another batch**: the names are the same and the
  sizes are not. The rules that made it so are under Generators (parameter names;
  the name screen's questions; the declared name of an enum; the
  generator's own fields; a C++ field's record type) and under the JLCS
  dialect (a record of the library in an array).
  - **The classes are a long tail, not a closed list.** Seeds 61 to 120
    were a second batch, read after 1 to 60 was clean: 18 checks failed in
    9 units, for causes the first batch had not drawn (the padding rule, a
    member typed by a library `struct NTuple` or `enum NTuple`, an array
    of a library `struct Cint` in a thunk). A new batch of seeds is a
    reading, not a gate.
  - Known and open: `DWARFParser` (the llvm-dwarfdump reader behind
    `jlcs.type_info`) gives a class the members of a FUNCTION of its name
    (117n's `struct Node` beside `Node(...)`, member `("short", "Cvoid")`).
    The `type_info` of a class with no virtual methods is on no call path,
    so no check fails.
  - **The probe had three wrong readings of its own**, which were 22 of the
    32 check failures left on seeds 1 to 60 after parameter names: a library
    entity named `with` taken for the C wrapper's helper in a C++ wrapper,
    which has none; `_end` taken for the Julia type of `typedef struct … end`
    beside a `struct _end`; a blob's storage field `_data` taken for a C
    member `data`. Before blaming the wrapper for an identifier-mode
    failure, read which Julia name the probe matched.
  - The shape seeds are clean on 1 to 120 (`--seeds=1:120`: no FAIL), and
    every Hub package loads: this is stress, not something a wrapped library
    has shown.
- **C++ coverage** is measured by `test/tools/cpp_thunk_coverage.jl`, the C
  tool's twin (reads the Hub's wrappers, `compilation_metadata.json`,
  `thunk_manifest.json` and the graph manifests as they are; rebuilds
  nothing; pass the Hub's path). The surface is one function per mangled
  symbol net of `exclude_symbols`; bound means a `ccall` target or an invoked
  thunk in the PARSED code (`_mlir_ciface_<m>_thunk` or `…_thunk_inplace`, an
  AOT slot through `_THUNK_SLOTS`, an AOT virtual `thunk_<m>`), never the
  manifest alone;
  every miss is a trap split by the generator's reason text or a drop split
  by what the generator did, or set aside as expected when several C++ entry
  points stand behind one Julia method by design (destructor variants,
  `const`/non-`const` pairs, an rvalue overload beside its twin, two C
  spellings of one integer width), measured over the callable surface.
  2026-11-22, 4.6.0 wrappers after the release sweep, the Hub's indexed C++
  libraries (oneDNN's row is still its 4.5.0 wrapper): 99.64% of 13,210
  callable, the forced unit's functions and the pure virtual rows included,
  40 traps, 7 drops, 725 expected. The traps: 19 pure virtuals with a record
  by value, 16 `long double` by value (13 of them in boostmath's detail
  classes), 4 records with no layout (`std::function`, Vulkan-Hpp's
  `ArrayProxy`), and fmt's `format_error` constructor. The drops: four
  functions in clipper2 and fmt whose overload set collapses to one `::Any`
  signature, imgui's two undeclared varargs, and pugixml's
  `xml_text::data()`, whose Julia name another function has. Jolt is not in
  `index.toml`; `--all` counts it (97.5%, 122 traps, 211 drops). **The tool
  must know every spelling of a thunk's name**: until 2026-11-22 it matched
  only `<m>_thunk`, so every function whose return is built in the caller's
  buffer (`<m>_thunk_inplace`) was counted as dropped, 59 on this
  measurement, under a cause ("dispatch collision") that sent the reader to
  the generator's dedup. Its "thunks in a manifest nothing invokes" line is
  the check: it is 0 when the tool and the generator agree. Read again
  2026-12-19 on the 5.0.0 release pass's swept copy, after thirteen C++
  libraries were added to the Hub: 98.77% of 39,471 over 39 libraries, 373
  traps and 114 drops, of which 234 are Eigen functions passing a 256-bit
  SIMD vector by value, 68 `long double` by value, and 74 overload sets that
  come out as one signature (64 in POCO). A graph manifest's library with no
  `wrapper` key, and an indexed package the Hub copy does not hold, are note
  rows since that day; both stopped the tool before.
- **C++ standard-library types** are measured by
  `test/tools/cpp_type_matrix.jl` (2026-11-23; hand-run, reads no Hub, about
  ten minutes). `test/tools/cpp_type_matrix/<family>/` is one small library
  per type family (`lib.cpp`), the `[types] templates` it needs
  (`family.toml`) and a probe (`probe.jl`) that calls the wrapper from Julia
  and answers one verdict per cell: make, pass by value, pass by reference,
  return by value, return by reference. The tool builds and wraps each with
  the sweep tool, runs the probes in children, and writes `<out>/matrix.md`;
  the last measurement is `docs/updates/CPP_TYPE_MATRIX.md`, and what it
  found is listed under "Confirmed defects — 2026-11-23" below.
  - **Bound is not usable.** The coverage tool reads all of these libraries'
    functions as bound. A function is bound when its thunk is invoked
    somewhere; whether a user has anything to pass it, or can read what it
    returns, is the matrix's question. Before saying a standard type works,
    read its row.
  - **A probe uses what the manual gives a user** (`docs/src/calling.md`,
    `docs/src/std-types.md`):
    the module's functions and types, `create_std_*()`, `Ref(x)`. A `NO WAY`
    is its author's reading, so it shows what was looked for (`nomake`
    checks that the wrapper has no `create_…` function first).
  - **A check the library makes on a value Julia holds is made first on one
    that never left C++** (`intact(control, got, want)`): a check that fails
    on its own control proves nothing.
  - A probe that dies is run again from the case after it and the case is
    CRASH, so a case never relies on an earlier one. A new type is a
    function in a family's `lib.cpp` and a case in its `probe.jl`; a new
    family is a directory.

  (`test_cpp_type_matrix_tool.jl`.)
- **What a C++ variadic call still does not ask** (2026-11-29): whether the
  function may throw (a throw through its `@ccall` is `std::terminate`; the
  non-variadic path sends such a function to a thunk), and whether it is
  virtual (the `@ccall` names the symbol, so a virtual variadic member is
  called statically). Neither is a by-value question, and refusing a
  function that may throw would refuse every Hub variadic: none is
  `noexcept`.
- **A C++ wrapper still writes the padding fields a C wrapper leaves out**
  (2026-11-29). `struct fd { float a; double b; }` is `a::Cfloat;
  b::Cdouble` from GeneratorC and `a; _pad_0; b` from GeneratorCpp. Every
  call is right, since the C++ gate sends such a crossing to its thunk, so
  what differs is the field list and the positional constructor between the
  two wrappers of one header, and across a graph that imports the type.
  Dropping them in C++ means moving `_c_padding_fields_dropped` and its two
  helpers to `Wrapper/Utils/` and asking them in GeneratorCpp's field loop. It
  changes C++ struct field lists, so it is John's call.
- **A `char*` that points into an argument that is not text is read with that
  argument no longer rooted, on the plain-call path** (narrowed 2026-12-24 to
  what `_text_arguments` leaves out). `const char *name(const struct rec *)`
  given `Ref(r)`, or a byte vector at a `void*`: nothing holds it between the
  call and `unsafe_string`. By reading: 3 million calls with a 64-byte record
  gave no wrong answer, since Julia does not write over a small freed object at
  once. Text arguments are held (the Generators invariant). Holding these too is
  the same `held` list, and moves the text of every `char*` getter that takes a
  pointer.
- **Over-aligned records, what the C sret and byval fixes do not cover**
  (2026-10-18, narrowed 2026-10-25, 2026-11-10 and 2026-12-10: storage and
  addresses at 16 and above are `AlignedRecords`', the Generators invariant). GeneratorCpp's own ccall
  path has no aligned buffer, and every alignment DWARF records (the record's,
  a member's, a nested record's) keeps a function off it. An
  alignment only a typedef carries (`typedef struct S T
  __attribute__((aligned(16)))`) is not in clang's DWARF, so a return buffer
  for one is placed by the stand-in; a parameter's slot is read off the IR's
  `byval` and is right. GeneratorC's parameters, its `[wrap.varargs]` path and
  Tier 2 are covered (the invariants above; `test_c_sret_abi.jl`,
  `test_varargs_emission.jl`, `test_sysv_live.jl`).
- **Types of one name that the scope cannot tell apart keep one definition
  between them** (narrowed 2026-12-10 by `_scope_shared_names!`): two C files'
  `struct state`, two units' anonymous namespaces, a class local to a function,
  the toolchain's own types. It is marked `conflict`; a by-value crossing of one
  is an ABI trap, and every other reference by that name gets the kept layout.
  C has no scope to qualify by. Still keyed by the bare name, too: typedef
  names (two `ns::T` typedefs of different types), the header enum walk
  (`ClangJLBridge` names `alpha::Mode` `Mode`; one the DWARF split is dropped in
  `Generator.jl`), and `DWARFParser` (the llvm-dwarfdump reader behind
  `jlcs.type_info`), which merges two virtual classes of one name into one type
  info. A virtual call is right regardless (its slot is the method's own and the
  vptr is at 0 under Itanium; the `virtual_calls` probe of
  `test_scoped_names_live.jl`), but nothing else may read that type info's
  layout for a split class.
- **`Binutils_jll` is held at 2.47.0 or older** (2026-12-29, `Project.toml`'s
  compat `"2.41 - 2.47.0"`). On Julia 1.13 `detect_libstdcxx_version` answers
  `nothing` once the module `CompilerSupportLibraries_jll` is loaded
  (JuliaLang/julia#63967; the fix, #66079, is open and marked for backport), so
  the host platform loses its `libstdcxx_version` tag. `Binutils_jll` 2.47.1 is
  built with `LazyJLLWrappers` and has a platform augmentation, and such a JLL
  compares the platform it was precompiled with to the live one in its
  `__init__` and raises. So `using SparseArrays; using RepliBuild` was an
  `InitError` on a fresh install, 5.0.0 included; RepliBuild first worked, and
  Julia 1.14 does not show it. Only a JLL with BOTH properties does this: of a
  fresh resolve's JLLs, `Bzip2_jll` and `Libiconv_jll` use `LazyJLLWrappers`
  too and load fine. Lift the cap when a Julia 1.13 release has the fix and CI
  runs it; `test_load_order.jl` loads RepliBuild after that module in a child
  and goes red on whichever dependency brings it back. The repository's own
  Manifest is gitignored and can hold an older build: reproduce on a fresh
  environment, never on the checkout's.
- **Registered 3.2–4.1.x still allow LLVM.jl 10 in General** (`["3 - 4.1"] LLVM =
  "9 - 10"` in `R/RepliBuild/Compat.toml`), although none of them handles it:
  their static promotion and Tier 1 code makes the reads 4.2.1 fixed. 3.0–3.1
  predate that code and call only what main still calls on LLVM.jl 10, so they
  keep the range. 4.2.0 is capped at `"9"`.
  4.2.1 was never registered; its fixes ship in 4.3.0. 4.3.0 and later are
  registered, so the resolver prefers them, and the old versions are reached only when another
  package holds RepliBuild back. The fix is a General PR (outward-facing, John
  opens it): split the entry into `["3 - 3.1"]` at `"9 - 10"` and `["3.2 - 4.1"]`
  at `"9"`, which changes exactly the nine versions 3.2.0 to 4.1.1.

### Confirmed defects — 2026-09-26 audit

Re-reproduced from clean builds of library-free fixtures (runner and fixtures in the
gitignored `.claude/audit-2026-09-26/`, `run_all.sh`; each line prints CONFIRMED,
GUARDED or NOT REPRODUCED). Fixed, with the story in CHANGELOG: F1–F3 and F6–F28.
A fix that lives in metadata reaches a Hub package only on a **rebuild** (delete
`.replibuild_cache/project_hash`), not a re-wrap. Every fixed finding has an
in-repo regression test, negative-checked by neutering its fix; the harness is no
longer the only proof. Still open:

- **A by-value type only declared in this binary** (F4, constructor homing) is an
  ABI trap instead of a SIGSEGV, and stays uncallable until the package builds
  with `-fstandalone-debug` (or `-Xclang -fno-use-ctor-homing`). With the
  definition in the DWARF the build also defines the class's inline
  constructors since 2026-11-15 (the DWARF-extraction invariant), so the type
  can then be built from Julia as well as passed. A plain `-g` build cannot
  see such a class's constructors at all (its DIE is a declaration), so the
  pass closes F4 only where one of the flags makes the definition appear;
  neither flag is a default (see Not Yet Built).

Found later, and fixed (2026-11-13): **every pass-by-reference record return in
Tier 2 was moved bytewise out of a dead frame.** The thunk passed its own alloca
as the hidden return pointer and returned the bytes. It was masked because every
by-reference record wrapped until then was trivially relocatable in practice
(its bytes meant the same at any address), and no test returned an object that
points into itself. libstdc++'s short `std::string` is one: its data pointer
came back aimed at the thunk's frame, and its destructor then freed a stack
address. Fixed by the caller's-buffer convention (JLCS invariants);
`test_sret_in_caller_buffer.jl` fails without it.

### Confirmed defects — 2026-11-17 audit

Found by calling 22 library-free probe libraries through the whole pipeline
from Julia. Fixed 2026-11-18, each with a regression test named in the
invariants above: the load-time segfault for a by-value class with a
destructor, enum pointers and references passed by value, Tier 2 pointer
positions that dereferenced anything, base-object constructors bound for
virtual-base classes, static calls for virtual methods, identifiers that broke
the module or added methods to Base, `unsigned __int128`, the `char8/16/32_t`
traps, `extern "C"` functions that throw, alias symbols; then signed
bitfields, by-value `char`, `signed char*` returns, C strings on the `ccall`
paths, C++ globals outside the global namespace, pure virtual methods,
operator names, a record's pointer to a factory class, factories that share
a constructor signature, and a global or no-argument function named like its
struct. Still open:

- **Two library names that collide after a move are refused, not resolved**:
  a library that defines both a struct-named global `conf` and its own
  `conf_`, or a global `conf` beside a function `conf_ptr(void)`. The
  duplicate-method guard refuses the wrap; `_function_alternative` checks
  Julia's names only.
- **Factory constructors take the strict C type of an integer**: `Animal(4)` is a
  `MethodError` (`Animal(legs::Cint)`) while `make_animal(4)` takes any
  `Integer`. Relaxing it changes every factory class's text and makes
  collisions more frequent; `_factory_ctor_plan` must then key on the relaxed
  spelling.
- **A class template instantiated on a pointer type has two spellings**
  (found 2026-11-23): its functions' `class` is the demangler's
  (`Holder<int*>`), its layout is keyed by DWARF's (`Holder<int *>`), and
  `_class_table_key` does not meet them. So `_collect_class_raii` files the
  class's destructor and constructors under a key the thunk generator never
  asks, and a by-value parameter of such a class crosses as a copy of its
  bytes: no copy constructor makes the temporary and no destructor ends it.
  The call itself is right (`test_template_arg_records_live.jl`'s
  `class_with_destructor_by_value` takes either answer). Its Julia names
  differ the same way (`Holder_intmul_Holder` beside `Holder_int_star`).
- **Two C++ types with one Julia name share a typed pointer** (found
  2026-12-04). A type's Julia name drops `&` and `&&`, so
  `function<void (T&)>` and `function<void (T&&)>` are one placeholder
  struct `P`, and a `Ptr{P}` the library returned for one passes where the
  other is taken by reference: `function_arg` checks the pointer's type,
  which is the same. No maker or call method is defined for such a name
  (the JLCS invariants), so only a pointer the library itself hands out can
  be passed wrong. `[wrap.rename_types]` gives the two distinct names, and each
  then has both (2026-12-31); without it nothing changed.
- **clang 21 writes no linkage name on a constructor's or destructor's
  in-class declaration** (read 2026-12-04 on a clang 21.1.8 dump of
  `test/std_function_test`: `C2` and `D2` definitions only, where clang 23
  has `C4` and `D4` on the declarations). The build finds `std::string`'s
  constructor and destructor through those declarations, so its
  `string_layout` had neither, a `std::string` parameter refused a Julia
  `String` and took only a pointer. Whatever else is keyed by a `C4` name
  was not looked at. CI runs LLVM 22 and 23, where
  `test_sret_in_caller_buffer.jl` passes, so the stated minimum of 21 is
  not what is measured.

### Confirmed defects — 2026-11-23 type matrix

Found by `test/tools/cpp_type_matrix.jl` on 22 standard-library probe
libraries (libstdc++, Linux x86-64, thunks compiled at load); every case is in
`docs/updates/CPP_TYPE_MATRIX.md`. Fixed the same day, with the rules in the
invariants above (`test_template_arg_records.jl`): `std::vector<bool>`
returned by value was sized as a `std::vector<T>` and overran its buffer, and
`std::unique_ptr<T[]>` came back in a register where C++ uses a hidden
pointer. Fixed 2026-11-24 (`test_placeholder_references.jl`): a reference to
a smart pointer refused `Ref` of the bytes one is returned as, and a
`std::function*` return was untyped. The matrix was measured again that day
and no case kills the process. Still open:

- **A by-value return with nothing to end, or with no facts, is still moved
  by its bytes** (narrowed 2026-11-27: a type the build's compiler says has
  to be ended is held where C++ built it, the JLCS invariants). What is
  left: a class with a trivial destructor that points into itself, which
  C++ allows and no library measured has; and every package not yet rebuilt.
- **Streams that take no Julia `IO`** (a `std::ostream&` or `std::istream&`
  does since 2026-12-23: the JLCS invariants): a wide one, a
  derived class (`std::ofstream&`) and a pointer (`std::ostream*`); and a
  `std::ostringstream*` the library returned still
  needs the pointer converted by hand at a `std::ostream&`. (A reference to a
  smart pointer takes `Ref` of its bytes, and a `std::function*` return is
  typed, since 2026-11-24: the Generators invariants.)
- **A library's own by-reference class template named `variant` cannot be
  handed back by value** (found 2026-12-25). `returned_std_function_bytes`
  goes by the name, so its return is held as bytes, while a by-value position
  takes the struct its layout gives: a `MethodError`. A standard variant
  passed by its address has no layout, so both sides agree on the bytes.
- **`create_std_basic_string_char()` is zeroed memory** (its method table has
  no constructor), so `String(s)` on a new one is an error (a module's
  `std_string(text)` makes a working one since 2026-12-12, the JLCS
  invariants; the factory itself is unchanged); and
  **`create_std_map_std_string_int()` is a `CppMap{Ptr{Cvoid}, Cint}`**, so a
  `String` key is a `MethodError`.

## Not Yet Built (roadmap, not bugs)

Absence is the default state on this project. A missing feature is an unbuilt piece;
only something contradicting what **is** built is a bug. Log new gaps here, dated, and
don't file them as defects. Never extrapolate a narrow entry into "X is unbuilt" —
read the generator output first. (User-facing C++ RAII — `Managed<T>` finalizers with
DWARF-resolved destructors — **is** built.)

- **Rust, what is left** (2026-11-19; `docs/updates/RUST_FRONT_END.md`
  §21 to §24). A generic function is wrapped only for the types
  `[rust] instantiate` names. Of trait objects and callbacks: a callback
  the library keeps and calls later, a callback that takes a string, a
  slice or a record by value, two Rust function pointers of one kind in one
  call (the library has one function of that signature to be given), a Julia type implementing a Rust trait, a
  function that returns `&dyn Trait`, a `dyn` of two traits. Of ownership:
  building an owning record or an enum with data from Julia (only `String`
  and `Vec` are built), `Box::new` from a Julia value, a type nothing with
  a public path returns, a slice of what is not plain data, a value aligned
  beyond 16 bytes (tiny-skia's SIMD records). Also unbuilt: an `extern "C"`
  function taking a record the C way, a crate with several codegen units,
  `show` for a Rust record (it prints as its bytes), and an object file
  written by libJLCS itself, so that compiling thunks ahead of time needs no
  system `llc` (a machine with only the prebuilt libJLCS gets the JIT
  wrapper; the same holds for C++ AOT thunks). Not checked, and not checkable from Julia: that a value
  borrowing from another does not outlive it, and that a value is dropped
  on the thread that made it (a finalizer runs where the collector does).
  Linux x86-64 is measured on the dev box. Linux AArch64 ran only in CI
  (tier2-linux's arm cell: the three live tests passed there, compiled and
  JIT'd, from 2026-11-20 until the cell was removed on 2026-12-11) and is
  not run now. Windows was never run, and is shelved (Hosts).
- **Handing the calling-convention rules to LLVM** (measured 2026-11-20
  against the LLVM 23.1.5 sources and `main`). LLVM's ABI library
  (`llvm/ABI`) is what `test_sysv_abi_oracle.jl` already diffs the SysV rules
  against. At 23.1.5 it classifies x86-64 SysV and BPF only; on `main` AArch64
  too (AAPCS, Darwin, Win64 kinds); nothing for x86-64 Windows on either.
  MLIR ships the dialect's half (`mlir/ABI`: `ABITypeMapper`, and
  `ABIRewriteContext`, "each MLIR dialect that wants ABI lowering provides a
  concrete subclass"; installed with MLIR 23). ClangIR is in the tree and is
  not a route: distribution clangs are built without it
  (`-DCLANG_ENABLE_CIR=ON`), its call lowering runs on a test target at
  23.1.5, and its `MissingFeatures.h` lists ABI argument info, exceptions and
  thunks among 252 gaps. It also compiles source, where this project reads
  the library that was built. A swap would make `JLCSAbiOracle.cpp` the
  classifier and retire `SysVRecordABI.jl` and the C++ SysV rules. Three
  things block it: the dialect still builds against LLVM 22, which
  has no such library; Tier 3 classifies in Julia with no libJLCS, so C
  would gain a dependency; Win64 has no upstream rules. Until then the oracle
  is the value. Add an AArch64 oracle when the dialect can build against an
  LLVM with `createAArch64TargetInfo`: AArch64 was verified only in CI, and is not run since 2026-12-11. To
  re-measure: `llvm/lib/ABI/Targets/` and the header of
  `clang/lib/CIR/Dialect/Transforms/CallConvLoweringPass.cpp`.
- Toolchain records by value that still trap (narrowed 2026-12-25; `tuple`,
  `optional`, `complex`, `variant`, `expected` and a fixed-extent `span` are laid
  out, above): one with a virtual base, one holding an empty record of more than
  one byte (`alignas`) or an array of them, and anything
  holding a type nothing lays out. libc++'s `tuple` (`__tuple_impl` over
  `__tuple_leaf` bases) has the same shape as libstdc++'s and is not yet
  measured on a libc++ host.
- libdw as the default DWARF reader (2026-11-17). It is opt-in
  (`REPLIBUILD_DWARF=libdw`); John's call. Not holding the dump text is not
  the memory fix by itself: measured peak RSS, readelf against libdw, was
  1.68 against 1.57 GiB on Jolt and 2.41 against 2.21 GiB on llama.cpp. The
  rest is the parser's own tables (next entry), which either reader fills.
- `parse_dwarf_dump` holds the whole `readelf` dump and every DIE as a `Dict`.
  oneDNN's (`libonednn.so`) parse passed a 24 GB cap and was OOM-killed at
  2519a16 (2026-10-29), so a oneDNN build needs most of a 64 GB box. A streaming
  parse, or dropping DIEs the tables never read, would bound it.
- StructGen has its own `_outside_template_args`, a different function from the
  package-level one (it keeps the `<>`, collapses only the outer arguments and
  answers `nothing` without a `<`). Same name, two meanings; renaming one would
  stop a caller picking the wrong one.
- Default `-Xclang -fno-use-ctor-homing` for C++ builds. It restores the definition of
  header-only value types at a fraction of `-fstandalone-debug`'s size, but changes
  every C++ package's metadata, so it needs a Hub-wide measurement first.
  Narrowed 2026-11-15: once the definition is in the DWARF the build defines
  the class's inline constructors itself, so the flag's whole payoff is the
  definition, and a package that wants such a class built from Julia sets
  one of the two flags today (Bullet and box2d already do). Since 2026-12-12
  a `std::string` crosses as text under the flag as without it (the
  `std::basic_string<char>` invariant), so what stands in the way is the
  Hub-wide measurement alone.
- `[wrap] exclude_symbols` does not reach enums or records (2026-11-16): it
  filters functions and globals. An enum or type a recipe wants out has no
  key (Jolt tried it on `EIterationStatus`: "matched nothing").
- Default arguments outside the forced unit's reach (2026-11-15): a free
  function's (no class DIE declares it), an operator's, and a class
  template specialization's members. (A static member's short call is
  built since 2026-12-10.)
- The forced unit's reach (2026-11-15): a free
  inline function or operator, which no class DIE declares; an inline
  destructor nothing emitted (a destructor has no address to take); a
  volatile member; and a second pass for the records the
  forced definitions themselves make visible.
- Array-view Julia-side accessors for the rank-1 thunks, plus rank ≥ 2 members.
- `is_struct_packed` over-classifies padding-free structs (wasted work, not wrong).
- Op verifiers for `ffe_call`, `try_call`, `load/store_array_element`, `ctor_call`,
  `yield`, `marshal_ret`. A computed verifier-coverage guard would also help.
- In-IR virtual-base upcast op (no producer needs one yet).
- vcall for struct-shaped virtual signatures in the op itself (2026-12-12:
  the forced unit's `replibuild_virtual` functions make these calls, the
  JLCS invariant above). Left calling the member's symbol, and named by the
  wrap: a member of a class template's specialization, a class no header
  declares, a row that does not compile, and an ingested library (no
  forced unit). Carrying
  it in the op needs `VirtualCallOp`'s lowering to go through
  `buildCallShape` with the `sysv_args`/`sysv_ret` statements, as
  `try_call` does: a dialect and ABI change.
- A non-pure inline virtual no translation unit emitted has no function row
  (2026-11-18): only pure virtuals get a `vtable_only` row.
- A value for a `constexpr` or in-class `static const` member with no symbol
  (2026-11-18): the metadata lists it in `global_constants`; decoding
  `DW_AT_const_value` is not built.
- C++ ownership, what is left (2026-11-27). An ingested library has no step
  4d and keeps the old by-value behaviour. So does
  a class defined in a source file and anything naming one
  (`std::shared_ptr<Node>` with `Node` in a `.cpp`): the library's own
  destructor and copy-constructor symbols could stand in for the unit's
  functions there, and that is not built. So do a
  record the wrapper emits `mutable` (a class with bitfields and a
  destructor: its storage is already the Julia object, and only a finalizer
  is missing), a factory class returned by value, and a type aligned above
  16. (An `Owned` record's members are written with `RepliBuild.setmember!`, and a
  held container's elements read with `RepliBuild.elements`, since 2026-12-23.) A finalizer runs on the collector's thread, which a
  thread-affine destructor would not accept. The helpers' PE path
  (`dllexport`, the export gate) has not run on a Windows host: the full
  Windows run of 2026-11-28 predates the ownership tests. The build
  cost is one more relink and extraction for a C++ package with such types,
  and a relink is the whole library's code generation again: about ten of
  the 32 minutes of a llama.cpp rebuild (2026-11-28). Folding it into step
  4b's relink is not done; the ownership plan reads the functions the
  forced unit defines, so the two units would have to be planned from one
  extraction.
- Virtual functions implemented in Julia, what is left (2026-12-23). A
  function that takes or returns a class by value is not implementable (for a
  smart pointer returned, spdlog's formatter `clone()`, the design note says
  what it takes), nor is a private pure one; no container of smart pointers is
  made from Julia; a class the DWARF only
  declares (an interface wholly in a header, under plain `-g`) is not seen; a
  `noexcept` method of the object that calls its own throwing function ends the
  process; an ingested library has none.
- `std::function`, what is left (2026-12-02; text built 2026-12-04). A
  signature whose call takes or returns a class by value other than a
  `std::string`, or a `long double`, is not made from Julia nor called (the
  wrap names each). Of strings: a `std::string&` the callee writes is an
  address (`std_string(address)` names it), and so is a
  `const std::string&` it returns, a `std::string_view` is a
  class by value, and wide strings are not text. A pointer or
  reference to an object arrives as `Ptr{Cvoid}` and an enum as its
  integer: typing them from the type's spelling (`Ptr{Item}`, the wrapper's
  enum) is presentation, and not built. The plain-call path of a C++
  wrapper is not collection-safe but for `[wrap] blocking`, and sets no keep rule (the two measured
  limits above): lifting them means every `nounwind` function's wrapper, in
  a library with such types, making its call collection-safe and inside a
  frame the C function can see. A Julia error comes back as the error it
  was, without the backtrace of where the Julia function threw. An
  ingested library has no step 4d. The same caller's-buffer
  return would carry every other record C++ returns through a hidden
  pointer: held by `returned_std_function_bytes` to
  `std::function` on purpose. Not run: Windows (the guard path is not
  collection-safe, the helpers' PE export has not run) and libc++ (the
  unit reads no layout, but only libstdc++ is measured). **John's order
  for these, 2026-12-02:** `std::string` arguments first (built
  2026-12-04), typed pointers after; the backtrace is "worth fixing later; it makes callbacks harder
  to debug"; the two limits stay stated "for now"; the caller's-buffer
  return is widened one type at a time ("keep it narrow; widen per type"),
  never for every such record at once.
- Thread-local globals without an accessor (2026-11-23): a static
  `thread_local` data member (the unit would need its class's definition,
  as the forced unit includes record headers) and an ingested library (no
  IR to read, nothing can be added to it: its thread-local globals keep
  `cglobal`). The accessors' PE path
  (`dllexport`, the export gate) has not run on a Windows host.
- `[wrap.rename]` does not reach a global's accessor, and a scoped accessor
  name that equals another top-level binding (`cfg_depth()` beside
  `cfg::depth`) refuses the wrapper (2026-11-18).
- Julia operator methods (`Base.:<`, `getindex`, call syntax) for C++
  operators (2026-11-18): operators are named functions only. A
  `std::function` is the first case of a wrapper adding Julia call methods
  (2026-12-02: `(f::Ptr{function_…})(args...)` in the wrapper,
  `(o::Owned)(args...)` in `CxxFunctions`). John accepted that spelling and
  noted it is the first such case: it settles nothing for operators.
- **macOS** (2026-11-09; the classifier was never the whole of it). Mach-O
  keeps DWARF out of the dylib (a `.dSYM` from `dsymutil`: the extractor must
  run it and point the dumper there), GNU readelf does not read Mach-O (so
  `parse_dwarf_dump` needs an llvm-dwarfdump dialect, or a GNU objdump built
  with Mach-O BFD), there is no dynsym (`_runtime_symbol_names` needs the
  exports trie, `nm -gU` / `dyld_info -exports`, and C symbols carry a leading
  underscore), and the link flags differ (no `-Bsymbolic`: two-level namespace
  binds a dylib to itself like PE; `@loader_path` for `$ORIGIN`;
  `-install_name`; `-no_uuid` for a reproducible link). Apple's arm64 PCS also
  departs from AAPCS64 (empty records dropped in C++, variadics on the stack):
  `kHostAbi` `#error`s on `__APPLE__`. Prototype on an Intel Mac runner first;
  x86-64 macOS already has its classifier.
- A record that IS one 16-byte SIMD vector, by value on SysV (2026-11-16):
  `struct { __m128 m; }` goes in one XMM register (SSE, SSEUP), which needs a
  vector-typed `regs` statement the dialect does not have (`<4 x float>`,
  `<2 x double>`, `<2 x i64>` by the lane type). A vector in a union with
  its lanes is not this case and crosses today.
- AAPCS64 homogeneous vector aggregates (a record holding a SIMD vector), and
  Windows on ARM (2026-11-09). Both refused by name.
- The prebuilt libJLCS (`JLCS_STATIC_LLVM`) on Windows and macOS
  (2026-11-25, raised in review of the Yggdrasil recipe). The export list is
  a GNU version script, so the static build is ELF only. A `.def` file for
  PE and an exported-symbols list for Mach-O would do the same job, as
  Yggdrasil's `L/LLVMDowngrader` does with `LLVM_full_jll`'s archives on
  every OS. Windows would gain a libJLCS with no MSYS2 MLIR to build it;
  macOS is refused at load for other reasons (the macOS entry above).
- Codegen `.ll → .so` still shells to clang; not internalised. (The linker it
  starts is the bundled LLD for C on Linux since 2026-11-17; C++, Windows and
  the AOT thunks library still link with the system's.)
- STL factories size containers from `get_stl_container_size`'s table. GeneratorCpp's
  DWARF `byte_size` lookup never matches: STL records are not in
  `struct_definitions` (0 hits across 57 metadata files, 2026-10-02).
- Graph mode (2026-10-30) runs end to end for a CMake project configured with
  Ninja, from a directory of the project or from a `[dependencies]` checkout
  (`[graph] dependency`, 2026-11-10). Not built: other
  `[wrap]`/`[compile]` keys per library (`[types]` is, 2026-12-23), a
  project-level fast path (every build configures, runs every generator step
  and compiles each `[graph.types.<target>]` table's checks again), and
  parallel metadata extraction.
- **The owner's ownership kind for an imported type** (2026-12-10, found by
  `test_graph_units_live.jl`; the coordinator made it a follow-up, to be
  designed against the scoped type keys). A later library of a graph that
  returns or takes by value a type an earlier library owns compiles its own
  ownership row for it (`_with_linked_records`) and its wrapper holds a
  `Kind` constant of its own, whose functions are found in its library and
  call the owner's destructor and constructors through its own handle,
  which is ELF only (a PE handle sees its own exports). It works: one Julia
  type, each object ended by the library that built it, and `byvalue` /
  `lend` take an object of the other library's kind when the C++ names are
  equal; a name spelled two ways is a refusal naming both types and both
  libraries (`CxxObjects._refuse_kind`), never a wrong call. To build:
  (1) the owner's type manifest records its `Kind` constant for the type
  (`TypeImports.jl`); (2) the importer's wrapper binds `const _RB_OWN_k =
  <owner>._RB_OWN_j` and passes the owner's `LIBRARY_PATH` to `slot`,
  `byvalue` and `lend` for it (GeneratorCpp); (3) the importer's build skips
  the ownership row for such a type and keeps only the facts its generator
  reads. An owner that never returns or takes the type by value has no
  `Kind`, and the importer keeps its own.
- Cross-library types in graph mode, what Option 1 left out (2026-11-10;
  `docs/updates/CROSS_LIBRARY_TYPES.md` 6.9): hoisting a header-only type two
  siblings use but no common dependency does (each keeps its own, reported);
  imports between Hub packages linking each other (`link_dirs`), which need
  registry dependencies and `use()` through `Base.require`. Also: a header
  enum B's DWARF lacks is emitted from the header as `Cint` where A's DWARF
  says `unsigned int` (2026-10-31). (A class with no members of its own has an
  entry since 2026-11-14, bases included, so `graph_subclassed` sees it.)
- Graph mode for CERN ROOT (2026-10-30), measured in `docs/updates/ROOT_RECON.md`.
  **ROOT is John's stated end goal** (2026-12-09: "my end goal is cern root from
  replibuild"), so unfinished graph-mode work is ranked by it.
  Linux only: ROOT on Windows is MSVC, and its CMake refuses MSYS2 CLANG64. Every
  ROOT library's dictionary needs ROOT's own patched LLVM/Clang 20 and cling built
  first (31.9 min on 4 cores for `rootcling`'s closure); a system
  LLVM can replace only the bundled LLVM half, and only 20.1.x. First wrap set:
  Core, Thread, RIO, then MathCore → Matrix → Hist.
  - Built 2026-12-09: the generators. The project's own build makes the tools
    and the libraries a dictionary declares (`GraphGenerators`, above), which
    for ROOT is `rootcling_stage1`, `rootcling` and each dictionary's
    dependency libraries. Measured on the fixture only; **not yet run on
    ROOT**. The recon's other route, replaying each dictionary command with
    its `-s` and `.pcm` directory pointed at RepliBuild's output, is
    ROOT-specific surgery on a command line and was not taken.
  - Built 2026-12-10: the generated units in graph mode (the rule on graph
    libraries' units under DWARF extraction). On Core, Thread and RIO no row
    was skipped for a header or an include directory, so one unit group per
    library holds there; the relinks are where the units' time goes.
  - Not built, in the order ROOT will meet them (a reading of the recon and of
    this file, to be replaced by what the first ROOT wrapper shows):
    same-named nested types and enums, a
    registry that vendors ROOT's whole tree (`lib/*.pcm`, rootmaps,
    `include/`, `etc/`), the size of the DWARF parse, and libCling running
    inside Julia.
- `[wrap.rename_types]` in a graph project, where it is an error at load
  (2026-12-31). It needs one table over the graph's libraries, as `[wrap]
  blocking` has: a type is renamed by the library that owns it, the libraries
  after it import the chosen name from `type_manifest.json`, and a key has to
  match in one of them. Types the build names after a renamed one
  (`vec<3, float>_anon1`) keep that name.
- A C record with a member whose type is spelled with a doubled underscore
  (`uv__queue`) can be written before that type and come out as a byte blob
  (found 2026-12-31 on libuv's `uv__io_s`): the struct order looks a member's
  raw spelling up in a table keyed by sanitized names. Every access is right.
- A `std::vector` whose element is itself a `std::vector` (or any type with no
  Julia layout in the wrapper) gets a method table but no `CppVector` factory,
  with a warning (2026-11-13; clipper2's `Paths64`/`PathsD`). A factory needs
  an element type `CppVector{T}` can hold. (A Julia `Vector{Vector{T}}` goes
  where one is taken by value or by any reference, an out-parameter included,
  since 2026-12-07.)
- **Boost is wrapped a library at a time** (2026-10-31): Hub `boostfilesystem`,
  `boostcharconv`, `boostjson`, each `boostorg/boost` with `submodules` set to
  the closure `tools/boostdep/depinst/depinst.py` computes (the guide's Boost
  section has the recipe). Not built: a `std::string` table without the
  instantiation TU (below). (A `std::string` returned by value is a `String`
  since 2026-11-13, above.)
- Arrays, what is left (2026-12-07; John chose arrays after text, and this is
  what the first pull request did not build).
  - **Of out-parameters** (built 2026-12-07 as copy in, call, copy back): a
    function that KEEPS the address of the vector it was given holds a
    temporary that is gone when the call returns (true of a `const&` too;
    nothing says so, and such a function needs a module's maker, `std_vector_int(…)`). The elements are copied
    twice a call. No Hub
    package has a reader beside its writing twin, or a pointer overload
    beside an out vector: both rules are measured on the fixture alone.
    clipper2's `Clipper64` cannot be made from Julia at all (its constructor
    is implicit, which the inline-constructor pass skips), so its `Execute`
    was called through `ClipperD` and `ClipperOffset`; of llama.cpp's three
    such functions `gguf_write_to_buf` was called and the two
    `llama_model_loader` constructors were not.
  - **Complex numbers, what is left** (2026-12-25): one returned, alone or in a
    vector, is the wrapper's struct (`convert(ComplexF64, z)`), and a
    `std::complex<double>*` takes no `Vector{ComplexF64}`.
  - **Pairs and tuples, what is left** (2026-12-25): one returned is the
    wrapper's struct (`convert(Pair, x)`); one with a string, a container or any
    other element that is not plain data, at a position or a member of its own
    (the `pair` and `tuple` forms of `CxxContainers` read and build one inside a
    container; taking them at a position means `container_key` naming them there,
    returns kept out, and `_container_param_spelling`'s rules for the two forms);
    one whose value cannot be made at compile time (an element with no `constexpr`
    default constructor); a pointer to one; one inside a `std::function`'s signature.
  - **Views, what is left** (2026-12-23): one by a reference that is not `const`;
    one returned by `const&`; a member. `f(span<const T>)` beside `f(span<T>)`: a vector goes to neither, as in C++.
  - **Of `std::initializer_list<T>`** (built 2026-12-23, the JLCS
    invariants): of elements C++ builds in place and cannot copy
    (`json_ref`, `table_init_pair`). (A list of pairs or tuples is built since
    containers are.) A list position spelled `::Any` (a type
    taken only by reference) beside a sibling that is `::Any` too is one
    signature, and the dedup refuses both as before.
  - **A library's own array class that owns its elements**, nominated by its declarations (`data()`,
    `size()`, a constructor from a pointer and a count or from two pointers):
    Jolt's `Array` where it is not `std::vector`. The compiler's question
    covers such a class already. Bullet's `btAlignedObjectArray` and imgui's
    `ImVector` have no `data()` and are not arrays by it.
  - A pointer element is `Ptr{Cvoid}`, and a fixed array's enum element its
    integer.
  - A class element whose C++ name the demangler writes otherwise than the
    DWARF (a pointer or a `const` inside its template arguments: `int
    const*` against `const int *`) is found no struct and is refused with
    that reason; so is an element aligned above 16, a `long double` and a
    128-bit integer. An integer literal's suffix (`2ul`, `2UL`) is matched
    since 2026-12-08.
  - Not read from Julia: a `std::vector<T>*` whose type no parameter, member or other
    return names. (A vector that is a member of a struct is read and
    written since 2026-12-23. A `std::array` element is a tuple since 2026-12-08.)
  - **Containers of values, what is left** (2026-12-25): an element written in place
    (`elements(x)[i] = v`: the unit has no function that sets one); a map whose
    entries are values; one beside another sequence of the same element
    (`std::deque<bool>`), where neither takes a vector.
  - **Members, what is left** (2026-12-23): a `std::function` member; a smart pointer
    to a string, which is a `Ptr{Cvoid}`; a bitfield, which keeps its accessors; a member of
    a union; an object member of a class C++ does not copy as bytes, assigned whole; a
    member type `[wrap] surface_types_only` drops still has its row in the library.
  - **Read in place, what is left** (2026-12-23): writing or inserting a map's
    entry; a maker of an optional, a variant or a tuple; whether a `Ptr` to a
    library's own container class was `const` (`At{W}` types only the pointers the
    module has no struct for).
  - **Containers, what is left** (2026-12-23): `stack`, `queue` and
    `priority_queue`; an element C++
    cannot copy, which a by-value return could move out; `std::expected`;
    a container in a `std::function`'s signature; a global one. Beside each other,
    two containers of one size take a held object ambiguously, as two arrays do.
    `Ptr` elements are `Ptr{Cvoid}`. An ingested library has no step 4d. Only
    libstdc++ is measured.
  - **Fixed arrays, what is left** (2026-12-08): a member of a struct is
    still the struct's field (John's call); a pointer to one; one of
    `long double` or of a class that is not plain data; one inside a
    container other than `std::vector`, or in a `std::function`'s signature;
    a global `std::array`; a library compiled as C++11; a library's own
    fixed array whose name is not `array` (`Vec3` with `data()` and `size()`
    keeps its struct, which is right). Of the Hub, only earcut has one (a
    vector of `std::array<double, 2>`), called on a scratch copy.
  - One vector type under two spellings (a function described from its
    demangled name writes `std::vector<…>` where the DWARF writes
    `vector<…>`) is two rows and two constants; every call is right. Function
    rows are merged by the type the compiler states (`fn_type`); array rows
    are not.
  - An ingested library has no step 4d. Not run: Windows
    (the two functions' PE export), libc++ (the unit reads no layout, but
    only libstdc++ is measured), AArch64.
- Text, what is left (2026-12-05; John, 2026-12-04 and 2026-12-05: a
  callback's own call, then members, then "Finish text": views, a string
  with its own allocator, a `const std::string&` return, all built). (A string member is assigned with `RepliBuild.setmember!`, and one inside an
  `optional` or a `variant` is read and written with it, since 2026-12-23. The elements of a `std::vector<std::string>` are a `Vector{String}`
  since 2026-12-07, the JLCS invariants on arrays.) A
  `std::string*` return is an address nothing reads (it may be null or an
  array). A function
  that keeps the string it is given is refused a Julia string only where
  its class deletes the overload for a temporary; one with no such twin, or
  a free function, still takes one and keeps freed memory. A
  `std::map<std::string, int>` made from Julia takes no
  `String` key. A global `std::string` has only its pointer accessor. A
  view of characters inside a container that is no array, view or list (a set's element, a
  map's key), one a `std::function` or a virtual function hands to a Julia function, and a wide
  one returned, is still its struct; a `std::vector<std::string_view>&` the function fills takes no
  Julia strings. Of text beside `std::string` (2026-12-25, the JLCS invariants): `const wchar_t*`;
  a type one overload reads and another writes, told apart by nothing else, which stays the one
  signature it was; a member of a library's own string class; an element of a container.
  The Hub's counts for all of these are in
  `.claude/std-scan-2026-12-05/` of the main checkout (a scan of type
  spellings, approximate).
- **`long double` by value is a trap on every tier** (scoped 2026-11-03, not
  built). The scalar is x87 extended precision: SysV passes it in memory and
  returns it in `ST0`, which `ccall` cannot reach, so Tier 3 can never carry
  it and a C package stays shimmed. A thunk could: LLVM has `x86_fp80`,
  `map_cpp_type` already spells a `long double` member `f80`, and
  `_table_entry` refuses only the bare scalar (`:opaque`). The design, if it
  is ever wanted: cross it through Tier 2 as a 16-byte carrier
  (`NTuple{16, UInt8}`: the thunk loads and stores `x86_fp80` from the slot,
  no ABI change beyond declaring the type) with explicit Julia conversions
  to and from `Float64`/`BigFloat`, never an automatic `fpext`/`fptrunc`
  behind a flag, which would round 64-bit mantissas to 53 silently. Route
  C-linkage functions that cross one to Tier 2 like vectors; keep records
  holding one refused on SysV returns (`sysv_trap_reason`). Live tests:
  SysV with poisoned registers, Win64, and `abi_fuzz`, whose 62 `XFAIL`s per
  60 seeds are exactly this type. Payoff measured on the Hub: 5 stubs in
  boostcharconv (`to_chars(long double)` and kin) and 3 in fmt, no consumer
  behind them, and MSVC's `long double` is a `double`, so Windows-native
  libraries rarely expose it. About three days with both hosts verified.
- STL members that live in the C++ runtime library (2026-10-16, corrected
  2026-11-13). On Linux they bind: a `[types] templates` entry instantiates
  every member in the library itself (stl_test: 205 `basic_string` members
  defined, none undefined), and a member a library calls in libstdc++ without
  instantiating it resolves through the library's OWN handle, since glibc's
  `dlsym` searches a library's dependency tree (382 of 382 undefined `std::`
  symbols across the Hub's C++ libraries, once nm's `@GLIBCXX_…` version
  suffix is cut from the name; with it on, none resolve, which is what the
  earlier entry measured). `extract_stl_method_symbols` admits such a member
  to the table (`runtime_library`) and `initialize_global_jit` pre-flights
  every callee through the handle and binds a foreign one on the engine at
  that address (`_preflight_callees`, `register_symbol`), never through
  `RTLD_DEFAULT`. What stays unbound: Windows/libc++, where a DLL handle sees
  only its own exports (`libc++.dll` exports the extern-template members, so
  a named search of it would be the shape), and a container a library uses
  but does not list in `[types] templates`, which has no table at all. AOT
  thunks need nothing: the thunks library leaves a libstdc++ callee undefined
  and binds it at `dlopen` from the global scope, where Julia's bundled
  libstdc++ comes first; ABI-compatible for `basic_string`, and a symbol newer
  than Julia's copy would miss there.
- `std::string` without the instantiation TU (2026-11-13; what the
  `std::string`-by-value decoder would want): a table built from the
  libstdc++ the library's handle resolves (its `nm -D`, filtered to
  `basic_string<char>` members the handle binds) instead of from the
  library's own symbols. Not built: it reads another library's symbol table
  at build, a step away from the compile's own DWARF as the source of truth,
  so it is John's call. A `[types]` key that merely skipped the TU would give
  a half table (only the members the library itself calls) and was refused.

## Maintaining this file

- Keep it lean. When you fix something, put the story in the pull request's
  description under a `## Changelog` heading (dated title, what shipped, what was
  found, which tests), and add a line here only if it creates a rule a future
  session must follow. **A PR never edits `CHANGELOG.md`** (John, 2026-11-14): open
  PRs conflicted on its Unreleased section, so that section is compiled from the
  merged PRs' `## Changelog` headings when a release is registered.
- Derived claims (counts, line numbers, versions, test totals) are what rot. Prefer
  naming the test that computes them over writing the number. Avoid `file:line`
  citations; name the function.
- The file is tracked: no machine-local paths.
