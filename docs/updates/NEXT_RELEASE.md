# Before the next registration

Written 2026-11-27. `main` is 4.6.0 plus the pull requests merged since (#140
to #167), and none of that is in a registered version. This is what has to be
true before the next one is registered.

**State on 2026-11-29:** the release is 4.6.1, on branch `release/4.6.1`
(pull request #168). Everything below is checked except the Windows run
(section 1), CI on the merge commit, and the registration itself.

A box is checked by the pull request, or the run, that makes it true, with
the evidence in that pull request. Nothing is registered while a box is open,
unless John strikes the line. It is a gate, not a roadmap: what waits until
after the release is at the end.

## What "stable" means in this release

- **C is stable through `ccall`** (John, 2026-11-27: "c stable is ccall").
  The promise covers a C library built from source and called through the
  plain calls its wrapper makes.
- Outside the promise: `[wrap.tier1]` (function slices run through
  `llvmcall`), `[link] enable_lto`, and `ingest`.
- C++ and Rust make no such claim in this release.

## 1. A full run on a Windows box

CI's Windows cells run the two suites that need no compiler. The suite that
compiles and calls libraries does not run there.

**Run once, on `main` at `67ce2f7` with #155 (2026-11-28; Windows 11, MSYS2
CLANG64, Julia 1.13.3, system LLVM/MLIR 23.1.4):** the pkg suite 137 of 137,
the unit suite 11,281 of 11,281, the dev suite 84 of 93 jobs, the fuzzer
with no FAIL on seeds 1 to 60, and the type matrix with no CRASH. What that
run found is #154 and #155.

**To run on the release branch** (John; `release/4.6.1`, pull request #168),
before registration. From a CLANG64 shell or from Julia started anywhere:

```
git fetch origin
git checkout release/4.6.1
julia --project=. -e "using Pkg; Pkg.instantiate(); Pkg.build(\"RepliBuild\")"
julia --project=. -e "using RepliBuild; RepliBuild.check_environment()"
julia --project=. test/runtests.jl
julia --project=. test/unit.jl
julia --project=. test/devtests.jl --processes
```

- [ ] `libJLCS` built again on the box by `Pkg.build` (the dialect is 3.0.2
      on this branch), and `check_environment()` reports both tiers live.
- [ ] `test/runtests.jl`, `test/unit.jl` and `test/devtests.jl` run on the
      release commit. The release pull request records the Julia and LLVM
      versions and the three totals.
- [ ] **Expected red**, each read on the last run and none a wrong call the
      release claims to make right. Any OTHER red job is new and is read
      before registration:
  - `test_sret_in_caller_buffer.jl`, `test_tier2_pointer_args_live.jl`: a
    Julia `String` is not taken for a `std::string` parameter under libc++
    (named in the release notes as a limit on Windows);
  - `test_toolchain_byvalue_live.jl`, `test_template_arg_records_live.jl`:
    the tests pin libstdc++'s member names and layouts;
  - `test_rust_build_live.jl`, `test_rust_thunks_live.jl`,
    `test_rust_wrap_live.jl`: Rust is not supported on Windows yet.
- [ ] **Never run on a Windows host**, so read by name whether green or red:
  - `test_cxx_objects_live.jl` (red on the last run for stating libstdc++'s
    names and sizes; #156 made it state the invariant, unverified there);
  - the six live tests added after that run: `test_argument_names_live.jl`,
    `test_identifier_names_live.jl`, `test_padding_class_live.jl`,
    `test_cpp_padding_class_live.jl`, `test_cpp_varargs_byvalue_live.jl`,
    `test_register_slot_live.jl`.
- [x] The four files this list named to be read on Windows: three pass
      there (`test_tls_globals_live.jl`, `test_type_mapping_live.jl`,
      `test_placeholder_references_live.jl`); the fourth,
      `test_template_arg_records_live.jl`, is in the expected red above.
      (#154.)
- [ ] The type matrix measured there once, with its table in
      `CPP_TYPE_MATRIX.md` beside Linux's. Measured on the run above: 161
      cases, none kills the process. The table is not in the document,
      because about 28 of its cases measure the probes, which spell types
      the libstdc++ way (#155). Whether this is a gate or a reading is
      John's call (below).
- [ ] Every failure is fixed, or named in the release notes as a limit on
      Windows. None is left unread.

## 2. C++ ownership

A C++ object returned by value is built in a buffer and its bytes are then
copied into a Julia value. Three things are wrong with that today:

- **An object that points into itself is invalid in Julia's hands**:
  `std::list`, `std::map`, `std::set`, `std::unordered_map`, a short
  `std::string` inside a `pair`, an `optional` or a `filesystem::path`,
  `std::wstring`, `std::u16string`. These are the matrix's ten WRONG cases.
- **Nothing ends it.** No destructor runs on the bytes.
- **A by-value pass lends where C++ moves**, and a value moved into a
  parameter can be used again afterwards.

- [x] The model is decided (John's call) and written into `CLAUDE.md`: what
      holds such an object on the Julia side, what ends it, what a by-value
      pass does to it. (John, 2026-11-27: "by value and whatever best
      supports that". The object is held where C++ built it and ended by its
      own destructor; a by-value pass copies where C++ can copy and moves
      where it cannot.)
- [x] No call hands Julia an object that is invalid where Julia holds it.
      (Where the build's compiler described the type. The exceptions are
      named in `CLAUDE.md` under Not Yet Built: a class defined in a source
      file, a graph library, a class with a trivial destructor that points
      into itself.)
- [x] Such an object is ended once, or the wrapper says in words that it is
      not. (A return the wrapper could not hold has a comment beside its
      call and a line in the wrap report.)
- [x] Using a value after it was moved is an error, never a read of a dead
      object.
- [x] A unit test and a live test for each rule, each negative-checked.
      (`test_cxx_objects.jl`, `test_cxx_objects_live.jl`,
      `test_ownership_unit.jl`, `test_ownership_unit_live.jl`.)
- [x] The Hub packages that return such types are wrapped again and their
      deep tests pass. The pull request counts them. (Six: bullet3,
      clipper2, fmt, jolt, llamacpp, pugixml, rebuilt on a copy of the Hub
      on 2026-11-28. 74 types described, 86 returns held in place, 49
      by-value passes copied or lent, one return the wrapper says it cannot
      hold. Every deep test passes. Two Hub tests pin the number of
      compiled sources and need one more, `replibuild_own.cpp`, when the Hub
      itself is rebuilt: bullet3's and jolt's `test.jl`.)

## 3. The type matrix

Measured 2026-11-27 with the ownership change: 193 cases; 111 work, 32 are
opaque handles, 20 take no plain Julia value, 5 are refused, 22 have nothing
to pass, 3 are errors, none is wrong, none kills the process. (2026-11-24:
98 work, 10 wrong.)

- [x] Measured again on the release commit, on Linux. **No CRASH and no
      WRONG.** (2026-11-29, the release branch with libJLCS 3.0.2 from the
      artifact, Julia 1.13.4: the same 193 cases with the same verdicts.)
- [x] The three errors are fixed or explained in the document's reading.
      (Explained: "The three errors". None is a wrong call.)
- [x] `docs/updates/CPP_TYPE_MATRIX.md` is that measurement, with the reading
      brought up to date.

Not a gate unless John says so: building a `std::function` from a Julia
function, which is most of the 24 cases with nothing to pass.

## 4. C through `ccall`

Measured 2026-11-28 with `main` at `67ce2f7`, on copies of the Hub's
packages (the Hub itself was not touched).

- [x] `test/tools/c_ccall_coverage.jl` on the swept Hub loses no function
      against the 4.6.0 reading (10,315 of 10,316). (2026-11-29, on the
      release sweep's copy: 10,313 of 10,316 by symbol, 10,315 with the two
      names reached through a sibling, over 30 packages; the one miss is
      micropython's `mp_decimal_exp`, a trap, as at 4.6.0.)
- [x] `test/tools/abi_fuzz.jl` on the usual seeds fails nowhere but the
      expected `long double` cases. (Seeds 1 to 60, both modes: 120 units,
      2,804 checks, no FAIL; all 68 expected refusals are `long double`. C
      mode also refuses ten functions with a stated ABI trap, a packed or
      float-bearing record of 16 bytes or less by value. Run again on the
      release branch, 2026-11-29: the same 2,804 checks with no FAIL, and
      identifier mode on seeds 1 to 120, 5,512 checks, with no FAIL.)
- [x] The thirteen Hub C recipes that turn slicing on pass their deep tests
      on plain calls too. The evidence for a `ccall` promise has to be a
      `ccall` run. (Each rebuilt with `[wrap.tier1] enable = false`: no
      wrapper contains an `llvmcall`, and every deep test passes. As the
      tests are written, eleven of them assert that slices exist, and those
      assertions are the only ones that fail on a plain-call build; the run
      that passes has that one testset follow the recipe's own setting.)
- [x] The support page says what is stable and what is outside it, in the
      words of "What stable means" above. (`docs/src/support.md`, "What is
      stable".)

**Not in the claim, and worth knowing.** Under identifier stress
(`abi_fuzz.jl --ident`: C identifiers that are Julia syntax words, Base
names or names the wrapper itself uses), 39 of 60 C units gave a wrapper
that does not load, or a wrap that is refused, on registered 4.6.0. Since
2026-11-28 no check fails on those seeds, as C or as C++. A second batch
(seeds 61 to 120) loads every unit and still fails 18 checks in 9 units;
`CLAUDE.md` lists them under Open problems. The shape seeds are clean on 1
to 120.

## 5. The release itself

- [x] **The Hub sweep, as a rebuild**
      (`julia --project=. test/tools/hub_sweep.jl <hub>`): two fixes since
      4.6.0 are made at build time. Every package is clean, or its failure
      is explained in the release pull request. (2026-11-29, with the
      release branch, on a COPY of the Hub's 46 packages, oneDNN left out:
      45 clean, every deep test passing, a compiled thunks library wherever
      a recipe asks for one, no source fetched again. boostmath's
      export-table check is red, 8 of 9, as at 4.6.0; its decision is still
      John's, below. The Hub checkout itself is not rebuilt: when it is,
      bullet3's and jolt's `test.jl` need their count of compiled sources
      moved by one, for `replibuild_own.cpp`.)
- [x] **The release notes say what a user upgrading must do**
      (`docs/src/release-notes.md`, "v4.6.1"):
  - a package with compiled thunks is wrapped again, because the library's
    name changed, and because thunks compiled before the register-slot fix
    keep the old code;
  - a Julia string is refused where a function may write into it, and a
    byte buffer is passed there;
  - a C struct of 16 bytes or less with padding beside a `float` or
    `double` (`struct { float a; double b; }`) loses its `_pad_N` field
    where Julia's alignment makes the same gap, so its positional
    constructor takes one argument fewer (`fd(a, b)`), and passing it by
    value works; one whose gap Julia cannot make is refused by value
    instead of passed wrong. No Hub C struct changes; a re-wrap applies it;
  - thread-local globals and the two by-value return fixes reach a package
    on a rebuild;
  - after a rebuild, a C++ function that returns a container, a smart
    pointer or a class with a destructor by value returns the object itself
    (`x[]` is the bytes it used to return), and a by-value parameter gets a
    copy;
  - `clean` keeps downloaded sources.
- [x] **A libJLCS with the register-slot fix is published**: a new release
      of the same dialect number, and an `Artifacts.toml` that names it.
      (2026-11-29: dialect 3.0.2, release `jlcs-v3.0.2`, x86-64 and AArch64.
      `test_register_slot_live.jl` fails on the published 3.0.0 and 3.0.1
      and passes on 3.0.2; CI's Linux and AArch64 cells download it.)
- [x] `CHANGELOG.md`'s section is compiled from the merged pull requests'
      `## Changelog` headings, after the sweep's own fixes have landed.
      (#168; the sweep asked for no fix.)
- [x] The version number is chosen (John) and `Project.toml` carries it.
      (4.6.1, 2026-11-29.)
- [ ] CI is green on the release commit: Tests on all three hosts, Tier 2 on
      LLVM 22, LLVM 23 and AArch64, and Docs. (On #168 at `3b3f6898`, the
      last commit that touches `src/` or `test/`: 12 of 12 green,
      2026-11-29. The box is checked on the merge commit on `main`, where
      Tests run on the push and Tier 2 is dispatched by hand.)
- [x] The installed copy works: `Pkg.add` from the repository at the release
      commit into a throwaway environment, then build, wrap and use a small
      C, C++ and Rust project. (2026-11-29, the release branch, no local
      libJLCS: `Pkg.test` passes, and 35 of 35 checks pass on Julia 1.13.4
      and on 1.14.0-beta1.)
- [x] The docs site is being served before the tag is made. (`stable/` and
      `dev/` both answer, 2026-11-29; check again on the day.)
- [ ] Registration, on John's go.

## Not gates

- `JLCS_jll` in General. The release ships with the download
  `Artifacts.toml` names, and moves to the JLL when it exists.
- A 4.5.x release carrying the same fixes: decided on its own.
- Building a `std::function` from a Julia function, two types with one name,
  Rust on Windows, macOS.

## Decisions that are John's

- ~~The ownership model (section 2).~~ Decided 2026-11-27.
- ~~The version number.~~ 4.6.1 (2026-11-29).
- boostmath's export-table check: the engine keeps hidden records out of the
  generated unit, or the recipe excludes them.
- Whether the Windows matrix measurement is a gate or only a reading.
- ~~Whether a 4.5.3 follows.~~ It does (2026-11-29): pull request #169
  against `release-4.5`, five fixes ported. Three things in it a caller can
  see are his to accept: listed in that pull request.
- Whether `[link] enable_lto` should default to `false` for C. Today a C
  recipe written by hand without the line gets the experimental mode, which
  is outside the stable claim; `discover` writes the line.
- Whether identifier stress is a gate (section 4's note). Clean on seeds 1
  to 120 in both modes on the release branch, so the question is open only
  for a batch not yet drawn.
- ~~Whether the four enum types #160 renamed keep their old names.~~ They
  do, as aliases (2026-11-29, #168).
