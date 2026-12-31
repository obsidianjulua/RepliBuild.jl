# Before the next registration

## For the release after 5.1.0

Nothing is listed yet. `main` is 5.1.0 plus #287 (the llvmcall slicer takes
in the bodies of the functions a slice calls; that path is outside what a
release claims).

## 5.1.0

**Registered as 5.1.0 on 2026-12-31** (JuliaRegistries/General#183760; tag
`v5.1.0` at `611050d6`). Every box below is checked: this section is the
record of that release.

When it was written, `main` was 5.0.0 plus #257 to #286, none of it in a
registered version. **The version is 5.1.0** (John, 2026-12-26). How RepliBuild is
called does not change, and a wrapper name that moves keeps its old form
(`<name>_held`, `<name>_ptr`, `<name>_struct`). Two things a user can meet,
both stated in the release notes: after a rebuild some C++ functions return
a Julia value where they returned a handle, and a `[graph]` recipe with
entries in a top-level `[types]` table, which were ignored without a word,
is an error naming the table to move them to. The notes are
`docs/src/release-notes.md` and `CHANGELOG.md`, compiled from the merged
pull requests.


- [x] Publish libJLCS 4.0.0: release `jlcs-v4.0.0` and its entries in
      `Artifacts.toml` (the steps are in `deps/jlcs_jll/README.md`).
      **Published 2026-12-24** from `aa081af2`; the x86-64 build was run
      through the artifact before upload (the pkg suite and five live
      files), the AArch64 build was not run. The
      dialect's ABI is 4 since the change that keeps a caught C++ exception
      (2026-12-23): four C API functions, and no change to an op, an attribute
      or a thunk's convention. Until it is published an install with no local
      build of the dialect refuses the 3.0.2 it would download.
- [x] Say in the release notes what happens to a package with compiled
      thunks (`aot_thunks = true`): it keeps working (#275). The library's
      soname is `libJLCS.so.4`, so a thunks library linked against
      `libJLCS.so.3` is not used; the wrapper compiles its thunks each time
      it loads and warns once. Wrap it again to make loading fast. One
      without `compilation_metadata.json` beside its library still refuses
      to load until it is wrapped again. **Said** in the 5.1.0 section of
      `docs/src/release-notes.md`, under "A new `libJLCS`, 4.0.0".
- [x] The type matrix on the code being released: 393 cases, 360 work, none
      wrong, none crashing (`docs/updates/CPP_TYPE_MATRIX.md`; 157 of 223
      at 5.0.0).
- [x] The Hub rebuilt on the code being released, with every red read
      (oneDNN left out). **2026-12-26**, `hub_sweep.jl` as a rebuild on
      `main` at `975c2a70` (#282's merge; this branch changes no source
      file): 63 packages, 63 clean, none with a problem. Every package with
      compiled thunks has its thunks library. Before the run, imath's deep
      test had two lines that pinned the refusal of a real number at a
      `float` parameter; they are updated in the Hub (110 of 110).
- [x] CI green on the code being released, the push: every cell.
      **2026-12-30**, on `19dd741d` (#286's merge): Tests on both Julias,
      Docs, and the whole dev suite on each of its four cells. The push on
      the release documents' merge (`76804634`) had one red cell, a test
      probe that compared process-wide object counts across a collection
      (#285, test only). After the Hub rebuild on `975c2a70`, the only
      changes outside tests and documents are `Project.toml`'s version and
      its `Binutils_jll` bound (#286: on a fresh install RepliBuild did not
      load after a package that loads `CompilerSupportLibraries_jll`, on
      Julia 1.13), so that rebuild stands. Commits after `19dd741d` that
      change documents only do not move this box.
- [x] The registration. Requested on `611050d6` on 2026-12-30; the
      registry's automatic checks passed and it was merged on 2026-12-31
      (UTC). Not in it: the dialect's own JLL (`JLCS_jll` is 3.0.2 in
      General; JuliaPackaging/Yggdrasil#16290 for 4.0.0 is open), which
      RepliBuild does not depend on.

## 5.0.0

**Registered as 5.0.0 on 2026-12-20.** Every box from
here down is checked: the rest of this file is the record of that release.

Written 2026-11-27. `main` is 4.6.0 plus the pull requests merged since (#140
to #167), and none of that is in a registered version. This is what has to be
true before the next one is registered.

**State on 2026-11-29:** the release is 4.6.1, on branch `release/4.6.1`
(pull request #168). Everything below is checked except the Windows run
(section 1), CI on the merge commit, and the registration itself.

**State on 2026-11-30:** the Windows run is done on the release commit
(section 1). It found one defect, a library struct or enum named like a
Julia number type, fixed in the pull request that checks section 1's boxes.
That pull request moves the release commit, so CI (section 5) is read on its
merge, and its new live fixture has run on Windows only until then.

**State on 2026-12-01:** that pull request is #170, merged as `404ff02`, the
same files as its head `34ac144`. The head passed CI's 12 cells, so its live
fixture has now run on Linux x86-64 and AArch64 too. `CHANGELOG.md` has
#170's two entries, added by the pull request that adds this paragraph. Open:
the type-matrix box (section 1), CI on the release commit (section 5), and
the registration.

**State on 2026-12-02:** #174 (`std::string` under libc++) was merged, as
`ed7d8438`, and the Linux checks were made again there. Everything was green
but one: a rebuild of the Hub's llama.cpp aborted, because #174 loads the
freshly linked library a second time in the build process. That is fixed in
#175, where the build no longer loads the library at all (its check runs in
a child process; John, 2026-12-02: "Fix it"), and which also carries #174's
changelog entries and the release notes it made stale. #175's merge is the
release commit. Open: #175 on the Windows box
and the type-matrix box (section 1), CI on the release commit (section 5),
and the registration.

**State on 2026-12-19:** Windows and Linux AArch64 are paused (John): no CI
cell, no check before a registration, and a warning when RepliBuild loads
there (`RepliBuild.host_support`; the user-facing statement is
`docs/src/support.md`). Section 1's two open boxes are struck, and the CI box
(section 5) asks for Linux x86-64 alone. The runs recorded in section 1 stay
as the record of what last ran on Windows.

**The version is 5.0.0** (John, 2026-12-19). A recipe line that wrapped on
4.6.0, `"Any"` in `[wrap.varargs]`, is refused now (#185), and the support
page allows that only in a major release. The 4.6.1 sections of
`CHANGELOG.md` and `docs/src/release-notes.md` are headed 5.0.0.

**The release pass of 2026-12-19**, on `main` at `5a8a22d2`, Linux x86-64
only. Everything the earlier sections checked on the December commits was
measured again on the code being released; the numbers are in
`CHANGELOG.md`'s verification block.

- CI on that commit, the push: 7 of 7 (pkg and unit on two Julias, the whole
  dev suite on LLVM 22 and 23 with both, Docs).
- The installed copy: 37 of 37 checks on Julia 1.13.4 and on 1.14.0-beta1.
- The type matrix: 223 cases, none wrong, none crashing.
- `abi_fuzz`, seeds 1 to 120, as C and as C++: no FAIL in shape mode (5,506
  checks) or identifier mode (5,512).
- The Hub sweep as a rebuild, on a copy of 62 packages without oneDNN: 56
  clean, six red, none a defect of this release:
  - Hub tests that are behind the engine, to be updated in the Hub before it
    is rebuilt on this release: bullet3 and jolt (the count of compiled
    sources, 156 and 147; jolt's deep test also allocates a 64-byte-aligned
    class with `malloc`), jsoncpp (three expectations that pin gaps now
    closed), concurrencpp (a raw pointer used after its owner's last use).
  - boostmath: its export-table check, as at 4.6.0, the open decision below.
  - abseil, not indexed and never wrapped: a graph library that exports only
    constants stops the build. Not a gate; listed under "Not Yet Built" in
    `CLAUDE.md`.
- Coverage on the swept copy: C 99.98% of 10,747; C++ 98.77% of 39,471 over
  39 libraries.

**After the pass, 2026-12-20: #251 to #253, `main` at `689609a6`.** The six
red packages were taken up, and three engine changes came out of them.

- The Hub tests named above are updated (bullet3, jolt, jsoncpp,
  concurrencpp).
- boostmath: decided, the recipe names its internal namespace in
  `exclude_symbols`. Writing that pattern showed that patterns were matched
  against the return type printed in front of a function template's name;
  they are matched on the function's own name now (#251). earcut's recipe
  loses the second pattern it carried for this.
- abseil builds, wraps and loads: a library of globals, a whole call left to
  the linked library, generated rows numbered per library, and a module
  giving way to a type of its name (#252).
- jsoncpp's last broken test: a Julia string reaches the `std::string`
  overload where a `const char*` one stands beside it (#253).
- Each pull request's CI was 7 of 7. On the merge of all three, the push:
  7 of 7, with the whole dev suite on each of its four cells.
- On that commit, on the Hub copy: abseil rebuilt, jsoncpp, tinygltf,
  yamlcpp, boostmath and earcut wrapped again, re2 tested again; all ok.
- Measured again on that commit: the installed copy, 37 of 37 checks on
  Julia 1.13.4 and on 1.14.0-beta1; the type matrix, 223 cases, every cell
  as on the pass.
- Not run again on that commit: the fuzzer and the whole Hub sweep.

Nothing is open: 5.0.0 was registered on 2026-12-20.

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

**Paused 2026-12-19: no further run is made here before a registration.** What
follows is the record of the two runs that were made.

CI's Windows cells ran the two suites that need no compiler, until
2026-12-19. The suite that compiles and calls libraries never ran there.

**Run once, on `main` at `67ce2f7` with #155 (2026-11-28; Windows 11, MSYS2
CLANG64, Julia 1.13.3, system LLVM/MLIR 23.1.4):** the pkg suite 137 of 137,
the unit suite 11,281 of 11,281, the dev suite 84 of 93 jobs, the fuzzer
with no FAIL on seeds 1 to 60, and the type matrix with no CRASH. What that
run found is #154 and #155.

**Run on the release commit, `main` at `38b3611` (2026-11-30; Windows 11,
MSYS2 CLANG64, Julia 1.13.3, system LLVM/MLIR 23.1.4, `libJLCS` built from
the 3.0.2 sources):** the pkg suite 139 of 139, the unit suite 12,474 of
12,474, the dev suite 91 of 99 jobs, the fuzzer with no FAIL on seeds 1 to
60 (2,786 checks, as C and as C++), and the type matrix with no CRASH. The
eight red jobs are the seven expected ones below and
`test_identifier_names_live.jl`, whose probe stated an offset for an
eight-byte `long`.

**Identifier stress, run on Windows for the first time** (seeds 1 to 120,
5,508 checks): four checks failed in one unit, 38 as C. A library `struct
Float64` held in another struct was measured as Julia's `Float64`, on every
host; it shows where the struct is not eight bytes. Fixed in the pull
request that checks these boxes.

**Run again with that fix:** the pkg suite 139 of 139, the unit suite 12,554
of 12,554, the dev suite 92 of 99 jobs (the seven expected, each with the
same failing assertions as on the release commit), identifier stress with no
FAIL on 5,508 checks, and seeds 1 to 60 unchanged.

- [x] `libJLCS` built again on the box (the dialect is 3.0.2), and
      `check_environment()` reports both tiers live. (Built with `build.sh`:
      in a checkout that already holds a 3.0.1 build, `Pkg.build` answers
      "already built", since it asks for the dialect's ABI number, which did
      not move. An installed 4.6.1 is a new folder and builds.)
- [x] `test/runtests.jl`, `test/unit.jl` and `test/devtests.jl` run on the
      release commit. The totals are above.
- [x] **Expected red**, each read again on this run, and none a wrong call
      the release claims to make right. The two cases #154 left to be looked
      at were called directly: a `std::tuple`, a `std::array`, a
      `string_view` and an `optional` read the libc++ way hold the library's
      values, and a `std::function` taken by value takes the value there
      (`fn_apply(unsafe_load(p), x)` is right; a pointer is a `MethodError`
      before any call):
  - `test_sret_in_caller_buffer.jl`, `test_tier2_pointer_args_live.jl`: a
    Julia `String` is not taken for a `std::string` parameter under libc++
    (named in the release notes as a limit on Windows). Both pass since
    #174 (2026-12-01), which builds the string: measured on its branch on
    the same box, the dev suite is 94 of 99 jobs;
  - `test_toolchain_byvalue_live.jl`, `test_template_arg_records_live.jl`:
    the tests pin libstdc++'s member names and layouts;
  - `test_rust_build_live.jl`, `test_rust_thunks_live.jl`,
    `test_rust_wrap_live.jl`: Rust is not supported on Windows yet.
- [x] **Never run on a Windows host**, so read by name whether green or red:
  - `test_cxx_objects_live.jl` passes (75 of 75; #156's invariants hold
    under libc++);
  - of the six live tests added after that run, five pass:
    `test_argument_names_live.jl`, `test_padding_class_live.jl`,
    `test_cpp_padding_class_live.jl`, `test_cpp_varargs_byvalue_live.jl`,
    `test_register_slot_live.jl`. `test_identifier_names_live.jl` was red
    for its probe alone (the offset after `long _anon1[2]`, 8 where `long`
    is four bytes) and passes with the probe stating `2 * sizeof(Clong)`.
- [x] The four files this list named to be read on Windows: three pass
      there (`test_tls_globals_live.jl`, `test_type_mapping_live.jl`,
      `test_placeholder_references_live.jl`); the fourth,
      `test_template_arg_records_live.jl`, is in the expected red above.
      (#154.)
- ~~[ ] The type matrix measured there once, with its table in
      `CPP_TYPE_MATRIX.md` beside Linux's.~~ Struck 2026-12-19 (Windows is
      paused); the measurement stands as a reading. Measured again on the
      release commit: 161 cases with the verdicts of 2026-11-28 (57 work, 24 opaque,
      18 not taken, 3 refused, 18 no way, 5 wrong, 28 error, 8 absent), none
      kills the process. The five "wrong" are the probes' reading: four
      expect a `String` where a returned `std::string` is the C++ object
      there (a limit the release notes name), one decodes a tuple in
      libstdc++'s order. The table is not in the document, because about 28
      of its cases measure the probes, which spell types the libstdc++ way
      (#155). Whether this was a gate or a reading was John's call; it is a
      reading since the pause.
- ~~[ ] #175 on the Windows box.~~ Struck 2026-12-19 (Windows is paused).
      The run was never made, so this is what no Windows host has shown:
      every build there starts a child process for the load check, and the
      two questions #174 and the STL table ask of a library are read from
      its export table. Nothing of it has run on a Windows host beyond CI's
      pkg and unit cells:
  - `test_sret_in_caller_buffer.jl` and `test_tier2_pointer_args_live.jl`,
    which #174 made pass;
  - `test_single_load_live.jl`, whose fixture's Windows half has never been
    compiled;
  - the Hub's llama.cpp built once, which no Windows run with #174 did.
- [x] Every failure is fixed, or named in the release notes as a limit on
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
      moved by one, for `replibuild_own.cpp`. After #170 and #174,
      2026-12-02: the nine C++ packages that record a `std::string` layout
      rebuilt on the same copy. Eight clean at `ed7d8438`, with the library
      bytes of 2026-11-29; llama.cpp aborted there and is clean with #175,
      with the same bytes, as are pugixml, stl and clipper2 rebuilt once
      more at #175's last commit. The other 37 packages were not rebuilt
      again.)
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
      (#168; the sweep asked for no fix. #170 was merged after that, and its
      two entries were added on 2026-12-01.)
- [x] The version number is chosen (John) and `Project.toml` carries it.
      (4.6.1, 2026-11-29.)
- [x] CI is green on the release commit: Tests on Linux x86-64, Tier 2 on
      LLVM 22 and LLVM 23, and Docs. (Until 2026-12-19 this box also asked
      for Tests on Windows and, until 2026-12-11, for both on AArch64; the
      counts that follow are from then. On #168 at `3b3f6898`: 12 of
      12 green, 2026-11-29. On #170 at `34ac144`, since then the last commit
      that touches `src/` or `test/`: 12 of 12 green, and its merge,
      `404ff02`, has the same files. On `main` at `ed7d8438`, #174's merge,
      2026-12-02: Tests 6 of 6 on the push, Docs, and Tier 2 dispatched by
      hand, 5 of 5; but that commit cannot build llama.cpp and is not the
      release commit. On #175 at `5b709ef`, the last commit that touches
      `src/` or `test/`: 12 of 12 green. The box is checked on #175's merge
      commit on `main`, where Tests run on the push and Tier 2 is dispatched
      by hand. On `main` at `5a8a22d2`, the push, 2026-12-19: Tests 2 of 2,
      Tier 2 4 of 4 with the whole dev suite on every cell, Docs. The release
      commit is the merge of the release branch, which adds documents, the
      version and one hand-run tool's fix; the box is checked on that merge.
      On `main` at `689609a6`, the merge of #251 to #253, 2026-12-20, the
      push: Tests 2 of 2, Tier 2 4 of 4 with the whole dev suite on every
      cell (LLVM 22 and 23, Julia 1.13.2 and 1.14.0-beta1), Docs. That is
      the last commit that changes `src/` or `test/`. What `main` has on top
      of it is documents: `afa2c157`, #254's merge (the changelog, the
      release notes, the CMake page and this file; its Docs run passes, and
      no test run starts for it, since no test's input changes), and the
      commit that checks this box. The box is checked on that. A later merge
      that changes `src/` or `test/` opens it again.)
- [x] The installed copy works: `Pkg.add` from the repository at the release
      commit into a throwaway environment, then build, wrap and use a small
      C, C++ and Rust project. (2026-11-29, the release branch, no local
      libJLCS: `Pkg.test` passes, and 35 of 35 checks pass on Julia 1.13.4
      and on 1.14.0-beta1. Again on `main` at `ed7d8438`, 2026-12-02: the
      same on both.)
- [x] The docs site is being served before the tag is made. (`stable/` and
      `dev/` both answer, 2026-11-29; check again on the day.)
- [x] Registration, on John's go. (5.0.0, 2026-12-20, from `main` at
      `174e9992`, whose tree is the one in the registry:
      JuliaRegistries/General#181485, opened 17:17 UTC, every AutoMerge
      guideline met, merged 17:32 UTC. The tag `v5.0.0` and its GitHub
      release were made by TagBot the same hour, and the docs site serves
      `v5.0` as `stable`.)

**The dialect's library.** A change of the dialect's ABI is slated for a
version and its libJLCS release is cut with it (John, 2026-12-07; the rule
is in `CLAUDE.md` under `Builder/Toolchain/JLCSLibrary.jl`). A branch that moves the
ABI adds a box here for publishing that libJLCS version. None is slated as
of 2026-12-07: the dialect's ABI is 3 and the published library is 3.0.2.

## Not gates

- `JLCS_jll` in General. The release ships with the download
  `Artifacts.toml` names, and moves to the JLL when it exists.
- A 4.5.x release carrying the same fixes: decided on its own.
- Building a `std::function` from a Julia function, two types with one name,
  Rust on Windows, macOS.
- Windows and Linux AArch64, while they are paused (2026-12-19).

## Decisions that are John's

- ~~The ownership model (section 2).~~ Decided 2026-11-27.
- ~~The version number.~~ 5.0.0 (2026-12-19; slated as 4.6.1 on 2026-11-29).
- ~~boostmath's export-table check: the engine keeps hidden records out of
  the generated unit, or the recipe excludes them.~~ The recipe excludes
  them (2026-12-19, #251).
- ~~Whether the Windows matrix measurement is a gate or only a reading.~~
  A reading: Windows is paused (2026-12-19).
- ~~Whether bullet3's old `Int128` names stay as aliases.~~ They do not
  (2026-12-02, "Accept rename"). #170 binds
  `btConvexHullInternal::Int128` as `c_Int128`, and eight top-level names
  of the Hub's bullet3 wrapper move with it. The bare name cannot be kept:
  a library struct bound as `Int128` inside the module is the defect.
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
