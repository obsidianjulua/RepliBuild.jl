# The JLCS dialect as a binary

The dialect's sources are `src/mlir`. Everything here is about shipping the
library built from them, so a machine without a system LLVM/MLIR can run
Tier 2. The sources do not move: the binary is built from this repository at
a commit.

| File | What it is |
|---|---|
| `build_tarballs.jl` | The BinaryBuilder recipe, building this working tree. |
| `yggdrasil/build_tarballs.jl` | The same build from a pinned commit: the file that goes to Yggdrasil. |
| `write_artifacts_toml.jl` | Writes the package's `Artifacts.toml` entries from `./products`. |

Two numbers, both in `src/mlir`:

- `ABI_VERSION`: one integer. libJLCS exports it and RepliBuild refuses a
  library that reports another. Bump it with any change to what Julia
  generates for the dialect or calls in it (an op, an attribute, a thunk
  convention, a C API signature).
- `JLCS_VERSION`: the binary's own version (`4.0.0`), independent of RepliBuild's.
  Bump it for every published build; a change of `ABI_VERSION` is a new major,
  and the major is always `ABI_VERSION` (CMake refuses anything else).

The library's soname is the dialect's: `libJLCS.so.<ABI_VERSION>`, a link to
`libJLCS.so.<VERSION>`. CMake sets it after `add_llvm_library`, which would
give the library LLVM's version (`libJLCS.so.23.1jl` from `LLVM_full_jll`, as
3.0.0 was). So a build against another LLVM keeps its name, and the name
moves only when `ABI_VERSION` does. A thunks library records the soname of
the libJLCS it was linked against: across a soname change every AOT package
is wrapped again, and RepliBuild refuses one that was not
(`JITManager.open_thunks_library`).

## How a dialect version is released

**On this repository, and only here.** A version of the dialect is a release
of this repository (`jlcs-v<VERSION>`), named by the lazy `JLCS` entry of
`Artifacts.toml`, and that is the whole procedure. Publishing a JLL to
Yggdrasil is not a step of it, or of any procedure here: it happens only
when John decides to, by hand. Nothing in this repository opens a Yggdrasil
pull request, registers anything, or needs a JLL to be registered in order
to work.

1. Bump `src/mlir/JLCS_VERSION` (and `ABI_VERSION` if the dialect's interface
   changed), and `version` in `yggdrasil/build_tarballs.jl` to match (the
   file is held equal to the local recipe; see below).
2. Build, from an environment with BinaryBuilder on Julia 1.12:
   `julia +1.12 --project=<env> deps/jlcs_jll/build_tarballs.jl`
3. `julia deps/jlcs_jll/write_artifacts_toml.jl https://github.com/obsidianjulua/RepliBuild.jl/releases/download/jlcs-v<VERSION>`
4. Create the release `jlcs-v<VERSION>` with the two `JLCS.v<VERSION>.*.tar.gz`
   files from `./products` (`gh release create ... --latest=false`), then
   commit `Artifacts.toml`. Upload exactly the files step 3 hashed.

Run step 2 from this directory: the tarballs land in `./products`, which is
where step 3 reads them.

**When: with a version of RepliBuild, not per branch.** A change of
`ABI_VERSION` is slated for the next version and is not held for a release
(John, 2026-12-07: "it shouldn't be gated but slated for the next version
when its time to do that"; until then the rule here was to publish from
the branch before it merged). A branch that moves `ABI_VERSION` does step 1
and stops there: it builds the library locally (`src/mlir/build.sh`), is
judged on that build, creates no release and no tag, and lists the new
libJLCS version in `docs/updates/NEXT_RELEASE.md`. CI's Linux `runtests`
cells have no local build and load the published library, so they are red
on that branch until steps 2 to 4 are run, when the version is cut. The
release is a tag of its own, so cutting it changes nothing for a checkout
whose `Artifacts.toml` still names the old one.

## An installed `JLCS_jll`

`JLCS_jll` is registered in General (3.0.2+0, from
JuliaPackaging/Yggdrasil#15725). It is **not** a dependency of RepliBuild:
`Project.toml` has no entry for it, and no install downloads it. When a
user's environment happens to have it, `src/Builder/Toolchain/JLCSLibrary.jl` uses it.
The order is:

1. a local build, `src/mlir/build/libJLCS.<dlext>`;
2. an installed `JLCS_jll`'s library, when the JLL's major version is
   `ABI_VERSION`, it is not older than this checkout's own
   `src/mlir/JLCS_VERSION`, and it has a library for the host (x86-64 and
   AArch64 Linux, glibc and musl). Every release bumps `JLCS_VERSION`, so a
   JLL is never older than the library RepliBuild itself names, and there is
   no separate floor to move;
3. the lazy `JLCS` artifact, downloaded the first time Tier 2 needs it.

`REPLIBUILD_JLCS` forces `local`, `jll`, `artifact` or a path. A JLL that
fails the version checks is passed over, never an error, so an old or a
newer JLL in someone's environment changes nothing. RepliBuild never loads
the `JLCS_jll` module: its `__init__` opens the library, which would put a
libJLCS in the process before anything asked for one, beside a local build
when there is one. It finds the package as `using JLCS_jll` would and reads
its `Artifacts.toml`. `deps/build.jl` makes the same reading, and fetches
nothing when it finds one.

For glibc Linux the 3.0.2 JLL and this repository's `jlcs-v3.0.2` release are
the same tarballs (same `sha256`, same tree hash), so the two sources are one
directory under `~/.julia/artifacts`. On musl only the JLL has a library,
so there a JLL older than this RepliBuild's dialect version means no
prebuilt library and the local build, exactly as with no JLL: the price of
never running an older library without a word.

## The Yggdrasil recipe

`yggdrasil/build_tarballs.jl` is the recipe Yggdrasil has as
`J/JLCS/build_tarballs.jl` (JuliaPackaging/Yggdrasil#15725), kept here so the
two builds stay one (`test_jlcs_abi_version.jl`). Keeping it in step is part
of step 1 above; sending it to Yggdrasil is not, and is John's decision alone,
made by hand. It is written to Yggdrasil's own rules (`AGENTS.md` and
`.agents/skills/reviewing-prs/SKILL.md` in their repository; read them before
changing it):

- The source is the commit of the dialect's release tag, with
  `tag="jlcs-v$(version)"`, which their build checks the hash against. So a
  dialect version is tagged (the release above) before its recipe could go
  there.
- Platforms start from `supported_platforms()` and each exclusion is a
  `filter!` with a comment saying what breaks. What builds: x86-64 and
  AArch64 Linux, glibc and musl.
- Every `Dependency` has a `compat` bound that the standard-library JLL of
  the oldest Julia in `julia_compat` satisfies.
- GCC 10, the version `LLVM_full_jll` 23 is built with.
- Two licences are installed: this repository's, and `LLVM_full_jll`'s, since
  LLVM's and MLIR's code is linked into the library.
- The recipe sets no soname: the dialect's CMake does. Moving the recipe to
  another `LLVM_full_jll` with the same sources is a new build of the same
  JLL version; a new soname (a new `ABI_VERSION`) is a new JLL version.

To check a recipe change against Yggdrasil's build, when John has decided to
send one, in a checkout of Yggdrasil with its own environment:

    cd J/JLCS
    julia --project=../.. build_tarballs.jl --verbose --deploy=local

then load `~/.julia/dev/JLCS_jll` in a fresh environment on Julia 1.10 (the
`julia_compat` floor) and on a current one, and run RepliBuild's Tier 2 tests
with `REPLIBUILD_JLCS=<JLCS_jll.libJLCS_path>`, or `REPLIBUILD_JLCS=jll` in an
environment that has that JLL. A JLL is only ever an option for a user:
RepliBuild's own releases of the dialect do not wait for one.
