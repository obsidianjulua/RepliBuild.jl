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
- `JLCS_VERSION`: the binary's own version (`3.0.2`), independent of RepliBuild's.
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

## Where RepliBuild takes the library from

`JLCS_jll` is registered in General (3.0.2+0, from JuliaPackaging/Yggdrasil#15725)
and is a dependency in `Project.toml`. `src/Builder/JLCSLibrary.jl` picks, in
order:

1. a local build, `src/mlir/build/libJLCS.<dlext>`;
2. `JLCS_jll`'s library, when the JLL's major version is `ABI_VERSION` and it
   has a library for the host (x86-64 and AArch64 Linux, glibc and musl).
   Pkg downloads it with RepliBuild, at `Pkg.add`;
3. the lazy `JLCS` entry of `Artifacts.toml`, a release of this repository,
   downloaded the first time Tier 2 needs it.

`REPLIBUILD_JLCS` forces `local`, `jll`, `artifact` or a path. A JLL of
another dialect ABI is passed over, never an error, so a branch that changes
the ABI runs on its own release (below) while General still has the old JLL.
RepliBuild never loads the `JLCS_jll` module: its `__init__` opens the
library, which would put a libJLCS in every process that loads RepliBuild,
beside a local build when there is one. It reads the JLL's `Artifacts.toml`
where Pkg installed it instead.

For glibc Linux the JLL and this repository's release are the same
tarballs (same `sha256`, same tree hash), so the two sources are one
directory under `~/.julia/artifacts`.

## A release on this repository

The `JLCS` artifact comes from a release of this repository. It is the route
for a dialect version Yggdrasil does not have yet.

1. Bump `src/mlir/JLCS_VERSION` (and `ABI_VERSION` if the dialect's interface
   changed), and `version` in `yggdrasil/build_tarballs.jl` to match.
2. Build, from an environment with BinaryBuilder on Julia 1.12:
   `julia +1.12 --project=<env> deps/jlcs_jll/build_tarballs.jl`
3. `julia deps/jlcs_jll/write_artifacts_toml.jl https://github.com/obsidianjulua/RepliBuild.jl/releases/download/jlcs-v<VERSION>`
4. Create the release `jlcs-v<VERSION>` with the two `JLCS.v<VERSION>.*.tar.gz`
   files from `./products` (`gh release create ... --latest=false`), then
   commit `Artifacts.toml`. Upload exactly the files step 3 hashed.

Run step 2 from this directory: the tarballs land in `./products`, which is
where step 3 reads them.

**A change of `ABI_VERSION` is published from its own branch, before it
merges.** CI's Linux `runtests` cells have no local build. On such a branch
the registered `JLCS_jll` is the old dialect and is passed over, so they load
the published release, and the branch is red until its `Artifacts.toml`
names a release of the new number. The release is a tag of its own and
`main`'s `Artifacts.toml` still names the old one, so neither waits on the
other: build from the branch, publish, commit `Artifacts.toml` to the branch.
The branch keeps `JLCS_jll`'s compat bound as it was: no JLL of the new
number exists yet for the resolver to find.

## A new `JLCS_jll` version

A JLL is not a repository you write: Yggdrasil builds the recipe and
publishes `JuliaBinaryWrappers/JLCS_jll.jl` for you. The recipe is
`J/JLCS/build_tarballs.jl` there, merged as JuliaPackaging/Yggdrasil#15725.

`yggdrasil/build_tarballs.jl` is that recipe, kept here so the two builds
stay one (`test_jlcs_abi_version.jl`). It is written to Yggdrasil's own rules
(`AGENTS.md` and `.agents/skills/reviewing-prs/SKILL.md` in their
repository; read them before changing it):

- The source is the commit of the dialect's release tag, with
  `tag="jlcs-v$(version)"`, which their build checks the hash against. So a
  new dialect version is tagged (the release above) before its recipe moves.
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

Before a recipe change goes to Yggdrasil, in a checkout of it, with its own
environment:

    cd J/JLCS
    julia --project=../.. build_tarballs.jl --verbose --deploy=local

then load `~/.julia/dev/JLCS_jll` in a fresh environment on Julia 1.10 (the
`julia_compat` floor) and on a current one, and run RepliBuild's Tier 2 tests
with `REPLIBUILD_JLCS=<JLCS_jll.libJLCS_path>`, or `REPLIBUILD_JLCS=jll` in
an environment that has the new JLL.

For a later dialect change the loop is: bump, tag and release here (the
section above; the branch runs on that release), move the recipe's `version`
and commit, open the Yggdrasil PR, and once General has the new JLL move
`JLCS_jll`'s compat bound in `Project.toml` to it (`"<ABI>.0.0"`, or the
first version with a fix RepliBuild needs, as `"3.0.2"` is for the
register-slot fix). From then on the JLL is what Linux users load. A new
`JLCS_VERSION` inside one ABI goes the same way, compat bound included if
RepliBuild needs that release's fix.

Keep the release route and `Artifacts.toml`: they are how a branch runs
before Yggdrasil has its JLL. The ABI check is what catches a RepliBuild
paired with the wrong `JLCS_jll` if a bound is ever set wrong: a JLL whose
major is not `ABI_VERSION` is passed over by its version, and a library that
reports another ABI than its JLL's version says is refused before use.
