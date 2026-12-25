# Support and versions

What a RepliBuild release promises, which releases get fixes, where it runs,
and what to do after you update.

## What is stable

**Wrapping C is stable.** The promises on this page hold in full for a C
library that RepliBuild builds from its source and that you call through the
plain calls its wrapper makes.

Outside that promise:

- **Three experimental keys**, listed under
  [Experimental keys](config.md#Experimental-keys). `[wrap.tier1]` and
  `[link] enable_lto` call a C function through the library's compiled code
  embedded in the wrapper, instead of through the library file. `[ingest]`
  wraps a library you compiled yourself, without its source. A recipe that
  sets none of them, and keeps the `enable_lto = false` line that `discover`
  writes, makes plain calls.
- **C++ and Rust.** Both are tested on every pull request and neither is
  called stable yet: a release may still change what their wrappers return
  or accept. The [Changelog](release-notes.md) says when one does.

## Which releases get fixes

| Your Julia | RepliBuild | Fixes |
|:-----------|:-----------|:------|
| 1.13, 1.14 | 4.6 and later | Every fix lands here first and ships in the next release. |
| 1.12 | 4.5 | A fix that matters on Julia 1.12 is released as a 4.5.x version. |
| 1.11 and older | none | Use a supported Julia. |

`Pkg.add("RepliBuild")` picks the newest release your Julia can run, so you
never choose between these by hand.

Older releases get no new code. When an older release turns out not to work
with a newer version of a package it depends on, its entry in Julia's package
registry is narrowed so that the package manager never installs the two
together.

## Where it runs

| Platform | Status |
|:---------|:-------|
| Linux, x86-64 | Supported. Every test runs on each pull request, with LLVM 22 and 23. |
| Linux, AArch64 | Paused. It last ran in the tests on 11 December 2026. Its rules for passing structs are still checked on x86-64 against the compiler's AArch64 output. |
| Windows, x86-64 with MSYS2 | Paused. Every test last ran there on 30 November 2026, for C and C++. [Rust crates](rust.md) have never been run on Windows. |
| macOS | Not supported. `using RepliBuild` refuses to load. |
| Windows on ARM, other architectures | Not supported. |

**Paused** means that the platform's code is still in the package and
`using RepliBuild` still loads there, with a warning, but nothing is tested on
it: no test runs there on a pull request, and a release is not checked there.
What worked on the dates above may still work; what was added since has never
run there. For now the work goes into C++ support on Linux, and a paused
platform comes back when that has settled. A report of a failure on a paused
platform is welcome, and is kept for the platform's return.

[Set up](install.md) lists what each platform needs installed.

## What a version number means

- **A major release** (5.0, 6.0) is the only one that may change how you call
  RepliBuild (`build`, `wrap`, `use` and the rest) or what a `replibuild.toml`
  that worked before does. The [Changelog](release-notes.md) says what to change.
- **Minor and patch releases** (5.1, 5.0.1) add and fix. Code that calls
  RepliBuild and recipes that worked keep working. A minor release may need a
  newer Julia; the package manager then keeps you on the release your Julia can
  run.

## The names in your wrapper

Your code calls the functions and types the wrapper defines, so their names
are part of what a release promises:

- A release that changes the name a wrapper gives something keeps the old name
  working as well. Code written against the old wrapper keeps running after you
  wrap again, and the [Changelog](release-notes.md) lists each change.
- An old name is dropped only in a major release, or when it never worked: a
  C function named `eval` or `include`, for example, names that every Julia
  module already has.
- Wrapping again with a newer release can add functions, including ones an
  older release left out, and can reword the message of a function it still
  cannot call.

## After you update RepliBuild

Some fixes are in how RepliBuild reads the built library, so they reach your
wrapper only when the library is built again. Updating RepliBuild alone does
not make `build` do that: it compares your sources and your compiler, finds
them unchanged, prints `cache: project unchanged`, and only the wrapper is
written again.

For a project you build yourself:

```julia
RepliBuild.build("replibuild.toml"; clean=true)   # keeps downloaded dependencies
RepliBuild.wrap("replibuild.toml")                # the old wrapper works until this is done
```

For a registered package, `use` notices the new RepliBuild and wraps again by
itself. To build it again too:

```julia
M = RepliBuild.use("name"; force_rebuild=true)    # downloads git dependencies again
```

Read the [Changelog](release-notes.md) entries between the version you had and
the one you have now.

## RepliBuild-Hub

Each package in [RepliBuild-Hub](https://github.com/obsidianjulua/RepliBuild-Hub)
is a recipe pinned to one tagged release of its library and to that release's
commit. Before each RepliBuild release, the Hub's packages are built and
wrapped with it and their tests are run.

A recipe stays on its pinned release until someone moves the pin. It does not
follow its library's new releases by itself, so `RepliBuild.search` shows the
version each package wraps.

## Reporting a problem

Open an issue at
[github.com/obsidianjulua/RepliBuild.jl/issues](https://github.com/obsidianjulua/RepliBuild.jl/issues)
with:

- the RepliBuild version, from `pkgversion(RepliBuild)`;
- the output of `RepliBuild.check_environment()`;
- your `replibuild.toml`, and where the library's source comes from;
- the full error or the wrong result, and the call that gave it.

When one function of a library cannot be wrapped yet, leave it out with
[`[wrap] exclude_symbols`](toml.md#Leaving-things-out) so the rest is written,
and report that function.
