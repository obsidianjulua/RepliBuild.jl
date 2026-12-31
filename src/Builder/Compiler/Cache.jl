# Compiler/Cache.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Incremental build support: the per-file compile fingerprint and its `.key`
# sidecar, the toolchain identity, IR file names, the project content hash.

# =============================================================================
# INCREMENTAL BUILD SUPPORT
# =============================================================================

"""
Fingerprint of everything that affects a file's IR codegen EXCEPT its own source
content (tracked per-file by mtime): compile flags, defines, include-dir paths,
the in-process compiler identity, and the target triple. Threaded into
`needs_recompile` so a change to any of these invalidates the per-file IR cache.

Without it the cache key is mtime-only: editing `[compile].flags` (e.g. adding
`-fvisibility=hidden`) leaves every source mtime untouched, so the stale IR —
built with the *old* flags — is silently reused. That is a correctness bug, not
just a staleness one: the resulting `.so` looks fine but was compiled wrong.

Excludes individual source content on purpose, so editing one `.cpp` still
recompiles only that file; a flag/define/include change busts the whole set
(correct — they affect every translation unit).

`toolchain` is a seam for tests; a build always takes `_toolchain_identity`.
"""
function compute_compile_fingerprint(config::RepliBuildConfig;
                                     toolchain::AbstractString=_toolchain_identity(config))::String
    ctx = SHA.SHA256_CTX()
    _key_feed!(ctx, "replibuild-compile-fingerprint-v3")
    for f in get_compile_flags(config)
        _key_feed!(ctx, f)
    end
    for (k, v) in sort(collect(config.compile.defines))
        _key_feed!(ctx, string(k))
        _key_feed!(ctx, string(v))
    end
    # Header *contents*, not just the -I path. The per-file cache otherwise
    # serves IR compiled against the previous header: `needs_recompile` only
    # compares the source file's mtime, and a nested `include/<lib>/<lib>.h`
    # edit does not touch that file. The project hash already notices the
    # edit and refuses the "project unchanged" fast path; without this, the
    # file cache then links the old IR anyway.
    for d in get_include_dirs(config)
        _key_feed!(ctx, d)   # -I path affects header resolution, independent of mtime
        _feed_include_headers!(ctx, d)
    end
    _feed_late_include_dirs!(ctx, config)
    # The compiler and target triple; see `_toolchain_identity`.
    _key_feed!(ctx, toolchain)
    return bytes2hex(SHA.digest!(ctx))
end

"""
    _feed_include_headers!(ctx, dir) -> ctx

Feed every header under the include directory `dir` into a cache key: its path
relative to `dir`, then its contents, in sorted order. `.git`, `build` and
`.replibuild_cache` are not walked. A `dir` that does not exist feeds nothing.
`compute_compile_fingerprint` and the graph build's per-group fingerprint
(`GraphBuild`) both take a directory's headers from here, so the two agree on
which files count.
"""
function _feed_include_headers!(ctx, d::AbstractString)
    isdir(d) || return ctx
    for (root, dirs, files) in walkdir(d)
        filter!(x -> !(x in (".git", "build", ".replibuild_cache")), dirs)
        sort!(dirs)
        for f in sort(files)
            any(endswith(f, ext) for ext in (".h", ".hpp", ".hxx", ".hh")) || continue
            path = joinpath(root, f)
            isfile(path) || continue
            _key_feed!(ctx, relpath(path, d))
            _key_feed!(ctx, read(path))
        end
    end
    return ctx
end

# The folders searched after the system's (`late_include_dirs`) are part of the
# command line. A project with none, which is nearly every one, feeds nothing,
# so its keys are what they were.
function _feed_late_include_dirs!(ctx, config::RepliBuildConfig)
    for d in late_include_dirs(config)
        _key_feed!(ctx, "late-include-dir")
        _key_feed!(ctx, d)
    end
    return ctx
end

"""
    _key_feed!(ctx, x)

Feed one field into a persisted cache key: its length, then its bytes, so two
consecutive fields cannot run together ("ab" + "c" is not "a" + "bc").

The keys are SHA-256, not `Base.hash`. They are written to disk and read back by
whatever Julia runs the next build, and `Base.hash` is not stable across Julia
releases: 1.12 and 1.13 hash the same bytes to different values. A key made with
it changed whenever Julia did, which is the only reason a Julia switch used to
rebuild a project at all. That is the wrong reason for a C project, whose
compiler did change but was never in the project hash, and a needless full
recompile for a C++ one, whose compiler did not.
"""
_key_feed!(ctx, x::AbstractString) = _key_feed!(ctx, codeunits(String(x)))
function _key_feed!(ctx, bytes::AbstractVector{UInt8})
    SHA.update!(ctx, reinterpret(UInt8, [UInt64(length(bytes))]))
    SHA.update!(ctx, bytes)
    return ctx
end

const _SYSTEM_CLANG_ID = Ref{String}("")

"""The system `clang++ --version` first line, memoized; `""` if it cannot be run."""
function _system_clang_identity()::String
    isempty(_SYSTEM_CLANG_ID[]) || return _SYSTEM_CLANG_ID[]
    (out, rc) = try
        BuildBridge.execute("clang++", ["--version"])
    catch
        ("", 1)
    end
    _SYSTEM_CLANG_ID[] = rc == 0 ? String(strip(first(split(out, '\n')))) : "unavailable"
    return _SYSTEM_CLANG_ID[]
end

"""
    _toolchain_identity(config) -> String

The compiler a project's IR comes from, plus the target triple: one string that
every persisted build key carries (`compute_compile_fingerprint`,
`compute_project_hash`, the registry's `hash_config`), so switching toolchains
rebuilds exactly what the switch affects.

- **C**: `libllvm <Base.libllvm_version>`. The JLL clang is pinned to Julia's
  own libLLVM, link/opt/promotion run in process on it, and Tier 1 slices are
  IR for it. Switching Julia (1.12 is LLVM 18, 1.13 is LLVM 20) changes all of
  that, and newer IR does not parse in an older LLVM (`icmp samesign` is LLVM 20).
- **C++**: `system <clang++ --version>`. Every TU compiles with the system
  clang, which the package manager upgrades on its own (MSYS2 moved 22 to 23),
  and Julia's libLLVM plays no part, so a Julia switch leaves a C++ project
  built.

`_toolchain_identity(language)` is the same answer for a bucket (`:c` or
`:cpp`) rather than a config: the graph build chooses the bucket per library.
"""
_toolchain_identity(config::RepliBuildConfig)::String = _toolchain_identity(config.wrap.language)

function _toolchain_identity(language::Symbol)::String
    compiler = language == :c ?
        "libllvm " * string(Base.libllvm_version) :
        "system " * _system_clang_identity()
    # Which linker made the library is part of what was built: the bundled
    # one, or whatever the driver finds on the machine.
    linker = _bundled_linker(language) === nothing ? "" : " | ld.lld"
    return compiler * " | " * _detect_target_triple() * linker
end

"""
    _ir_output_path(build_dir, source_file) -> String

The `.ll` a source file compiles to. **One derivation, two call sites** — the
cache pre-check in `compile_to_ir` and the emission in `compile_single_to_ir`
must agree on this path or the cache checks one file and the compiler writes
another.

Keyed on the FULL source path, not on `splitext(basename(f))`. The old
basename-only key collided in two ways, both silent:

  * same leaf name in different directories — `src/llama.cpp` vs
    `src/models/llama.cpp`, `ggml-cpu/quants.c` vs `ggml-cpu/arch/x86/quants.c`
  * same stem, different extension in the SAME directory — `ggml.c` vs
    `ggml.cpp` (`splitext` dropped what distinguished them)

A collision cost real damage at three layers: the second compile **overwrote**
the first's IR (that TU silently vanished from the library), `ir_files` still
got one entry per source so the survivor was handed to the linker twice
("multiple definition" for every symbol in it), and `needs_recompile` compared
one source's mtime against the other's IR, so a warm cache could serve TU A's
IR as TU B's. Compilation is `Threads.@threads`, so the two writers could also
tear the same output file. Found on llama.cpp, where 195 sources produced 190
`.ll` files and the link died on duplicate symbols.

The extension is kept and the parent directory contributes an 8-hex digest, so
the name stays readable (`ggml.c-3f2a1b9c.ll`) while being a pure function of
the source path — no dependence on which other files happen to be in the build.

The digest is SHA-256 (`_ir_dir_key`), like every persisted key (see
`_key_feed!`). It was `Base.hash`, which 1.12 and 1.13 compute differently, so
switching Julia renamed every IR file: each TU was compiled again, and the old
set stayed beside the new one in `build/` (2.4 GB for llama.cpp).
"""
function _ir_output_path(build_dir::AbstractString, source_file::AbstractString)::String
    src = abspath(source_file)
    return joinpath(build_dir, string(basename(src), "-", _ir_dir_key(dirname(src)), ".ll"))
end

"""
    _ir_dir_key(dir) -> String

The 8-hex digest of a source directory in its IR file name: the first 8 hex
digits of the SHA-256 of `dir` through `_canon_path`, so one directory spelled
with another drive-letter case or separator on Windows gives one name.
"""
function _ir_dir_key(dir::AbstractString)::String
    ctx = SHA.SHA256_CTX()
    _key_feed!(ctx, "replibuild-ir-dir-v1")
    _key_feed!(ctx, _canon_path(dir))
    return first(bytes2hex(SHA.digest!(ctx)), 8)
end

_compile_key_path(ir_file::String)::String = ir_file * ".key"

"""Record the compile fingerprint that produced `ir_file` (sidecar next to it)."""
function write_compile_key(ir_file::String, fingerprint::String)
    isempty(fingerprint) && return
    try
        write(_compile_key_path(ir_file), fingerprint)
    catch
        # A failed key write just means the next build recompiles this file —
        # safe (never serves stale IR), so don't fail the build over it.
    end
end

"""
Check if a source file needs recompilation.

Cache hit requires BOTH the IR being newer than the source (mtime) AND the
compile fingerprint matching the one that produced it (`<ir>.key` sidecar). A
missing key (cache from before fingerprinting) forces a recompile so the key is
established. Pass `compile_fingerprint=""` to skip the fingerprint check (legacy
mtime-only behavior).
"""
function needs_recompile(source_file::String, ir_file::String, cache_enabled::Bool,
                         compile_fingerprint::String="")::Bool
    if !cache_enabled
        return true  # Always recompile if cache disabled
    end

    if !isfile(ir_file)
        return true  # IR doesn't exist
    end

    # Compile-configuration gate: flags/defines/includes/compiler/target. A change
    # here does not move the source mtime, so without this the stale IR is reused.
    if !isempty(compile_fingerprint)
        key_file = _compile_key_path(ir_file)
        if !isfile(key_file) || strip(read(key_file, String)) != compile_fingerprint
            return true
        end
    end

    # Compare modification times
    source_mtime = mtime(source_file)
    ir_mtime = mtime(ir_file)

    return source_mtime > ir_mtime
end

# =============================================================================
# AGGRESSIVE PROJECT-LEVEL CACHE (hash-based)
# =============================================================================

"""
Compute a content hash for the entire project: replibuild.toml + source files +
headers + git HEAD + the toolchain (`_toolchain_identity`). Returns a hex string
that changes when anything relevant changes, and only then: it is SHA-256, so it
is the same under every Julia release (see `_key_feed!`).

`toolchain` is a seam for tests; a build always takes `_toolchain_identity`.
"""
function compute_project_hash(config::RepliBuildConfig;
                              toolchain::AbstractString=_toolchain_identity(config))::String
    ctx = SHA.SHA256_CTX()
    # The tag names the shape of what a build leaves behind. v3: a Tier 1
    # build's promoted module carries the `__rb_` exported aliases
    # (`_alias_exports!`), which a wrap needs and a v2 build does not have;
    # bumping it rebuilds every project once rather than leaving a stale
    # module whose slices the Slicer must refuse.
    _key_feed!(ctx, "replibuild-project-hash-v3")

    # Hash the replibuild.toml content
    toml_path = config.config_file
    if isfile(toml_path)
        _key_feed!(ctx, read(toml_path))
    end

    # Hash all source files by content
    for src in get_source_files(config)
        if isfile(src)
            _key_feed!(ctx, read(src))
        end
    end

    # Hash include directory contents (header files), RECURSIVELY.
    #
    # `readdir` alone covered only the top level of each include dir, so editing
    # a header one directory down left the project hash unchanged and the build
    # reported "project unchanged" against modified sources. That is not an edge
    # case: `include/<lib>/<lib>.h` is the normal C layout — SUNDIALS generates
    # exactly `include/sundials/sundials_config.h` — so the headers most likely
    # to matter were the ones least likely to be seen.
    #
    # Cost is bounded in practice: a resolved dependency puts its whole clone on
    # the include path, and the largest in the Hub (curl) is ~4400 files with
    # 254 headers. `.git` is skipped because it never feeds the compiler, and
    # build/cache dirs because hashing our own outputs would make the hash
    # depend on the build it is supposed to gate.
    for inc_dir in get_include_dirs(config)
        isdir(inc_dir) || continue
        for (root, dirs, files) in walkdir(inc_dir)
            filter!(d -> !(d in (".git", "build", ".replibuild_cache")), dirs)
            sort!(dirs)                       # deterministic descent
            for f in sort(files)
                any(endswith(f, ext) for ext in (".h", ".hpp", ".hxx", ".hh")) || continue
                path = joinpath(root, f)
                isfile(path) || continue
                # Path as well as content: renaming a header, or swapping the
                # contents of two, changes what the compiler sees.
                _key_feed!(ctx, relpath(path, inc_dir))
                _key_feed!(ctx, read(path))
            end
        end
    end

    _feed_late_include_dirs!(ctx, config)

    # Hash git HEAD of the project root (captures upstream repo state)
    project_root = config.project.root
    git_head = _get_git_head(project_root)
    if !isempty(git_head)
        _key_feed!(ctx, git_head)
    end

    # The toolchain. Without it, switching Julia left a C project "unchanged":
    # the build was skipped, and the next wrap re-sliced or re-served Tier 1
    # IR printed by the other libLLVM.
    _key_feed!(ctx, toolchain)

    return bytes2hex(SHA.digest!(ctx))
end

function _get_git_head(dir::String)::String
    try
        head_file = joinpath(dir, ".git", "HEAD")
        if isfile(head_file)
            head_content = strip(read(head_file, String))
            if startswith(head_content, "ref: ")
                ref_path = joinpath(dir, ".git", head_content[6:end])
                if isfile(ref_path)
                    return strip(read(ref_path, String))
                end
            end
            return head_content
        end
    catch
    end
    return ""
end

"""
Detect the host target triple from clang or Julia's Sys.MACHINE.
"""
function _detect_target_triple()::String
    # Try clang -dumpmachine first (most accurate for the actual compiler in use)
    try
        (output, exitcode) = BuildBridge.execute("clang", ["-dumpmachine"])
        if exitcode == 0
            triple = strip(output)
            if !isempty(triple) && contains(triple, '-')
                return triple
            end
        end
    catch
    end

    # Fallback: Julia's Sys.MACHINE (always available, matches the Julia build target)
    return Sys.MACHINE
end

_project_hash_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "project_hash")

"""
    is_project_cache_valid(config; hash = compute_project_hash(config)) -> Bool

Check if the project-level cache is valid. Returns `true` if all artifacts exist
and the content hash matches, meaning the build can be skipped entirely.

`hash` is the current project hash. `compile_project` passes the one it took
before the build read anything, and saves that same value when the build
succeeds (see there).
"""
function is_project_cache_valid(config::RepliBuildConfig;
                                hash::Union{Nothing,AbstractString}=nothing)::Bool
    if !is_cache_enabled(config)
        return false
    end

    hash_file = _project_hash_path(config)

    # Check hash file exists
    if !isfile(hash_file)
        return false
    end

    # Check all required artifacts exist
    output_dir = get_output_path(config)
    lib_name = get_library_name(config)
    library_path = joinpath(output_dir, lib_name)
    metadata_path = joinpath(output_dir, "compilation_metadata.json")

    if !isfile(library_path) || !isfile(metadata_path)
        return false
    end

    # Compare stored hash with current
    stored_hash = strip(read(hash_file, String))
    current_hash = hash === nothing ? compute_project_hash(config) : hash

    # A set that waits for `wrap` is marked as one, so its marker never vouches
    # for the library in the output directory, nor the other way round.
    return stored_hash == strip(_project_marker(config, current_hash))
end

# What the marker of a build of `hash` says, by where `config` writes its set.
_project_marker(config::RepliBuildConfig, hash::AbstractString) =
    OutputSets.is_next(get_output_path(config)) ? hash * OutputSets.WAITING : String(hash)

"""
    save_project_hash(config; hash = compute_project_hash(config))

Save the project hash after a successful build. `compile_project` passes the
hash it took before the build began, never one taken now: the build compiled
the files as they were then.
"""
function save_project_hash(config::RepliBuildConfig;
                           hash::AbstractString=compute_project_hash(config))
    mkpath(get_cache_path(config))
    write(_project_hash_path(config), _project_marker(config, hash))
end

"""
    _canon_path(path) -> String

Compare paths in one spelling. On Windows `realpath` hands back `\\` and the
filesystem is case-insensitive, so a Unix-style `startswith(p, root * "/")`
never matches.
"""
_canon_path(p::AbstractString) = Sys.iswindows() ? lowercase(replace(String(p), '\\' => '/')) : String(p)
