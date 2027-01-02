#!/usr/bin/env julia
# ConfigurationManager.jl - Centralized immutable configuration for RepliBuild
# Single source of truth for all build configuration
# All TOML parsing happens here - other modules receive pre-parsed config

module ConfigurationManager

using TOML
using Dates
using UUIDs
using Libdl

# =============================================================================
# IMMUTABLE CONFIGURATION STRUCTS
# =============================================================================

"""Nested struct for [project] section"""
struct ProjectConfig
    name::String
    root::String
    uuid::UUID
end

"""Nested struct for [paths] section"""
struct PathsConfig
    source::String
    include::String
    output::String
    build::String
    cache::String
end

"""Nested struct for [discovery] section"""
struct DiscoveryConfig
    enabled::Bool
    walk_dependencies::Bool
    max_depth::Int
    ignore_patterns::Vector{String}
    parse_ast::Bool
end

"""
Nested struct for [compile] section.

`visibility` is `:default` (unchanged behaviour) or `:hidden` — the declared form of
`-fvisibility=hidden`. It lives in the config rather than in `flags` because it is not
an ordinary flag: it decides **what the generated wrapper's API is**. Under `:hidden`
every definition the library did not annotate `visibility("default")` stops reaching
`.dynsym`, so the wrap surface narrows to the set upstream declared public — free and
exact for a library that annotates, and total erasure for one that does not
(`Compiler.verify_wrap_surface` refuses that build; `VisibilityProbe.visibility_probe`
answers which kind a package is BEFORE anyone sets this).

Consumed by `get_compile_flags`, deliberately: that is what
`compute_compile_fingerprint` hashes, so flipping this key invalidates the per-file IR
cache. Appending the flag further downstream — beside the `-g` in
`compile_single_to_ir`, say — would leave the fingerprint blind to it and happily serve
stale IR built under the other visibility.
"""
struct CompileConfig
    source_files::Vector{String}  # Can be empty (auto-discovered)
    include_dirs::Vector{String}  # Can be empty (auto-discovered)
    flags::Vector{String}
    defines::Dict{String,String}
    parallel::Bool
    aot_thunks::Bool
    visibility::Symbol            # :default | :hidden
    # Headers that DEFINE functions with external linkage and are meant for one
    # translation unit (`[compile] header_sources`), in include order: the build
    # compiles them, in that order, as one generated unit of their own
    # (`Compiler.generate_header_sources`), and no other generated unit includes
    # one. Include spellings, resolved through `include_dirs`; never rooted.
    header_sources::Vector{String}
    # The entries of `include_dirs` a dependency put there and the recipe did
    # not name (`DependencyResolver._dep_include_dirs`). Such a folder may hold
    # a header named like one of the C library's, and is then searched after
    # the system's (`Compiler.late_include_dirs`). Never from the TOML.
    auto_include_dirs::Vector{String}
end

"""Nested struct for [link] section"""
struct LinkConfig
    optimization_level::String
    enable_lto::Bool
    link_libraries::Vector{String}
    link_dirs::Vector{String}
    # When false (default) the C bucket links/optimizes IR in-process on Julia's
    # resident libLLVM (version-matched to the JLL clang that emitted the IR);
    # any in-process failure is a hard error so regressions surface. When true,
    # fall back to the proven external llvm-link/opt pipeline. The in-process
    # path is the faster, more aggressively optimized — but more volatile — of
    # the two; this flag is the escape hatch to the stable path. C++ always uses
    # the external pipeline regardless of this flag.
    fallback::Bool
    # Promote internal-linkage statics (functions + mutable globals) to exported
    # `__rb_<lib>_*` symbols post-optimization, so per-function bitcode slices
    # can bind to the .so's single copy of every mutable datum instead of
    # embedding duplicates (the cJSON global_error divergence class). Runs only
    # on the in-process C path; the old→new map lands in compilation_metadata.json
    # under "promoted_symbols". Default true.
    promote_statics::Bool
end

"""Nested struct for [binary] section"""
struct BinaryConfig
    type::Symbol  # :shared, :static, :executable
    output_name::String  # Empty = auto from project.name
    strip_symbols::Bool
end

"""
Nested struct for [wrap.tier1] — per-function llvmcall dispatch over bitcode
slices (Slicer.jl). `enable` turns the tier on for C wrappers (default off —
opt in per package); `exclude` names functions that must stay Tier 3;
`max_slice_kb` refuses oversized slices (slices are KBs, and one that passes
it with the bodies of its callees is first retried without them, so this is a
tripwire, not a tuning knob); `allow_setjmp` lifts the gate on
functions whose OWN slice body calls setjmp/longjmp or a `returns_twice`
callee. The gate is direct-reach only: a library whose setjmp lives inside a
`.so`-side callee (lua's `luaD_rawrunprotected`) never trips it, because the
Slicer never takes in the body of a callee that reaches one: that callee
stays a declaration and runs in the library. That narrowness is sound —
the tier-sensitive hazard is setjmp executing *inside* JIT-spliced code;
longjmp passing *across* the calling Julia frame is identical for ccall and
llvmcall, so demotion would buy nothing there (verified live, Hub lua 2026-07-31).
Windows ignores `allow_setjmp`: a longjmp back into a JIT'd slice frame ends the
process there (`Wrapper._setjmp_slices_safe`).
"""
struct Tier1Config
    enable::Bool
    exclude::Vector{String}
    max_slice_kb::Int
    allow_setjmp::Bool
end

"""Nested struct for [wrap] section"""
struct WrapConfig
    enabled::Bool
    style::Symbol  # :clang, :basic, :none
    language::Symbol # :c, :cpp
    module_name::String  # Empty = auto from project.name
    use_clang_jl::Bool
    varargs_overloads::Dict{String,Vector{Vector{String}}}
    # Upstream commit the [wrap.varargs] signatures were verified against, from
    # the reserved `proven_at` key in that table. Empty = unversioned (warned).
    # A varargs table is a HUMAN claim about upstream's variadic API that no
    # rebuild can re-derive — pinning it lets a dependency bump fail loud
    # instead of silently regenerating wrappers from stale signatures.
    varargs_proven_at::String
    macros::Dict{String,Dict{String,Any}}
    shim_headers::Vector{String}
    # `#define`s written at the top of the generated shim file, before its
    # #includes, and in no other file: ["STB_IMAGE_IMPLEMENTATION"] builds a
    # single-header library's implementation section into the library from
    # the TOML alone. A -D in [compile] flags did the same and reached every
    # file the build compiles, so a second file that included the header gave
    # every function two definitions; discover(force=true) also rewrites flags.
    shim_defines::Vector{String}
    # Glob patterns for symbols to keep OUT of the wrapper, matched against a
    # function's name/demangled/mangled spelling and against global names.
    # The wrapper's surface is otherwise "every exported symbol", which is the
    # wrong set for any library that links in generated or vendored C++: the
    # only other lever is -fvisibility=hidden, and that is a blunt instrument
    # that depends on upstream having annotated its API *and* on the annotation
    # macro being active (see llamacpp's GGML_SHARED note in the Hub).
    # Applied at WRAP time, not build time — so changing the filter re-wraps
    # without recompiling, and compilation_metadata.json keeps the full
    # unfiltered picture that RepliBuildTooling's introspection reads.
    exclude_symbols::Vector{String}
    # Emit only the types REACHABLE from the wrap surface — every exported
    # function's return type, parameter types and receiver class, then their
    # members transitively — instead of every type DWARF happens to carry.
    #
    # The two are wildly different for any C++ library that compiles vendored
    # internals into the same .so: onednn's DWARF has 2974 struct_definitions
    # and 79 are reachable (2.7%), the rest being `dnnl::impl` and nGEN GPU-JIT
    # types the C API never names. That is not merely a 13 MB module instead of
    # a 596 KB one — those internals are what BREAK it (`const Integer =
    # Pipe(3)` shadowing `Base.Integer`, duplicate `_` fields on nGEN
    # instruction structs), so the wrapper does not load at all.
    #
    # OPT-IN, and it must stay opt-in. Measured across all 32 Hub packages with
    # metadata on disk: the filter is safe for onednn (37→33) and box2d (95%),
    # and destroys md4c (36→2). md4c's whole API is SAX callbacks, which receive
    # every `MD_*_DETAIL` struct a user needs to WRITE one as `void *`, so no
    # signature names those structs and reachability cannot see them. "Always
    # keep enums" does not rescue that class either — it would re-admit
    # onednn's `Pipe`, which is the shadowing failure above.
    surface_types_only::Bool
    # Globs for types to keep even when unreachable. The hatch for exactly the
    # md4c class: constant-only enums (a function returning plain `int` never
    # names its error enum) and callback-only structs.
    surface_types_extra::Vector{String}
    # Which headers the Clang.jl walk STARTS from. Empty = auto-discover, which
    # means every header at the top level of every `-I` the build used.
    #
    # That default is fine for a library whose include dir is its API and
    # catastrophic for one that puts `src/`, `third_party/`, ngen and the
    # OpenCL headers on the same path: onednn's first wrap spent 16 minutes in
    # libclang and pulled in Level Zero and gpu/intel internals, on top of the
    # DWARF it already had from the compiled TUs. The only lever then available
    # was `use_clang_jl = false`, which throws away the whole header pass —
    # including the macros and constant-only enums that exist NOWHERE else.
    #
    # Naming the public headers keeps that pass and scopes it. `include_dirs` is
    # still passed to libclang, so the named headers' own `#include`s resolve
    # normally; what changes is where the walk begins, not what it can reach.
    #
    # Entries may be absolute, relative to the project root, or a subpath that
    # resolves against one of the build's include dirs (the spelling you would
    # put in a `#include`). A header that resolves to nothing is a hard error —
    # silently walking zero headers looks identical to a successful pass.
    headers::Vector{String}
    cstring_owned::Dict{String,String}  # func => free symbol for malloc'd char* returns
    tier1::Tier1Config
    # [wrap.rename]: the Julia name to bind for a function, keyed by its
    # mangled symbol or by the name the derivation gives it (anchored globs,
    # the exclude_symbols dialect). A template instantiation's derived name
    # carries its full template arguments (Boost.Math's `pdf` passed 600
    # characters), and this is the one place a consumer-facing name is chosen
    # by hand. Applied inside `_julia_function_name`, so every emitter sees
    # one answer; the old name is bound nowhere. A key matching nothing and a
    # name colliding with another binding are wrap errors.
    rename::Dict{String,String}
    # Patterns (the exclude_symbols dialect and spellings) for the functions that
    # WAIT: for a thread, a lock, I/O, a loop that calls callbacks. A plain
    # `ccall` keeps Julia's collector from running for its length, so another
    # thread that needs a collection meanwhile waits for the caller; these are
    # called with `gc_safe = true`. Only the call changes, and nothing the
    # library says could stand in for the list. Empty by default and never on by
    # itself: during a plain call nothing is collected, and callers lean on it.
    blocking::Vector{String}
    # [wrap.lengths]: function (the exclude_symbols dialect and spellings) => the
    # parameter that holds how long what it returns is, by its C name or its
    # 1-based place. C says of a `char*` return neither that it has no NUL nor
    # where its length is, so the recipe does.
    lengths::Dict{String,Union{String,Int}}
    # [wrap.rename_types]: the Julia name to bind for a type, keyed by its C or
    # C++ name or by the Julia name it would have (anchored globs). Resolved once
    # per wrap (`Wrapper._resolve_type_renames`) into what both type sanitizers
    # answer, so the type, what is named after it and its member functions follow.
    rename_types::Dict{String,String}
end

"""Nested struct for [llvm] section"""
struct LLVMConfig
    toolchain::Symbol  # :auto, :system, :jll
    version::String  # Empty = auto-detect
end

"""Nested struct for [workflow] section"""
struct WorkflowConfig
    stages::Vector{Symbol}
end

"""Nested struct for [cache] section"""
struct CacheConfig
    enabled::Bool
    directory::String
end

"""
Nested struct for a single dependency.

`tag` is a MUTABLE ref — upstream can force-push a tag to different content, and a
plain `git checkout <tag>` would fetch it with no signal. `commit` is the optional
expected 40-hex object name for that ref: when set, DependencyResolver hard-errors if
the resolved HEAD differs, which is the only check that survives a cache wipe (the
sidecar marker cannot, since `clean()` deletes it along with the clone).
Leave `commit` empty to keep the old trust-the-tag behaviour.

`submodules` (git only) names the superproject's submodule paths to fetch, sorted
and deduplicated at load; empty means none, never all. The superproject's tree
records each submodule's commit, so `commit` pins them too.
"""
struct DependencyItem
    type::String # "git", "archive", "system", "local"
    url::String
    tag::String
    commit::String
    path::String
    pkg_config::String
    exclude::Vector{String}
    submodules::Vector{String}
    # type = "archive": the tarball's SHA-256 (required) and the directory
    # inside the unpacked tree that is the dependency's root (optional).
    sha256::String
    subdir::String
end

"""Nested struct for [dependencies] section"""
struct DependenciesConfig
    items::Dict{String, DependencyItem}
end

"""
Nested struct for [ingest] section.

Presence of this section flips RepliBuild from source-build mode (compile via Clang/LLVM)
to ingest mode: the user supplies a pre-built `.so` (built by upstream's own build system),
and RepliBuild only runs DWARF metadata extraction + wrapping. Ingested libraries dispatch
through Tier 3 (`ccall`) only — no LTO bitcode, no Tier 1 `llvmcall`.
"""
struct IngestConfig
    library::String                  # path to pre-built .so (absolute or relative to project root)
    headers::Vector{String}          # header search dirs for type extraction + noexcept scan
    extra_link_libs::Vector{String}  # additional -l libs to thread into the wrapper at load time
end

"""Nested struct for [types] section - Type validation settings"""
struct TypesConfig
    strictness::Symbol              # :strict, :warn, :permissive
    allow_unknown_structs::Bool
    allow_unknown_enums::Bool
    allow_function_pointers::Bool
    custom_mappings::Dict{String,String}  # User-defined type mappings
    templates::Vector{String}             # C++ templates to explicitly instantiate
    template_headers::Vector{String}      # Headers required to instantiate the templates
    records::Vector{String}               # Header-only classes no library source mentions, to make visible
    instantiate::Vector{String}           # Functions the build emits from the headers (`Compiler.generate_instantiated_functions`)
end

"""
Nested struct for [graph] section.

Presence of this section selects graph mode: the project is a CMake project of
several libraries, whose build graph CMake's File API reports at configure
time. `build` configures it (`CMakeGraph.cmake_graph`), runs the build-time
steps that write its generated sources (`GraphGenerators`), compiles and links
every library itself (`GraphBuild`) and extracts each library's metadata;
`wrap` writes one wrapper per library and a graph module that includes them
(`GraphMode`).

- `source`: the CMake project directory (the one holding `CMakeLists.txt`).
  With no `dependency`, absolute and `/`-separated; relative in the TOML,
  against the project root. With a `dependency`, the directory inside that
  dependency's checkout, relative and `/`-separated (`"."`: the checkout
  itself); `GraphMode.source_dir` joins it to the checkout.
- `dependency`: the `[dependencies.<name>]` entry whose checkout is the CMake
  project (a git, archive or local dependency), or `""` when `source` is a
  directory of the project. `build` resolves it as a single library's build
  does, pinned by `commit` or `sha256`, before configuring it.
- `targets`: the library targets to build and wrap, by name or File API id;
  the shared libraries they link come too. Empty: every library target.
- `options`: extra configure arguments, after RepliBuild's own.
- `build_type`: `CMAKE_BUILD_TYPE` of the configure; empty omits it.
- `project_targets`: targets of the project's own build that `build` asks the
  project's ninja to make beside the libraries it wraps: what a library reads
  at run time and no generator step needs (data files, plugin tables; ROOT's
  `move_artifacts`). The build cannot say what a library reads, so the recipe
  does. Each must be a target of the configured graph.
- `types`: the `[graph.types.<target>]` tables, by the name each was written
  under (a target's name or File API id): the `templates`, `template_headers`,
  `records` and `instantiate` of `[types]`, for that one library.
  `GraphBuild.library_types` finds the library each names.
- `cmake_dir`, `out_dir`: where the configure runs (`<[paths] build>/cmake`)
  and where the libraries, their wrappers and the graph module land
  (`[paths] output`). Derived at load, absolute and `/`-separated, never
  written back to a TOML.
"""
struct GraphConfig
    source::String
    dependency::String
    targets::Vector{String}
    options::Vector{String}
    build_type::String
    cmake_dir::String
    out_dir::String
    project_targets::Vector{String}
    types::Dict{String,TypesConfig}
end
GraphConfig(source, dependency, targets, options, build_type, cmake_dir, out_dir, project_targets = String[]) =
    GraphConfig(source, dependency, targets, options, build_type, cmake_dir, out_dir, project_targets,
                Dict{String,TypesConfig}())

"""
Nested struct for [rust] section.

Presence of this section selects the Rust front end: the project is a Cargo
crate, and cargo and rustc compile AND link it (`RustBuild`). RepliBuild sets
the crate type, the debug info, the optimization level and the IR emission,
and reads back what it reads from a clang build: the library's dynamic symbol
table, its DWARF, and the `define` lines of the IR rustc emitted. The crate's
source is never edited and needs no `extern "C"`.

- `manifest`: the crate's `Cargo.toml`. With no `dependency`, absolute and
  `/`-separated; relative in the TOML, against the project root. With a
  `dependency`, the file inside that dependency's checkout, relative and
  `/`-separated; `RustBuild.manifest_path` joins it to the checkout.
- `dependency`: the `[dependencies.<name>]` entry whose checkout holds the
  crate (a git, archive or local dependency), or `""` when the crate is in
  the project. `build` resolves it, pinned by `commit` or `sha256`, before
  cargo is asked anything. This is the shape of a Hub recipe.
- `package`: the package to wrap, by its Cargo name, when the manifest is a
  workspace or has several packages; `""` is the manifest's own package.
- `opt_level`: rustc's `opt-level` for the wrapped crate, 0 to 3. Above 0,
  rustc gives a small `pub fn` no symbol of its own (it is compiled into its
  callers instead), so the build keeps incremental compilation on, which
  turns that off; `RustBuild` says how that was measured.
- `features`, `default_features`: the Cargo features the crate is built with.
- `target_dir`: cargo's target directory, `<[paths] build>/rust/target`.
  Derived at load, absolute and `/`-separated, never written back to a TOML.
- `instantiate`: generic functions to compile for particular types, each a
  Rust expression that names one function (`geo::largest::<f64>`,
  `geo::Pair::<i32>::sum`). A generic function exists only where something
  uses it with a type, and no compile of the crate says which types its
  user wants: this is the one thing about a Rust crate the compiler cannot
  be asked. An `#[inline]` function needs no entry; the build finds those.
"""
struct RustConfig
    manifest::String
    dependency::String
    package::String
    opt_level::Int
    features::Vector{String}
    default_features::Bool
    target_dir::String
    instantiate::Vector{String}
end
RustConfig(manifest, dependency, package, opt_level, features, default_features, target_dir) =
    RustConfig(manifest, dependency, package, opt_level, features, default_features, target_dir, String[])

"""
Main immutable configuration structure.
All modules receive this struct - it's the single source of truth.
"""
struct RepliBuildConfig
    # Nested configs
    project::ProjectConfig
    paths::PathsConfig
    discovery::DiscoveryConfig
    compile::CompileConfig
    link::LinkConfig
    binary::BinaryConfig
    wrap::WrapConfig
    llvm::LLVMConfig
    workflow::WorkflowConfig
    cache::CacheConfig
    dependencies::DependenciesConfig
    types::TypesConfig

    # Optional ingest mode (nothing = source-build mode)
    ingest::Union{Nothing,IngestConfig}

    # Optional graph mode (nothing = one library). On the config of one library
    # of a graph (`GraphBuild._library_config`), the graph it belongs to.
    graph::Union{Nothing,GraphConfig}

    # Optional Rust front end (nothing = a C or C++ project). See `RustConfig`.
    rust::Union{Nothing,RustConfig}

    # Metadata
    config_file::String
    loaded_at::DateTime
end

# =============================================================================
# TOML PARSING (Single place where TOML is read)
# =============================================================================

"""
Load RepliBuildConfig from TOML file.
This is the ONLY function that parses TOML - all other modules use this.
"""
function load_config(toml_path::String="replibuild.toml")::RepliBuildConfig
    if !isfile(toml_path)
        @warn "Config file not found: $toml_path - creating default"
        return create_default_config(toml_path)
    end

    data = apply_platform_overlay(TOML.parsefile(toml_path), toml_path)

    # Validate required sections
    validate_toml_data(data, toml_path)

    wrap_config = parse_wrap_config(data)
    project_config = parse_project_config(data, toml_path)

    # Parse each section with defaults
    compile_config = _rooted_compile_paths(parse_compile_config(data), project_config.root)
    link_config = parse_link_config(data, wrap_config.language)

    # aot_thunks and enable_lto are always read from the toml (no auto-enable):
    #   C projects:   LTO on by default, aot_thunks off by default
    #   C++ projects: LTO off by default, aot_thunks off by default

    ingest_config = parse_ingest_config(data, toml_path)
    paths_config = parse_paths_config(data)
    dependencies_config = parse_dependencies_config(data)
    graph_config = parse_graph_config(data, project_config.root, paths_config, dependencies_config)
    (ingest_config !== nothing && graph_config !== nothing) &&
        error("$toml_path has both [ingest] and [graph]: ingest wraps one prebuilt library, " *
              "graph mode builds a CMake project's libraries. Keep one.")
    rust_config = parse_rust_config(data, project_config.root, paths_config, dependencies_config)
    if rust_config !== nothing
        (ingest_config !== nothing || graph_config !== nothing) &&
            error("$toml_path has [rust] beside [ingest] or [graph]: a Rust project is one Cargo " *
                  "crate that cargo builds. Keep one.")
        wrap_config.language === :rust ||
            error("$toml_path has a [rust] section and [wrap] language = " *
                  "$(repr(string(wrap_config.language))). A Rust project's language is \"rust\" " *
                  "(or leave `language` out).")
    elseif wrap_config.language === :rust
        error("$toml_path sets [wrap] language = \"rust\" and has no [rust] section. " *
              "A Rust project names its crate:\n[rust]\nmanifest = \"Cargo.toml\"")
    end

    # In ingest mode with no explicit binary.output_name, force the output name
    # to match the ingested .so so wrap() finds the library at output_dir/<name>.
    binary_config = parse_binary_config(data)
    if ingest_config !== nothing && isempty(binary_config.output_name)
        binary_config = BinaryConfig(
            binary_config.type,
            basename(ingest_config.library),
            binary_config.strip_symbols,
        )
    end

    config = RepliBuildConfig(
        project_config,
        paths_config,
        parse_discovery_config(data),
        compile_config,
        link_config,
        binary_config,
        wrap_config,
        parse_llvm_config(data),
        parse_workflow_config(data),
        parse_cache_config(data),
        dependencies_config,
        _check_records(_check_instantiate(parse_types_config(data), wrap_config, graph_config, toml_path),
                       wrap_config, ingest_config, toml_path),
        ingest_config,
        graph_config,
        rust_config,
        toml_path,
        now()
    )

    return _check_header_sources(config)
end

"""
    _check_header_sources(config) -> config

`[compile] header_sources` names headers that define functions and are
compiled once, as a unit of their own (`Compiler.generate_header_sources`).
Refused here: a header listed twice; a header `[wrap] shim_headers` or
`[types] template_headers` also lists, since every generated unit includes
those and would define its functions a second time (the same file under
another spelling is caught at build, where the include folders are known);
a Rust project, which cargo builds; and a graph-mode project, whose
libraries are what its own build system compiles.
"""
function _check_header_sources(config::RepliBuildConfig)::RepliBuildConfig
    units = config.compile.header_sources
    isempty(units) && return config
    toml = config.config_file
    config.wrap.language === :rust &&
        error("$toml: [compile] header_sources are C or C++ headers, and a Rust project is one crate cargo builds.")
    config.graph === nothing ||
        error("$toml: [compile] header_sources is not applied in graph mode: a [graph] project's libraries are " *
              "what its own build system compiles, and RepliBuild adds no generated unit to them.")
    spelling(h) = replace(String(strip(String(h), ['<', '>', '"', ' '])), '\\' => '/')
    seen = Set{String}()
    for h in units
        n = spelling(h)
        n in seen && error("$toml: [compile] header_sources lists `$h` twice.")
        push!(seen, n)
    end
    both = String[]
    for (key, list) in (("[wrap] shim_headers", config.wrap.shim_headers),
                        ("[types] template_headers", config.types.template_headers))
        for h in list
            spelling(h) in seen && push!(both, "`$h` (also in $key)")
        end
    end
    isempty(both) ||
        error("$toml: [compile] header_sources: $(join(both, ", ")). A header source defines its functions " *
              "and is compiled once, by itself; every generated unit includes the headers of [wrap] " *
              "shim_headers and [types] template_headers, and would define them a second time. List it " *
              "in [compile] header_sources only.")
    return config
end

"""
    _check_instantiate(types, wrap, graph, toml_path) -> types

`[types] instantiate` names C++ functions a generated unit emits
(`Compiler.generate_instantiated_functions`), so a project that compiles no
such unit refuses it here instead of ignoring it: a C project, a Rust
project (its generic functions are listed in `[rust] instantiate`).

A graph-mode project is several libraries, so every entry of the section is
refused there, whichever key it is under: each library states its own in
`[graph.types.<target>]` (`_parse_graph_types`).
"""
function _check_instantiate(types::TypesConfig, wrap::WrapConfig, graph, toml_path::AbstractString)::TypesConfig
    graph === nothing || _refuse_graph_top_level_types(types, toml_path)
    isempty(types.instantiate) && return types
    wrap.language === :rust &&
        error("$toml_path: [types] instantiate names C++ functions. A Rust project lists the generic " *
              "functions to wrap in [rust] instantiate.")
    wrap.language === :cpp ||
        error("$toml_path: [types] instantiate names C++ functions, and [wrap] language is " *
              "$(repr(string(wrap.language))).")
    return types
end

"""
    _check_records(types, wrap, ingest, toml_path) -> types

`[types] records` names types a generated unit of the build describes
(`Compiler.generate_visible_records`, C and C++), so a project RepliBuild
compiles no such unit for refuses it: a Rust one, and an ingested library.
"""
function _check_records(types::TypesConfig, wrap::WrapConfig, ingest, toml_path::AbstractString)::TypesConfig
    isempty(types.records) && return types
    wrap.language === :rust &&
        error("$toml_path: [types] records names C and C++ types. A [rust] project's types come from its crate: " *
              "remove the key.")
    ingest === nothing ||
        error("$toml_path: [types] records has the build describe the types it names, and an [ingest] project " *
              "builds nothing: its types are those the library's own debug information has. Remove the key.")
    return types
end

"""
The keys of `[types]` a library of a graph states in its own
`[graph.types.<target>]` table: the lists the build's generated units are made
from.
"""
const GRAPH_TYPES_KEYS = ("templates", "template_headers", "records", "instantiate")

"The heading of the table a graph library's type keys are written under, for messages."
graph_types_table(target::AbstractString)::String =
    "[graph.types." * (occursin(r"^[A-Za-z0-9_-]+$", target) ? String(target) : repr(String(target))) * "]"

"An error when a graph recipe's top-level `[types]` has entries, saying where they go."
function _refuse_graph_top_level_types(types::TypesConfig, toml_path::AbstractString)
    lists = (types.templates, types.template_headers, types.records, types.instantiate)
    given = String[k for (k, v) in zip(GRAPH_TYPES_KEYS, lists) if !isempty(v)]
    isempty(given) ||
        error("$toml_path: [types] $(join(given, ", ")): a [graph] project is several libraries, and [types] " *
              "does not say which of them the entries are for. Write them under [graph.types.<target>], " *
              "where <target> is the CMake target of the library that is to have them.")
    isempty(types.custom_mappings) ||
        error("$toml_path: [types.custom] is not applied in graph mode. A library's own type entries " *
              "($(join(GRAPH_TYPES_KEYS, ", "))) are written under [graph.types.<target>].")
    return nothing
end

"""
Platform names a `[platform.<name>]` table may use. Linux and Windows are the
supported hosts; `macos` is accepted so a config can carry its overlay ahead of
support.
"""
const PLATFORM_KEYS = ("linux", "windows", "macos")

"""
Relative `[compile] source_files` / `include_dirs` are relative to the project
root: the rule `root` itself follows against the TOML. They used to reach clang
as written, which made them relative to the process cwd, i.e. the TOML's
directory during `build`, and that is the root only while `root = "."`.
"""
function _rooted_compile_paths(c::CompileConfig, root::AbstractString)::CompileConfig
    rooted(p) = isabspath(p) ? p : normpath(joinpath(root, p))
    return CompileConfig(map(rooted, c.source_files), map(rooted, c.include_dirs),
                         c.flags, c.defines, c.parallel, c.aot_thunks, c.visibility, c.header_sources, c.auto_include_dirs)
end

"""The `[platform.<name>]` key for the running host, or `nothing` for any other OS."""
host_platform_key() = Sys.iswindows() ? "windows" : Sys.isapple() ? "macos" :
                      Sys.islinux() ? "linux" : nothing

"""
    apply_platform_overlay(data, toml_path; platform=host_platform_key()) -> Dict

Merge `[platform.<host>]` over the rest of a parsed replibuild.toml, and drop the
`platform` table so nothing downstream sees it.

One config has to build on Linux and Windows, and the two disagree on link
libraries (`dl`, `rt` do not exist under mingw), platform defines
(`LUA_USE_LINUX`, `_GLFW_X11`), and which platform sources to exclude. Tables
merge key by key at any depth; any other value (string, number, array) replaces
the base outright, so `link_libraries = []` under `[platform.windows.link]` does
empty the list. Keep the base section correct for one host and override only on
the other: a RepliBuild that predates this table ignores it and sees the base.

An unknown platform name is a hard error. A misspelled `[platform.window]` would
otherwise drop the overlay silently on the one host it exists for.
"""
function apply_platform_overlay(data::AbstractDict, toml_path::AbstractString;
                                platform::Union{String,Nothing}=host_platform_key())
    haskey(data, "platform") || return data
    overlays = data["platform"]
    overlays isa AbstractDict ||
        error("[platform] in $toml_path must be a table of per-platform tables, e.g. [platform.windows.link]")
    for (name, overlay) in overlays
        name in PLATFORM_KEYS ||
            error("[platform.$name] in $toml_path: unknown platform; expected one of $(join(PLATFORM_KEYS, ", "))")
        overlay isa AbstractDict ||
            error("[platform.$name] in $toml_path must be a table, e.g. [platform.$name.link]")
    end
    base = Dict{String,Any}(k => v for (k, v) in data if k != "platform")
    (platform === nothing || !haskey(overlays, platform)) && return base
    return _merge_overlay(base, overlays[platform])
end

function _merge_overlay(base::AbstractDict, over::AbstractDict)
    out = Dict{String,Any}(base)
    for (k, v) in over
        cur = get(out, k, nothing)
        out[k] = (v isa AbstractDict && cur isa AbstractDict) ? _merge_overlay(cur, v) : v
    end
    return out
end

"""Parse [project] section"""
function parse_project_config(data::Dict, toml_path::String)::ProjectConfig
    project = get(data, "project", Dict())

    # Defaults
    default_root = dirname(abspath(toml_path))
    default_name = basename(default_root)

    name = get(project, "name", default_name)
    root = get(project, "root", default_root)
    # A relative root is relative to the TOML file, not to the process cwd.
    # `root = "."` used to mean "wherever `use()` happened to be called", so a
    # registered package cloned its dependencies into the caller's directory
    # and compiled against whatever headers that directory happened to have.
    if !isabspath(root)
        root = normpath(abspath(joinpath(dirname(abspath(toml_path)), root)))
        # This Julia keeps the trailing separator on `abspath(joinpath(dir, "."))`.
        root == "/" || (root = String(rstrip(root, ['/', '\\'])))
    end

    # Parse or generate UUID
    uuid = if haskey(project, "uuid")
        try
            UUID(project["uuid"])
        catch
            @warn "Invalid UUID in config, generating new one"
            uuid4()
        end
    else
        uuid4()
    end

    return ProjectConfig(name, root, uuid)
end

"""Parse [paths] section"""
function parse_paths_config(data::Dict)::PathsConfig
    paths = get(data, "paths", Dict())

    return PathsConfig(
        get(paths, "source", "src"),
        get(paths, "include", "include"),
        get(paths, "output", "julia"),
        get(paths, "build", "build"),
        get(paths, "cache", ".replibuild_cache")
    )
end

"""Parse [discovery] section"""
function parse_discovery_config(data::Dict)::DiscoveryConfig
    discovery = get(data, "discovery", Dict())

    return DiscoveryConfig(
        get(discovery, "enabled", true),
        get(discovery, "walk_dependencies", true),
        get(discovery, "max_depth", 10),
        get(discovery, "ignore_patterns", ["build", ".git", ".cache"]),
        get(discovery, "parse_ast", true)
    )
end

"""Parse [compile] section"""
function parse_compile_config(data::Dict)::CompileConfig
    compile = get(data, "compile", Dict())
    flags = get(compile, "flags", ["-std=c++17", "-fPIC"])

    raw_vis = get(compile, "visibility", "default")
    vis = Symbol(lowercase(string(raw_vis)))
    vis in (:default, :hidden) || error("""
    RepliBuild: [compile] visibility = "$(raw_vis)" is not a valid value.

    Expected "default" (every external definition reaches the dynamic symbol table,
    the historical behaviour) or "hidden" (only definitions the library annotated
    `visibility("default")` do).

    Run `RepliBuild.VisibilityProbe.visibility_probe("<this toml>")` before choosing
    "hidden" — on a library that does not annotate its exports it erases the whole
    API, and the build is refused rather than shipped.
    """)

    # ONE spelling wins, or the config lies about what it built. A raw
    # `-fvisibility=` in `flags` is the legacy form and still works; it is only a
    # contradiction when the key ALSO asks for something, and then it is genuinely
    # ambiguous which the author meant.
    raw = findfirst(f -> startswith(f, "-fvisibility="), flags)
    if raw !== nothing && vis === :hidden && flags[raw] != "-fvisibility=hidden"
        error("""
        RepliBuild: [compile] visibility and [compile] flags disagree.

            visibility = "hidden"
            flags      = [… "$(flags[raw])" …]

        Which of the two is meant to decide the library's exported surface is
        undecidable here, and getting it wrong silently changes the wrapper's API.
        Drop the `-fvisibility=` entry from flags and let the key decide.
        """)
    end

    return CompileConfig(
        get(compile, "source_files", String[]),
        get(compile, "include_dirs", String[]),
        flags,
        get(compile, "defines", Dict{String,String}()),
        get(compile, "parallel", true),
        get(compile, "aot_thunks", false),
        vis,
        String[String(strip(h)) for h in get(compile, "header_sources", String[])],
        String[]
    )
end

"""Parse [link] section"""
function parse_link_config(data::Dict, wrap_language::Symbol=:cpp)::LinkConfig
    link = get(data, "link", Dict())

    # Parse optimization level (strip "O" prefix if present)
    opt_level = get(link, "optimization_level", "0")
    if startswith(opt_level, "O") || startswith(opt_level, "o")
        opt_level = opt_level[2:end]
    end

    # Off unless the recipe asks, for every language: `enable_lto` is the
    # llvmcall calling mode (the linked module embedded in the wrapper), not an
    # optimization flag, and a recipe written without the line is a plain
    # `ccall` wrapper. Through 5.0.0 a C recipe with no line got it.
    default_lto = false

    return LinkConfig(
        opt_level,
        get(link, "enable_lto", default_lto),
        get(link, "link_libraries", String[]),
        get(link, "link_dirs", String[]),
        get(link, "fallback", false),
        get(link, "promote_statics", true)
    )
end

"""Parse [binary] section"""
function parse_binary_config(data::Dict)::BinaryConfig
    binary = get(data, "binary", Dict())

    # Parse type as symbol
    type_str = get(binary, "type", "shared")
    binary_type = Symbol(type_str)

    # Validate type
    if !(binary_type in [:shared, :static, :executable])
        @warn "Invalid binary.type: $type_str, using :shared"
        binary_type = :shared
    end

    return BinaryConfig(
        binary_type,
        get(binary, "output_name", ""),  # Empty = auto-generate
        get(binary, "strip_symbols", false)
    )
end

"""
One `[wrap] shim_defines` entry: a macro name, optionally `=VALUE`, with no
line break (`\\z`, because `\$` also matches before a final newline).
"""
const SHIM_DEFINE_RE = r"^[A-Za-z_][A-Za-z0-9_]*(=[^\r\n]*)?\z"

"""
    shim_define_line(entry) -> String

The `#define` line for one `[wrap] shim_defines` entry. `NAME` alone is defined
as `1`, as `-DNAME` would be, so `#if NAME` works as well as `#ifdef NAME`.
"""
function shim_define_line(entry::AbstractString)::String
    name, value = occursin('=', entry) ? split(entry, '='; limit = 2) : (entry, "1")
    return "#define $name $value"
end

"""Parse [wrap] section"""
function parse_wrap_config(data::Dict)::WrapConfig
    wrap = get(data, "wrap", Dict())

    # Parse style as symbol
    style_str = get(wrap, "style", "clang")
    wrap_style = Symbol(style_str)

    # Validate style
    if !(wrap_style in [:clang, :basic, :none])
        @warn "Invalid wrap.style: $style_str, using :clang"
        wrap_style = :clang
    end

    # Parse varargs overloads. Shape errors are LOUD: the old parser silently
    # dropped anything that wasn't a list-of-lists, so `f = ["Cint"]` (a very
    # easy way to write `f = [["Cint"]]`) quietly became zero overloads and
    # the user only saw a "no overloads configured" warning at wrap time.
    varargs = get(wrap, "varargs", Dict())
    varargs_overloads = Dict{String,Vector{Vector{String}}}()
    varargs_proven_at = ""

    for (func, sigs) in varargs
        # Reserved metadata key: the upstream commit these signatures were
        # verified against. Only claimed when the value is a String — a C
        # function genuinely named `proven_at` would carry a Vector and still
        # parse as an overload table, so the reservation cannot shadow real API.
        if String(func) == "proven_at" && isa(sigs, AbstractString)
            varargs_proven_at = String(sigs)
            continue
        end
        isa(sigs, Vector) || error("""
            RepliBuild: [wrap.varargs.$func] must be a list of type lists, e.g.
                $func = [["Cstring"], ["Cint", "Cdouble"]]
            got: $(repr(sigs))""")
        sig_list = Vector{Vector{String}}()
        for s in sigs
            isa(s, Vector) || error("""
                RepliBuild: [wrap.varargs.$func] entries must each be a LIST of
                variadic type names — one list per overload:
                    $func = [["Cstring"], ["Cint", "Cdouble"]]
                got entry: $(repr(s)) (did you write ["Cint"] instead of [["Cint"]]?)""")
            push!(sig_list, String[string(x) for x in s])
        end
        varargs_overloads[String(func)] = sig_list
    end

    # Parse macros
    macros_raw = get(wrap, "macros", Dict())
    macros = Dict{String,Dict{String,Any}}()
    for (m_name, m_val) in macros_raw
        if isa(m_val, Dict)
            macros[String(m_name)] = m_val
        end
    end

    shim_headers = get(wrap, "shim_headers", String[])

    # [wrap] shim_defines = ["STB_IMAGE_IMPLEMENTATION", "STBI_ONLY_PNG=1"]
    # Each entry becomes a `#define` line in generated C, so it must be one
    # object-like definition: a line break would inject code. A bad entry is an
    # error, not a warning: a dropped define builds the library without the
    # implementation, and its functions leave the wrapper with no other symptom.
    shim_defines = String[]
    for d in get(wrap, "shim_defines", String[])
        (d isa AbstractString && occursin(SHIM_DEFINE_RE, d)) || error("""
            RepliBuild: [wrap] shim_defines entries are what you would write after
            -D, on one line: NAME or NAME=VALUE. Got: $(repr(d))""")
        push!(shim_defines, String(d))
    end
    if !isempty(shim_defines) && isempty(shim_headers)
        error("""
            RepliBuild: [wrap] shim_defines is set but shim_headers is empty. The
            defines apply to the headers the shim file includes: name the header
            whose implementation they turn on in [wrap] shim_headers.""")
    end

    # [wrap] exclude_symbols = ["matmul_*", "vk::*"]
    # Entries are globs (* and ?), not regexes — a symbol list is written by
    # hand against `nm` output, where a literal `*` never appears but `(`, `+`
    # and `.` all do, so regex syntax would make the common case need escaping.
    exclude_symbols = String[]
    for pat in get(wrap, "exclude_symbols", String[])
        if pat isa AbstractString && !isempty(strip(String(pat)))
            push!(exclude_symbols, String(pat))
        else
            @warn "[wrap] exclude_symbols: entries must be non-empty strings; ignoring $(repr(pat))"
        end
    end

    # [wrap] blocking = ["uv_run", "ns::Pool::~Pool()"]
    # An error, not a warning: an entry that is dropped leaves the hang it was
    # written for, with nothing to see.
    blocking = get(wrap, "blocking", String[])
    (blocking isa AbstractVector && all(p -> p isa AbstractString && !isempty(strip(p)), blocking)) || error("""
        RepliBuild: [wrap] blocking is a list of names or patterns of the functions
        that wait, e.g. blocking = ["uv_run", "uv_*_wait"]. Got: $(repr(blocking))""")
    (isempty(blocking) || !(get(wrap, "language", "") == "rust" || haskey(data, "rust"))) || error("""
        RepliBuild: [wrap] blocking is for C and C++ projects. A [rust] project's
        functions cannot be named in it yet: remove the key.""")

    # [wrap.lengths] leveldb_get = "vallen"
    # An error, not a warning: a dropped entry leaves text read to the next NUL.
    lengths = Dict{String,Union{String,Int}}()
    lengths_raw = get(wrap, "lengths", Dict{String,Any}())
    lengths_raw isa AbstractDict || error("""
        RepliBuild: [wrap.lengths] is a table of `function = "parameter"` entries: the
        parameter that holds how long what the function returns is. Got: $(repr(lengths_raw))""")
    for (k, v) in lengths_raw
        ok = !isempty(strip(String(k))) && ((v isa AbstractString && !isempty(strip(v))) || (v isa Integer && !(v isa Bool) && v >= 1))
        ok || error("""
            RepliBuild: [wrap.lengths] $(repr(String(k))) = $(repr(v)): the value is the name of one of the
            function's parameters, as its header writes it, or its place among them (1 is the first).""")
        lengths[String(k)] = v isa Integer ? Int(v) : String(strip(v))
    end
    (isempty(lengths) || !(get(wrap, "language", "") == "rust" || haskey(data, "rust"))) || error("""
        RepliBuild: [wrap.lengths] is for C and C++ projects: a Rust function that returns
        a slice or a string already says how long it is. Remove the table.""")

    # [wrap] surface_types_only = true / surface_types_extra = ["MD_*_DETAIL"]
    # Same glob dialect as exclude_symbols, and for the same reason.
    surface_types_only = get(wrap, "surface_types_only", false)
    if !(surface_types_only isa Bool)
        @warn "[wrap] surface_types_only must be true or false; ignoring $(repr(surface_types_only))"
        surface_types_only = false
    end
    surface_types_extra = String[]
    for pat in get(wrap, "surface_types_extra", String[])
        if pat isa AbstractString && !isempty(strip(String(pat)))
            push!(surface_types_extra, String(pat))
        else
            @warn "[wrap] surface_types_extra: entries must be non-empty strings; ignoring $(repr(pat))"
        end
    end
    if !isempty(surface_types_extra) && !surface_types_only
        @warn "[wrap] surface_types_extra is set but surface_types_only is false — " *
              "nothing is being filtered, so the keep-list has no effect."
    end

    # [wrap] headers = ["oneapi/dnnl/dnnl.h"] — scope the Clang.jl walk.
    wrap_headers = String[]
    for h in get(wrap, "headers", String[])
        if h isa AbstractString && !isempty(strip(String(h)))
            push!(wrap_headers, String(h))
        else
            @warn "[wrap] headers: entries must be non-empty strings; ignoring $(repr(h))"
        end
    end
    if !isempty(wrap_headers) && !get(wrap, "use_clang_jl", true)
        @warn "[wrap] headers is set but use_clang_jl = false — the header walk " *
              "is off entirely, so the list has no effect. Drop one or the other."
    end

    # Parse owned char* returns: [wrap.cstring_owned] func = "free_symbol".
    # The wrapper copies the returned string then frees the C buffer through
    # the named library symbol (ownership isn't visible in DWARF).
    cstring_owned_raw = get(wrap, "cstring_owned", Dict())
    cstring_owned = Dict{String,String}()
    for (f_name, free_sym) in cstring_owned_raw
        if free_sym isa AbstractString && !isempty(free_sym)
            cstring_owned[String(f_name)] = String(free_sym)
        else
            @warn "[wrap.cstring_owned] $f_name: value must be the free function's symbol name (a string); ignoring"
        end
    end

    # A [rust] section makes the project Rust; any other project is C++ unless
    # it says C. `load_config` refuses a [rust] project that names another.
    language_str = get(wrap, "language", haskey(data, "rust") ? "rust" : "cpp")
    language_sym = Symbol(language_str)

    # [wrap.rename] — `key = "julia_name"`, key a mangled symbol or the Julia
    # name the wrapper would bind (anchored glob). The value must be a Julia
    # identifier: anything else would make the wrapper unparseable, which the
    # write-time guard would then report as a generator bug.
    rename = Dict{String,String}()
    rename_raw = get(wrap, "rename", Dict())
    rename_raw isa AbstractDict || error("""
        RepliBuild: [wrap.rename] must be a table of `key = "julia_name"` entries,
        got $(repr(rename_raw)).""")
    for (k, v) in rename_raw
        key = String(k)
        isempty(strip(key)) && error("RepliBuild: [wrap.rename] has an empty key.")
        v isa AbstractString || error("""
            RepliBuild: [wrap.rename] $(repr(key)): the value must be a string naming the
            Julia function to bind, got $(repr(v)).""")
        value = String(v)
        if !_is_julia_binding_name(value)
            error("""
            RepliBuild: [wrap.rename] $(repr(key)) = $(repr(value)): the value is not a Julia identifier.
            It is the function name the wrapper binds, so it must be one (letters, digits,
            `_` and `!`; not a reserved word).""")
        end
        rename[key] = value
    end

    tier1_raw = get(wrap, "tier1", Dict())
    tier1 = Tier1Config(
        get(tier1_raw, "enable", false),
        String[string(x) for x in get(tier1_raw, "exclude", String[])],
        Int(get(tier1_raw, "max_slice_kb", 64)),
        get(tier1_raw, "allow_setjmp", false),
    )

    # A stale key must not vanish quietly. The value is not stored.
    if haskey(wrap, "dag")
        @warn "[wrap] dag was removed along with DAGDiff; the key is ignored"
    end

    return WrapConfig(
        get(wrap, "enabled", true),
        wrap_style,
        language_sym,
        get(wrap, "module_name", ""),  # Empty = auto-generate
        get(wrap, "use_clang_jl", true),
        varargs_overloads,
        varargs_proven_at,
        macros,
        shim_headers,
        shim_defines,
        exclude_symbols,
        surface_types_only,
        surface_types_extra,
        wrap_headers,
        cstring_owned,
        tier1,
        rename,
        String[String(p) for p in blocking],
        lengths,
        _parse_rename_types(data, wrap)
    )
end

# [wrap.rename_types]: `"C or C++ name" = "JuliaName"`. A type's name has no `!`.
function _parse_rename_types(data::AbstractDict, wrap::AbstractDict)::Dict{String,String}
    out = Dict{String,String}()
    raw = get(wrap, "rename_types", Dict())
    raw isa AbstractDict || error("""
        RepliBuild: [wrap.rename_types] must be a table of `"C++ type" = "JuliaName"` entries,
        got $(repr(raw)).""")
    isempty(raw) && return out
    where_ = haskey(data, "graph") ? "a [graph]" :
             (get(wrap, "language", "") == "rust" || haskey(data, "rust")) ? "a [rust]" : nothing
    where_ === nothing || error("""
        RepliBuild: [wrap.rename_types] does not work in $where_ project: remove the table.
        In your own code, `const Name = M.the_type` gives a type a short name.""")
    for (k, v) in raw
        key = String(k)
        isempty(strip(key)) && error("RepliBuild: [wrap.rename_types] has an empty key.")
        (v isa AbstractString && occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", v) && _is_julia_binding_name(String(v))) || error("""
            RepliBuild: [wrap.rename_types] $(repr(key)) = $(repr(v)): the value must be a plain
            Julia name for the type (letters, digits and `_`; not a reserved word).""")
        out[key] = String(v)
    end
    return out
end

"""
    _is_julia_binding_name(name) -> Bool

Whether `name` can be bound as a function at top level: an identifier the
parser accepts in that position. `Base.isidentifier` alone says yes to
reserved words (`end`, `function`), which the generated `function end(x)`
would then fail on, so the parser is asked, in that exact position.
"""
function _is_julia_binding_name(name::AbstractString)::Bool
    Base.isidentifier(name) || return false
    ex = Meta.parse("function $(name)(x) end"; raise = false)
    return ex isa Expr && ex.head === :function && ex.args[1] isa Expr &&
           ex.args[1].head === :call && ex.args[1].args[1] === Symbol(name)
end

"""Parse [llvm] section"""
function parse_llvm_config(data::Dict)::LLVMConfig
    llvm = get(data, "llvm", Dict())

    # Parse toolchain as symbol
    toolchain_str = get(llvm, "toolchain", "auto")
    toolchain = Symbol(toolchain_str)

    # Validate toolchain
    if !(toolchain in [:auto, :system, :jll])
        @warn "Invalid llvm.toolchain: $toolchain_str, using :auto"
        toolchain = :auto
    end

    return LLVMConfig(
        toolchain,
        get(llvm, "version", "")  # Empty = auto-detect
    )
end

"""Parse [workflow] section"""
function parse_workflow_config(data::Dict)::WorkflowConfig
    workflow = get(data, "workflow", Dict())

    # Parse stages as symbols
    stages_raw = get(workflow, "stages", ["discover", "compile", "link", "binary", "wrap"])
    stages = Symbol[Symbol(s) for s in stages_raw]

    return WorkflowConfig(stages)
end

"""Parse [cache] section"""
function parse_cache_config(data::Dict)::CacheConfig
    cache = get(data, "cache", Dict())

    return CacheConfig(
        get(cache, "enabled", true),
        get(cache, "directory", ".replibuild_cache")
    )
end

"""Parse [dependencies] section"""
function parse_dependencies_config(data::Dict)::DependenciesConfig
    deps = get(data, "dependencies", Dict())
    items = Dict{String, DependencyItem}()
    
    for (name, conf) in deps
        if isa(conf, Dict)
            commit = String(get(conf, "commit", ""))
            # Validate here, not at fetch time: a malformed pin must not reach the
            # resolver and read as "no pin" (silently restoring trust-the-tag).
            if !isempty(commit) && !occursin(r"^[0-9a-fA-F]{40}$", commit)
                error("[dependencies.$name] commit must be a full 40-hex object name, got: $commit\n" *
                      "Abbreviated SHAs are rejected — they are ambiguous across future history.")
            end
            dep_type = get(conf, "type", "local")
            sha256, subdir = _parse_dep_archive(String(name), dep_type, conf)
            items[String(name)] = DependencyItem(
                dep_type,
                get(conf, "url", ""),
                get(conf, "tag", ""),
                lowercase(commit),
                get(conf, "path", ""),
                get(conf, "pkg_config", ""),
                get(conf, "exclude", String[]),
                _parse_dep_submodules(String(name), dep_type, get(conf, "submodules", String[])),
                sha256,
                subdir,
            )
        end
    end

    return DependenciesConfig(items)
end

"""
Validate the archive keys of `[dependencies.<name>]`. An archive dependency is a
tarball at `url`, and its `sha256` is required: a URL alone pins nothing (the
file behind it can change), and the hash is the only identity that survives
`clean()`, as `commit` is for a git dependency. `subdir` names the directory
inside the unpacked archive that is the dependency root; it is relative and
never climbs out. Both keys belong to `type = "archive"` only.
"""
function _parse_dep_archive(name::String, dep_type::AbstractString, conf::Dict)
    sha = lowercase(String(get(conf, "sha256", "")))
    subdir = String(get(conf, "subdir", ""))
    if dep_type == "archive"
        isempty(String(get(conf, "url", ""))) &&
            error("[dependencies.$name] type = \"archive\" needs a url (the tarball to fetch)")
        occursin(r"^[0-9a-f]{64}$", sha) ||
            error("[dependencies.$name] type = \"archive\" needs sha256 = \"<64 hex>\" of the tarball; got: $(repr(sha)).\n" *
                  "Compute it with `sha256sum <file>` (or `bytes2hex(open(SHA.sha256, file))`) and pin it: " *
                  "a URL alone pins nothing, and the hash is what a rebuild from cold checks.")
        (isabspath(subdir) || occursin(r"(^|[/\\])\.\.([/\\]|$)", subdir)) &&
            error("[dependencies.$name] subdir must be a relative path inside the archive, got: $(repr(subdir))")
    else
        isempty(sha) || error("[dependencies.$name] sha256 applies only to type = \"archive\"; this dependency is type = \"$dep_type\"")
        isempty(subdir) || error("[dependencies.$name] subdir applies only to type = \"archive\"; this dependency is type = \"$dep_type\"")
    end
    return sha, subdir
end

"""
Validate `[dependencies.<name>] submodules`: each entry is a submodule path as git
records it (relative, `/`-separated), and reaches git as an argument after `--`.
Refused here rather than at fetch time, where a bad entry would read as a failed
clone and the dependency would resolve to nothing.
"""
function _parse_dep_submodules(name::String, dep_type::AbstractString, raw)::Vector{String}
    raw isa AbstractVector ||
        error("[dependencies.$name] submodules must be a list of paths, e.g. [\"libs/math\"]; got: $(repr(raw))")
    isempty(raw) && return String[]
    dep_type == "git" ||
        error("[dependencies.$name] submodules applies only to type = \"git\"; this dependency is type = \"$dep_type\"")
    subs = String[]
    for s in raw
        s isa AbstractString ||
            error("[dependencies.$name] submodules entries must be strings; got: $(repr(s))")
        why = isempty(s)                          ? "is empty" :
              startswith(s, "-")                  ? "starts with '-' (it would read as a git option)" :
              startswith(s, "/")                  ? "is absolute; give the path inside the repository" :
              !occursin(r"^[A-Za-z0-9._+/-]+$", s) ? "may contain only letters, digits, '.', '_', '+', '-' and '/'" :
              any(isempty, split(s, '/'))         ? "has an empty path component (a doubled or trailing '/')" :
              any(in((".", "..")), split(s, '/')) ? "has a '.' or '..' component" :
              nothing
        why === nothing ||
            error("[dependencies.$name] submodules entry $(repr(s)) $why")
        push!(subs, String(s))
    end
    return sort!(unique!(subs))
end

"""Parse [types] section - Type validation settings for FFI generation"""
function parse_types_config(data::Dict)::TypesConfig
    types = get(data, "types", Dict())

    # Parse strictness mode
    strictness_str = get(types, "strictness", "warn")
    strictness = if strictness_str == "strict"
        :strict
    elseif strictness_str == "permissive"
        :permissive
    else
        :warn  # Default
    end

    # Parse custom type mappings from [types.custom] table
    custom = get(types, "custom", Dict())
    custom_mappings = Dict{String,String}()
    for (k, v) in custom
        custom_mappings[String(k)] = String(v)
    end

    templates = get(types, "templates", String[])
    template_headers = get(types, "template_headers", String[])

    return TypesConfig(
        strictness,
        get(types, "allow_unknown_structs", true),
        get(types, "allow_unknown_enums", false),
        get(types, "allow_function_pointers", true),
        custom_mappings,
        templates,
        template_headers,
        String[String(r) for r in get(types, "records", String[])],
        String[String(strip(f)) for f in get(types, "instantiate", String[])]
    )
end

"""
    enforce_varargs_provenance(config)

Check a `[wrap.varargs]` table against the upstream commit it claims to have been
verified against (`proven_at`).

A varargs table is the one part of a `replibuild.toml` that a rebuild cannot
re-derive. Sources, flags, headers and excludes all fail loudly when they stop
matching upstream — a missing file, an unresolvable header, a link error. The
variadic signatures do not: they are a human's reading of upstream's API, and
after a version bump they will happily regenerate wrappers describing calls that
no longer exist. `proven_at` turns that silent drift into a hard stop.

Rules:
  * no varargs table                     -> nothing to check
  * varargs, no `proven_at`              -> warn (unversioned claim)
  * `proven_at` != resolved dep commit   -> error
  * `proven_at` with nothing to compare  -> error (a pin that cannot be checked
                                            is worse than no pin: it reads as
                                            verified and is not)

The commit is resolved from `[dependencies]`: the entry whose name matches
`project.name` if there is one, otherwise the sole entry carrying a commit.
Prefixes match, so a short hash is accepted.

Called from `Wrapper.wrap_library`, not from `load_config`: wrapping is the only
stage that consumes varargs signatures, so a bare `build()` has nothing to go
stale. Keeping it out of the config layer also keeps the config-surface guard
honest — a field read only by its own parser is exactly what that guard exists
to catch.
"""
function enforce_varargs_provenance(config::RepliBuildConfig)
    isempty(config.wrap.varargs_overloads) && return nothing

    funcs = join(sort(collect(keys(config.wrap.varargs_overloads))), ", ")
    pinned = config.wrap.varargs_proven_at

    if isempty(pinned)
        @warn """
        [wrap.varargs] in $(config.config_file) is unversioned.
        These signatures ($funcs) are a human claim about upstream's variadic
        API that no rebuild can re-verify. If the dependency is bumped they will
        silently regenerate against the new sources and report success.
        Pin them by adding the commit they were checked against:
            [wrap.varargs]
            proven_at = "<upstream commit>"
        """
        return nothing
    end

    # Resolve the commit this pin should be compared against.
    with_commit = [(n, d.commit) for (n, d) in config.dependencies.items
                   if !isempty(d.commit)]
    resolved = if isempty(with_commit)
        nothing
    elseif haskey(config.dependencies.items, config.project.name) &&
           !isempty(config.dependencies.items[config.project.name].commit)
        config.dependencies.items[config.project.name].commit
    elseif length(with_commit) == 1
        with_commit[1][2]
    else
        names = join(sort([n for (n, _) in with_commit]), ", ")
        error("""
        RepliBuild: [wrap.varargs] proven_at = "$pinned" cannot be checked —
        $(length(with_commit)) dependencies declare a commit ($names) and none is
        named "$(config.project.name)", so there is no single upstream to compare
        against. Rename the primary dependency to match project.name.""")
    end

    resolved === nothing && error("""
    RepliBuild: [wrap.varargs] proven_at = "$pinned" cannot be checked — no
    [dependencies.*] entry declares a `commit`. A pin that cannot be verified
    reads as provenance and provides none. Either pin the dependency commit or
    drop proven_at and accept the unversioned warning.""")

    # Prefixes match so a short hash is usable.
    if !startswith(resolved, pinned) && !startswith(pinned, resolved)
        error("""
        RepliBuild: [wrap.varargs] is stale in $(config.config_file).
          proven_at:        $pinned
          dependency commit: $resolved
        The variadic signatures ($funcs) were verified against a different
        upstream revision than the one being built. Nothing in the build can
        re-derive them, so they must be re-checked by hand against the new
        sources. Once confirmed, update proven_at to the commit above.""")
    end

    return nothing
end

"""
Parse [ingest] section. Returns `nothing` when the section is absent (source-build mode).
"""
function parse_ingest_config(data::Dict, toml_path::String)::Union{Nothing,IngestConfig}
    haskey(data, "ingest") || return nothing
    ingest = data["ingest"]
    isa(ingest, Dict) || return nothing

    library = String(get(ingest, "library", ""))
    if isempty(library)
        @warn "[ingest] section in $toml_path is missing required field 'library'"
        return nothing
    end

    # Resolve relative paths against the toml's directory so users can write
    # library = "build/libfoo.so" and have it just work.
    if !isabspath(library)
        library = abspath(joinpath(dirname(abspath(toml_path)), library))
    end

    headers = String[String(h) for h in get(ingest, "headers", String[])]
    extra_link_libs = String[String(l) for l in get(ingest, "extra_link_libs", String[])]

    return IngestConfig(library, headers, extra_link_libs)
end

"The keys a `[graph]` section may have."
const GRAPH_KEYS = ("source", "dependency", "targets", "options", "build_type", "project_targets", "types")

"The dependency types whose checkout is a source tree a `[graph]` can configure."
const GRAPH_DEPENDENCY_TYPES = ("git", "archive", "local")

# Absolute, normalised and `/`-separated, without a trailing separator: every
# path the graph modules store has that spelling (BuildGraph's rule).
function _graph_path(p::AbstractString)::String
    s = replace(normpath(abspath(String(p))), '\\' => '/')
    return (length(s) > 1 && endswith(s, '/') && !endswith(s, ":/")) ? s[1:end-1] : s
end

"""
    parse_graph_config(data, root, paths, deps = parse_dependencies_config(data))
        -> Union{Nothing,GraphConfig}

Parse the `[graph]` section; `nothing` when there is none (one library).
`source` resolves against the project `root`, as `[compile]` paths do; the
cmake build tree is `<[paths] build>/cmake` and the output directory
`[paths] output`, both under the root unless absolute.

`dependency` names the `[dependencies.<name>]` entry whose checkout is the
CMake project. It must be an entry of `deps` of a type that has a source tree
(`GRAPH_DEPENDENCY_TYPES`; a `system` dependency is flags), and `source` is
then kept relative, `/`-separated and inside the checkout (`"."` by default):
the checkout's place is the resolver's to say, so `GraphMode.source_dir`
joins the two at build time.

A `[graph]` section is new, so it is strict where older sections are not: an
unknown key or a value of the wrong type is an error naming it, rather than a
setting that silently does nothing.
"""
function parse_graph_config(data::Dict, root::AbstractString, paths::PathsConfig,
                            deps::DependenciesConfig = parse_dependencies_config(data))::Union{Nothing,GraphConfig}
    haskey(data, "graph") || return nothing
    g = data["graph"]
    g isa AbstractDict || error("[graph] must be a table, e.g.\n[graph]\nsource = \".\"")
    for k in sort!(collect(String, keys(g)))
        k in GRAPH_KEYS || error("[graph] $k: unknown key; a [graph] section takes $(join(GRAPH_KEYS, ", "))")
    end
    function str(k, default)
        v = get(g, k, default)
        v isa AbstractString || error("[graph] $k must be a string, got $(repr(v))")
        return String(v)
    end
    function strs(k)
        v = get(g, k, String[])
        (v isa AbstractVector && all(x -> x isa AbstractString && !isempty(x), v)) ||
            error("[graph] $k must be a list of non-empty strings, got $(repr(v))")
        return String[String(x) for x in v]
    end
    under_root(p) = _graph_path(isabspath(p) ? p : joinpath(root, p))
    dependency = str("dependency", "")
    source = str("source", ".")
    if isempty(dependency)
        source = under_root(source)
    else
        source = _graph_dependency_source(dependency, source, deps)
    end
    return GraphConfig(source, dependency, unique(strs("targets")), strs("options"),
                       str("build_type", "Release"),
                       under_root(joinpath(paths.build, "cmake")), under_root(paths.output),
                       unique(strs("project_targets")), _parse_graph_types(get(g, "types", Dict{String,Any}())))
end

"""
    _parse_graph_types(tables) -> Dict{String,TypesConfig}

The `[graph.types.<target>]` tables, each read as `[types]` is
(`parse_types_config`) with the keys `GRAPH_TYPES_KEYS` and no other. Strict,
like the rest of `[graph]`. Whether a name is a library of the graph is known
once CMake has configured it (`GraphBuild.library_types`).
"""
function _parse_graph_types(tables)::Dict{String,TypesConfig}
    shape = "a table per library, e.g.\n[graph.types.mylib]\ntemplates = [\"ns::Box<int>\"]"
    tables isa AbstractDict || error("[graph] types must be $shape")
    out = Dict{String,TypesConfig}()
    for target in sort!(collect(String, keys(tables)))
        t = tables[target]
        t isa AbstractDict || error("[graph.types] $target: [graph.types] holds $shape")
        table = graph_types_table(target)
        for k in sort!(collect(String, keys(t)))
            k in GRAPH_TYPES_KEYS ||
                error("$table $k: unknown key; the table takes $(join(GRAPH_TYPES_KEYS, ", "))")
            v = t[k]
            (v isa AbstractVector && all(x -> x isa AbstractString && !isempty(strip(x)), v)) ||
                error("$table $k must be a list of non-empty strings, got $(repr(v))")
        end
        out[target] = parse_types_config(Dict{String,Any}("types" => t))
    end
    return out
end

"""
    _graph_dependency_source(dependency, source, deps) -> String

Check `[graph] dependency` against the `[dependencies]` entries and spell
`[graph] source` as a path inside its checkout: relative, `/`-separated,
normalised, no trailing `/`, and never leaving the checkout (`..`). Every
refusal names the key and the entry.
"""
function _graph_dependency_source(dependency::AbstractString, source::AbstractString,
                                  deps::DependenciesConfig)::String
    return _checkout_relative(dependency, source, deps; section = "graph", key = "source",
                              owner = "A graph's source", action = "configure", inside = "a directory")
end

"""
    _checkout_relative(dependency, path, deps; section, key, owner, action, inside) -> String

Check `[<section>] dependency` against the `[dependencies]` entries and spell
`[<section>] <key>` as a path inside that dependency's checkout: relative,
`/`-separated, `"."` for the checkout itself. An entry that does not exist or
has no source tree, and a path that is absolute or leaves the checkout, are
errors. `[graph]` and `[rust]` both take their source from a checkout this
way; `owner`, `action` and `inside` are the words of the message.
"""
function _checkout_relative(dependency::AbstractString, source::AbstractString, deps::DependenciesConfig;
                            section::String, key::String, owner::String, action::String,
                            inside::String)::String
    dkey = "[$section] dependency = $(repr(String(dependency)))"
    if !haskey(deps.items, dependency)
        known = sort!(collect(keys(deps.items)))
        error(dkey * " names no [dependencies] entry" *
              (isempty(known) ? "; the TOML has no [dependencies] section." :
                                "; the entries: $(join(known, ", ")).") *
              " $owner is a git, archive or local dependency ([dependencies.$dependency]).")
    end
    dep = deps.items[dependency]
    dep.type in GRAPH_DEPENDENCY_TYPES ||
        error(dkey * " names [dependencies.$dependency], type = $(repr(dep.type)), which has no source " *
              "tree to $action. $owner is a dependency of type " *
              join(repr.(GRAPH_DEPENDENCY_TYPES), ", ") * ".")
    # A rooted path too: on Windows `isabspath("/abs")` is false, and `/abs`
    # joined to the checkout would still not be a directory inside it.
    (isabspath(source) || startswith(source, ('/', '\\'))) &&
        error("[$section] $key = $(repr(String(source))) must be relative to the checkout of " *
              "[dependencies.$dependency] when $dkey is set.")
    s = replace(normpath(String(source)), '\\' => '/')
    s = String(rstrip(s, '/'))
    isempty(s) && (s = ".")
    (s == ".." || startswith(s, "../")) &&
        error("[$section] $key = $(repr(String(source))) leaves the checkout of [dependencies.$dependency]; " *
              "it must name $inside inside it.")
    return s
end

"""
    is_rust_toml(path) -> Bool

Whether the project file at `path` has a `[rust]` section, read without
loading the configuration: what a caller needs to know before it decides
which toolchain to ask about. `false` for a file that is absent or does not
parse (loading it reports that).
"""
function is_rust_toml(path::AbstractString)::Bool
    isfile(path) || return false
    data = try
        TOML.parsefile(String(path))
    catch
        return false
    end
    return haskey(data, "rust")
end

"The keys a `[rust]` section may have."
const RUST_KEYS = ("manifest", "dependency", "package", "opt_level", "features", "default_features", "instantiate")

"""
    parse_rust_config(data, root, paths, deps = parse_dependencies_config(data))
        -> Union{Nothing,RustConfig}

Parse the `[rust]` section; `nothing` when there is none. `manifest` resolves
against the project `root`, as `[compile]` paths do, or, with `dependency`,
stays relative to that dependency's checkout (`_checkout_relative`, as
`[graph] source` does). cargo's target directory is
`<[paths] build>/rust/target`.

Strict, like `[graph]`: an unknown key or a value of the wrong type is an
error naming it, rather than a setting that silently does nothing.
"""
function parse_rust_config(data::Dict, root::AbstractString, paths::PathsConfig,
                           deps::DependenciesConfig = parse_dependencies_config(data))::Union{Nothing,RustConfig}
    haskey(data, "rust") || return nothing
    r = data["rust"]
    r isa AbstractDict || error("[rust] must be a table, e.g.\n[rust]\nmanifest = \"Cargo.toml\"")
    for k in sort!(collect(String, keys(r)))
        k in RUST_KEYS || error("[rust] $k: unknown key; a [rust] section takes $(join(RUST_KEYS, ", "))")
    end
    function str(k, default)
        v = get(r, k, default)
        v isa AbstractString || error("[rust] $k must be a string, got $(repr(v))")
        return String(v)
    end
    under_root(p) = _graph_path(isabspath(p) ? p : joinpath(root, p))
    manifest = str("manifest", "Cargo.toml")
    isempty(manifest) && error("[rust] manifest must name the crate's Cargo.toml, got an empty string")
    opt = get(r, "opt_level", 0)
    (opt isa Integer && !(opt isa Bool) && 0 <= opt <= 3) ||
        error("[rust] opt_level must be an integer from 0 to 3, got $(repr(opt))")
    feats = get(r, "features", String[])
    (feats isa AbstractVector && all(x -> x isa AbstractString && !isempty(x), feats)) ||
        error("[rust] features must be a list of non-empty strings, got $(repr(feats))")
    default_features = get(r, "default_features", true)
    default_features isa Bool ||
        error("[rust] default_features must be true or false, got $(repr(default_features))")
    dependency = str("dependency", "")
    manifest = isempty(dependency) ? under_root(manifest) :
               _checkout_relative(dependency, manifest, deps; section = "rust", key = "manifest",
                                  owner = "A crate's source", action = "build", inside = "a file")
    inst = get(r, "instantiate", String[])
    (inst isa AbstractVector && all(x -> x isa AbstractString && !isempty(strip(x)) && !occursin(r"[\n\r;{}]", x), inst)) ||
        error("[rust] instantiate must be a list of Rust expressions that each name one function " *
              "(\"geo::largest::<f64>\"), got $(repr(inst))")
    return RustConfig(manifest, dependency, str("package", ""), Int(opt),
                      unique(String[String(x) for x in feats]), default_features,
                      under_root(joinpath(paths.build, "rust", "target")),
                      unique(String[String(strip(x)) for x in inst]))
end

"""Validate TOML data has minimum required fields"""
function validate_toml_data(data::Dict, toml_path::String)
    # Project name is the only truly required field
    if !haskey(data, "project")
        @warn "Missing [project] section in $toml_path"
    elseif !haskey(data["project"], "name")
        @warn "Missing project.name in $toml_path"
    end

    # Graph mode takes every source and flag from the CMake project's own graph.
    if haskey(data, "graph") && !isempty(get(get(data, "compile", Dict()), "source_files", []))
        @warn "[graph] is set but [compile].source_files is non-empty in $toml_path — graph mode compiles what the CMake project's targets list, and ignores it"
    end

    # A Rust project's sources are the crate's, which cargo finds.
    if haskey(data, "rust") && !isempty(get(get(data, "compile", Dict()), "source_files", []))
        @warn "[rust] is set but [compile].source_files is non-empty in $toml_path — cargo compiles the crate the manifest names, and ignores it"
    end

    # Ingest mode is mutually exclusive with source-build mode. A mixed config usually
    # means the user copy-pasted from a source-build template; warn but proceed (ingest wins).
    if haskey(data, "ingest")
        compile = get(data, "compile", Dict())
        if !isempty(get(compile, "source_files", []))
            @warn "[ingest] is set but [compile].source_files is non-empty in $toml_path — source files will be ignored in ingest mode"
        end
        deps = get(data, "dependencies", Dict())
        for (name, conf) in deps
            if isa(conf, Dict)
                t = get(conf, "type", "local")
                if t == "git" || t == "local"
                    @warn "[ingest] is set but [dependencies.$name] type=\"$t\" fetches sources — it will be inert in ingest mode"
                end
            end
        end
    end
end

# =============================================================================
# CONFIGURATION CREATION
# =============================================================================

"""
Create a default configuration and save to file.
"""
function create_default_config(toml_path::String="replibuild.toml")::RepliBuildConfig
    project_root = dirname(abspath(toml_path))
    project_name = basename(project_root)

    config = RepliBuildConfig(
        ProjectConfig(project_name, project_root, uuid4()),
        PathsConfig("src", "include", "julia", "build", ".replibuild_cache"),
        DiscoveryConfig(true, true, 10, ["build", ".git", ".cache"], true),
        CompileConfig(String[], String[], ["-std=c++17", "-fPIC"], Dict{String,String}(), true, false, :default, String[], String[]),
        LinkConfig("2", false, String[], String[], false, true),
        BinaryConfig(:shared, "", false),
        WrapConfig(true, :clang, :cpp, "", true, Dict{String,Vector{Vector{String}}}(), "", Dict{String,Dict{String,Any}}(), String[], String[], String[], false, String[], String[], Dict{String,String}(), Tier1Config(false, String[], 64, false), Dict{String,String}(), String[], Dict{String,Union{String,Int}}(), Dict{String,String}()),
        LLVMConfig(:auto, ""),
        WorkflowConfig([:discover, :compile, :link, :binary, :wrap]),
        CacheConfig(true, ".replibuild_cache"),
        DependenciesConfig(Dict{String, DependencyItem}()),
        TypesConfig(:warn, true, false, true, Dict{String,String}(), String[], String[], String[], String[]),
        nothing,  # ingest: source-build mode by default
        nothing,  # graph: one library by default
        nothing,  # rust: a C or C++ project by default
        toml_path,
        now()
    )

    save_config(config)
    println(" Created default configuration: $toml_path")

    return config
end

"""
    _portable_path(path, base) -> String

`path` as it should be written into a replibuild.toml: relative to `base` with `/`
separators when it lies under `base` (`"."` for `base` itself), unchanged otherwise.
An absolute path ties the file to one checkout on one OS; a discovered Hub config
carried `/home/…` into every clone. `load_config` resolves the relative form back
(`root` against the TOML, compile paths against the root).
"""
function _portable_path(path::AbstractString, base::AbstractString)::String
    isabspath(path) || return replace(String(path), '\\' => '/')
    p = String(rstrip(normpath(path), ['/', '\\']))
    b = String(rstrip(normpath(base), ['/', '\\']))
    p == b && return "."
    startswith(p, b * Base.Filesystem.path_separator) || return String(path)
    return replace(relpath(p, b), '\\' => '/')
end

"""
Save configuration to TOML file.
Only saves user-configurable settings (not runtime data).
"""
function save_config(config::RepliBuildConfig)
    data = Dict{String,Any}()
    root = config.project.root

    # [project]
    data["project"] = Dict(
        "name" => config.project.name,
        "root" => _portable_path(root, dirname(abspath(config.config_file))),
        "uuid" => string(config.project.uuid)
    )

    # [paths]
    data["paths"] = Dict(
        "source" => config.paths.source,
        "include" => config.paths.include,
        "output" => config.paths.output,
        "build" => config.paths.build,
        "cache" => config.paths.cache
    )

    # [discovery]
    data["discovery"] = Dict(
        "enabled" => config.discovery.enabled,
        "walk_dependencies" => config.discovery.walk_dependencies,
        "max_depth" => config.discovery.max_depth,
        "ignore_patterns" => config.discovery.ignore_patterns,
        "parse_ast" => config.discovery.parse_ast
    )

    # [compile]
    compile_dict = Dict(
        "flags" => config.compile.flags,
        "parallel" => config.compile.parallel,
    )
    # Only write aot_thunks when explicitly enabled — omitting it lets the
    # auto-enable logic (C+LTO → aot_thunks=true) work on reload.
    if config.compile.aot_thunks
        compile_dict["aot_thunks"] = true
    end
    # Same rule for visibility: `:default` is the absent-key behaviour, so writing
    # it would bloat every generated TOML with a no-op. Writing `"hidden"` is NOT
    # optional though — dropping it on a round trip would silently restore the
    # library's internals to the wrapper's API.
    if config.compile.visibility !== :default
        compile_dict["visibility"] = String(config.compile.visibility)
    end
    # Only save if non-empty
    if !isempty(config.compile.source_files)
        compile_dict["source_files"] = [_portable_path(p, root) for p in config.compile.source_files]
    end
    if !isempty(config.compile.include_dirs)
        compile_dict["include_dirs"] = [_portable_path(p, root) for p in config.compile.include_dirs]
    end
    if !isempty(config.compile.defines)
        compile_dict["defines"] = config.compile.defines
    end
    if !isempty(config.compile.header_sources)
        compile_dict["header_sources"] = config.compile.header_sources
    end
    data["compile"] = compile_dict

    # [link]
    link_dict = Dict(
        "optimization_level" => config.link.optimization_level,
        "enable_lto" => config.link.enable_lto
    )
    if config.link.fallback
        link_dict["fallback"] = config.link.fallback
    end
    if !config.link.promote_statics
        link_dict["promote_statics"] = false
    end
    if !isempty(config.link.link_libraries)
        link_dict["link_libraries"] = config.link.link_libraries
    end
    if !isempty(config.link.link_dirs)
        link_dict["link_dirs"] = config.link.link_dirs
    end
    data["link"] = link_dict

    # [binary]
    binary_dict = Dict(
        "type" => string(config.binary.type),
        "strip_symbols" => config.binary.strip_symbols
    )
    if !isempty(config.binary.output_name)
        binary_dict["output_name"] = config.binary.output_name
    end
    data["binary"] = binary_dict

    # [wrap]
    wrap_dict = Dict(
        "enabled" => config.wrap.enabled,
        "style" => string(config.wrap.style),
        "language" => string(config.wrap.language),
        "use_clang_jl" => config.wrap.use_clang_jl
    )
    if !isempty(config.wrap.module_name)
        wrap_dict["module_name"] = config.wrap.module_name
    end
    if !isempty(config.wrap.varargs_overloads)
        # Copy before injecting the reserved key: varargs_overloads is the live
        # config field, and writing proven_at into it would make the metadata
        # look like an overload entry to anything that reads the config after a
        # save (discover regenerates tomls, so this round-trips repeatedly).
        varargs_out = Dict{String,Any}(config.wrap.varargs_overloads)
        if !isempty(config.wrap.varargs_proven_at)
            varargs_out["proven_at"] = config.wrap.varargs_proven_at
        end
        wrap_dict["varargs"] = varargs_out
    end
    if !isempty(config.wrap.macros)
        wrap_dict["macros"] = config.wrap.macros
    end
    if !isempty(config.wrap.shim_headers)
        wrap_dict["shim_headers"] = config.wrap.shim_headers
    end
    if !isempty(config.wrap.shim_defines)
        wrap_dict["shim_defines"] = config.wrap.shim_defines
    end
    if !isempty(config.wrap.exclude_symbols)
        wrap_dict["exclude_symbols"] = config.wrap.exclude_symbols
    end
    if !isempty(config.wrap.blocking)
        wrap_dict["blocking"] = config.wrap.blocking
    end
    if !isempty(config.wrap.lengths)
        wrap_dict["lengths"] = config.wrap.lengths
    end
    if config.wrap.surface_types_only
        wrap_dict["surface_types_only"] = config.wrap.surface_types_only
    end
    if !isempty(config.wrap.surface_types_extra)
        wrap_dict["surface_types_extra"] = config.wrap.surface_types_extra
    end
    if !isempty(config.wrap.headers)
        wrap_dict["headers"] = config.wrap.headers
    end
    if !isempty(config.wrap.cstring_owned)
        wrap_dict["cstring_owned"] = config.wrap.cstring_owned
    end
    if !isempty(config.wrap.rename)
        wrap_dict["rename"] = config.wrap.rename
    end
    if !isempty(config.wrap.rename_types)
        wrap_dict["rename_types"] = config.wrap.rename_types
    end
    if config.wrap.tier1.enable
        tier1_dict = Dict{String,Any}("enable" => true)
        isempty(config.wrap.tier1.exclude) || (tier1_dict["exclude"] = config.wrap.tier1.exclude)
        config.wrap.tier1.max_slice_kb == 64 || (tier1_dict["max_slice_kb"] = config.wrap.tier1.max_slice_kb)
        config.wrap.tier1.allow_setjmp && (tier1_dict["allow_setjmp"] = true)
        wrap_dict["tier1"] = tier1_dict
    end
    data["wrap"] = wrap_dict

    # [llvm]
    llvm_dict = Dict(
        "toolchain" => string(config.llvm.toolchain)
    )
    if !isempty(config.llvm.version)
        llvm_dict["version"] = config.llvm.version
    end
    data["llvm"] = llvm_dict

    # [workflow]
    data["workflow"] = Dict(
        "stages" => [string(s) for s in config.workflow.stages]
    )

    # [cache]
    data["cache"] = Dict(
        "enabled" => config.cache.enabled,
        "directory" => config.cache.directory
    )

    # [dependencies]
    if !isempty(config.dependencies.items)
        deps_dict = Dict{String,Any}()
        for (name, item) in config.dependencies.items
            item_dict = Dict{String,Any}("type" => item.type)
            if !isempty(item.url) item_dict["url"] = item.url end
            if !isempty(item.tag) item_dict["tag"] = item.tag end
            # Must round-trip: discover(force=true) rewrites this file, and dropping
            # the pin here would silently downgrade a pinned recipe to trust-the-tag.
            if !isempty(item.commit) item_dict["commit"] = item.commit end
            if !isempty(item.path) item_dict["path"] = item.path end
            if !isempty(item.pkg_config) item_dict["pkg_config"] = item.pkg_config end
            if !isempty(item.exclude) item_dict["exclude"] = item.exclude end
            if !isempty(item.submodules) item_dict["submodules"] = item.submodules end
            deps_dict[name] = item_dict
        end
        data["dependencies"] = deps_dict
    end

    # [types]
    types_dict = Dict(
        "strictness" => string(config.types.strictness),
        "allow_unknown_structs" => config.types.allow_unknown_structs,
        "allow_unknown_enums" => config.types.allow_unknown_enums,
        "allow_function_pointers" => config.types.allow_function_pointers
    )
    if !isempty(config.types.custom_mappings)
        types_dict["custom"] = config.types.custom_mappings
    end
    if !isempty(config.types.templates)
        types_dict["templates"] = config.types.templates
    end
    if !isempty(config.types.template_headers)
        types_dict["template_headers"] = config.types.template_headers
    end
    if !isempty(config.types.records)
        types_dict["records"] = config.types.records
    end
    if !isempty(config.types.instantiate)
        types_dict["instantiate"] = config.types.instantiate
    end
    data["types"] = types_dict

    # [ingest] — only emitted in ingest mode
    if config.ingest !== nothing
        ingest_dict = Dict{String,Any}("library" => config.ingest.library)
        if !isempty(config.ingest.headers)
            ingest_dict["headers"] = config.ingest.headers
        end
        if !isempty(config.ingest.extra_link_libs)
            ingest_dict["extra_link_libs"] = config.ingest.extra_link_libs
        end
        data["ingest"] = ingest_dict
    end

    # [graph] — only emitted in graph mode. `cmake_dir` and `out_dir` are
    # derived from [paths], so they are not written.
    if config.graph !== nothing
        # With a dependency, `source` is already relative, to the checkout.
        graph_dict = Dict{String,Any}("source" => isempty(config.graph.dependency) ?
                                                      _portable_path(config.graph.source, root) :
                                                      config.graph.source,
                                      "build_type" => config.graph.build_type)
        isempty(config.graph.dependency) || (graph_dict["dependency"] = config.graph.dependency)
        isempty(config.graph.targets) || (graph_dict["targets"] = config.graph.targets)
        isempty(config.graph.options) || (graph_dict["options"] = config.graph.options)
        isempty(config.graph.project_targets) || (graph_dict["project_targets"] = config.graph.project_targets)
        if !isempty(config.graph.types)
            graph_dict["types"] = Dict{String,Any}(
                target => Dict{String,Any}(k => v for (k, v) in zip(GRAPH_TYPES_KEYS,
                                               (t.templates, t.template_headers, t.records, t.instantiate))
                                           if !isempty(v))
                for (target, t) in config.graph.types)
        end
        data["graph"] = graph_dict
    end

    # [rust] — only emitted for a Rust project. `target_dir` is derived from
    # [paths], so it is not written.
    if config.rust !== nothing
        # With a dependency, `manifest` is already relative, to the checkout.
        rust_dict = Dict{String,Any}("manifest" => isempty(config.rust.dependency) ?
                                                       _portable_path(config.rust.manifest, root) :
                                                       config.rust.manifest,
                                     "opt_level" => config.rust.opt_level)
        isempty(config.rust.dependency) || (rust_dict["dependency"] = config.rust.dependency)
        isempty(config.rust.package) || (rust_dict["package"] = config.rust.package)
        isempty(config.rust.features) || (rust_dict["features"] = config.rust.features)
        config.rust.default_features || (rust_dict["default_features"] = false)
        isempty(config.rust.instantiate) || (rust_dict["instantiate"] = config.rust.instantiate)
        data["rust"] = rust_dict
    end

    # Write to file
    open(config.config_file, "w") do io
        TOML.print(io, data)
    end
end

# =============================================================================
# CONFIGURATION HELPERS (Overrides and Merging)
# =============================================================================

"""
Merge compile flags into config (creates new config).
Used for runtime overrides like: compile(sources, flags=["-O3"])
"""
function merge_compile_flags(config::RepliBuildConfig, additional_flags::Vector{String})::RepliBuildConfig
    new_flags = vcat(config.compile.flags, additional_flags)

    new_compile = CompileConfig(
        config.compile.source_files,
        config.compile.include_dirs,
        new_flags,  # Updated
        config.compile.defines,
        config.compile.parallel,
        config.compile.aot_thunks,
        config.compile.visibility,
        config.compile.header_sources,
        config.compile.auto_include_dirs
    )

    return RepliBuildConfig(
        config.project, config.paths, config.discovery,
        new_compile,  # Updated
        config.link, config.binary, config.wrap,
        config.llvm, config.workflow, config.cache, config.dependencies, config.types,
        config.ingest, config.graph, config.rust, config.config_file, config.loaded_at
    )
end

"""
Update source files in config (creates new config).
Used after discovery finds C++ sources.
"""
function with_source_files(config::RepliBuildConfig, source_files::Vector{String})::RepliBuildConfig
    new_compile = CompileConfig(
        source_files,  # Updated
        config.compile.include_dirs,
        config.compile.flags,
        config.compile.defines,
        config.compile.parallel,
        config.compile.aot_thunks,
        config.compile.visibility,
        config.compile.header_sources,
        config.compile.auto_include_dirs
    )

    return RepliBuildConfig(
        config.project, config.paths, config.discovery,
        new_compile,  # Updated
        config.link, config.binary, config.wrap,
        config.llvm, config.workflow, config.cache, config.dependencies, config.types,
        config.ingest, config.graph, config.rust, config.config_file, config.loaded_at
    )
end

"""
Same config with `[compile] aot_thunks` flipped.

Used when a build asked for AOT thunks and the companion library is absent
(the AOT pass failed and removed the previous one). The wrapper then emits
JIT dispatch instead of binding the missing — or, previously, the stale —
thunk library.
"""
function with_aot_thunks(config::RepliBuildConfig, enabled::Bool)::RepliBuildConfig
    new_compile = CompileConfig(
        config.compile.source_files,
        config.compile.include_dirs,
        config.compile.flags,
        config.compile.defines,
        config.compile.parallel,
        enabled,
        config.compile.visibility,
        config.compile.header_sources,
        config.compile.auto_include_dirs
    )
    return RepliBuildConfig(
        config.project, config.paths, config.discovery,
        new_compile,
        config.link, config.binary, config.wrap,
        config.llvm, config.workflow, config.cache, config.dependencies, config.types,
        config.ingest, config.graph, config.rust, config.config_file, config.loaded_at
    )
end

"""Update the output directory in config (creates new config): where a rebuild writes its set (`OutputSets`)."""
function with_output_path(config::RepliBuildConfig, output::String)::RepliBuildConfig
    p = config.paths
    return RepliBuildConfig(
        config.project, PathsConfig(p.source, p.include, output, p.build, p.cache), config.discovery,
        config.compile, config.link, config.binary, config.wrap,
        config.llvm, config.workflow, config.cache, config.dependencies, config.types,
        config.ingest, config.graph, config.rust, config.config_file, config.loaded_at
    )
end

"""Update include directories in config (creates new config)."""
function with_include_dirs(config::RepliBuildConfig, include_dirs::Vector{String})::RepliBuildConfig
    new_compile = CompileConfig(
        config.compile.source_files,
        include_dirs,  # Updated
        config.compile.flags,
        config.compile.defines,
        config.compile.parallel,
        config.compile.aot_thunks,
        config.compile.visibility,
        config.compile.header_sources,
        config.compile.auto_include_dirs
    )

    return RepliBuildConfig(
        config.project, config.paths, config.discovery,
        new_compile,  # Updated
        config.link, config.binary, config.wrap,
        config.llvm, config.workflow, config.cache, config.dependencies, config.types,
        config.ingest, config.graph, config.rust, config.config_file, config.loaded_at
    )
end

"""
Same config with `dirs` marked as include directories nobody named
(`auto_include_dirs`), for asking which of them give way to the system's.
"""
function with_auto_include_dirs(config::RepliBuildConfig, dirs::Vector{String})::RepliBuildConfig
    c = config.compile
    return _with_compile(config, CompileConfig(c.source_files, c.include_dirs, c.flags, c.defines, c.parallel,
                                               c.aot_thunks, c.visibility, c.header_sources, dirs))
end

"""Same config with `[compile] include_dirs` and `flags` replaced (creates new config)."""
function with_include_path(config::RepliBuildConfig, include_dirs::Vector{String}, flags::Vector{String})::RepliBuildConfig
    c = config.compile
    return _with_compile(config, CompileConfig(c.source_files, include_dirs, flags, c.defines, c.parallel,
                                               c.aot_thunks, c.visibility, c.header_sources, c.auto_include_dirs))
end

_with_compile(config::RepliBuildConfig, compile::CompileConfig) = RepliBuildConfig(
    config.project, config.paths, config.discovery, compile, config.link, config.binary, config.wrap,
    config.llvm, config.workflow, config.cache, config.dependencies, config.types,
    config.ingest, config.graph, config.rust, config.config_file, config.loaded_at)

"""
Update both source files and include dirs (creates new config).
Used after discovery completes.
"""
function with_discovery_results(config::RepliBuildConfig;
                                 source_files::Vector{String}=String[],
                                 include_dirs::Vector{String}=String[])::RepliBuildConfig
    new_compile = CompileConfig(
        isempty(source_files) ? config.compile.source_files : source_files,
        isempty(include_dirs) ? config.compile.include_dirs : include_dirs,
        config.compile.flags,
        config.compile.defines,
        config.compile.parallel,
        config.compile.aot_thunks,
        config.compile.visibility,
        config.compile.header_sources,
        config.compile.auto_include_dirs
    )

    return RepliBuildConfig(
        config.project, config.paths, config.discovery,
        new_compile,  # Updated
        config.link, config.binary, config.wrap,
        config.llvm, config.workflow, config.cache, config.dependencies, config.types,
        config.ingest, config.graph, config.rust, config.config_file, config.loaded_at
    )
end

# =============================================================================
# ACCESSOR HELPERS
# =============================================================================

"""Get full output path (project_root + paths.output)"""
get_output_path(c::RepliBuildConfig) = joinpath(c.project.root, c.paths.output)

"""Get full build path (project_root + paths.build)"""
get_build_path(c::RepliBuildConfig) = joinpath(c.project.root, c.paths.build)

"""Get full cache path (project_root + cache.directory)"""
get_cache_path(c::RepliBuildConfig) = joinpath(c.project.root, c.cache.directory)

"""Get library output name (uses config or auto-generates)"""
function get_library_name(c::RepliBuildConfig)::String
    if !isempty(c.binary.output_name)
        return c.binary.output_name
    end

    # Auto-generate: lib<project_name>.<dlext> (`.so` / `.dylib` / `.dll`).
    # LoadLibrary does not care about the extension, but every verify script
    # and Hub consumer that looks for the built library does.
    suffix = c.binary.type == :static ? ".a" : "." * Libdl.dlext
    return "lib" * c.project.name * suffix
end

"""Get wrapper module name (uses config or auto-generates)"""
function get_module_name(c::RepliBuildConfig)::String
    return module_name_for(c.project.name, c.wrap.module_name)
end

"""
    module_name_for(project_name, module_name="") -> String

The wrapper's module name, which is also the wrapper file's stem under
`[paths] output`: `[wrap] module_name` when set, else CamelCase of
`[project] name`. One derivation for `get_module_name`, for
`wrapper_module_name`, and for anything that must find the file wrap writes.
"""
function module_name_for(project_name::AbstractString, module_name::AbstractString="")::String
    if !isempty(module_name)
        return String(module_name)
    end

    # Auto-generate: CamelCase from project name
    name = replace(String(project_name), r"[^a-zA-Z0-9]" => "_")
    parts = split(name, "_")
    modname = join([uppercasefirst(p) for p in parts if !isempty(p)], "")
    # A module name must be an identifier. A project directory starting with a
    # digit gave `module 3cCallF21`, which parses as a module named `3` and does
    # not load (abi_fuzz M1). A name with no letters or digits gave none at all.
    isempty(modname) && return "Wrapper"
    isdigit(first(modname)) && return "_" * modname
    return modname
end

"""
    wrapper_module_name(toml_path) -> String

The module name a `replibuild.toml` leads to, read from the file alone (no
`load_config`, so a scaffold or a package can call it at load time). A
scaffolded package's `src/<Name>.jl` includes `julia/<this>.jl`: the package's
own name need not spell it, because a registry TOML names the library (`lua`
gives `Lua`, in a package called `LuaWrapper`).
"""
function wrapper_module_name(toml_path::AbstractString)::String
    data = TOML.parsefile(String(toml_path))
    project = get(data, "project", Dict{String,Any}())
    wrap = get(data, "wrap", Dict{String,Any}())
    pname = project isa Dict ? string(get(project, "name", "")) : ""
    mname = wrap isa Dict ? string(get(wrap, "module_name", "")) : ""
    return module_name_for(pname, mname)
end

"""Check if a stage is in the workflow"""
is_stage_enabled(c::RepliBuildConfig, stage::Symbol) = stage in c.workflow.stages

"""Get all C++ source files (from config)"""
get_source_files(c::RepliBuildConfig) = c.compile.source_files

"""Get all include directories (from config)"""
get_include_dirs(c::RepliBuildConfig) = c.compile.include_dirs

"""Get the include directories a dependency added that the recipe did not name"""
get_auto_include_dirs(c::RepliBuildConfig) = c.compile.auto_include_dirs

"""
    include_args(dirs, late, flags = String[]) -> Vector{String}

The compiler arguments that search `dirs`, in order, for headers. With no
`late` folder that is one `-I` each.

A `late` folder (one of `dirs`) is searched as before for `#include "x.h"` and
only after the system's folders for `#include <x.h>` (`-idirafter`). `-iquote`
folders come before every `-I` one, so to keep the order of a quoted include
all of `dirs` are stated that way, behind the `-I` folders `flags` carries,
which precede these arguments on the command line.
"""
function include_args(dirs::AbstractVector, late::AbstractVector, flags::AbstractVector = String[])
    isempty(late) && return String["-I$d" for d in dirs]
    args = String[]
    for (i, f) in enumerate(flags)
        startswith(f, "-I") || continue
        d = f == "-I" ? get(flags, i + 1, "") : f[3:end]
        isempty(d) || push!(args, "-iquote", d)
    end
    for d in dirs
        push!(args, "-iquote", d)
    end
    append!(args, "-I$d" for d in dirs if !(d in late))
    for d in dirs
        d in late && push!(args, "-idirafter", d)
    end
    return args
end

"""
The flags every translation unit is compiled with — `[compile] flags` plus whatever
the typed keys above them resolve to.

`visibility = "hidden"` is folded in HERE rather than at the compile call, because
this is the list `compute_compile_fingerprint` hashes: fold it in later and flipping
the key leaves the per-file IR cache valid, so the next build serves IR compiled under
the other visibility and the wrapper's API silently belongs to the previous setting.

Idempotent against the legacy spelling — a package carrying `-fvisibility=hidden` in
`flags` directly (argon2, box2d3 and zstd all predate the key) gets one flag, not two.

The DWARF version is folded in here for the same reason (`dwarf_version_flags`).
`windows` is the host, passed in so a test drives both answers.
"""
function get_compile_flags(c::RepliBuildConfig; windows::Bool = Sys.iswindows())
    flags = c.compile.flags
    if c.compile.visibility === :hidden && !any(f -> startswith(f, "-fvisibility="), flags)
        flags = vcat(flags, "-fvisibility=hidden")
    end
    return dwarf_version_flags(flags; windows)
end

"""
    dwarf_version_flags(flags; windows) -> Vector{String}

`flags`, with `-gdwarf-5` after them on Windows unless they name a DWARF version
themselves (`-gdwarf-4`, `-gdwarf`).

The metadata is read from DWARF, and what it reads assumes version 5, clang's
default on Linux. Its default for a mingw target is 4, which has no
`DW_AT_deleted` and no `DW_AT_defaulted`: a deleted copy constructor looked
callable, a class that can be neither copied nor moved was passed by value, and
a deleted constructor was planned into the forced unit (2026-11-28, the first
full run on Windows since those facts were read). Other hosts are left as they
are: the flag would change every compile fingerprint there and nothing else.
"""
function dwarf_version_flags(flags::AbstractVector{<:AbstractString}; windows::Bool = Sys.iswindows())
    windows || return flags
    any(f -> occursin(r"^-gdwarf(-\d+)?$", f), flags) && return flags
    return vcat(flags, "-gdwarf-5")
end

"""Should run parallel compilation?"""
is_parallel_enabled(c::RepliBuildConfig) = c.compile.parallel

"""Should use cache?"""
is_cache_enabled(c::RepliBuildConfig) = c.cache.enabled

# =============================================================================
# VALIDATION
# =============================================================================

"""
Validate configuration and return list of errors (empty if valid).
"""
function validate_config(config::RepliBuildConfig)::Vector{String}
    errors = String[]

    # Required fields
    if isempty(config.project.name)
        push!(errors, "project.name cannot be empty")
    end

    if !isdir(config.project.root)
        push!(errors, "project.root must exist: $(config.project.root)")
    end

    # Validate binary type
    if !(config.binary.type in [:shared, :static, :executable])
        push!(errors, "binary.type must be :shared, :static, or :executable")
    end

    # Validate wrap style
    if !(config.wrap.style in [:clang, :basic, :none])
        push!(errors, "wrap.style must be :clang, :basic, or :none")
    end

    # Validate llvm toolchain
    if !(config.llvm.toolchain in [:auto, :system, :jll])
        push!(errors, "llvm.toolchain must be :auto, :system, or :jll")
    end

    # Validate workflow stages
    valid_stages = [:discover, :compile, :link, :binary, :wrap]
    for stage in config.workflow.stages
        if !(stage in valid_stages)
            push!(errors, "Unknown workflow stage: $stage")
        end
    end

    # Cross-field: source files exist on disk (if explicitly listed)
    for sf in config.compile.source_files
        resolved = isabspath(sf) ? sf : joinpath(config.project.root, sf)
        if !isfile(resolved)
            push!(errors, "compile.source_files: file not found: $sf")
        end
    end

    # Cross-field: optimization level is valid
    if !(config.link.optimization_level in ["0", "1", "2", "3", "s", "z"])
        push!(errors, "link.optimization_level must be 0, 1, 2, 3, s, or z (got: $(config.link.optimization_level))")
    end

    # Cross-field: types strictness is valid
    if !(config.types.strictness in [:strict, :warn, :permissive])
        push!(errors, "types.strictness must be :strict, :warn, or :permissive")
    end

    return errors
end

"""
Validate config and throw error if invalid.
"""
function validate_config!(config::RepliBuildConfig)
    errors = validate_config(config)
    if !isempty(errors)
        error("Configuration validation failed:\n" * join(errors, "\n"))
    end
end

# =============================================================================
# UTILITIES
# =============================================================================

"""Print configuration summary"""
function print_config(config::RepliBuildConfig)
    println("="^70)
    println("RepliBuild Configuration")
    println("="^70)
    println()
    println(" Project:    $(config.project.name)")
    println(" UUID:       $(config.project.uuid)")
    println(" Root:       $(config.project.root)")
    println(" Config:     $(config.config_file)")
    println(" Loaded:     $(config.loaded_at)")
    println()
    println(" Workflow:   $(join([string(s) for s in config.workflow.stages], " → "))")
    println("  Binary:     $(config.binary.type)")
    println(" Wrapper:    $(config.wrap.style)")
    println(" LLVM:       $(config.llvm.toolchain)")
    println(" Parallel:   $(config.compile.parallel)")
    println(" Cache:      $(config.cache.enabled)")
    println()
    println(" Paths:")
    println("   Source:     $(config.paths.source)")
    println("   Include:    $(config.paths.include)")
    println("   Output:     $(config.paths.output)")
    println("   Build:      $(config.paths.build)")
    println("   Cache:      $(config.paths.cache)")
    println("="^70)
end

# =============================================================================
# EXPORTS
# =============================================================================

export RepliBuildConfig,
       ProjectConfig, PathsConfig, DiscoveryConfig, CompileConfig,
       LinkConfig, BinaryConfig, WrapConfig, LLVMConfig,
       WorkflowConfig, CacheConfig, DependenciesConfig, DependencyItem, TypesConfig,
       IngestConfig, GraphConfig, RustConfig,
       load_config, save_config, create_default_config,
       merge_compile_flags, with_source_files, with_include_dirs, with_discovery_results,
       get_output_path, get_build_path, get_cache_path,
       get_library_name, get_module_name,
       is_stage_enabled, get_source_files, get_include_dirs, get_auto_include_dirs, get_compile_flags,
       is_parallel_enabled, is_cache_enabled,
       validate_config, validate_config!,
       print_config

end # module ConfigurationManager
