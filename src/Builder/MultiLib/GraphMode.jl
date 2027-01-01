# Builder/MultiLib/GraphMode.jl — graph mode end to end: a replibuild.toml with a
# [graph] section names a CMake project of several libraries, and `build`,
# `wrap`, the registry, `clean` and `info` act on all of them.
#
# The pieces already exist as functions: `CMakeGraph` reads the build graph
# CMake resolved at configure time, `GraphGenerators` runs the build-time steps
# that write its generated sources, and `GraphBuild` compiles and links every
# library with RepliBuild's toolchain. This module chains them and adds, for
# every library, the steps `Compiler.compile_project` runs for one: the
# `nounwind` and `byval` facts off the linked IR, `compilation_metadata.json`
# beside the library, and `verify_wrap_surface`. Each library goes through all
# of it under one config, `GraphBuild._library_config`, the config it was linked
# with.
#
# Layout (`[paths]` relative to the project root):
#
#   <build>/cmake/                  the CMake build tree (configure only)
#   <output>/<target>/lib/          one library, its metadata and its wrapper
#   <output>/<target>/{ir,build}/   its IR and link intermediates
#   <output>/<Graph>.jl             the graph module, including every wrapper
#   <output>/graph.toml             the graph manifest: libraries, load order
#
# `wrap` writes one wrapper per library, of the shape a single library gets
# (its own LIBRARY_PATH, LIBRARY_SHA, __init__, guards), in topological order,
# then the graph module `module <Graph>` that includes them in that order. Each
# __init__ opens its own library, so a library's dependencies are open before
# it is, which is the load order PE needs (Windows binds an import to a DLL
# already loaded under that name). A type an earlier library of the graph
# emitted is imported by the later wrappers (a `const` naming the owner's), never
# emitted again, so one C++ type is one Julia type across the graph
# (Wrapper/TypeImports.jl; docs/updates/CROSS_LIBRARY_TYPES.md).
#
# Each library then gets the units a single library's build compiles after its
# first link (`Compiler.run_generated_units!`): the forced unit (inline
# constructors and member functions, calls with default arguments left out),
# the ownership unit and the thread-local accessors, each compiled under the
# library's unit group (`GraphBuild.unit_group`) and linked in with a relink.
# Libraries go in load order, so a library's dependencies have theirs first,
# and what a library it links already defines is left to that library.
#
# The units a single library's `[types]` section is compiled into before its
# first link are made here from each library's `[graph.types.<target>]` table
# (`GraphBuild.type_units`), and are part of that library's first link.
#
# Caching: GraphBuild skips the compile of an unchanged translation unit and
# the link of a library whose link key is unchanged (`GraphBuild._link_key`),
# and this module skips the units and the metadata of a library whose metadata
# key (`metadata_key`) is the one its link key gives. A library whose last
# build did not get that far (or was made before graph mode compiled units) is
# linked again from its own units first, since its library may be the first
# link or a relink. Every build still configures, runs the generator steps and
# checks every unit and link key.

module GraphMode

using TOML
import SHA

import ..ConfigurationManager
import ..ConfigurationManager: RepliBuildConfig, GraphConfig, module_name_for, get_module_name,
                               get_build_path, get_output_path, get_cache_path
import ..BuildGraph
import ..CMakeGraph
import ..GraphGenerators
import ..GraphRunTree
import ..GraphBuild
import ..GraphBuild: GraphPlan, LibraryPlan
import ..Compiler
import ..DependencyResolver
import .._read_json

export build_graph_project, wrap_graph_project, library_module_names, graph_module_text,
       source_dir, source_identity, input_files, vendored_paths, vendored_complete, describe

"The graph manifest's file name, in the graph's output directory."
const MANIFEST = "graph.toml"

# ============================================================================
# MODULE NAMES
# ============================================================================

"""
Module names every generated wrapper refers to by name (`Libdl.dlopen`,
`RepliBuild.SHA`). Inside a module of that name, the name means the module
itself, so these are unusable on top of everything bound in `Base` and `Core`.
"""
const WRAPPER_QUALIFIERS = ("Libdl", "RepliBuild")

"""
    unusable_module_name(name) -> Bool

Whether a module named `name` cannot be a library's module in a graph module:
it does not parse as that one identifier (a keyword, a digit first), or it is
bound in `Base` or `Core`, or it is one of `WRAPPER_QUALIFIERS`.

A bound name is unusable twice over. Inside the library's own module the name
is the module, so a wrapper's `Base.error(…)` (every generated diagnostic is
written that way) or `Core.…` would look in the library. And in the graph
module a submodule named `Core` is unreachable: `Graph.Core` is Julia's `Core`.

`Base` and `Core` are asked on the running Julia, so a name only a newer
release binds is renamed on that release alone.
"""
function unusable_module_name(name::AbstractString)::Bool
    Meta.parse(String(name); raise = false) === Symbol(name) || return true
    s = Symbol(name)
    return isdefined(Base, s) || isdefined(Core, s) || name in WRAPPER_QUALIFIERS
end

"""
    library_module_names(target_names, graph_module) -> Vector{String}

The module name of each library of a graph, in the order given (topological
order, so the answer is a function of the graph). One rule, applied in order:

1. `ConfigurationManager.module_name_for(target_name)`, the derivation a single
   library's module name has (CamelCase; a leading digit gets `_`).
2. An unusable name (`unusable_module_name`: bound in `Base` or `Core`, among
   `WRAPPER_QUALIFIERS`) gets an `R` in front: `Core` → `RCore`.
3. A name equal, ignoring case, to the graph module's or to an earlier
   library's gets `_2`, `_3`, … until it is neither. Case is ignored on every
   host, so the names do not depend on which file system wrapped the graph. A
   submodule named like its graph module would be unreachable: in `module X`,
   `X` is `X` itself.

`bound`, when given, is per target the names its wrapper may bind at top
level (`Wrapper._graph_type_names` of its metadata). A name in it is unusable
for that library too, under 2 and 3: the module gives way, the type keeps its
name. Abseil's `log_entry` declares `absl::LogEntry` and is `RLogEntry`; its
`log_severity` defines the enum `LogSeverity` and is `RLogSeverity`. In
`module X` a type `X` cannot be bound, and a single library's answer, moving
the type (`c_X`) or asking for `[wrap] module_name`, is no answer in a graph:
the type is what a caller names, one Julia type across the graph, and no key
names a graph library's module.
"""
function library_module_names(target_names::AbstractVector{<:AbstractString},
                              graph_module::AbstractString;
                              bound::Union{Nothing,AbstractVector} = nothing)::Vector{String}
    taken = Set{String}([lowercase(graph_module)])
    out = String[]
    for (i, t) in enumerate(target_names)
        binds = bound === nothing ? Set{String}() : bound[i]
        unusable(n) = unusable_module_name(n) || n in binds
        base = module_name_for(t)
        unusable(base) && (base = "R" * base)
        name = base
        k = 1
        while lowercase(name) in taken || unusable(name)
            k += 1
            name = string(base, "_", k)
        end
        push!(taken, lowercase(name))
        push!(out, name)
    end
    return out
end

"""
    graph_module_name(config) -> String

The graph module's name: `ConfigurationManager.get_module_name`, the one
derivation every reader of the wrapper file uses (`[wrap] module_name`, else
CamelCase of `[project] name`). It is not renamed, since the registry and a
scaffolded package find the file by that name: an unusable one is an error
that says to set `[wrap] module_name`.
"""
function graph_module_name(config::RepliBuildConfig)::String
    name = get_module_name(config)
    unusable_module_name(name) &&
        error("graph mode: the graph module would be named $name, which Julia binds already " *
              "(or which is not an identifier). Set [wrap] module_name in $(config.config_file).")
    return name
end

"""
    module_names(plan, graph_module; bound = false) -> Dict{String,String}

The `GraphBuild` id => module name table for `plan`'s libraries. With `bound`
the names are final: each library's module also avoids the type names its
wrapper may bind, read off its metadata (`bound_type_names`), so they exist
only once every library is extracted. `build` uses the names without it while
it links and extracts (nothing it writes there carries a module name) and
writes `graph.toml` with the final ones; `wrap` uses the final ones.
"""
function module_names(plan::GraphPlan, graph_module::AbstractString; bound::Bool = false)::Dict{String,String}
    names = library_module_names([lib.name for lib in plan.libraries], graph_module;
                                 bound = bound ? bound_type_names(plan) : nothing)
    return Dict(lib.id => n for (lib, n) in zip(plan.libraries, names))
end

"""
    bound_type_names(plan) -> Vector{Set{String}}

Per library of `plan`, in order, the type names its wrapper may bind
(`Wrapper._graph_type_names` of its metadata); empty for a library with no
metadata yet.
"""
function bound_type_names(plan::GraphPlan)::Vector{Set{String}}
    # Wrapper loads after Builder; reached when a build finishes or a wrap runs.
    W = getfield(parentmodule(@__MODULE__), :Wrapper)
    return Set{String}[isfile(_metadata_path(lib)) ?
                       W._graph_type_names(_read_json(_metadata_path(lib)), lib.bucket) : Set{String}()
                       for lib in plan.libraries]
end

# ============================================================================
# PLAN AND CONFIG
# ============================================================================

"`[graph] targets` as `GraphBuild`'s `only`: `nothing` (every library) when empty."
_only(gc::GraphConfig) = isempty(gc.targets) ? nothing : gc.targets

# ============================================================================
# SOURCE
# ============================================================================

"""
    source_dir(config) -> String

The CMake project directory, absolute and `/`-separated: `[graph] source`
itself, or, with `[graph] dependency`, `source` inside that dependency's
checkout (`DependencyResolver.checkout_root`, which answers whether or not
the checkout has been fetched). The one place the graph's source is read from
the config: `configure`, `input_files`, the manifest and `clean` all ask it.
"""
function source_dir(config::RepliBuildConfig)::String
    gc = config.graph
    isempty(gc.dependency) && return gc.source
    root = DependencyResolver.checkout_root(config, gc.dependency)
    return ConfigurationManager._graph_path(gc.source == "." ? root : joinpath(root, gc.source))
end

"""
    source_identity(config) -> String

What names the graph's source apart from its files: `""` for a directory of
the project, and for a `[graph] dependency` the entry's name, type, pin and
location (`url`, `tag`, `commit`, `sha256`, `subdir`, `path`) with `[graph]
source`, one line, `\\n`-separated fields. The registry's `hash_config` feeds
it before the checkout's files, so a moved pin is a different build even
before the checkout follows it.
"""
function source_identity(config::RepliBuildConfig)::String
    gc = config.graph
    isempty(gc.dependency) && return ""
    dep = config.dependencies.items[gc.dependency]
    return join(["replibuild-graph-dependency", gc.dependency, dep.type, dep.url, dep.tag,
                 dep.commit, dep.sha256, dep.subdir, dep.path, gc.source], "\n")
end

"`[graph] source = …`, or `[graph] dependency = …` with the entry it names, for messages."
function _source_label(config::RepliBuildConfig)::String
    gc = config.graph
    isempty(gc.dependency) && return "[graph] source = $(repr(gc.source))"
    dep = config.dependencies.items[gc.dependency]
    where = dep.type == "local" ? "path = $(repr(dep.path))" : "url = $(repr(dep.url))"
    pin = dep.type == "archive" ? (isempty(dep.sha256) ? "" : ", sha256 = $(repr(dep.sha256))") :
          dep.type == "git" ? (isempty(dep.commit) ? ", no commit pin" : ", commit = $(repr(dep.commit))") : ""
    inside = gc.source == "." ? "" : ", [graph] source = $(repr(gc.source)) inside it"
    return "[graph] dependency = $(repr(gc.dependency)) ([dependencies.$(gc.dependency)]: " *
           "type = $(repr(dep.type)), $where$pin$inside)"
end

"""
    check_source(config) -> String

The CMake project directory (`source_dir`), after checking it holds a
`CMakeLists.txt`. Otherwise an error naming the key and, for a dependency,
the entry, its pin, and whether the checkout is missing (not resolved: the
resolver's warning above says why) or merely not a CMake project.
"""
function check_source(config::RepliBuildConfig)::String
    src = source_dir(config)
    isfile(src * "/CMakeLists.txt") && return src
    gc = config.graph
    if isempty(gc.dependency)
        error("$(_source_label(config)) has no CMakeLists.txt: graph mode builds a CMake project.")
    elseif !isdir(DependencyResolver.checkout_root(config, gc.dependency))
        error("$(_source_label(config)) has no checkout at $src: the dependency was not resolved. " *
              "A warning above names why (a failed clone or fetch, a path that does not exist).")
    else
        error("$(_source_label(config)) has no CMakeLists.txt at $src: graph mode builds a CMake " *
              "project. If the project is in a subdirectory of the checkout, set [graph] source to it.")
    end
end

"""
    check_targets(config, g)

Every `[graph] targets` entry names a target of `g` (by name or File API id);
an error that names the key and lists the library targets otherwise.
"""
function check_targets(config::RepliBuildConfig, g::BuildGraph.TargetGraph)
    unknown = [x for x in config.graph.targets if GraphBuild.find_target(g.targets, x) === nothing]
    isempty(unknown) && return nothing
    libs = sort!([t.name for t in g.targets if t.kind in (:shared, :module, :static)])
    error("[graph] targets in $(config.config_file) names $(join(repr.(unknown), ", ")), " *
          "not a target of $(source_dir(config)). Its library targets: $(join(libs, ", ")).")
end

"The plan for `g` under the project's `[graph]` section."
graph_plan(config::RepliBuildConfig, g::BuildGraph.TargetGraph)::GraphPlan =
    GraphBuild.plan_graph(g, config.graph.out_dir; only = _only(config.graph), types = config.graph.types)

"""
    library_config(config, lib, names) -> RepliBuildConfig

The one config `lib` is linked, extracted and wrapped under:
`GraphBuild._library_config` with the project's `[link] optimization_level` and
`fallback`, the library's module name, and the project's `[graph]` section.
"""
function library_config(config::RepliBuildConfig, lib::LibraryPlan,
                        names::AbstractDict)::RepliBuildConfig
    return GraphBuild._library_config(lib; optimization_level = config.link.optimization_level,
                                      fallback = config.link.fallback,
                                      module_name = names[lib.id], graph = config.graph)
end

"""
    configure(config) -> BuildGraph.TargetGraph

Configure the graph's source (`check_source`: `[graph] source`, or the
checkout of `[graph] dependency`, which `RepliBuild.build` resolved before
this) into `[graph]`'s cmake directory with a File API query
(`CMakeGraph.cmake_graph`, the Ninja generator), and read the graph.
"""
function configure(config::RepliBuildConfig)::BuildGraph.TargetGraph
    gc = config.graph
    src = check_source(config)
    mkpath(gc.cmake_dir)
    return CMakeGraph.cmake_graph(src; build_dir = gc.cmake_dir, options = gc.options,
                                  build_type = gc.build_type)
end

"""
    generator_graph(g, only) -> BuildGraph.TargetGraph

`g` as the selected build asks the generators for it: a target outside the
build's scope (`GraphBuild.scope_ids`) keeps its artifacts, by which the
generator step planner names whose link a step would need, and lists no
generated source. Generating only what the selected libraries read keeps an
unselected target's steps (a dictionary whose tool RepliBuild refuses, say)
out of the build.
"""
function generator_graph(g::BuildGraph.TargetGraph, only)::BuildGraph.TargetGraph
    keep = Set(GraphBuild.scope_ids(g; only))
    targets = map(g.targets) do t
        t.id in keep && return t
        BuildGraph.GraphTarget(t.id, t.name, t.kind, [s for s in t.sources if !s.generated],
                               t.compile_groups, t.dependencies, t.link_libraries, t.artifacts)
    end
    return BuildGraph.TargetGraph(g.source_dir, g.build_dir, targets)
end

# Said before the generators run: the project's own build may be asked for a
# tool first, and compiling one can take long (ROOT's rootcling is its whole
# bundled compiler).
function _announce_generators(plan::GraphGenerators.GeneratorPlan)
    needs = GraphGenerators.project_needs(plan)
    isempty(needs) && return nothing
    names = unique!(String[n.target for n in needs])
    shown = join(names[1:min(end, 6)], ", ") * (length(names) > 6 ? ", … +$(length(names) - 6) more" : "")
    println("  generators: $(length(names)) target(s) the generator steps run or read are built by the ",
            "project's own build system first: $shown")
    isempty(plan.project) ||
        println("  generators: $(length(plan.project)) step(s) are run by that build on the way, and are its own to keep up to date")
    return nothing
end

"""
    configured_plan(config) -> (GraphPlan, Dict{String,String})

The plan and module names of the graph the last `build` configured, read from
the CMake reply without configuring again. An error that says to build first
when there is no reply.
"""
function configured_plan(config::RepliBuildConfig)
    gc = config.graph
    g = try
        CMakeGraph.read_cmake_graph(gc.cmake_dir)
    catch e
        error("graph mode: no configured graph in $(gc.cmake_dir) " *
              "($(sprint(showerror, e))). Run RepliBuild.build($(repr(config.config_file))) first.")
    end
    plan = graph_plan(config, g)
    return (plan, module_names(plan, graph_module_name(config); bound = true))
end

# ============================================================================
# BUILD
# ============================================================================

"Where a library's metadata key is kept (`metadata_key`)."
_metadata_key_path(lib::LibraryPlan) = lib.dir * "/metadata.key"

"""
What the steps after a library's link are, as a version: a graph built before
they compiled generated units (v2), before the override unit (v3), before
the ownership unit's list, stream, container, member and view rows (v4), or
before its rows for exception classes (v5), or before the system records a
pointer names and a member's access read from the units' own IR (v6 and
earlier), before its smart pointer conversions (v7), or before the functions
that never return were recorded (v8), has another metadata key, and is
extracted again (with its units) on its next build.
"""
const METADATA_STEPS = "replibuild-graph-metadata-v9: generated units, the override unit, smart pointer conversions, functions that never return, list, stream, container, member, view, tuple and text rows, exception classes, pointee records, member access"

"""
    metadata_key(link_key; row_base = 0) -> String

The key a library's metadata and generated units are current for: its link key
(`GraphBuild._link_key`: its units' IR and arguments, its link arguments, the
keys of the libraries it links), `METADATA_STEPS` and, where it is not 0, the
first id of its forced unit's rows (`row_base`), as one SHA-256 through
`Compiler._key_feed!`.
"""
function metadata_key(link_key::AbstractString; row_base::Integer = 0)::String
    ctx = SHA.SHA256_CTX()
    Compiler._key_feed!(ctx, METADATA_STEPS)
    Compiler._key_feed!(ctx, String(link_key))
    row_base == 0 || Compiler._key_feed!(ctx, "rows from " * string(row_base))
    return bytes2hex(SHA.digest!(ctx))
end

"""
    row_base(plan, lib) -> Int

Where the ids of `lib`'s forced-unit rows start (`Compiler.GeneratedUnits`'
`row_base`): the functions the unit writes are named by row
(`replibuild_default::d<id>`, `replibuild_new::n<id>`), and numbered from 0
in every library, two libraries of a graph gave one name to two functions
(Abseil: `replibuild_new::n0()` made five different classes in eight
libraries), so a later wrapper dropped its own as bound by an earlier one
and graph types refused a class whose two calls met. Each C++ library of the
plan, in the order of its id, has `Compiler.ROW_ID_STRIDE` ids of its own;
the first starts at 0, as a single library does. Part of the metadata key, so
a library whose range moves is extracted again.
"""
function row_base(plan::GraphPlan, lib::LibraryPlan)::Int
    lib.bucket == :cpp || return 0
    ids = sort!(String[l.id for l in plan.libraries if l.bucket == :cpp])
    return (something(findfirst(==(lib.id), ids)) - 1) * Compiler.ROW_ID_STRIDE
end

"""
    _metadata_current(lib; row_base = 0) -> Bool

Whether `lib`'s metadata, units and library are those of its last link: its
link key and metadata key are on disk and agree, and its metadata is there.
"""
function _metadata_current(lib::LibraryPlan; row_base::Integer = 0)::Bool
    lk = GraphBuild.link_key_path(lib)
    mk = _metadata_key_path(lib)
    (isfile(lk) && isfile(mk) && isfile(_metadata_path(lib))) || return false
    return strip(read(mk, String)) == metadata_key(strip(read(lk, String)); row_base)
end

"""
    _forget_unfinished_links(plan)

Remove the link key of every library whose steps after the link did not
finish (`_metadata_current`), so `GraphBuild.build_graph` links it again from
its own units. Its library on disk may be the first link or a relink with a
unit, and the steps start from the first.
"""
function _forget_unfinished_links(plan::GraphPlan)
    for lib in plan.libraries
        _metadata_current(lib; row_base = row_base(plan, lib)) || rm(GraphBuild.link_key_path(lib); force = true)
    end
    return nothing
end

"""
    linked_records(plan, lib) -> Dict{String,Any}

The `struct_definitions` and `record_abi` of the libraries `lib` links, from
their metadata (written before `lib`'s: libraries go in load order), the
first library in link order for a name two describe. The ownership unit of
`lib` plans with them where its own debug info only declares a class
(`Compiler._with_linked_records`). Empty for a C library.
"""
function linked_records(plan::GraphPlan, lib::LibraryPlan)::Dict{String,Any}
    lib.bucket == :cpp || return Dict{String,Any}()
    structs = Dict{String,Any}()
    abi = Dict{String,Any}()
    byid = Dict(l.id => l for l in plan.libraries)
    for d in lib.link_dependencies
        dep = get(byid, d, nothing)
        (dep === nothing || !isfile(_metadata_path(dep))) && continue
        m = _read_json(_metadata_path(dep))
        for (k, v) in get(m, "struct_definitions", Dict{String,Any}())
            haskey(structs, k) || (structs[k] = v)
        end
        for (k, v) in get(m, "record_abi", Dict{String,Any}())
            haskey(abi, k) || (abi[k] = v)
        end
    end
    isempty(structs) && isempty(abi) && return Dict{String,Any}()
    return Dict{String,Any}("struct_definitions" => structs, "record_abi" => abi)
end

"""
    provided_symbols(plan, lib) -> Dict{String,String}

What the libraries `lib` links define (their dynamic symbol tables, read after
their own units: libraries go in load order), as symbol => library file name,
the first library in link order for a name two define. The forced unit of
`lib` leaves those rows to them (`Compiler._left_to_linked`). A constructor
the library's forced unit made a whole call of (an `always_inline` or
trivial one: no symbol of its own, `Compiler._inlined_constructor_rows`) is
named by its `C4` key, which no symbol table has, from the library's
metadata: Abseil's `int128()`, whose whole call two libraries of one graph
each defined. Empty for a C library, which has no forced unit.
"""
function provided_symbols(plan::GraphPlan, lib::LibraryPlan)::Dict{String,String}
    out = Dict{String,String}()
    lib.bucket == :cpp || return out
    byid = Dict(l.id => l for l in plan.libraries)
    for d in lib.link_dependencies
        dep = get(byid, d, nothing)
        dep === nothing && continue
        names = Compiler._runtime_defined_names(dep.library)
        names === nothing && continue
        for n in names
            haskey(out, n) || (out[n] = basename(dep.library))
        end
        for c in _whole_call_constructors(dep)
            c in names || haskey(out, c) || (out[c] = basename(dep.library))
        end
    end
    return out
end

"""
    _whole_call_constructors(lib) -> Vector{String}

The `C4` keys of the constructors `lib`'s forced unit binds through a whole
call (`default_arguments.inlined`: the constructor has no symbol of its own),
which `lib` exports under the call's symbol, from its metadata.
"""
function _whole_call_constructors(lib::LibraryPlan)::Vector{String}
    isfile(_metadata_path(lib)) || return String[]
    out = String[]
    for f in get(_read_json(_metadata_path(lib)), "functions", Any[])
        f isa AbstractDict || continue
        da = get(f, "default_arguments", nothing)
        (da isa AbstractDict && get(da, "inlined", false) == true) || continue
        of = get(da, "of", nothing)
        of isa AbstractString && push!(out, String(of))
    end
    return sort!(unique!(out))
end

"The metadata file `Compiler.save_compilation_metadata` writes beside `lib`'s library."
_metadata_path(lib::LibraryPlan) = dirname(lib.library) * "/compilation_metadata.json"

"""
    no_surface(metadata) -> Bool

Whether a graph library has nothing to call: no function, no global and no
STL method table in its metadata. Its sources compile to no function in this
configuration (Abseil's `source_location.cc` under C++17 is `#include`s only),
yet the project's other libraries link it, so graph mode builds it, lays it
out and opens it like any other, and gives it no wrapper: `write_manifest`
writes no `wrapper` for it and `wrap` passes it over with a line saying so.
Only a graph library gets here; for a single library an empty surface is an
error (`Compiler.extract_dwarf_return_types`, `verify_wrap_surface`).
"""
function no_surface(metadata::AbstractDict)::Bool
    isempty(get(metadata, "functions", ())) || return false
    isempty(get(metadata, "globals", ())) || return false
    stl = get(metadata, "stl_methods", nothing)
    return !(stl isa AbstractDict && any(v -> v isa AbstractVector && !isempty(v), values(stl)))
end

no_surface(lib::LibraryPlan) = isfile(_metadata_path(lib)) && no_surface(_read_json(_metadata_path(lib)))

const _NO_SURFACE_NOTE = "no function or global to call: no wrapper; the libraries that link it still load it"

"""
    finish_libraries(config, plan, names, results; force = false) -> Int

What every library of `plan` gets after `GraphBuild.build_graph` linked it,
in load order, so a library's dependencies are done before it: `nounwind`,
`byval` and thread-locals off the linked IR, the first extraction, the
generated units with their relinks and extractions
(`Compiler.run_generated_units!`), its `graph_target.toml` naming them, and
`verify_wrap_surface`; then its metadata key. An entry of a library's
`[graph.types.<target>]` table the build compiled and cannot offer is named,
as a single library's is, and a table for a library that still has nothing to
call (`no_surface`) is an error. A library whose metadata is
current (`_metadata_current`) is passed over unless `force`. Returns how many
were extracted. When it returns, every library is linked for good.
"""
function finish_libraries(config::RepliBuildConfig, plan::GraphPlan, names::AbstractDict,
                          results::AbstractVector; force::Bool = false)::Int
    byid = Dict(r.id => r for r in results)
    extracted = 0
    for lib in plan.libraries   # load order: what a library links has its units first
        r = byid[lib.id]
        mkey = _metadata_key_path(lib)
        base = row_base(plan, lib)
        !force && _metadata_current(lib; row_base = base) && continue
        key = metadata_key(strip(read(GraphBuild.link_key_path(lib), String)); row_base = base)
        # Gone before extraction, so a failed one leaves nothing claiming success.
        rm(mkey; force = true)
        cfg = library_config(config, lib, names)
        println("  metadata: $(lib.name)")
        nounwind = Compiler._nounwind_definitions(r.linked_ir)
        byval = Compiler._byval_definitions(r.linked_ir)
        thread_locals = Compiler._thread_local_definitions(r.linked_ir)
        metadata = Compiler.save_compilation_metadata(cfg, r.sources, r.library;
                                                      nounwind = nounwind, byval = byval,
                                                      thread_locals = thread_locals,
                                                      linked_ir = Compiler._ir_list(r.linked_ir),
                                                      unit_ir = r.ir_files)
        build_dir = ConfigurationManager.get_build_path(cfg)
        units = Compiler.GeneratedUnits(cfg, r.sources, r.ir_files, r.linked_ir, r.library,
                                        nounwind, byval, thread_locals,
                                        files -> GraphBuild.units_ir(lib, files, build_dir),
                                        ir -> GraphBuild.relink(lib, cfg, ir);
                                        provided = provided_symbols(plan, lib),
                                        linked_records = linked_records(plan, lib),
                                        row_base = base)
        metadata = Compiler.run_generated_units!(units, metadata)
        library = GraphBuild._posix(units.binary_path)
        library == lib.library ||
            error("graph mode: $(lib.name) was relinked to $library, not to $(lib.library)")
        generated = units.sources[length(lib.tus)+1:end]   # its type units, then the steps' own
        GraphBuild._write_manifest(lib, library, GraphBuild._posix.(Compiler._ir_list(units.linked_ir));
                                   generated = generated)
        Compiler._report_invisible_records(cfg, metadata)
        Compiler._report_unbound_instances(cfg, metadata)
        Compiler._report_dropped_members(cfg, metadata)
        Compiler.verify_wrap_surface(cfg, library, metadata)
        no_surface(lib) && GraphBuild._has_types(lib) &&
            error("$(Compiler._types_table(cfg)): $(lib.name) has no function or global to call even with these " *
                  "entries, so it gets no wrapper to put them in. Name functions in `instantiate`, or give the " *
                  "entries to a library that has a wrapper.")
        no_surface(lib) && println("  metadata: $(lib.name) has $_NO_SURFACE_NOTE")
        write(mkey, key)
        extracted += 1
    end
    return extracted
end

"""
    build_graph_project(config; force = false) -> String

`RepliBuild.build` for a `[graph]` project. Configure (`configure`), run the
build-time generators (`GraphGenerators.run_generators`), compile and link the
selected libraries and the shared libraries they link (`GraphBuild.build_graph`),
then, for each library in load order, what `Compiler.compile_project` does
after its link (`finish_libraries`): `nounwind` and `byval` off the linked
IR, `compilation_metadata.json` beside the library
(`save_compilation_metadata`), the generated units with their relinks and
extractions (`Compiler.run_generated_units!`, each unit compiled under the
library's unit group, `GraphBuild.units_ir`, and linked as the first link
was, `GraphBuild.relink`) and `verify_wrap_surface`. After
`finish_libraries` every library is linked for good. Writes the graph
manifest (`graph.toml`) and returns the output directory.

A library whose metadata key is the one its link key gives (`metadata_key`)
keeps its metadata, units and library. `force` recompiles, relinks and
re-extracts everything.
"""
function build_graph_project(config::RepliBuildConfig; force::Bool = false)::String
    gc = config.graph
    graph_module = graph_module_name(config)   # refused before anything runs
    println("RepliBuild | $(config.project.name) [graph]")
    start = time()

    g = configure(config)
    check_targets(config, g)
    # Which library each [graph.types.<target>] table is for, refused here
    # rather than after the generators; `graph_plan` asks again.
    GraphBuild.library_types(g, gc.types; only = _only(gc))
    # What a library reads at run time and no generator needs, made by the
    # project's own build (`[graph] project_targets`).
    GraphGenerators.make_project_targets(g, gc.project_targets;
        announce = t -> println("  project targets: $(join(t, ", ")), made by the project's own build system"))
    run = GraphGenerators.run_generators(generator_graph(g, _only(gc)); announce = _announce_generators)
    isempty(run.ran) || println("  generators: $(length(run.ran)) step(s) ran")
    plan = graph_plan(config, g)
    names = module_names(plan, graph_module)
    _forget_unfinished_links(plan)
    results = GraphBuild.build_graph(plan; optimization_level = config.link.optimization_level,
                                     fallback = config.link.fallback, force,
                                     module_names = names, graph = gc)
    extracted = finish_libraries(config, plan, names, results; force)
    # Every library is linked for good from here on: its first link and the
    # relinks of its generated units are done, and so is its metadata. What
    # needs the final files of every library goes after this line.
    n = length(plan.libraries)
    println(extracted == 0 ? "  metadata: $n cached" :
            "  metadata: $extracted/$n extracted ($(n - extracted) cached)")

    # Every library is linked for good: the run tree (GraphRunTree) places
    # each where the project's build puts it. Linux only; elsewhere no pairs.
    runs = GraphRunTree.lay_out_graph(gc.out_dir, g, [lib.id => _rel(gc, lib.library) for lib in plan.libraries])
    # The final module names: each library's metadata now says what its
    # wrapper binds (`module_names`' `bound`).
    write_manifest(config, plan, module_names(plan, graph_module; bound = true), graph_module; runs)
    println("  done: $(round(time() - start, digits = 2))s")
    return gc.out_dir
end

"`p` relative to the graph's output directory, `/`-separated."
_rel(gc::GraphConfig, p::AbstractString) = replace(relpath(p, gc.out_dir), '\\' => '/')

"The wrapper file `wrap` writes for `lib`: `Wrapper.wrap_library` writes `<output>/<module>.jl`."
_wrapper_path(lib::LibraryPlan, names::AbstractDict) = dirname(lib.library) * "/" * names[lib.id] * ".jl"

"""
    write_manifest(config, plan, names, graph_module)

`<output>/graph.toml`: the graph module, and every library in load order with
its module, kind, bucket, directory, library, metadata and wrapper (paths
relative to the output directory; no wrapper for a library with nothing to
call, `no_surface`), its place in the run tree (`run`, from
`runs`, Linux only) and the libraries it links. The registry
vendors the graph by it and `info` reads it. Keys sorted, libraries in
topological order, so the file is a function of the build.
"""
function write_manifest(config::RepliBuildConfig, plan::GraphPlan, names::AbstractDict,
                        graph_module::AbstractString; runs = Pair{String,String}[])
    gc = config.graph
    byid = Dict(lib.id => lib for lib in plan.libraries)
    run_of = Dict(own => run for (run, own) in runs)
    libs = Dict{String,Any}[]
    for lib in plan.libraries
        push!(libs, Dict{String,Any}(
            "id" => lib.id, "name" => lib.name, "module" => names[lib.id],
            "kind" => string(lib.kind), "bucket" => string(lib.bucket),
            "dir" => _rel(gc, lib.dir), "library" => _rel(gc, lib.library),
            "metadata" => _rel(gc, _metadata_path(lib)),
            "link_dependencies" => [byid[d].name for d in lib.link_dependencies]))
        # A library with nothing to call gets no wrapper (`no_surface`).
        no_surface(lib) || (libs[end]["wrapper"] = _rel(gc, _wrapper_path(lib, names)))
        haskey(run_of, libs[end]["library"]) && (libs[end]["run"] = run_of[libs[end]["library"]])
    end
    data = Dict{String,Any}("module" => String(graph_module), "source" => source_dir(config),
                            "targets" => gc.targets, "libraries" => libs)
    isempty(gc.dependency) || (data["dependency"] = gc.dependency)
    mkpath(gc.out_dir)
    open(gc.out_dir * "/" * MANIFEST, "w") do io
        TOML.print(io, data; sorted = true)
    end
    return nothing
end

# ============================================================================
# WRAP
# ============================================================================

"""
    graph_module_text(graph_module, entries) -> String

The graph module: `module <graph_module>`, one `include` per library wrapper in
`entries` (`module name => path relative to the graph module`, in load order),
and an `export` of the library modules. Nothing in it depends on when or where
it was written. `preload` (run path `=>` library path, from
`GraphRunTree.lay_out_graph`) puts first the submodule that opens each library
through the run tree.
"""
function graph_module_text(graph_module::AbstractString,
                           entries::AbstractVector{<:Pair{<:AbstractString,<:AbstractString}};
                           preload::AbstractVector{<:Pair{<:AbstractString,<:AbstractString}} = Pair{String,String}[])::String
    io = IOBuffer()
    print(io, """
        # Written by RepliBuild.wrap (graph mode). Do not edit: wrap writes it again.
        #
        # One module per library of the build graph, included in load order, each
        # library after the libraries it links. Each library's __init__ opens its
        # library, so a library's dependencies are open before it is: Windows binds
        # a DLL's imports to the modules already loaded under those names.
        module $graph_module

        """)
    print(io, GraphRunTree.preload_text(preload))
    for (_, path) in entries
        println(io, "include(", repr(String(path)), ")")
    end
    isempty(entries) || print(io, "\nexport ", join(first.(entries), ", "), "\n")
    print(io, "\nend # module ", graph_module, "\n")
    return String(take!(io))
end

"""
    wrap_graph_project(config) -> String

`RepliBuild.wrap` for a `[graph]` project: wrap every library the last build
built, in topological order, each under its own config (`library_config`) into
`<output>/<target>/lib/<Module>.jl`, then write the graph module
`<output>/<Graph>.jl` that includes them in that order. Returns its path. A
library with nothing to call (`no_surface`) is passed over: no wrapper, no
module of the graph module, while the run tree still opens it first.
"""
function wrap_graph_project(config::RepliBuildConfig)::String
    gc = config.graph
    (plan, names) = configured_plan(config)
    graph_module = graph_module_name(config)
    missing_builds = [lib.name for lib in plan.libraries
                      if !(isfile(lib.library) && isfile(_metadata_path(lib)))]
    isempty(missing_builds) ||
        error("graph mode: not built yet: $(join(missing_builds, ", ")). " *
              "Run RepliBuild.build($(repr(config.config_file))) first.")
    # Wrapper loads after Builder; reached when a wrap runs, as Discovery reaches `build`.
    W = getfield(parentmodule(@__MODULE__), :Wrapper)
    graph_file = gc.out_dir * "/" * graph_module * ".jl"
    entries = Pair{String,String}[]
    # Cross-library type identity (Wrapper/TypeImports.jl): each library is
    # wrapped knowing what the libraries before it emitted (their type
    # manifests, as built), so a type an earlier library owns is imported, not
    # emitted again, and knowing which classes any library of the graph
    # derives from. Topological order, so an owner is always wrapped first.
    metadatas = Dict{String,Any}(lib.id => _read_json(_metadata_path(lib)) for lib in plan.libraries)
    earlier = Any[]
    # `[wrap] blocking` is one list for the graph's libraries: a pattern has to name a
    # function of one of them.
    blocking = W._BlockingCalls(config.wrap.blocking)
    lengths = W._Lengths(config.wrap.lengths)               # so is `[wrap.lengths]`
    for lib in plan.libraries
        if no_surface(metadatas[lib.id])
            println("  wrap: $(lib.name): $_NO_SURFACE_NOTE")
            continue
        end
        cfg = library_config(config, lib, names)
        subclassed = W._graph_subclassed([metadatas[o.id] for o in plan.libraries if o.id != lib.id])
        path = W.wrap_library(cfg, lib.library; generate_docs = true,
                              graph_imports = (earlier = copy(earlier), subclassed = subclassed), blocking, lengths)
        push!(entries, names[lib.id] => replace(relpath(path, dirname(graph_file)), '\\' => '/'))
        manifest = W._read_type_manifest(dirname(lib.library))
        manifest === nothing && error("graph mode: wrap of $(lib.name) wrote no $(W.TYPE_MANIFEST)")
        push!(earlier, W._earlier_library(names[lib.id], manifest, metadatas[lib.id], lib.library))
    end
    W._check_blocking_calls(blocking)
    W._check_lengths(lengths)
    # The run tree again, so the graph module opens each library through it.
    runs = GraphRunTree.lay_out_graph(gc.out_dir, CMakeGraph.read_cmake_graph(gc.cmake_dir),
                                      [lib.id => _rel(gc, lib.library) for lib in plan.libraries])
    text = graph_module_text(graph_module, entries; preload = runs)
    parsed = Meta.parseall(text)
    any(a -> a isa Expr && a.head in (:incomplete, :error), parsed.args) &&
        error("graph mode: the graph module for $graph_module does not parse:\n$text")
    write(graph_file, text)
    println("  wrap: $(graph_module).jl ($(length(entries)) librar$(length(entries) == 1 ? "y" : "ies"))")
    return graph_file
end

# ============================================================================
# REGISTRY
# ============================================================================

_canon(p::AbstractString) = Compiler._canon_path(ConfigurationManager._graph_path(p))

function _walk!(out::Vector{Pair{String,String}}, dir::String, rel::String, skip::Set{String})
    for name in readdir(dir)   # sorted
        p = dir * "/" * name
        if isdir(p)
            (islink(p) || name == ".git" || _canon(p) in skip) && continue
            _walk!(out, p, rel * name * "/", skip)
        elseif isfile(p)
            push!(out, (rel * name) => p)
        end
    end
    return out
end

"""
    input_files(config) -> Vector{Pair{String,String}}

Every file a build of the graph can read from its source tree, as
`path relative to the source directory => absolute path`, in sorted order: the
whole tree under `source_dir` (`[graph] source`, or the checkout of `[graph]
dependency`) except `.git`, symlinked directories, and the project's build,
output, cache and `.debug` directories when they lie inside it. Nothing when
the directory does not exist (a dependency not fetched yet).

The registry's `hash_config` feeds these for a graph. The whole tree, because
a graph's inputs are not only its compiled sources and include directories: the
CMake files decide every flag, and a generator step reads templates and scripts
no target lists. Paths are relative, so a moved project keeps its hash, and a
checkout hashes the same wherever its deps cache is.
"""
function input_files(config::RepliBuildConfig)::Vector{Pair{String,String}}
    out = Pair{String,String}[]
    src = source_dir(config)
    isdir(src) || return out
    skip = Set{String}(_canon(p) for p in (get_build_path(config), get_output_path(config),
                                            get_cache_path(config),
                                            joinpath(config.project.root, ".debug")))
    return _walk!(out, src, "", skip)
end

"The graph manifest under `dir`, or `nothing`."
function _manifest(dir::AbstractString)
    p = joinpath(dir, MANIFEST)
    return isfile(p) ? TOML.parsefile(p) : nothing
end

"""
    vendored_paths(config) -> Vector{String}

What the registry copies to vendor a built and wrapped graph, relative to the
output directory: the graph module, the manifest, and each library's directory
holding its library, metadata and wrapper. Not the IR or link intermediates.
An error when the graph is not built.
"""
function vendored_paths(config::RepliBuildConfig)::Vector{String}
    gc = config.graph
    m = _manifest(gc.out_dir)
    m === nothing && error("graph mode: $(gc.out_dir) has no $MANIFEST: the graph is not built")
    out = String[m["module"] * ".jl", MANIFEST]
    for lib in m["libraries"]
        push!(out, dirname(lib["library"]))
    end
    any(lib -> haskey(lib, "run"), m["libraries"]) && push!(out, "run")
    return unique(out)
end

"""
    vendored_complete(dir) -> Bool

Whether `dir` holds a whole vendored graph: its manifest, its graph module, and
each library with its metadata and wrapper (where the manifest names one).
`false` for anything else, a
single library's vendored build included.
"""
function vendored_complete(dir::AbstractString)::Bool
    m = _manifest(dir)
    m === nothing && return false
    isfile(joinpath(dir, m["module"] * ".jl")) || return false
    # A library with nothing to call has no wrapper (`no_surface`).
    return all(lib -> all(k -> isfile(joinpath(dir, lib[k])),
                          haskey(lib, "wrapper") ? ("library", "metadata", "wrapper") : ("library", "metadata")),
               m["libraries"])
end

# ============================================================================
# INFO
# ============================================================================

"""
    describe(io, config)

`RepliBuild.info`'s lines for a graph project: the CMake project, the selected
targets, and, once built, each library with its module and whether its wrapper
exists, then the graph module.
"""
function describe(io::IO, config::RepliBuildConfig)
    gc = config.graph
    println(io, "  graph:   CMake project $(source_dir(config))")
    if !isempty(gc.dependency)
        dep = config.dependencies.items[gc.dependency]
        from = dep.type == "local" ? dep.path : dep.url
        pin = !isempty(dep.commit) ? " @ $(dep.commit[1:12])" :
              !isempty(dep.sha256) ? " sha256 $(dep.sha256[1:12])" : ""
        println(io, "  from:    [dependencies.$(gc.dependency)] ($(dep.type)) $from$pin",
                isdir(source_dir(config)) ? "" : " (not fetched)")
    end
    println(io, "  targets: ", isempty(gc.targets) ? "every library" : join(gc.targets, ", "))
    m = _manifest(gc.out_dir)
    if m === nothing
        println(io, "  not built yet")
        return
    end
    for lib in m["libraries"]
        wrapped = !haskey(lib, "wrapper") ? " (nothing to call: no wrapper)" :
                  isfile(joinpath(gc.out_dir, lib["wrapper"])) ? "" : " (not wrapped)"
        println(io, "  library: $(lib["name"]) as $(m["module"]).$(lib["module"]) " *
                    "[$(lib["bucket"])] $(lib["library"])$wrapped")
    end
    module_file = m["module"] * ".jl"
    println(io, "  module:  ", isfile(joinpath(gc.out_dir, module_file)) ? module_file : "not wrapped yet")
    return nothing
end

end # module GraphMode
