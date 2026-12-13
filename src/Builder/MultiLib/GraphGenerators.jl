# Builder/MultiLib/GraphGenerators.jl — make a graph's generated sources exist.
#
# A target may list sources that a step of the build writes: a dictionary
# from rootcling, a moc file, protoc output, a header an awk script prints.
# Those steps are tools, not compiles RepliBuild has to own, so they are left
# to the project's own build system. This module asks it to run only the steps
# that write the sources the graph marks `generated`, and never a compile or a
# link: every library the graph names is compiled by RepliBuild, from the same
# toolchain as its DWARF.
#
# It reads the build graph through ninja's own tools (`-t targets`, `-t query`,
# `-t commands`) against the build.ninja cmake wrote, never by parsing it.
#
# Why not `ninja <output>`, or `cmake --build --target <utility>`: cmake's
# Ninja generator gives every custom command of a target an ORDER-ONLY input on
# the full artifact of every target that target depends on (it takes a
# target's dependencies as a superset of what each of its commands needs, and
# orders the commands after all of them). A library `gg` that links `base` and
# lists `gen.h` gets
#
#     build gen.h gen.c: CUSTOM_COMMAND gen.h.in gen.c.in || libbase.dll
#
# and `ninja gen.h` compiles and links `base` first (cmake 4.4, ninja 1.13). A
# utility target orders after its dependencies' artifacts in the same way. So
# the steps run from a narrowed manifest instead: the same commands, run by the
# same ninja from the same directory, with what each step declares it reads,
# and without cmake's order-only inputs on library artifacts.
#
# What a step does need from a compile or a link of the project (a `need`) is
# made by the project's own build, before the steps run, and nothing more:
#
#   - a file a step declares (explicit or implicit input) that a compile or a
#     link writes (`:input`): a library a dictionary's command DEPENDS on;
#   - an executable, which is how cmake records the tool a COMMAND runs: as an
#     order-only input, like the library ordering (`:tool`; rootcling);
#   - a library the step's command names by path (`:named`).
#
# `ninja <those artifacts>` runs in the build tree, from the project's own
# build.ninja: its compiler, its flags, its link, and every step of its own
# that those artifacts need. A tool is the project's program, never a library
# RepliBuild wraps, and what it is built from is the project's business. A
# library made this way serves the generator alone: RepliBuild still compiles
# the copy it wraps itself, from the same toolchain as its DWARF, so such a
# library is compiled twice. That is the price of a step that declares it.
#
# A step the project's build runs on the way (a header a tool is compiled
# against, the dictionary of a library another dictionary reads) belongs to
# that build: its own ninja keeps it up to date, and the narrowed manifest
# leaves it out (`GeneratorPlan.project`). Run twice, it would be rewritten
# under the project's build, which would then compile its dependents again on
# every call.
#
# One thing is still refused before anything runs (`GeneratorNeedsCompile`): a
# file the graph itself lists as a generated SOURCE that a compile or a link
# writes (`:requested`). No step generates it, and an object file is no source
# RepliBuild can compile. Unless the project's own build makes that file on its
# way to what the steps need: then it is that build's, like a step it runs on
# the way (a library in a tool's closure taking a static library's objects).
#
# Every other order-only input on an artifact is ordering, and is dropped; the
# plan lists the targets it came from (`dropped`).
#
# Every step of the narrowed manifest runs on every call: it keeps its own
# build log under `CMakeFiles/replibuild_generators/`, which is deleted first,
# because it does not carry the original steps' depfiles and its up-to-date
# answer could be stale. The log is ninja's record of what ran, and
# `GeneratorRun.ran` is read from it.
#
# Only a build tree configured with `-G Ninja` is supported.

module GraphGenerators

using ..BuildGraph
import ..BuildBridge
import ..Tools

export NinjaEdge, GeneratorStep, NeededTarget, GeneratorPlan, GeneratorRun,
       GeneratorNeedsCompile, GeneratedSourceUnwritten, GeneratorStepFailed,
       GeneratorNeedFailed, project_needs, symbolic_sources,
       requested_sources, plan_generators, generator_manifest, run_generators

# ============================================================================
# TYPES
# ============================================================================

"""
    NinjaEdge(rule, explicit, implicit, order_only)

The build edge that writes a node, as `ninja -t query` reports it: its rule
and its inputs in ninja's three kinds, spelled as ninja spells them.
"""
struct NinjaEdge
    rule::String
    explicit::Vector{String}
    implicit::Vector{String}
    order_only::Vector{String}
end

Base.:(==)(a::NinjaEdge, b::NinjaEdge) =
    a.rule == b.rule && a.explicit == b.explicit && a.implicit == b.implicit &&
    a.order_only == b.order_only
Base.hash(e::NinjaEdge, h::UInt) = hash((e.rule, e.explicit, e.implicit, e.order_only), h)

"""
    GeneratorStep(outputs, command, inputs, after)

One step of the project's build that writes generated sources. `outputs` are
the files the graph's walk reached through it (the command may write more),
`inputs` the files and other steps' outputs it declares it reads (a file a compile or
a link of the project writes included: the project's own build makes it
first), and `after` the other steps' outputs cmake orders it after, with the
project's artifacts the step runs or names (its tool). Paths are absolute and
`/`-separated. `command` is the build's own command line, verbatim.
"""
struct GeneratorStep
    outputs::Vector{String}
    command::String
    inputs::Vector{String}
    after::Vector{String}
end

"""
    NeededTarget(target, artifact, why, needed_by, node)

A compile or link of the project that a generated source needs. `target` is
the graph target that owns `artifact` (or ninja's rule name when no target
does), and `node` is ninja's own spelling of the artifact, which is what the
project's build is asked for. `needed_by` are the generated sources concerned.
`why` is one of:

- `:input` — a step declares the file as an input;
- `:tool` — an executable, which is how cmake records the tool a command runs;
- `:named` — the step's command names the library by its path;
- `:requested` — the graph lists the file itself as a generated source, and a
  compile or a link writes it.

The first three are made by the project's own build before the steps run
(`project_needs`). The last is a refusal: no step generates such a file.
"""
struct NeededTarget
    target::String
    artifact::String
    why::Symbol
    needed_by::Vector{String}
    node::String
end

NeededTarget(target, artifact, why, needed_by) =
    NeededTarget(target, artifact, why, needed_by, String(artifact))

"""
    GeneratorPlan

What `run_generators` would run, read off the build tree without running it.

- `build_dir` — the configured build tree.
- `requested` — every source the graph marks `generated`, in target order (each
  target after its dependencies) and then in the order the target lists them.
- `existing` — requested files no step writes that already exist (written at
  configure time).
- `unwritten` — requested files no step writes and that do not exist.
- `steps` — the steps that write the requested files, each after what it
  needs or is ordered after.
- `needs` — the compiles and links of the project the steps need
  (`project_needs`: the project's own build makes them first), and the
  requested files a compile or a link writes (`:requested`: the refusal).
- `dropped` — targets whose artifacts were order-only inputs of a step and were
  left out as ordering, sorted.
- `project` — the steps among `steps` that the project's own build runs while
  it makes `needs` (each is something one of them is built from). They are
  that build's to keep up to date, and are left out of the narrowed manifest.
"""
struct GeneratorPlan
    build_dir::String
    requested::Vector{String}
    existing::Vector{String}
    unwritten::Vector{String}
    steps::Vector{GeneratorStep}
    needs::Vector{NeededTarget}
    dropped::Vector{String}
    project::Vector{GeneratorStep}
end

GeneratorPlan(build_dir, requested, existing, unwritten, steps, needs, dropped) =
    GeneratorPlan(build_dir, requested, existing, unwritten, steps, needs, dropped, GeneratorStep[])

"""
    project_needs(plan) -> Vector{NeededTarget}

The needs the project's own build makes before the steps run: a tool a step
runs, a file a step declares, a library a step's command names. Not the
requested files a compile writes, which are refused.
"""
project_needs(plan::GeneratorPlan) = [n for n in plan.needs if n.why !== :requested]

"The needs that are refused: a requested file a compile or a link writes."
refused_needs(plan::GeneratorPlan) = [n for n in plan.needs if n.why === :requested]

"""
    GeneratorRun(plan, ran, manifest, output, made, project_output)

The result of `run_generators`: the plan, the steps ninja's log records as run
from the narrowed manifest, that manifest (empty when there was nothing to
run), and ninja's output; then what the project's own build was asked to make
first (`made`, the plan's `project_needs`) and what it printed.
"""
struct GeneratorRun
    plan::GeneratorPlan
    ran::Vector{GeneratorStep}
    manifest::String
    output::String
    made::Vector{NeededTarget}
    project_output::String
end

GeneratorRun(plan, ran, manifest, output) =
    GeneratorRun(plan, ran, manifest, output, NeededTarget[], "")

"""
    GeneratorNeedsCompile(build_dir, needs)

The graph lists as a generated source a file that one of the project's own
compiles or links writes (`needs`, each naming its target). No step generates
it. Nothing ran.
"""
struct GeneratorNeedsCompile <: Exception
    build_dir::String
    needs::Vector{NeededTarget}
end

function _why_text(why::Symbol)
    return why === :input     ? "a step declares it as an input" :
           why === :tool      ? "an executable a step's target depends on (the tool its command runs)" :
           why === :named     ? "a step's command names it" :
                                "the graph lists it as a generated source, and a compile or a link writes it"
end

function Base.showerror(io::IO, e::GeneratorNeedsCompile)
    print(io, "GeneratorNeedsCompile: the graph of $(e.build_dir) lists as a generated source ",
          "what a compile or a link of the project writes, and no build step generates it. ",
          "Nothing ran.")
    for n in e.needs
        print(io, "\n  target '", n.target, "' (", n.artifact, "): ", _why_text(n.why), "; needed by ",
              join(n.needed_by, ", "))
    end
end

"""
    GeneratorNeedFailed(build_dir, needs, exitcode, output)

The project's own build could not make what its generator steps need (`needs`:
a tool, a declared or named library). No generator step ran.
"""
struct GeneratorNeedFailed <: Exception
    build_dir::String
    needs::Vector{NeededTarget}
    exitcode::Int
    output::String
end

function Base.showerror(io::IO, e::GeneratorNeedFailed)
    tail = join(last(split(e.output, '\n'), 40), '\n')
    how = e.exitcode == BuildBridge.SPAWN_FAILED ? "ninja did not start" : "exit $(e.exitcode)"
    print(io, "GeneratorNeedFailed: the project's own build in $(e.build_dir) could not make what ",
          "its generator steps need ($how). No generator step ran.")
    for n in e.needs
        print(io, "\n  target '", n.target, "' (", n.artifact, "): ", _why_text(n.why))
    end
    print(io, "\n", tail)
end

"""
    GeneratedSourceUnwritten(build_dir, paths)

The graph marks these sources generated, but no step of the build writes them
and they do not exist.
"""
struct GeneratedSourceUnwritten <: Exception
    build_dir::String
    paths::Vector{String}
end

Base.showerror(io::IO, e::GeneratedSourceUnwritten) =
    print(io, "GeneratedSourceUnwritten: no step of the build in $(e.build_dir) writes ",
          join(e.paths, ", "), ", and ", length(e.paths) == 1 ? "it does" : "they do",
          " not exist. Was the tree configured from the same project, with the same options?")

"""
    GeneratorStepFailed(manifest, exitcode, output)

ninja ran the narrowed manifest and a step failed.
"""
struct GeneratorStepFailed <: Exception
    manifest::String
    exitcode::Int
    output::String
end

function Base.showerror(io::IO, e::GeneratorStepFailed)
    tail = join(last(split(e.output, '\n'), 40), '\n')
    how = e.exitcode == BuildBridge.SPAWN_FAILED ? "ninja did not start" : "exit $(e.exitcode)"
    print(io, "GeneratorStepFailed: a generator step failed ($how), running ", e.manifest,
          ":\n", tail)
end

# ============================================================================
# PATHS
# ============================================================================

# Every path inside the module is '/'-separated: cmake and ninja write '/', and
# Windows does not.
_posix(p::AbstractString) = Sys.iswindows() ? replace(String(p), '\\' => '/') : String(p)

_dir(p::AbstractString) = String(rstrip(_posix(p), '/'))

# A node ninja spells relative to the build tree, or absolute, as one absolute
# '/' path.
function _abs(p::AbstractString, build_dir::String)::String
    q = _posix(p)
    isabspath(q) || (q = build_dir * "/" * q)
    return _posix(normpath(q))
end

# The key two spellings of one file share. Windows folds case.
_key(p::AbstractString) = Sys.iswindows() ? lowercase(String(p)) : String(p)

# How the narrowed manifest spells a file: relative to the build tree when it
# is inside it, else absolute. One spelling per file, because ninja keys nodes
# by text: `gen.h` and `<build>/gen.h` would be two files to it.
function _spell(p::String, build_dir::String)::String
    startswith(_key(p), _key(build_dir) * "/") || return p
    return String(chop(p; head = length(build_dir) + 1, tail = 0))
end

# ============================================================================
# WHAT THE GRAPH ASKS FOR
# ============================================================================

"""
    requested_sources(g) -> Vector{String}

Every source `g` marks `generated`, once each: targets in `topological_order`,
then each target's sources in its own order.

A `.rule` source a target does not compile is CMake's record of a custom
command (the File API's "CMake Rules" source group, marked generated), which no
step of a Ninja build writes. It stands for the command's output, the same path
without `.rule`, and that is requested instead: for a header a custom target
DEPENDS on, the `.rule` path is the output's only spelling in the graph.

An `:object` target's artifact is not requested. A library that takes an
OBJECT library's objects as sources (`add_library(lib \$<TARGET_OBJECTS:o>)`)
lists each object file, marked generated, but a compile writes it, not a
generator step: RepliBuild compiles the object target itself and folds its IR
into that library (`GraphBuild._reach` matches the same listing). Requesting
it would only refuse the build (`GeneratorNeedsCompile`).
"""
function requested_sources(g::TargetGraph)::Vector{String}
    canon(p) = _key(_posix(normpath(_posix(p))))
    objects = Set{String}(canon(a) for t in g.targets if t.kind == :object for a in t.artifacts)
    seen = Set{String}()
    out = String[]
    for t in topological_order(g), s in t.sources
        s.generated || continue
        p = _requested_path(s)
        _key(p) in objects && continue
        _key(p) in seen && continue
        push!(seen, _key(p))
        push!(out, p)
    end
    return out
end

# The path a generated source is requested under (`requested_sources`).
function _requested_path(s::GraphSource)::String
    p = _posix(normpath(_posix(s.path)))
    (s.group == 0 && endswith(p, ".rule")) && (p = p[1:end-ncodeunits(".rule")])
    return p
end

"""
    symbolic_sources(g) -> Set{String}

The requested paths that are names and not files, as keys (`_key`): a custom
target's own name, `<its build directory>/CMakeFiles/<target>`, which CMake
lists among the target's sources (marked generated, with and without `.rule`)
and never writes. To ninja it is an alias for what the target depends on, or
the output of the target's own COMMAND, which runs every time because that
file never appears.

It is still requested, so that what it stands for is walked and run. It is
never expected to exist: ROOT's graph has 561 such targets
(`clang-tablegen-targets`, `move_headers`), and a build that waited for
`CMakeFiles/clang-tablegen-targets` to appear refused every ROOT library.
"""
function symbolic_sources(g::TargetGraph)::Set{String}
    out = Set{String}()
    for t in g.targets
        t.kind == :utility || continue
        for s in t.sources
            s.generated || continue
            p = _requested_path(s)
            (basename(p) == t.name && basename(dirname(p)) == "CMakeFiles") && push!(out, _key(p))
        end
    end
    return out
end

# ============================================================================
# READING NINJA'S GRAPH
# ============================================================================

"""
Where the planner reads a build's ninja graph from. A source answers three
questions, with the semantics of ninja's tools:

- `ninja_outputs(src)` — every node some edge writes, with its rule
  (`ninja -t targets all`);
- `ninja_query(src, nodes)` — the edge that writes each node, `nothing` for a
  node no edge writes (`ninja -t query`);
- `ninja_commands(src, nodes)` — the command of each distinct edge that writes
  one of `nodes`, in the order the nodes first name it (`ninja -t commands -s`).
"""
abstract type NinjaSource end

"The ninja of a configured build tree."
struct LiveNinja <: NinjaSource
    ninja::String
    build_dir::String
end

function ninja_outputs end
function ninja_query end
function ninja_commands end

# A Windows command line holds 32,767 characters; node lists go in chunks.
function _chunks(nodes::Vector{String}; limit::Int = 20_000)
    out = Vector{String}[]
    cur = String[]
    n = 0
    for x in nodes
        if !isempty(cur) && n + ncodeunits(x) + 1 > limit
            push!(out, cur)
            cur = String[]
            n = 0
        end
        push!(cur, x)
        n += ncodeunits(x) + 1
    end
    isempty(cur) || push!(out, cur)
    return out
end

# A ninja tool's stdout. Tools print nothing else there (no "Entering
# directory"), and warnings go to stderr.
function _ninja_tool(src::LiveNinja, args::Vector{String})::String
    cmd = Cmd(`$(src.ninja) -t $args`; dir = src.build_dir)
    out = IOBuffer()
    err = IOBuffer()
    p = try
        run(pipeline(ignorestatus(cmd); stdout = out, stderr = err))
    catch e
        e isa Base.IOError || rethrow()
        error("GraphGenerators: could not start ninja ($(src.ninja)): $(e.msg)")
    end
    p.exitcode == 0 ||
        error("GraphGenerators: `ninja -t $(first(args))` failed in $(src.build_dir) ",
              "(exit $(p.exitcode)):\n", String(take!(err)))
    return String(take!(out))
end

# Windows' C runtime writes "\r\n" to a text-mode stdout.
_lines(text::AbstractString) = [String(rstrip(l, '\r')) for l in split(text, '\n')]

"""
    parse_targets(text) -> Vector{Pair{String,String}}

`ninja -t targets all`: one `node: rule` per line.
"""
function parse_targets(text::AbstractString)::Vector{Pair{String,String}}
    out = Pair{String,String}[]
    for l in _lines(text)
        isempty(l) && continue
        r = findlast(": ", l)
        r === nothing && continue
        push!(out, l[1:prevind(l, first(r))] => l[nextind(l, last(r)):end])
    end
    return out
end

"""
    parse_query(text) -> Dict{String,Union{Nothing,NinjaEdge}}

`ninja -t query`: per node a `node:` line, then `  input: <rule>` and the
edge's inputs (`| ` implicit, `|| ` order-only) indented four, then other
sections (`  validations:`, `  outputs:`, …) this reads past. A node with no
`input:` line has no edge.
"""
function parse_query(text::AbstractString)::Dict{String,Union{Nothing,NinjaEdge}}
    out = Dict{String,Union{Nothing,NinjaEdge}}()
    node = nothing
    edge = nothing
    in_inputs = false
    flush() = node === nothing || (out[node] = edge)
    for l in _lines(text)
        isempty(l) && continue
        if !startswith(l, ' ') && endswith(l, ':')
            flush()
            node = String(chop(l))
            edge = nothing
            in_inputs = false
        elseif startswith(l, "  input: ")
            edge = NinjaEdge(String(chop(l; head = 9, tail = 0)), String[], String[], String[])
            in_inputs = true
        elseif startswith(l, "    ")
            in_inputs || continue
            s = String(chop(l; head = 4, tail = 0))
            if startswith(s, "|| ")
                push!(edge.order_only, String(chop(s; head = 3, tail = 0)))
            elseif startswith(s, "| ")
                push!(edge.implicit, String(chop(s; head = 2, tail = 0)))
            else
                push!(edge.explicit, s)
            end
        elseif startswith(l, "  ")
            in_inputs = false
        end
    end
    flush()
    return out
end

ninja_outputs(src::LiveNinja) = parse_targets(_ninja_tool(src, ["targets", "all"]))

function ninja_query(src::LiveNinja, nodes::Vector{String})
    out = Dict{String,Union{Nothing,NinjaEdge}}()
    for c in _chunks(nodes)
        merge!(out, parse_query(_ninja_tool(src, vcat("query", c))))
    end
    return out
end

ninja_commands(src::LiveNinja, nodes::Vector{String}) =
    filter!(!isempty, _lines(_ninja_tool(src, vcat("commands", "-s", nodes))))

# ============================================================================
# PLANNING
# ============================================================================

const _CUSTOM = "CUSTOM_COMMAND"

_is_phony(e) = e !== nothing && e.rule == "phony"
_is_custom(e) = e !== nothing && e.rule == _CUSTOM
# Written by a compile, a link, or any rule that is not a custom command.
_is_built(e) = e !== nothing && !_is_phony(e) && !_is_custom(e)

# The command of each custom node, from `ninja -t commands -s`, which prints
# each distinct edge once. Nodes whose edges differ in inputs are different
# edges, so a batch of them maps 1:1 to its lines. Nodes with the same inputs
# may still be different edges (two commands of one target with no DEPENDS
# read the same order-only inputs): a batch of them answers with one line (one
# edge) or one per node (all distinct); anything between is asked node by node.
function _commands(src::NinjaSource, nodes::Vector{String}, edges)::Dict{String,String}
    out = Dict{String,String}()
    groups = Dict{NinjaEdge,Vector{String}}()
    order = NinjaEdge[]
    for n in nodes
        e = edges[n]
        haskey(groups, e) || (groups[e] = String[]; push!(order, e))
        push!(groups[e], n)
    end
    function ask!(batch::Vector{String})
        lines = ninja_commands(src, batch)
        if length(lines) == length(batch)
            for (n, c) in zip(batch, lines)
                out[n] = c
            end
        elseif length(lines) == 1
            for n in batch
                out[n] = lines[1]
            end
        else
            for n in batch
                one = ninja_commands(src, [n])
                length(one) == 1 ||
                    error("GraphGenerators: ninja printed $(length(one)) command lines for '$n'")
                out[n] = one[1]
            end
        end
    end
    singles = String[only(groups[e]) for e in order if length(groups[e]) == 1]
    for c in _chunks(singles)
        ask!(c)
    end
    for e in order
        length(groups[e]) > 1 || continue
        for c in _chunks(groups[e])
            ask!(c)
        end
    end
    return out
end

# Which graph target writes a node that a compile or link edge writes, and its
# kind: by the target's artifacts, then by cmake's object directory
# (`CMakeFiles/<target>.dir/`), then by cmake's rule name
# (`<LANG>_COMPILER__<target>_…`, `<LANG>_<KIND>_LINKER__<target>_…`).
function _owner(g::TargetGraph, artifacts::Dict{String,GraphTarget}, abs::String, rule::String)
    t = get(artifacts, _key(abs), nothing)
    t === nothing || return (t.name, t.kind)
    byname = Dict{String,GraphTarget}(t.name => t for t in g.targets)
    m = match(r"/CMakeFiles/([^/]+)\.dir/", abs)
    if m !== nothing && haskey(byname, m.captures[1])
        t = byname[m.captures[1]]
        return (t.name, t.kind)
    end
    hits = sort!([n for n in keys(byname) if occursin("__" * n * "_", rule)];
                 by = n -> (-length(n), n))
    isempty(hits) || return (hits[1], byname[hits[1]].kind)
    kind = occursin("_EXECUTABLE_LINKER__", rule) ? :executable : :unknown
    return (rule, kind)
end

const _LIBRARY_KINDS = (:shared, :static, :object, :module)
const _LIBRARY_RULE = r"_(COMPILER|SCAN|DYNDEP|STATIC_LIBRARY_LINKER|SHARED_LIBRARY_LINKER|MODULE_LIBRARY_LINKER)__|^CMAKE_SYMLINK_LIBRARY$"

# An order-only artifact is ordering, and droppable, only when it is a
# library's: an executable is how cmake records the tool a command runs, and an
# artifact nothing identifies is treated as one.
function _droppable(kind::Symbol, rule::String)
    kind in _LIBRARY_KINDS && return true
    kind === :unknown && return occursin(_LIBRARY_RULE, rule)
    return false
end

# Whether a command names a file by its absolute path. cmake writes a target
# file into a command as an absolute path; on Windows with '\'.
function _names(command::String, abs::String)
    return occursin(_key(abs), _key(_posix(command)))
end

"""
    plan_generators(g, src) -> GeneratorPlan

Read off ninja's graph (`src`) which steps write the sources `g` marks
generated, and what each needs. Runs nothing.
"""
function plan_generators(g::TargetGraph, src::NinjaSource)::GeneratorPlan
    build_dir = _dir(g.build_dir)
    requested = requested_sources(g)

    # ninja's spelling of every node an edge writes
    spelled = Dict{String,String}()
    for (node, _) in ninja_outputs(src)
        k = _key(_abs(node, build_dir))
        haskey(spelled, k) || (spelled[k] = node)
    end

    # ninja spellings of the requested nodes some edge writes
    roots = String[spelled[_key(p)] for p in requested if haskey(spelled, _key(p))]

    # Walk ninja's graph from the requested nodes, querying in batches. An input
    # a step declares is a need; an order-only input is ordering. Phony edges
    # pass both through (their own order-only inputs as ordering). A custom
    # edge reached as a need is a step and is walked; one reached only as
    # ordering is not. A compile or link edge is never walked.
    edges = Dict{String,Union{Nothing,NinjaEdge}}()
    mode = Dict{String,Symbol}()
    discovered = String[]
    queue = Tuple{String,Symbol}[]
    function reach!(n::String, m::Symbol)
        old = get(mode, n, nothing)
        old === m && return
        old === :need && return
        old === nothing && push!(discovered, n)
        mode[n] = m
        push!(queue, (n, m))
    end
    foreach(n -> reach!(n, :need), roots)
    while !isempty(queue)
        todo = copy(queue)
        empty!(queue)
        unknown = unique!([n for (n, _) in todo if !haskey(edges, n)])
        isempty(unknown) || merge!(edges, ninja_query(src, unknown))
        for (n, m) in todo
            haskey(edges, n) ||
                error("GraphGenerators: ninja did not answer for node '$n'")
            e = edges[n]
            (_is_phony(e) || (_is_custom(e) && m === :need)) || continue
            foreach(i -> reach!(i, m), e.explicit)
            foreach(i -> reach!(i, m), e.implicit)
            foreach(i -> reach!(i, :order), e.order_only)
        end
    end

    # Steps: the custom nodes reached as a need, one per distinct command.
    custom = [n for n in discovered if mode[n] === :need && _is_custom(edges[n])]
    command = _commands(src, custom, edges)
    step_key = Dict{String,Int}()          # node → step index
    groups = Dict{Tuple{NinjaEdge,String},Int}()
    nodes_of = Vector{String}[]
    for n in custom
        k = (edges[n]::NinjaEdge, command[n])
        i = get!(groups, k) do
            push!(nodes_of, String[])
            length(nodes_of)
        end
        push!(nodes_of[i], n)
        step_key[n] = i
    end

    artifacts = Dict{String,GraphTarget}()
    for t in g.targets, a in t.artifacts
        artifacts[_key(_abs(a, build_dir))] = t
    end

    nsteps = length(nodes_of)
    need_steps = [Set{Int}() for _ in 1:nsteps]
    after_steps = [Set{Int}() for _ in 1:nsteps]
    inputs = [String[] for _ in 1:nsteps]
    runs = [String[] for _ in 1:nsteps]                    # the project's artifacts a step runs or names
    needs = Dict{Tuple{String,String,Symbol},Set{Int}}()   # (target, artifact, why) → steps
    need_node = Dict{Tuple{String,String,Symbol},String}() # → ninja's spelling of the artifact
    root_needs = Dict{Tuple{String,String,Symbol},Set{String}}()
    dropped = Set{String}()

    # What a step (or a requested node, `i == 0`) reaches through phony edges.
    function classify!(i::Int, n::String, m::Symbol, seen::Set{Tuple{String,Symbol}}, root::String)
        (n, m) in seen && return
        push!(seen, (n, m))
        e = edges[n]
        if e === nothing
            m === :need && i > 0 && push!(inputs[i], _abs(n, build_dir))
        elseif _is_phony(e)
            isempty(e.explicit) && isempty(e.implicit) && isempty(e.order_only) && return
            foreach(x -> classify!(i, x, m, seen, root), e.explicit)
            foreach(x -> classify!(i, x, m, seen, root), e.implicit)
            foreach(x -> classify!(i, x, :order, seen, root), e.order_only)
        elseif _is_custom(e)
            j = get(step_key, n, 0)
            j == 0 && return              # a custom output reached only as ordering
            i == 0 && return
            if m === :need
                push!(need_steps[i], j)
                push!(inputs[i], _abs(n, build_dir))
            else
                push!(after_steps[i], j)
            end
        else
            abs = _abs(n, build_dir)
            name, kind = _owner(g, artifacts, abs, e.rule)
            # A requested file a compile or a link writes is the one refusal;
            # what a step needs from one is made by the project's own build.
            why = if i == 0
                :requested
            elseif m === :need
                :input
            elseif !_droppable(kind, e.rule)
                :tool
            elseif _names(command[first(nodes_of[i])], abs)
                :named
            else
                nothing
            end
            if why === nothing
                push!(dropped, name)
                return
            end
            get!(need_node, (name, abs, why), n)
            if i == 0
                push!(get!(root_needs, (name, abs, why), Set{String}()), root)
            else
                push!(get!(needs, (name, abs, why), Set{Int}()), i)
                # The narrowed manifest names it, so a step never runs without it.
                push!(why === :input ? inputs[i] : runs[i], abs)
            end
        end
    end

    for i in 1:nsteps
        e = edges[first(nodes_of[i])]::NinjaEdge
        seen = Set{Tuple{String,Symbol}}()
        foreach(x -> classify!(i, x, :need, seen, ""), e.explicit)
        foreach(x -> classify!(i, x, :need, seen, ""), e.implicit)
        foreach(x -> classify!(i, x, :order, seen, ""), e.order_only)
    end
    # The steps each requested file needs. A requested node is a step's output,
    # or a phony edge over steps' outputs, or written by a compile or a link (a
    # refusal); a phony edge that reaches nothing is ninja's "may be missing",
    # which is no step at all.
    root_steps = Dict{String,Set{Int}}()
    existing = String[]
    unwritten = String[]
    symbolic = symbolic_sources(g)
    for p in requested
        s = get!(root_steps, p, Set{Int}())
        node = get(spelled, _key(p), nothing)
        built = false
        stack = node === nothing ? String[] : [node]
        seen = Set{String}()
        while !isempty(stack)
            x = pop!(stack)
            x in seen && continue
            push!(seen, x)
            e = edges[x]
            if haskey(step_key, x)
                push!(s, step_key[x])
            elseif _is_phony(e)
                append!(stack, e.explicit, e.implicit)
            elseif _is_built(e)
                built = true
                classify!(0, x, :need, Set{Tuple{String,Symbol}}(), p)
            end
        end
        # A custom target's own name is no file: nothing is expected to write it.
        isempty(s) && !built && !(_key(p) in symbolic) && push!(isfile(p) ? existing : unwritten, p)
    end

    # The requested files each step serves: through the steps it needs.
    served = [Set{String}() for _ in 1:nsteps]
    for (r, s) in root_steps
        stack = collect(s)
        seen = Set{Int}()
        while !isempty(stack)
            j = pop!(stack)
            j in seen && continue
            push!(seen, j)
            push!(served[j], r)
            append!(stack, need_steps[j])
        end
    end

    need_list = NeededTarget[]
    for (k, is) in needs
        by = Set{String}()
        foreach(i -> union!(by, served[i]), is)
        push!(need_list, NeededTarget(k[1], k[2], k[3], sort!(collect(by)), need_node[k]))
    end
    for (k, rs) in root_needs
        push!(need_list, NeededTarget(k[1], k[2], k[3], sort!(collect(rs)), need_node[k]))
    end
    sort!(need_list; by = n -> (n.target, n.artifact, n.why))
    # merge entries that differ only by where they were found
    merged = NeededTarget[]
    for n in need_list
        if !isempty(merged) && (merged[end].target, merged[end].artifact, merged[end].why) ==
                               (n.target, n.artifact, n.why)
            merged[end] = NeededTarget(n.target, n.artifact, n.why,
                                       sort!(unique!(vcat(merged[end].needed_by, n.needed_by))),
                                       merged[end].node)
        else
            push!(merged, n)
        end
    end

    # One need per artifact a step asks for. cmake records a tool a command
    # DEPENDS on twice, as a declared input and as the order-only input every
    # tool gets: the declaration is the stronger statement and is the one kept.
    rank(why) = why === :input ? 1 : why === :tool ? 2 : 3
    one = Dict{Tuple{String,String},Int}()
    kept = NeededTarget[]
    for n in merged
        if n.why === :requested
            push!(kept, n)
            continue
        end
        k = (n.target, n.artifact)
        j = get(one, k, 0)
        if j == 0
            push!(kept, n)
            one[k] = length(kept)
        else
            o = kept[j]
            w = rank(n.why) < rank(o.why) ? n.why : o.why
            kept[j] = NeededTarget(o.target, o.artifact, w,
                                   sort!(unique!(vcat(o.needed_by, n.needed_by))), o.node)
        end
    end
    merged = kept

    # Steps in dependency order; ties in the order the walk found them.
    waiting = [length(need_steps[i] ∪ after_steps[i]) for i in 1:nsteps]
    users = [Int[] for _ in 1:nsteps]
    for i in 1:nsteps, j in need_steps[i] ∪ after_steps[i]
        push!(users[j], i)
    end
    ready = sort!([i for i in 1:nsteps if waiting[i] == 0])
    order = Int[]
    while !isempty(ready)
        i = popfirst!(ready)
        push!(order, i)
        for u in users[i]
            waiting[u] -= 1
            waiting[u] == 0 && push!(ready, u)
        end
        sort!(ready)
    end
    length(order) == nsteps ||
        error("GraphGenerators: the steps of $build_dir depend on each other in a cycle")

    out_of(i) = unique!([_abs(n, build_dir) for n in nodes_of[i]])

    # The steps the project's own build runs while it makes what the others
    # need: every node its artifacts are built from, through every kind of
    # input (ninja builds an order-only input too). Such a step is that
    # build's to keep up to date.
    project = Set{Int}()
    buildable = String[n.node for n in merged if n.why !== :requested]
    reached = Set{String}()
    if !isempty(buildable) && nsteps > 0
        reached = _closure!(edges, src, buildable, build_dir)
        for i in 1:nsteps
            any(o -> _key(o) in reached, out_of(i)) && push!(project, i)
        end
    end
    # A requested file a compile or a link writes, which that same build makes
    # on the way, is that build's too, and no refusal: a library in a tool's
    # closure that takes another target's objects (`$<TARGET_OBJECTS:t>` of a
    # static library: ROOT's libCling, which rootcling links, takes
    # clangCppInterOp's). It exists once the project's build has run.
    isempty(reached) ||
        filter!(n -> !(n.why === :requested && _key(n.artifact) in reached), merged)

    steps = GeneratorStep[]
    theirs = GeneratorStep[]
    for i in order
        after = String[]
        for j in sort!(collect(after_steps[i]))
            j in need_steps[i] && continue
            push!(after, first(out_of(j)))
        end
        ins = unique!(copy(inputs[i]))
        append!(after, [r for r in runs[i] if !(r in ins)])
        step = GeneratorStep(out_of(i), command[first(nodes_of[i])], ins, unique!(after))
        push!(steps, step)
        i in project && push!(theirs, step)
    end

    return GeneratorPlan(build_dir, requested, existing, unwritten, steps, merged,
                         sort!(collect(dropped)), theirs)
end

# Every node `roots` are built from, as keys (`_key` of the absolute path): the
# roots, and the inputs of every edge on the way, explicit, implicit and
# order-only. Asked of ninja in batches; `edges` is the walk's own cache.
function _closure!(edges, src::NinjaSource, roots::Vector{String}, build_dir::String)::Set{String}
    seen = Set{String}(roots)
    batch = unique(roots)
    while !isempty(batch)
        unknown = [n for n in batch if !haskey(edges, n)]
        isempty(unknown) || merge!(edges, ninja_query(src, unknown))
        next = String[]
        for n in batch
            e = get(edges, n, nothing)
            e === nothing && continue
            for group in (e.explicit, e.implicit, e.order_only), x in group
                x in seen && continue
                push!(seen, x)
                push!(next, x)
            end
        end
        batch = next
    end
    return Set{String}(_key(_abs(n, build_dir)) for n in seen)
end

# ============================================================================
# THE NARROWED MANIFEST
# ============================================================================

const MANIFEST_DIR = "CMakeFiles/replibuild_generators"
const MANIFEST_FILE = "generators.ninja"

function _escape_path(p::String)::String
    (occursin('\n', p) || occursin('|', p)) &&
        error("GraphGenerators: a ninja manifest cannot spell the path '$p'")
    return replace(p, '$' => "\$\$", ' ' => "\$ ", ':' => "\$:")
end

function _escape_value(s::String)::String
    occursin('\n', s) && error("GraphGenerators: a step's command spans lines: $s")
    return replace(s, '$' => "\$\$")
end

"""
    narrowed_steps(plan) -> Vector{GeneratorStep}

The steps the narrowed manifest runs: `plan.steps` less the ones the project's
own build runs itself (`plan.project`).
"""
function narrowed_steps(plan::GeneratorPlan)::Vector{GeneratorStep}
    isempty(plan.project) && return plan.steps
    theirs = Set{Vector{String}}(s.outputs for s in plan.project)
    return [s for s in plan.steps if !(s.outputs in theirs)]
end

"""
    generator_manifest(plan) -> String

The ninja manifest that runs `narrowed_steps(plan)`, from the build tree, with
the build's own commands. Every node has one spelling (relative to the build
tree inside it), and a step lists what it declares it reads, plus, as
order-only inputs, the outputs of the steps cmake orders it after and the
project's artifacts it runs or names. A file the project's own build makes
(a need, or the output of one of its own steps) has no edge here: it is there
by the time this runs, or ninja says it is missing.

`names` are outputs of the project's own steps that are no files: a custom
target's own name, which its COMMAND "writes" and never creates (ROOT's
`CMakeFiles/gitinfotxt`, which a dictionary step lists). The project's build
has run that command; here the name is declared with a `phony` edge, ninja's
way of saying a file may be missing, where a step lists it.
"""
function generator_manifest(plan::GeneratorPlan; names::Vector{String} = String[])::String
    bd = plan.build_dir
    sp(p) = _escape_path(_spell(p, bd))
    io = IOBuffer()
    println(io, "# Written and run by RepliBuild.GraphGenerators, from the build tree")
    println(io, "#   ", bd)
    println(io, "# The build's own steps that write the sources RepliBuild compiles, with")
    println(io, "# their own commands, and without the order-only inputs on other targets'")
    println(io, "# artifacts that cmake gives every custom command.")
    println(io, "ninja_required_version = 1.5")
    println(io, "builddir = ", MANIFEST_DIR)
    println(io)
    println(io, "rule step")
    println(io, "  command = \$cmd")
    println(io, "  description = \$desc")
    steps = narrowed_steps(plan)
    # A name the project's build ran and wrote no file for (`names`), which a
    # step here lists: declared, so that ninja does not look for the file.
    listed = Set{String}(_key(x) for s in steps for x in Iterators.flatten((s.inputs, s.after)))
    made_here = Set{String}(_key(o) for s in steps for o in s.outputs)
    for n in unique(names)
        (_key(n) in listed && !(_key(n) in made_here)) || continue
        println(io)
        println(io, "build ", sp(n), ": phony")
    end
    for s in steps
        println(io)
        print(io, "build ", join(map(sp, s.outputs), ' '), ": step")
        isempty(s.inputs) || print(io, ' ', join(map(sp, s.inputs), ' '))
        isempty(s.after) || print(io, " || ", join(map(sp, s.after), ' '))
        println(io)
        println(io, "  cmd = ", _escape_value(s.command))
        println(io, "  desc = ", _escape_value("Generating " *
                                               join([_spell(o, bd) for o in s.outputs], ", ")))
    end
    return String(take!(io))
end

# ============================================================================
# RUNNING
# ============================================================================

function _cmake_cache(path::String)::Dict{String,String}
    out = Dict{String,String}()
    for l in _lines(read(path, String))
        (isempty(l) || startswith(l, '#') || startswith(l, "//")) && continue
        m = match(r"^([^:=]+):[^=]*=(.*)$", l)
        m === nothing || (out[m.captures[1]] = m.captures[2])
    end
    return out
end

"""
    ninja_program(build_dir) -> String

The ninja cmake configured `build_dir` with (`CMAKE_MAKE_PROGRAM`). An error
when the tree is not configured, or not with the `Ninja` generator.
"""
function ninja_program(build_dir::String)::String
    cache = joinpath(build_dir, "CMakeCache.txt")
    isfile(cache) ||
        error("GraphGenerators: $build_dir is not a configured CMake build tree (no CMakeCache.txt)")
    c = _cmake_cache(cache)
    gen = get(c, "CMAKE_GENERATOR", "")
    gen == "Ninja" ||
        error("GraphGenerators: $build_dir was configured with the '$gen' generator. Generated " *
              "sources are produced through Ninja's build graph: configure with -G Ninja.")
    isfile(joinpath(build_dir, "build.ninja")) ||
        error("GraphGenerators: $build_dir has no build.ninja; cmake's generate step did not finish")
    prog = get(c, "CMAKE_MAKE_PROGRAM", "")
    return isempty(prog) ? Tools.tool_path("ninja") : prog
end

# The outputs ninja's build log records, as keys.
function _logged(path::String, build_dir::String)::Set{String}
    out = Set{String}()
    isfile(path) || return out
    for l in _lines(read(path, String))
        (isempty(l) || startswith(l, '#')) && continue
        f = split(l, '\t')
        length(f) >= 4 && push!(out, _key(_abs(f[4], build_dir)))
    end
    return out
end

"""
    run_generators(g; jobs = Sys.CPU_THREADS, use_llvm_env = true, announce = nothing) -> GeneratorRun

Make every source `g` marks `generated` exist, by running the steps of the
project's own build that write them (see the module header). `g.build_dir`
must be configured with `-G Ninja`. A graph with no generated sources needs no
build tree and runs nothing.

What the steps need from a compile or a link of the project (a tool a command
runs, a library a step declares or names: `project_needs`) is made first, by
the project's own build: `ninja <artifacts>` in the build tree, which is
incremental and does nothing when they are up to date. Nothing else of the
project is compiled or linked. `announce(plan)`, when given, is called once
the plan is accepted and before anything runs: that build can take long.

Throws `GeneratorNeedsCompile` (naming the targets) before running anything
when the graph lists as a generated source a file a compile or a link writes,
`GeneratedSourceUnwritten` when no step writes a missing generated source,
`GeneratorNeedFailed` when the project's build cannot make what the steps
need, and `GeneratorStepFailed` when a step fails. `use_llvm_env` runs both in
the toolchain environment, as `SysConfigGen.cmake_probe` configures in it.
"""
function run_generators(g::TargetGraph; jobs::Int = Sys.CPU_THREADS,
                        use_llvm_env::Bool = true, announce = nothing)::GeneratorRun
    build_dir = _dir(g.build_dir)
    if isempty(requested_sources(g))
        empty = GeneratorPlan(build_dir, String[], String[], String[], GeneratorStep[],
                              NeededTarget[], String[])
        return GeneratorRun(empty, GeneratorStep[], "", "")
    end
    ninja = ninja_program(build_dir)
    plan = plan_generators(g, LiveNinja(ninja, build_dir))
    refused = refused_needs(plan)
    isempty(refused) || throw(GeneratorNeedsCompile(build_dir, refused))
    isempty(plan.unwritten) || throw(GeneratedSourceUnwritten(build_dir, plan.unwritten))
    isempty(plan.steps) && return GeneratorRun(plan, GeneratorStep[], "", "")
    announce === nothing || announce(plan)

    # What the steps need from the project's own compiles and links, made by
    # the project's own build. Its ninja decides what is out of date.
    made = project_needs(plan)
    project_output = ""
    if !isempty(made)
        for nodes in _chunks(unique!(String[n.node for n in made]))
            cmd = Cmd(`$ninja -j $jobs $nodes`; dir = build_dir)
            out, code = BuildBridge.run_command(cmd; use_llvm_env = use_llvm_env)
            project_output *= out
            code == 0 || throw(GeneratorNeedFailed(build_dir, made, code, project_output))
        end
    end

    symbolic = symbolic_sources(g)
    check() = begin
        absent = filter(p -> !isfile(p) && !(_key(p) in symbolic), plan.requested)
        isempty(absent) ||
            error("GraphGenerators: the generator steps of $build_dir ran, and these generated ",
                  "sources still do not exist: ", join(absent, ", "))
    end
    if isempty(narrowed_steps(plan))
        check()
        return GeneratorRun(plan, GeneratorStep[], "", "", made, project_output)
    end

    dir = build_dir * "/" * MANIFEST_DIR
    mkpath(dir)
    manifest = dir * "/" * MANIFEST_FILE
    # What the project's own steps ran and left no file for is a name.
    names = String[o for s in plan.project for o in s.outputs if !ispath(o)]
    write(manifest, generator_manifest(plan; names))
    # A fresh log makes every step dirty, so every step runs (module header).
    log = dir * "/.ninja_log"
    rm(log; force = true)
    rm(dir * "/.ninja_deps"; force = true)

    cmd = Cmd(`$ninja -f $(MANIFEST_DIR * "/" * MANIFEST_FILE) -j $jobs`; dir = build_dir)
    output, code = BuildBridge.run_command(cmd; use_llvm_env = use_llvm_env)
    code == 0 || throw(GeneratorStepFailed(manifest, code, output))

    logged = _logged(log, build_dir)
    ran = [s for s in narrowed_steps(plan) if any(o -> _key(o) in logged, s.outputs)]
    check()
    return GeneratorRun(plan, ran, manifest, output, made, project_output)
end

# ============================================================================
# PROJECT TARGETS
# ============================================================================

"""
    project_target_names(g, names) -> Vector{String}

The targets a `[graph] project_targets` list names, by the names the project's
ninja knows them under: each is a target of `g`, by name or File API id. A name
that is no target of `g` is an error naming it, before anything runs.
"""
function project_target_names(g::TargetGraph, names::AbstractVector{<:AbstractString})::Vector{String}
    byname = Set(t.name for t in g.targets)
    byid = Dict(t.id => t.name for t in g.targets)
    bad = [String(n) for n in names if !(n in byname) && !haskey(byid, n)]
    isempty(bad) ||
        error("[graph] project_targets names $(join(repr.(bad), ", ")), which " *
              (length(bad) == 1 ? "is not a target" : "are not targets") *
              " of the project's configured build in $(g.build_dir). Name targets its CMake " *
              "defines (`cmake --build <build dir> --target help` lists them).")
    return unique!(String[n in byname ? String(n) : byid[n] for n in names])
end

"""
    make_project_targets(g, names; jobs = Sys.CPU_THREADS, use_llvm_env = true, announce = nothing) -> String

Make the `[graph] project_targets` `names` with the project's own build:
`ninja <targets>` in its build tree, which builds whatever they depend on and
is incremental. They are what a library reads at run time and no generator step
needs (data files, plugin tables: ROOT's `move_artifacts` copies `etc/plugins`
into the build tree), so they are made where the project's own build puts
them. `announce(targets)`, when given, is called before anything runs.
Returns the build's output; a build that fails is an error with it.
"""
function make_project_targets(g::TargetGraph, names::AbstractVector{<:AbstractString};
                              jobs::Int = Sys.CPU_THREADS, use_llvm_env::Bool = true,
                              announce = nothing)::String
    isempty(names) && return ""
    targets = project_target_names(g, names)
    build_dir = _dir(g.build_dir)
    ninja = ninja_program(build_dir)
    announce === nothing || announce(targets)
    out, code = BuildBridge.run_command(Cmd(`$ninja -j $jobs $targets`; dir = build_dir);
                                        use_llvm_env = use_llvm_env)
    code == 0 || error("GraphGenerators: the project's own build did not make [graph] project_targets " *
                       "$(join(targets, ", ")) in $build_dir (exit $code):\n$out")
    return out
end

end # module GraphGenerators
