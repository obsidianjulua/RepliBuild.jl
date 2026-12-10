# Builder/GraphRunTree.jl — a run tree: the project's build tree, with the
# libraries RepliBuild built in place of the project's own.
#
# A library may find files by its own location at run time: dladdr, then
# realpath, then a path relative to its directory. CERN ROOT finds its whole
# tree that way, from where libCore is: `lib/*.pcm`, `../etc`, `../include`,
# and the libraries it opens by name, libCling among them. The project's own
# build tree is a layout where those paths hold, because the project runs from
# it (ROOT marks its build tree with `lib/root-build-tree-marker`). A graph
# library sits at `<output>/<target>/lib/`, where they do not.
#
# So a run tree mirrors the build tree: every top-level directory is a symlink
# into it, except the directories on the way to a library RepliBuild built,
# which are real directories whose files are hard links of the build tree's
# (symlinks where the filesystem refuses) and whose subdirectories are
# symlinks. Each library RepliBuild built is a HARD LINK of
# RepliBuild's file at the place the project's build gives its artifact:
#
#   - a symlink would not do: realpath follows it back to `<target>/lib/`;
#   - a copy would not do: the dynamic loader keeps one copy of a library per
#     FILE (device and inode), whatever path opens it, and a copy is a second
#     file, so the process would hold two copies of the library, each with its
#     own globals. A hard link is the same file under a second name.
#
# The process must know the library by its run-tree name first: the loader
# reports the name of the first open (`dl_iterate_phdr`, `dladdr`), and every
# later open of the same file, by any path, is that one. `preload_text` is the
# code that does it, before any wrapper's `__init__` opens its library.
#
# Files the libraries write at run time (ROOT builds a missing module into its
# `lib/`) land in the run tree's real directories, not the build tree's.
#
# Linux only, and silent elsewhere (`lay_out_graph` places nothing): Windows
# needs privileges to make a symlink, its loader tells DLLs apart by name, not
# by file, and a graph library there is preloaded by another mechanism
# (`_link_dir_preload_snippet`).

module GraphRunTree

using TOML
import ..BuildGraph

export lay_out, lay_out_graph, preload_text, relink!

"""
    lay_out_graph(out_dir, g[, libraries]) -> Vector{Pair{String,String}}

Lay out `<out_dir>/run`, the run tree of a built graph project: each library
is placed where `g` (the project's configured graph) puts its target's
artifact. `libraries` are `target id => library path relative to out_dir`, in
load order; without it they are read from the graph manifest in `out_dir`
(`graph.toml`). Returns, in that order, each library's run path `=>` its own
path, both relative to `out_dir` (as the graph module and the registry spell
them).

A library whose target has no artifact of its file name in `g` is an error.
Off Linux it does nothing and returns no pairs (module header).
"""
function lay_out_graph(out_dir::AbstractString, g::BuildGraph.TargetGraph)::Vector{Pair{String,String}}
    Sys.islinux() || return Pair{String,String}[]
    m = TOML.parsefile(joinpath(abspath(out_dir), "graph.toml"))
    return lay_out_graph(out_dir, g, [String(lib["id"]) => String(lib["library"]) for lib in m["libraries"]])
end

function lay_out_graph(out_dir::AbstractString, g::BuildGraph.TargetGraph,
                       libraries::AbstractVector{<:Pair{<:AbstractString,<:AbstractString}})::Vector{Pair{String,String}}
    Sys.islinux() || return Pair{String,String}[]
    out_dir = abspath(out_dir)
    byid = Dict(t.id => t for t in g.targets)
    bld = abspath(g.build_dir)
    placed = Pair{String,String}[]
    own = String[]
    for (id, lib) in libraries
        t = get(byid, id, nothing)
        t === nothing && error("GraphRunTree: target $id is not in the configured graph")
        name = basename(lib)
        arts = [a for a in t.artifacts if basename(a) == name]
        isempty(arts) && error("GraphRunTree: the project's build gives $(t.name) no artifact named $name")
        push!(placed, relpath(abspath(first(arts)), bld) => joinpath(out_dir, lib))
        push!(own, replace(String(lib), '\\' => '/'))
    end
    run = lay_out(joinpath(out_dir, "run"), bld, placed)
    return [replace(relpath(r, out_dir), '\\' => '/') => o for (r, o) in zip(run, own)]
end

"""
    lay_out(run_dir, build_dir, placed) -> Vector{String}

Make `run_dir` a run tree of `build_dir` (module header): `placed` pairs an
artifact path relative to `build_dir` (where the project's build puts a
library) with RepliBuild's file for it. Returns the path of each placed library
in the run tree, in the order given.

`run_dir` is RepliBuild's own: it is removed and made again. An artifact path
that leaves `build_dir`, two libraries at one place, a library that does not
exist, or a hard link the filesystem refuses (another device) is an error
naming it, and nothing is placed by halves: a copy in its stead would be a
second copy of the library in the process.
"""
function lay_out(run_dir::AbstractString, build_dir::AbstractString,
                 placed::AbstractVector{<:Pair{<:AbstractString,<:AbstractString}})::Vector{String}
    Sys.islinux() || error("GraphRunTree: a run tree is laid out on Linux only")
    run_dir, build_dir = abspath(run_dir), abspath(build_dir)
    isdir(build_dir) || error("GraphRunTree: no build tree at $build_dir")
    places = Dict{String,String}()
    order = String[]
    for (rel, lib) in placed
        r = _relative(rel)
        r === nothing && error("GraphRunTree: the artifact path '$rel' is not inside the build tree")
        haskey(places, r) && error("GraphRunTree: two libraries are placed at '$r'")
        isfile(lib) || error("GraphRunTree: no library at $lib (placed at '$r')")
        places[r] = abspath(lib)
        push!(order, r)
    end
    # Every directory on the way to a placed library is real; everything else
    # the build tree has is a symlink to it.
    real = Set{String}([""])
    for r in order
        d = dirname(r)
        while d != ""
            push!(real, d)
            d = dirname(d)
        end
    end
    rm(run_dir; recursive = true, force = true)
    _mirror!(run_dir, build_dir, "", real, places)
    out = String[]
    for r in order
        dst = joinpath(run_dir, r)
        mkpath(dirname(dst))
        try
            hardlink(places[r], dst)
        catch e
            rm(run_dir; recursive = true, force = true)
            error("GraphRunTree: cannot hard-link $(places[r]) to $dst " *
                  "($(sprint(showerror, e))). The run tree must be on the same " *
                  "filesystem as the libraries: a copy would load a second copy of the library.")
        end
        push!(out, dst)
    end
    return out
end

# A path relative to the build tree, `/`-separated with no `.` or `..` left, or
# `nothing` for one that leaves it.
function _relative(rel::AbstractString)
    isabspath(rel) && return nothing
    parts = String[]
    for p in split(replace(String(rel), '\\' => '/'), '/')
        (isempty(p) || p == ".") && continue
        if p == ".."
            isempty(parts) && return nothing
            pop!(parts)
        else
            push!(parts, p)
        end
    end
    isempty(parts) && return nothing
    return join(parts, "/")
end

function _mirror!(run_dir, build_dir, rel, real, places)
    src = rel == "" ? build_dir : joinpath(build_dir, rel)
    dst = rel == "" ? run_dir : joinpath(run_dir, rel)
    mkpath(dst)
    isdir(src) || return
    for e in readdir(src)
        r = rel == "" ? e : rel * "/" * e
        s = joinpath(src, e)
        if r in real
            _mirror!(run_dir, build_dir, r, real, places)
        elseif haskey(places, r)
            continue
        elseif islink(s) && !isabspath(readlink(s)) &&
               _relative((rel == "" ? "" : rel * "/") * readlink(s)) !== nothing
            # The same relative link, so it resolves inside the run tree: a
            # versioned library's `libfoo.so.1 -> libfoo.so.1.2.3` then names
            # the placed library, never the project's copy of it.
            symlink(readlink(s), joinpath(dst, e))
        elseif isfile(s) && !islink(s) && _hardlink(s, joinpath(dst, e))
            # A file beside a placed library is the same file, not a link to
            # it: a library that resolves the paths it reads finds them in the
            # run tree (ROOT keys a module's embedded dictionary data by the
            # module file's real directory, then looks beside the library).
        else
            symlink(s, joinpath(dst, e))
        end
    end
end

# A hard link of `src` at `dst`; `false` where the filesystem refuses one (the
# entry is then a symlink: only a library has to be the same file).
function _hardlink(src::AbstractString, dst::AbstractString)::Bool
    try
        hardlink(src, dst)
        return true
    catch
        return false
    end
end

"""
    relink!(dir, pairs)

Make each `run => library` of `pairs` (paths relative to `dir`) one file
again after `dir` was copied: a copy of a directory copies each name of a hard
link as a file of its own. Errors as `lay_out` does when the filesystem
refuses.
"""
function relink!(dir::AbstractString, pairs::AbstractVector{<:Pair{<:AbstractString,<:AbstractString}})
    for (run, lib) in pairs
        dst, src = joinpath(dir, run), joinpath(dir, lib)
        isfile(src) || error("GraphRunTree: no library at $src")
        rm(dst; force = true)
        mkpath(dirname(dst))
        hardlink(src, dst)
    end
    return nothing
end

"""
    preload_text(pairs) -> String

Julia code, for the top of a graph module before its first library wrapper:
a submodule whose `__init__` opens each library through the run tree first
(module header). `pairs` are `run path => the library's own path`, relative to
the graph module's directory, in load order, as `lay_out_graph` returns them.
A submodule's `__init__` runs before those of the modules defined after it.

Before it opens anything it checks that each run path is still the library's
own file: a library linked again after the run tree was laid out is a new file,
and opening the old one would put two copies of the library in the process.
That is an error saying to build again.
"""
function preload_text(pairs::AbstractVector{<:Pair{<:AbstractString,<:AbstractString}})::String
    isempty(pairs) && return ""
    io = IOBuffer()
    print(io, """
        # Each library is opened first through its place in the run tree (the
        # project's build tree with these libraries in it), so that a library
        # which finds files by its own location finds the project's.
        module _RunTree
        const LIBRARIES = Pair{String,String}[
        """)
    spell(p) = repr(replace(String(p), '\\' => '/'))
    for (r, own) in pairs
        println(io, "    ", spell(r), " => ", spell(own), ",")
    end
    print(io, """
        ]
        function __init__()
            dir = Base.@__DIR__
            for (r, own) in LIBRARIES
                run, lib = Base.joinpath(dir, r), Base.joinpath(dir, own)
                Base.isfile(run) && Base.isfile(lib) && Base.stat(run).inode == Base.stat(lib).inode ||
                    Base.error("the run tree's ", r, " is not the library ", own,
                               ": the library was linked again after the run tree was laid out. ",
                               "Run RepliBuild.build on the project again.")
            end
            for (r, _) in LIBRARIES
                Base.Libc.Libdl.dlopen(Base.joinpath(dir, r))
            end
        end
        end # module _RunTree

        """)
    return String(take!(io))
end

end # module GraphRunTree
