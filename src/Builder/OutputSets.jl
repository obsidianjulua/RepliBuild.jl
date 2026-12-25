"""
    OutputSets

A rebuild never leaves a package without a loadable wrapper.

The output directory (`[paths] output`, `julia/`) holds one SET: the library,
its compiled thunks, the metadata, the manifests and the wrapper, which are only
right together. `build` writes half of a set and `wrap` the other half, and a
C++ library can take half an hour between the first file and the last. So when
the directory already holds a wrapper, both write into a directory beside it
and `wrap` moves the finished set into place as its last act:

    .replibuild_cache/julia.next/            the set being written
    .replibuild_cache/julia.next.state       building, built or publishing
    .replibuild_cache/julia.loading/<key>/   hard links to the set being replaced
    julia/                                   what a process loads

What is written there names its FINAL place (`published`).

**Publishing** is one rename per file, the wrapper last. The state file lists
what is to be moved before the first rename, so a process that dies between two
of them is finished by the next `build` or `wrap` (`recover!`).

**A process that is loading a wrapper while the set is replaced** has read the
old text and opens the library seconds later (importing RepliBuild and defining
the module come between), so no rename, however atomic, keeps it from the new
library. The wrapper therefore asks `directory` where its own set is: while a
rebuild is under way, and afterwards for a text that is no longer the one in
the output directory, that is the hard links in `julia.loading`, which nothing
writes to.

Only a project of one C or C++ library, and only where a wrapper is there to
be kept (`stageable`). Graph, Rust and ingest projects, and a first build,
write in place.
"""
module OutputSets

import SHA
import ..ConfigurationManager
import ..ConfigurationManager: RepliBuildConfig, get_output_path, get_library_name,
                               get_module_name, get_cache_path

const HOME = ".replibuild_cache"

"How long the links of a replaced set are kept at least: longer than any load takes."
const LOADING_SECONDS = 600

_beside(output::AbstractString, suffix) = joinpath(dirname(output), HOME, basename(output) * suffix)

"The directory the next set of `output` is written into."
next_dir(output::AbstractString) = _beside(output, ".next")
state_path(output::AbstractString) = _beside(output, ".next.state")
loading_dir(output::AbstractString) = _beside(output, ".loading")

const _NEXT = Regex("^(.*?)([/\\\\])" * replace(HOME, "." => "\\.") * "[/\\\\]([^/\\\\]+)\\.next(?=[/\\\\]|\$)")

"Is `path` in a set that is still being written?"
is_next(path::AbstractString) = occursin(_NEXT, path)

"""
    published(path) -> String

Where a file of a set being written will be once it is published; any other
path as it is. Whatever records an output path asks this first.
"""
published(path::AbstractString) = replace(String(path), _NEXT => s"\1\2\3")

"The output directory a process loads from, whichever of the two `config` names."
function output_dir(config::RepliBuildConfig)::String
    out = published(abspath(get_output_path(config)))
    return length(out) > 1 ? String(rstrip(out, '/')) : out       # `output = "julia/"`
end

_at(config::RepliBuildConfig, dir) = ConfigurationManager.with_output_path(config, String(dir))

"""
    stageable(config) -> Bool

Whether a rebuild of this project writes its set beside the old one: there is a
wrapper to keep, and the output directory is one RepliBuild owns. Not on
Windows, where a library a process has loaded cannot be renamed over.

`REPLIBUILD_REBUILD=inplace` in the environment answers no: for a script that
rebuilds a package and reads its output directory with no `wrap` between.
"""
function stageable(config::RepliBuildConfig)::Bool
    (Sys.iswindows() || get(ENV, "REPLIBUILD_REBUILD", "") == "inplace") && return false
    (config.graph === nothing && config.rust === nothing && config.ingest === nothing) || return false
    out = output_dir(config)
    isfile(joinpath(out, get_module_name(config) * ".jl")) || return false
    islink(out) && return false
    # `output = "."`: the project's own directory.
    startswith(abspath(config.config_file), out * "/") && return false
    home = dirname(next_dir(out))
    mkpath(home)
    return stat(home).device == stat(out).device
end

# =============================================================================
# The state file
# =============================================================================

# Line 1 the state, line 2 whether the output directory is to hold this set and
# nothing else (a `clean` build), then, when publishing, the set's entries.
function _write_state(output, state::Symbol, clean::Bool, entries = String[])
    path = state_path(output)
    mkpath(dirname(path))
    write(path * ".tmp", join([string(state), clean ? "clean" : "keep", entries...], "\n"))
    Base.rename(path * ".tmp", path)
    return nothing
end

function _read_state(output)
    path = state_path(output)
    isfile(path) || return (state = :none, clean = false, entries = String[])
    lines = split(read(path, String), '\n')
    return (state = Symbol(lines[1]), clean = get(lines, 2, "keep") == "clean",
            entries = String[l for l in lines[3:end] if !isempty(l)])
end

"Forget a set that was not published."
function discard!(config::RepliBuildConfig)
    out = output_dir(config)
    rm(state_path(out); force = true)
    rm(next_dir(out); recursive = true, force = true)
    return nothing
end

"Remove everything kept beside `output`: what an explicit `clean` does."
function forget!(output::AbstractString)
    foreach(p -> rm(p; recursive = true, force = true),
            (state_path(output), next_dir(output), loading_dir(output)))
end

"""
    pending(config) -> Bool

A build has finished and waits for `wrap` to give it its wrapper.
"""
function pending(config::RepliBuildConfig)::Bool
    out = output_dir(config)
    return _read_state(out).state === :built && isfile(joinpath(next_dir(out), get_library_name(config)))
end

"What `build` and `info` say of a set that waits: where the new files are, and where the old."
waiting_notice(output::AbstractString) =
    "the new library and compilation_metadata.json wait for wrap() in $(next_dir(output)); " *
    "until then $output keeps the previous ones"

"`config` with the waiting set as its output directory."
at_next(config::RepliBuildConfig) = _at(config, next_dir(output_dir(config)))

# =============================================================================
# Writing a set
# =============================================================================

"""
    start!(config; clean = false) -> RepliBuildConfig

Begin a new, empty set. The one in place is linked first (`_link_loading!`),
for the processes that are loading it when it is replaced.
"""
function start!(config::RepliBuildConfig; clean::Bool = false)::RepliBuildConfig
    discard!(config)
    _link_loading!(config)
    out = output_dir(config)
    _write_state(out, :building, clean)
    mkpath(next_dir(out))
    return at_next(config)
end

"The build half is complete. Before the project-hash marker, which names it."
function built!(config::RepliBuildConfig)
    out = output_dir(config)
    _write_state(out, :built, _read_state(out).clean)
end

"A build that failed: its half-written set goes, one that waited for `wrap` stays."
function abandon!(config::RepliBuildConfig)
    _read_state(output_dir(config)).state === :building && discard!(config)
    return nothing
end

# What `build` and `wrap` write into an output directory. Anything else there
# is somebody else's.
function _set_names(config::RepliBuildConfig)::Vector{String}
    lib = get_library_name(config)
    stem = splitext(lib)[1]
    project = config.project.name
    wrapper = get_module_name(config) * ".jl"
    return unique!([lib, stem * "_thunks" * splitext(lib)[2],
                    stem * "_thunks_lto.ll", stem * "_thunks_lto.bc",
                    project * "_lto.ll", project * "_lto.bc", "slices",
                    "compilation_metadata.json", "thunk_manifest.json",
                    "type_manifest.json", "type_imports.json",
                    wrapper * ".prev", wrapper])
end

"""
    seed_wrap!(config; all)

Copy into the set being written what `wrap` reads of the one in place: the
wrapper, which it compares its own with (`<Module>.jl.prev`; not after a clean
build, whose output holds nothing of the last), and with `all` the library and everything a build wrote, for a wrap with no build before it.
Copies, never links: `wrap` writes some of these files in place.
"""
function seed_wrap!(config::RepliBuildConfig; all::Bool)
    out = output_dir(config)
    next = next_dir(out)
    wrapper = get_module_name(config) * ".jl"
    !all && _read_state(out).clean && return nothing
    for name in (all ? _set_names(config) : [wrapper * ".prev", wrapper])
        ispath(joinpath(out, name)) || continue
        cp(joinpath(out, name), joinpath(next, name); force = true)
    end
end

# =============================================================================
# Publishing
# =============================================================================

"""
    publish!(config)

Move the finished set into the output directory, the wrapper last, and remove
what of the replaced set it does not have. A `clean` build's set is all the
directory holds afterwards.
"""
function publish!(config::RepliBuildConfig)
    out = output_dir(config)
    _write_state(out, :publishing, _read_state(out).clean, readdir(next_dir(out)))
    _finish_publishing!(config)
end

"""
    recover!(config)

Finish a publication another process began and did not end. Every other state
is left for `build` and `wrap` to judge.
"""
function recover!(config::RepliBuildConfig)
    _read_state(output_dir(config)).state === :publishing && _finish_publishing!(config)
    return nothing
end

function _finish_publishing!(config::RepliBuildConfig)
    out = output_dir(config)
    next = next_dir(out)
    s = _read_state(out)
    mkpath(out)
    for name in sort(s.entries; by = n -> endswith(n, ".jl"))
        from = joinpath(next, name)
        ispath(from) || continue                       # moved before a crash
        to = joinpath(out, name)
        # A directory cannot be renamed over one that has files.
        isdir(to) && !islink(to) && rm(to; recursive = true)
        Base.rename(from, to)
    end
    for name in (s.clean ? readdir(out) : _set_names(config))
        name in s.entries || rm(joinpath(out, name); recursive = true, force = true)
    end
    # The marker said "built, and waiting": it is in place now.
    marker = joinpath(get_cache_path(config), "project_hash")
    if isfile(marker)
        text = read(marker, String)
        if endswith(text, WAITING)
            write(marker * ".tmp", chopsuffix(text, WAITING))
            Base.rename(marker * ".tmp", marker)
        end
    end
    discard!(config)
end

"""
What a project-hash marker ends with while the set it names waits for `wrap`.
Without it a waiting set that was deleted would leave a marker saying the
library in the output directory, the one before, had been built.
"""
const WAITING = "\nwaiting for wrap"

# =============================================================================
# Loading while a set is replaced
# =============================================================================

const _LOOKUP = "OutputSets.directory(@__DIR__, \""

"What a generated wrapper resolves its library against. `with_key` fills the key in."
const LOOKUP = "RepliBuild." * _LOOKUP * "\")"

"""
    with_key(text, output_file) -> String

A wrapper's text as it is written: naming the published paths, and with the key
of its set in its lookup. The key is a digest of the text without what differs
between two wraps of one library: the clock, and where the project is.
"""
function with_key(text::AbstractString, output_file::AbstractString)::String
    file = abspath(output_file)
    is_next(file) && (text = replace(text, dirname(file) => published(dirname(file))))
    occursin(LOOKUP, text) || return String(text)
    same = replace(text, r"^# Generated: .*$"m => "", r"\"generated_at\" => \"[^\"]*\"" => "",
                   dirname(dirname(published(file))) => "")
    key = bytes2hex(SHA.sha256(same))[1:16]
    return replace(text, LOOKUP => "RepliBuild." * _LOOKUP * key * "\")"; count = 1)
end

# The key of the wrapper at `path`, or "" for one that has none.
function _key_of(path::AbstractString)::String
    isfile(path) || return ""
    # The lookup is in the header, and a wrapper can be tens of megabytes.
    head = open(io -> String(read(io, 16384)), path)
    m = match(Regex("\\Q" * _LOOKUP * "\\E([0-9a-f]+)\""), head)
    return m === nothing ? "" : String(m.captures[1])
end

"""
    directory(dir, key) -> String

The directory whose files belong to the wrapper with `key` that is being loaded
from `dir`: `dir`, except while that set is being replaced or once it has been.
Then it is the links `start!` made, if this wrapper's are there.

The order of the questions is what makes this safe. The set being written is
gone only after the wrapper in `dir` is the new one, so a process that sees no
such set and still finds its own text in `dir` began before the rebuild did.

A precompile worker gets `dir`: the path goes into the image, which outlives
the links.
"""
function directory(dir::AbstractString, key::AbstractString)::String
    (isempty(key) || ccall(:jl_generating_output, Cint, ()) == 1) && return String(dir)
    try
        out = realpath(dir)
        links = joinpath(loading_dir(out), key)
        isdir(links) || return String(dir)
        isdir(next_dir(out)) && return links
        any(f -> endswith(f, ".jl") && _key_of(joinpath(out, f)) == key, readdir(out)) || return links
    catch e
        e isa Union{Base.IOError,SystemError} || rethrow()
    end
    return String(dir)
end

# Hard links to the files of the set in place, under its wrapper's key.
function _link_loading!(config::RepliBuildConfig)
    out = output_dir(config)
    root = loading_dir(out)
    if isdir(root)
        for name in readdir(root)
            p = joinpath(root, name)
            time() - mtime(p) > LOADING_SECONDS && rm(p; recursive = true, force = true)
        end
    end
    key = _key_of(joinpath(out, get_module_name(config) * ".jl"))
    isempty(key) && return nothing                    # written before wrappers asked
    links = joinpath(root, key)
    partial = links * ".partial"
    rm(partial; recursive = true, force = true)
    mkpath(partial)
    names = filter(n -> isfile(joinpath(out, n)) && !occursin(".jl", n), _set_names(config))
    for name in names
        from = realpath(joinpath(out, name))
        try
            Base.hardlink(from, joinpath(partial, name))
        catch
            cp(from, joinpath(partial, name))         # a file system without links
        end
    end
    if isdir(links)
        # The same text wrapped before: a process may be using these names. (The
        # renames also move the directory's time, which its age is read from.)
        foreach(n -> Base.rename(joinpath(partial, n), joinpath(links, n)), names)
        rm(partial; recursive = true, force = true)
    else
        Base.rename(partial, links)
    end
    return nothing
end

end # module OutputSets
