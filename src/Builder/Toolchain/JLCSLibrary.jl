# JLCSLibrary.jl — where libJLCS, the dialect library, comes from.
#
# Three sources:
#
#   * a LOCAL BUILD, src/mlir/build/libJLCS.<dlext>, from src/mlir/build.sh
#     against the system LLVM/MLIR (what `Pkg.build` makes when it can);
#   * JLCS_jll, a registered binary package of the same build (LLVM and MLIR
#     linked in), WHEN THE ENVIRONMENT HAS ONE. It is not a dependency of
#     RepliBuild: a user who adds it gets its library, on the hosts it has one
#     for (x86-64 and AArch64 Linux, glibc and musl), and everyone else gets
#     the artifact as before;
#   * the ARTIFACT `JLCS` in Artifacts.toml: a release of this repository
#     (deps/jlcs_jll/build_tarballs.jl). Lazy: downloaded the first time it is
#     needed. A dialect change is released here, and only here.
#
# A local build wins when it exists: it is what someone working on the dialect
# just built. Then an installed JLCS_jll, when it is this RepliBuild's dialect,
# not older than this checkout's own JLCS_VERSION (so never older than the
# library the artifact names, with nothing to bump), and has a library for
# this host. Then the artifact. A JLL that fails any of those is passed over,
# never an error. On musl, which has no artifact, an older JLL therefore
# means no prebuilt library, as with none: the price of never running an
# older library without a word.
# `REPLIBUILD_JLCS` overrides the order: `local`, `jll` or `artifact` forces
# one source, anything else is the path of a library to use as given.
#
# Which dialect a JLL is, is read from its version, without opening it: the
# JLL's version is the dialect's JLCS_VERSION, whose major CMake holds equal to
# ABI_VERSION. The library itself is still asked before it is used, like the
# library of every other source (`verify_abi!`).
#
# JLCS_jll is never `import`ed. Its `__init__` opens its library, so loading it
# would put a libJLCS into the process before anything asked for one, and
# beside a local build when there is one: two copies are two exception
# buffers. RepliBuild finds the package as `using JLCS_jll` would
# (`Base.locate_package`) and reads its Artifacts.toml, which is all the JLL's
# own module reads.
#
# The answer is decided at run time, never baked into the precompile cache: a
# depot can move, and a local build can appear after the package was
# precompiled. Once a library has been found the answer is kept for the
# process, since only one libJLCS may ever be loaded in it (two copies are two
# exception buffers; see JITManager.open_thunks_library).

module JLCSLibrary

import ..SRC_DIR
import ..LibraryOpen
import Artifacts, LazyArtifacts, Libdl, TOML
import Zlib_jll, Zstd_jll

const LOCAL_PATH = joinpath(SRC_DIR, "mlir", "build", "libJLCS." * Libdl.dlext)

# The dialect ABI this RepliBuild generates for and calls: the same file
# libJLCS is compiled with (src/mlir/CMakeLists.txt), so a local build from
# this checkout always agrees. A library from anywhere else (the artifact, a
# JLL, a build left over from an older checkout) is asked before it is used.
const ABI_VERSION_FILE = joinpath(SRC_DIR, "mlir", "ABI_VERSION")
include_dependency(ABI_VERSION_FILE)
const ABI_VERSION = parse(Int, strip(read(ABI_VERSION_FILE, String)))
const ARTIFACTS_TOML = joinpath(dirname(SRC_DIR), "Artifacts.toml")
const ARTIFACT_NAME = "JLCS"

# JLCS_jll's package id (its registered UUID and name), looked up only where
# the environment has the package: it is not a dependency. And the name its
# Artifacts.toml gives the library: the recipe's name, as for every JLL.
const JLL = Base.PkgId(Base.UUID("877f45f3-a578-51da-9d5b-2639a44f69e1"), "JLCS_jll")
const JLL_ARTIFACT_NAME = "JLCS"

# The oldest JLCS_jll taken: this checkout's own dialect version, the file
# CMake builds the library's version from and every release bumps. A JLL is
# then never older than the library RepliBuild itself names, and there is no
# separate floor to remember to move (a JLL left behind by a release with a
# fix, the 3.0.1 register-slot case, is passed over). deps/build.jl reads the
# same file. There is no compat entry: JLCS_jll is not a dependency.
const DIALECT_VERSION_FILE = joinpath(SRC_DIR, "mlir", "JLCS_VERSION")
include_dependency(DIALECT_VERSION_FILE)
const DIALECT_VERSION = VersionNumber(strip(read(DIALECT_VERSION_FILE, String)))

# What either prebuilt source says on a host it has no library for. One text,
# so a host neither has (Windows) is told once.
const NO_PLATFORM = "no prebuilt libJLCS for this platform"
# An environment with no JLCS_jll is the usual case, not a reason to report.
const JLL_NOT_INSTALLED = "JLCS_jll is not installed in this environment"

"""
Where libJLCS is. `source` is `:override`, `:local`, `:jll`, `:artifact`, or
`:missing` (then `path` is the local build's, the place an error should name).
`note` says why a prebuilt library was passed over, for the doctor and for
`check_library`.
"""
struct Location
    path::String
    source::Symbol
    note::String
end

const _FOUND = Ref{Union{Nothing, Location}}(nothing)
const _LOCK = ReentrantLock()
# Why a download failed, per Artifacts.toml: one attempt per source per
# process. Every Tier 2 call asks, and a machine that is offline would
# otherwise wait on the network each time.
const _DOWNLOAD_FAILED = Dict{String, String}()

function _mode()
    v = strip(get(ENV, "REPLIBUILD_JLCS", ""))
    isempty(v) && return (:auto, "")
    lowercase(v) in ("local", "jll", "artifact") && return (Symbol(lowercase(v)), "")
    return (:path, String(v))
end

# The tree hash `toml` names under `name` for this host, or `nothing`.
function _artifact_hash(name::AbstractString, toml::AbstractString)
    isfile(toml) || return nothing
    return try
        Artifacts.artifact_hash(name, toml)
    catch
        nothing
    end
end

"The artifact's tree hash for this host, or `nothing` when Artifacts.toml has none."
artifact_hash() = _artifact_hash(ARTIFACT_NAME, ARTIFACTS_TOML)

# The library inside an installed artifact directory.
function _artifact_library(dir::AbstractString)::Union{String, Nothing}
    for sub in ("lib", "bin")
        p = joinpath(dir, sub, "libJLCS." * Libdl.dlext)
        isfile(p) && return p
    end
    return nothing
end

# The library in the artifact `toml` names `name` with tree hash `hash`, as
# `source`. With `install = false` nothing is downloaded: an artifact that is
# not on disk is `:missing` with a note saying so. `what` names the source in
# those notes.
function _installed(toml::AbstractString, name::AbstractString, hash, source::Symbol,
                    what::AbstractString; install::Bool)::Location
    if !Artifacts.artifact_exists(hash)
        install ||
            return Location(LOCAL_PATH, :missing, "$what is available and not yet downloaded")
        failed = get(_DOWNLOAD_FAILED, toml, nothing)
        failed === nothing || return Location(LOCAL_PATH, :missing, failed)
        try
            LazyArtifacts.ensure_artifact_installed(name, toml)
        catch e
            why = "$what could not be downloaded: " * first(split(sprint(showerror, e), '\n'))
            _DOWNLOAD_FAILED[toml] = why
            return Location(LOCAL_PATH, :missing, why)
        end
    end
    lib = _artifact_library(Artifacts.artifact_path(hash))
    lib === nothing &&
        return Location(LOCAL_PATH, :missing, "$what holds no libJLCS." * Libdl.dlext)
    return Location(lib, source, "")
end

"""
    artifact_location(; install) -> Location

The artifact's library. With `install = false` nothing is downloaded: an
artifact that exists for this host but is not on disk is `:missing` with a
note saying so.
"""
function artifact_location(; install::Bool)::Location
    hash = artifact_hash()
    hash === nothing && return Location(LOCAL_PATH, :missing, NO_PLATFORM)
    return _installed(ARTIFACTS_TOML, ARTIFACT_NAME, hash, :artifact, "the prebuilt libJLCS"; install)
end

"""
    jll_root() -> Union{String,Nothing}

The directory Pkg installed JLCS_jll in, found the way `using JLCS_jll` would
find it, without loading it. `nothing` when this environment has none.
"""
function jll_root()::Union{String, Nothing}
    entry = try
        Base.locate_package(JLL)
    catch
        nothing
    end
    entry === nothing && return nothing
    return dirname(dirname(entry))
end

"The version of the JLCS_jll installed at `root`, from its Project.toml."
function jll_version(root::Union{AbstractString, Nothing} = jll_root())::Union{VersionNumber, Nothing}
    root === nothing && return nothing
    return try
        VersionNumber(TOML.parsefile(joinpath(root, "Project.toml"))["version"])
    catch
        nothing
    end
end

# Why the JLCS_jll of version `v` is not taken, or `nothing`: another dialect
# ABI (its major version), or older than `floor` (DIALECT_VERSION). The build
# number does not count: 3.0.2+0 is 3.0.2.
function _jll_version_refusal(v::VersionNumber, expected::Int, floor::VersionNumber)::Union{String, Nothing}
    v.major == expected ||
        return "JLCS_jll $v is dialect ABI $(v.major), and this RepliBuild speaks dialect ABI $expected"
    VersionNumber(v.major, v.minor, v.patch) < floor &&
        return "JLCS_jll $v is older than $floor, this RepliBuild's own dialect version"
    return nothing
end

"""
    jll_location(; install, root = jll_root(), expected = ABI_VERSION, floor = DIALECT_VERSION) -> Location

The installed JLCS_jll's library, when the JLL is dialect ABI `expected` (its
major version), not older than `floor`, and has a library for this host. Any
other JLL, and an environment with none, is `:missing` with a note: passed
over, never an error. With `install = false` nothing is downloaded.
"""
function jll_location(; install::Bool, root::Union{AbstractString, Nothing} = jll_root(),
                      expected::Int = ABI_VERSION, floor::VersionNumber = DIALECT_VERSION)::Location
    root === nothing && return Location(LOCAL_PATH, :missing, JLL_NOT_INSTALLED)
    v = jll_version(root)
    v === nothing &&
        return Location(LOCAL_PATH, :missing, "the version of the JLCS_jll at $root could not be read")
    refused = _jll_version_refusal(v, expected, floor)
    refused === nothing || return Location(LOCAL_PATH, :missing, refused)
    toml = joinpath(root, "Artifacts.toml")
    hash = _artifact_hash(JLL_ARTIFACT_NAME, toml)
    hash === nothing && return Location(LOCAL_PATH, :missing, NO_PLATFORM)
    return _installed(toml, JLL_ARTIFACT_NAME, hash, :jll, "JLCS_jll $v's library"; install)
end

"""
    prebuilt_for_host() -> Bool

Whether a prebuilt libJLCS of this dialect exists for this host, on disk or
not: an installed JLL's, or the artifact's. Reads only TOML files.
"""
function prebuilt_for_host()::Bool
    artifact_hash() === nothing || return true
    root = jll_root()
    v = jll_version(root)
    return v !== nothing && _jll_version_refusal(v, ABI_VERSION, DIALECT_VERSION) === nothing &&
           _artifact_hash(JLL_ARTIFACT_NAME, joinpath(root, "Artifacts.toml")) !== nothing
end

# Why neither prebuilt source gave a library, each reason once. An
# environment with no JLCS_jll is not a reason.
_missing_note(notes::AbstractString...) =
    join(unique(filter(n -> !isempty(n) && n != JLL_NOT_INSTALLED, collect(String, notes))), "; ")

# The order, with its inputs passed in: `jll` and `artifact` are called only
# when they are the source the mode and the sources before them leave, since
# asking can download.
function _decide(mode::Symbol, given::AbstractString, local_path::AbstractString,
                 jll::Function, artifact::Function)::Location
    if mode === :path
        return isfile(given) ? Location(given, :override, "") :
               Location(given, :missing, "REPLIBUILD_JLCS names a file that does not exist")
    elseif mode === :local
        return Location(local_path, isfile(local_path) ? :local : :missing, "")
    elseif mode === :jll
        return jll()
    elseif mode === :artifact
        return artifact()
    end
    isfile(local_path) && return Location(local_path, :local, "")
    j = jll()
    j.source === :missing || return j
    a = artifact()
    a.source === :missing || return a
    return Location(a.path, :missing, _missing_note(j.note, a.note))
end

"""
    locate(; install = true) -> Location

Where libJLCS is, by the order in this file's header. `install = false` is for
probes (the doctor, a test's prerequisite check): it never downloads.
"""
function locate(; install::Bool = true)::Location
    lock(_LOCK) do
        _FOUND[] === nothing || return _FOUND[]
        mode, given = _mode()
        loc = _decide(mode, given, LOCAL_PATH,
                      () -> jll_location(; install), () -> artifact_location(; install))
        loc.source === :missing && return loc
        # Before anything opens the file, by `ccall` or by path.
        loc.source in (:jll, :artifact) && _preload_artifact_dependencies()
        return _FOUND[] = loc
    end
end

"""
    path(; install = true) -> String

The path of libJLCS, or of the local build when there is none anywhere. With
`install = true` (a caller about to use the library) one that speaks another
dialect ABI is an error here, before anything opens it; a probe
(`install = false`) gets the path and asks `abi_problem` itself.
"""
function path(; install::Bool = true)::String
    loc = locate(; install)
    install && verify_abi!(loc)
    return loc.path
end

# SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX: the loader reports a bad
# image to the caller instead of to the screen.
const _SEM_NO_ERROR_BOX = UInt32(0x8001)

"""
    dlopen_quiet(path, flags) -> handle or `nothing`

`Libdl.dlopen(path, flags; throw_error = false)` for a file that may not be a
library at all: a probe's open, which must come back with an answer.

On Windows the loader raises a hard error for a file that is not an image
(`STATUS_INVALID_IMAGE_NOT_MZ`), and a process with the system's default error
mode, which is what a process started by Julia has, shows it as a modal
"Bad Image" box and waits for a click. On a machine with nobody at it the
probe never returns: the dev suite's `test_jlcs_abi_live.jl` sat there until
its runner killed it, and the doctor or `Pkg.build` would on a truncated
`libJLCS.dll`. The thread's error mode is set for the open and put back.
"""
function dlopen_quiet(path::AbstractString, flags::Integer)
    Sys.iswindows() || return Libdl.dlopen(path, flags; throw_error = false)
    old = Ref{UInt32}(0)
    set = ccall((:SetThreadErrorMode, "kernel32"), Cint, (UInt32, Ref{UInt32}), _SEM_NO_ERROR_BOX, old) != 0
    try
        return Libdl.dlopen(path, flags; throw_error = false)
    finally
        set && ccall((:SetThreadErrorMode, "kernel32"), Cint, (UInt32, Ptr{UInt32}), old[], C_NULL)
    end
end

"""
    library_abi_version(path) -> Union{Int,Nothing}

What the libJLCS at `path` reports as its dialect ABI version: `0` for one
that loads and has no `jlcs_abi_version` (built before the check existed),
`nothing` for one that does not load at all, which is the loader's story to
tell and not a version.
"""
function library_abi_version(path::AbstractString)::Union{Int, Nothing}
    # The first open of a library decides how its symbols bind, and libJLCS is
    # opened as a wrapped library is: it frees what the C++ runtime allocated.
    h = dlopen_quiet(path, LibraryOpen.flags(:own))
    h === nothing && return nothing
    f = Libdl.dlsym(h, :jlcs_abi_version; throw_error = false)
    return f === nothing ? 0 : Int(ccall(f, Cint, ()))
end

"""
    abi_problem(loc) -> Union{String,Nothing}

Why the library at `loc` must not be used, or `nothing`. The generator's IR
and the calls into the C API are for dialect ABI `ABI_VERSION` exactly; with
any other, the failure is a wrong call at run time, not an error.
"""
function abi_problem(loc::Location; expected::Int = ABI_VERSION,
                     got::Union{Int, Nothing} = loc.source === :missing ? nothing :
                                                library_abi_version(loc.path))::Union{String, Nothing}
    loc.source === :missing && return nothing
    (got === nothing || got == expected) && return nothing
    said = got == 0 ? "has no dialect ABI version (it was built before RepliBuild checked one)" :
                      "speaks dialect ABI $got"
    fix = if loc.source === :local
        "Rebuild it from this checkout: cd \"$(dirname(dirname(loc.path)))\" && ./build.sh " *
        "(or Pkg.build(\"RepliBuild\")). Or set REPLIBUILD_JLCS=jll or REPLIBUILD_JLCS=artifact " *
        "to use a prebuilt library."
    elseif loc.source === :artifact
        "The prebuilt library and this RepliBuild are from different releases: update RepliBuild, " *
        "or build the dialect locally (src/mlir/build.sh), which takes precedence."
    elseif loc.source === :jll
        # Chosen because its version named this dialect, so the JLL's version
        # and its library disagree: a packaging fault, not a stale install.
        "JLCS_jll's version names this RepliBuild's dialect and its library does not: remove " *
        "JLCS_jll from the environment or set REPLIBUILD_JLCS=artifact, or build the dialect " *
        "locally (src/mlir/build.sh), which takes precedence."
    else
        "REPLIBUILD_JLCS names it: point it at a library built from this RepliBuild's src/mlir, or unset it."
    end
    return "libJLCS at $(loc.path) $said; this RepliBuild speaks dialect ABI $expected. $fix"
end

const _ABI_VERDICTS = Dict{String, Union{String, Nothing}}()

"Throw `abi_problem`'s reason for `loc`, asked once per library per process."
function verify_abi!(loc::Location)
    loc.source === :missing && return nothing
    problem = lock(_LOCK) do
        get!(() -> abi_problem(loc), _ABI_VERDICTS, loc.path)
    end
    problem === nothing || error(problem)
    return nothing
end

"Whether a libJLCS is on disk now (never downloads)."
available()::Bool = locate(; install = false).source !== :missing

# What a prebuilt library (the JLL's or the artifact's: one build) needs loaded
# before it: LLVMSupport's compression libraries. The loader matches them by
# soname against what the process has open, so opening Julia's own copies
# first means no system zlib or zstd is looked for.
function _preload_artifact_dependencies()
    for lib in (Zlib_jll.libz, Zstd_jll.libzstd)
        try
            Libdl.dlopen(lib)
        catch
        end
    end
    return nothing
end

"""
The piece of a `Libdl.LazyLibraryPath` that is libJLCS: stringified when the
library is first opened, which is when the location is decided (and a prebuilt
library downloaded if that is the source and it is not on disk).
"""
struct LoadPath end
# `path()` verifies the dialect ABI, so a `ccall` never opens a library that
# speaks another one: the error is raised here, every time, until it is fixed.
Base.string(::LoadPath) = path()
Base.print(io::IO, p::LoadPath) = print(io, string(p))

end # module JLCSLibrary
