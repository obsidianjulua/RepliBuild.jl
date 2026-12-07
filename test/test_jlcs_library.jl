# test_jlcs_library.jl — where libJLCS comes from.
#
# The dialect library used to be one path, src/mlir/build/libJLCS.<dlext>,
# baked into MLIRNative as a constant. It now has three sources, chosen when
# the library is first needed (RepliBuild.JLCSLibrary): a local build wins,
# then a JLCS_jll the environment happens to have (it is not a dependency),
# when it is this RepliBuild's dialect, not older than this checkout's own
# JLCS_VERSION and has a library for the host, then the prebuilt `JLCS`
# artifact (LLVM and MLIR
# linked in, like the JLL). REPLIBUILD_JLCS forces `local`, `jll`, `artifact`,
# or a path.
#
# No toolchain and no download: the order is tested on `_decide` with its
# inputs passed in, the JLL's reading on JLL folders made here, and the probes
# run with `install = false`.

using Test
using RepliBuild
import Libdl, TOML

const _JL = RepliBuild.JLCSLibrary

@testset "REPLIBUILD_JLCS: a source by name, or a path" begin
    @test withenv(() -> _JL._mode(), "REPLIBUILD_JLCS" => nothing) == (:auto, "")
    @test withenv(() -> _JL._mode(), "REPLIBUILD_JLCS" => "") == (:auto, "")
    @test withenv(() -> _JL._mode(), "REPLIBUILD_JLCS" => "Local") == (:local, "")
    @test withenv(() -> _JL._mode(), "REPLIBUILD_JLCS" => " artifact ") == (:artifact, "")
    @test withenv(() -> _JL._mode(), "REPLIBUILD_JLCS" => "JLL") == (:jll, "")
    @test withenv(() -> _JL._mode(), "REPLIBUILD_JLCS" => "/opt/x/libJLCS.so") == (:path, "/opt/x/libJLCS.so")
end

@testset "a local build wins, then JLCS_jll, then the artifact" begin
    mktempdir() do dir
        built = joinpath(dir, "libJLCS.so"); touch(built)
        absent = joinpath(dir, "absent", "libJLCS.so")
        asked = Dict(:jll => 0, :artifact => 0)
        ask!(k) = (asked[k] += 1)
        reset!() = (asked[:jll] = 0; asked[:artifact] = 0)
        fromjll = _JL.Location(joinpath(dir, "jll.so"), :jll, "")
        prebuilt = _JL.Location(joinpath(dir, "artifact.so"), :artifact, "")
        jll() = (ask!(:jll); fromjll)
        artifact() = (ask!(:artifact); prebuilt)
        nojll() = (ask!(:jll); _JL.Location(absent, :missing, "JLCS_jll 4.0.0+0 is dialect ABI 4"))
        none() = (ask!(:artifact); _JL.Location(absent, :missing, _JL.NO_PLATFORM))

        # A local build: neither prebuilt source is even asked (asking can download).
        @test _JL._decide(:auto, "", built, jll, artifact) == _JL.Location(built, :local, "")
        @test asked == Dict(:jll => 0, :artifact => 0)
        # No local build: the JLL, and the artifact is not asked.
        @test _JL._decide(:auto, "", absent, jll, artifact) == fromjll
        @test asked == Dict(:jll => 1, :artifact => 0)
        # No JLL of this dialect: the artifact.
        reset!()
        @test _JL._decide(:auto, "", absent, nojll, artifact) == prebuilt
        @test asked == Dict(:jll => 1, :artifact => 1)
        # Neither: missing, with both reasons.
        loc = _JL._decide(:auto, "", absent, nojll, none)
        @test loc.source === :missing
        @test occursin("dialect ABI 4", loc.note)
        @test occursin(_JL.NO_PLATFORM, loc.note)
        # A host neither has a library for is told once (Windows).
        noplat() = (ask!(:jll); _JL.Location(absent, :missing, _JL.NO_PLATFORM))
        @test _JL._decide(:auto, "", absent, noplat, none).note == _JL.NO_PLATFORM
        # An environment with no JLCS_jll is the usual case and no reason.
        nonejll() = (ask!(:jll); _JL.Location(absent, :missing, _JL.JLL_NOT_INSTALLED))
        @test _JL._decide(:auto, "", absent, nonejll, artifact) == prebuilt
        @test _JL._decide(:auto, "", absent, nonejll, none).note == _JL.NO_PLATFORM

        # Forced sources ignore the others.
        reset!()
        @test _JL._decide(:jll, "", built, jll, artifact) == fromjll
        @test _JL._decide(:artifact, "", built, jll, artifact) == prebuilt
        @test asked == Dict(:jll => 1, :artifact => 1)
        # Forced to the JLL, a JLL of another dialect is missing, not the artifact.
        @test _JL._decide(:jll, "", absent, nojll, artifact).source === :missing
        reset!()
        @test _JL._decide(:local, "", absent, jll, artifact).source === :missing
        @test _JL._decide(:local, "", built, jll, artifact).source === :local
        @test asked == Dict(:jll => 0, :artifact => 0)

        # A path is used as given, and a path that is not there says so.
        @test _JL._decide(:path, built, absent, jll, artifact) == _JL.Location(built, :override, "")
        gone = _JL._decide(:path, absent, built, jll, artifact)
        @test gone.source === :missing
        @test gone.path == absent
        @test occursin("does not exist", gone.note)
        @test asked == Dict(:jll => 0, :artifact => 0)
    end
end

# A JLL folder as Pkg installs one: Project.toml with the version, and
# Artifacts.toml naming the library. Never in the depot.
function _jl_fake_jll(dir::AbstractString, version::AbstractString, artifacts::AbstractString)
    mkpath(dir)
    write(joinpath(dir, "Project.toml"), "name = \"JLCS_jll\"\nversion = \"$version\"\n")
    write(joinpath(dir, "Artifacts.toml"), artifacts)
    return dir
end
# One library for every platform, under a tree hash nothing has installed.
const _JL_ANYWHERE = "[JLCS]\ngit-tree-sha1 = \"$("0"^39)1\"\n"
# One library, for a platform no host here is.
const _JL_ELSEWHERE = """
[[JLCS]]
arch = "powerpc64le"
git-tree-sha1 = "$("0"^39)2"
libc = "glibc"
os = "linux"
"""

@testset "JLCS_jll is read where Pkg put it, and its version is its dialect" begin
    want = _JL.ABI_VERSION
    mktempdir() do dir
        this = _jl_fake_jll(joinpath(dir, "this"), "$want.0.7+0", _JL_ANYWHERE)
        other = _jl_fake_jll(joinpath(dir, "other"), "$(want + 1).0.0+0", _JL_ANYWHERE)
        older = _jl_fake_jll(joinpath(dir, "older"), "$(want - 1).4.0+0", _JL_ANYWHERE)
        nowhere = _jl_fake_jll(joinpath(dir, "nowhere"), "$want.0.7+0", _JL_ELSEWHERE)
        broken = mkpath(joinpath(dir, "broken"))

        @test _JL.jll_version(this) == VersionNumber("$want.0.7+0")
        @test _JL.jll_version(broken) === nothing
        @test _JL.jll_version(nothing) === nothing

        # This dialect, a library for every host, not on disk: a probe does
        # not download it, and says so.
        loc = _JL.jll_location(; install = false, root = this)
        @test loc.source === :missing
        @test occursin("not yet downloaded", loc.note)
        @test occursin("JLCS_jll $want.0.7", loc.note)

        # Another dialect, either way round: passed over, by its version alone.
        for (root, n) in ((other, want + 1), (older, want - 1))
            loc = _JL.jll_location(; install = true, root)
            @test loc.source === :missing
            @test occursin("is dialect ABI $n", loc.note)
            @test occursin("this RepliBuild speaks dialect ABI $want", loc.note)
        end
        # `expected` is the comparison's other side.
        @test occursin("is dialect ABI $want", _JL.jll_location(; install = true, root = this, expected = want + 1).note)

        # Older than this checkout's own dialect version (the default floor,
        # src/mlir/JLCS_VERSION): passed over too, by its version alone, so a
        # JLL is never older than the library RepliBuild itself names. Equal
        # or newer is taken (here: as far as "not yet downloaded"), and the
        # build number does not count (3.0.2+0 is 3.0.2).
        own = _JL.DIALECT_VERSION
        @test own.major == want
        below = own.patch > 0 ? VersionNumber(own.major, own.minor, own.patch - 1) :
                own.minor > 0 ? VersionNumber(own.major, own.minor - 1, 99) : nothing
        if below === nothing
            @test_skip false     # JLCS_VERSION is <major>.0.0: nothing of this ABI is older
        else
            older_jll = _jl_fake_jll(joinpath(dir, "below"), "$below+7", _JL_ANYWHERE)
            loc = _JL.jll_location(; install = true, root = older_jll)
            @test loc.source === :missing
            @test occursin("older than $own, this RepliBuild's own dialect version", loc.note)
        end
        for (tag, v) in (("equal", "$own+0"), ("newer", "$(own.major).$(own.minor).$(own.patch + 1)+0"))
            jll = _jl_fake_jll(joinpath(dir, tag), v, _JL_ANYWHERE)
            @test occursin("not yet downloaded", _JL.jll_location(; install = false, root = jll).note)
        end
        # `floor` is the comparison's other side.
        @test occursin("older than $(want).9.0",
                       _JL.jll_location(; install = true, root = this, floor = VersionNumber("$want.9.0")).note)

        # No library for this host; no version; no JLL at all.
        @test _JL.jll_location(; install = true, root = nowhere).note == _JL.NO_PLATFORM
        @test occursin("could not be read", _JL.jll_location(; install = true, root = broken).note)
        @test occursin("not installed", _JL.jll_location(; install = true, root = nothing).note)

        # Through the order: a JLL of another dialect leaves the artifact.
        prebuilt = _JL.Location(joinpath(dir, "artifact.so"), :artifact, "")
        absent = joinpath(dir, "absent", "libJLCS.so")
        @test _JL._decide(:auto, "", absent, () -> _JL.jll_location(; install = true, root = other),
                          () -> prebuilt) == prebuilt
    end
end

# JLCS_jll is looked for, never depended on: a dependency would download it on
# every Linux install, and tie the dialect's releases to publishing a JLL.
@testset "JLCS_jll is not a dependency, and its floor is the dialect's own version" begin
    project = TOML.parsefile(joinpath(pkgdir(RepliBuild), "Project.toml"))
    @test !haskey(project["deps"], "JLCS_jll")
    @test !haskey(get(project, "compat", Dict()), "JLCS_jll")
    @test !haskey(get(project, "weakdeps", Dict()), "JLCS_jll")

    # The floor is src/mlir/JLCS_VERSION, which every release bumps: no
    # separate file to remember to move. deps/build.jl reads the same file.
    mlir = joinpath(pkgdir(RepliBuild), "src", "mlir")
    @test _JL.DIALECT_VERSION_FILE == joinpath(mlir, "JLCS_VERSION")
    @test _JL.DIALECT_VERSION == VersionNumber(strip(read(joinpath(mlir, "JLCS_VERSION"), String)))
    @test _JL.DIALECT_VERSION.major == _JL.ABI_VERSION
    @test !isfile(joinpath(mlir, "JLL_MIN_VERSION"))
    build = read(joinpath(pkgdir(RepliBuild), "deps", "build.jl"), String)
    @test occursin("floor = VersionNumber(strip(read(joinpath(MLIR_DIR, \"JLCS_VERSION\"), String)))", build)
end

# The half that needs an installed JLCS_jll: CI's cells have none (it is not a
# dependency), and there this records a skipped testset. On a box whose
# environment has one it is read for real.
const _JL_ROOT = _JL.jll_root()
if _JL_ROOT === nothing
    @testset "an installed JLCS_jll (skipped: this environment has none)" begin
        @info "skipped: no JLCS_jll in this environment's load path"
        @test_skip false
    end
else
    @testset "an installed JLCS_jll" begin
        @test isfile(joinpath(_JL_ROOT, "Artifacts.toml"))
        v = _JL.jll_version(_JL_ROOT)
        @test v isa VersionNumber
        loc = _JL.jll_location(; install = false)
        refused = _JL._jll_version_refusal(v, _JL.ABI_VERSION, _JL.DIALECT_VERSION)
        if refused !== nothing
            @test loc.source === :missing && loc.note == refused
        elseif !Sys.islinux()
            # The JLL is built for Linux only.
            @test loc.source === :missing && loc.note == _JL.NO_PLATFORM
        else
            @test loc.source in (:jll, :missing)
            loc.source === :jll && @test isfile(loc.path)
        end
    end
end

@testset "a probe never downloads and never throws" begin
    for (loc, source) in ((_JL.artifact_location(; install = false), :artifact),
                          (_JL.jll_location(; install = false), :jll))
        @test loc isa _JL.Location
        @test loc.source in (source, :missing)
        if loc.source === source
            @test isfile(loc.path)
            @test basename(loc.path) == "libJLCS." * Libdl.dlext
        else
            @test !isempty(loc.note)
        end
    end
    @test _JL.available() isa Bool
    @test _JL.prebuilt_for_host() isa Bool
    @test RepliBuild.MLIRNative.libJLCS_path(; install = false) isa String
end

@testset "the location is decided at load, not baked into the precompile cache" begin
    lib = RepliBuild.MLIRNative.libJLCS
    @test lib isa Libdl.LazyLibrary
    @test !(lib isa AbstractString)
    # The local build's path is the answer when there is no library at all,
    # so `isfile(libJLCS_path())` stays the question "is there a libJLCS".
    @test endswith(_JL.LOCAL_PATH, joinpath("src", "mlir", "build", "libJLCS." * Libdl.dlext))
end

@testset "Artifacts.toml names a lazy JLCS for both Linux hosts" begin
    @test isfile(_JL.ARTIFACTS_TOML)
    entries = TOML.parsefile(_JL.ARTIFACTS_TOML)[_JL.ARTIFACT_NAME]
    @test entries isa Vector
    archs = Set{String}()
    for e in entries
        @test e["os"] == "linux"
        @test e["libc"] == "glibc"
        @test e["lazy"] === true          # never fetched at Pkg.add
        @test length(e["git-tree-sha1"]) == 40
        dl = only(e["download"])
        @test length(dl["sha256"]) == 64
        @test startswith(dl["url"], "https://")
        @test endswith(dl["url"], ".tar.gz")
        push!(archs, e["arch"])
    end
    @test archs == Set(["x86_64", "aarch64"])
end

# A probe's open of a file that is not a library comes back with an answer.
# On Windows the loader raises a hard error for one, and a process with the
# system's default error mode, which a process Julia starts has, shows a modal
# "Bad Image" box and waits for a click: the dev suite's test_jlcs_abi_live.jl
# sat behind it until its runner killed it at 30 minutes (2026-11-28), and the
# doctor or Pkg.build would on a truncated libJLCS.dll. `dlopen_quiet` sets the
# thread's error mode for the open. The child here is this process's child, so
# it has the mode the hang needs; on Linux the same call simply returns.
isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

@testset "a file that is not a library is an answer, never a dialog" begin
    mktempdir() do dir
        junk = joinpath(dir, "libjunk." * Libdl.dlext)
        write(junk, "not a library")
        code = """
        using RepliBuild
        J = RepliBuild.JLCSLibrary
        println("VERSION ", repr(J.library_abi_version(ARGS[1])))
        println("PROBLEM ", repr(J.abi_problem(J.Location(ARGS[1], :override, ""))))
        println("HANDLE ", repr(J.dlopen_quiet(ARGS[1], 0)))
        """
        r = run_isolated(`-e $code $junk`; timeout = 180)
        @test !r.timedout                 # timed out: the box is up, waiting
        @test r.ok
        @test occursin("VERSION nothing", r.output)
        @test occursin("PROBLEM nothing", r.output)
        @test occursin("HANDLE nothing", r.output)
    end
    # The mode is the thread's, for the open only: it is what it was afterwards.
    if Sys.iswindows()
        mode() = ccall((:GetThreadErrorMode, "kernel32"), UInt32, ())
        before = mode()
        @test _JL.dlopen_quiet(joinpath(tempdir(), "no-such-library-" * string(getpid()) * ".dll"), 0) === nothing
        @test mode() == before
    end
    # A real library still opens through it.
    h = _JL.dlopen_quiet(Libdl.dlpath(Base.libm_name), Libdl.RTLD_LAZY)
    @test h !== nothing
end

# JLCS_jll's `__init__` opens its library. RepliBuild reads the JLL's
# Artifacts.toml instead of loading it, so loading RepliBuild opens no libJLCS
# (a C user never needs one) and a local build is never joined by the JLL's
# copy (two copies are two exception buffers). A probe opens nothing either.
# In a child: this process may have opened a libJLCS for an earlier file.
@testset "loading RepliBuild opens no libJLCS and loads no JLCS_jll" begin
    code = """
    using RepliBuild, Libdl
    J = RepliBuild.JLCSLibrary
    opened() = filter(p -> occursin(r"libJLCS\\.", basename(p)), Libdl.dllist())
    println("PROBE using_opens: ", isempty(opened()) ? "PASS" : "FAIL \$(opened())")
    println("PROBE using_loads_jll: ", haskey(Base.loaded_modules, J.JLL) ? "FAIL" : "PASS")
    J.locate(; install = false); J.available(); J.prebuilt_for_host()
    println("PROBE probe_opens: ", isempty(opened()) ? "PASS" : "FAIL \$(opened())")
    println("PROBE probe_loads_jll: ", haskey(Base.loaded_modules, J.JLL) ? "FAIL" : "PASS")
    println("PROBE_DONE")
    """
    r = run_isolated(`-e $code`; timeout = 300)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for name in ("using_opens", "using_loads_jll", "probe_opens", "probe_loads_jll")
        @test startswith(get(v, name, "no PROBE line"), "PASS")
    end
end
