# test_deps_build_gate.jl — `Pkg.build` builds libJLCS again when the one that
# is there is another dialect's.
#
# deps/build.jl answered "already built and loadable" for any libJLCS the
# loader would open. A checkout that moved to a newer dialect kept the library
# built from the older one: RepliBuild refused it (JLCSLibrary.verify_abi!),
# the doctor said to run `Pkg.build("RepliBuild")`, and that command did
# nothing (2026-11-28, a Windows box a month behind main). The script asks the
# library for its dialect ABI now, in a child, so the file is not held open
# over the build that replaces it.
#
# No toolchain: the old libJLCS is a library of Julia's own, which loads and
# has no `jlcs_abi_version`. deps/build.jl runs as Pkg runs it, in a process of
# its own, from a copy of the three files it reads in a scratch tree where
# there is no build.sh and no MSYS2: what it prints before it gives up is the
# gate's answer.

using Test
using Libdl
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _DBG_ROOT = pkgdir(RepliBuild)
const _DBG_BUILT = "already built and loadable"

# A tree shaped like the package around deps/build.jl, with `lib` as its
# local libJLCS (`nothing`: none). `abi = false` leaves out src/mlir/ABI_VERSION.
function _dbg_stage(dir::AbstractString, lib::Union{AbstractString, Nothing}; abi::Bool = true)
    mlir = joinpath(dir, "src", "mlir")
    mkpath(joinpath(dir, "deps"))
    mkpath(joinpath(mlir, "build"))
    cp(joinpath(_DBG_ROOT, "deps", "build.jl"), joinpath(dir, "deps", "build.jl"))
    cp(joinpath(_DBG_ROOT, "src", "mlir", "windows_build.jl"), joinpath(mlir, "windows_build.jl"))
    abi && cp(joinpath(_DBG_ROOT, "src", "mlir", "ABI_VERSION"), joinpath(mlir, "ABI_VERSION"))
    cp(joinpath(_DBG_ROOT, "src", "mlir", "JLL_MIN_VERSION"), joinpath(mlir, "JLL_MIN_VERSION"))
    # realpath: a local Linux build is a link to libJLCS.so.<version>.
    lib === nothing || cp(realpath(lib), joinpath(mlir, "build", "libJLCS." * Libdl.dlext))
    return joinpath(dir, "deps", "build.jl")
end

# Run the staged script the way Pkg does. No MSYS2 at the root it is given and
# never the network, so a build that is wanted cannot start on either host.
#
# With a limit: the script opens a file that may not be a library, and on
# Windows that can be a box on the screen waiting for a click.
#
# `jlcs` is the REPLIBUILD_JLCS the script sees: `local` unless a case asks for
# a prebuilt source, and then `jll`, which never fetches the artifact. Pkg runs
# the script in an environment that has the package's dependencies; `project`
# gives it one (`nothing`: none, as before).
function _dbg_run(script::AbstractString, dir::AbstractString; timeout::Real = 240,
                  jlcs::AbstractString = "local",
                  project::Union{AbstractString, Nothing} = nothing,
                  env::Vector{Pair{String, String}} = Pair{String, String}[])
    out = joinpath(dir, "out.txt")
    julia = project === nothing ? `$(Base.julia_cmd()) --startup-file=no` :
                                  `$(Base.julia_cmd()) --startup-file=no --project=$project`
    cmd = addenv(`$julia $script`,
                 "MSYS2_ROOT" => joinpath(dir, "no-msys2"), "REPLIBUILD_JLCS" => jlcs, env...)
    # One handle for both streams, as `run_isolated` has. The script writes to
    # stdout (`println`) and to stderr (`@info`); given the path twice, each
    # stream had its own handle writing from offset 0, and where the script
    # went on to a local build its "building …" line overwrote the start of
    # the message this file looks for.
    p = open(out, "w") do io
        run(pipeline(ignorestatus(cmd); stdout = io, stderr = io); wait = false)
    end
    timedout = timedwait(() -> process_exited(p), float(timeout); pollint = 0.2) === :timed_out
    timedout && kill(p, Base.SIGKILL)
    wait(p)
    return (; exitcode = p.exitcode, timedout, output = read(out, String))
end

@testset "Pkg.build's gate asks the library for its dialect ABI" begin
    # Loads anywhere Julia runs, and is no libJLCS: it reports no ABI version.
    old = Libdl.dlpath(Base.libm_name)
    @test isfile(old)
    @test Libdl.dlsym(Libdl.dlopen(old), :jlcs_abi_version; throw_error = false) === nothing

    @testset "a library with no ABI version is not \"already built\"" begin
        mktempdir() do dir
            r = _dbg_run(_dbg_stage(dir, old), dir)
            @test r.exitcode == 0                       # the script never fails an install
            @test occursin("has no dialect ABI version", r.output)
            @test !occursin(_DBG_BUILT, r.output)
        end
    end

    # The control: the same file is "already built" when there is no ABI to
    # hold it to. So it loaded in the child, and above it was the comparison
    # that refused it, not a library that failed to open.
    @testset "the comparison is what refuses it" begin
        mktempdir() do dir
            r = _dbg_run(_dbg_stage(dir, old; abi = false), dir)
            @test r.exitcode == 0
            @test occursin(_DBG_BUILT, r.output)
            @test !occursin("dialect ABI", r.output)
        end
    end

    # A file there that is no library at all (a link cut short) "does not
    # load", and the script comes back to say so. Its child asks with the
    # error mode set: without that, Windows shows a "Bad Image" box and the
    # build waits behind it (JLCSLibrary.dlopen_quiet has the story).
    @testset "a file that is not a library does not hold the build up" begin
        mktempdir() do dir
            junk = joinpath(dir, "junk.bin")
            write(junk, "not a library")
            r = _dbg_run(_dbg_stage(dir, junk), dir)
            @test !r.timedout
            @test r.exitcode == 0
            @test occursin("does not load", r.output)
            @test !occursin(_DBG_BUILT, r.output)
        end
    end

    # No local build, and the environment has a JLCS_jll of this dialect with
    # a library for this host (Pkg downloads a JLL's library when it installs
    # the package): the script takes it, never building or fetching anything.
    # JLCS_jll is not a dependency, so where the environment has none (CI) the
    # positive case is a skipped testset. With `jll` asked for the script never
    # fetches the artifact, so neither case touches the network.
    if RepliBuild.JLCSLibrary.jll_location(; install = false).source === :jll
        @testset "an installed JLCS_jll's library, when it is this dialect's, is taken" begin
            mktempdir() do dir
                r = _dbg_run(_dbg_stage(dir, nothing), dir; jlcs = "jll", project = Base.active_project())
                @test !r.timedout
                @test r.exitcode == 0
                @test occursin("from JLCS_jll", r.output)
            end
        end
    else
        @testset "an installed JLCS_jll's library is taken (skipped: none of this dialect here)" begin
            @info "skipped: this environment has no JLCS_jll of this dialect with a library for this host"
            @test_skip false
        end
    end
    @testset "no JLCS_jll to find: none is taken" begin
        # The same tree with no environment to find the JLL in: not taken. The
        # load path is that empty project and the standard library alone, so
        # a JLCS_jll in the user's default environment is not found either.
        mktempdir() do dir
            empty = mkpath(joinpath(dir, "empty-env"))
            r = _dbg_run(_dbg_stage(dir, nothing), dir; jlcs = "jll", project = empty,
                         env = ["JULIA_LOAD_PATH" => "@" * (Sys.iswindows() ? ";" : ":") * "@stdlib"])
            @test r.exitcode == 0
            @test !occursin("from JLCS_jll", r.output)
        end
    end

    # A library built from this checkout is this checkout's dialect.
    loc = RepliBuild.JLCSLibrary.locate(; install = false)
    if loc.source === :local && RepliBuild.JLCSLibrary.abi_problem(loc) === nothing
        @testset "this checkout's own build is \"already built\"" begin
            mktempdir() do dir
                r = _dbg_run(_dbg_stage(dir, loc.path), dir)
                @test r.exitcode == 0
                @test occursin(_DBG_BUILT, r.output)
            end
        end
    else
        requires("Pkg.build's gate, this checkout's own build", :libJLCS) &&
            @info "libJLCS here is not a local build of this dialect; the gate's positive case did not run" source = loc.source
    end
end
