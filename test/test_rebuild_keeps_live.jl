# test/test_rebuild_keeps_live.jl — a package stays usable while it is rebuilt.
#
# A rebuild used to take the package's outputs away first and write new ones at
# the end, minutes later for a C++ library, so everything else that used the
# package failed until then. Here a C++ project with compiled thunks is rebuilt
# while other processes keep loading its wrapper and calling it, once through
# `build(toml; clean = true)` and `wrap`, once through the sweep tool on a
# one-package Hub made in a temporary directory. The property, not the mechanism:
#
#   - no load fails, and every answer is right;
#   - what a process loads is one build: the library's own version (through a
#     plain call and through a thunk) and the wrapper's (its LIBRARY_SHA, and a
#     record whose layout the new version changes) always agree;
#   - loads give the old build, then the new one, never the old one again;
#   - a process that loaded the package before the rebuild goes on calling it
#     after, functions it had not called yet included;
#   - a rebuild that fails leaves every output byte for byte as it was, and the
#     next good one really builds.
#
# The readers overlap, so some are always between reading the wrapper and
# opening its library: that is the case no rename can cover by itself.
#
# How the pieces behave on plain directories is test_output_sets.jl.
# Negative-checked: with `OutputSets.stageable` answering false (outputs taken
# away first) loads fail; with `OutputSets.directory` answering its first
# argument, old wrappers open the new library.

using Test
using SHA
using RepliBuild

isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

isdefined(@__MODULE__, :RebuildSweepTool) || @eval module RebuildSweepTool
    include(joinpath(@__DIR__, "tools", "hub_sweep.jl"))
end

const _RK_UNITS = 6

# Version `v` of the library. `Rec` grows a leading member with every version,
# so a wrapper of one version reads the other's records wrong.
function _rk_write(dir, v)
    src = joinpath(dir, "src"); mkpath(src)
    write(joinpath(src, "keep.h"), """
        #pragma once
        struct Rec { double lead[$v]; int version; };
        extern "C" int keep_plain() noexcept;
        extern "C" int keep_later(int x) noexcept;
        Rec keep_rec(int seed);
        int keep_checked(int x);
        """ * join(("int keep_unit$i(int x);\n" for i in 1:_RK_UNITS)))
    write(joinpath(src, "keep.cpp"), """
        #include "keep.h"
        #include <stdexcept>
        extern "C" int keep_plain() noexcept { return $v; }
        extern "C" int keep_later(int x) noexcept { return x + 100 * $v; }
        Rec keep_rec(int seed) { Rec r{}; r.lead[0] = seed; r.version = $v; return r; }
        int keep_checked(int x) { if (x < 0) throw std::runtime_error("negative"); return x * $v; }
        """)
    for i in 1:_RK_UNITS
        write(joinpath(src, "unit$i.cpp"), """
            #include "keep.h"
            #include <map>
            #include <string>
            int keep_unit$i(int x) { std::map<std::string, int> m; m["a"] = x; return m["a"] + $(i * v); }
            """)
    end
end

function _rk_project(dir)
    mkpath(dir)
    _rk_write(dir, 1)
    write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "keep"
        root = "."

        [compile]
        source_files = ["src/keep.cpp", $(join(("\"src/unit$i.cpp\"" for i in 1:_RK_UNITS), ", "))]
        include_dirs = ["src"]
        aot_thunks = true

        [wrap]
        language = "cpp"
        """)
    return joinpath(dir, "replibuild.toml")
end

# One load: what the wrapper says it is, and what the library answers.
const _RK_READER = raw"""
include(ARGS[1])
r = Keep.keep_rec(7)
caught = try Keep.keep_checked(-1); "no throw" catch; "threw" end
println("READ sha=", Keep.LIBRARY_SHA, " plain=", Keep.keep_plain(), " thunk=", Keep.keep_checked(1),
        " record=", r.version, " lead=", Int(r.lead[1]), " fields=", length(r.lead), " unit=", Keep.keep_unit3(0), " ", caught)
"""

# Loaded before the rebuild: calls, waits for the rebuild to end, calls on.
const _RK_HOLDER = raw"""
include(ARGS[1])
first = (Keep.keep_plain(), Keep.keep_checked(3))
write(ARGS[2], "loaded")
while !isfile(ARGS[3]); sleep(0.1); end
GC.gc()
println("HELD ", first, " ", (Keep.keep_plain(), Keep.keep_checked(3), Keep.keep_later(5), Keep.keep_rec(1).version, Keep.keep_unit2(0)))
"""

_rk_julia(code, args...) = `$(Base.julia_cmd()) --startup-file=no --project=$(pkgdir(RepliBuild)) -e $code $args`

struct _RKLoad
    started::Float64
    ended::Float64
    ok::Bool
    output::String
end

"""
Run `rebuild()` while `lanes` lanes load the wrapper one process after another.
They start before it and stop once each has begun a load after it ended.
"""
function _rk_with_readers(rebuild, wrapper; lanes = 4)
    loads = _RKLoad[]
    done = Ref(Inf)
    span = Ref((0.0, 0.0))
    count_ready = Ref(0)
    @sync begin
        warm = Channel{Nothing}(lanes)
        for lane in 1:lanes
            @async try
                sleep(0.6 * (lane - 1))
                while true
                    t = time()
                    log = tempname()
                    p = run(pipeline(ignorestatus(_rk_julia(_RK_READER, wrapper)); stdout = log, stderr = log))
                    push!(loads, _RKLoad(t, time(), success(p), read(log, String)))
                    rm(log; force = true)
                    count_ready[] < lanes && (count_ready[] += 1; put!(warm, nothing))
                    t > done[] && break
                end
            catch e
                close(warm, e)                     # or the rebuild waits for this lane for ever
                rethrow()
            end
        end
        @async begin
            foreach(_ -> take!(warm), 1:lanes)
            t = time()
            try
                rebuild()
            finally
                done[] = time()
                span[] = (t, done[])
            end
        end
    end
    return (sort!(loads; by = l -> l.started), span[])
end

_rk_sha(julia_dir) = bytes2hex(open(sha256, joinpath(julia_dir, "libkeep.so")))
_rk_tree(julia_dir) = Dict(f => bytes2hex(open(sha256, joinpath(julia_dir, f))) for f in readdir(julia_dir))
_rk_line(v, sha) = "READ sha=$sha plain=$v thunk=$v record=$v lead=7 fields=$v unit=$(3v) threw"

# Every load is right and whole, old before new. `versions` is SHA => version.
function _rk_judge(what, loads, span, old, new)
    seen = Int[]
    for l in loads
        v = occursin(_rk_line(old[2], old[1]), l.output) ? old[2] :
            occursin(_rk_line(new[2], new[1]), l.output) ? new[2] : 0
        right = l.ok && v != 0 && !occursin("NOT the build", l.output)
        right || println(stderr, "── a load during `$what` went wrong:\n", l.output)
        @test right
        push!(seen, v)
    end
    during = count(l -> l.ended > span[1] && l.started < span[2], loads)
    across = count(l -> l.started < span[2] && l.ended > span[2], loads)
    @info "$what: $(length(loads)) loads, $during while it ran ($(round(span[2] - span[1]; digits = 1)) s), " *
          "$across under way when it ended; $(count(==(old[2]), seen)) saw the old build, $(count(==(new[2]), seen)) the new one"
    @test during >= 4                                              # the rebuild was watched
    @test old[2] in seen && new[2] in seen
    # A process started after the rebuild has the new build; none started
    # after another one finished with the new build has the old.
    @test all(v == new[2] for (l, v) in zip(loads, seen) if l.started > span[2])
    first_new = minimum(l.ended for (l, v) in zip(loads, seen) if v == new[2])
    @test all(v == new[2] for (l, v) in zip(loads, seen) if l.started > first_new)
end

if !Sys.iswindows() && requires("a package in use while it is rebuilt", :libJLCS, :clangxx)
withenv("REPLIBUILD_REBUILD" => nothing) do          # whatever the caller asked for
@testset "a package stays loadable while it is rebuilt" begin
    quiet(f) = redirect_stdout(f, devnull)
    hub = mktempdir()
    dir = joinpath(hub, "packages", "keep")
    toml = _rk_project(dir)
    julia_dir = joinpath(dir, "julia")
    wrapper = joinpath(julia_dir, "Keep.jl")
    # The first build has nothing to keep and writes in place.
    quiet() do
        @test RepliBuild.build(toml) == joinpath(julia_dir, "libkeep.so")
        @test isfile(joinpath(julia_dir, "libkeep.so"))
        RepliBuild.wrap(toml)
    end
    @test isfile(joinpath(julia_dir, "libkeep_thunks.so"))
    sha1 = _rk_sha(julia_dir)

    @testset "build(clean = true) and wrap, with readers" begin
        loaded, go = tempname(), tempname()
        held = tempname()
        holder = run(pipeline(ignorestatus(_rk_julia(_RK_HOLDER, wrapper, loaded, go)); stdout = held, stderr = held); wait = false)
        @test timedwait(() -> isfile(loaded) || process_exited(holder), 120) === :ok

        _rk_write(dir, 2)
        between = Ref{Any}(nothing)
        notice = tempname()
        before = _rk_tree(julia_dir)
        (loads, span) = _rk_with_readers(wrapper) do
            quiet() do
                lib = open(io -> redirect_stdout(() -> RepliBuild.build(toml; clean = true), io), notice, "w")
                between[] = (lib, _rk_tree(julia_dir))
                RepliBuild.wrap(toml)
            end
        end
        @test between[] == (joinpath(julia_dir, "libkeep.so"), before)   # built, and nothing moved yet
        @test occursin(RepliBuild.OutputSets.next_dir(julia_dir), read(notice, String))   # where the new one was
        sha2 = _rk_sha(julia_dir)
        @test sha2 != sha1
        _rk_judge("build and wrap", loads, span, (sha1, 1), (sha2, 2))
        # What is published names its own place, in text and in the thunks library.
        for f in readdir(julia_dir; join = true)
            @test (f, occursin("julia.next", String(read(f)))) == (f, false)
        end
        @test !ispath(joinpath(dir, ".replibuild_cache", "julia.next"))

        write(go, "")
        wait(holder)
        said = read(held, String)
        @test occursin("HELD (1, 3) (1, 3, 105, 1, 2)", said) || said
    end

    @testset "a rebuild that fails leaves every output as it was, and no marker" begin
        before = _rk_tree(julia_dir)
        marker = joinpath(dir, ".replibuild_cache", "project_hash")
        good = read(joinpath(dir, "src", "unit4.cpp"), String)
        for clean in (false, true)
            write(joinpath(dir, "src", "unit4.cpp"), good * "int broken( {\n")
            @test_throws Exception quiet(() -> RepliBuild.build(toml; clean))
            @test _rk_tree(julia_dir) == before
            @test !isfile(marker)
            r = run_isolated(`-e $_RK_READER $wrapper`)
            @test r.ok && occursin(_rk_line(2, _rk_sha(julia_dir)), r.output)
        end
        # A wrap that fails leaves the outputs too, and the build waiting for the next wrap.
        _rk_write(dir, 3)
        quiet(() -> RepliBuild.build(toml))
        recipe = read(toml, String)
        write(toml, recipe * "exclude_symbols = [\"no_such_function_*\"]\n")
        @test_throws Exception quiet(() -> RepliBuild.wrap(toml))
        @test _rk_tree(julia_dir) == before
        write(toml, recipe)
        # The good sources, as version 3: the build is the one that waits, and wrap publishes it.
        quiet(() -> RepliBuild.wrap(toml))
        r = run_isolated(`-e $_RK_READER $wrapper`)
        @test r.ok && occursin(_rk_line(3, _rk_sha(julia_dir)), r.output)
        # And after a failure the next good build really builds.
        write(joinpath(dir, "src", "unit4.cpp"), "int broken( {\n")
        @test_throws Exception quiet(() -> RepliBuild.build(toml))
        _rk_write(dir, 4)
        quiet(() -> (RepliBuild.build(toml); RepliBuild.wrap(toml)))
        r = run_isolated(`-e $_RK_READER $wrapper`)
        @test r.ok && occursin(_rk_line(4, _rk_sha(julia_dir)), r.output)
        # Published: an unchanged project has nothing to do.
        lib = joinpath(julia_dir, "libkeep.so"); inode = stat(lib).inode
        quiet(() -> RepliBuild.build(toml))
        @test stat(lib).inode == inode && !ispath(joinpath(dir, ".replibuild_cache", "julia.next"))
    end

    @testset "the sweep tool, with readers; then a sweep whose build fails" begin
        sha4 = _rk_sha(julia_dir)
        _rk_write(dir, 5)
        out = joinpath(mktempdir(), "sweep")
        status = Ref(-1)
        (loads, span) = _rk_with_readers(wrapper; lanes = 3) do      # its child compiles for minutes
            quiet() do
                status[] = RebuildSweepTool.sweep_main([hub, "--out", out, "--timeout", "900"])
            end
        end
        @test status[] == 0
        sha5 = _rk_sha(julia_dir)
        @test sha5 != sha4
        _rk_judge("hub_sweep", loads, span, (sha4, 4), (sha5, 5))

        before = _rk_tree(julia_dir)
        inode = stat(joinpath(julia_dir, "libkeep.so")).inode
        write(joinpath(dir, "src", "unit4.cpp"), "int broken( {\n")
        out = joinpath(mktempdir(), "sweep")
        @test quiet(() -> RebuildSweepTool.sweep_main([hub, "--out", out, "--timeout", "900"])) == 1
        @test occursin("the package keeps the wrapper it had", read(joinpath(out, "summary.md"), String))
        @test _rk_tree(julia_dir) == before
        @test stat(joinpath(julia_dir, "libkeep.so")).inode == inode   # it never left
    end
end
end # withenv
end # requires
