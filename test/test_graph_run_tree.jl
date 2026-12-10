#!/usr/bin/env julia
# test/test_graph_run_tree.jl — the run tree (GraphRunTree): the project's
# build tree with RepliBuild's libraries in it, each one the same file as
# RepliBuild's, so a library that finds files by its own location finds the
# project's and the loader keeps one copy. Needs no toolchain: the trees are
# made here. test_graph_run_tree_live.jl loads libraries through one.

using Test
using RepliBuild

const GRT = RepliBuild.GraphRunTree

inode(p) = stat(p).inode
grt_write(p, s) = (mkpath(dirname(p)); write(p, s); p)

if !Sys.islinux()
    @testset "Graph run tree (Linux only): nothing is laid out here" begin
        g = RepliBuild.BuildGraph.TargetGraph(mktempdir(), mktempdir(), RepliBuild.BuildGraph.GraphTarget[])
        @test GRT.lay_out_graph(mktempdir(), g) == Pair{String,String}[]
        @test_throws ErrorException GRT.lay_out(mktempdir(), mktempdir(), Pair{String,String}[])
    end
else
@testset "Graph run tree" begin
    work = mktempdir()
    bld = joinpath(work, "build")
    out = joinpath(work, "out")
    # The project's build tree: its own copies of two libraries, the files they
    # read beside themselves, and a library nested deeper.
    grt_write(joinpath(bld, "lib", "libCore.so"), "project's core")
    grt_write(joinpath(bld, "lib", "Core.pcm"), "module")
    grt_write(joinpath(bld, "lib", "root-build-tree-marker"), "")
    grt_write(joinpath(bld, "etc", "system.rootrc"), "Root.ErrorHandlers: 1\n")
    grt_write(joinpath(bld, "include", "TROOT.h"), "// header")
    grt_write(joinpath(bld, "a", "b", "libx.so"), "project's x")
    grt_write(joinpath(bld, "a", "b", "data.txt"), "x data")
    grt_write(joinpath(bld, "a", "c", "other.txt"), "other")
    # RepliBuild's libraries, one of which the project's build never made.
    core = grt_write(joinpath(out, "Core", "lib", "libCore.so"), "RepliBuild's core")
    hist = grt_write(joinpath(out, "Hist", "lib", "libHist.so"), "RepliBuild's hist")
    x = grt_write(joinpath(out, "x", "lib", "libx.so"), "RepliBuild's x")
    run = joinpath(out, "run")

    @testset "each library is RepliBuild's file at its artifact path, the rest the build tree's" begin
        got = GRT.lay_out(run, bld, ["lib/libCore.so" => core, "lib/libHist.so" => hist, "./a/b/libx.so" => x])
        @test got == [joinpath(run, "lib", "libCore.so"), joinpath(run, "lib", "libHist.so"),
                      joinpath(run, "a", "b", "libx.so")]
        for (r, lib) in zip(got, (core, hist, x))
            @test !islink(r) && inode(r) == inode(lib) && read(r, String) == read(lib, String)
        end
        # the libraries' own directories are real, and the files beside them
        # are the build tree's files (hard links: a path resolved by realpath
        # stays in the run tree), never symlinks
        @test isdir(joinpath(run, "lib")) && !islink(joinpath(run, "lib"))
        for f in ("Core.pcm", "root-build-tree-marker")
            p = joinpath(run, "lib", f)
            @test !islink(p) && inode(p) == inode(joinpath(bld, "lib", f))
            @test realpath(p) == p
        end
        @test isdir(joinpath(run, "a")) && !islink(joinpath(run, "a"))
        @test !islink(joinpath(run, "a", "b", "data.txt")) &&
              inode(joinpath(run, "a", "b", "data.txt")) == inode(joinpath(bld, "a", "b", "data.txt"))
        # a directory with nothing placed under it is one link
        @test islink(joinpath(run, "etc")) && readlink(joinpath(run, "etc")) == joinpath(bld, "etc")
        @test islink(joinpath(run, "a", "c"))
        # what a library reads by its own location is the project's
        @test read(joinpath(run, "lib", "..", "etc", "system.rootrc"), String) == "Root.ErrorHandlers: 1\n"
        # the project's own copy is untouched
        @test read(joinpath(bld, "lib", "libCore.so"), String) == "project's core"
    end

    @testset "laid out again: the old tree goes, a relinked library is placed anew" begin
        rm(core); grt_write(core, "relinked core")      # a new file, as a link writes
        GRT.lay_out(run, bld, ["lib/libCore.so" => core])
        @test inode(joinpath(run, "lib", "libCore.so")) == inode(core)
        # Hist is no longer placed: the project's directory entry would show
        # through, and the project's build made none
        @test !ispath(joinpath(run, "lib", "libHist.so"))
        @test !ispath(joinpath(run, "a", "b", "libx.so")) || islink(joinpath(run, "a"))
    end

    @testset "a versioned library's links name the placed library" begin
        # CMake's VERSION/SOVERSION: the artifact is libv.so.1.2, beside two
        # relative links to it, which a loader or a dlopen by name follows.
        grt_write(joinpath(bld, "lib", "libv.so.1.2"), "project's v")
        symlink("libv.so.1.2", joinpath(bld, "lib", "libv.so.1"))
        symlink("libv.so.1", joinpath(bld, "lib", "libv.so"))
        symlink("../etc", joinpath(bld, "lib", "etc_up"))          # leaves lib/, stays in the tree
        symlink("../../outside", joinpath(bld, "lib", "far"))      # leaves the build tree
        v = grt_write(joinpath(out, "v", "lib", "libv.so.1.2"), "RepliBuild's v")
        GRT.lay_out(run, bld, ["lib/libv.so.1.2" => v])
        for name in ("libv.so.1", "libv.so")
            p = joinpath(run, "lib", name)
            @test islink(p) && !isabspath(readlink(p)) && inode(p) == inode(v)
        end
        @test readlink(joinpath(run, "lib", "etc_up")) == "../etc"
        @test readlink(joinpath(run, "lib", "far")) == joinpath(bld, "lib", "far")
        foreach(n -> rm(joinpath(bld, "lib", n)), ("libv.so.1.2", "libv.so.1", "libv.so", "etc_up", "far"))
    end

    @testset "refusals name what is wrong" begin
        @test_throws "not inside the build tree" GRT.lay_out(run, bld, ["../lib/libCore.so" => core])
        @test_throws "not inside the build tree" GRT.lay_out(run, bld, ["/lib/libCore.so" => core])
        @test_throws "two libraries are placed at 'lib/libCore.so'" GRT.lay_out(run, bld, ["lib/libCore.so" => core, "lib/./libCore.so" => hist])
        @test_throws "no library at" GRT.lay_out(run, bld, ["lib/libY.so" => joinpath(out, "nope.so")])
    end

    @testset "relink!: a copied tree is made one file again" begin
        GRT.lay_out(run, bld, ["lib/libCore.so" => core])
        copy = joinpath(work, "vendored")
        cp(out, copy)
        # a copy of a directory copies each name of a hard link as its own file
        @test inode(joinpath(copy, "run", "lib", "libCore.so")) != inode(joinpath(copy, "Core", "lib", "libCore.so"))
        GRT.relink!(copy, ["run/lib/libCore.so" => "Core/lib/libCore.so"])
        @test inode(joinpath(copy, "run", "lib", "libCore.so")) == inode(joinpath(copy, "Core", "lib", "libCore.so"))
        # the links into the project's build tree stay links
        @test islink(joinpath(copy, "run", "etc"))
    end

    @testset "preload_text: a submodule that opens each library through the run tree, in order" begin
        @test GRT.preload_text(Pair{String,String}[]) == ""
        t = GRT.preload_text(["run/lib/libCore.so" => "Core/lib/libCore.so", "run/lib/libHist.so" => "Hist/lib/libHist.so"])
        ex = Meta.parseall(t)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
        @test occursin("module _RunTree", t)
        @test findfirst("libCore.so", t).start < findfirst("libHist.so", t).start
        # it opens what it names, relative to the graph module's directory
        dir = mktempdir()
        own = joinpath(dir, "fake", "lib", "libfake.so")
        mkpath(dirname(own))
        # zlib has no initializer: a second copy of it in the process is harmless
        cp(Base.Libc.Libdl.dlpath("libz"), own; follow_symlinks = true)
        run = joinpath(dir, "run", "lib", "libfake.so")
        mkpath(dirname(run))
        hardlink(own, run)
        pairs = ["run/lib/libfake.so" => "fake/lib/libfake.so"]
        f = joinpath(dir, "G.jl")
        write(f, "module G\n" * GRT.preload_text(pairs) * "end\n")
        m = include(f)
        @test isdefined(m, :_RunTree)
        @test any(l -> occursin(run, l), readlines("/proc/self/maps"))
        # linked again after the run tree was laid out: two files, refused
        rm(own); cp(Base.Libc.Libdl.dlpath("libz"), own; follow_symlinks = true)
        write(f, "module G2\n" * GRT.preload_text(pairs) * "end\n")
        err = try include(f); nothing catch e; e end
        @test err !== nothing && occursin("linked again after the run tree was laid out",
                                          sprint(showerror, err))
    end
end
end
