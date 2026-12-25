# test/test_output_sets.jl — the set a rebuild writes, and how it replaces the
# one in place (`OutputSets`), on plain directories.
#
# A rebuild writes library, metadata, thunks and wrapper beside the output
# directory and moves them in together, so a package in use never has no wrapper
# and never a wrapper of one build beside the library of another. This file
# holds the moves: what a crash between two of them leaves, that the next build
# finishes it, what a failed build leaves, whose files are touched, what the
# project-hash marker says at each point, and which files a process that is
# loading the replaced wrapper is sent to. The real pipeline with readers
# running is test_rebuild_keeps_live.jl.

using Test
using RepliBuild

const _OS = RepliBuild.OutputSets
const _OS_CM = RepliBuild.ConfigurationManager
const _OS_C = RepliBuild.Compiler

_os_text(v) = """
    # Generated: 2026-01-01 00:00:0$v
    module Demo
    const LIBRARY_PATH = joinpath($(_OS.LOOKUP), "libdemo.so")
    const V = $v
    end
    """

# A project with set 1 in place, and its config.
function _os_project(; output = "julia", wrapper = true, language = "c", extra = "")
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "demo"
        root = "$dir"
        [paths]
        output = "$output"
        [wrap]
        language = "$language"
        $extra
        """)
    config = _OS_CM.load_config(joinpath(dir, "replibuild.toml"))
    out = _OS.output_dir(config)
    mkpath(out)
    wrapper && _os_fill(out, 1)
    return (dir, config, out)
end

function _os_fill(dir, v; names = ["libdemo.so", "compilation_metadata.json", "thunk_manifest.json"])
    foreach(n -> write(joinpath(dir, n), "$n $v"), names)
    write(joinpath(dir, "Demo.jl"), _OS.with_key(_os_text(v), joinpath(dir, "Demo.jl")))
end

_os_read(dir) = Dict(n => read(joinpath(dir, n), String) for n in readdir(dir) if isfile(joinpath(dir, n)))
_os_key(dir) = _OS._key_of(joinpath(dir, "Demo.jl"))

if !Sys.iswindows()       # a rebuild writes in place there (`stageable`)
# Whatever the caller's environment says: this file is about the default.
withenv("REPLIBUILD_REBUILD" => nothing) do
@testset "OutputSets: a rebuild's set replaces the one in place" begin

    @testset "paths name the place a file will have" begin
        next = _OS.next_dir("/p/julia")
        @test next == "/p/.replibuild_cache/julia.next"
        @test _OS.is_next(next) && _OS.is_next(next * "/libx.so") && !_OS.is_next(next * "er/libx.so")
        @test _OS.published(next) == "/p/julia"
        @test _OS.published(next * "/libx.so") == "/p/julia/libx.so"
        for p in ("/p/julia/libx.so", "/p/.replibuild_cache/a.ll", "/p/.replibuild_cache/julia.loading/k/libx.so")
            @test _OS.published(p) == p
        end
    end

    @testset "what is staged, and what writes in place as before" begin
        (_, config, _) = _os_project()
        @test _OS.stageable(config)
        withenv("REPLIBUILD_REBUILD" => "inplace") do
            @test !_OS.stageable(config)
        end
        (_, config, _) = _os_project(output = "out/gen")
        @test _OS.stageable(config)
        (_, config, _) = _os_project(wrapper = false)              # nothing to keep
        @test !_OS.stageable(config)
        (_, config, _) = _os_project(output = ".")                 # the project's own directory
        @test !_OS.stageable(config)
        (_, config, _) = _os_project(language = "rust", extra = "[rust]\nmanifest = \"Cargo.toml\"")
        @test config.rust !== nothing && !_OS.stageable(config)
    end

    @testset "the old set is untouched until the new one is published, whole" begin
        (dir, config, out) = _os_project()
        write(joinpath(out, "mine.txt"), "the user's")
        write(joinpath(out, "type_imports.json"), "only the old set has one")
        old = _os_read(out)
        next = _OS.start!(config)
        @test _OS.is_next(_OS_CM.get_output_path(next)) && _OS.output_dir(next) == out
        @test !_OS.pending(config)
        _os_fill(_OS_CM.get_output_path(next), 2)
        @test _os_read(out) == old
        _OS.built!(next)
        @test _OS.pending(config) && _OS.pending(next)
        @test _os_read(out) == old
        # `info` (and `build`, through the same function) names where the new files are.
        said = tempname()
        open(io -> redirect_stdout(() -> RepliBuild.info(joinpath(dir, "replibuild.toml")), io), said, "w")
        @test occursin(_OS.next_dir(out), read(said, String))
        @test isfile(joinpath(_OS.next_dir(out), "compilation_metadata.json"))
        _OS.publish!(next)
        new = _os_read(out)
        @test new["libdemo.so"] == "libdemo.so 2" && occursin("const V = 2", new["Demo.jl"])
        @test !haskey(new, "type_imports.json")                    # not a file of the new set
        @test new["mine.txt"] == "the user's"
        @test !_OS.pending(config) && !ispath(_OS.next_dir(out)) && !ispath(_OS.state_path(out))
    end

    @testset "a clean rebuild leaves the new set and nothing else" begin
        (dir, config, out) = _os_project()
        write(joinpath(out, "Renamed.jl"), "module Renamed end")
        mkpath(joinpath(out, "slices")); write(joinpath(out, "slices", "f.ll"), "")
        next = _OS.start!(config; clean = true)
        _os_fill(_OS_CM.get_output_path(next), 2)
        _OS.built!(next)                                           # keeps what kind of build it was
        @test isfile(joinpath(out, "Renamed.jl"))
        _OS.publish!(next)
        @test sort(readdir(out)) == ["Demo.jl", "compilation_metadata.json", "libdemo.so", "thunk_manifest.json"]
    end

    @testset "a failed build or wrap leaves the old set; a build that waits survives a failed wrap" begin
        (dir, config, out) = _os_project()
        old = _os_read(out)
        next = _OS.start!(config)
        write(joinpath(_OS_CM.get_output_path(next), "libdemo.so"), "half")
        _OS.abandon!(next)
        @test _os_read(out) == old
        @test !ispath(_OS.next_dir(out)) && !_OS.pending(config)
        # Killed outright: the leftovers are not a set, and the next start takes them away.
        next = _OS.start!(config)
        write(joinpath(_OS_CM.get_output_path(next), "libdemo.so"), "half")
        @test !_OS.pending(config)
        next = _OS.start!(config)
        @test isempty(readdir(_OS_CM.get_output_path(next)))
        _os_fill(_OS_CM.get_output_path(next), 2)
        _OS.built!(next)
        _OS.abandon!(next)
        @test _OS.pending(config)
    end

    @testset "a crash after $k of the renames is finished by the next recover!" for k in 0:4
        (dir, config, out) = _os_project()
        next = _OS_CM.get_output_path(_OS.start!(config))
        _os_fill(next, 2)
        cache = _OS_CM.get_cache_path(config)
        write(joinpath(cache, "project_hash"), "h2" * _OS.WAITING)
        # `publish!` as far as its k-th rename: the state file, then the moves
        # in its order, the wrapper last.
        entries = readdir(next)
        _OS._write_state(out, :publishing, false, entries)
        for n in sort(entries; by = n -> endswith(n, ".jl"))[1:k]
            mv(joinpath(next, n), joinpath(out, n); force = true)
        end
        @test occursin("const V = $(k == 4 ? 2 : 1)", read(joinpath(out, "Demo.jl"), String))
        # What a process that loads the package now is given is one set or the other.
        served = _OS.directory(out, _os_key(out))
        v = k == 4 ? 2 : 1
        @test read(joinpath(served, "libdemo.so"), String) == "libdemo.so $v"
        @test read(joinpath(served, "compilation_metadata.json"), String) == "compilation_metadata.json $v"
        _OS.recover!(config)
        @test _os_read(out)["libdemo.so"] == "libdemo.so 2"
        @test length(readdir(out)) == 4 && occursin("const V = 2", read(joinpath(out, "Demo.jl"), String))
        @test read(joinpath(cache, "project_hash"), String) == "h2"
        @test !ispath(_OS.state_path(out)) && !ispath(_OS.next_dir(out))
        _OS.recover!(config)                                       # nothing to do, and no harm
        @test length(readdir(out)) == 4
    end

    @testset "the project-hash marker says where the set it names is" begin
        (dir, config, out) = _os_project()
        valid(c, h) = _OS_C.is_project_cache_valid(c; hash = h)
        _OS_C.save_project_hash(config; hash = "h1")
        @test valid(config, "h1")
        next = _OS.start!(config)
        _os_fill(_OS_CM.get_output_path(next), 2)
        _OS.built!(next)
        _OS_C.save_project_hash(next; hash = "h2")
        @test valid(next, "h2")
        @test !valid(config, "h2")                                 # the library in place is not h2's
        # The waiting set is deleted by hand: nothing may call h2 built.
        saved = read(_OS_C._project_hash_path(config), String)
        _OS.discard!(config)
        @test !valid(config, "h2") && !valid(next, "h2")
        next = _OS.start!(config)
        _os_fill(_OS_CM.get_output_path(next), 2)
        _OS.built!(next)
        write(_OS_C._project_hash_path(config), saved)
        _OS.publish!(next)
        @test valid(config, "h2") && !valid(next, "h2")
    end

    @testset "a process loading the replaced wrapper is sent to its own set" begin
        (dir, config, out) = _os_project()
        k1 = _os_key(out)
        @test length(k1) == 16
        @test _OS.directory(out, k1) == out                        # no rebuild: the directory itself
        @test _OS.directory(out, "") == out
        next = _OS.start!(config)
        links = _OS.directory(out, k1)
        @test links == joinpath(_OS.loading_dir(out), k1)
        @test read(joinpath(links, "libdemo.so"), String) == "libdemo.so 1"
        @test !any(endswith(".jl"), readdir(links))
        nd = _OS_CM.get_output_path(next)
        _os_fill(nd, 2)
        k2 = _os_key(nd)
        @test k2 != k1
        _OS.publish!(next)
        # The old text still finds the old library; the new one its own.
        @test _OS.directory(out, k1) == links
        @test read(joinpath(links, "libdemo.so"), String) == "libdemo.so 1"
        @test _OS.directory(out, k2) == out
        # A failed rebuild: back to the directory itself.
        _OS.abandon!(_OS.start!(config))
        @test _OS.directory(out, k2) == out
        # A directory without any of this (a vendored copy) is itself.
        copy = joinpath(mktempdir(), "vendored"); cp(out, copy)
        @test _OS.directory(copy, k2) == copy
        # A precompile image outlives the links, so it gets the directory.
        _OS.start!(config)
        @test _OS.directory(out, k2) != out
        pkgs, depot, o = mktempdir(), mktempdir(), tempname()
        write(joinpath(pkgs, "OsConsumer.jl"), """
            module OsConsumer
            import RepliBuild
            const D = RepliBuild.OutputSets.directory($(repr(out)), "$k2")
            end
            """)
        run(pipeline(addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) -e "using OsConsumer; print(OsConsumer.D)"`,
                            "JULIA_LOAD_PATH" => "@:@stdlib:$pkgs",
                            "JULIA_DEPOT_PATH" => join([depot; DEPOT_PATH], ':'));
                     stdout = o, stderr = devnull))
        @test any(f -> endswith(f, ".ji"), (f for (_, _, fs) in walkdir(depot) for f in fs))   # it was precompiled
        @test read(o, String) == out
    end

    @testset "links older than any load go; the same text wrapped again keeps its names" begin
        (dir, config, out) = _os_project()
        root = _OS.loading_dir(out)
        old = joinpath(root, "0123456789abcdef"); mkpath(old)
        young = joinpath(root, "fedcba9876543210"); mkpath(young)
        run(`touch -d "2020-01-01" $old`)
        k1 = _os_key(out)
        _OS.start!(config)
        @test !isdir(old) && isdir(young)
        write(joinpath(out, "libdemo.so.tmp"), "relinked")
        mv(joinpath(out, "libdemo.so.tmp"), joinpath(out, "libdemo.so"); force = true)
        _OS.start!(config)
        @test read(joinpath(root, k1, "libdemo.so"), String) == "relinked"
        @test !ispath(joinpath(root, k1 * ".partial"))
    end

    @testset "the key is the text's, not the clock's or the directory's" begin
        text(t, d) = "# Generated: $t\nconst A = RepliBuild.OutputSets.directory(@__DIR__, \"\")\n" *
                     "\"generated_at\" => \"$t\"\nbaked = \"$d/julia/libdemo.so\"\n"
        w(t, d, in = "julia") = _OS.with_key(text(t, d), "$d/$in/Demo.jl")
        key(s) = match(r"DIR__, \"([0-9a-f]*)\"", s).captures[1]
        @test key(w("1", "/a")) == key(w("2", "/b")) != ""
        # Written into a waiting set, the text names the published paths.
        s2 = _OS.with_key(replace(text("1", "/a"), "/a/julia" => "/a/.replibuild_cache/julia.next"),
                          "/a/.replibuild_cache/julia.next/Demo.jl")
        @test s2 == w("1", "/a")
        @test _OS.with_key("module M end", "/a/julia/M.jl") == "module M end"
        # The generators' text carries the lookup, in both languages.
        for g in ("C/GeneratorC.jl", "Cpp/GeneratorCpp.jl")
            @test occursin("\$(OutputSets.LOOKUP)", read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", g), String))
        end
    end

    @testset "an explicit clean removes all of it; a clean rebuild keeps the output and its links" begin
        for output in ("julia", "out/gen")
            (dir, config, out) = _os_project(; output)
            _OS.start!(config)
            redirect_stdout(devnull) do
                RepliBuild.clean_internal(dir; deps = false, keep_output = out)
            end
            @test isfile(joinpath(out, "Demo.jl")) && isdir(_OS.loading_dir(out))
            @test output != "julia" || !ispath(_OS.next_dir(out))
            _OS.start!(config)
            redirect_stdout(devnull) do
                RepliBuild.clean(joinpath(dir, "replibuild.toml"); deps = false)
            end
            @test !ispath(_OS.next_dir(out)) && !ispath(_OS.loading_dir(out)) && !ispath(_OS.state_path(out))
            @test isdir(out) == (output != "julia")                # `clean` never took another directory
        end
    end
end
end # withenv
end # not Windows
