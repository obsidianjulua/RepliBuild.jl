# =============================================================================
# A dependency's folders and the system's headers (2026-12-31)
#
# A git dependency put its `src/` on the include path as `-I`, which is searched
# before the system's folders: zelda3's `src/features.h` was what `<stdio.h>`
# got for glibc's `<features.h>`, and no file compiled. A local dependency left
# `src/` out, so the same tree had two include paths. Now both kinds add the
# same folders, and one that holds a header with a name the C library's own
# headers include is searched after the system's for `#include <...>`
# (`Compiler.late_include_dirs`, `ConfigurationManager.include_args`).
#
# No system toolchain: the C half asks the bundled clang. Needs git, on
# repositories made here. test_include_shadow_live.jl builds and calls.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _IS_C  = RepliBuild.Compiler
const _IS_CM = RepliBuild.ConfigurationManager
const _IS_DR = RepliBuild.DependencyResolver

const _IS_GIT_ENV = ("GIT_CONFIG_GLOBAL" => (Sys.iswindows() ? "NUL" : "/dev/null"), "GIT_CONFIG_NOSYSTEM" => "1",
                     "GIT_AUTHOR_NAME" => "t", "GIT_AUTHOR_EMAIL" => "t@example.invalid",
                     "GIT_COMMITTER_NAME" => "t", "GIT_COMMITTER_EMAIL" => "t@example.invalid")

function _is_repo(dir, files)
    for (p, text) in files
        mkpath(dirname(joinpath(dir, p)))
        write(joinpath(dir, p), text)
    end
    withenv(_IS_GIT_ENV...) do
        for a in (`init -q`, `add -A`, `commit -q -m lib`, `tag v1`)
            run(pipeline(RepliBuild.Tools.tool_cmd(`git -C $dir $a`); stdout = devnull))
        end
    end
    return dir
end

"The configuration of a project whose one dependency is `repo`, resolved, and the dependency's root."
function _is_resolve(kind, repo; include_dirs = String[], flags = ["-O2"])
    proj = realpath(mktempdir())
    dep = kind == "git" ? "url = $(repr("file://" * repo))\ntag = \"v1\"" : "path = $(repr(repo))"
    toml = joinpath(proj, "replibuild.toml")
    write(toml, """
        [project]
        name = "shadow"
        root = "."
        [dependencies.lib]
        type = "$kind"
        $dep
        [compile]
        flags = [$(join(repr.(flags), ", "))]
        include_dirs = [$(join(repr.(include_dirs), ", "))]
        [wrap]
        language = "c"
        """)
    cfg = redirect_stdout(devnull) do
        withenv(() -> _IS_DR.resolve_dependencies(_IS_CM.load_config(toml)), _IS_GIT_ENV...)
    end
    return cfg, kind == "git" ? joinpath(proj, ".replibuild_cache", "deps", "lib") : repo
end

"`cfg` with no folder marked as added by a dependency: what the command line and keys were before."
function _is_unmarked(cfg)
    c = cfg.compile
    compile = _IS_CM.CompileConfig((f === :auto_include_dirs ? String[] : getfield(c, f)
                                    for f in fieldnames(typeof(c)))...)
    return typeof(cfg)((f === :compile ? compile : getfield(cfg, f) for f in fieldnames(typeof(cfg)))...)
end

const _IS_PLAIN = ["src/lib.c" => "int f(void) { return 1; }\n", "src/own.h" => "\n", "include/lib.h" => "int f(void);\n"]

@testset "a dependency's folders and the system's headers" begin
    @testset "the arguments" begin
        args = _IS_CM.include_args
        # Nothing late: the arguments every project had.
        @test args(["/d", "/d/include"], String[], ["-I/x"]) == ["-I/d", "-I/d/include"]
        # A quoted include sees every folder in the old order, the flags' first;
        # an angle one sees the late folder after the system's.
        @test args(["/c", "/d", "/d/src"], ["/d/src"], ["-O2", "-I/x", "-I", "/y"]) ==
              ["-iquote", "/x", "-iquote", "/y", "-iquote", "/c", "-iquote", "/d", "-iquote", "/d/src",
               "-I/c", "-I/d", "-idirafter", "/d/src"]
    end

    @testset "what the compiler answers, read" begin
        verbose = """
            #include "..." search starts here:
            #include <...> search starts here:
             /usr/lib/gcc/x/../../include/c++/16
             /usr/include
            End of search list.
            """
        deps = "p.o: /tmp/p.c /usr/include/stdio.h \\\n  /usr/include/bits/types.h \\\n  /usr/lib/gcc/x/../../include/c++/16/vector\n"
        @test _IS_C._header_names(verbose, deps) == ["bits/types.h", "stdio.h", "vector"]
        @test isempty(_IS_C._header_names("", deps))
        # The language standard and the sysroot decide the headers; -I, -O and defines do not.
        @test _IS_C._system_header_flags(["-O2", "-std=c11", "-I/x", "-DX", "--sysroot", "/s", "-nostdinc"]) ==
              ["-std=c11", "--sysroot", "/s", "-nostdinc"]
    end

    @testset "one tree, one include path" begin
        repo = _is_repo(realpath(mktempdir()), _IS_PLAIN)
        paths = map(["git", "local"]) do kind
            cfg, root = _is_resolve(kind, repo)
            @test isempty(_IS_C.late_include_dirs(cfg))
            # No clash: the command line and both keys are those of a build that
            # knows nothing of this.
            @test _IS_C.include_args(cfg) == ["-I" * d for d in cfg.compile.include_dirs]
            old = _is_unmarked(cfg)
            @test isempty(old.compile.auto_include_dirs) && !isempty(cfg.compile.auto_include_dirs)
            @test _IS_C.compute_compile_fingerprint(cfg) == _IS_C.compute_compile_fingerprint(old)
            @test _IS_C.compute_project_hash(cfg) == _IS_C.compute_project_hash(old)
            relpath.(cfg.compile.include_dirs, root)
        end
        @test paths[1] == paths[2] == [".", "include", "src"]
    end

    @testset "a folder holding a C library header's name" begin
        for name in ("features.h", "time.h"), kind in ("git", "local")
            repo = _is_repo(realpath(mktempdir()), [_IS_PLAIN; "src/$name" => "enum { A = 1 };\n"])
            cfg, root = _is_resolve(kind, repo)
            src = joinpath(root, "src")
            @test _IS_C.late_include_dirs(cfg) == [src]
            args = _IS_C.include_args(cfg)
            @test args[(end - 3):end] == ["-I$root", "-I$(joinpath(root, "include"))", "-idirafter", src]
            @test !("-I$src" in args)
            # Both keys follow the command line.
            old = _is_unmarked(cfg)
            @test _IS_C.include_args(old) == ["-I" * d for d in cfg.compile.include_dirs]
            @test _IS_C.compute_compile_fingerprint(cfg) != _IS_C.compute_compile_fingerprint(old)
            @test _IS_C.compute_project_hash(cfg) != _IS_C.compute_project_hash(old)
        end
    end

    @testset "what keeps the folder first" begin
        clash = [_IS_PLAIN; "src/features.h" => "enum { A = 1 };\n"]
        repo = _is_repo(realpath(mktempdir()), clash)
        # The recipe names the folder, in its own spelling.
        cfg, _ = _is_resolve("local", repo; include_dirs = [joinpath(repo, "include", "..", "src")])
        @test isempty(_IS_C.late_include_dirs(cfg))
        # The project does without the system's headers.
        cfg, _ = _is_resolve("local", repo; flags = ["-nostdinc"])
        @test isempty(_IS_C.late_include_dirs(cfg))
        # The header is a wrapper that brings the system's in, and a name the C
        # library's headers never include is the library's own copy.
        for (name, text) in ("stdint.h" => "#include_next <stdint.h>\n", "regex.h" => "int mine;\n", "zlib.h" => "int mine;\n")
            repo = _is_repo(realpath(mktempdir()), [_IS_PLAIN; "src/$name" => text])
            cfg, _ = _is_resolve("git", repo)
            @test isempty(_IS_C.late_include_dirs(cfg))
        end
    end

    @testset "looked at once, by any number of threads" begin
        repo = _is_repo(realpath(mktempdir()), _IS_PLAIN)
        cfg, _ = _is_resolve("local", repo)
        @test isempty(_IS_C.late_include_dirs(cfg))
        # A compile in the middle of a build does not look at the folders again...
        write(joinpath(repo, "src", "time.h"), "enum { A = 1 };\n")
        answers = fetch.([Threads.@spawn(_IS_C.include_args(cfg)) for _ in 1:64])
        @test all(==(["-I" * d for d in cfg.compile.include_dirs]), answers)
        # ...and the start of the next one does.
        @test _IS_C.late_include_dirs(cfg; fresh = true) == [joinpath(repo, "src")]
        @test "-idirafter" in _IS_C.include_args(cfg)
        text = TestSupport.compiler_source()
        @test occursin(r"late_include_dirs\(config; fresh = true\).*?project_hash = compute_project_hash"s, text)
    end

    @testset "the marked folders are no recipe key" begin
        repo = _is_repo(realpath(mktempdir()), [_IS_PLAIN; "src/features.h" => "enum { A = 1 };\n"])
        src = joinpath(repo, "src")
        toml = joinpath(realpath(mktempdir()), "replibuild.toml")
        text(extra) = """
            [project]
            name = "nokey"
            root = "."
            [compile]
            include_dirs = [$(repr(src))]
            $extra
            [wrap]
            language = "c"
            """
        write(toml, text("auto_include_dirs = [$(repr(src))]"))
        cfg = _IS_CM.load_config(toml)
        # Spelled in a recipe it is any unknown key: no effect.
        @test isempty(cfg.compile.auto_include_dirs)
        @test _IS_C.include_args(cfg) == ["-I$src"]
        # The resolved configuration, which has some, is saved without them.
        resolved, _ = _is_resolve("local", repo)
        @test !isempty(resolved.compile.auto_include_dirs)
        _IS_CM.save_config(resolved)
        @test !occursin("auto_include", read(resolved.config_file, String))
        @test !any(k -> occursin("auto_include", k[2]), RepliBuild.Discovery.PRESERVED_TOML_KEYS)
    end

    @testset "a project scanned in place" begin
        scan(files) = begin
            dir = _is_repo(joinpath(realpath(mktempdir()), "scanned"), files)
            redirect_stdout(() -> RepliBuild.discover(dir), devnull)
            _IS_CM.TOML.parsefile(joinpath(dir, "replibuild.toml"))["compile"], dir
        end
        # No clash: the file discover always wrote.
        c, _ = scan(_IS_PLAIN)
        @test c["include_dirs"] == [".", "include", "src"]
        @test c["flags"] == ["-fPIC"]
        # A clash: the folder is written as one searched after the system's, and
        # a quoted include looks where it did, in the same order.
        c, dir = scan([_IS_PLAIN; "src/features.h" => "enum { A = 1 };\n"; "tools/t.h" => "\n"])
        @test c["include_dirs"] == [".", "include", "tools"]
        @test c["flags"] == ["-fPIC", "-iquote", ".", "-iquote", "include", "-iquote", "src", "-idirafter", "src"]
        @test !haskey(c, "auto_include_dirs")
        @test _IS_C._flag_late_dirs(c["flags"]) == ["src"]
        @test isempty(_IS_C._flag_late_dirs(["-idirafter", "src", "-O2"]))
        # The author's list is the author's: the same folder written there stays first.
        toml = joinpath(dir, "replibuild.toml")
        write(toml, replace(read(toml, String), "\"tools\"]" => "\"tools\", \"src\"]"))
        cfg = _IS_CM.load_config(toml)
        @test "-I" * joinpath(dir, "src") in _IS_C.include_args(cfg)
        @test isempty(_IS_C.late_include_dirs(cfg))
    end
end
