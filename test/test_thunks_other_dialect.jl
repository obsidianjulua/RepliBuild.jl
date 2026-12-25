# test_thunks_other_dialect.jl — which libJLCS a thunks library was linked
# against, read from the file, and what the wrapper's user is told.
#
# A thunks library linked against a libJLCS of another soname must never be
# opened: the loader would bring that libJLCS in beside the one in use. So
# `JITManager.open_thunks_library` asks the file first (`_other_jlcs_needed`)
# and lets the JIT serve the thunks (`_serve_by_jit`). This holds the decision
# and the text on stand-in files; test_thunks_other_dialect_live.jl loads a
# wrapper that way and calls through it.

using Test
using RepliBuild
import Libdl

const _TO_JM = RepliBuild.JITManager
const _TO_ABI = RepliBuild.JLCSLibrary.ABI_VERSION

@testset "which libJLCS a thunks library needs" begin
    mktempdir() do dir
        lib(name, text) = (p = joinpath(dir, name); write(p, text); p)
        never(_) = error("a file that names this dialect's libJLCS was asked for more")
        needs(names...) = _ -> collect(String, names)
        ask(p, needed; own = "libJLCS.so.4") = _TO_JM._other_jlcs_needed(p; own, needed)

        same = lib("libsame_thunks.so", "\x7fELF..\0libsame.so\0libJLCS.so.4\0libc.so.6\0")
        old = lib("libold_thunks.so", "\x7fELF..\0libold.so\0libJLCS.so.3\0libc.so.6\0")
        # Not the name, only text that has it in front.
        longer = lib("liblonger_thunks.so", "\x7fELF..\0libJLCS.so.40\0")

        # The usual answer starts no process.
        @test ask(same, never) === nothing
        if Sys.islinux()
            @test ask(old, needs("libold.so", "libJLCS.so.3", "libc.so.6")) == "libJLCS.so.3"
            @test ask(longer, needs("libJLCS.so.40")) == "libJLCS.so.40"
            @test ask(old, needs("libJLCS.so.23.1jl")) == "libJLCS.so.23.1jl"
        end
        # No libJLCS among its dependencies, a section nothing could read, a
        # wrapped project called JLCS, a file that is not there: opened as ever.
        @test ask(old, needs("libold.so", "libc.so.6")) === nothing
        @test ask(old, needs()) === nothing
        @test ask(old, needs("libJLCS_thunks.so")) === nothing
        @test ask(joinpath(dir, "absent_thunks.so"), never) === nothing
        # The default is this checkout's dialect.
        own = lib("libown_thunks.so", "\0libJLCS.so.$(_TO_ABI)\0")
        @test _TO_JM._other_jlcs_needed(own; needed = never) === nothing
    end
end

@testset "a library's dependencies are read from the file" begin
    if Sys.islinux()
        # Julia's own LLVM: an ELF library on every host this runs on.
        llvm = first(filter(p -> occursin("libLLVM", basename(p)), Libdl.dllist()))
        needed = RepliBuild.Compiler._needed_libraries(llvm)
        @test any(startswith("libc.so"), needed)
        @test _TO_JM._other_jlcs_needed(llvm) === nothing
    end
    mktempdir() do dir
        p = joinpath(dir, "not_a_library.so")
        write(p, "text")
        @test isempty(RepliBuild.Compiler._needed_libraries(p))
        @test isempty(RepliBuild.Compiler._needed_libraries(joinpath(dir, "absent.so")))
    end
end

@testset "why the JIT cannot serve a library" begin
    mktempdir() do dir
        thunks = joinpath(dir, "libpkg_thunks.so")
        write(thunks, "thunks")
        served = "libJLCS.so.$(first(_TO_JM.SERVED_DIALECTS))"
        reason() = _TO_JM._serve_by_jit(thunks, served)
        engines = length(_TO_JM.GLOBAL_JIT.engines)
        # Only a dialect listed by a decision is served: never this one's
        # neighbours by default, a newer one, or a library from before the
        # dialect had a soname. Asked before anything else is looked at.
        @test !(_TO_ABI in _TO_JM.SERVED_DIALECTS)
        for unlisted in ("libJLCS.so.0", "libJLCS.so.$(_TO_ABI + 1)", "libJLCS.so.23.1", "libJLCS.so.23.1jl")
            said = _TO_JM._serve_by_jit(thunks, unlisted)
            @test said isa String && occursin("not known to fit", said)
        end
        @test occursin("dialect 0", _TO_JM._serve_by_jit(thunks, "libJLCS.so.0"))
        @test occursin("wrapped library is not beside it", reason())
        write(joinpath(dir, "libpkg.so"), "library")
        @test occursin("compilation_metadata.json", reason())
        write(joinpath(dir, "compilation_metadata.json"), "{}")
        # A call by the file's path opens the file, whatever handle `__init__` got.
        write(joinpath(dir, "Pkg.jl"), """
        const THUNKS_LIBRARY_PATH = let baked = "/made/here/libpkg_thunks.so"
        end
        f(x) = ccall((:thunk__ZN1S1fEv, THUNKS_LIBRARY_PATH), Cint, (Ptr{Cvoid},), x)
        """)
        @test occursin("by its path", reason())
        # None of these reached the JIT.
        @test length(_TO_JM.GLOBAL_JIT.engines) == engines
        @test isempty(_TO_JM._JIT_SERVED_WARNED)
    end
end

@testset "what the user is told" begin
    mktempdir() do dir
        project = mkpath(joinpath(dir, "my \"project\"", "julia"))
        toml = joinpath(dirname(project), "replibuild.toml")
        write(toml, "")
        baked = joinpath(project, "libpkg_thunks.so")
        text = "module Pkg\nconst THUNKS_LIBRARY_PATH = let baked = $(repr(baked))\nend\nend\n"
        write(baked, "thunks")
        write(joinpath(project, "Pkg.jl"), text)
        # Another wrapper in the folder, with no thunks of its own.
        write(joinpath(project, "Aaa.jl"), "module Aaa\nconst THUNKS_LIBRARY_PATH = let baked = \"\"\nend\nend\n")

        w = _TO_JM._wrapper_of(baked)
        @test w !== nothing && w.file == joinpath(project, "Pkg.jl") && w.baked == baked
        said = _TO_JM._served_by_jit_message(baked, "libJLCS.so.$(_TO_ABI - 1)", w, 1.26)
        @test occursin(joinpath(project, "Pkg.jl"), said)
        @test occursin("dialect $(_TO_ABI - 1)", said) && occursin("dialect $(_TO_ABI)", said)
        @test occursin("RepliBuild.wrap($(repr(toml)))", said)
        @test occursin("1.3 s", said)
        @test !occursin("copy the files", said)

        # A copy in an application: wrap where it was made, then copy again.
        app = mkpath(joinpath(dir, "app", "lib"))
        foreach(f -> cp(joinpath(project, f), joinpath(app, f)), ("Pkg.jl", "libpkg_thunks.so"))
        there = joinpath(app, "libpkg_thunks.so")
        said = _TO_JM._served_by_jit_message(there, "libJLCS.so.23.1", _TO_JM._wrapper_of(there), 1.0)
        @test occursin(joinpath(app, "Pkg.jl"), said) && occursin(repr(toml), said)
        @test occursin("copy the files it writes in $project", said)
        @test occursin("an older dialect (libJLCS.so.23.1)", said)

        # Nothing beside it names it, and no project to point at.
        alone = joinpath(mkpath(joinpath(dir, "alone")), "libpkg_thunks.so")
        write(alone, "thunks")
        @test _TO_JM._wrapper_of(alone) === nothing
        said = _TO_JM._served_by_jit_message(alone, "libJLCS.so.3", nothing, 1.0)
        @test occursin(alone, said) && occursin("RepliBuild.wrap(", said)
    end
end

@testset "the file is asked before it is opened" begin
    jm = read(joinpath(RepliBuild.SRC_DIR, "IRGen", "JITManager.jl"), String)
    body = jm[first(findfirst("function open_thunks_library", jm)):end]
    body = body[1:first(findfirst("\nend\n", body))]
    asked = findfirst("_other_jlcs_needed(thunks_path)", body)
    opened = findfirst("dlopen(thunks_path", body)
    @test asked !== nothing && opened !== nothing && first(asked) < first(opened)
end
