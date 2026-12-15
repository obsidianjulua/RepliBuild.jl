# =============================================================================
# The build does not load the library it built (2026-12-02)
#
# A load runs a library's static initializers, and a library may refuse a
# second one in a process: llama.cpp's ggml asserts that its terminate
# handler was not installed already. The build loaded the freshly linked file
# in its own process three ways: the check that every symbol resolves
# (`_assert_library_resolves`), the STL table's question about undefined
# members (`_resolved_through_library`), and from #174 the question about
# std::string's constructor (`_resolves_for_wrapper`). The session that built
# a library then loaded its wrapper: the same file again.
#
# Now the check loads in a child process, and the two questions are read from
# symbol tables. This file holds the pieces that need no compiler; the proof
# with a library that ends a process loading it twice is devtests'
# test_single_load_live.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _LC = RepliBuild.Compiler
const _LCDL = Base.Libc.Libdl

# Every call of `dlopen` inside the named function of `module Compiler`
# (`compiler_source()`: src/Builder/Compiler.jl and the files of Compiler/), as
# the expression it opens.
function _lc_opens(name::Symbol)
    src = compiler_source()
    opened = Any[]; found = Ref(false)
    isopen(f) = f === :dlopen || (f isa Expr && f.head === :. && f.args[end] == QuoteNode(:dlopen))
    function calls(ex)
        ex isa Expr || return
        if ex.head === :call && !isempty(ex.args) && isopen(ex.args[1])
            push!(opened, first(a for a in ex.args[2:end] if !(a isa Expr && a.head === :parameters)))
        end
        foreach(calls, ex.args)
    end
    fname(sig) = sig isa Symbol ? sig : sig isa Expr && sig.head in (:call, :where, :(::)) ? fname(sig.args[1]) : nothing
    function walk(ex)
        ex isa Expr || return
        if ex.head in (:function, :(=)) && length(ex.args) == 2 && ex.args[1] isa Expr &&
           ex.args[1].head in (:call, :where, :(::)) && fname(ex.args[1]) === name
            found[] = true
            calls(ex.args[2])
        else
            foreach(walk, ex.args)
        end
    end
    walk(Meta.parseall(src))
    found[] || error("no function `$name` in Compiler.jl")
    return opened
end

@testset "the build does not load the library it built" begin
    @testset "no function that asks about a built library opens it" begin
        for f in (:_assert_library_resolves, :_load_check_verdict, :_load_check_reading,
                  :_resolved_through_library, :_resolves_for_wrapper, :_reached_through_handle,
                  :_needed_cxx_runtimes, :_mark_string_constructors!)
            @test (f, _lc_opens(f)) == (f, Any[])
        end
        # The one open: a C++ runtime, by name.
        @test _lc_opens(:_found_in_runtimes!) == Any[:rt]
        # And the child's script is where the library is loaded.
        @test occursin("Libdl.dlopen(ARGS[1], Libdl.RTLD_NOW | Libdl.RTLD_LOCAL)", _LC._LOAD_CHECK_SCRIPT)
    end

    @testset "what the child said" begin
        R = _LC._load_check_reading
        @test R("RB_LOAD_CHECK ok\n\n", false) == (:ok, "")
        @test R("a library's own start-up output\nRB_LOAD_CHECK ok\n\n", false) == (:ok, "")
        @test R("RB_LOAD_CHECK refused\ncould not load library \"x\"\nx: undefined symbol: dl_error\n", false) ==
              (:refused, "could not load library \"x\"\nx: undefined symbol: dl_error")
        @test R("RB_LOAD_CHECK refused\r\ncould not load library\r\n", false) == (:refused, "could not load library")
        @test R("RB_LOAD_CHECK preload\ndep.dll: could not load library\n", false) ==
              (:preload, "dep.dll: could not load library")
        # No verdict line: the process ended, or was ended, while loading.
        @test R("once: the same library file was loaded twice in one process\n", false) ==
              (:died, "once: the same library file was loaded twice in one process")
        @test R("", false) == (:died, "")
        @test R("", true) == (:timed_out, "")
        # A verdict given is the verdict, however the process ended after it.
        @test first(R("RB_LOAD_CHECK ok\n\nterminate called at exit\n", true)) === :ok
    end

    @testset "the check, on files every host has" begin
        good = _LCDL.dlpath("libjulia")
        dir = mktempdir()
        notlib = joinpath(dir, "not_a_library.$(_LCDL.dlext)")
        write(notlib, "this is not a library\n")
        gone = joinpath(dir, "gone.$(_LCDL.dlext)")

        @test _LC._load_check_verdict(good; timeout = 120) == (:ok, "")
        (v, detail) = _LC._load_check_verdict(notlib; timeout = 120)
        @test v === :refused
        @test occursin("not_a_library", detail)
        @test first(_LC._load_check_verdict(gone; timeout = 120)) === :refused
        @test first(_LC._load_check_verdict(good, [notlib]; timeout = 120)) === :preload

        @test _LC._assert_library_resolves(good; timeout = 120) === nothing
        err = try
            _LC._assert_library_resolves(notlib; timeout = 120); nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing && occursin("not_a_library", err)
        err = try
            _LC._assert_library_resolves(good; preload = [notlib], timeout = 120); nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing && occursin("would not load", err)
        # Nothing of it stayed in this process.
        @test !any(p -> p == notlib, _LCDL.dllist())
    end

    @testset "what a handle reaches, read from tables" begin
        dir = mktempdir()
        # A file whose table cannot be read: "could not look", and the STL
        # question answers with nothing.
        gone = joinpath(dir, "gone.$(_LCDL.dlext)")
        @test _LC._reached_through_handle(gone, ["x"]) === nothing
        @test (@test_logs (:warn,) match_mode = :any _LC._resolved_through_library(gone, ["x"])) == Set{String}()

        llvm = _LCDL.dlpath(_LCDL.dlopen(Base.libllvm_path()))
        if _LC._runtime_defined_names(llvm) === nothing
            @info "no tool here reads a library's dynamic table: the real-library half is not checked"
        else
            # Its own exports, on every host.
            @test _LC._resolved_through_library(llvm, ["LLVMContextCreate", "no_such_symbol_anywhere"]) ==
                  Set(["LLVMContextCreate"])
            # A DLL's handle reaches nothing it imports.
            @test _LC._reached_through_handle(llvm, ["malloc"]; abi = :win64) == Set{String}()
            if RepliBuild.host_record_abi() !== :win64 && "libstdc++.so.6" in _LC._needed_cxx_runtimes(llvm)
                # ELF: a member libstdc++ exports is reached through a
                # library that names libstdc++, and not through one that
                # does not.
                ctor = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC1EPKcmRKS3_"
                @test _LC._resolved_through_library(llvm, [ctor]) == Set([ctor])
                @test _LC._resolved_through_library(_LCDL.dlpath("libjulia"), [ctor]) == Set{String}()
                # With the version suffix `nm` prints, nothing resolves.
                @test _LC._resolved_through_library(llvm, [ctor * "@GLIBCXX_3.4.21"]) == Set{String}()
            end
        end
    end
end
