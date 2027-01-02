# =============================================================================
# The flags a wrapped library is opened with (2026-12-31)
#
# A C wrapper, and a C++ one with compiled thunks, opened its library without
# `RTLD_DEEPBIND`. The process is then asked for the library's imports before the
# libraries it was linked with, and Julia's own `libopenlibm` answered `expf` and
# `pow`: other last digits than the same library gives a C program, and `errno`
# never set. A wrapper with JIT'd thunks had the flag, so one library had two
# answers by the kind of its wrapper.
#
# The flags are `LibraryOpen`'s now, and it leaves that one off where another
# allocator stands in front of the C library's. This file holds what they are, that
# the text of every kind of wrapper asks for them when it loads, and that no open
# in src/ names flags of its own but the ones listed here with their reason.
# test_library_open_live.jl calls the libraries.
# =============================================================================

using Test
using RepliBuild
using Libdl
using Logging: with_logger, NullLogger
import TOML
import JSON

const _LO = RepliBuild.LibraryOpen
const _LO_CM = RepliBuild.ConfigurationManager

# Every `dlopen(…)` call in `ex` => the RTLD_ names its arguments mention, or the
# question it puts to LibraryOpen.
_lo_text(ex) = replace(string(Base.remove_linenums!(deepcopy(ex))), r"\s+" => " ")
function _lo_opens(ex, found = Pair{String,Vector{Symbol}}[])
    named(x, s = Symbol[]) = (x isa Symbol && startswith(String(x), "RTLD_") ? push!(s, x) :
                              x isa QuoteNode ? named(x.value, s) : x isa Expr ? foreach(a -> named(a, s), x.args) : nothing; s)
    last_name(x) = x isa Expr && x.head === :. && x.args[2] isa QuoteNode ? x.args[2].value : x
    if ex isa Expr
        ex.head === :call && last_name(ex.args[1]) in (:dlopen, :dlopen_quiet) && push!(found, _lo_text(ex) => named(ex))
        foreach(a -> _lo_opens(a, found), ex.args)
    end
    return found
end

# The opens of `var` (`LIBRARY_PATH`) in a text, and whether each has the flags `asked`.
_lo_of(text, var, asked) = [occursin(_lo_text(Meta.parse(asked)), call) for (call, _) in _lo_opens(Meta.parseall(text))
                            if occursin(Regex("dlopen\\($var\\b"), call)]

function _lo_wrap(language, metadata; aot = false)
    mktempdir() do dir
        toml = joinpath(dir, "replibuild.toml")
        open(io -> TOML.print(io, Dict("project" => Dict("name" => "opened", "root" => dir),
                                       "compile" => Dict("aot_thunks" => aot),
                                       "wrap" => Dict("language" => language, "use_clang_jl" => false),
                                       "cache" => Dict("enabled" => false))), toml, "w")
        cfg = _LO_CM.load_config(toml)
        out = mkpath(_LO_CM.get_output_path(cfg))
        lib = joinpath(out, "libopened." * Libdl.dlext)
        write(lib, "stand-in library")
        open(io -> JSON.print(io, metadata), joinpath(out, "compilation_metadata.json"), "w")
        # A C wrapper uses a thunks library that is there; a C++ wrap compiles one.
        aot && write(joinpath(out, "libopened_thunks." * Libdl.dlext), "stand-in thunks")
        wrap() = RepliBuild.Wrapper.wrap_library(cfg, lib; aot_compile = (c, l; needed_symbols) -> true)
        return read(redirect_stdout(() -> with_logger(wrap, NullLogger()), devnull), String)
    end
end

_lo_function(name) = Dict{String,Any}(
    "name" => name, "mangled" => name, "demangled" => name, "class" => "", "is_method" => false, "is_vararg" => false,
    "nounwind" => true, "parameters" => Any[], "return_type_source" => "dwarf", "parameters_source" => "dwarf",
    "return_type" => Dict{String,Any}("julia_type" => "Cint", "c_type" => "int", "size" => 4))
_lo_metadata() = Dict{String,Any}("globals" => Dict{String,Any}(), "struct_definitions" => Dict{String,Any}(),
                                  "functions" => Any[_lo_function("op_version")])

@testset "the flags a wrapped library is opened with" begin
    @testset "one answer, as flags and as text" begin
        for scope in (:process, :own), now in (false, true)
            f = _LO.flags(scope; now)
            # (This process may itself run with another allocator.)
            @test (f & Libdl.RTLD_DEEPBIND != 0) == (_LO._in_front() == C_NULL)
            @test (f & Libdl.RTLD_GLOBAL != 0) == (scope === :process)
            @test (f & Libdl.RTLD_LOCAL != 0) == (scope === :own)
            @test (f & Libdl.RTLD_NOW != 0) == now
            @test (f & Libdl.RTLD_LAZY != 0) == !now
            @test Core.eval(@__MODULE__, Meta.parse(_LO.text(scope; now))) == f
            @test Core.eval(@__MODULE__, Meta.parse(_LO.inline(scope; now))) == f
        end
        for f in (_LO.flags, _LO.text, _LO.inline)
            @test_throws ArgumentError f(:global)
        end
        @test !occursin('\n', _LO.inline(:own))
    end

    @testset "an allocator in front of the C library's" begin
        known = _LO._INTERPOSER[]
        try
            _LO._INTERPOSER[] = "/opt/lib/liballoc.so"
            @test _LO.flags(:process) == Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL
            @test _LO.flags(:own; now = true) == Libdl.RTLD_NOW | Libdl.RTLD_LOCAL
            @test Core.eval(@__MODULE__, Meta.parse(_LO.text(:process))) == Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL
            _LO._INTERPOSER[] = ""
            @test _LO.flags(:process) == Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL | Libdl.RTLD_DEEPBIND
            # Asked again in every process: nothing of the one that precompiled is kept.
            _LO.__init__()
            @test _LO._INTERPOSER[] === nothing
            @test _LO.interposer() == (_LO._in_front() == C_NULL ? "" : _LO._file_of(_LO._in_front()))
            @test _LO._INTERPOSER[] !== nothing
        finally
            _LO._INTERPOSER[] = known
        end
        # The file an address is in, which the warning names.
        malloc = Libdl.dlsym(Libdl.dlopen(Sys.islinux() ? "libc.so.6" : Base.libllvm_path()), Sys.islinux() ? :malloc : :LLVMContextCreate)
        @test isfile(_LO._file_of(malloc))
    end

    @testset "the text of a wrapper: $what" for (what, language, aot) in
            (("C", "c", false), ("C, compiled thunks", "c", true), ("C++, plain calls", "cpp", false), ("C++, compiled thunks", "cpp", true))
        text = _lo_wrap(language, _lo_metadata(); aot)
        @test _lo_of(text, "LIBRARY_PATH", _LO.text(:process)) == [true]
        @test occursin(r"^\s*import RepliBuild\b"m, text)
        @test occursin("open_thunks_library(THUNKS_LIBRARY_PATH)", text) == aot
    end

    @testset "the text of a wrapper with no metadata, which has no RepliBuild" begin
        W = RepliBuild.Wrapper
        text = mktempdir() do dir
            write(joinpath(dir, "replibuild.toml"), "[project]\nname = \"opened\"\n")
            cfg = with_logger(() -> _LO_CM.load_config(joinpath(dir, "replibuild.toml")), NullLogger())
            W.generate_basic_module(cfg, joinpath(dir, "libopened.so"), W.SymbolInfo[], W.SymbolInfo[], "Opened",
                                    W.create_type_registry(cfg), false)
        end
        @test !occursin("RepliBuild.", replace(text, r"#.*" => "")) && _lo_of(text, "_LIB_PATH", _LO.inline(:process)) == [true]
    end

    @testset "what a wrapper opens before its library" begin
        ing = _LO_CM.IngestConfig("/x/libfoo.so", String[], ["dep"])
        text = RepliBuild.Wrapper._extra_link_libs_snippet((ingest = ing,))
        @test _lo_of(text, "_cand", _LO.text(:process)) == [true]
    end

    @testset "the graph module and the build's check" begin
        graph = RepliBuild.GraphRunTree.preload_text(["run/liba.so" => "a/liba.so"])
        @test occursin(_lo_text(Meta.parse(_LO.text(:own))), only(_lo_opens(Meta.parseall(graph)))[1])
        @test occursin(r"^\s*import RepliBuild$"m, graph)
        script = RepliBuild.Compiler._LOAD_CHECK_SCRIPT
        @test _lo_of(script, "ARGS", _LO.inline(:own; now = true)) == [true]
        @test _lo_of(script, "p", _LO.inline(:process; now = true)) == [true]
    end

    # An open that spells flags spells its own copy of the decision. These do, and
    # none of them is the open a wrapped library is used through.
    @testset "no other open in src/ names flags" begin
        allowed = Dict(
            "Wrapper/C/Tier1C.jl" => 3,                     # a look at the library, closed again (Tier 1)
            "IRGen/JITManager.jl" => 2,                     # libJLCS, and the C++ runtime by its name
            "Builder/Toolchain/EnvironmentDoctor.jl" => 2,  # libJLCS
            "Runtime/RustRuntime.jl" => 1,                  # the Rust thunks library, which imports nothing
        )
        seen = Dict{String,Int}()
        opens = 0
        for (root, _, files) in walkdir(RepliBuild.SRC_DIR), f in files
            endswith(f, ".jl") || continue
            rel = replace(relpath(joinpath(root, f), RepliBuild.SRC_DIR), '\\' => '/')
            text = read(joinpath(root, f), String)
            found = _lo_opens(Meta.parseall(text))
            opens += length(found)
            n = count(x -> !isempty(x[2]), found)
            n == 0 || (seen[rel] = n)
            # The text a generator writes is a string, which the parse does not read.
            rel in keys(allowed) || rel == "Runtime/LibraryOpen.jl" ||
                @test (rel, count(r"^(?!\s*#).*dlopen\(.*Libdl\.RTLD_"m, text)) == (rel, 0)
        end
        @test opens > 15
        @test seen == allowed
    end
end
