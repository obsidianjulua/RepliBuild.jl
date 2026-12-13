# test_thunk_manifest.jl — the C++ generator writes thunk_manifest.json in JIT
# mode too, and an AOT wrap compiles its thunks from the set it just derived.
#
# The manifest is the set of functions the wrapper dispatches through a Tier-2
# thunk. JITManager reads it to compile only those. Only wrap can compute it.
#
# 1c4255b moved the write ahead of the AOT assert but inside the `aot_thunks`
# branch. Generator.jl turns a wrap whose thunks library is missing (a failed AOT
# link) into a JIT wrap, so that wrap recorded nothing and the next build emitted
# the same unfiltered thunk set and failed the same way.
#
# AOT thunks used to be compiled at the end of build, before any wrap had derived
# that set: the first build guessed it, the first wrap refused or fell back to
# JIT, and only a second build and wrap converged. They are compiled by wrap's
# last stage now. The testsets below hold the stage's contract with a stand-in
# stage; test_aot_thunks.jl (devtests) runs the real one.
#
# Library-free: synthetic metadata drives the generator directly.

using Test
using RepliBuild
using Libdl
import TOML
import JSON

const _TM_W  = RepliBuild.Wrapper
const _TM_CM = RepliBuild.ConfigurationManager
# Any real file will do: the generator only names it and hashes it.
const _TM_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
const _TM_THUNKS = Set(["_Z8rb_alphav", "_Z7rb_betav"])

# A C++ function that is not noexcept, which routes it to Tier 2.
function _tm_tier2_row(mangled::String, demangled::String)
    row = only(RepliBuild.Compiler.parse_function_signatures(
        [Dict{String,Any}("mangled" => mangled, "demangled" => demangled)]))
    row["parameters"]  = Dict{String,Any}[]
    row["return_type"] = Dict{String,Any}("julia_type" => "Cint", "c_type" => "int", "size" => 4)
    row["is_vararg"]   = false
    return row
end

function _tm_config(dir::String; aot::Bool=false)
    toml = joinpath(dir, "replibuild.toml")
    compile = aot ? Dict("aot_thunks" => true) : Dict{String,Any}()
    open(toml, "w") do io
        TOML.print(io, Dict(
            "project" => Dict("name" => "manifestprobe", "root" => dir),
            "compile" => compile,
            "link"    => Dict("enable_lto" => false),
            "wrap"    => Dict("language" => "cpp"),
            "types"   => Dict("strictness" => "warn", "allow_unknown_structs" => true),
            "cache"   => Dict("enabled" => false)))
    end
    return _TM_CM.load_config(toml)
end

_tm_metadata() = Dict{String,Any}(
    "functions" => [_tm_tier2_row("_Z8rb_alphav", "rb_alpha()"),
                    _tm_tier2_row("_Z7rb_betav", "rb_beta()")],
    "globals" => Dict{String,Any}(),
    "struct_definitions" => Dict{String,Any}())

_tm_manifest_set(path) = Set{String}(String.(RepliBuild._read_json(path)["function_thunks"]))

@testset "thunk manifest is written in JIT mode" begin
    mktempdir() do dir
        cfg = _tm_config(dir)
        @test !cfg.compile.aot_thunks          # JIT is the default; this is the case under test

        (_, needed) = _TM_W.generate_introspective_module_cpp(
            cfg, _TM_LIB, _tm_metadata(), "ManifestProbe", _TM_W.create_type_registry(cfg), false)

        # Both really went to Tier 2; otherwise an empty manifest would pass below.
        @test needed == _TM_THUNKS

        path = joinpath(_TM_CM.get_output_path(cfg), "thunk_manifest.json")
        @test isfile(path)
        if isfile(path)
            @test _tm_manifest_set(path) == _TM_THUNKS
        end
    end
end

@testset "the AOT stage gets the generator's thunk set, after the manifest" begin
    mktempdir() do dir
        cfg = _tm_config(dir; aot = true)
        @test cfg.compile.aot_thunks
        manifest = joinpath(_TM_CM.get_output_path(cfg), "thunk_manifest.json")

        calls = Set{String}[]
        on_disk = Ref{Any}(nothing)
        stage = function (needed)
            push!(calls, Set{String}(needed))
            on_disk[] = isfile(manifest) ? _tm_manifest_set(manifest) : nothing
            return false                       # wrote no library
        end
        @test_throws _TM_W.AOTStageFailed _TM_W.generate_introspective_module_cpp(
            cfg, _TM_LIB, _tm_metadata(), "ManifestProbe", _TM_W.create_type_registry(cfg),
            false, joinpath(dir, "libmanifestprobe_thunks." * Libdl.dlext); aot_stage = stage)

        @test length(calls) == 1               # once per wrap, not per call site
        @test !isempty(calls) && only(calls) == _TM_THUNKS
        @test on_disk[] == _TM_THUNKS          # the manifest was written first
    end
end

@testset "wrap_library: AOT is wrap's last stage, with a JIT fallback" begin
    # The default stage is ThunkBuilder's, looked up when the wrap runs.
    @test _TM_W._thunk_builder() === RepliBuild.ThunkBuilder

    mktempdir() do dir
        cfg = _tm_config(dir; aot = true)
        out = _TM_CM.get_output_path(cfg)
        mkpath(out)
        lib = joinpath(out, "libmanifestprobe." * Libdl.dlext)
        write(lib, "stand-in library")
        open(joinpath(out, "compilation_metadata.json"), "w") do io
            JSON.print(io, _tm_metadata())
        end
        thunks = joinpath(out, "libmanifestprobe_thunks." * Libdl.dlext)

        # A stage that writes no library: the wrap goes on with JIT dispatch.
        calls = Tuple{Any,String,Set{String}}[]
        failing(c, l; needed_symbols) = (push!(calls, (c, l, needed_symbols)); false)
        wrapper = @test_logs (:warn, r"AOT thunks were not compiled") match_mode=:any begin
            _TM_W.wrap_library(cfg, lib; aot_compile = failing)
        end
        @test length(calls) == 1
        if length(calls) == 1
            (c, l, needed) = only(calls)
            @test c.compile.aot_thunks && l == lib
            @test needed == _TM_THUNKS
        end
        text = read(wrapper, String)
        @test !occursin("invoke_aot_ptr", text)
        @test !occursin("THUNKS_HANDLE", text)
        @test _tm_manifest_set(joinpath(out, "thunk_manifest.json")) == _TM_THUNKS

        # A stage that reports success without the library: the export check
        # still refuses, and the JIT wrapper written above is left in place.
        before = read(wrapper, String)
        err = try
            _TM_W.wrap_library(cfg, lib; aot_compile = (c, l; needed_symbols) -> true)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("thunks library is missing", err)
        @test occursin(basename(thunks), err)
        @test read(wrapper, String) == before
    end
end

# A failed AOT stage is the wrap's, said once whichever generation ran it.
#
# The name screen may generate the wrapper twice (a library name Julia knows
# that the wrapper's own text does not use: here a function `error`), and holds
# what each generation logs until its text stands. The stage runs once per
# thunk set, in the first generation, and when it failed, both its own warning
# and the JIT fallback's were logged inside that generation and dropped with
# it: `wrap` wrote a JIT wrapper and said nothing (yamlcpp, whose
# `YAML::Exception` makes every wrap generate twice). The stage's outcome is
# now recorded beside the generations (`_recorded_aot_stage`) and reported
# after them (`_report_aot_failure`), with the reason it gave.
#
# Negative check: release the stage's records into the generation again
# (`_release_logs(held)` on failure too, no `failure[]`) and the two-generation
# testset finds no warning.

const _TM_REASON_EXC = ErrorException(
    "Failed to parse MLIR module (87 lines).\nA copy of the module text is at:\n  /tmp/x.mlir\n\nMLIR reported:\n" *
    "error: loc(\"/x/.debug/mlir/jlcs_1.mlir\":82:1): redefinition of symbol named '_Z8rb_alphav'")
const _TM_REASON = "Failed to parse MLIR module (87 lines): error: redefinition of symbol named '_Z8rb_alphav'"

# Wrap with a stage that fails the way ThunkBuilder's does: a warning carrying
# the exception, and no library. Returns the calls, the log records, stdout and
# the wrapper's text.
function _tm_failed_wrap(meta)
    dir = mktempdir()
    cfg = _tm_config(dir; aot = true)
    out = _TM_CM.get_output_path(cfg)
    mkpath(out)
    lib = joinpath(out, "libmanifestprobe." * Libdl.dlext)
    write(lib, "stand-in library")
    open(io -> JSON.print(io, meta), joinpath(out, "compilation_metadata.json"), "w")
    calls = Ref(0)
    failing(c, l; needed_symbols) = (calls[] += 1; @warn("AOT MLIR compilation failed.", exception = _TM_REASON_EXC); false)
    logger = Test.TestLogger(min_level = Base.CoreLogging.Info)
    said = Ref("")
    wrapper = mktemp() do path, io
        w = redirect_stdout(io) do
            Base.CoreLogging.with_logger(() -> _TM_W.wrap_library(cfg, lib; aot_compile = failing), logger)
        end
        close(io)
        said[] = read(path, String)
        w
    end
    msgs = String[string(r.message) for r in logger.logs]
    return (calls = calls[], msgs = msgs, logs = logger.logs, said = said[], text = read(wrapper, String))
end

_tm_count(msgs, pat) = count(m -> occursin(pat, m), msgs)

@testset "a failed AOT stage is reported once, whichever generation ran it" begin
    for (label, meta, twice) in (
            ("one generation", _tm_metadata(), false),
            ("two generations", let m = _tm_metadata()
                 push!(m["functions"], _tm_tier2_row("_Z5errorv", "error()"))
                 m
             end, true))
        @testset "$label" begin
            r = _tm_failed_wrap(meta)
            # The case under test: the screen did (or did not) generate again.
            @test occursin("names: generating again", r.said) == twice
            @test r.calls == 1                                   # once per wrap
            # The stage's own warning, with its exception, exactly once ...
            @test _tm_count(r.msgs, "AOT MLIR compilation failed.") == 1
            i = findfirst(==("AOT MLIR compilation failed."), r.msgs)
            @test i !== nothing && get(Dict(r.logs[i].kwargs), :exception, nothing) === _TM_REASON_EXC
            # ... then the fallback, with the reason, exactly once.
            @test _tm_count(r.msgs, "AOT thunks were not compiled") == 1
            @test _tm_count(r.msgs, "libmanifestprobe_thunks.$(Libdl.dlext) is absent; emitting JIT " *
                                    "dispatch. The AOT stage failed: " * _TM_REASON) == 1
            # wrap's last lines say the wrapper is a JIT one, and why.
            @test count("  aot: no libmanifestprobe_thunks", r.said) == 1
            @test occursin("  aot: no libmanifestprobe_thunks.$(Libdl.dlext), the AOT stage failed ($_TM_REASON); " *
                           "Manifestprobe.jl dispatches through the JIT\n  wrap: Manifestprobe.jl", r.said)
            # So does the wrapper, once, in its header; and it is a JIT one.
            @test count("# Dispatch: JIT.", r.text) == 1
            @test occursin("# Metadata: compilation_metadata.json\n# Dispatch: JIT. [compile] aot_thunks asked " *
                           "for libmanifestprobe_thunks.$(Libdl.dlext), and the AOT stage failed: $_TM_REASON\n",
                           r.text)
            @test !occursin("invoke_aot_ptr", r.text)
            @test Meta.parseall(r.text).head === :toplevel
        end
    end
end

@testset "_recorded_aot_stage: a stage that succeeds says what it said, where it said it" begin
    failure = Ref{Any}(nothing)
    calls = Ref(0)
    ok_stage = needed -> (calls[] += 1; @info("aot from the stage"); true)
    staged = _TM_W._recorded_aot_stage(ok_stage, failure, "/x/libp_thunks.so")
    @test_logs (:info, "aot from the stage") @test staged(["b", "a"]) === true
    @test failure[] === nothing
    @test_logs @test staged(["a", "b"]) === true            # the same set: not run again, nothing said
    @test calls[] == 1
    # A failure holds what it logged, and the reason, for the report.
    bad = _TM_W._recorded_aot_stage(needed -> (@warn("AOT MLIR compilation failed.", exception = _TM_REASON_EXC); false),
                                    failure, "/x/libp_thunks.so")
    @test_logs @test bad(["a"]) === false                     # held, not said here
    @test failure[] !== nothing && failure[].reason == _TM_REASON && failure[].thunks_lib == "/x/libp_thunks.so"
    @test length(failure[].records) == 1
    # A stage that throws says what it said, and the error goes on.
    failure[] = nothing
    boom = _TM_W._recorded_aot_stage(needed -> (@warn("said before"); error("boom")), failure, "/x/l.so")
    @test_logs (:warn, "said before") @test_throws ErrorException boom(["a"])
    @test failure[] === nothing
end

@testset "_aot_failure_reason" begin
    rec(level, msg; kw...) = ((level, msg, Main, :g, :id, "f", 1), pairs((; kw...)))
    W = Base.CoreLogging.Warn
    @test _TM_W._aot_failure_reason([rec(W, "AOT MLIR compilation failed."; exception = _TM_REASON_EXC)]) == _TM_REASON
    # One line, no `error:` after it: that line (ThunkBuilder's own checks name the thunk there).
    dup = ErrorException("the thunk module for libp.so defines 1 function symbol(s) more than once: _ZN1A1fEv")
    @test _TM_W._aot_failure_reason([rec(W, "x"; exception = dup)]) == sprint(showerror, dup)
    @test _TM_W._aot_failure_reason([rec(W, "Cannot AOT compile thunks: metadata not found.")]) ==
          "Cannot AOT compile thunks: metadata not found."
    # Info lines are not a reason; nothing at all says so.
    @test _TM_W._aot_failure_reason([rec(Base.CoreLogging.Info, "  aot: progress")]) ==
          "the stage wrote no thunks library and logged no reason"
end
