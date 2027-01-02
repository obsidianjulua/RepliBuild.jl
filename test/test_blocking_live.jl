# =============================================================================
# `[wrap] blocking`: a function that waits is called so that the collector can
# run meanwhile, live (2026-12-31)
#
# During a plain `ccall` Julia's collector cannot run. A C function that waits
# for a thread which calls back into Julia, or for a lock another Julia thread
# holds, then never returned once that thread needed a collection: it waited for
# the caller, and the caller for it. So did a destructor, which the wrapper calls
# by itself when an object is collected.
#
# blocking_test/ has each such shape in C and in C++, and probe.jl calls one per
# child process. The same probes against wrappers of the same libraries whose
# recipe leaves the key out hang and are killed: without them a green run would
# not show that anything waited.
#
# Needs the C bucket; the C++ half needs libJLCS and clang++.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const BL_DIR = joinpath(@__DIR__, "blocking_test")

# The library built once, in a directory of its own, and wrapped without the key
# and with each list: (wrapper without, wrapper with, …).
function bl_build(name, language, source, lists...; extra = "")
    dir = mktempdir()
    for f in readdir(BL_DIR)
        endswith(f, ".jl") || cp(joinpath(BL_DIR, f), joinpath(dir, f))
    end
    toml = joinpath(dir, "replibuild.toml")
    recipe(key) = """
    [project]
    name = "$name"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-O2", "-fPIC"$(language == "cpp" ? ", \"-std=c++17\", \"-fstandalone-debug\"" : "")]$(language == "cpp" ? "\n    aot_thunks = true" : "")
    source_files = ["$source"]
    include_dirs = ["."]

    [link]
    optimization_level = "2"
    link_libraries = ["pthread"]

    [binary]
    type = "shared"

    [wrap]
    language = "$language"
    $key
    $extra
    """
    withenv("REPLIBUILD_JULIA_ENV" => "none") do
        redirect_stdout(devnull) do
            write(toml, recipe(""))
            RepliBuild.build(toml)
            map(enumerate(("", ("blocking = $(repr(l))" for l in lists)...))) do (i, key)
                write(toml, recipe(key))
                wrapper = RepliBuild.wrap(toml)
                cp(wrapper, joinpath(dir, "wrapper$i.jl"))
            end
        end
    end
end

# Each case's verdict, or "killed" where it did not answer in `seconds`.
function bl_cases(wrapper, cases, seconds)
    probe = joinpath(BL_DIR, "probe.jl")
    runs = asyncmap(c -> run_isolated(`--threads=4 $probe $wrapper $seconds $c`; timeout = 300, echo = false), cases; ntasks = 4)
    return map(zip(cases, runs)) do (c, r)
        v = get(probe_verdicts(r.output), c, nothing)
        v !== nothing && return c => v
        r.signal == Base.SIGKILL && occursin("CALLING", r.output) && return c => "killed"
        return c => "no answer: " * last(r.output, 2000)
    end
end

@testset "[wrap] blocking: a function that waits" begin
    @testset "C" begin
        (plain, waits, all_) = bl_build("waits", "c", "waits.c",
            ["bl_run", "bl_lock", "bl_rest", "bl_scale", "bl_dot", "bl_s?m", "bl_fail*"], ["*"]; extra = "[wrap.varargs]\nbl_sum = [[\"Cint\", \"Cdouble\"]]")
        hang = ["collects", "allocates", "lock"]
        @test bl_cases(waits, [hang; "values"], 60) == [c => "PASS" for c in [hang; "values"]]
        # The same calls as the wrapper made them before.
        @test bl_cases(plain, hang, 6) == [c => "killed" for c in hang]
        @test bl_cases(plain, ["values"], 60) == ["values" => "PASS"]
        # A function that jumps out of the call stays a plain one, whatever names it:
        # declared never to return, and one the compiler proves so.
        safe(w) = Set(m[1] for m in eachmatch(r"@gc_safe\(ccall\(\(:(\w+),", read(w, String)))
        @test "bl_failures" in safe(waits) && isempty(intersect(safe(waits), ["bl_fail", "bl_fail_with"]))
        @test issubset(["bl_failures", "bl_protected"], safe(all_)) && isempty(intersect(safe(all_), ["bl_fail", "bl_fail_with"]))
        @test bl_cases(waits, ["jumped", "unguarded"], 60) == ["jumped" => "PASS", "unguarded" => "PASS"]
        @test bl_cases(all_, ["jumped", "collects"], 60) == ["jumped" => "PASS", "collects" => "PASS"]
    end

    if requires("[wrap] blocking, C++", :libJLCS, :clangxx)
        @testset "C++" begin
            (plain, waits) = bl_build("pools", "cpp", "pool.cpp",
                ["bl::Pool::~Pool()", "~Held", "delete_gate(Gate*)", "bl::Runner::~Runner()", "wait_*"];
                extra = "shim_headers = [\"pool.hpp\"]")
            cases = ["released", "collected", "by_value", "by_value_collected", "shared", "deleter", "factory_collected",
                     "virtual", "virtual_delete", "thunk", "plain", "in_place"]
            @test bl_cases(waits, cases, 60) == [c => "PASS" for c in cases]
            @test bl_cases(plain, cases, 6) == [c => "killed" for c in cases]
        end
    end # requires
end
