# =============================================================================
# A coroutine's frame type is not a struct of the wrapper, live (2026-12-12)
#
#     struct lazy_int { struct promise_type { … }; std::coroutine_handle<…> h; … };
#     lazy_int doubled(int x) { co_return 2 * x; }
#
# Each coroutine the library defines gives its DWARF a record LLVM made,
# `<linkage name>.coro_frame_ty`, every member artificial, with copies of the
# promise and the awaiters declared inside it. The wrapper emitted and
# exported each as a struct (53 on concurrencpp), nothing could construct or
# pass one, and the copies were second structs for real types. The build now
# leaves them out (`Compiler._compiler_made_record`), and a wrap of metadata
# built before drops them by the compiler's spelling
# (`Wrapper._drop_coroutine_frames!`).
#
# This builds test/coroutine_frame_test (`-std=c++20`) in a temporary copy,
# wraps it, runs the coroutines from a child and looks for the frames. The
# library-free half is test_coroutine_frames.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CORO_FRAME_DIR = joinpath(@__DIR__, "coroutine_frame_test")

# Whether the C++ compiler takes the fixture as C++20 coroutines at all.
coro_compiles() = success(pipeline(ignorestatus(`clang++ -std=c++20 -fsyntax-only $(joinpath(CORO_FRAME_DIR, "coro.cpp"))`);
                                   stdout = devnull, stderr = devnull))

if requires("a coroutine's frame type, live", :libJLCS, :clangxx)
if !coro_compiles()
    @testset "a coroutine's frame type, live (skipped: clang++ -std=c++20 does not compile the fixture)" begin
        @test_skip false
    end
else
@testset "A coroutine's frame type is not a struct of the wrapper, live" begin
    root = mktempdir()
    for f in ("coro.hpp", "coro.cpp")
        cp(joinpath(CORO_FRAME_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "minicoro"
    root = "$(escape_string(root))"

    [compile]
    source_files = ["$(escape_string(joinpath(root, "coro.cpp")))"]
    include_dirs = ["$(escape_string(root))"]
    flags = ["-O2", "-fPIC", "-std=c++20"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true
    allow_function_pointers = true

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    wrapper = joinpath(root, "julia", "Minicoro.jl")
    mpath = joinpath(root, "julia", "compilation_metadata.json")
    @test isfile(wrapper) && isfile(mpath)

    @testset "the build: no frame, no copy, the library's records kept" begin
        sd = RepliBuild._read_json(mpath)["struct_definitions"]
        @test !any(k -> occursin("coro_frame", k), keys(sd))
        @test !any(k -> startswith(k, "struct_mini") || startswith(k, "class_std"), keys(sd))
        @test haskey(sd, "lazy_int") && haskey(sd, "promise_type")
        @test !occursin("coro_frame", read(wrapper, String))
    end

    cases = ["coroutine_runs", "coroutine_throws", "no_frame_type", "library_types_kept"]
    function ask(label)
        @testset "$label" begin
            r = run_isolated(`$(joinpath(CORO_FRAME_DIR, "probe.jl")) $wrapper`)
            v = probe_verdicts(r.output)
            @test r.ok
            @test haskey(v, "PROBE_DONE")
            for n in cases
                @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
            end
            @test count(n -> haskey(v, n), cases) == length(cases)
        end
    end
    ask("asked from a child")

    @testset "metadata from before the build left frames out" begin
        meta = RepliBuild._read_json(mpath)
        rec(scopes, m) = Dict{String,Any}("kind" => "struct", "byte_size" => "0x28", "scopes" => Any[scopes...],
            "members" => Any[Dict{String,Any}("name" => m, "c_type" => "void *", "julia_type" => "Ptr{Cvoid}",
                                              "offset" => "0x0", "size" => 8)])
        sd = meta["struct_definitions"]
        sd["_ZN4mini7doubledEi.coro_frame_ty"] = rec([""], "__resume_fn")
        sd["struct_mini__lazy_int__promise_type"] = rec(["_ZN4mini7doubledEi.coro_frame_ty"], "__int_32")
        write(mpath, RepliBuild.JSON.json(meta))
        out = mktemp() do path, io
            redirect_stdout(io) do
                RepliBuild.wrap(toml)
            end
            flush(io)
            read(path, String)
        end
        @test occursin("2 coroutine frame type(s)", out)
        text = read(wrapper, String)
        @test !occursin("coro_frame", text)
        @test !occursin("struct_mini", text)
        ask("asked from a child, after the re-wrap")
    end
end
end # coro_compiles
end # requires
