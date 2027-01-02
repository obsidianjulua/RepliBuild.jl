# =============================================================================
# A wrapped library gets its math from the library it was linked with, live
# (2026-12-31)
#
# deepbind_test/ is a library that calls `expf`, `tanhf`, `powf`, `pow`, `exp` and
# `log`, and another one it links. It is wrapped as C, as C++ with compiled thunks
# and as C++ with JIT'd ones, and each wrapper has to give what a C program linked
# with the same file gives: the bits of 400,000 results in one number, and the
# `errno` two calls set. Julia's own math functions differ in both, which the
# `opened_before` case shows: the library opened first without the flag.
#
# The same probe asks what the flag could have broken: a Julia function the
# library calls, one copy of a library two wrappers share, and in C++ an exception
# that leaves the library, one caught inside it, text, and one C++ runtime.
#
# And the one process where the flag is left off: with another allocator in front
# of the C library's (interposer.c, preloaded), a library that did not see it would
# free the C library's `strdup` into the wrong one and end the process.
#
# Linux. Needs clang; the C++ half needs libJLCS and clang++.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const LO_DIR = joinpath(@__DIR__, "deepbind_test")
const LO_PROBE = joinpath(LO_DIR, "probe.jl")

# Build `sources` in a directory of their own and wrap them once per entry of
# `thunks` (compiled ahead of time or not): (directory, wrappers).
function lo_build(name, language, sources; links = "", thunks = (false,))
    dir = mktempdir()
    foreach(f -> cp(joinpath(LO_DIR, f), joinpath(dir, f)), sources)
    toml = joinpath(dir, "replibuild.toml")
    recipe(aot) = """
    [project]
    name = "$name"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-O2", "-fPIC"]
    source_files = $(repr(sources))
    aot_thunks = $aot

    [link]
    optimization_level = "2"
    $links

    [binary]
    type = "shared"

    [wrap]
    language = "$language"
    """
    wrappers = withenv("REPLIBUILD_JULIA_ENV" => "none") do
        redirect_stdout(devnull) do
            map(enumerate(thunks)) do (i, aot)
                write(toml, recipe(aot))
                i == 1 && RepliBuild.build(toml)
                cp(RepliBuild.wrap(toml), joinpath(dir, "julia", "wrapper$i.jl"))
            end
        end
    end
    return joinpath(dir, "julia"), wrappers
end

# What the library gives a C program linked with that very file.
function lo_native(dir, base)
    exe = joinpath(mktempdir(), "native")
    run(`clang $(joinpath(LO_DIR, "native.c")) -o $exe $(joinpath(dir, "liblo_math.so")) -Wl,-rpath,$dir -Wl,-rpath,$base`)
    return join(split(readchomp(`$exe`)), ',')
end

lo_verdicts(wrapper, base, native, case) =
    probe_verdicts(run_isolated(`$LO_PROBE $wrapper $base $native $case`; timeout = 300).output)

const LO_MEMORY = ["strdup", "freed_here", "libc_free"]
const LO_BOTH = ["sum", "errno", "callback", "one_copy", LO_MEMORY...]
const LO_CXX = ["exception", "caught_inside", "text", "thunk", "one_runtime"]

function lo_check(wrapper, base, native, cases; names)
    for case in cases
        v = lo_verdicts(wrapper, base, native, case)
        @test haskey(v, "PROBE_DONE")
        for n in names
            @test (case, n, get(v, n, "no PROBE line")) == (case, n, "PASS")
        end
    end
end

# The same with the allocator preloaded. A probe that ends the process has fewer
# PROBE lines, which are failures here.
function lo_interposed(wrapper, base, native, allocator; names)
    r = withenv("LD_PRELOAD" => allocator) do
        run_isolated(`$LO_PROBE $wrapper $base $native interposed`; timeout = 300)
    end
    v = probe_verdicts(r.output)
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    # Said once, for two wrapped libraries, and by the file's name.
    @test count("The memory allocator of this process is not the C library's", r.output) == 1
    @test occursin("`malloc` is $allocator", r.output)
end

if Sys.islinux() && requires("a wrapped library's math functions", :clang)
@testset "a wrapped library's own dependencies answer its calls" begin
    (base_dir, (base,)) = lo_build("lo_base", "c", ["base.c"])
    links = "link_dirs = [$(repr(base_dir))]\nlink_libraries = [\"lo_base\", \"m\"]"

    allocator = joinpath(mktempdir(), "libinterposer.so")
    run(`clang -O2 -fno-builtin-malloc -fno-builtin-calloc -shared -fPIC $(joinpath(LO_DIR, "interposer.c")) -o $allocator`)
    interposed = ["as_before", "counted", "callback", "one_copy", LO_MEMORY...]

    @testset "C" begin
        (dir, (wrapper,)) = lo_build("lo_math", "c", ["math_calls.c"]; links)
        native = lo_native(dir, base_dir)
        lo_check(wrapper, base, native, ("first", "base_first"); names = LO_BOTH)
        lo_interposed(wrapper, base, native, allocator; names = interposed)
        # Not vacuous: opened first as it used to be, the library gives Julia's answers.
        v = lo_verdicts(wrapper, base, native, "opened_before")
        @test startswith(get(v, "sum", ""), "FAIL") && startswith(get(v, "errno", ""), "FAIL")
        @test get(v, "callback", "") == get(v, "one_copy", "") == "PASS"
    end

    if requires("a wrapped C++ library's math functions", :libJLCS, :clangxx)
        @testset "C++" begin
            (dir, (aot, jit)) = lo_build("lo_math", "cpp", ["math_calls.c", "throws.cpp"]; links, thunks = (true, false))
            @test isfile(joinpath(dir, "liblo_math_thunks.so"))
            native = lo_native(dir, base_dir)
            # A compiled thunk calls its own library's function, whatever was loaded first.
            run(`clang++ -shared -fPIC $(joinpath(LO_DIR, "decoy.cpp")) -o $(joinpath(dir, "libdecoy.so"))`)
            lo_check(aot, base, native, ("first", "base_first", "decoy"); names = [LO_BOTH; LO_CXX; "one_dialect"])
            lo_interposed(aot, base, native, allocator; names = [interposed; LO_CXX; "one_dialect"])
            lo_interposed(jit, base, native, allocator; names = [interposed; LO_CXX; "one_dialect"])
            lo_check(jit, base, native, ("first",); names = [LO_BOTH; LO_CXX; "one_dialect"])
        end
    end # requires
end
end # requires
