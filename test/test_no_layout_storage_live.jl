# =============================================================================
# Storage of a type with no layout, at any pointer, live (2026-12-31)
#
#     int name_get(int port, struct sockaddr *out);
#     name_get(80, Vector{sockaddr_storage}(undef, 1))
#
# The wrapper has no layout for `struct sockaddr_storage`, so the vector is 0 bytes.
# It was refused at a `struct sockaddr_storage *` alone, and C wrote 16 bytes over
# other Julia memory here (the Hub's libuv).
#
# Builds test/no_layout_storage_test as C and as C++ in a temporary copy, wraps it
# and drives it from a child, which asks the library whether a call reached it. The
# library-free half is test_no_layout_storage.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const NO_LAYOUT_DIR = joinpath(@__DIR__, "no_layout_storage_test")

function no_layout_build(lang)
    root = mktempdir()
    source = "lib.$lang"
    cp(joinpath(NO_LAYOUT_DIR, source), joinpath(root, source))
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "nolayout$lang"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$source"]
    include_dirs = ["."]

    [link]
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    return joinpath(root, "julia", lang == "c" ? "Nolayoutc.jl" : "Nolayoutcpp.jl")
end

const NO_LAYOUT_CASES = ["the_type_has_no_layout", "an_array_at_another_pointer", "any_storage_at_void",
                         "real_storage_is_filled", "what_passed_passes"]

# The C half needs no libJLCS: the wrapper is plain calls.
for (lang, needs) in ("c" => (), "cpp" => (:clangxx, :libJLCS))
    if requires("storage of a type with no layout, $lang", needs...)
        @testset "storage of a type with no layout, $lang" begin
            wrapper = no_layout_build(lang)
            text = read(wrapper, String)
            # C++ has both call paths.
            lang == "cpp" && @test occursin("ccall((:_Z8name_get", text) && occursin(r"_Z10name_get_t\w*_thunk", text)
            run = run_isolated(`$(joinpath(NO_LAYOUT_DIR, "probe.jl")) $lang $wrapper`; timeout = 600)
            verdicts = probe_verdicts(run.output)
            cases = lang == "c" ? NO_LAYOUT_CASES : vcat(NO_LAYOUT_CASES, "a_struct_of_the_caller_s_at_a_thunk")
            for case in cases
                @test (case, get(verdicts, case, "did not run")) == (case, "PASS")
            end
            @test occursin("PROBE_DONE", run.output)
        end
    end
end
