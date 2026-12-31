# =============================================================================
# A system struct a function fills through a pointer, live (2026-12-31)
#
#     int addr_make(int port, struct sockaddr_in *out);
#
# The wrapper had `struct sockaddr_in end` for a struct of a system header that
# only a pointer reaches, so `Ref(sockaddr_in())` gave C no bytes to write its
# sixteen to, and the process died in a later collection (the Hub's libuv).
#
# This builds test/system_struct_test as C and as C++ in a temporary copy, wraps
# it and drives it from a child (probe.jl), which dies without the fix. The
# library-free half is test_pointee_records.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SYSTEM_STRUCT_DIR = joinpath(@__DIR__, "system_struct_test")

function system_struct_build(lang)
    root = mktempdir()
    source = lang == "c" ? "lib.c" : "lib.cpp"
    cp(joinpath(SYSTEM_STRUCT_DIR, source), joinpath(root, source))
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "sysstruct$lang"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O2"$(lang == "c" ? "" : ", \"-std=c++17\"")]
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
    return joinpath(root, "julia", lang == "c" ? "Sysstructc.jl" : "Sysstructcpp.jl")
end

const SYSTEM_STRUCT_CASES = Dict(
    "c" => ["ref_of_a_struct", "every_storage", "the_heap_is_whole", "a_held_struct_keeps_its_shape", "timespec",
            "values_are_c_s", "an_opaque_position_takes_what_it_took", "a_system_union", "struct_stat_beside_stat",
            "declared_only", "handed_out_only_has_its_size"],
    "cpp" => ["ref_of_a_struct", "every_storage", "the_heap_is_whole", "a_held_struct_keeps_its_shape", "timespec",
              "a_std_class_behind_a_pointer", "a_tag_is_a_value"])

# The C half needs no libJLCS: the wrapper is plain calls.
for (lang, needs) in ("c" => (), "cpp" => (:clangxx, :libJLCS))
    if requires("system structs behind a pointer, $lang", needs...)
        @testset "system structs behind a pointer, $lang" begin
            wrapper = system_struct_build(lang)
            run = run_isolated(`$(joinpath(SYSTEM_STRUCT_DIR, "probe.jl")) $lang $wrapper`; timeout = 600)
            verdicts = probe_verdicts(run.output)
            @test sort(filter(!=("PROBE_DONE"), collect(keys(verdicts)))) == sort(SYSTEM_STRUCT_CASES[lang])
            for case in SYSTEM_STRUCT_CASES[lang]
                @test (case, get(verdicts, case, "did not run")) == (case, "PASS")
            end
            @test occursin("PROBE_DONE", run.output)
        end
    end
end
