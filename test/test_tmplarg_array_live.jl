# =============================================================================
# Records holding an array of a class template with an enumerator argument, by
# value, live (2026-12-31)
#
# Every GLM matrix is one: `vec<4, float, (glm::qualifier)0>[4]`. The SysV
# classifier took the `(` inside the template arguments for a function
# pointer's, so the member was no array and no record it knew. A record of 16
# bytes or less was refused; one aligned to 16 by a SIMD member was stated
# `mem:8`, so C++ read it from the wrong stack slot (another number on every
# run) or was given a misaligned buffer for its return, which an aligned store
# faults on. Beside it, two spellings with the same misreading: a member whose
# template arguments hold a function pointer (`Slot<int (*)(int)>`) was taken
# for the pointer, and an array of function pointers for one.
#
# tmplarg_array_test's records cross by value both ways, through the JIT's
# thunks and through compiled ones, each beside a twin with an `int` argument,
# which was always right. The expected values come from a C++ program built
# from the same header. A wrap-side reading: a re-wrap is enough. The unit
# half is in test_sysv_record_abi.jl. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const TMPLARG_ARRAY_DIR = joinpath(@__DIR__, "tmplarg_array_test")

if requires("Arrays of a template record with an enumerator argument, live", :libJLCS, :clangxx)
@testset "Arrays of a template record with an enumerator argument, live" begin
    src(f) = joinpath(TMPLARG_ARRAY_DIR, "src", f)
    mktempdir() do dir
        exe = joinpath(dir, "truth")
        run(RepliBuild.LLVMEnvironment.llvm_cmd(
            `clang++ -std=c++17 -O1 -w -o $exe $(src("truth.cpp")) $(src("cells.cpp"))`))
        truth = joinpath(dir, "truth.txt")
        write(truth, read(`$exe`, String))
        want = Dict(String(a) => b for (a, b) in split.(eachline(truth)))
        # The twins are the same bytes, so C++ gives them the same numbers.
        for (a, b) in ("sum_SmallEnum" => "sum_SmallSame", "odd_BigNeg" => "odd_BigSame", "make_HugeEnum" => "make_HugeSame")
            @test want[a] == want[b]
        end

        records = ["SmallEnum", "SmallNeg", "SmallShort", "SmallGrid", "SmallSame", "MidEnum", "MidSame",
                   "BigEnum", "BigNeg", "BigShort", "BigSame", "HugeEnum", "HugeSame"]
        names = vcat(["$(k)_$r" for r in records for k in ("sum", "odd", "even", "make")],
                     ["aligned_$r" for r in records if startswith(r, "Big") || startswith(r, "Huge")],
                     ["mixed", "slot", "steps"])

        toml_path = joinpath(TMPLARG_ARRAY_DIR, "replibuild.toml")
        for aot in (false, true)
            # Regenerated each run: it holds absolute, machine-local paths.
            write(toml_path, """
            [project]
            name = "tmplarg_array"
            root = "$(escape_string(TMPLARG_ARRAY_DIR))"

            [compile]
            flags = ["-std=c++17", "-fPIC", "-O1", "-fstandalone-debug"]
            source_files = ["$(escape_string(src("cells.cpp")))"]
            include_dirs = ["$(escape_string(dirname(src("cells.cpp"))))"]
            aot_thunks = $aot

            [link]
            optimization_level = "2"

            [wrap]
            language = "cpp"
            """)
            RepliBuild.build(toml_path)
            wrapper = RepliBuild.wrap(toml_path)
            @test !occursin("ABI Safety Trap", read(wrapper, String))
            # The spellings this test is about are what the compiler wrote.
            md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
            held(r) = only(md["struct_definitions"][r]["members"])["c_type"]
            @test held("SmallEnum") == "Cell<2, (Tag)1>[2]"
            @test held("SmallNeg") == "Cell<2, (Tag)-1>[2]"
            @test held("BigShort") == "ShortVec<4, (short)-3>[2]"
            @test held("BigSame") == "SameVec<4, 1>[2]"
            @test held("HoldsSlot") == "Slot<int (*)(int)>"

            r = run_isolated(`$(joinpath(TMPLARG_ARRAY_DIR, "probe.jl")) $wrapper $truth`)
            v = probe_verdicts(r.output)
            @test r.ok
            @test haskey(v, "PROBE_DONE")
            for n in names
                @test (aot, n, get(v, n, "no PROBE line")) == (aot, n, "PASS")
            end
            @test count(n -> haskey(v, n), names) == length(names) == 61
        end
    end
end
end # requires
