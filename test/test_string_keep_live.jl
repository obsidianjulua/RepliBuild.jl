# =============================================================================
# A std::string a function keeps a reference to, live (2026-12-12)
#
# The rules of test_string_keep.jl, on a library: string_keep_test is built and
# wrapped, and called from Julia in a child, through the JIT and through
# thunks compiled ahead of time.
#
#   * where the class deletes the overload for a temporary
#     (`hold(const std::string&&) = delete`: a member, a member whose string
#     is the second parameter, a constructor), a Julia string is an
#     ArgumentError that names the module's `std_string`, and nothing is built;
#   * a string from `std_string(text)` is kept by the function and reads back
#     the text, short and long, after the heap has been written over;
#   * the same class without the twin (`Peek`), a member that only reads, and
#     a free function (whose deleted overload leaves nothing in the debug
#     info) take a Julia string as before;
#   * the lasting string passes as itself at `std::string&` (a thunk and a
#     plain call, the change read back) and at `const std::string&`; by value
#     it is copied, so a callee that moves out of its parameter leaves it as
#     it was; where C takes `const char*`, its text; it is ended once, and
#     nothing leaks.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SKL_DIR = joinpath(@__DIR__, "string_keep_test")
const SKL_PROBES = ["julia_string_refused_where_cxx_deletes_the_temporary", "a_lasting_string_is_kept_while_it_lives",
                    "hold_from_and_the_constructor_take_it_too", "what_the_position_took_still_passes",
                    "no_deleted_twin_takes_a_julia_string", "a_free_function_keeps_a_lasting_string",
                    "a_writer_changes_the_lasting_string", "by_value_and_by_const_reference",
                    "it_is_a_julia_string", "released_once_and_refused_after", "ended_once_nothing_leaks"]

# Regenerated each run: it holds absolute, machine-local paths.
function skl_toml(aot::Bool)
    path = joinpath(SKL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "sk"
    root = "$(escape_string(SKL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(SKL_DIR, "src", "keep.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(SKL_DIR, "src")))"]
    aot_thunks = $(aot)

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    shim_headers = ["keep.h"]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    return path
end

function skl_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("a std::string a function keeps a reference to, live", :libJLCS, :clangxx)
@testset "A std::string a function keeps a reference to, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(SKL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = skl_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                  m === nothing ? "no function $name" : String(m.captures[1]))

    @testset "the build records the deleted twins" begin
        rows = meta["record_abi"]["Keep"]["methods"]
        deleted = sort!([String(r["symbol"]) for r in rows if r["deleted"] == true])
        # hold(const string&&), hold_from(int, string&&), Keep(const string&&).
        @test length(deleted) == 3
        @test all(s -> occursin("4hold", s) || occursin("9hold_from", s) || occursin("KeepC4", s), deleted)
        # A free function's deleted overload leaves nothing: no row, no function.
        @test !any(f -> occursin("remember", String(f["mangled"])) && occursin("EOK", String(f["mangled"])),
                   meta["functions"])
    end

    @testset "the wrapper: refused where the twin is deleted, and nowhere else" begin
        for f in ("sk_Keep_hold", "sk_Keep_hold_from", "sk_Keep_Keep")
            b = body(f)
            @test occursin("RepliBuild.StdStrings.kept_string(s, \"$f\", \"Sk.std_string\")", b)
            @test something(findfirst("kept_string", b), typemax(Int):typemax(Int)) < findfirst("string_arg", b)
        end
        for f in ("sk_Peek_hold", "sk_Keep_measure", "sk_remember", "sk_length_of", "sk_count_a")
            @test occursin("string_arg", body(f)) && !occursin("kept_string", body(f))
        end
        @test count("kept_string(", code) == 3
        # A lasting string is copied where the string is taken by value, and
        # only there.
        for f in ("sk_count_a", "sk_consume")
            @test occursin("string_arg(RepliBuild.StdStrings.by_value(s), ", body(f))
        end
        @test count("StdStrings.by_value(", code) == 2
        # One maker, not exported.
        @test count("\nstd_string(text::AbstractString) =", code) == 1
        @test !occursin(r"export[^\n]*\bstd_string\b", code)
    end

    @testset "called from Julia, through the JIT" begin
        skl_check_probe(run_isolated(`$(joinpath(SKL_DIR, "probe_keep.jl")) $wrapper jit`; timeout = 900), SKL_PROBES)
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(skl_toml(true))
        @test isfile(aot_wrapper)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        skl_check_probe(run_isolated(`$(joinpath(SKL_DIR, "probe_keep.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], SKL_PROBES))
    end
end
end # requires
