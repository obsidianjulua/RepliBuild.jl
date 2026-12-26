# =============================================================================
# A Julia string wherever C++ takes, writes or returns text, live (2026-12-25)
#
# The rules of test_text_positions.jl on a library, text_positions_test: built, wrapped and
# called from Julia in a child, through the JIT and through thunks compiled ahead of time.
#
#   a `std::string&` the function writes, vectors, views and lists of views of characters,
#   paths, wide and UTF strings with 2-, 3- and 4-byte code points and a surrogate pair, a
#   class of the library's that owns its characters, members, overloads beside each, and
#   nothing left allocated.
#
# And plain.cpp, which has none of it: its wrapper names no type of <filesystem>.
#
# Negative checks: make `CxxTexts.written!` return `result` alone ("a_ref_the_function_writes"
# fails), `CxxTexts.settle!` do nothing ("a_class_that_owns_its_characters" fails until a
# collection), or `Wrapper._text_positions` refuse nothing ("a_path_beside_others" fails: a
# string is ambiguous).
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const TPL_DIR = joinpath(@__DIR__, "text_positions_test")
const TPL_PROBES = ["a_ref_the_function_writes", "a_ref_after_a_throw", "a_bare_string_is_refused", "an_object_that_keeps_it",
                    "the_objects_that_passed_still_do",
                    "beside_a_const_string", "strings_as_views", "views_come_back_as_strings", "views_over_garbage_collected_strings",
                    "views_beside_strings", "paths", "a_path_that_lasts", "a_path_beside_others", "every_encoding_and_back",
                    "text_that_is_not_valid", "wide_text_written_and_held", "wide_beside_others", "a_class_that_owns_its_characters",
                    "members", "nothing_leaks"]

# Regenerated each run: it holds absolute, machine-local paths.
function tpl_toml(name::String, source::String, aot::Bool)
    path = joinpath(TPL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "$(name)"
    root = "$(escape_string(TPL_DIR))"

    [compile]
    flags = ["-std=c++20", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(TPL_DIR, "src", source)))"]
    aot_thunks = $(aot)

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    return path
end
function tpl_clean()
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(TPL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
end
function tpl_check(r)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in TPL_PROBES
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(TPL_PROBES)
end

if requires("a Julia string at every text position, live", :libJLCS, :clangxx)
@testset "A Julia string at every text position, live" begin
    @testset "the unit compiles under every dialect a library may use" begin
        O = RepliBuild.OwnershipUnit
        named(id, t, h) = Dict{String,Any}("id" => id, "key" => t, "text" => true, "text_key" => t, "expr" => t, "from" => "t", "headers" => [h])
        rows = [named(1, "std::wstring", "<string>"), named(2, "std::u16string", "<string>"), named(3, "std::string", "<string>"),
                named(4, "std::vector<char>", "<vector>"), named(5, "std::pair<const char*, std::size_t>", "<utility>")]
        more = [named(6, "std::filesystem::path", "<filesystem>"), named(7, "std::wstring_view", "<string_view>"),
                named(8, "std::vector<std::string>", "<vector>")]
        mktempdir() do dir
            src = joinpath(dir, "own.cpp")
            clang = RepliBuild.BuildBridge.find_executable("clang++")
            for (flags, rs) in ((["-std=c++11"], rows), (["-std=c++23"], vcat(rows, more)), (["-std=c++17", "-fno-exceptions", "-fno-rtti"], vcat(rows, more)))
                write(src, O.unit_text(sort!(unique(String[h for r in rs for h in r["headers"]])), rs))
                ir = joinpath(dir, "own.ll")
                rm(ir; force = true)
                run(ignorestatus(`$clang $flags -Wall -Wextra -Werror -S -emit-llvm -o $ir $src`))
                @test isfile(ir)
                got = Dict(k => (v.flags, v.unit) for (k, v) in O.text_facts(ir))
                # (Whether bytes are text is not the compiler's to say: `std::vector<char>` is
                # never nominated.)
                delete!(got, 4)
                want = Dict(1 => (5, 4), 2 => (5, 2), 3 => (5, 1), 5 => (0, 0))
                length(rs) > 5 && merge!(want, Dict(6 => (5, 1), 7 => (7, 4), 8 => (0, 0)))
                @test got == want
            end
        end
    end

    tpl_clean()
    toml_path = tpl_toml("tp", "texts.cpp", false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]
    @testset "the compiler says which types are text" begin
        unit(k) = only(v["unit"] for (n, v) in own["texts"] if startswith(n, k))
        @test (unit("path"), unit("Label"), unit("basic_string<char8_t"), unit("basic_string<char16_t"), unit("basic_string<char32_t")) == (1, 1, 1, 2, 4)
        @test unit("basic_string<wchar_t") == sizeof(Cwchar_t)
        @test all(v["view"] == startswith(n, "basic_string_view<") for (n, v) in own["texts"])
        views = [k for (k, v) in own["arrays"] if haskey(v["leaf"], "views")]
        @test length(views) == 3 && all(k -> occursin("basic_string_view<", k), views)
        @test !any(s -> startswith(s["key"], "text "), own["skipped"])
    end
    probe = joinpath(TPL_DIR, "probe_texts.jl")
    @testset "called from Julia, thunks compiled at load" begin
        tpl_check(run_isolated(`$probe $wrapper`; timeout = 600))
    end
    @testset "called from Julia, thunks compiled ahead of time" begin
        wrapper = RepliBuild.wrap(tpl_toml("tp", "texts.cpp", true))
        @test occursin("_THUNK_SLOTS", read(wrapper, String))
        tpl_check(run_isolated(`$probe $wrapper`; timeout = 600))
    end

    @testset "a library with none of it has nothing new" begin
        tpl_clean()
        toml_path = tpl_toml("plain", "plain.cpp", false)
        redirect_stdout(devnull) do
            RepliBuild.build(toml_path)
        end
        wrapper = RepliBuild.wrap(toml_path)
        code = read(wrapper, String)
        unit = joinpath(TPL_DIR, ".replibuild_cache", "replibuild_own.cpp")
        @test isfile(unit) && !occursin("filesystem", read(unit, String)) && !occursin("txt_", read(unit, String))
        @test occursin("CxxTexts.string_inout(", code) && !occursin("filesystem", code) && !occursin("_RB_TXT", code)
        @test !occursin(r"^(?:mutable )?struct (?:path|_List)"m, code) && !occursin("preferred_separator", code)
    end
    tpl_clean()
end
end # requires
