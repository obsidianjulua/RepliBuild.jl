# =============================================================================
# Text every way but `const char*`, live (2026-12-05)
#
# The rules of test_text_views.jl, on a library: text_views_test is built and
# wrapped, and called from Julia in a child, through the JIT and through
# thunks compiled ahead of time.
#
#   * a Julia string where C++ takes a view of characters, by value and by
#     `const&`: the standard view and the library's own, which the build's
#     compiler says are views; a NUL inside, no NUL at the end, no copy;
#   * the types that only look like one are not: a record of a pointer and a
#     number, a view of bytes that are not `char`; a class that owns its characters
#     and a view of wide ones are text of another kind (`ownership.texts`);
#   * a string with an allocator of its own takes a Julia string and comes
#     back as one, built and ended by the functions the build compiled;
#   * a `const std::string&` return is a `String`, read where the library
#     keeps it, with the address under `<name>_ptr`.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const TVL_DIR = joinpath(@__DIR__, "text_views_test")
const TVL_PROBES = ["a_view_by_value", "a_view_by_reference", "the_librarys_own_view", "not_a_view",
                    "a_c_string_beside_a_view", "a_string_with_its_own_allocator", "a_reference_to_a_string"]

# Regenerated each run: it holds absolute, machine-local paths.
function tvl_toml(aot::Bool)
    path = joinpath(TVL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "txt"
    root = "$(escape_string(TVL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(TVL_DIR, "src", "text.cpp")))"]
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

function tvl_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("text views and string references, live", :libJLCS, :clangxx)
@testset "Text views and string references, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(TVL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = tvl_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own = meta["ownership"]
    # The signature and the body of the one method of `name` (a name with two
    # methods is asked by its signature's text).
    sig(name) = (m = match(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::\\w+)?\n"), code);
                 m === nothing ? "no function $name" : String(m.captures[1]))
    body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                  m === nothing ? "no function $name" : String(m.captures[1]))

    @testset "the compiler says which types are views" begin
        views = own["views"]
        std_view = only(k for k in keys(views) if startswith(k, "basic_string_view<char"))
        # The standard view and the library's own; nothing else that was asked.
        @test sort!(collect(keys(views))) == sort(["View", std_view])
        for k in keys(views)
            @test views[k]["size"] == 2 * sizeof(Int)
            @test startswith(views[k]["symbol"], "replibuild_own_view_")
        end
        # Asked by its declarations, and refused by the compiler: its bytes are not
        # `char`. The one that owns its characters is asked about as text.
        skipped = Dict(String(s["key"]) => String(s["reason"]) for s in own["skipped"])
        @test occursin("no text", get(skipped, "Bytes", "not skipped"))
        @test !haskey(views, "Bytes") && !haskey(views, "Owner") && !haskey(skipped, "Owner")
        @test !own["texts"]["Owner"]["view"] && own["texts"]["Owner"]["ends"]
        # Not asked at all: a plain record; and as a view of `char`s, one of wide characters.
        @test !haskey(skipped, "Entry")
        @test !any(k -> occursin("wchar_t", k), vcat(collect(keys(views)), collect(keys(skipped))))
        # A view is its bytes: nothing about it is held or ended.
        @test !haskey(own["types"], "View") && !haskey(own["types"], std_view)
        # The builders are in the library, and are not part of what it offers.
        syms = Set(String(get(f, "mangled", "")) for f in meta["functions"])
        @test !any(s -> startswith(s, "replibuild_own_"), syms)
    end

    @testset "the wrapper: a string where a view is taken" begin
        @test occursin("v::Union{AbstractString, ", sig("txt_view_length"))
        @test occursin("RepliBuild.StdStrings.view_arg(v, ", body("txt_view_length"))
        @test occursin("RepliBuild.StdStrings.view_value(", body("txt_view_length"))
        @test occursin("RepliBuild.StdStrings.view_pointer(", body("txt_view_count"))
        @test occursin("v::Union{AbstractString, View}", sig("txt_own_view_length"))
        @test occursin("v::Union{AbstractString, Ref{View}}", sig("txt_own_view_first"))
        # Held for the call; nothing to end, so no `finally`.
        @test occursin("GC.@preserve _rb_t1 ", body("txt_view_length"))
        @test !occursin("finally", body("txt_view_length"))
        # Beside a `const char*` of the same name, the view takes no string:
        # the string goes to the C string, as it did, and never to both.
        for f in ("txt_kind_of", "txt_pick")
            sigs = [String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * f * "\\(([^\n]*)\\)\n"), code)]
            @test length(sigs) == (f == "txt_pick" ? 3 : 2)
            @test count(s -> occursin("basic_string_view_char", s), sigs) == 1
            @test !any(s -> occursin("basic_string_view_char", s) && occursin("AbstractString", s), sigs)
        end
        # What is no view keeps its signature, and builds nothing.
        for f in ("txt_entry_hash", "txt_bytes_length")
            @test !occursin("AbstractString", sig(f))
            @test !occursin("view_arg", body(f))
        end
        # A string with its own allocator: built and ended by the build's own functions.
        @test occursin(r"StdStrings\.Builder\(\"replibuild_own_string_\d+\"\), \"replibuild_own_end_\d+\"", body("txt_own_length"))
        @test occursin(r"take_string!\(_rb_ret, [^\n]*\"replibuild_own_end_\d+\"", body("txt_own_twice"))
    end

    @testset "the wrapper: a const std::string& return" begin
        names = [String(m.captures[1]) for m in eachmatch(r"\nfunction (txt_\w+)\([^\n]*\)::String\n", code)]
        base(n) = replace(n, "_abi_cxx11" => "")
        @test sort(base.(names)) == ["txt_Named_name", "txt_Named_name_quiet", "txt_Named_tag", "txt_Named_wide", "txt_greeting"]
        for n in names
            @test occursin(occursin("wide", n) ? "RepliBuild.CxxTexts.read(_RB_TXT_" : "RepliBuild.StdStrings.read_string(ptr, RepliBuild.StdStrings.Reader(", body(n))
            @test occursin("\nfunction $(n)_ptr(", code)
            @test occursin(Regex("export [^\n]*\\b$(n)_ptr\\b"), code) || occursin("$(n)_ptr,", code) || occursin(", $(n)_ptr", code)
        end
        # A reference that is not const, a pointer and a wide string keep the address.
        for f in ("Named_name_writable", "Named_name_address")
            @test !any(n -> occursin(f, n), names)
        end
    end

    @testset "called from Julia, through the JIT" begin
        tvl_check_probe(run_isolated(`$(joinpath(TVL_DIR, "probe_text.jl")) $wrapper jit`; timeout = 900), TVL_PROBES)
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(tvl_toml(true))
        @test isfile(aot_wrapper)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        tvl_check_probe(run_isolated(`$(joinpath(TVL_DIR, "probe_text.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], TVL_PROBES))
    end
end
end # requires
