# =============================================================================
# A [types] templates instance returned by value is held and ended, live (2026-12-12)
#
# `template <class S> class Named { … static Named make(const S&); Named
# twice() const; };` with `[types] templates = ["tow::Named<std::string>"]`
# and `template_headers = ["tow_named.hpp"]`: the shape of nlohmann's
# `basic_json` (`diff`, `patch`, `flatten`, 47 functions). The instance is
# made by the templates unit's explicit instantiation, and the DWARF declares
# it there (`replibuild_templates.cpp`), in no header. The ownership unit
# wrote its lines under the headers among a record's `decl_files`, so they had
# none, did not compile ("use of undeclared identifier 'tow'"), and every
# function returning the instance by value gave back a copy of its bytes that
# nothing ended: its string leaked, once a call. The lines now take
# `[types] template_headers` (`OwnershipUnit._record_headers`).
#
# Built and wrapped here, and called from Julia in a child
# (probe_template_owned.jl), against the library's own count of the objects
# it constructed and destroyed.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const TOW_LIVE_DIR = joinpath(@__DIR__, "template_owned_test")

if requires("A [types] templates instance returned by value, live", :libJLCS, :clangxx)
@testset "A [types] templates instance returned by value, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(TOW_LIVE_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(TOW_LIVE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "template_owned"
    root = "$(escape_string(TOW_LIVE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(TOW_LIVE_DIR, "src", "tow.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(TOW_LIVE_DIR, "include")))"]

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
    template_headers = ["tow_named.hpp"]
    templates = ["tow::Named<std::string>"]

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "the build's compiler described the instance, and the wrapper holds it" begin
        md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
        own = md["ownership"]
        keys_named = sort!([k for k in keys(own["types"]) if startswith(k, "Named<")])
        @test length(keys_named) == 1
        for k in keys_named
            f = own["types"][k]
            @test (k, f["ends"], f["copy"]) == (k, true, true)
            @test startswith(f["end_symbol"], "replibuild_own_end_")
        end
        @test !any(s -> startswith(String(s["key"]), "Named<"), own["skipped"])
        # The instance is declared, by the DWARF, in the templates unit alone:
        # the case `[types] template_headers` is for.
        inst = [v for (k, v) in md["struct_definitions"] if startswith(k, "Named<")]
        @test length(inst) == 1
        @test all(v -> all(f -> basename(String(f)) == "replibuild_templates.cpp", v["decl_files"]), inst)
        # No function gives back a copy nothing ends.
        @test !occursin("is returned as a copy of its bytes", code)
        @test occursin(r"RepliBuild\.CxxObjects\.slot\(Named_", code)
    end

    @testset "called from Julia: held, and every object ended once" begin
        r = run_isolated(`$(joinpath(TOW_LIVE_DIR, "probe_template_owned.jl")) $wrapper`; timeout = 600)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["returned_by_value_is_held", "every_object_is_ended_once"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
