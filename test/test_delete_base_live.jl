# =============================================================================
# Ending an object held as a pointer to a base class, live (2026-12-31)
#
# `X_delete_X`, `X_destroy_X` and the owning types called X's own destructor by
# its symbol. For an object of a class derived from X that is not C++'s
# `delete p`: the derived destructor was skipped with no error, and for an
# abstract X, whose deleting destructor is a trap clang writes, the process
# died (leveldb's `DB` and `Iterator`). The build's forced unit now has one
# function per such destructor making the call through the object's vtable
# (Compiler._virtual_destructor_plan).
#
# This builds test/delete_base_test, wraps it, and ends objects from a child,
# through the JIT and with AOT thunks, reading the library's log of the
# destructors that ran.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild
import Libdl

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const DBASE_DIR = joinpath(@__DIR__, "delete_base_test")
const DBASE_PROBES = ["abstract_base", "base_that_is_not_abstract", "made_with_new", "second_base_and_virtual_base",
                      "protected_destructor", "private_destructor_as_before", "the_librarys_own_deleter_wins",
                      "destructor_not_virtual_as_before", "factory_struct", "implemented_in_julia",
                      "a_class_no_header_defines", "the_collector"]

function dbase_toml(path; aot::Bool)
    # Regenerated each run: it holds absolute, machine-local paths.
    write(path, """
    [project]
    name = "dbase"
    root = "$(escape_string(DBASE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(DBASE_DIR, "src", "db.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(DBASE_DIR, "include")))"]
    aot_thunks = $(aot)

    [link]
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [cache]
    enabled = false
    """)
    return path
end

function dbase_child(wrapper)
    r = run_isolated(`--threads=4 $(joinpath(DBASE_DIR, "probe_delete_base.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in DBASE_PROBES
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(DBASE_PROBES)
end

if requires("ending an object held as a base pointer, live", :libJLCS, :clangxx)
@testset "Ending an object held as a base pointer, live" begin
    for name in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(DBASE_DIR, name)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = dbase_toml(joinpath(DBASE_DIR, "replibuild.toml"); aot = false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    report = mktemp() do path, io
        redirect_stdout(io) do
            RepliBuild.wrap(toml_path)
        end
        close(io)
        read(path, String)
    end
    wrapper = joinpath(DBASE_DIR, "julia", "Dbase.jl")
    @test isfile(wrapper)
    md = RepliBuild._read_json(joinpath(DBASE_DIR, "julia", "compilation_metadata.json"))

    @testset "the build and the wrap" begin
        ended = Dict{String,String}(String(f["virtual_dispatch"]["of"]) => String(f["virtual_dispatch"]["ends"])
                                    for f in md["functions"] if haskey(get(f, "virtual_dispatch", Dict()), "ends"))
        for c in ("5Store", "4Node", "5Right", "3Top", "6Shared", "4Held", "6Handle", "4Rect")
            @test (c, get(ended, "_ZN2db$(c)D0Ev", "")) == (c, "delete")
            @test (c, any(d -> get(ended, "_ZN2db$(c)D$(d)Ev", "") == "destroy", 1:2)) == (c, true)
        end
        # Not a destructor that is not virtual, nor one no call can be made for,
        # which is said with the reason.
        @test !any(k -> occursin("Loose", k), keys(ended))
        why = Dict{String,String}(String(r["symbol"]) => String(r["reason"]) for r in md["default_arguments"]["destructors"])
        @test get(why, "_ZN2db6LockedD0Ev", "") == "its destructor is private"
        @test occursin("no header", get(why, "_ZN2db6HiddenD0Ev", ""))
        @test !any(k -> haskey(why, k), keys(ended))
        # The class a protected destructor's call goes through is not the library's.
        @test !any(k -> occursin("replibuild_sub", k), keys(md["struct_definitions"]))
        @test occursin(r"wrap: 1 class\(es\) others derive from are deleted by their own destructor[^\n]*Hidden \(no header", report)
        @test occursin(r"destructor wrapper\(s\) of 1 abstract class\(es\) are refusals[^\n]*db::HiddenAbs", report)
    end

    @testset "from a child, through the JIT" begin
        dbase_child(wrapper)
    end

    @testset "with AOT thunks" begin
        dbase_toml(toml_path; aot = true)
        aot_wrapper = redirect_stdout(devnull) do
            RepliBuild.wrap(toml_path)
        end
        @test isfile(joinpath(dirname(wrapper), "libdbase_thunks." * Libdl.dlext))
        dbase_child(aot_wrapper)
    end
end
end # requires
