# =============================================================================
# The `@cfunction` line a docstring shows is one a user can paste, live (2026-12-30)
#
# The line ended in a stray ` Ptr{Cvoid}` and did not parse, for every callback of
# every C and C++ wrapper; a header's `void (*)(void)` was shown taking a
# `Cvoid`, which `@cfunction` refuses, and a pointer to a system struct was a type
# the module does not have (libuv's `uv_getaddrinfo_cb`); and a callback that is a record's member
# (tree-sitter's `TSInput.read`) had its signature nowhere in the wrapper.
#
# This builds test/callback_docs_test as C and as C++ in a temporary copy, wraps
# it, and a child pastes each printed line and has the library call it. The
# library-free half is test_callback_docs.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CALLBACK_DOCS_DIR = joinpath(@__DIR__, "callback_docs_test")

function callback_docs_check(lang)
    root = mktempdir()
    source = lang == "c" ? "cb.c" : "cb.cpp"
    foreach(f -> cp(joinpath(CALLBACK_DOCS_DIR, f), joinpath(root, f)), ("cb.h", source))
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "callbackdocs$lang"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O2"]
    source_files = ["$source"]
    include_dirs = ["."]

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    wrapper = joinpath(root, "julia", "Callbackdocs$lang.jl")
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(CALLBACK_DOCS_DIR, "probe.jl")) $wrapper $lang`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = ["typedef_void", "typedef_unnamed_parameters", "pointer_to_a_system_struct", "inline_struct_pointer", "takes_a_callback", "enum",
             "struct_by_value_both_ways", "variadic_is_text", "misplaced_value_is_text", "members",
             "member_types_unchanged", "array_of_callbacks", "member_of_bytes", "member_of_union", "member_beside_bitfields",
             "no_callback_no_docstring", "every_example_compiles"]
    lang == "cpp" && push!(cases, "base_member_and_references")
    all(n -> get(v, n, "") == "PASS", cases) || print(r.output)      # why, not only which
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
end

@testset "a docstring's @cfunction line can be pasted, live" begin
    @testset "C" begin
        callback_docs_check("c")
    end
    if requires("a docstring's @cfunction line can be pasted, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            callback_docs_check("cpp")
        end
    end
end
