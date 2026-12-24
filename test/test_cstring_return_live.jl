# =============================================================================
# A `char*` that points into a string argument, on the plain ccall paths, live
# (2026-12-24)
#
# `strchr`, `strstr`, `strcpy` and a parser's "skip the blanks" return a pointer
# into what they were given. The wrapper copied the characters after the call,
# when nothing held the argument any more: `unsafe_string` allocates before it
# copies, a collection there freed the argument, and the copy read unmapped
# memory. It is the argument's copy the wrapper itself makes (a `SubString`), or
# a `String` the caller has no use for after the call.
#
# Two fixtures, the same functions in C and in C++ (`noexcept`, so plain
# ccalls), the variadic path in the C one. Each case is a child process
# (cstring_return_c_test/probe.jl), because a wrong one ends it: on the text of
# 5.0.0 `substring`, `temporary`, `dead_local`, `fixed_text` and `tail` end in a
# segmentation fault and `buffer` in wrong answers, every run, on Julia 1.13 and
# 1.14. `second` does on 1.14 alone: 1.13 does not inline that wrapper, and a
# function that is called has its arguments rooted by its caller. `held` and
# `owned` were always right.
#
# That holding the argument gives such a wrapper no GC frame is
# test_cstring_arg_roots.jl's, and the jump test_longjmp_wrappers_live.jl's.
#
# Needs the C bucket; the C++ half needs clang++.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CRT_C_DIR = joinpath(@__DIR__, "cstring_return_c_test")
const CRT_CPP_DIR = joinpath(@__DIR__, "cstring_return_cpp_test")
const CRT_PROBE = joinpath(CRT_C_DIR, "probe.jl")

function crt_body(wsrc::AbstractString, name::AbstractString)
    m = match(Regex("^function $(name)\\(.*?^end\$", "ms"), wsrc)
    return m === nothing ? "" : String(m.match)
end

function crt_build(dir, name, language, src; extra = "")
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(dir, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(dir, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "$name"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-O1", "-fPIC"]
    source_files = ["$(escape_string(joinpath(dir, src)))"]
    include_dirs = ["$(escape_string(dir))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "$language"
    $extra
    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    withenv("REPLIBUILD_JULIA_ENV" => "none") do
        redirect_stdout(devnull) do
            RepliBuild.build(toml_path)
            RepliBuild.wrap(toml_path)
        end
    end
    return joinpath(dir, "julia", RepliBuild.ConfigurationManager.wrapper_module_name(toml_path) * ".jl")
end

function crt_cases(wrapper, language, cases)
    results = asyncmap(c -> run_isolated(`$CRT_PROBE $wrapper $language $c`; timeout = 300), cases; ntasks = 4)
    checked = 0
    for (c, r) in zip(cases, results)
        @test (language, c, startswith(get(probe_verdicts(r.output), c, "no PROBE line"), "PASS")) == (language, c, true)
        @test (language, c, r.ok) == (language, c, true)
        checked += 1
    end
    @test checked == length(cases) > 0
end

@testset "A char* into a string argument, copied while the argument is alive" begin
    @testset "C, and the variadic path" begin
        wrapper = crt_build(CRT_C_DIR, "cstring_return_c", "c", "points.c";
            extra = "[wrap.varargs]\ncr_pickf = [[\"Cstring\"]]\n\n[wrap.cstring_owned]\ncr_dup = \"cr_release\"\n")
        wsrc = read(wrapper, String)
        # The rule: every function that returns `char*` and takes text.
        for (f, held) in ("cr_skip" => "s_c", "cr_find" => "s_c", "cr_second" => "a_c b_c", "cr_put" => "dst_c src_c",
                          "cr_dup" => "s_c", "cr_pickf" => "fmt_c", "cr_pickf_Cstring" => "fmt_c va_1_c")
            @test (f, occursin("return (GC.@preserve $held begin", crt_body(wsrc, f))) == (f, true)
        end
        # No text among the arguments: as it was. An address is not kept for.
        for f in ("cr_version", "cr_name")
            @test (f, occursin("    s = unsafe_string(ptr)\n    return s\nend", crt_body(wsrc, f))) == (f, true)
        end
        for f in ("cr_skip_ptr", "cr_version", "cr_name", "cr_release")
            @test (f, isempty(crt_body(wsrc, f)), occursin("@preserve", crt_body(wsrc, f))) == (f, false, false)
        end
        crt_cases(wrapper, "c", ["substring", "temporary", "dead_local", "second", "buffer", "held",
                                 "fixed_text", "tail", "owned"])
    end

    if requires("C++ char* returns on the ccall path", :clangxx)
        @testset "C++" begin
            wrapper = crt_build(CRT_CPP_DIR, "cstring_return_cpp", "cpp", "points.cpp";
                                extra = "shim_headers = [\"points.hpp\"]\n")
            wsrc = read(wrapper, String)
            for (f, held) in ("cr_skip" => "s_c", "cr_find" => "s_c", "cr_put" => "dst_c src_c", "cr_Cursor_rest" => "s_c")
                body = crt_body(wsrc, f)
                @test (f, occursin("return (GC.@preserve $held begin", body)) == (f, true)
                # The plain path, which is what this file is about.
                @test (f, occursin("ptr = ccall((:_ZN", body)) == (f, true)
            end
            @test occursin("    s = unsafe_string(ptr)\n    return s\nend", crt_body(wsrc, "cr_version"))
            crt_cases(wrapper, "cpp", ["substring", "temporary", "dead_local", "second", "buffer", "held"])
        end
    end
end
