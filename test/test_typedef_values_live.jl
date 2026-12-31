#!/usr/bin/env julia
# test/test_typedef_values_live.jl — a library's typedef names of numbers and
# pointers, built, wrapped and used, as C and as C++ (2026-12-31, the Hub's
# libuv).
#
# `typedef pthread_t uv_thread_t;` has no tag to be known by, so the wrapper
# said nothing of it, and the storage `uv_thread_create` fills had to be
# written `Ref{Culong}(0)`. The build states every target of such a name
# (`Compiler._type_typedefs`) and both generators bind it to the type their own
# `ccall`s declare (`Wrapper._typedef_value_type`, `_typedef_aliases`).
#
# Negative check: make `_typedef_value_type` return `nothing`; "each name is
# bound" and every probe case but `not_values` fail, in both languages.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
haskey(ENV, "REPLIBUILD_JULIA_ENV") || (ENV["REPLIBUILD_JULIA_ENV"] = "none")

const TVL_DIR = joinpath(@__DIR__, "typedef_value_test")

function tvl_wrap(language)
    dir = mktempdir()
    mkpath(joinpath(dir, "src"))
    cp(joinpath(TVL_DIR, "src", "values.h"), joinpath(dir, "src", "values.h"))
    sources = ["src/a.$language", "src/b.$language"]
    for s in ("a", "b")
        cp(joinpath(TVL_DIR, "src", "$s.c"), joinpath(dir, "src", "$s.$language"))
    end
    if language == "cpp"
        cp(joinpath(TVL_DIR, "src", "extra.cpp"), joinpath(dir, "src", "extra.cpp"))
        push!(sources, "src/extra.cpp")
    end
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "typedefvalues"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-O1", "-fPIC"]
    include_dirs = ["src"]
    source_files = $(repr(sources))

    [binary]
    type = "shared"

    [wrap]
    language = "$language"

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    return RepliBuild.wrap(toml_path)
end

function tvl_check(language)
    wrapper = @test_logs (:info, r"typedef name\(s\) of a type are not bound: .*`LEVEL_TOP` .*`side_t` \(it names different types in different places: `double`, `int`\)"s) match_mode = :any tvl_wrap(language)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "each name is bound to what the ccalls declare, once, and exported" begin
        exports = strip.(split(match(r"^export (.*)$"m, code).captures[1], ","))
        for (n, t) in ("my_thread_t" => "Culong", "my_file" => "Cint", "my_real" => "Cdouble", "my_char" => "Cchar",
                       "my_len" => "Csize_t", "tick_ptr" => "Ptr{tick}", "my_handle" => "Ptr{ghost}",
                       "my_text" => "Ptr{UInt8}")
            @test (n, count(Regex("^const \\Q$n\\E = \\Q$t\\E\$", "m"), code)) == (n, 1)
            @test (n, n in exports) == (n, true)
        end
        # A C wrapper's own calls: the parameter declared with the name.
        language == "c" && for (f, n) in ("next_thread" => "my_thread_t", "port_next" => "my_port", "char_neg" => "my_char",
                                          "tick_look" => "tick_view", "ghost_id" => "my_handle", "id_next" => "my_id")
            declared = match(Regex("ccall\\(\\(:$f, [^)]*\\), \\S+, \\((.*?),\\)"), code)
            bound = match(Regex("^const $n = (.*)\$", "m"), code)
            @test declared !== nothing && bound !== nothing && (f, declared.captures[1]) == (f, bound.captures[1])
        end
    end

    @testset "used from Julia" begin
        r = run_isolated(`$(joinpath(TVL_DIR, "probe_typedef_values.jl")) $wrapper $language`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["out_parameter", "integers", "reals_bool_char", "sizes", "pointers", "not_values",
                 "names_with_two_meanings"]
        language == "cpp" && push!(cases, "cpp_namespace")
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end

@testset "typedef names of numbers and pointers, as C" begin
    tvl_check("c")
end

if requires("typedef names of numbers and pointers, as C++", :libJLCS, :clangxx)
@testset "typedef names of numbers and pointers, as C++" begin
    tvl_check("cpp")
end
end # requires
