# =============================================================================
# A parameter's name is one its function can be written with, live (2026-11-28)
#
# test/argument_names_test is one small library whose parameters are named
# with words Julia, or a generated wrapper's own text, already uses:
#
#     int an_underscore(int _, int __);
#     int an_ccall(int ccall, int cglobal);
#     int an_types(int Ptr, int Cint, int Ref, int NTuple);
#     int an_modules(int Base, int Core, int RepliBuild, int GC);
#     int an_own(int LIBRARY_PATH, int nothing, int missing);
#     int an_state(struct state *state);
#     int Meter::take(int obj, int handle);        (C++)
#
# All of it is ordinary C and C++. Found by abi_fuzz's identifier mode
# (2026-11-28, the same on registered 4.6.0): the first two kinds gave a
# wrapper that did not load, and the others one that loaded and failed at the
# call, the argument being read where the body meant the type, the module or
# the library's path. The last gave a method proxy two arguments named `obj`,
# and the module did not load.
#
# This builds it as C and as C++ (one source) in a temporary copy, wraps it,
# and loads and calls each wrapper in a child: every function answers with
# its arguments in their positions, under the names `Wrapper._argument_name`
# gives, and a name that reads as its argument is the library's own (`in`,
# `where` and `isa` among them). The C++ half also goes through a thunk, a
# factory's constructors and a class's method proxies. The library-free half
# is test_argument_names.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const ARGUMENT_NAMES_DIR = joinpath(@__DIR__, "argument_names_test")

function argument_names_build(lang)
    root = mktempdir()
    for f in ("args.h", "args.c", "args.cpp")
        cp(joinpath(ARGUMENT_NAMES_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "argnames$lang"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = $(lang == "c" ? "[\"-fPIC\", \"-O0\"]" : "[\"-std=c++17\", \"-fPIC\", \"-O0\"]")
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "args.c" : "args.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [wrap.varargs]
    an_sum = [["Cint"], ["Cint", "Cint"]]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    # The `[wrap.varargs]` entry has no `proven_at`, which `wrap` warns about.
    Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        redirect_stdout(devnull) do
            RepliBuild.build(toml)
            RepliBuild.wrap(toml)
        end
    end
    return joinpath(root, "julia", lang == "c" ? "Argnamesc.jl" : "Argnamescpp.jl")
end

# The text of the one function `name` the wrapper defines, signature to `end`.
function argument_names_body(text, name)
    m = match(Regex("^function \\Q$name\\E\\(.*?^end\$", "ms"), text)
    return m === nothing ? "" : String(m.match)
end

function argument_names_check(lang)
    wrapper = argument_names_build(lang)
    @test isfile(wrapper)
    text = isfile(wrapper) ? read(wrapper, String) : ""

    @testset "the text" begin
        @test RepliBuild.Wrapper._assert_wrapper_loadable(text, lang == "c" ? "Argnamesc" : "Argnamescpp") === nothing
        # No argument of a function that calls the library is a name the
        # rule says cannot be one.
        bad = String[]
        defined = 0
        for m in eachmatch(r"^function (an_\w+|make_meter|Meter_\w+)\((.*?)\)"m, text)
            defined += 1
            for a in eachmatch(r"(?:^|, )([A-Za-z_]\w*)::", m.captures[2])
                RepliBuild.Wrapper._argument_reads_as_itself(a.captures[1]) || push!(bad, "$(m.captures[1]): $(a.captures[1])")
            end
        end
        @test bad == String[]
        @test defined >= 16
        if lang == "cpp"
            # Both of the C++ generator's call paths are in this wrapper.
            @test occursin("JITManager.invoke(", argument_names_body(text, "an_thunked"))
            @test occursin("ccall((", argument_names_body(text, "an_direct"))
        end
    end

    @testset "called from a child" begin
        r = run_isolated(`$(joinpath(ARGUMENT_NAMES_DIR, "probe.jl")) $wrapper $lang`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        cases = ["names_julia_cannot_read", "words_that_are_syntax", "names_the_body_is_written_with",
                 "named_like_a_type_of_its_signature", "ordinary_names_are_kept", "variadic"]
        lang == "cpp" && append!(cases, ["through_a_thunk_and_a_plain_call", "a_factory_class_and_its_methods"])
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
    end
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "A parameter's name is one its function can be written with, live" begin
    @testset "C" begin
        argument_names_check("c")
    end
    if requires("A parameter's name is one its function can be written with, live: C++", :libJLCS, :clangxx)
        @testset "C++" begin
            argument_names_check("cpp")
        end
    end
end
