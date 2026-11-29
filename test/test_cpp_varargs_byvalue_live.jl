# =============================================================================
# A C++ wrapper's variadic call takes a by-value verdict, live (2026-11-29)
#
#     struct fd { float a; double b; };
#     double take_fd_and(struct fd r, int n, ...);     // compiled as C++
#
# A variadic function is called with a plain `@ccall`: no thunk makes a
# variadic call. GeneratorCpp's variadic path asked nothing about the fixed
# arguments, and the `@ccall` passed `fd`'s Julia struct, whose padding bytes
# Julia classes INTEGER where C++ has SSE: `take_fd_and(fd(1.5, 2.5), 0)` read
# its count from the wrong register and ran off its argument list, a
# segmentation fault. Such a function is now a refusal naming the type
# (`vararg_crossing_refusals`).
#
# This builds test/padding_class_test as C++ (pads.cpp, and variadic.cpp,
# which only this test compiles) in a temporary copy, wraps it, and calls the
# variadic functions from a child: those crossing a record or a union by value
# are refused, those crossing scalars and addresses give the right value. The
# library-free half is test_cpp_varargs_byvalue.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CPP_VARARGS_DIR = joinpath(@__DIR__, "padding_class_test")

function cpp_varargs_build()
    root = mktempdir()
    for f in ("pads.h", "pads.c", "pads.cpp", "variadic.cpp")
        cp(joinpath(CPP_VARARGS_DIR, f), joinpath(root, f))
    end
    sources = join(("\"$(escape_string(joinpath(root, f)))\"" for f in ("pads.cpp", "variadic.cpp")), ", ")
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "cppvarargs"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(root))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O0"]
    source_files = [$sources]
    include_dirs = ["$(escape_string(root))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [wrap.varargs]
    take_fd_and = [["Cint"]]
    take_id_and = [["Cint"]]
    take_fu_and = [["Cint"]]
    give_fd_and = [["Cint"]]
    sum_ints = [["Cint", "Cint", "Cint"]]
    take_fd_ptr_and = [["Cint"]]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    # The `[wrap.varargs]` entries have no `proven_at`, which `wrap` warns about.
    Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        redirect_stdout(devnull) do
            RepliBuild.build(toml)
            RepliBuild.wrap(toml)
        end
    end
    return joinpath(root, "julia", "Cppvarargs.jl")
end

# The functions whose body is the variadic path's by-value refusal.
cpp_varargs_refused(text) =
    sort!(unique!([String(m.captures[1]) for m in eachmatch(
        r"^function (\w+)\(args\.\.\.\)\n    Base\.error\(\"ABI Safety Trap: cannot call '\w+'\. It is variadic and"m, text)]))

if requires("A C++ wrapper's variadic call takes a by-value verdict, live", :libJLCS, :clangxx)
@testset "A C++ wrapper's variadic call takes a by-value verdict, live" begin
    wrapper = cpp_varargs_build()
    @test isfile(wrapper)
    text = isfile(wrapper) ? read(wrapper, String) : ""

    @testset "the text" begin
        @test RepliBuild.Wrapper._assert_wrapper_loadable(text, "Cppvarargs") === nothing
        # Under every name the path defines, on every host.
        @test cpp_varargs_refused(text) ==
              ["give_fd_and", "give_fd_and_Cint", "take_fd_and", "take_fd_and_Cint", "take_fu_and",
               "take_fu_and_Cint", "take_id_and", "take_id_and_Cint"]
        # The others are the variadic `@ccall` they were.
        for f in ("sum_ints", "sum_ints_Cint_Cint_Cint", "take_fd_ptr_and", "take_fd_ptr_and_Cint")
            m = match(Regex("^function \\Q$f\\E\\(.*?^end\$", "ms"), text)
            @test (f, m !== nothing && occursin("@ccall LIBRARY_PATH.var\"", m.match) &&
                      occursin(";", m.match)) == (f, true)
        end
        @test occursin(r"@ccall LIBRARY_PATH\.var\"_Z8sum_intsiz\"\(n_c::Cint; va_1::Cint, va_2::Cint, va_3::Cint\)::Cdouble", text)
    end

    @testset "called from a child" begin
        r = run_isolated(`$(joinpath(CPP_VARARGS_DIR, "probe_cpp_varargs.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        cases = ["a_record_by_value_is_refused", "a_union_and_a_record_return_are_refused",
                 "scalars_and_addresses_are_called", "the_record_through_a_thunk_is_right"]
        for n in cases
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), cases) == length(cases)
    end
end
end # requires
