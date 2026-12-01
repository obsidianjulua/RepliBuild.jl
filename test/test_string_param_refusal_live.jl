# =============================================================================
# A Julia string at a std::string parameter the wrapper cannot build, live
# (2026-12-01)
#
# A parameter declared `const std::string&` or `std::string` takes a Julia
# string where the wrapper can build the C++ object (`_string_param_plan`,
# `StdStrings.string_arg`). Where it cannot, the position kept taking anything,
# and a Julia string went to the thunk as the address of its characters, which
# C++ read as the object: `str_size("hello")` was 52 on Windows, with no error.
# The ways to get there:
#
#   * the build recorded the string and no constructor for it: every
#     std::string parameter on a libc++ host (Windows), where the DWARF declares
#     no constructor from a pointer and a length; a wide string on any host;
#   * the build recorded nothing about the string (it records one that some
#     function passes or returns by value);
#   * a pointer to a string or a non-`const` reference, which no wrapper
#     builds anything for.
#
# Each is now an ArgumentError naming the function and the parameter
# (`_string_param_refusal`). test/string_param_test has a library that takes
# strings only by reference and by pointer and one that passes them by value
# too; this builds and wraps both with the real compiler and calls them from a
# child. What is stated is the invariant, since which strings a host builds
# differs: a Julia string is the right answer or a refusal, never a third
# thing. The address of a string the library made passes as before.
#
# Built in a temporary copy, so nothing is written under test/. Needs clang++
# and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const STRING_PARAM_DIR = joinpath(@__DIR__, "string_param_test")

# One of the fixture's two projects, in `root`. Returns the TOML's path.
function _string_param_project(root, sub, name, source)
    dir = joinpath(root, sub)
    cp(joinpath(STRING_PARAM_DIR, sub), dir)
    toml = joinpath(dir, "replibuild.toml")
    # escape_string on every interpolated path: TOML basic strings take escapes.
    write(toml, """
    [project]
    name = "$name"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(dir, source)))"]
    include_dirs = ["$(escape_string(dir))"]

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
    return toml
end

if requires("a Julia string at a std::string parameter, live", :libJLCS, :clangxx)
@testset "A Julia string at a std::string parameter the wrapper cannot build" begin
    root = mktempdir()
    wrappers = map((("ref", "strref", "refs.cpp"), ("val", "strval", "vals.cpp"))) do (sub, name, source)
        toml = _string_param_project(root, sub, name, source)
        redirect_stdout(devnull) do
            RepliBuild.build(toml)
            RepliBuild.wrap(toml)
        end
    end
    ref_wrapper, val_wrapper = wrappers
    @test isfile(ref_wrapper) && isfile(val_wrapper)
    ref_text, val_text = read(ref_wrapper, String), read(val_wrapper, String)
    # The body of `function <name>(`. Every name asked for must be there: an
    # empty body would make "has no refusal" true of a function that does not
    # exist (a name with libstdc++'s ABI tag on one host and none on another).
    function body(text, name)
        m = match(Regex("\\nfunction $name\\(.*?\\nend", "s"), text)
        @test (name, m !== nothing) == (name, true)
        return m === nothing ? "" : String(m.match)
    end

    @testset "the fixture's names are the same on every host" begin
        for (text, fs) in ((ref_text, ("ref_len", "ref_two", "ref_len_quiet", "wide_len", "ptr_len", "ref_fill",
                                       "ref_owned", "ref_made", "wide_made")),
                           (val_text, ("val_len", "val_len_v", "val_made", "wval_len", "wval_len_v", "wval_made")))
            for f in fs
                @test (f, occursin("\nfunction $f(", text)) == (f, true)
            end
        end
    end

    @testset "the text: every string parameter is built or refuses, one or the other" begin
        refusals(b) = count("isa Base.AbstractString && Base.throw(Base.ArgumentError(", b)
        built(b) = count("= RepliBuild.StdStrings.string_arg(", b)
        # A `char` string by `const&` or by value: as many parameters as the
        # function has, each built or refused, with the reason beside a refusal.
        for (text, f, n) in ((ref_text, "ref_len", 1), (ref_text, "ref_two", 2),
                             (val_text, "val_len", 1), (val_text, "val_len_v", 1))
            b = body(text, f)
            @test (f, built(b) + refusals(b)) == (f, n)
            @test (f, built(b) == 0 || refusals(b) == 0) == (f, true)
            @test (f, count("takes its byte stand-in: ", b)) == (f, refusals(b))
        end
        # A wide string and the address of a string: refused on every host.
        for (text, f) in ((ref_text, "wide_len"), (val_text, "wval_len"), (val_text, "wval_len_v"),
                          (ref_text, "ptr_len"), (ref_text, "ref_fill"))
            b = body(text, f)
            @test (f, built(b), refusals(b)) == (f, 0, 1)
        end
        # A function with no string parameter has neither.
        for (text, f) in ((ref_text, "ref_made"), (ref_text, "ref_owned"), (val_text, "val_made"))
            @test (f, occursin("AbstractString", body(text, f))) == (f, false)
        end
        RepliBuild.Wrapper._assert_wrapper_loadable(ref_text, "Strref")
        RepliBuild.Wrapper._assert_wrapper_loadable(val_text, "Strval")
    end

    @testset "both wrappers, loaded and called from a child" begin
        r = run_isolated(`$(joinpath(STRING_PARAM_DIR, "probe.jl")) $ref_wrapper $val_wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["const_ref_is_built_or_refused", "each_parameter_by_its_own_name",
                 "wide_string_refuses_a_julia_string", "address_of_a_string_refuses_a_julia_string",
                 "existing_strings_pass_by_address", "plain_call_never_reads_a_julia_string"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
        # Which arm a `char` string took in each library on this host.
        arms = (get(v, "string_arm_ref", "none"), get(v, "string_arm_val", "none"))
        @test all(in(("built", "refused")), arms)
        @info "a Julia string at a const std::string& (by-reference library, by-value library)" arms
    end
end
end # requires
