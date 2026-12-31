# =============================================================================
# A Julia IO where C++ takes a standard stream, live (2026-12-23)
#
# The rules of test_streams.jl, on two libraries built, wrapped and called
# from Julia in a child, through the JIT and through thunks compiled ahead of
# time.
#
#   streams.cpp    printers and readers: an IOBuffer, a file, a pipe, stdout;
#                  strings and bytes with every value; a call that throws; the
#                  stream returned; overloads beside a string; two streams;
#                  a return built in the caller's buffer; classes that keep
#                  the stream; megabytes; nothing left allocated.
#   lookalike.cpp  a library's own `basic_ostream`, with the standard one's
#                  name in the debug information. It includes no <sstream>, so
#                  its wrapper shows whether the build's own unit, which does,
#                  brings a type of that header into a wrapper: it must not.
#
# Negative checks: make `CxxStreams.written!` return `result` alone (the
# output probes fail), or `CxxStreams._end!` skip its `ccall`
# ("nothing_is_left_allocated" fails: over 4000 bytes a call), or
# `CxxStreams._refuse_temporary` return its argument
# ("a_constructor_takes_a_stream_that_lasts" fails).
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const STL_IO_DIR = joinpath(@__DIR__, "streams_test")
const STL_IO_PROBES = ["output_to_an_iobuffer", "output_to_other_ios", "a_large_output", "a_call_that_throws",
                       "the_stream_comes_back", "input_every_way", "overloads", "two_streams_in_one_call",
                       "a_list_of_initial_values_and_a_stream",
                       "beside_a_built_return", "a_stream_the_object_keeps", "a_constructor_takes_a_stream_that_lasts",
                       "nothing_is_left_allocated",
                       "what_takes_no_io"]

# Regenerated each run: it holds absolute, machine-local paths.
function stl_io_toml(name::String, source::String, aot::Bool)
    path = joinpath(STL_IO_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "$(name)"
    root = "$(escape_string(STL_IO_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(STL_IO_DIR, "src", source)))"]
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
function stl_io_clean()
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(STL_IO_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
end
function stl_io_check(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end
stl_io_sig(code, name) = (m = match(Regex("\nfunction $name\\(([^\n]*?)\\)(?:::[^\n]*)?\n"), code);
                          m === nothing ? "no function $name" : String(m.captures[1]))

if requires("a Julia IO at a standard stream, live", :libJLCS, :clangxx)
@testset "A Julia IO at a standard stream, live" begin
    @testset "the unit compiles under every dialect a library may use" begin
        O = RepliBuild.OwnershipUnit
        rows = [Dict{String,Any}("id" => i, "key" => "stream $t", "stream" => true, "expr" => t, "from" => "t", "headers" => String[])
                for (i, t) in enumerate(("std::ostream", "std::istream", "std::wostream", "std::ios"))]
        mktempdir() do dir
            src = joinpath(dir, "own.cpp")
            write(src, O.unit_text(String[], rows))
            clang = RepliBuild.BuildBridge.find_executable("clang++")
            for flags in (["-std=c++11"], ["-std=c++23"], ["-std=c++17", "-fno-exceptions", "-fno-rtti"])
                ir = joinpath(dir, "own.ll")
                rm(ir; force = true)
                run(ignorestatus(`$clang $flags -Wall -Wextra -Werror -S -emit-llvm -o $ir $src`))
                @test isfile(ir)
                @test Dict(k => v.flags for (k, v) in O.strm_facts(ir)) == Dict(1 => 1, 2 => 2, 3 => 0, 4 => 0)
            end
        end
    end

    stl_io_clean()
    toml_path = stl_io_toml("strm", "streams.cpp", false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))

    @testset "what the build's compiler said" begin
        own = meta["ownership"]
        @test sort!(collect(keys(own["streams"]))) == ["std::istream", "std::ostream"]
        why = Dict(String(s["key"]) => String(s["reason"]) for s in own["not_streams"])
        @test length(why) == 2
        @test any(((k, r),) -> occursin("basic_ostream<wchar_t", k) && r == RepliBuild.OwnershipUnit.NOT_A_STREAM, why)
        @test any(((k, r),) -> occursin("basic_ofstream<char", k) && r == RepliBuild.OwnershipUnit.NOT_ASKED_STREAM, why)
        @test !any(k -> occursin("stream", k), keys(own["types"]))
        @test !any(f -> startswith(String(get(f, "mangled", "")), "replibuild_own_"), meta["functions"])
    end
    @testset "the wrapper" begin
        @test startswith(stl_io_sig(code, "st_print_point"), "os::Union{Base.IO, RepliBuild.CxxStreams.OutStream, Ref{")
        @test occursin("AbstractString", stl_io_sig(code, "st_count_bytes"))
        @test !occursin("IO", stl_io_sig(code, "st_print_wide")) && !occursin("IO", stl_io_sig(code, "st_print_file"))
    end
    @testset "called from Julia, through the JIT" begin
        stl_io_check(run_isolated(`$(joinpath(STL_IO_DIR, "probe_streams.jl")) $wrapper jit`; timeout = 900), STL_IO_PROBES)
    end
    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(stl_io_toml("strm", "streams.cpp", true))
        @test isfile(aot_wrapper)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        stl_io_check(run_isolated(`$(joinpath(STL_IO_DIR, "probe_streams.jl")) $aot_wrapper aot`; timeout = 900),
                     vcat(["aot_thunks_resolved"], STL_IO_PROBES))
    end

    @testset "a library's own class of the standard one's name" begin
        stl_io_clean()
        toml_path = stl_io_toml("lookalike", "lookalike.cpp", false)
        redirect_stdout(devnull) do
            RepliBuild.build(toml_path)
        end
        wrapper = RepliBuild.wrap(toml_path)
        code = read(wrapper, String)
        own = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))["ownership"]
        @test sort!(collect(keys(own["streams"]))) == ["std::istream", "std::ostream"]
        @test startswith(only(own["not_streams"])["key"], "lk::basic_ostream<char")
        @test occursin("Base.IO", stl_io_sig(code, "so_print_one"))
        @test stl_io_sig(code, "lk_put_to") == "os::Ref{basic_ostream_char_std_char_traits_char}, n::Integer"
        # Nothing of <sstream>, which the build's unit includes and this
        # library does not, is in the wrapper. The types it defines are the
        # library's class, its string's bytes, and what <ostream> itself gives
        # the class of that name (as before there were streams).
        types = Set(String(m.captures[1]) for m in eachmatch(r"^(?:mutable struct|struct|primitive type) (\w+)"m, code))
        @test "basic_ostream_char_std_char_traits_char" in types
        @test issubset(types, ["Managedbasic_ostream_char_std_char_traits_char", "basic_ostream_char_std_char_traits_char",
                               "basic_streambuf_char_std_char_traits_char", "basic_string_char_std_char_traits_char_std_allocator_char",
                               "_Ios_Fmtflags", "_Ios_Iostate", "_Ios_Openmode", "_Ios_Seekdir", "event"])
        @test !occursin(r"^[^#\n]*(?:stringbuf|[io]stringstream_char)"m, code)
        # The makers' names: `std_string` has a method for text and one for a string C++ gave.
        makers = sort!(unique!([String(m.captures[1]) for m in eachmatch(r"^(std_\w+)\("m, code)]))
        @test makers == ["std_istringstream", "std_ostringstream", "std_string"]
        @test !any(l -> occursin("stringstream", l), Iterators.filter(l -> startswith(l, "export "), eachline(IOBuffer(code))))
        stl_io_check(run_isolated(`$(joinpath(STL_IO_DIR, "probe_lookalike.jl")) $wrapper`; timeout = 900),
                     ["the_real_stream", "the_librarys_own_class"])
    end
end
end # requires
