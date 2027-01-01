# =============================================================================
# `[wrap.lengths]`: a returned pointer whose length is in a parameter, live
# (2026-12-31)
#
# lengths_test/ has each shape such a function comes in: text with no zero byte
# after it that the caller frees, the library's own, a pointer into an argument
# (the wrapper holds what it made of a Julia string until the copy is made),
# arrays of scalars and of structs, a count the caller gives, a null pointer; in
# C, and as C++ members, a virtual one, overloads and a `std::string` argument.
# probe.jl calls them in a process per wrapper, and compares with what the
# library wrote.
#
# Needs the C bucket; the C++ half needs libJLCS and clang++.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const LEN_DIR = joinpath(@__DIR__, "lengths_test")

# The library built once in a directory of its own, and wrapped with each table: the wrappers.
function len_build(name, language, sources, tables...; flags = "", extra = "", aot = false)
    dir = mktempdir()
    for f in readdir(LEN_DIR)
        endswith(f, ".jl") || cp(joinpath(LEN_DIR, f), joinpath(dir, f))
    end
    toml = joinpath(dir, "replibuild.toml")
    withenv("REPLIBUILD_JULIA_ENV" => "none") do
        redirect_stdout(devnull) do
            map(enumerate(tables)) do (i, table)
                write(toml, """
                [project]
                name = "$name"
                root = "$(escape_string(dir))"

                [compile]
                flags = ["-O2", "-fPIC"$flags]
                source_files = [$(join(repr.(sources), ", "))]
                include_dirs = ["."]
                aot_thunks = $aot

                [link]
                optimization_level = "2"

                [binary]
                type = "shared"

                [wrap]
                language = "$language"
                $extra

                [wrap.lengths]
                $table
                """)
                i == 1 && RepliBuild.build(toml)
                wrapper = RepliBuild.wrap(toml)
                cp(wrapper, joinpath(dir, "wrapper$i.jl"))
            end
        end
    end
end

function len_probe(wrapper, language, cases)
    r = run_isolated(`$(joinpath(LEN_DIR, "probe.jl")) $wrapper $language`; timeout = 600)
    v = probe_verdicts(r.output)
    @test [c => get(v, c, "no PROBE line") for c in cases] == [c => "PASS" for c in cases]
    @test r.ok && haskey(v, "PROBE_DONE") && length(v) == length(cases) + 1
end

@testset "[wrap.lengths]: a returned pointer with its length in a parameter" begin
    @testset "C" begin
        table = "ln_get = \"vallen\"\nln_unnamed = 2\nln_find = \"left\"\n" *
                join("$f = \"n\"\n" for f in ("ln_kept", "ln_from", "ln_bytes", "ln_raw", "ln_marks", "ln_ints",
                                             "ln_head", "ln_names", "ln_signed", "ln_negative"))
        (w, none) = len_build("lengths", "c", ["lengths.c"], table, "";
                              extra = "[wrap.cstring_owned]\nln_get = \"ln_release\"")
        len_probe(w, "c", ["owned_text", "null", "raw", "text", "elements", "a_copy", "negative", "into_an_argument", "into_a_buffer"])
        @test !occursin("ReturnedLengths", read(none, String))
        # The metadata of a real build: a type only declared, a union.
        for (f, t) in ("ln_eithers" => "either", "ln_count" => "returns `int`, which is no pointer", "ln_flag" => "`const size_t* n`, which is no integer")
            err = try len_build("lengths", "c", ["lengths.c"], "$f = \"n\""); "" catch e; sprint(showerror, e) end
            @test occursin("\"$f\"", err) && occursin(t, err)
        end
    end

    if requires("[wrap.lengths], C++", :libJLCS, :clangxx)
        table = """
            "ln::Store::key(*" = "klen"
            "ln::Store::spans*" = "count"
            "*::kind(*" = "n"
            "ln::Store::data*" = "n"
            "ln::Store::pick*" = "n"
            "ln::tail*" = "n"
            "ln::quiet*" = "n"
            "ln::same*" = "n"
            "ln::through*" = "n"
            ln_marks = "n"
            """
        cases = ["members", "raw", "virtual", "overloads", "into_an_argument", "into_a_char_argument",
                 "into_a_char_argument_thunk", "plain_call"]
        @testset "C++, $(aot ? "compiled" : "JIT") thunks" for aot in (false, true)
            (w,) = len_build("measures", "cpp", ["store.cpp", "lengths.c"], table; aot,
                             flags = ", \"-std=c++17\", \"-fstandalone-debug\"", extra = "shim_headers = [\"store.hpp\"]")
            @test occursin("invoke_aot_ptr(", read(w, String)) == aot
            len_probe(w, "cpp", cases)
        end
        @testset "a function that is then called as another is" begin
            err = try
                len_build("measures", "cpp", ["store.cpp", "lengths.c"], "\"ln::Store::part(int, *\" = \"n\"";
                          flags = ", \"-std=c++17\", \"-fstandalone-debug\"", extra = "shim_headers = [\"store.hpp\"]")
                ""
            catch e
                sprint(showerror, e)
            end
            @test occursin("_ZNK2ln5Store4partEi, _ZNK2ln5Store4partEiPm", err)
        end
    end # requires
end
