# =============================================================================
# A row of the forced unit whose compile error names no line of it, live
# (2026-12-23)
#
# The forced unit traces a compile error to a row by the unit's lines its
# diagnostics name. A defaulted copy constructor over a std::vector of a type
# C++ only moves has an error whose notes stop at the defaulted definition.
# Constructors and member functions were then tried alone; the functions that
# make an object with `new`, the calls that leave default arguments out and
# the `delete` rows never were, so one of those refused the whole unit
# (spdlog's `circular_q<async_msg>`: 0 of 405 inline members forced).
#
# test/heap_row_alone_test, whose element is move-only:
#
#   ring<item>  its copy: a constructor row and a `new` row fail, unnamed.
#   tray        holds a ring<item> and has no move constructor:
#               `counter::weigh(tray, int = 2)` with the default left out
#               copies one, so a default-argument row fails, unnamed.
#   shared      a protected destructor: `del<shared>` fails in the helper.
#   gauge       declared in tail.h, which compiles only after ring.h: the
#               include block compiles, so the header is not to blame.
#   counter     has nothing to do with any of it.
#
# The control is the same library with a copyable element (-DHQ_COPYABLE).
#
# Needs clang++. The wrapper's text is read, nothing is called.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const HRA_SRC = joinpath(@__DIR__, "heap_row_alone_test")

# Builds and wraps a copy of the fixture: `(metadata, wrapper text)`.
function hra_build(define::String)
    dir = joinpath(mktempdir(), "heaprow")
    cp(HRA_SRC, dir)
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "heaprow"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++17", "-O2", "-fPIC", "-fstandalone-debug"$(isempty(define) ? "" : ", \"-D$define\"")]
    source_files = ["$(escape_string(joinpath(dir, "lib.cpp")))"]
    include_dirs = ["$(escape_string(dir))"]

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

    [cache]
    enabled = false
    """)
    withenv("REPLIBUILD_JULIA_ENV" => "none") do
        redirect_stdout(devnull) do
            RepliBuild.build(toml_path)
            RepliBuild.wrap(toml_path)
        end
    end
    return (RepliBuild._read_json(joinpath(dir, "julia", "compilation_metadata.json")),
            read(joinpath(dir, "julia", "Heaprow.jl"), String))
end

hra_syms(rows) = Set{String}(String(f["symbol"]) for f in rows)
hra_reason(rows, sym) = join((String(f["reason"]) for f in rows if f["symbol"] == sym), " | ")
const HRA_RING_COPY = "_ZN2hq4ringINS_4itemEEC4ERKS2_"
const HRA_TRAY_COPY = "_ZN2hq4trayC4ERKS0_"
const HRA_WEIGH = "_ZNK2hq7counter5weighENS_4trayEi"

if requires("a forced unit's row whose error names no line, live", :clangxx)
@testset "A forced unit's row whose error names no line, live" begin
    (md, code) = hra_build("")
    (cmd, ccode) = hra_build("HQ_COPYABLE")
    heap(m) = m["heap_constructors"]
    short(m) = hra_syms(m["default_arguments"]["bound"])

    @testset "no row is skipped for the whole unit" begin
        for m in (md, cmd), key in ("inline_methods", "inline_constructors", "heap_constructors")
            @test !any(f -> occursin("the unit did not compile", String(f["reason"])), m[key]["skipped"])
        end
    end

    @testset "the rows with nothing wrong are kept" begin
        methods = hra_syms(md["inline_methods"]["forced"])
        @test methods == hra_syms(cmd["inline_methods"]["forced"])
        for sym in ("_ZNK2hq7counter5valueEv", HRA_WEIGH, "_ZNK2hq5gauge4readENS_4modeE", "_ZN2hq6shared5unrefEv")
            @test (sym, sym in methods) == (sym, true)
        end
        for name in ("hq_counter_value", "hq_counter_weigh", "hq_gauge_read", "hq_shared_unref")
            @test (name, occursin("function $name(", code)) == (name, true)
        end
        @test occursin("function hq_counter_value(", ccode)
    end

    @testset "the rows at fault are skipped alone, with their own error" begin
        # Exactly the two copies: in the control they are all there is more.
        for (key, kept) in (("inline_constructors", "forced"), ("heap_constructors", "bound"))
            # (`item`'s own copy constructor is deleted here, and one of the control's.)
            @test setdiff(hra_syms(cmd[key][kept]), hra_syms(md[key][kept]), ["_ZN2hq4itemC4ERKS0_"]) ==
                  Set([HRA_RING_COPY, HRA_TRAY_COPY])
            for sym in (HRA_RING_COPY, HRA_TRAY_COPY)
                why = hra_reason(md[key]["skipped"], sym)
                @test startswith(why, "does not compile: ") && occursin("error: ", why)
                @test occursin("deleted constructor of 'hq::item'", why)
            end
        end
        @test !isempty(heap(md)["bound"])
        # The short call copies a tray; the member itself is bound above.
        @test HRA_WEIGH in short(cmd)
        @test !(HRA_WEIGH in short(md))
    end

    @testset "a class `delete` refuses loses its deleter, and nothing else" begin
        for m in (md, cmd)
            @test "_ZN2hq6sharedC4Ei" in hra_syms(heap(m)["bound"])
            @test !haskey(heap(m)["deleters"], "shared")
            @test haskey(heap(m)["deleters"], "box")
        end
    end
end
end # requires
