# test_thunks_other_dialect_live.jl — a wrapper whose thunks library was
# compiled for another dialect loads, and calls through the JIT.
#
# After the dialect's ABI changes, every thunks library on disk imports a
# libJLCS of the old soname, and its wrapper used to refuse to load until the
# package was wrapped again. Here a C++ library is built and wrapped with
# `aot_thunks = true`, and the soname its thunks library imports is rewritten to
# another number (`restamp_thunks!`): the file every such package has after an
# upgrade. A stand-in for the old libJLCS sits beside it, where the thunks
# library's RUNPATH ($ORIGIN first) finds it, so a loader that opened the file
# would bring it in. The wrapper's text is untouched.
#
# In children:
#   served   one warning, no old libJLCS in the process, and every kind of thunk
#            gives what C++ gives: plain, virtual, pure virtual, records by
#            value, a return built in the caller's buffer, exceptions with
#            their objects, calls from other threads. A second load is silent.
#   refused  the same files with an empty compilation_metadata.json, then
#            with none; the JIT makes the thunks from it. The error that says
#            to wrap again, as before.
#   own      the thunks library as `wrap` left it: opened, no warning, no JIT.
#
# Negative check: make `JITManager._other_jlcs_needed` answer `nothing`:
# "served" is refused at load. ELF only.

using Test
using RepliBuild
import Libdl

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const _TOL_SOURCE = """
#include <stdexcept>
#include "tod.h"
Counter::Counter(int start) : n(start) {}
Counter::~Counter() {}
int Counter::add(int v) { n += v; return n; }
void Counter::set(int v) { if (v < 0) throw std::out_of_range("set: negative"); n = v; }
Duo Counter::pair() const { return Duo{(double)n, -(double)n}; }
Shape::~Shape() {}
int Shape::sides() const { return 0; }
double Square::area() const { return side * side; }
int Square::sides() const { return 4; }
Self::Self(int v) : value(v), me(this) {}
Self::Self(const Self& o) : value(o.value), me(this) {}
Self::~Self() {}
bool Self::intact() const { return me == this; }
Self make_self(int v) { return Self(v); }
Duo swapped(Duo p) { return Duo{p.b, p.a}; }
std::string Counter::greeting(int k) const { return std::string("hello ") + std::to_string(n + k); }
Shape* new_square(double side) { if (side <= 0) throw std::invalid_argument("no side"); return new Square(side); }
Counter* new_counter(int start) { return new Counter(start); }
"""
const _TOL_HEADER = """
#pragma once
#include <string>
struct Duo { double a; double b; };
class Counter { public: Counter(int start); ~Counter(); int add(int v); void set(int v); Duo pair() const; std::string greeting(int k) const; int n; };
class Shape { public: virtual ~Shape(); virtual double area() const = 0; virtual int sides() const; };
class Square : public Shape { public: Square(double s) : side(s) {} double area() const override; int sides() const override; double side; };
class Self { public: Self(int v); Self(const Self& o); ~Self(); bool intact() const; int value; Self* me; };
Self make_self(int v);
Duo swapped(Duo p);
Shape* new_square(double side);
Counter* new_counter(int start);
"""

const _TOL_PROBE = raw"""
using RepliBuild, Logging
import Libdl
const JM = RepliBuild.JITManager
const WRAPPER, WANT = ARGS[1], ARGS[2]
probe(f, name) = (println("PROBE ", name, ": ", try
    r = f(); r === true ? "PASS" : "FAIL " * replace(repr(r), '\n' => " | ")
catch e
    "FAIL threw " * replace(sprint(showerror, e), '\n' => " | ")
end); flush(stdout))
thrown(f) = try f(); nothing catch e; e end

struct Kept <: AbstractLogger; said::Vector{String}; end
Logging.min_enabled_level(::Kept) = Logging.Warn
Logging.shouldlog(::Kept, args...) = true
Logging.handle_message(l::Kept, level, msg, args...; kw...) = push!(l.said, string(msg))
function load()
    log = Kept(String[])
    err = with_logger(() -> thrown(() -> include(WRAPPER)), log)
    return (err, log.said)
end
jlcs() = filter(p -> startswith(basename(p), "libJLCS.so"), Libdl.dllist())
thunks_open() = any(endswith("_thunks.so"), Libdl.dllist())

const (ERR, SAID) = load()
if WANT == "refused"
    said = ERR === nothing ? "" : sprint(showerror, ERR)
    probe(() -> occursin("another libJLCS", said) && occursin("RepliBuild.wrap", said) || said, "refused")
    probe(() -> any(contains(ARGS[3]), SAID) || SAID, "says_why")
    println("PROBE_DONE"); exit()
end

probe(() -> ERR === nothing || sprint(showerror, ERR), "loads")
served = filter(s -> occursin("this RepliBuild speaks dialect", s), SAID)
if WANT == "served"
    probe("one_warning") do
        (length(SAID) == 1 && length(served) == 1 && occursin(WRAPPER, served[1]) &&
         occursin("dialect $(ARGS[3]);", served[1]) &&
         occursin("dialect $(RepliBuild.JLCSLibrary.ABI_VERSION).", served[1]) &&
         occursin("RepliBuild.wrap($(repr(ARGS[4])))", served[1])) || SAID
    end
    probe(() -> !thunks_open(), "thunks_library_not_opened")
    probe(() -> length(JM.GLOBAL_JIT.engines) == 1, "served_by_the_jit")
else
    probe(() -> isempty(SAID) || SAID, "no_warning")
    probe(thunks_open, "thunks_library_opened")
    probe(() -> isempty(JM.GLOBAL_JIT.engines), "no_jit")
end
probe("one_libJLCS") do
    l = jlcs()
    (length(l) == 1 && realpath(l[1]) == realpath(RepliBuild.MLIRNative.libJLCS_path())) || l
end

const M = Tod
probe(() -> (n = length(M._THUNK_SLOTS); n > 10 && all(s -> s[1][] != C_NULL, M._THUNK_SLOTS)), "every_slot_resolved")
probe(() -> any(endswith("_thunk_inplace"), last.(M._THUNK_SLOTS)), "has_an_in_place_thunk")
# libstdc++ tags a function returning std::string, and the tag is in its name.
const greeting = getglobal(M, only(filter(n -> occursin(r"^Counter_greeting(_abi_cxx11_?)?$", string(n)), names(M; all = true))))
c = M.new_counter(10)
probe(() -> M.Counter_add(c, 5) == 15, "member")
probe(() -> (p = M.Counter_pair(c); (p.a, p.b) == (15.0, -15.0)), "record_from_member")
probe(() -> (p = M.swapped(M.Duo(1.0, 2.0)); (p.a, p.b) == (2.0, 1.0)), "record_by_value")
s = M.new_square(3.0)
probe(() -> M.Shape_sides(s) == 4, "virtual")
probe(() -> M.Shape_area(s) == 9.0, "pure_virtual")
probe(() -> (o = M.make_self(7); M.Self_intact(o)), "built_in_place")
probe(() -> greeting(c, 3) == "hello 18", "string")
probe("exception") do
    e = thrown(() -> M.Counter_set(c, -1))
    (e isa JM.CxxException && e.message == "set: negative" && e.type == "std::out_of_range" &&
     e.object !== nothing && M.Counter_add(c, 0) == 15) || repr(e)
end
probe("exception_from_pointer_return") do
    e = thrown(() -> M.new_square(-1.0))
    (e isa JM.CxxException && e.message == "no side") || repr(e)
end
probe("other_threads") do
    Threads.nthreads() > 1 || return "one thread"
    ok = Threads.Atomic{Int}(0)
    ids = zeros(Int, 200)
    Threads.@threads :static for i in 1:200
        ids[i] = Threads.threadid()
        k = M.new_counter(i)
        e = thrown(() -> M.Counter_set(k, -i))
        p = M.swapped(M.Duo(i, -i))
        (M.Counter_add(k, 1) == i + 1 && e isa JM.CxxException && p.a == -i &&
         greeting(k, 0) == "hello $(i + 1)") && Threads.atomic_add!(ok, 1)
    end
    (ok[] == 200 && length(unique(ids)) > 1) || (ok[], length(unique(ids)))
end
probe("a_second_load_is_silent") do
    (err, said) = load()
    said = filter(!startswith("replacing"), said)
    N = @invokelatest getglobal(Main, :Tod)
    (err === nothing && isempty(said) && N !== M &&
     (@invokelatest N.swapped(@invokelatest N.Duo(1.0, 2.0))).a == 2.0 && length(jlcs()) == 1) || (err, said)
end
println("PROBE_DONE")
"""

if !Sys.islinux()
    @testset "thunks of another dialect, live (skipped — ELF only)" begin
        @test_skip false
    end
elseif requires("thunks of another dialect, live", :libJLCS, :clang, :clangxx)
@testset "thunks of another dialect, live" begin
    dir = realpath(mktempdir())
    mkpath(joinpath(dir, "src")); mkpath(joinpath(dir, "include"))
    write(joinpath(dir, "src", "tod.cpp"), _TOL_SOURCE)
    write(joinpath(dir, "include", "tod.h"), _TOL_HEADER)
    script = joinpath(dir, "probe.jl")
    write(script, _TOL_PROBE)
    toml = joinpath(dir, "replibuild.toml")
    write(toml, """
    [project]
    name = "tod"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    include_dirs = ["include"]
    source_files = ["src/tod.cpp"]
    aot_thunks = true

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    """)
    RepliBuild.build(toml)
    wrapper = RepliBuild.wrap(toml)
    out = dirname(wrapper)
    thunks = joinpath(out, "libtod_thunks.so")
    @test isfile(thunks)

    called = ["every_slot_resolved", "has_an_in_place_thunk", "member", "record_from_member", "record_by_value",
              "virtual", "pure_virtual", "built_in_place", "string", "exception", "exception_from_pointer_return",
              "other_threads", "a_second_load_is_silent", "loads", "one_libJLCS"]
    function check(want, cases, args...)
        r = run_isolated(`-t 4 $script $wrapper $want $args`; timeout = 600)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for name in cases
            verdict = get(v, name, "no PROBE line")
            @test (name, startswith(verdict, "PASS") ? "PASS" : verdict) == (name, "PASS")
        end
        @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(cases)
    end

    @testset "of this dialect: opened as before" begin
        check("own", vcat(called, ["no_warning", "thunks_library_opened", "no_jit"]))
    end

    text = read(wrapper)
    other = restamp_thunks!(thunks)
    needed = RepliBuild.Compiler._needed_libraries(thunks)
    @test other in needed && !("libJLCS.so.$(RepliBuild.JLCSLibrary.ABI_VERSION)" in needed)
    (said, code) = RepliBuild.BuildBridge.execute("clang", ["-shared", "-fPIC", "-x", "c", "/dev/null",
        "-o", joinpath(out, other), "-Wl,-soname,$other"])
    @test code == 0

    @testset "of another dialect: served by the JIT" begin
        check("served", vcat(called, ["one_warning", "thunks_library_not_opened", "served_by_the_jit"]),
              String(last(split(other, '.'))), toml)
        @test read(wrapper) == text
    end

    @testset "of another dialect, and nothing for the JIT to work from: refused" begin
        write(joinpath(out, "compilation_metadata.json"), "{}")
        check("refused", ["refused", "says_why"], "none of the thunks")
        rm(joinpath(out, "compilation_metadata.json"))
        check("refused", ["refused", "says_why"], "compilation_metadata.json")
    end
end
end # requires
