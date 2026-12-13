#!/usr/bin/env julia
# test/test_demangle_fallback.jl — a symbol the in-process demangler refuses
# goes to one that reads it (2026-12-12).
#
# The in-process demangler is `__cxa_demangle` of the libstdc++ Julia loads,
# older than the compiler. clang 17 and later mangle a non-type template
# parameter of dependent type (the `enable_if` idiom) with `Tn`, which it
# answers "invalid name"; `_demangle` then returned `nothing` without trying
# anything else, and every reader fell back to the symbol: imath's
# `Vec3<T>::length` was named `_ZNK9Imath_3_24Vec3IdE6lengthIdTnNSt9enable_ifI…`,
# and the curated pass dropped its last `_`, so it was not even the symbol.
#
# Now a refused name goes to the LLVM demangler (`llvm-cxxfilt`, `Tools`), in
# one batch per set of names and cached per process, its text normalised to the
# in-process spelling. The fallthrough, the batch and the name derivation's
# fallback are driven here with injected demanglers, so nothing depends on the
# host's; the last testset runs the real tool where there is one.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _DF_C = RepliBuild.Compiler
const _DF_W = RepliBuild.Wrapper

# The two repro symbols (Hub imath's repro, clang 23): a member template and a
# free function template, each with `Tn` in its template arguments.
const DF_TWICE = "_ZNK2tn1WIdE5twiceIdTnNSt9enable_ifIXsr3std17is_floating_pointIT_EE5valueEiE4typeELi0EEEdv"
const DF_HALF  = "_ZN2tn7half_ofIdTnNSt9enable_ifIXsr3std17is_floating_pointIT_EE5valueEiE4typeELi0EEES2_S2_"
# What llvm-cxxfilt prints for them.
const DF_TWICE_TEXT = "double tn::W<double>::twice<double, 0>() const"
const DF_HALF_TEXT  = "double tn::half_of<double, 0>(double)"
# A name the in-process demangler reads.
const DF_PLAIN = "_ZN2tn5plainEi"

# An in-process demangler that reads only what `table` has, and a fallback
# that records each call it gets.
refusing(table) = s -> get(table, s, nothing)
function recording(table)
    calls = Vector{Vector{String}}()
    f = syms -> (push!(calls, copy(syms)); Union{String,Nothing}[get(table, s, nothing) for s in syms])
    return f, calls
end

@testset "a refused name falls through to the fallback" begin
    inproc = refusing(Dict(DF_PLAIN => "tn::plain(int)"))
    fb, calls = recording(Dict(DF_TWICE => DF_TWICE_TEXT))
    @test _DF_C._demangle(DF_TWICE; inprocess = inproc, fallback = fb) == DF_TWICE_TEXT
    @test calls == [[DF_TWICE]]
    # A name the in-process demangler reads never reaches the fallback, so no
    # name it reads can move.
    never = syms -> error("the fallback was asked about $(syms)")
    @test _DF_C._demangle(DF_PLAIN; inprocess = inproc, fallback = never) == "tn::plain(int)"
    # Nothing reads it: `nothing`, as before.
    fb2, calls2 = recording(Dict{String,String}())
    @test _DF_C._demangle(DF_HALF; inprocess = inproc, fallback = fb2) === nothing
    @test calls2 == [[DF_HALF]]
    # Only an Itanium name is asked about: a C symbol is no C++ name.
    @test _DF_C._demangle("half_of"; inprocess = inproc, fallback = never) === nothing
end

@testset "a batch asks the fallback once, about the refused names only" begin
    inproc = refusing(Dict(DF_PLAIN => "tn::plain(int)", "_ZN2tn3oneEv" => "tn::one()"))
    fb, calls = recording(Dict(DF_TWICE => DF_TWICE_TEXT, DF_HALF => DF_HALF_TEXT))
    syms = [DF_PLAIN, DF_TWICE, "c_function", "_ZN2tn3oneEv", DF_HALF, "_Zunreadable"]
    got = _DF_C._demangle_many(syms; inprocess = inproc, fallback = fb)
    @test got == Union{String,Nothing}["tn::plain(int)", DF_TWICE_TEXT, nothing, "tn::one()", DF_HALF_TEXT, nothing]
    @test length(calls) == 1
    @test calls[1] == [DF_TWICE, DF_HALF, "_Zunreadable"]
    # Nothing refused: the fallback is not called at all.
    _, calls0 = recording(Dict{String,String}())
    fb0 = syms -> (push!(calls0, syms); fill(nothing, length(syms)))
    @test _DF_C._demangle_many([DF_PLAIN]; inprocess = inproc, fallback = fb0) == ["tn::plain(int)"]
    @test isempty(calls0)
end

@testset "nm's unread rows are demangled in one batch, the rest untouched" begin
    rows = [("0000000000001000", "T", DF_PLAIN, "tn::plain(int)"),
            ("0000000000001010", "W", DF_TWICE, DF_TWICE),     # nm printed it back
            ("0000000000001020", "T", "c_function", "c_function"),
            ("0000000000001030", "W", DF_HALF, DF_HALF)]
    calls = Vector{Vector{String}}()
    dm = syms -> (push!(calls, copy(syms));
                  Union{String,Nothing}[s == DF_TWICE ? DF_TWICE_TEXT : nothing for s in syms])
    out = _DF_C._demangle_unread(rows; demangle_many = dm)
    @test calls == [[DF_TWICE, DF_HALF]]
    @test out[1] == rows[1] && out[3] == rows[3]
    @test out[2] == ("0000000000001010", "W", DF_TWICE, DF_TWICE_TEXT)
    @test out[4] == rows[4]                     # nothing reads it: as nm printed it
    # Every row read: nothing is asked.
    @test _DF_C._demangle_unread(rows[1:1]; demangle_many = s -> error("asked")) == rows[1:1]
end

@testset "the LLVM demangler's text is normalised to the in-process spelling" begin
    N = _DF_C._normalize_llvm_demangling
    # A `Tn` instance: nothing to change.
    @test N(DF_TWICE_TEXT) == DF_TWICE_TEXT
    @test N(DF_HALF_TEXT) == DF_HALF_TEXT
    # `>>` closing two lists is `> >`; an operator's own `>` is kept.
    @test N("f<std::vector<int, std::allocator<int>>>(int)") == "f<std::vector<int, std::allocator<int> > >(int)"
    @test N("A<int>::operator>>(int)") == "A<int>::operator>>(int)"
    @test N("A<B<int>>::operator->() const") == "A<B<int> >::operator->() const"
    # `operator<` / `operator<<` with template arguments: libiberty's space.
    @test N("bool A::operator<<int>(int) const") == "bool A::operator< <int>(int) const"
    @test N("A& operator<<<int>(A&, int)") == "A& operator<< <int>(A&, int)"
    @test N("A::operator<<(int)") == "A::operator<<(int)"
    @test N("A::operator<<=(int)") == "A::operator<<=(int)"
    # Lambdas and unnamed types, numbered from #1.
    @test N("f()::'lambda'(int)::operator()(int) const") == "f()::{lambda(int)#1}::operator()(int) const"
    @test N("f()::'lambda0'()::operator()() const") == "f()::{lambda()#2}::operator()() const"
    @test N("f()::'lambda1'(double, auto const&)::operator()<int>(double, int const&) const") ==
          "f()::{lambda(double, auto:1 const&)#3}::operator()<int>(double, int const&) const"
    @test N("A::'unnamed'::x()") == "A::{unnamed type#1}::x()"
    @test N("A::'unnamed0'::x()") == "A::{unnamed type#2}::x()"
    # Vector types, and `std::nullptr_t` (`Dn`).
    @test N("bool p<double vector[4]>(double vector[4] const&)") == "bool p<double __vector(4)>(double __vector(4) const&)"
    @test N("void g(std::nullptr_t)") == "void g(decltype(nullptr))"
    # A local entity's enclosing function template has no return type in
    # libiberty, at the top and inside template arguments.
    @test N("void JPH::Add<JPH::E>(int)::'lambda'(int)::__invoke(int)") == "JPH::Add<JPH::E>(int)::{lambda(int)#1}::__invoke(int)"
    @test N("v<auto ns::bind<int>(int)::'lambda'()>::run(void*)") == "v<ns::bind<int>(int)::{lambda()#1}>::run(void*)"
    # A function template's own return type stays (both demanglers print it),
    # and so does the phrase of a special name.
    @test N("double tn::W<double>::twice<double, 0>() const") == "double tn::W<double>::twice<double, 0>() const"
    @test N("guard variable for int const& ns::get<int>()::r") == "guard variable for ns::get<int>()::r"
    # `(anonymous namespace)` is a scope, not an enclosing function.
    @test N("void (anonymous namespace)::f<int>(int)") == "void (anonymous namespace)::f<int>(int)"
    # The readers read the result as they read the in-process text.
    @test _DF_C._qualified_name_parts(N(DF_TWICE_TEXT)) == ["tn", "W<double>", "twice<double, 0>"]
    @test _DF_C._qualified_name_parts(N(DF_HALF_TEXT)) == ["tn", "half_of<double, 0>"]
end

@testset "a name that is still the symbol is the whole symbol" begin
    # No demangler read it: the metadata's name is the symbol. The curated pass
    # collapsed `__` and dropped the trailing `_` (`…S2_S2_` → `…S2_S2`).
    @test _DF_W._julia_function_name(DF_HALF, DF_HALF; rename = false) == DF_HALF
    @test _DF_W._julia_function_name(DF_TWICE, DF_TWICE; rename = false) == DF_TWICE
    @test _DF_W._julia_function_name("_ZN1a3b__cEv", "_ZN1a3b__cEv"; rename = false) == "_ZN1a3b__cEv"
    # A clone suffix is not an identifier character.
    @test _DF_W._julia_function_name("_Z1fv.cold", "_Z1fv.cold"; rename = false) == "_Z1fv_cold"
    # An empty derived name falls back to the whole symbol too.
    @test _DF_W._julia_function_name("", "_ZN1a1bE_"; rename = false) == "_ZN1a1bE_"
    # A read name is derived as it always was (the trailing `_` of a C++ name
    # is still the curated pass's to strip), and so is a C name.
    @test _DF_W._julia_function_name("tn_half_of_double_0", "_ZN2tn7half_ofIdLi0EEET_S1_"; rename = false) ==
          "tn_half_of_double_0"
    @test _DF_W._julia_function_name("flush_", "flush_"; rename = false) == "flush"
    @test _DF_W._julia_function_name("Vec3_double_length_double_0", DF_TWICE; rename = false) ==
          "Vec3_double_length_double_0"
end

if requires("llvm-cxxfilt reads clang's Tn", :llvm_cxxfilt)
@testset "llvm-cxxfilt reads clang's Tn" begin
    got = _DF_C._fallback_demangle_many([DF_TWICE, DF_HALF, "_Znot_a_name_at_all"])
    @test got == Union{String,Nothing}[DF_TWICE_TEXT, DF_HALF_TEXT, nothing]
    # Cached: asked again, no process (the answer is the same either way).
    @test _DF_C._FALLBACK_DEMANGLED[DF_TWICE] == DF_TWICE_TEXT
    @test _DF_C._FALLBACK_DEMANGLED["_Znot_a_name_at_all"] === nothing
    # Through `_demangle` with whatever the in-process demangler answers.
    @test _DF_C._demangle(DF_TWICE) == DF_TWICE_TEXT
    # On names both read, the normalised text is the in-process one (where
    # there is one): template closes, a local lambda.
    if _DF_C._cxa_demangle_ptr() != C_NULL
        both = ["_Z1fISt6vectorIiSaIiEEEvT_",
                "_ZZ1fvENKUliE_clEi",
                "_ZN2ns1AINS_1BIiEEE3getEv"]
        llvm = _DF_C._cxxfilt_many("llvm-cxxfilt", both)
        checked = 0
        for (s, l) in zip(both, llvm)
            @test l !== nothing
            @test _DF_C._normalize_llvm_demangling(l) == _DF_C._cxa_demangle(s)
            checked += 1
        end
        @test checked == length(both)
    end
end
end # requires
