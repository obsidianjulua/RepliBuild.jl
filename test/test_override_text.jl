#!/usr/bin/env julia
# test/test_override_text.jl — text between C++ and the Julia functions it
# calls (a class's virtual functions, a `std::function`), beside a `std::string`
# by value: without a toolchain, C++ played by this file.
# test_override_text_live.jl builds, wraps and calls them.

using Test
using RepliBuild

const _OT_CF = RepliBuild.CxxFunctions
const _OT_CO = RepliBuild.CxxOverrides

# What C++ is given for `f`'s result, called through either C function's body.
function _ot_calls(f)
    h = _OT_CF.Holder(f, "function<const char *()>", true, nothing, false, false)
    m = _OT_CO.Member(:name, "n::L::name() const", true, true, Cstring, (), nothing)
    c = _OT_CO.Class("n::L", _OT_CO.CONVENTION, "end", "lib", [m])
    o = _OT_CO.Object(c, _OT_CO.Context(C_NULL, 0, 0), Union{Nothing,_OT_CO.Slot}[nothing],
                      fill((C_NULL, C_NULL), 1), false)
    s = _OT_CO.Slot(f, m, o)
    thrown = Ref{Culonglong}(0)
    call(mod, x) = GC.@preserve x thrown mod.callback(Cstring, pointer_from_objref(x),
                                                      Base.unsafe_convert(Ptr{Culonglong}, thrown))
    return (("std::function", h, () -> call(_OT_CF, h), thrown), ("virtual function", s, () -> call(_OT_CO, s), thrown))
end
_ot_error(thrown) = (id = thrown[]; thrown[] = 0;
    try
        RepliBuild.JITManager.throw_cxx("RepliBuild: Julia error #$(id), thrown by a Julia function C++ called")
    catch e
        e
    end)

@testset "A const char* a Julia function gives back" begin
    results = Any["one", "two", "one", SubString("xonex", 2, 4), "", nothing]
    i = Ref(0)
    next() = (r = results[i[] += 1]; r isa String ? String(codeunits(r)[:]) : r)      # a new String each time
    for k in 1:2
        i[] = 0
        (what, held, call, thrown) = _ot_calls(next)[k]
        @testset "$what" begin
            ps = [call() for _ in results]
            GC.gc()
            # Every text is still there, whatever was given after it, and one
            # text has one address.
            @test GC.@preserve held unsafe_string.(ps[1:5]) == ["one", "two", "one", "one", ""]
            @test ps[1] == ps[3] == ps[4] != ps[2]
            @test ps[6] == C_NULL && thrown[] == 0
            @test sort!(collect(keys(held.texts.kept))) == ["", "one", "two"]
        end
    end
    # An address is the caller's own to keep alive: it passes, and is not kept.
    s = "mine"
    for (what, held, call, thrown) in _ot_calls(() -> pointer(s))
        @test (what, GC.@preserve s call() == Cstring(pointer(s))) == (what, true)
        @test thrown[] == 0 && held.texts.kept === nothing
    end
    # A NUL would cut the text, and a number is no text.
    for (what, held, call, thrown) in _ot_calls(() -> "a\0b")
        @test call() == C_NULL && thrown[] != 0
        @test _ot_error(thrown) isa ArgumentError
    end
    for (what, held, call, thrown) in _ot_calls(() -> 5)
        @test call() == C_NULL && _ot_error(thrown) isa MethodError
    end
end
