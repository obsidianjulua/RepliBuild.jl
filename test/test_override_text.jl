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

@testset "A string where C++ may write, or where it is no text" begin
    for R in (Ptr{Cchar}, Ptr{UInt8}, Ptr{Int8}), x in ("text", SubString("a text", 3)), f in (_OT_CF._result, _OT_CO._given)
        t = _OT_CF.Texts()
        e = try f(R, x, t) catch e e end
        @test e isa ArgumentError && occursin("give back `pointer(buf)`", e.msg) && t.kept === nothing
        @test f(R, R(16), t) == R(16)
    end
    @test _OT_CO._given(Ptr{UInt8}, nothing, _OT_CF.Texts()) == C_NULL
end

# ── A std::string to fill ────────────────────────────────────────────────────
# C++'s string is stood in for by {pointer, count} over memory this file counts:
# a constructor (or a builder that can refuse) and a destructor as C functions.

const _OT_SS = RepliBuild.StdStrings
const _OT_LIVE = Ref(0)                # buffers made less buffers freed
const _OT_REFUSE = Ref(0)              # a builder refuses this many characters or more; 0: none
function _ot_make(o::Ptr{Cvoid}, p::Ptr{UInt8}, n::Csize_t)::Cvoid
    q = Ptr{UInt8}(Libc.malloc(n + 1))
    unsafe_copyto!(q, p, n)
    unsafe_store!(Ptr{Ptr{UInt8}}(o), q, 1)
    unsafe_store!(Ptr{Csize_t}(o), n, 2)
    _OT_LIVE[] += 1
    return
end
_ot_make_alloc(o::Ptr{Cvoid}, p::Ptr{UInt8}, n::Csize_t, a::Ptr{Cvoid})::Cvoid = (_ot_make(o, p, n); return)
_ot_build(o::Ptr{Cvoid}, p::Ptr{UInt8}, n::Csize_t)::Cint = (0 < _OT_REFUSE[] <= n) ? Cint(1) : (_ot_make(o, p, n); Cint(0))
_ot_end(o::Ptr{Cvoid})::Cvoid = (Libc.free(unsafe_load(Ptr{Ptr{UInt8}}(o), 1)); _OT_LIVE[] -= 1; return)

@testset "A std::string C++ owns, read and written from Julia" begin
    dtor = @cfunction(_ot_end, Cvoid, (Ptr{Cvoid},))
    ctor = @cfunction(_ot_make, Cvoid, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t))
    alloc = @cfunction(_ot_make_alloc, Cvoid, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{Cvoid}))
    build = @cfunction(_ot_build, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t))
    r = _OT_SS.Reader(:pointer_length, 0, 8)
    lib = "ot-no-such-library"
    lock(_OT_SS._DTORS_LOCK) do
        for (s, p) in (("D1", dtor), ("C1", ctor), ("C1a", alloc), ("B", build))
            _OT_SS._DTORS[(lib, s)] = p
        end
    end
    object = zeros(UInt, 2)
    p = Ptr{Cvoid}(pointer(object))
    GC.@preserve object for args in (("C1", false, "D1"), ("C1a", true, "D1"), (_OT_SS.Builder("B"), "D1"))
        t = "start"
        GC.@preserve t _ot_make(p, pointer(t), Csize_t(5))
        s = _OT_SS.existing(p, lib, args..., r)
        @test (s[], s == "start", length(s)) == ("start", true, 5)
        s[] = SubString("a longer text", 3)
        @test s[] == "longer text" && append!(s, "!", UInt8[0x3f, 0x00]) === s && String(s) == "longer text!?\0"
        append!(s, s)
        @test s[] == "longer text!?\0"^2
        @test _OT_LIVE[] == 1                 # each replaced text was ended, once
        # What a function of the library is given is the object at that address.
        @test _OT_SS.address(s) == p
        # Letting go of it ends nothing: the object is C++'s.
        RepliBuild.release!(s)
        @test _OT_LIVE[] == 1 && !RepliBuild.isalive(s)
        @test_throws ArgumentError s[] = "x"
        _ot_end(p)
    end
    # A text that cannot be made: an error, and still a string.
    GC.@preserve object begin
        t = "start"
        GC.@preserve t _ot_make(p, pointer(t), Csize_t(5))
        s = _OT_SS.existing(p, lib, _OT_SS.Builder("B"), "D1", r)
        _OT_REFUSE[] = 100
        @test_throws ErrorException s[] = "x"^100
        @test s[] == "" && _OT_LIVE[] == 1
        _OT_REFUSE[] = 0
        _ot_end(p)
    end
    @test_throws ArgumentError _OT_SS.existing(C_NULL, lib, "C1", false, "D1", r)
    # One Julia made is written the same way, and ended once.
    s = _OT_SS.lasting("abc", 16, lib, "C1", false, "D1", r)
    s[] = "other"
    @test s[] == "other" && _OT_LIVE[] == 1
    RepliBuild.release!(s)
    @test _OT_LIVE[] == 0
    # No constructor on this host: said, and the string is as it was.
    e = try _OT_SS.StdString(UInt8[], p, dtor, r)[] = "x" catch e e end
    @test e isa ErrorException && occursin("cannot be written from Julia", e.msg)
end

@testset "Which modules name one: a string a Julia function is given to write" begin
    W = RepliBuild.Wrapper
    key = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
    own = "basic_string<char, std::char_traits<char>, my::Arena<char> >"
    S = "std::__cxx11::$key"
    written(t) = W._names_written(t, key)
    @test all(written, ["$S*", "$S&", "std::$key *", "std::function<void ($S&)>", "function<void (int, std::$key &)>",
                        "function<void (const std::$key &, std::$key *)>"])
    # Read, by value, moved, or not the standard library's: nothing to write.
    @test !any(written, [S, "$S const&", "$S const*", "$S&&", "const std::$key &", "function<void (const std::$key &)>",
                         "my::$key*", "std::$own*", "int*"])

    layout = Dict{String,Any}("char_type" => "char", "constructor" => "_ZC4E", "constructor_allocator" => true, "destructor" => "_ZD4Ev",
        "leaves" => Any[Dict{String,Any}("path" => "_M_dataplus._M_p", "c_type" => "char *", "offset" => 0, "size" => 8),
                        Dict{String,Any}("path" => "_M_string_length", "c_type" => "unsigned long", "offset" => 8, "size" => 8)])
    abi = Dict{String,Any}(key => Dict{String,Any}("byte_size" => "0x20", "string_layout" => layout))
    @test isempty(W._string_maker_plans(Any[], abi)) && isempty(W._string_maker_plans(Any[], abi; given = ["$S const&"]))
    plans = W._string_maker_plans(Any[], abi; given = ["int", "$S*"])
    text = W._string_maker_chunk(plans[key], key)
    @test Meta.parseall(text).args[end] isa Expr && !occursin("\$", text)
    @test occursin("\nstd_string(text::AbstractString) =", text) && occursin("\nstd_string(address::Ptr{Cvoid}) =", text)
    # Another allocator's string is made, never remade in place.
    @test !occursin("Ptr{Cvoid}", W._string_maker_chunk(merge(plans[key], (standard = false,)), key))
end

@testset "A va_list parameter is spelled as source can" begin
    OU = RepliBuild.OverrideUnit
    m(ps) = Dict{String,Any}("name" => "logv", "symbol" => "s", "demangled" => "n::L::logv", "decl" => "n::L",
                             "parameters" => ps, "const" => false, "lvalue" => false, "pure" => true)
    line = OU.method_line(0, 0, m(["char const*", "__va_list_tag*"]))
    @test !occursin("__va_list_tag", line) && count("__builtin_va_list*", line) > 1
    @test occursin("auto logv(decltype(replibuild_force::over_id<char const*>()) a0, ", line)
    # Nothing else is respelled.
    @test OU._ids(["int", "n::T*"]) == ["decltype(replibuild_force::over_id<$t>())" for t in ("int", "n::T*")]
end

@testset "...in every line of the forced unit, and nowhere else" begin
    C = RepliBuild.Compiler
    row(; kw...) = merge(Dict{String,Any}("id" => 1, "type" => "n::R", "name" => "plus", "const" => false, "omitted" => 1,
        "symbol" => "_ZN1n1R4plusEP13__va_list_tagi", "parameters" => ["__va_list_tag*"], "full" => ["__va_list_tag*", "int"]),
        Dict{String,Any}(String(k) => v for (k, v) in kw))
    code(line) = first(split(line, "   // "))
    for line in (C._inline_method_line(0, row()), C._inline_method_line(0, row(by_call = true)), C._default_argument_line(row(); probe = true),
                 C._default_argument_line(row(static = true)), C._default_argument_line(row(ctor = true)), C._heap_line(row()))
        @test !occursin("__va_list_tag", code(line)) && occursin("__builtin_va_list*", line)
    end
    # The row itself keeps the demangler's spelling: it names the function.
    @test C._method_spelling("n::R::plus(__va_list_tag*, int)").parameters == ["__va_list_tag*", "int"]
end
