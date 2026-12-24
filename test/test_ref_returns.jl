# =============================================================================
# A return read through an address, and the arguments built for the call
# (2026-12-24)
#
# `const std::string& pick(const std::string& a, const std::string& b)` returns
# one of its arguments. From Julia each is a C++ temporary the wrapper builds
# and ends, and the wrapper read the result after ending them: other text, or
# other elements, with no error. The read is inside the call now
# (`Wrapper._within_call`), for every return read through an address: a
# string, an array, a fixed array, a `char*`, any other container, and a view
# of elements or of characters.
#
# Here the emitted bodies run on stand-ins that write down what happens, in
# order. The library is test_ref_returns_live.jl's.
# =============================================================================

using Test
using RepliBuild

const _RR_W = RepliBuild.Wrapper
const _RR_READER = RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, -1, -1, -1, 0)
const _RR_ARRAY = (key = "vector<int, std::allocator<int> >", jtype = "Vector{Int32}", kind = (id = 3, size = 24))
const _RR_MAP = (key = "map<int, int>", jtype = "Dict{Int32, Int32}", rtype = "Dict{Int32, Int32}", kind = (id = 5, size = 48))
const _RR_VIEW = (key = "std::string_view", size = 16, symbol = "view_read", byref = false)
const _RR_FIXED = (key = "array<int, 3>", jtype = "NTuple{3, Int32}")

# A module holding `text`, whose `RepliBuild` is a stand-in: `LOG` is what ran.
function _rr_module(text::AbstractString)
    m = Module(:RefReturns)
    Core.eval(m, Meta.parseall("""
    const LOG = Symbol[]
    const LIBRARY_PATH = "none"
    const _RB_ARR_3 = nothing
    const _RB_CTR_5 = nothing
    const DATA = collect(codeunits("text\\0"))
    # What the call gives back: an address, null, or an error.
    const HOW = Ref(:address)
    call(T, args...) = (push!(LOG, :call); HOW[] === :throw && error("thrown");
                        HOW[] === :null ? T(C_NULL) : T(pointer(DATA)))
    finish(x) = push!(LOG, :end)
    libc_free(p) = push!(LOG, :free)
    module RepliBuild
        import ..LOG
        module StdStrings
            import ..LOG
            Reader(args...) = nothing
            read_string(p, r) = (push!(LOG, :read); "text")
            read_view(p, lib, sym, f) = (push!(LOG, :read); "text")
            read_view_value(x, n, lib, sym, f) = (push!(LOG, :read); "text")
        end
        module CxxArrays
            import ..LOG
            read(T, s, p) = (push!(LOG, :read); T([1, 2]))
            written!(o, x) = (push!(LOG, :written); x)
        end
        module CxxContainers
            import ..LOG
            read(T, s, p) = (push!(LOG, :read); T(1 => 2))
            read_value(T, s, x) = (push!(LOG, :read); T(1 => 2))
        end
        module CxxViews
            import ..LOG
            read_value(T, s, x) = (push!(LOG, :read); T([1, 2]))
        end
        module CxxFunctions
            import ..LOG
            checked(f, x) = (push!(LOG, :checked); x)
        end
    end
    """))
    ex = Meta.parseall(text)
    @assert !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    Core.eval(m, ex)
    return m
end
_rr_run(m, how) = Base.invokelatest(_rr_run_latest, m, how)
function _rr_run_latest(m, how)
    empty!(m.LOG)
    m.HOW[] = how
    got = try m.f(1) catch e; e end
    return (got, copy(m.LOG))
end

const _RR_CALL = "call(Ptr{Cvoid}, _rb_s1, _rb_f2, _rb_o3)"
const _RR_HEAD = "    # how the call is made\n    _rb_s1 = _rb_f2 = _rb_o3 = x\n    "
_rr_within(raw; held = ["_rb_s1", "_rb_f2", "_rb_o3"], ends = ["finish(_rb_s1)", "finish(_rb_o3)"]) =
    _RR_W._within_call(raw, held, ends; checked = c -> "RepliBuild.CxxFunctions.checked(_rb_f2, $c)",
                       written = c -> "RepliBuild.CxxArrays.written!(_rb_o3, $c)")

@testset "A return read through an address, before the arguments end" begin
    within = _rr_within(_RR_CALL)
    outside = "(try $_RR_CALL finally finish(_rb_s1) end)"
    emitted = [
        "string" => (w -> _RR_W._string_ref_wrapper_pair("f", "x::Any", _RR_HEAD, outside, _RR_READER; within = w), "text"),
        "string, no address" =>
            (w -> _RR_W._string_ref_wrapper_pair("f", "x::Any", _RR_HEAD, outside, _RR_READER; with_ptr = false, within = w), "text"),
        "array" => (w -> _RR_W._array_ref_wrapper_pair("f", "x::Any", _RR_HEAD, outside, _RR_ARRAY; within = w), Int32[1, 2]),
        "container" =>
            (w -> _RR_W._container_ref_wrapper_pair("f", "x::Any", _RR_HEAD, outside, _RR_MAP; within = w), Dict{Int32,Int32}(1 => 2)),
        "container, no address" =>
            (w -> _RR_W._container_ref_wrapper_pair("f", "x::Any", _RR_HEAD, outside, _RR_MAP; with_ptr = false, within = w),
             Dict{Int32,Int32}(1 => 2)),
    ]
    checked = 0
    for (what, (emit, want)) in emitted
        m = _rr_module(emit(within))
        # A kept Julia error is thrown before the read, the read is done
        # before an array is written back, and all of it before the end.
        @test (what, _rr_run(m, :address)) == (what, (want, [:call, :checked, :read, :written, :end, :end]))
        # A call that throws, and a null reference, still end what was built,
        # and neither writes an array back.
        (e, log) = _rr_run(m, :throw)
        @test (what, e isa ErrorException && e.msg == "thrown", log) == (what, true, [:call, :end, :end])
        (e, log) = _rr_run(m, :null)
        @test (what, e isa ErrorException && occursin("null reference", e.msg), log) ==
              (what, true, [:call, :checked, :end, :end])
        checked += 1
    end
    @test checked == length(emitted) == 5

    # Read from the bytes the call returned, which may point into an argument.
    @testset "a view, and a container returned by its bytes" begin
        by_value = [
            "elements" => (w -> _RR_W._elem_view_return_pair("f", "x::Any", _RR_HEAD, outside, _RR_ARRAY, "Span"; within = w), Int32[1, 2]),
            "characters" =>
                (w -> _RR_W._text_view_return_pair("f", "x::Any", _RR_HEAD, outside, ["x"], _RR_VIEW, "View"; within = w), "text"),
            "characters by const&" =>
                (w -> _RR_W._text_view_return_pair("f", "x::Any", _RR_HEAD, outside, ["x"], merge(_RR_VIEW, (byref = true,)),
                                                   "Ptr{View}"; within = w), "text"),
            "container" =>
                (w -> "function f(x::Any)\n" * _RR_HEAD *
                      _RR_W._value_return(outside, c -> "RepliBuild.CxxContainers.read_value(Dict{Int32, Int32}, _RB_CTR_5, $c)", w) *
                      "\nend\n", Dict{Int32,Int32}(1 => 2)),
        ]
        for (what, (emit, want)) in by_value
            m = _rr_module(emit(within))
            @test (what, _rr_run(m, :address)) == (what, (want, [:call, :checked, :read, :written, :end, :end]))
            (e, log) = _rr_run(m, :throw)
            @test (what, e isa ErrorException && e.msg == "thrown", log) == (what, true, [:call, :end, :end])
        end
        @test length(by_value) == 4
    end

    @testset "a fixed array" begin
        text = _RR_W._fixed_return_wrapper_pair("f", "x::Any", _RR_HEAD, outside, _RR_FIXED, true, "Ptr{Cvoid}"; within)
        m = _rr_module(replace(text, "Base.unsafe_load(Ptr{NTuple{3, Int32}}(ptr))" => "(push!(LOG, :read); (1, 2, 3))"))
        @test _rr_run(m, :address) == ((1, 2, 3), [:call, :checked, :read, :written, :end, :end])
    end

    @testset "a char*, given back or not" begin
        raw = replace(_RR_CALL, "Ptr{Cvoid}" => "Cstring")
        for (free, freed) in (("", Symbol[]), ("free", [:free]))
            text = _RR_W._cstring_wrapper_pair("f", "x::Any", "    ptr = unused", "    return $raw", free;
                                               head = _RR_HEAD, within = _rr_within(raw))
            @test !occursin("unused", text)
            m = _rr_module(text)
            @test _rr_run(m, :address) == ("text", [:call; :checked; freed; :written; :end; :end])
            # NULL is a value: the rest of the call runs as for any other.
            @test _rr_run(m, :null) == (nothing, [:call, :checked, :written, :end, :end])
        end
        named = _RR_W._cstring_wrapper_pair("f", "x::Any", "", "", "lib_free"; head = _RR_HEAD, within = _rr_within(raw))
        @test occursin("_rb_text = Base.unsafe_string(ptr)\n            ccall((:lib_free, LIBRARY_PATH), Cvoid, (Cstring,), ptr)", named)
        @test findfirst("lib_free", named)[1] < findfirst("finally", named)[1]
    end

    @testset "held and not ended: a view of the caller's string" begin
        w = _RR_W._within_call("g(_rb_t1)", ["_rb_t1"], String[])
        @test w(c -> "begin; $c; end") == "(GC.@preserve _rb_t1 begin; g(_rb_t1); end)"
    end

    @testset "a call that builds nothing keeps its text" begin
        @test _RR_W._within_call("g(x)", String[], String[]) === nothing
        r = "RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, -1, -1, -1, 0)"
        text = _RR_W._string_ref_wrapper_pair("f", "x::Any", "    ", "g(x)", _RR_READER)
        @test occursin("""
        function f(x::Any)::String
            ptr = Base.convert(Ptr{Cvoid}, g(x))
            ptr == C_NULL && Base.error("f: the library returned a null reference where a std::string was expected.")
            return RepliBuild.StdStrings.read_string(ptr, $r)
        end
        """, text)
        @test occursin("as long as the library keeps the object.\n\"\"\"", text)
        text = _RR_W._array_ref_wrapper_pair("f", "x::Any", "    ", "g(x)", _RR_ARRAY)
        @test occursin("""
        function f(x::Any)::Vector{Int32}
            ptr = Base.convert(Ptr{Cvoid}, g(x))
            ptr == C_NULL && Base.error("f: the library returned a null reference where a C++ array was expected.")
            return RepliBuild.CxxArrays.read(Vector{Int32}, _RB_ARR_3, ptr)
        end
        """, text)
        text = _RR_W._fixed_return_wrapper_pair("f", "x::Any", "    ", "g(x)", _RR_FIXED, true, "Ptr{Cvoid}")
        @test occursin("""
        function f(x::Any)::NTuple{3, Int32}
            ptr = Base.convert(Ptr{Cvoid}, g(x))
            ptr == C_NULL && Base.error("f: the library returned a null reference where a C++ array was expected.")
            return Base.unsafe_load(Ptr{NTuple{3, Int32}}(ptr))
        end
        """, text)
        text = _RR_W._cstring_wrapper_pair("f", "x::Any", "    ptr = g(x)", "    return g(x)", "")
        @test occursin("    ptr = g(x)\n    ptr == C_NULL && return nothing\n    s = unsafe_string(ptr)\n    return s\nend\n", text)
        @test !occursin("ends with the call", text)
        text = _RR_W._container_ref_wrapper_pair("f", "x::Any", "    ", "g(x)", _RR_MAP)
        @test occursin("""
        function f(x::Any)::Dict{Int32, Int32}
            ptr = Base.convert(Ptr{Cvoid}, g(x))
            ptr == C_NULL && Base.error("f: the library returned a null reference where a C++ container was expected.")
            return RepliBuild.CxxContainers.read(Dict{Int32, Int32}, _RB_CTR_5, ptr)
        end
        """, text)
        @test occursin("reads its elements where they are.\n\"\"\"", text)
        text = _RR_W._elem_view_return_pair("f", "x::Any", "    ", "g(x)", _RR_ARRAY, "Span")
        @test occursin("\n    return RepliBuild.CxxViews.read_value(Vector{Int32}, _RB_ARR_3, g(x))\nend\n", text)
        @test occursin("as long as the library keeps them.\n\"\"\"", text)
        text = _RR_W._text_view_return_pair("f", "x::Any", "    ", "g(x)", ["x"], _RR_VIEW, "View")
        @test occursin("\n    return GC.@preserve x RepliBuild.StdStrings.read_view_value(g(x), 16, LIBRARY_PATH, \"view_read\", \"f\")\nend\n", text)
        @test occursin("keeps the characters.\n\"\"\"", text)
    end
end
