# test/test_streams.jl — a Julia IO where C++ takes a std::ostream& or a
# std::istream& (2026-12-23). Toolchain-free: metadata and IR shaped like what
# clang 23 writes.
#
#   * A parameter that MAY be a standard stream is nominated by its name
#     (`OwnershipUnit.stream_keys`) and filed under the spelling its function's
#     demangled name gives it, since the DWARF gives a library's own
#     `lk::basic_ostream<char>` the standard one's bare name. The build puts
#     the type to its compiler (a `stream` row, `STREAM_PREAMBLE`,
#     `strm_facts`), and only `std::ostream` and `std::istream` themselves are
#     in the metadata's `ownership.streams`.
#   * GeneratorCpp spells such a position as what it took, an `IO`, or a stream
#     that lasts (`StreamsCpp.jl`), and an input one also as text and bytes
#     where no sibling overload takes those. No call that reached a function
#     before reaches another: "Julia's dispatch, before and after".
#   * `CxxStreams` makes the stream, writes back only after a call that
#     returned, and ends it once.
#
# The live calls are devtests' test_streams_live.jl.

using Test
using Libdl
using InteractiveUtils: code_llvm
using RepliBuild

const _ST_OU = RepliBuild.OwnershipUnit
const _ST_W = RepliBuild.Wrapper
const _ST_CS = RepliBuild.CxxStreams
const _ST_JM = RepliBuild.JITManager

const _ST_OS = "basic_ostream<char, std::char_traits<char> >"
const _ST_IS = "basic_istream<char, std::char_traits<char> >"
const _ST_WOS = "basic_ostream<wchar_t, std::char_traits<wchar_t> >"
const _ST_OFS = "basic_ofstream<char, std::char_traits<char> >"

# A function row as the build writes one: (name, C type, Julia type) per parameter.
_st_fn(name, mangled, demangled, params; ret = ("int", "Cint"), class = "", method = false, noexc = false, op = method) =
    Dict{String,Any}("name" => name, "mangled" => mangled, "demangled" => demangled, "class" => class,
                     "is_method" => method, "is_vararg" => false, "is_noexcept" => noexc, "exported" => true,
                     "has_object_pointer" => op, "parameters_source" => "dwarf", "return_type_source" => "dwarf",
                     "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "position" => i - 1)
                                         for (i, (n, c, j)) in enumerate(params)],
                     "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
_st_os(n = "os") = (n, "$_ST_OS&", "Ref{$_ST_OS}")
_st_is(n = "is") = (n, "$_ST_IS&", "Ref{$_ST_IS}")
const _ST_NONE = Dict{String,Any}()

@testset "which parameters may be a standard stream" begin
    keys_of(f; structs = _ST_NONE, abi = _ST_NONE) = _ST_OU.stream_keys(f, structs, abi)
    one(c, d; kw...) = keys_of(_st_fn("f", "_Z1f", "f($d)", [("a", c, "Any")]); kw...)
    @test one("$_ST_OS&", "std::ostream&") == [(1, "std::ostream", true)]
    @test one("$_ST_IS&", "std::istream&") == [(1, "std::istream", true)]
    # Written out by the demangler, or in a versioned namespace: the same type.
    @test one("$_ST_OS&", "std::$_ST_OS&") == [(1, "std::ostream", true)]
    @test one("$_ST_OS&", "std::__1::basic_ostream<char, std::__1::char_traits<char>>&") == [(1, "std::ostream", true)]
    # Two types of one DWARF name, told apart by the function's own spelling.
    @test one("$_ST_OS&", "lk::$_ST_OS&") == [(1, "lk::$_ST_OS", true)]
    @test one("$_ST_WOS&", "std::$_ST_WOS&") == [(1, "std::$_ST_WOS", true)]
    # Another stream class is named, and never asked about.
    @test one("$_ST_OFS&", "std::$_ST_OFS&") == [(1, "std::$_ST_OFS", false)]
    @test one("basic_iostream<char, std::char_traits<char> >&", "std::iostream&") == [(1, "std::iostream", false)]
    # Not a reference the function writes or reads through, or no stream.
    for c in ("const $_ST_OS&", "$_ST_OS const&", "$_ST_OS&&", "$_ST_OS*", _ST_OS, "$_ST_OS*&", "ostream&", "z_stream_s&",
              "vector<$_ST_OS*, std::allocator<$_ST_OS*> >&", "int&", "document_stream&", "ostream_wrapper&")
        @test isempty(one(c, "x&"))
    end
    # Positions are the metadata's: the object and a VTT are not in the name.
    f = _st_fn("X", "_ZN1XC2ERSoiRSi", "X::X(std::ostream&, int, std::istream&)",
               [("this", "X*", "Ptr{X}"), ("vtt", "void**", "Ptr{Ptr{Cvoid}}"), _st_os(), ("n", "int", "Cint"), _st_is()];
               class = "X", method = true)
    f["parameters"][2]["artificial"] = true
    @test keys_of(f) == [(3, "std::ostream", true), (5, "std::istream", true)]
    # A function template's instance prints its return type first.
    @test keys_of(_st_fn("g", "_Z1gIiE", "std::ostream& g<int>(std::ostream&, int const&)",
                         [_st_os(), ("x", "const int&", "Ref{Cint}")])) == [(1, "std::ostream", true)]
    # C linkage: no list in the name. In `std`, or where the build read a definition.
    c = _st_fn("c_print", "c_print", "c_print", [_st_os()])
    @test keys_of(c) == [(1, "std::ostream", true)]
    own = Dict{String,Any}(_ST_OS => Dict{String,Any}("kind" => "class", "byte_size" => "0x4", "scope" => "lk", "members" => Any[]))
    @test keys_of(c; structs = own) == [(1, "lk::$_ST_OS", true)]
end

const _ST_FNS = Any[
    _st_fn("print", "_Z5printRSoi", "print(std::ostream&, int)", [_st_os(), ("x", "int", "Cint")]),
    _st_fn("put", "_ZN2lk3putERNS_13basic_ostreamIcSt11char_traitsIcEEE", "lk::put(lk::$_ST_OS&)", [_st_os()]),
    _st_fn("wide", "_Z4wideRSt13basic_ostreamIwSt11char_traitsIwEE", "wide(std::$_ST_WOS&)", [("os", "$_ST_WOS&", "Any")]),
    _st_fn("file", "_Z4fileRSt14basic_ofstreamIcSt11char_traitsIcEE", "file(std::$_ST_OFS&)", [("os", "$_ST_OFS&", "Any")])]

@testset "the plan and the unit" begin
    plan = _ST_OU.plan(_ST_FNS, _ST_NONE, _ST_NONE)
    cands = plan["candidates"]
    # Both standard streams, since a module makes lasting ones of both.
    @test [c["expr"] for c in cands] == ["lk::$_ST_OS", "std::$_ST_WOS", "std::istream", "std::ostream"]
    @test all(c -> _ST_OU.row_kind(c) === :stream && _ST_OU.row_helpers(c) == _ST_OU.STREAM_HELPERS, cands)
    @test [c["id"] for c in cands] == 0:3
    # What the block's own header declares needs no other.
    @test all(c -> isempty(c["headers"]), cands[2:4])
    # The one never asked about, with why.
    @test [(s["key"], s["reason"]) for s in plan["skipped"]] == [("stream std::$_ST_OFS", _ST_OU.NOT_ASKED_STREAM)]
    # A stream that is not the standard one alone brings no maker's row.
    @test [c["expr"] for c in _ST_OU.plan(_ST_FNS[3:3], _ST_NONE, _ST_NONE)["candidates"]] == ["std::$_ST_WOS"]
    # A library with no such parameter plans nothing.
    none = _ST_OU.plan(Any[_st_fn("g", "_Z1gi", "g(int)", [("x", "int", "Cint")])], _ST_NONE, _ST_NONE)
    @test isempty(none["candidates"]) && isempty(none["skipped"])

    text = _ST_OU.unit_text(String[], cands)
    @test occursin("\nRB_OWN_STREAM_ROW(3, std::ostream)   // ", text)
    ids = _ST_OU.row_of_line(text)
    @test sort!(collect(values(ids))) == 0:3
    @test all(startswith(split(text, '\n')[line], "RB_OWN_STREAM_ROW($id, ") for (line, id) in ids)
    @test [m.captures[1] for m in eachmatch(r"#include <([^>]+)>", _ST_OU.STREAM_PREAMBLE)] == ["cstddef", "sstream"]
    # The number the unit states is the one the runtime serves.
    @test occursin("strm_facts<n, $(_ST_OU.STREAM_VERSION), ", _ST_OU.STREAM_PREAMBLE)
    @test _ST_OU.STREAM_VERSION == _ST_CS.CONVENTION && _ST_CS.CONVENTION in _ST_CS.SERVED
    # A unit with no stream row is the text it was.
    plain = Dict{String,Any}("id" => 0, "key" => "Box", "expr" => "Box", "from" => "its own name", "headers" => String[])
    without = _ST_OU.unit_text(String[], Any[plain])
    @test !occursin("sstream", without) && !occursin("strm", without) && occursin("RB_OWN_ROW(0, Box)", without)
end

@testset "the compiler's answer decides" begin
    mktempdir() do dir
        ir = joinpath(dir, "own.ll")
        open(ir, "w") do io
            for (id, version, flags) in ((0, 1, 0), (1, 1, 0), (2, 1, 2), (3, 1, 1), (4, 2, 1), (5, 1, 1))
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force10strm_factsILy$(id)ELy$(version)ELy$(flags)EEEvv() #0 comdat {")
                id == 5 && continue                    # states its facts and has no functions
                for k in _ST_OU.STREAM_HELPERS
                    println(io, "define dso_local ptr @$(_ST_OU.helper(k, id))(ptr noundef %0) #1 {")
                end
            end
        end
        @test _ST_OU.strm_facts(ir)[2] == (version = 1, flags = 2)
        @test isempty(_ST_OU.strm_facts(joinpath(dir, "absent.ll")))
        row(id, name) = Dict{String,Any}("id" => id, "key" => "stream $name", "stream" => true, "expr" => name, "from" => "f$id",
                                         "headers" => String[], "c_type" => name, "ret" => false, "bytes" => nothing)
        plan = Dict{String,Any}("rows" => Any[row(0, "lk::$_ST_OS"), row(1, "std::$_ST_WOS"), row(2, "std::istream"),
                                              row(3, "std::ostream"), row(4, "other::version"), row(5, "no::functions")],
                                "skipped" => Any[Dict{String,Any}("key" => "stream std::$_ST_OFS", "reason" => _ST_OU.NOT_ASKED_STREAM),
                                                 Dict{String,Any}("key" => "Box", "reason" => "no line")])
        _ST_OU.checked!(plan, ir)
        @test [r["expr"] for r in plan["rows"]] == ["std::istream", "std::ostream"]
        _ST_OU.exported!(plan, Set(_ST_OU.helper(k, i) for k in _ST_OU.STREAM_HELPERS, i in 2:3))
        md = _ST_OU.metadata(plan, _ST_NONE, _ST_NONE)
        @test sort!(collect(keys(md["streams"]))) == ["std::istream", "std::ostream"]
        @test md["streams"]["std::ostream"] == Dict{String,Any}(
            "version" => 1, "input" => false, "id" => 3, "from" => "f3", "new_symbol" => "replibuild_own_strmnew_3",
            "base_symbol" => "replibuild_own_strmbase_3", "data_symbol" => "replibuild_own_strmdata_3",
            "clear_symbol" => "replibuild_own_strmclear_3", "end_symbol" => "replibuild_own_strmend_3")
        @test md["streams"]["std::istream"]["input"] == true
        # What is no stream is said apart from the types nothing could name.
        why = Dict(s["key"] => s["reason"] for s in md["not_streams"])
        @test why["lk::$_ST_OS"] == why["std::$_ST_WOS"] == _ST_OU.NOT_A_STREAM
        @test why["std::$_ST_OFS"] == _ST_OU.NOT_ASKED_STREAM
        @test occursin("states nothing", why["other::version"]) && occursin("does not define", why["no::functions"])
        @test [s["key"] for s in md["skipped"]] == ["Box"]
        @test isempty(md["types"])
        # One the library does not export is no stream a wrapper can make.
        gone = Dict{String,Any}("rows" => Any[merge(row(3, "std::ostream"), Dict{String,Any}("input" => false))], "skipped" => Any[])
        _ST_OU.exported!(gone, Set(["replibuild_own_strmnew_3"]))
        @test isempty(gone["rows"]) && occursin("does not export", gone["skipped"][1]["reason"])
        # With no stream, the metadata has no such table.
        md = _ST_OU.metadata(Dict{String,Any}("rows" => Any[], "skipped" => Any[]), _ST_NONE, _ST_NONE)
        @test !haskey(md, "streams") && !haskey(md, "not_streams")
    end
end

# ── The runtime, over streams that are not C++ ───────────────────────────────

module _FakeStreams
const BYTES = Dict{UInt,Vector{UInt8}}()       # object => what it holds
const LOG = Symbol[]
const NEXT = Ref{UInt}(0)
const FAIL = Ref(false)
function make(p::Ptr{UInt8}, n::Csize_t)::Ptr{Cvoid}
    push!(LOG, :make)
    FAIL[] && return C_NULL
    id = (NEXT[] += 0x100)
    BYTES[id] = n == 0 ? UInt8[] : copy(unsafe_wrap(Vector{UInt8}, p, Int(n)))
    return Ptr{Cvoid}(id)
end
base(p::Ptr{Cvoid})::Ptr{Cvoid} = p + 16
function data(s::Ptr{Cvoid}, p::Ptr{Ptr{UInt8}}, n::Ptr{Csize_t})::Cint
    v = BYTES[UInt(s)]
    unsafe_store!(p, pointer(v)); unsafe_store!(n, length(v))
    return 0
end
clear(s::Ptr{Cvoid})::Cint = (BYTES[UInt(s)] = UInt8[]; 0)
finish(s::Ptr{Cvoid})::Cvoid = (haskey(BYTES, UInt(s)) || push!(LOG, :twice); delete!(BYTES, UInt(s)); push!(LOG, :end); nothing)
end

function _st_kind(input)
    k = _ST_CS.Kind(input ? "std::istream" : "std::ostream", input, 1, "a", "b", "c", "d", "e", "libnone")
    k.maker = @cfunction(_FakeStreams.make, Ptr{Cvoid}, (Ptr{UInt8}, Csize_t))
    k.base = @cfunction(_FakeStreams.base, Ptr{Cvoid}, (Ptr{Cvoid},))
    k.data = @cfunction(_FakeStreams.data, Cint, (Ptr{Cvoid}, Ptr{Ptr{UInt8}}, Ptr{Csize_t}))
    k.clearer = @cfunction(_FakeStreams.clear, Cint, (Ptr{Cvoid},))
    k.ender = @cfunction(_FakeStreams.finish, Cvoid, (Ptr{Cvoid},))
    k.process = RepliBuild.CxxObjects._PROCESS[]
    return k
end

struct _StPlaceholder end

@testset "the runtime" begin
    F = _FakeStreams
    P = Ptr{_StPlaceholder}
    (out, inp) = (_st_kind(false), _st_kind(true))
    held(a) = F.BYTES[UInt(a.temp.ptr)]
    raised(f) = try f(); nothing catch e; e end

    @testset "an output argument" begin
        io = IOBuffer()
        a = _ST_CS.stream_arg(out, P, io)
        # The call is given the stream part's address, not the object's.
        @test a.ptr == a.temp.ptr + 16
        append!(held(a), b"text\0more")
        @test position(io) == 0
        @test _ST_CS.written!(a, 42) == 42
        @test take!(io) == b"text\0more"
        # The address it returns, when it is this stream's, is the caller's IO.
        @test _ST_CS.returned(P(a.ptr), a) === io
        @test _ST_CS.returned(P(a.ptr + 8), a) === P(a.ptr + 8)
        @test _ST_CS.returned(7, a) == 7
        n = count(==(:end), F.LOG)
        _ST_CS.settle!(a); _ST_CS.settle!(a)
        @test count(==(:end), F.LOG) == n + 1 && !(:twice in F.LOG)
    end
    @testset "an input argument" begin
        for (x, want) in ((IOBuffer("abc"), b"abc"), ("a\0b", b"a\0b"), (SubString("xyz", 2), b"yz"), (UInt8[1, 0, 255], UInt8[1, 0, 255]),
                          (codeunits("é"), codeunits("é")), (view(UInt8[1, 2, 3], 2:3), UInt8[2, 3]), (0x01:0x03, UInt8[1, 2, 3]),
                          ("", UInt8[]), (IOBuffer(), UInt8[]))
            a = _ST_CS.stream_arg(inp, P, x)
            @test held(a) == want
            @test _ST_CS.written!(a, nothing) === nothing        # nothing is written back
            @test _ST_CS.returned(P(a.ptr), a) === x
            _ST_CS.settle!(a)
        end
        io = IOBuffer("skipped,rest"); readuntil(io, ',')
        a = _ST_CS.stream_arg(inp, P, io)
        @test held(a) == b"rest" && eof(io)
        _ST_CS.settle!(a)
    end
    @testset "what the position took before" begin
        for x in (P(64), Ptr{Cvoid}(64))
            a = _ST_CS.stream_arg(out, P, x)
            @test a.ptr == Ptr{Cvoid}(64) && a.temp === nothing
            @test _ST_CS.written!(a, 1) == 1 && _ST_CS.returned(P(64), a) === P(64)
            @test _ST_CS.settle!(a) === nothing
        end
        @test raised(() -> _ST_CS.stream_arg(out, P, "text")) isa MethodError
        @test raised(() -> _ST_CS.stream_arg(out, P, 5)) isa MethodError
    end
    @testset "a stream that lasts" begin
        s = _ST_CS.output(out)
        a = _ST_CS.stream_arg(out, P, s)
        @test a.temp === nothing && a.ptr == _ST_CS.address(s)
        append!(F.BYTES[UInt(s.ptr)], b"kept")
        @test _ST_CS.written!(a, 0) == 0
        _ST_CS.settle!(a)
        @test RepliBuild.isalive(s) && String(take!(s)) == "kept" && isempty(take!(s))
        @test _ST_JM.pointer_arg(Ptr{_StPlaceholder}, s).ptr == _ST_CS.address(s)
        i = _ST_CS.input(inp, "text")
        e = raised(() -> _ST_CS.stream_arg(out, P, i))
        @test e isa ArgumentError && occursin("std_ostringstream()", e.msg)
        e = raised(() -> _ST_CS.stream_arg(inp, P, s))
        @test e isa ArgumentError && occursin("std_istringstream(text)", e.msg)
        n = count(==(:end), F.LOG)
        for x in (s, i)
            RepliBuild.release!(x); RepliBuild.release!(x); finalize(x)
            @test !RepliBuild.isalive(x) && occursin("released", sprint(show, x))
            @test raised(() -> _ST_CS.stream_arg(x === s ? out : inp, P, x)) isa ArgumentError
        end
        @test raised(() -> take!(s)) isa ArgumentError
        @test count(==(:end), F.LOG) == n + 2 && !(:twice in F.LOG)
    end
    @testset "a constructor keeps the stream" begin
        n = length(F.LOG)
        maker = "Mod.std_ostringstream()"
        for x in (IOBuffer(), IOContext(IOBuffer()), stdout)
            e = raised(() -> _ST_CS.kept_output(x, "K_K", maker))
            @test e isa ArgumentError && startswith(e.msg, "K_K is a constructor") && occursin("`s = $maker`, keep `s`", e.msg)
        end
        for x in (IOBuffer("a"), "a", SubString("abc", 2), UInt8[1], codeunits("a"))
            e = raised(() -> _ST_CS.kept_input(x, "R_R", "Mod.std_istringstream(…)"))
            @test e isa ArgumentError && occursin("Mod.std_istringstream(…)", e.msg) && occursin("std::istream", e.msg)
        end
        # Nothing was made, and what lasts passes as itself.
        @test length(F.LOG) == n
        s = _ST_CS.output(out)
        for x in (s, P(64), Ptr{Cvoid}(64), Ref(1))
            @test _ST_CS.kept_output(x, "K_K", maker) === x && _ST_CS.kept_input(x, "R_R", maker) === x
        end
        RepliBuild.release!(s)
        # What passes gets no GC frame from the check.
        for T in (P, _ST_CS.OutStream)
            ir = sprint(io -> code_llvm(io, x -> _ST_CS.kept_output(x, "K_K", "m"), (T,)))
            @test !occursin("gcframe", ir)
        end
    end
    @testset "nothing to call with" begin
        F.FAIL[] = true
        e = raised(() -> _ST_CS.stream_arg(out, P, IOBuffer()))
        F.FAIL[] = false
        @test e isa ErrorException && occursin("was not called", e.msg)
        # A convention this runtime does not serve is refused before the library is opened.
        k = _ST_CS.Kind("std::ostream", false, 99, "a", "b", "c", "d", "e", "libnone")
        e = raised(() -> _ST_CS.output(k))
        @test e isa ErrorException && occursin("follow convention 99", e.msg)
    end
    @test isempty(F.BYTES)
end

# ── The C++ generator ────────────────────────────────────────────────────────

const _ST_STR = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _ST_SV = "basic_string_view<char, std::char_traits<char> >"
const _ST_VEC = "vector<unsigned char, std::allocator<unsigned char> >"
const _ST_LIST = "initializer_list<unsigned char>"
const _ST_CSTR = ("s", "const char*", "Ptr{UInt8}")

# Overload sets: (name, [(tag, demangled parameters, parameters)...]).
const _ST_SETS = [
    ("parse", [("p_view", "std::$_ST_SV", [("s", _ST_SV, _ST_SV)]), ("p_in", "std::istream&", [_st_is()])]),
    ("load", [("l_char", "char const*", [_ST_CSTR]), ("l_in", "std::istream&", [_st_is()])]),
    ("blob", [("b_bytes", "unsigned char const*", [("s", "const unsigned char*", "Ptr{UInt8}")]), ("b_in", "std::istream&", [_st_is()])]),
    ("raw", [("r_void", "void*", [("p", "void*", "Ptr{Cvoid}")]), ("r_in", "std::istream&", [_st_is()])]),
    ("text", [("t_str", "std::string const&", [("s", "const $_ST_STR&", "Ref{$_ST_STR}")]), ("t_in", "std::istream&", [_st_is()])]),
    ("fill", [("f_str", "std::string&", [("s", "$_ST_STR&", "Ref{$_ST_STR}")]), ("f_in", "std::istream&", [_st_is()])]),
    ("bytes", [("v_vec", "std::vector<unsigned char> const&", [("v", "const $_ST_VEC&", "Ref{$_ST_VEC}")]), ("v_in", "std::istream&", [_st_is()])]),
    # A list of initial values takes any vector: bytes stay its own.
    ("feed", [("i_list", "std::$_ST_LIST const&", [("l", "const $_ST_LIST&", "Ref{$_ST_LIST}")]), ("i_in", "std::istream&", [_st_is()])]),
    ("three", [("h_char", "char const*", [_ST_CSTR]), ("h_int", "int", [("n", "int", "Cint")]), ("h_in", "std::istream&", [_st_is()])]),
    # No sibling takes text or bytes: the stream does.
    ("num", [("n_int", "int", [("n", "int", "Cint")]), ("n_in", "std::istream&", [_st_is()])]),
    ("thing", [("g_ptr", "Foo*", [("p", "Foo*", "Ptr{Foo}")]), ("g_in", "std::istream&", [_st_is()])]),
    ("both", [("o_in", "std::istream&", [_st_is()]), ("o_out", "std::ostream&", [_st_os()])]),
    ("out", [("w_char", "char const*", [_ST_CSTR]), ("w_out", "std::ostream&", [_st_os()])]),
    ("pair", [("a_int", "std::istream&, int", [_st_is(), ("n", "int", "Cint")]),
              ("a_dbl", "std::istream&, double", [_st_is(), ("x", "double", "Cdouble")])]),
]
const _ST_TEXT = Dict("num" => true, "thing" => true, "both" => true, "pair" => true)

# A member beside a static of its name: the object is where the stream is.
const _ST_MEMBER = Any[
    _st_fn("get", "m_member", "Foo::get()", [("this", "Foo*", "Ptr{Foo}")]; class = "Foo", method = true),
    _st_fn("get", "m_static", "Foo::get(std::istream&)", [_st_is()]; class = "Foo", method = true, op = false)]

_st_streams(; version = 1) = Dict{String,Any}(name => Dict{String,Any}(
        "version" => version, "input" => name == "std::istream", "id" => id, "from" => "f",
        ("$(k)_symbol" => "replibuild_own_strm$(k)_$id" for k in ("new", "base", "data", "clear", "end"))...)
    for (id, name) in ((8, "std::istream"), (9, "std::ostream")))

const _ST_DIR = mktempdir()
write(joinpath(_ST_DIR, "replibuild.toml"), """
[project]
name = "streams"
root = "$(escape_string(_ST_DIR))"
[wrap]
language = "cpp"
[types]
strictness = "warn"
allow_unknown_structs = true
[cache]
enabled = false
""")
function _st_generate(functions; own = Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[]))
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(_ST_DIR, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    leaf(path, ct, off) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => 8)
    layout = Dict{String,Any}("char_type" => "char", "destructor" => "_ZNSsD4Ev", "constructor" => "_ZNSsC4EPKcmRKSaIcE",
        "constructor_allocator" => true, "leaves" => Any[leaf("_M_dataplus._M_p", "char*", 0), leaf("_M_string_length", "size_t", 8)])
    member(n, c, j, o, s) = Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "offset" => o, "size" => s)
    meta = Dict{String,Any}(
        "functions" => deepcopy(functions), "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "Foo" => Dict{String,Any}("name" => "Foo", "kind" => "class", "byte_size" => "0x8", "members" => Any[
                member("v", "int", "Cint", "0x0", 4)]),
            _ST_SV => Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => "std", "scopes" => Any["std"],
                "toolchain" => true, "members" => Any[member("_M_len", "size_t", "Csize_t", "0x0", 8),
                                                      member("_M_str", "const char*", "Ptr{UInt8}", "0x8", 8)]),
            _ST_LIST => Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => "std", "scopes" => Any["std"],
                "toolchain" => true, "members" => Any[member("_M_array", "const unsigned char*", "Ptr{UInt8}", "0x0", 8),
                                                      member("_M_len", "size_t", "Csize_t", "0x8", 8)])),
        "record_abi" => Dict{String,Any}(
            _ST_STR => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "scope" => "std", "string_layout" => layout),
            _ST_SV => Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "scope" => "std")),
        "ownership" => merge(Dict{String,Any}("views" => Dict{String,Any}(_ST_SV => Dict{String,Any}(
            "size" => 16, "align" => 8, "symbol" => "replibuild_own_view_7")),
            "lists" => Dict{String,Any}(_ST_LIST => Dict{String,Any}(
                "version" => 1, "size" => 16, "align" => 8, "symbol" => "replibuild_own_listmake_6", "from" => "x",
                "elem" => Dict{String,Any}("size" => 1, "align" => 1, "kind" => 3, "type" => "unsigned char", "plain" => true,
                                           "copy" => true, "ends" => false, "text" => false, "list" => false)))), own))
    res = _ST_W.generate_introspective_module_cpp(cfg, libref, meta, "Streams", _ST_W.create_type_registry(cfg), true)
    return res isa Tuple ? String(first(res)) : String(res)
end
_st_own(streams) = Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[], "streams" => streams)
# mangled => (the Julia name, the argument list) of its first definition.
function _st_methods(code)
    out = Dict{String,Tuple{String,String}}()
    for m in eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\nfunction (\w+)\(([^\n]*?)\)(?:::[^\n]*)?\n", code)
        get!(out, String(m.captures[1]), (String(m.captures[2]), String(m.captures[3])))
    end
    return out
end
const _ST_ALL = vcat(Any[_st_fn(name, tag, "$name($d)", ps) for (name, members) in _ST_SETS for (tag, d, ps) in members], _ST_MEMBER)

@testset "Julia's dispatch, before and after" begin
    old = _st_methods(_st_generate(_ST_ALL))
    new = _st_methods(_st_generate(_ST_ALL; own = _st_own(_st_streams())))
    tags = [String(f["mangled"]) for f in _ST_ALL]
    @test sort(collect(keys(old))) == sort(tags) == sort(collect(keys(new)))
    IPH = "Ref{basic_istream_char_std_char_traits_char}"
    OPH = "Ref{basic_ostream_char_std_char_traits_char}"
    for (name, members) in _ST_SETS, (tag, _, ps) in members
        text = get(_ST_TEXT, name, false)
        if occursin("istream", ps[1][2])
            # What the position took is still there, and no signature was `::Any`.
            @test startswith(old[tag][2], "is::$IPH")
            @test startswith(new[tag][2], "is::Union{Base.IO, RepliBuild.CxxStreams.InStream, " *
                                          (text ? "AbstractString, AbstractVector{UInt8}, " : "") * "$IPH}")
        elseif occursin("ostream", ps[1][2])
            @test old[tag][2] == "os::$OPH"
            @test new[tag][2] == "os::Union{Base.IO, RepliBuild.CxxStreams.OutStream, $OPH}"
        else
            # No sibling's signature moves.
            @test new[tag] == old[tag]
        end
    end
    # Where a member's object may be, a stream takes no bytes.
    @test new["m_member"] == old["m_member"]
    @test !occursin("AbstractVector", new["m_static"][2]) && occursin("Base.IO", new["m_static"][2])

    # The signatures in a module, each body converting its arguments as the
    # wrapper's does at a pointer (`pointer_arg`), so that a call an untyped
    # position takes and then refuses is not counted as one that worked.
    function sandbox(methods)
        mod = Module()
        Core.eval(mod, :(Base.Experimental.@compiler_options compile=min optimize=0 infer=false))
        Core.eval(mod, :(const RepliBuild = $(RepliBuild)))
        for s in (:Foo, :basic_istream_char_std_char_traits_char, :basic_ostream_char_std_char_traits_char,
                  :basic_string_char_std_char_traits_char_std_allocator_char, :vector_unsigned_char_std_allocator_unsigned_char)
            Core.eval(mod, :(struct $s end))
        end
        Core.eval(mod, :(struct basic_string_view_char_std_char_traits_char; n::Csize_t; p::Ptr{UInt8}; end))
        Core.eval(mod, :(struct initializer_list_unsigned_char; p::Ptr{UInt8}; n::Csize_t; end))
        for tag in tags
            (name, sig) = methods[tag]
            jm = "RepliBuild.JITManager"
            takes = tag in ("l_char", "h_char", "w_char") ? "$jm.pointer_arg(Cstring, s)" :
                    tag == "b_bytes" ? "$jm.pointer_arg(Ptr{UInt8}, s)" : tag == "r_void" ? "$jm.pointer_arg(Ptr{Cvoid}, p)" :
                    tag == "g_ptr" ? "$jm.pointer_arg(Ptr{Foo}, p)" : tag == "m_member" ? "$jm.pointer_arg(Ptr{Foo}, this)" : "nothing"
            Core.eval(mod, Meta.parse("$name($sig) = ($takes; :$tag)"))
        end
        return mod
    end
    values_of(mod) = (g = n -> getfield(mod, n); Any[
        "abc", SubString("xabcx", 2, 4), :abc, UInt8[1, 2], codeunits("ab"), view(UInt8[1, 2, 3], 1:2), Int8[1], [1.5],
        Ptr{UInt8}(8), Ptr{Cvoid}(8), reinterpret(Cstring, Ptr{UInt8}(8)), C_NULL, 3, Int32(3), 2.5, nothing, (1, 2),
        Ptr{Base.invokelatest(g, :Foo)}(8), Base.invokelatest(g, :basic_string_view_char_std_char_traits_char)(1, Ptr{UInt8}(8)),
        Ptr{Base.invokelatest(g, :basic_istream_char_std_char_traits_char)}(8), Ptr{Base.invokelatest(g, :basic_ostream_char_std_char_traits_char)}(8),
        Ptr{Base.invokelatest(g, :basic_string_char_std_char_traits_char_std_allocator_char)}(8),
        Ptr{Base.invokelatest(g, :vector_unsigned_char_std_allocator_unsigned_char)}(8), Ref{UInt8}(1)])
    function call(f, args)
        try
            return Base.invokelatest(f, args...)
        catch e
            e isa Union{MethodError, ArgumentError} || rethrow()
            e isa MethodError && e.f === f && return occursin("ambiguous", sprint(showerror, e)) ? :AMBIGUOUS : :NONE
            return :REFUSED
        end
    end
    (m_old, m_new) = (sandbox(old), sandbox(new))
    (v_old, v_new) = (values_of(m_old), values_of(m_new))
    names_and_arity = unique([(new[t][1], length(f["parameters"])) for (t, f) in zip(tags, _ST_ALL)])
    compared = 0
    moved = Dict{Tuple{String,Symbol,Symbol},Set{String}}()
    # A second argument is a number or a string: which overload it picks.
    second = findall(v -> v isa Union{Number, String}, v_old)
    for (name, n) in names_and_arity, idx in Iterators.product(ntuple(i -> i == 1 ? eachindex(v_old) : second, n)...)
        a = call(Base.invokelatest(getfield, m_old, Symbol(name)), Any[v_old[k] for k in idx])
        b = call(Base.invokelatest(getfield, m_new, Symbol(name)), Any[v_new[k] for k in idx])
        compared += 1
        a == b || push!(get!(() -> Set{String}(), moved, (name, a, b)), string(typeof(v_old[idx[1]]).name.name))
    end
    @test compared == sum(n == 1 ? length(v_old) : length(v_old) * length(second) for (_, n) in names_and_arity) > 350
    # Every call that changed did not work before, and is given to a stream now:
    # none became ambiguous, and none reaches another function.
    text_kinds = Set(["String", "SubString", "Array", "CodeUnits", "SubArray"])
    @test Set(keys(moved)) == Set([("num", :NONE, :n_in), ("thing", :REFUSED, :g_in), ("both", :NONE, :o_in),
                                   ("pair", :NONE, :a_int), ("pair", :NONE, :a_dbl)])
    @test all(==(text_kinds), values(moved))

    # The new values: an IO and a stream that lasts reach the stream, beside any sibling.
    lasting(k) = k ? _ST_CS.InStream(C_NULL, C_NULL, _ST_CS.Kind("i", true, 1, "", "", "", "", "", "")) :
                     _ST_CS.OutStream(C_NULL, C_NULL, _ST_CS.Kind("o", false, 1, "", "", "", "", "", ""))
    after(name, args...) = call(Base.invokelatest(getfield, m_new, Symbol(name)), Any[args...])
    for (name, tag) in (("parse", :p_in), ("load", :l_in), ("blob", :b_in), ("raw", :r_in), ("text", :t_in), ("fill", :f_in),
                        ("bytes", :v_in), ("feed", :i_in), ("three", :h_in), ("num", :n_in), ("thing", :g_in))
        @test after(name, IOBuffer("x")) === after(name, lasting(true)) === tag
    end
    @test after("out", IOBuffer()) === after("out", lasting(false)) === :w_out
    @test after("feed", UInt8[1]) === after("feed", (1, 2)) === :i_list
    @test after("both", IOBuffer()) === :AMBIGUOUS                        # an IO is either: nothing picks one
    @test after("both", lasting(true)) === :o_in && after("both", lasting(false)) === :o_out
    @test after("pair", IOBuffer(), 1) === :a_int && after("pair", IOBuffer(), 1.0) === :a_dbl
    @test after("parse", "abc") === :p_view && after("load", "abc") === :l_char && after("load", :abc) === :l_char
end

@testset "the wrapper's text" begin
    fns = Any[
        _st_fn("print", "_Z5printRSoi", "print(std::ostream&, int)", [_st_os(), ("x", "int", "Cint")]),
        _st_fn("quiet", "_Z5quietRSo", "quiet(std::ostream&)", [_st_os()]; noexc = true),
        _st_fn("chain", "_Z5chainRSo", "chain(std::ostream&)", [_st_os()]; ret = ("$_ST_OS&", "Ptr{Cvoid}")),
        _st_fn("copy_all", "_Z8copy_allRSiRSo", "copy_all(std::istream&, std::ostream&)", [_st_is(), _st_os()]; ret = ("void", "Cvoid")),
        _st_fn("join", "_Z4joinRSoRKSt16initializer_listIhE", "join(std::ostream&, std::$_ST_LIST const&)",
               [_st_os(), ("l", "const $_ST_LIST&", "Ref{$_ST_LIST}")]),
        _st_fn("lk_put", "_ZN2lk3putERNS_13basic_ostreamIcSt11char_traitsIcEEE", "lk::put(lk::$_ST_OS&)", [_st_os()])]
    fns[2]["nounwind"] = true
    body(code, name) = (m = match(Regex("\nfunction $name\\([^\n]*\n(.*?)\nend\n", "s"), code); m === nothing ? "" : String(m.captures[1]))
    code = _st_generate(fns; own = _st_own(_st_streams()))
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)
    b = body(code, "print")
    @test occursin("_rb_i1 = RepliBuild.CxxStreams.stream_arg(_RB_STREAM_9, ", b)
    # Written after the call and inside the `try`; ended in the `finally`.
    @test occursin(r"\(try RepliBuild\.CxxStreams\.written!\(_rb_i1, GC\.@preserve _rb_i1 .*\) finally RepliBuild\.CxxStreams\.settle!\(_rb_i1\) end\)", b)
    # A noexcept function goes through its thunk too.
    @test occursin("RepliBuild.JITManager.invoke(", body(code, "quiet")) && !occursin("ccall", body(code, "quiet"))
    @test occursin("RepliBuild.CxxStreams.returned(RepliBuild.CxxStreams.written!(_rb_i1, ", body(code, "chain"))
    @test !occursin("returned(", b)
    @test count("settle!", body(code, "copy_all")) == 2
    # A list of initial values and a stream in one call: both are made, held
    # and ended, the list first, and the IO is written after the call.
    let j = body(code, "join")
        @test findfirst("_rb_l2 = RepliBuild.CxxArrays.list_arg(", j)[1] < findfirst("_rb_i1 = RepliBuild.CxxStreams.stream_arg(", j)[1]
        @test occursin("written!(_rb_i1, GC.@preserve _rb_l2 _rb_i1 ", j)
        @test occursin("finally RepliBuild.CxxArrays.list_end!(_rb_l2); RepliBuild.CxxStreams.settle!(_rb_i1) end", j)
    end
    # A library's own class of the same DWARF name: as it was.
    @test !occursin("CxxStreams", body(code, "lk_put")) && !occursin("Base.IO", _st_methods(code)["_ZN2lk3putERNS_13basic_ostreamIcSt11char_traitsIcEEE"][2])
    # The constants the text names, in id order, and the makers, not exported.
    @test [m.captures[1] for m in eachmatch(r"^const _RB_STREAM_(\d+) = "m, code)] == ["8", "9"]
    @test occursin("\nstd_ostringstream() = RepliBuild.CxxStreams.output(_RB_STREAM_9)", code)
    @test occursin("\nstd_istringstream(input::", code)
    @test !occursin(r"^export .*std_[io]stringstream"m, code)
    # The docstring says when the IO is written.
    @test occursin("- `os`: a Julia `IO` (written to once the call has returned)", code)

    # A maker's name the library has is passed over.
    @test _ST_W._stream_maker_names(["std_ostringstream"]) == (output = "make_std_ostringstream", input = "std_istringstream")
    named = _st_generate(vcat(fns, Any[_st_fn("std_ostringstream", "std_ostringstream", "std_ostringstream", [("x", "int", "Cint")])]);
                         own = _st_own(_st_streams()))
    @test occursin("\nmake_std_ostringstream() = ", named)

    # Without the build's answer, and with one of another convention: as it was,
    # apart from the two time lines.
    timeless(c) = replace(c, r"^# Generated:.*$"m => "", r"\"generated_at\" => .*" => "")
    was = _st_generate(fns)
    @test !occursin("CxxStreams", was) && !occursin("std_ostringstream", was)
    @test timeless(_st_generate(fns; own = _st_own(_st_streams(version = 2)))) == timeless(was)
    (plans, refusals) = _ST_W._stream_plans(_st_own(_st_streams(version = 2)))
    @test isempty(plans) && occursin("follow convention 2", refusals["std::ostream"]) && occursin("RepliBuild.build again", refusals["std::ostream"])
    @test _ST_W._stream_plans(nothing) == (Dict{String,Any}(), Dict{String,String}())
end

@testset "a constructor's stream is one that lasts" begin
    this = ("this", "ns::Emitter*", "Ptr{Emitter}")
    n = ("n", "int", "Cint")
    ctor(sym, d, ps; kw...) = merge(_st_fn("Emitter", sym, d, ps; class = "ns::Emitter", method = true, ret = ("void", "Cvoid")),
                                    Dict{String,Any}(String(k) => v for (k, v) in kw))
    full = ctor("_ZN2ns7EmitterC1ERSoi", "ns::Emitter::Emitter(std::ostream&, int)", [this, _st_os(), n])
    short = ctor("_ZN19replibuild_default2d4EPN2ns7EmitterERSo", "ns::Emitter::Emitter(std::ostream&)", [this, _st_os()];
                 default_arguments = Dict{String,Any}("of" => "_ZN2ns7EmitterC4ERSoi", "omitted" => 1))
    heap = merge(_st_fn("_rb_new_Emitter", "_ZN15replibuild_new2n0ERSo", "_rb_new_Emitter(std::ostream&)", [_st_os()];
                        ret = ("ns::Emitter*", "Ptr{Emitter}")),
                 Dict{String,Any}("heap_constructor" => Dict{String,Any}("of" => "_ZN2ns7EmitterC4ERSoi", "omitted" => 1, "class" => "Emitter")))
    reader = ctor("_ZN2ns7EmitterC1ERSi", "ns::Emitter::Emitter(std::istream&)", [this, _st_is()])
    member = merge(full, Dict{String,Any}("name" => "print", "mangled" => "_ZN2ns7Emitter5printERSoi",
                                          "demangled" => "ns::Emitter::print(std::ostream&, int)"))
    free = _st_fn("make_emitter", "_Z12make_emitterRSo", "make_emitter(std::ostream&)", [_st_os()]; ret = ("ns::Emitter*", "Ptr{Emitter}"))

    keeps = _ST_W._is_stream_keeping_constructor
    @test all(keeps, (full, short, heap, reader))
    @test !any(keeps, (member, free, merge(full, Dict{String,Any}("name" => "~Emitter"))))
    # A class template's, a constructor template's instance, and one inherited from a base.
    row(class, name, sym) = Dict{String,Any}("class" => class, "name" => name, "mangled" => sym)
    @test keeps(row("ns::Sink<std::mutex>", "Sink", "_ZN2ns4SinkISt5mutexEC1ERSo"))
    @test keeps(row("ns::Any", "Any<int>", "_ZN2ns3AnyC1IiEERSoT_"))
    @test keeps(row("ns::D", "B", "_ZN2ns1DCI21BERSo"))
    @test !keeps(row("ns::D", "B", "_ZN2ns1D1BERSo")) && !keeps(row("", "f", "_Z1fRSo"))

    fns = Any[full, short, heap, reader, member, free]
    code = _st_generate(fns; own = _st_own(_st_streams()))
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)
    # The body of the function whose docstring names the symbol, by its first statement.
    first_line(sym) = (m = match(Regex("- Mangled symbol: `$sym`\n\"\"\"\nfunction [^\n]*\n((?: *#[^\n]*\n)*) *([^\n]*)\n"), code);
                       m === nothing ? "" : String(m.captures[2]))
    for (f, name) in ((full, "ns_Emitter_Emitter"), (short, "ns_Emitter_Emitter"), (heap, "_rb_new_Emitter"))
        @test first_line(f["mangled"]) == "RepliBuild.CxxStreams.kept_output(os, \"$name\", \"Streams.std_ostringstream()\")"
    end
    @test first_line(reader["mangled"]) == "RepliBuild.CxxStreams.kept_input(is, \"ns_Emitter_Emitter\", \"Streams.std_istringstream(…)\")"
    # Any other function takes an IO, one that returns an object included.
    for f in (member, free)
        @test startswith(first_line(f["mangled"]), "_rb_i")
    end
    @test count("kept_output(", code) == 3 && count("kept_input(", code) == 1
    # The signature does not say it: the position is spelled as any function's.
    sigs = _st_methods(code)
    position(sym) = match(r"os::(Union\{Base\.IO.*?Ref\{\w+\}\})", sigs[sym][2]).captures[1]
    @test position(full["mangled"]) == position(member["mangled"]) == position(heap["mangled"])
    @test occursin("A Julia `IO` is refused: the object would keep a stream that ends with this call", code)
end
