# test/test_text_positions.jl — a Julia string wherever C++ takes, writes or returns text
# (2026-12-25). Toolchain-free: metadata and IR shaped like what clang 23 writes.
#
#   * `std::string&`, which the function may write, takes a `Ref` of a string and refuses a
#     bare one (`CxxTexts.string_inout`).
#   * An array, a view or a list whose elements are views of characters takes Julia strings
#     and is read into them (a `texts` row, `CxxTexts.views_arg`, `strings`).
#   * A wide or UTF string and its view, `std::filesystem::path`, a class of the library's
#     that owns its characters: nominated by `FunctionGen.text_key`, described by the
#     compiler (a `text` row, `TEXT_PREAMBLE`), built and read by the build's functions in
#     the encoding of the character's size.
#   * No call that reached a function before reaches another: "Julia's dispatch, before and
#     after" asks Julia, for every kind of argument, with the change taken out and in.
#
# The live calls are devtests' test_text_positions_live.jl.

using Test
using Libdl
using InteractiveUtils: code_llvm
using RepliBuild

const _TP_OU = RepliBuild.OwnershipUnit
const _TP_W = RepliBuild.Wrapper
const _TP_T = RepliBuild.CxxTexts
const _TP_JM = RepliBuild.JITManager
const _TP_FG = RepliBuild.JLCSIRGenerator.FunctionGen

_tp_str(c) = "basic_string<$c, std::char_traits<$c>, std::allocator<$c> >"
_tp_view(c) = "basic_string_view<$c, std::char_traits<$c> >"
const _TP_S = _tp_str("char")
const _TP_SV = _tp_view("char")
const _TP_WS = _tp_str("wchar_t")
const _TP_US = _tp_str("char16_t")
const _TP_WV = _tp_view("wchar_t")
const _TP_VV = "vector<std::$_TP_SV, std::allocator<std::$_TP_SV > >"
const _TP_VS = "vector<std::__cxx11::$_TP_S, std::allocator<std::__cxx11::$_TP_S > >"
const _TP_IS = "basic_istream<char, std::char_traits<char> >"

_tp_leaf(path, ct, off) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => 8)
_tp_layout(c) = Dict{String,Any}("char_type" => c, "destructor" => "_ZNSsD4Ev", "constructor" => "_ZNSsC4EPKcmRKSaIcE",
    "constructor_allocator" => true, "leaves" => Any[_tp_leaf("_M_dataplus._M_p", "$c*", 0), _tp_leaf("_M_string_length", "size_t", 8)])
_tp_member(s, access = "public") = Dict{String,Any}("symbol" => s, "accessibility" => access)
const _TP_ABI = Dict{String,Any}(
    _TP_S => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "scope" => "std::__cxx11", "string_layout" => _tp_layout("char")),
    _TP_WS => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "scope" => "std::__cxx11", "string_layout" => _tp_layout("wchar_t")),
    _TP_US => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "scope" => "std::__cxx11", "string_layout" => _tp_layout("char16_t")),
    _TP_SV => Dict{String,Any}("pass" => "value", "byte_size" => "0x10", "scope" => "std"),
    _TP_WV => Dict{String,Any}("pass" => "value", "byte_size" => "0x10", "scope" => "std"),
    _TP_VV => Dict{String,Any}("pass" => "reference", "byte_size" => "0x18", "scope" => "std"),
    _TP_VS => Dict{String,Any}("pass" => "reference", "byte_size" => "0x18", "scope" => "std"),
    "path" => Dict{String,Any}("pass" => "reference", "byte_size" => "0x28", "scope" => "std::filesystem::__cxx11"),
    "Label" => Dict{String,Any}("pass" => "reference", "byte_size" => "0x10", "scope" => "tp",
        "constructors" => Any[_tp_member("_ZN2tp5LabelC4EPKcm")],
        "methods" => Any[_tp_member("_ZNK2tp5Label4dataEv"), _tp_member("_ZNK2tp5Label4sizeEv")]),
    "View" => Dict{String,Any}("pass" => "value", "byte_size" => "0x10", "scope" => "tp",
        "constructors" => Any[_tp_member("_ZN2tp4ViewC4EPKcm")],
        "methods" => Any[_tp_member("_ZNK2tp4View4dataEv"), _tp_member("_ZNK2tp4View4sizeEv")]))
const _TP_NONE = Dict{String,Any}()

@testset "which types may be text" begin
    key(c) = _TP_FG.text_key(c, _TP_NONE, _TP_ABI)
    for (c, want) in (("const $_TP_WS&", _TP_WS), (_TP_WS, _TP_WS), ("$_TP_US&", _TP_US), ("$_TP_US&&", _TP_US), ("const $_TP_WV&", _TP_WV),
                      ("std::__cxx11::$_TP_WS", _TP_WS), ("const path&", "path"), ("path", "path"), ("std::filesystem::__cxx11::path", "path"),
                      ("const Label&", "Label"), ("Label", "Label"))
        @test key(c) == want
    end
    # `std::string` has rules of its own, a view of `char`s too, and a pointer or an array is neither.
    for c in ("const $_TP_S&", _TP_SV, "View", "const $_TP_WS*", "$_TP_WS**", "path*", "path[2]", "int", _TP_VV, "", "Other")
        @test key(c) === nothing
    end
    # Only the standard library's `path`, and not a name two scopes have.
    for facts in (Dict{String,Any}("scope" => "lib", "pass" => "reference"), Dict{String,Any}("scope" => ""), Dict{String,Any}(),
                  Dict{String,Any}("scope" => "std::filesystem", "scope_ambiguous" => true))
        @test _TP_FG.text_key("const path&", _TP_NONE, Dict{String,Any}("path" => facts)) === nothing
    end
    @test _TP_FG.text_key(_TP_WS, _TP_NONE, Dict{String,Any}(_TP_WS => Dict{String,Any}("scope" => "lib"))) === nothing
    # A class nothing crosses by value: the debug information does not say which of the two it
    # is. It is asked about as a view, and as text once the compiler says it is none.
    unsaid = Dict{String,Any}("Label" => delete!(copy(_TP_ABI["Label"]), "pass"))
    @test _TP_FG.text_key("const Label&", _TP_NONE, unsaid) == "Label" && !_TP_FG.owns_text("Label", _TP_NONE, unsaid)
    @test _TP_OU._view_nominee("const Label&", _TP_NONE, unsaid) == "Label" && _TP_OU._view_nominee("const Label&", _TP_NONE, _TP_ABI) === nothing
    mktempdir() do dir
        ir = joinpath(dir, "own.ll")
        write(ir, join(("define weak_odr void @_ZN16replibuild_force10view_factsILy$(i)ELy2ELy$(f)EEEvv() {" for (i, f) in ((0, 0), (1, 1))), "\n"))
        rows = [Dict{String,Any}("id" => i, "key" => k, "view" => true, "view_only" => true) for (i, k) in ((0, "Label"), (1, "View"))]
        @test _TP_OU.ask_as_text!(rows, ir) && !_TP_OU.ask_as_text!(rows, ir)
        @test _TP_OU.row_kind.(rows) == [:text, :view] && rows[1]["text_only"] && rows[1]["text_key"] == "Label"
    end
    # The library's class is text for a parameter, and not the standard library's.
    @test _TP_FG.std_text_key("Label", _TP_NONE, _TP_ABI) === nothing
    # Arrays, views and lists of views of characters, by the last level's element.
    elems(k) = _TP_FG.text_view_element(k, _TP_NONE, _TP_ABI)
    @test elems(_TP_VV) && elems("vector<$_TP_VV, std::allocator<$_TP_VV > >") && elems("span<const std::$_TP_SV, 4UL>")
    @test elems("initializer_list<std::$_TP_WV >") && elems("std::vector<View>") && elems("absl::Span<const View>")
    @test !elems(_TP_VS) && !elems("vector<int, std::allocator<int> >") && !elems("vector<Label>") && !elems("vector<path>") && !elems("View")
    @test _TP_FG._template_arguments("a<b, c>, d(e, f), g") == ["a<b, c>", "d(e, f)", "g"]
end

# A function row as the build writes one: (name, C type, Julia type) per parameter.
_tp_fn(name, mangled, demangled, params; ret = ("int", "Cint")) =
    Dict{String,Any}("name" => name, "mangled" => mangled, "demangled" => demangled, "class" => "", "is_method" => false,
                     "is_vararg" => false, "is_noexcept" => false, "exported" => true, "parameters_source" => "dwarf",
                     "return_type_source" => "dwarf",
                     "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "position" => i - 1)
                                         for (i, (n, c, j)) in enumerate(params)],
                     "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))

@testset "the plan and the unit" begin
    fns = Any[
        _tp_fn("wlen", "_Z4wlen", "wlen(std::__cxx11::$_TP_WS const&)", [("s", "const $_TP_WS&", "Any")]),
        _tp_fn("plen", "_Z4plen", "plen(std::filesystem::__cxx11::path)", [("p", "path", "path")]),
        _tp_fn("views", "_Z5views", "views(std::$_TP_VV const&)", [("v", "const $_TP_VV&", "Any")]),
        _tp_fn("strings", "_Z7strings", "strings(std::$_TP_VS const&)", [("v", "const $_TP_VS&", "Any")])]
    cands = _TP_OU.plan(fns, _TP_NONE, _TP_ABI)["candidates"]
    of(k) = [c for c in cands if c["key"] == k]
    @test !isempty(of(_TP_WS)) && all(c -> _TP_OU.row_kind(c) === :text && c["text_only"], of(_TP_WS))
    # Taken by value: the row is the type's own too, and files both.
    @test !isempty(of("path")) && all(c -> _TP_OU.row_kind(c) === :text && !haskey(c, "text_only"), of("path"))
    @test all(c -> c["headers"] == ["<filesystem>"], of("path")) && all(c -> "<memory>" ∉ c["headers"], of(_TP_WS))
    @test _TP_OU.row_helpers(first(of("path"))) == ("end", "copy", "move", "textmake", "textread")
    # One row beside each candidate of the array of views, and none beside the strings'.
    arrays = [c for c in cands if _TP_OU.row_kind(c) === :array]
    texts = [c for c in cands if _TP_OU.row_kind(c) === :texts]
    @test length(texts) == count(c -> c["array_key"] == _TP_VV, arrays) > 0 && any(c -> c["array_key"] == _TP_VS, arrays)
    @test all(c -> c["text_of"] == _TP_VV && startswith(c["expr"], "replibuild_force::arr<"), texts)
    @test allunique(c["id"] for c in cands) && [c["id"] for c in cands] == 0:length(cands)-1
    text = _TP_OU.unit_text(String[], cands)
    ids = _TP_OU.row_of_line(text)
    @test sort!(unique(values(ids))) == 0:length(cands)-1
    @test occursin("\nRB_OWN_TEXT_ROW(", text) && occursin("\nRB_OWN_TEXTS_ROW(", text)
    # The block brings no header a wrapper would see, and is in no other unit.
    @test [m.captures[1] for m in eachmatch(r"#include <([^>]+)>", _TP_OU.TEXT_PREAMBLE)] == ["cstddef"]
    plain = Dict{String,Any}("id" => 0, "key" => "Box", "expr" => "Box", "from" => "its own name", "headers" => String[])
    @test !occursin("txt", _TP_OU.unit_text(String[], Any[plain]))
    # A library with no such type plans what it did.
    @test !any(c -> _TP_OU.row_kind(c) in (:text, :texts), _TP_OU.plan(fns[4:4], _TP_NONE, _TP_ABI)["candidates"])
    # The numbers are one.
    @test _TP_OU.TEXT_VERSION == _TP_T.CONVENTION && _TP_T.CONVENTION in _TP_T.SERVED
    @test occursin("text_facts<n, $(_TP_OU.TEXT_VERSION), ", _TP_OU.TEXT_PREAMBLE)
    # A member's type: the same row, asked for apart.
    @test _TP_OU.member_kind(_TP_WS, _TP_ABI) == (:chars, _TP_WS) && _TP_OU.member_kind("path", _TP_ABI) == (:chars, "path")
    @test _TP_OU.member_kind(_TP_S, _TP_ABI) == (:text, _TP_S) && _TP_OU.member_kind("Label", _TP_ABI) === nothing
end

@testset "the compiler's answer decides" begin
    mktempdir() do dir
        ir = joinpath(dir, "own.ll")
        #        id  flags unit  the row
        facts = ((0, 5, 4), (1, 5, 1), (2, 0, 0), (3, 7, 1), (4, 5, 2), (5, 7, 2))
        kinds = Dict(0 => :text, 1 => :text, 2 => :text, 3 => :texts, 4 => :texts, 5 => :text)
        open(ir, "w") do io
            for (id, flags, unit) in facts
                own = id in (3, 4, 5) ? 14 : 7
                println(io, "define weak_odr void @_ZN16replibuild_force9own_factsILy$(id)ELy$(id in (3, 4, 5) ? 16 : id == 1 ? 40 : 32)ELy8ELy$(own)EEEvv() {")
                println(io, "define weak_odr void @_ZN16replibuild_force10text_factsILy$(id)ELy1ELy$(flags)ELy$(unit)EEEvv() {")
                for k in (kinds[id] === :text ? ("end", "copy", "move", "textmake", "textread") : ("textmany", "textscan"))
                    println(io, "define ptr @$(_TP_OU.helper(k, id))(ptr %0) {")
                end
            end
        end
        @test _TP_OU.text_facts(ir)[1] == (version = 1, flags = 5, unit = 1) && isempty(_TP_OU.text_facts(joinpath(dir, "none")))
        row(id, key; kw...) = merge(Dict{String,Any}("id" => id, "key" => key, "from" => "f$id", "headers" => String[], "c_type" => key,
                                                     "ret" => false, "bytes" => nothing, "expr" => key), Dict{String,Any}(String(k) => v for (k, v) in kw))
        plan = Dict{String,Any}("rows" => Any[row(0, _TP_WS; text = true, text_key = _TP_WS, text_only = true), row(1, "path"; text = true, text_key = "path"),
            row(2, "Odd"; text = true, text_key = "Odd", text_only = true), row(3, "text " * _TP_VV; texts = true, text_of = _TP_VV),
            row(4, "text other"; texts = true, text_of = "other"), row(5, _TP_WV; text = true, text_key = _TP_WV, text_only = true)],
            "skipped" => Any[])
        _TP_OU.checked!(plan, ir)
        md = _TP_OU.metadata(plan, _TP_NONE, _TP_ABI)
        @test sort!(collect(keys(md["texts"]))) == sort([_TP_WS, _TP_WV, "path"])
        t = md["texts"][_TP_WS]
        @test (t["unit"], t["view"], t["builds"], t["ends"], t["size"]) == (4, false, true, true, 32)
        @test (t["make_symbol"], t["read_symbol"], t["end_symbol"]) == ("replibuild_own_textmake_0", "replibuild_own_textread_0", "replibuild_own_end_0")
        @test md["texts"][_TP_WV]["view"] && !md["texts"][_TP_WV]["ends"]
        # The one crossed by value is held as any other object is; one taken by reference alone is not.
        @test collect(keys(md["types"])) == ["path"]
        @test [n["key"] for n in md["not_texts"]] == ["Odd"]
        # The question about elements is nobody's type: no skipped entry names it.
        @test [s["key"] for s in md["skipped"]] == ["Odd"]
        # The answer about the elements is the array's.
        out = Dict{String,Any}("arrays" => Dict{String,Any}(_TP_VV => Dict{String,Any}("leaf" => Dict{String,Any}("size" => 16))))
        texts = Dict{String,Any}()
        @test _TP_OU.file_text!(texts, only(r for r in plan["rows"] if r["id"] == 3), 3, 14)
        _TP_OU.text_metadata!(out, texts, plan)
        v = out["arrays"][_TP_VV]["leaf"]["views"]
        @test (v["unit"], v["size"], v["many_symbol"], v["scan_symbol"]) == (1, 16, "replibuild_own_textmany_3", "replibuild_own_textscan_3")
        @test !haskey(out, "texts")
        @test !haskey(_TP_OU.metadata(Dict{String,Any}("rows" => Any[], "skipped" => Any[]), _TP_NONE, _TP_NONE), "texts")
    end
end

# ── The runtime, over text that is not C++ ───────────────────────────────────

module _FakeTexts
# An "object" is 16 bytes: the address of its own copy of the characters, and their count.
const LIVE = Dict{UInt,Vector{UInt8}}()
const LOG = Symbol[]
const STATUS = Ref{Cint}(0)
for (unit, name) in ((1, :make1), (2, :make2), (4, :make4))
    @eval function $name(d::Ptr{Cvoid}, p::Ptr{Cvoid}, n::Csize_t)::Cint
        STATUS[] == 0 || return STATUS[]
        v = Vector{UInt8}(undef, max(1, $unit * Int(n)))
        unsafe_copyto!(pointer(v), Ptr{UInt8}(p), $unit * Int(n))
        LIVE[UInt(pointer(v))] = v
        unsafe_store!(Ptr{Ptr{Cvoid}}(d), pointer(v)); unsafe_store!(Ptr{Csize_t}(d + 8), n)
        push!(LOG, :make)
        return 0
    end
end
function read(o::Ptr{Cvoid}, p::Ptr{Ptr{Cvoid}}, n::Ptr{Csize_t})::Cint
    unsafe_store!(p, unsafe_load(Ptr{Ptr{Cvoid}}(o))); unsafe_store!(n, unsafe_load(Ptr{Csize_t}(o + 8)))
    return 0
end
finish(o::Ptr{Cvoid})::Cvoid = (delete!(LIVE, UInt(unsafe_load(Ptr{Ptr{Cvoid}}(o)))); push!(LOG, :end); nothing)
never(d::Ptr{Cvoid}, s::Ptr{Cvoid})::Cint = 2
function many(d::Ptr{Cvoid}, in::Ptr{NTuple{2,UInt}}, n::Csize_t)::Cint
    for i in 1:Int(n); unsafe_store!(Ptr{NTuple{2,UInt}}(d), unsafe_load(in, i), i); end
    return 0
end
scan(o::Ptr{Cvoid}, out::Ptr{NTuple{2,UInt}}, n::Csize_t)::Cint = many(Ptr{Cvoid}(out), Ptr{NTuple{2,UInt}}(o), n)
end
const _TP_B = NTuple{16,UInt8}
function _tp_text(unit)
    k = RepliBuild.CxxObjects.Kind("fake$unit", 16, 8, true, false, false, "e", "c", "m")
    k.ender = @cfunction(_FakeTexts.finish, Cvoid, (Ptr{Cvoid},))
    k.copier = k.mover = @cfunction(_FakeTexts.never, Cint, (Ptr{Cvoid}, Ptr{Cvoid}))
    k.process = RepliBuild.CxxObjects._PROCESS[]
    t = _TP_T.is_text!(_TP_T.Text(k, 1, unit, "mk", "rd", "libnone"))
    t.maker = unit == 1 ? @cfunction(_FakeTexts.make1, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t)) :
              unit == 2 ? @cfunction(_FakeTexts.make2, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t)) :
                          @cfunction(_FakeTexts.make4, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t))
    t.reader = @cfunction(_FakeTexts.read, Cint, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Csize_t}))
    t.process = k.process
    return t
end
_tp_raised(f) = try f(); nothing catch e; e end

@testset "the runtime" begin
    F = _FakeTexts
    texts = ["plain", "", "é ß", "€ 漢字", "😀 a \U10ffff", "nul\0inside"]
    for unit in (1, 2, 4), s in texts
        t = _tp_text(unit)
        a = _TP_T.text_arg(_TP_B, t, s)
        o = _TP_T.given(a)
        # As many characters as the encoding has, a surrogate pair among them.
        @test reinterpret(Csize_t, [o[]])[2] == (unit == 1 ? ncodeunits(s) : unit == 2 ? length(transcode(UInt16, s)) : length(s))
        @test String(o) == s == _TP_T.read(t, RepliBuild.CxxObjects.address(o))
        @test _TP_T.written!(a, 3) == 3
        n = count(==(:end), F.LOG)
        _TP_T.settle!(a); _TP_T.settle!(a)
        @test count(==(:end), F.LOG) == n + 1 && !RepliBuild.isalive(o)
        # By value the call takes the temporary; a lasting one is an ordinary held object.
        b = _TP_T.text_arg(_TP_B, t, SubString(s))
        @test _TP_T.taken(b) isa RepliBuild.CxxObjects.Moved && _TP_T.view_value(b) isa _TP_B
        _TP_T.settle!(b)
        l = _TP_T.lasting(_TP_B, t, s)
        @test l isa RepliBuild.Owned{_TP_B} && String(l) == s && _TP_T.text_arg(_TP_B, t, l) === l
        RepliBuild.release!(l)
        @test _tp_raised(() -> String(l)) isa ArgumentError
    end
    t = _tp_text(4)
    # What `transcode` says of text that is not valid: no code point is an error, a lone surrogate passes.
    for u in (2, 4)
        @test _tp_raised(() -> _TP_T.units(u, "a\xffb")) isa Base.InvalidCharError
        @test _TP_T.units(u, "\ud800") == (u == 2 ? UInt16[0xd800] : UInt32[0xd800])
    end
    @test _TP_T.units(1, "a\xffb") == "a\xffb"
    v = UInt16[0x61, 0xd800]
    @test GC.@preserve(v, _TP_T.text(2, pointer(v), 2)) == "a\ud800" && _TP_T.text(4, C_NULL, 0) == ""
    @test _tp_raised(() -> _TP_T.text(4, C_NULL, 2)) isa ErrorException

    # A `Ref` the function writes: read after a call that returned, and only then.
    r = Ref("old")
    a = _TP_T.text_inout(_TP_B, t, r, "f")
    b = _TP_T.text_arg(_TP_B, t, "new €")
    unsafe_store!(Ptr{_TP_B}(RepliBuild.CxxObjects.address(a.object)), b.object[])      # C++ left other text there
    @test r[] == "old" && _TP_T.written!(a, 7) == 7 && r[] == "new €"
    delete!(F.LIVE, UInt(0)); _TP_T.settle!(b)
    q = Ref(SubString("xaby", 2, 3))
    c = _TP_T.text_inout(_TP_B, t, q, "f"); _TP_T.written!(c, 0); _TP_T.settle!(c)
    @test q[] isa SubString{String} && q[] == "ab"
    e = _tp_raised(() -> _TP_T.text_inout(_TP_B, t, "bare", "f"))
    @test e isa ArgumentError && occursin("Pass a `Ref`", e.msg)
    @test _TP_T.text_inout(_TP_B, t, C_NULL, "f") === C_NULL && _TP_T.given(C_NULL) === C_NULL && _TP_T.settle!(C_NULL) === nothing
    @test _TP_T.distinct_refs(Ref("a"), Ref("a")) === nothing && _TP_T.distinct_refs("a", "a") === nothing
    @test _tp_raised(() -> _TP_T.distinct_refs(r, q, r)) isa ArgumentError

    # Nothing built is nothing to end.
    n = length(F.LOG)
    for (rc, words) in ((1, "C++ exception"), (2, "does not hold"))
        F.STATUS[] = rc
        e = _tp_raised(() -> _TP_T.text_arg(_TP_B, t, "x"))
        F.STATUS[] = 0
        @test e isa ErrorException && occursin(words, e.msg)
    end
    @test length(F.LOG) == n

    @testset "views over Julia strings" begin
        w = _TP_T.Views("vector<view>", 1, 1, 16, "many", "scan", "libnone")
        w.maker = @cfunction(_FakeTexts.many, Cint, (Ptr{Cvoid}, Ptr{NTuple{2,UInt}}, Csize_t))
        w.reader = @cfunction(_FakeTexts.scan, Cint, (Ptr{Cvoid}, Ptr{NTuple{2,UInt}}, Csize_t))
        w.process = RepliBuild.CxxObjects._PROCESS[]
        J = Vector{_TP_B}
        for x in (["a", "é€", ""], ("x", "y"), SubString.(["abc", "de"], 2), Any["a", SubString("bc", 1, 1)], view(["p", "q", "r"], 2:3), String[])
            a = _TP_T.views_arg(J, w, x)
            @test a isa _TP_T.ViewsArg && _TP_T.views_given(a) isa J
            @test GC.@preserve(a, _TP_T.strings(w, _TP_T.views_given(a))) == collect(String, x)
        end
        # A Julia String's own bytes are what a view is over.
        s = "not copied"
        a = _TP_T.views_arg(J, w, [s])
        @test reinterpret(UInt, a.elements)[1] == UInt(pointer(s))
        nested = _TP_T.views_arg(Vector{J}, w, [["a", "b"], String[], ["c"]])
        @test GC.@preserve(nested, _TP_T.strings(w, nested.elements)) == [["a", "b"], String[], ["c"]]
        # Whatever is no strings goes on as it came.
        for x in ([1, 2], _TP_B[], C_NULL, Any[], Any[1, "a"], "bare", Ref(1), nothing, UInt8[1])
            @test _TP_T.views_arg(J, w, x) === x === _TP_T.views_given(x)
        end
        @test _TP_T.views_arg(J, w, Ref(["a"])) isa _TP_T.ViewsArg
    end

    @testset "a std::string& and the refusal's cost" begin
        make(x) = _TP_T.string_inout(x, 32, "lib", "c", true, "d", RepliBuild.StdStrings.Reader(:pointer_length, 0, 8), "f")
        for x in ("abc", SubString("abc", 1, 2))
            e = _tp_raised(() -> make(x))
            @test e isa ArgumentError && occursin("`r = Ref(text); f(r); r[]`", e.msg) && occursin("std_string(text)", e.msg)
        end
        for x in (Ptr{Cvoid}(8), Ref(1), nothing, :sym, UInt8[1])
            @test make(x) === x
        end
        # A constructor's object outlives the call: no `Ref` there, and what lasts passes.
        kept(x) = _TP_T.kept_ref(x, "Sink_Sink", "M.std_string")
        e = _tp_raised(() -> kept(Ref("a")))
        @test e isa ArgumentError && startswith(e.msg, "Sink_Sink is a constructor") && occursin("`s = M.std_string(text)`", e.msg)
        for x in (Ptr{Cvoid}(8), Ref(1), "a")
            @test kept(x) === x
        end
        # The refusal is out of line, so a pointer's path has no GC frame and builds no message.
        for T in (Ptr{Cvoid}, String)
            ir = sprint(io -> code_llvm(io, make, (T,); debuginfo = :none))
            @test !occursin("gcframe", ir) && !occursin("gc_pool_alloc", ir) && !occursin("gc_small_alloc", ir)
        end
        ir = sprint(io -> code_llvm(io, make, (String,); debuginfo = :none))
        @test occursin("_refuse_bare_string", ir)
    end
end

# ── The C++ generator ────────────────────────────────────────────────────────

const _TP_DIR = mktempdir()
write(joinpath(_TP_DIR, "replibuild.toml"), """
[project]
name = "texts"
root = "$(escape_string(_TP_DIR))"
[wrap]
language = "cpp"
[types]
strictness = "warn"
allow_unknown_structs = true
[cache]
enabled = false
""")
_tp_kind(id, size; ends = true) = Dict{String,Any}("size" => size, "align" => 8, "ends" => ends, "copy" => true, "move" => true, "bitwise" => !ends,
    "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id", "move_symbol" => "replibuild_own_move_$id", "from" => "x")
_tp_entry(id, size, unit; view = false, version = 1) = merge(_tp_kind(id, size; ends = !view), Dict{String,Any}("version" => version, "unit" => unit,
    "view" => view, "builds" => true, "make_symbol" => "replibuild_own_textmake_$id", "read_symbol" => "replibuild_own_textread_$id"))
_tp_array(id, leaf; text = false) = merge(_tp_kind(id, 24), Dict{String,Any}("version" => 1, "make_symbol" => "replibuild_own_arrmake_$id",
    "data_symbol" => "replibuild_own_arrdata_$id", "builds" => true, "view" => false, "text" => text, "plain" => true, "writes" => false,
    "depth" => text ? 2 : 1, "strides" => text ? Any[32] : Any[], "leaf" => leaf))
_tp_own(; texts = true, version = 1) = begin
    sv = Dict{String,Any}("size" => 16, "align" => 8, "kind" => 12, "type" => "std::$_TP_SV")
    texts && (sv["views"] = Dict{String,Any}("version" => 1, "unit" => 1, "size" => 16, "many_symbol" => "replibuild_own_textmany_30",
                                             "scan_symbol" => "replibuild_own_textscan_30"))
    own = Dict{String,Any}("skipped" => Any[],
        "types" => Dict{String,Any}("path" => _tp_kind(1, 40), _TP_WS => _tp_kind(2, 32), _TP_US => _tp_kind(3, 32), "Label" => _tp_kind(4, 16), _TP_VV => _tp_kind(10, 24)),
        "arrays" => Dict{String,Any}(_TP_VV => _tp_array(10, sv),
                                     _TP_VS => _tp_array(11, Dict{String,Any}("size" => 1, "align" => 1, "kind" => 13, "type" => "char"); text = true)))
    texts && (own["texts"] = Dict{String,Any}("path" => _tp_entry(1, 40, 1; version), _TP_WS => _tp_entry(2, 32, 4; version),
        _TP_US => _tp_entry(3, 32, 2; version), "Label" => _tp_entry(4, 16, 1; version), _TP_WV => _tp_entry(5, 16, 4; view = true, version)))
    own
end
function _tp_generate(functions; own = _tp_own())
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(_TP_DIR, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    member(n, c, j, o, s) = Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "offset" => o, "size" => s)
    view(scope) = Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => scope, "scopes" => Any[scope], "toolchain" => true,
        "members" => Any[member("_M_len", "size_t", "Csize_t", "0x0", 8), member("_M_str", "const char*", "Ptr{UInt8}", "0x8", 8)])
    meta = Dict{String,Any}(
        "functions" => deepcopy(functions), "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "Label" => Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => "tp", "members" => Any[
                member("data_", "char*", "Ptr{UInt8}", "0x0", 8), member("size_", "size_t", "Csize_t", "0x8", 8)]),
            "path" => Dict{String,Any}("kind" => "class", "byte_size" => "0x28", "scope" => "std::filesystem::__cxx11", "toolchain" => true,
                "members" => Any[member("n$i", "size_t", "Csize_t", "0x$(string(8i; base = 16))", 8) for i in 0:4]),
            _TP_SV => view("std"), _TP_WV => view("std")),
        "record_abi" => deepcopy(_TP_ABI), "ownership" => own)
    res = _TP_W.generate_introspective_module_cpp(cfg, libref, meta, "Texts", _TP_W.create_type_registry(cfg), true)
    return res isa Tuple ? String(first(res)) : String(res)
end

const _TP_P = ("p", "const path&", "Ref{path}")
const _TP_W1 = ("w", "const $_TP_WS&", "Ref{$_TP_WS}")
const _TP_SC = ("s", "const $_TP_S&", "Ref{$_TP_S}")
const _TP_SR = ("s", "$_TP_S&", "Ref{$_TP_S}")
const _TP_C = ("s", "const char*", "Ptr{UInt8}")
const _TP_VP = ("v", "const $_TP_VV&", "Ref{$_TP_VV}")

# Overload sets: (name, [(tag, demangled parameters, parameters, how the body converts the first)...]).
_tp_declared(c) = "Ptr{RepliBuild.JITManager.Declared{:var\"$c\"}}"
const _TP_SETS = [
    ("ref_const", [("a_ref", "std::string&", [_TP_SR]), ("a_const", "std::string const&", [_TP_SC])]),
    ("ref_c", [("b_ref", "std::string&", [_TP_SR]), ("b_c", "char const*", [_TP_C])]),
    ("ref_int", [("c_ref", "std::string&", [_TP_SR]), ("c_int", "int*", [("p", "int*", "Ptr{Cint}")])]),
    ("wide_str", [("d_wide", "std::wstring const&", [_TP_W1]), ("d_str", "std::string const&", [_TP_SC])]),
    ("wide_c", [("e_wide", "std::wstring const&", [_TP_W1]), ("e_c", "char const*", [_TP_C])]),
    ("wide_view", [("f_wide", "std::wstring_view", [("w", _TP_WV, _TP_WV)]), ("f_str", "std::string const&", [_TP_SC])]),
    ("wide_int", [("g_wide", "std::wstring const&", [_TP_W1]), ("g_int", "int", [("n", "int", "Cint")])]),
    ("path_str", [("h_path", "std::filesystem::path const&", [_TP_P]), ("h_str", "std::string const&", [_TP_SC])]),
    ("path_c", [("i_path", "std::filesystem::path", [("p", "path", "path")]), ("i_c", "char const*", [_TP_C])]),
    ("path_void", [("j_path", "std::filesystem::path const&", [_TP_P]), ("j_void", "void*", [("q", "void*", "Ptr{Cvoid}")])]),
    ("path_int", [("k_path", "std::filesystem::path const&", [_TP_P]), ("k_int", "int", [("n", "int", "Cint")])]),
    ("path_twin", [("l_const", "std::filesystem::path const&", [_TP_P]), ("l_ref", "std::filesystem::path&, int", [("p", "path&", "Ref{path}"), ("n", "int", "Cint")])]),
    ("path_two", [("m_path", "std::filesystem::path const&", [_TP_P]), ("m_label", "tp::Label const&", [("l", "const Label&", "Ref{Label}")])]),
    ("label_c", [("n_label", "tp::Label const&", [("l", "const Label&", "Ref{Label}")]), ("n_c", "char const*", [_TP_C])]),
    ("words", [("o_views", "views", [_TP_VP]), ("o_strs", "strings", [("v", "const $_TP_VS&", "Ref{$_TP_VS}")])]),
    ("words_int", [("q_views", "views", [_TP_VP]), ("q_int", "int", [("n", "int", "Cint")])])]
const _TP_ALL = Any[_tp_fn(name, tag, "$name($d)", ps) for (name, members) in _TP_SETS for (tag, d, ps) in members]

# mangled => (name, arguments, body) of its definition.
_tp_methods(code) = Dict{String,NTuple{3,String}}(String(m[1]) => (String(m[2]), String(m[3]), String(m[4])) for m in
    eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\nfunction (\w+)\(([^\n]*?)\)(?:::[^\n]*)?\n(.*?)\nend\n"s, code))

@testset "Julia's dispatch, before and after" begin
    # Before: metadata without what the build's compiler says of text. (A `std::string&`
    # needs no such answer, and only its body changed: the sandbox below takes that part out.)
    old = _tp_methods(_tp_generate(_TP_ALL; own = _tp_own(texts = false)))
    new = _tp_methods(_tp_generate(_TP_ALL))
    tags = [String(f["mangled"]) for f in _TP_ALL]
    @test sort(collect(keys(old))) == sort(tags) == sort(collect(keys(new)))
    @test sort!([t for t in tags if occursin("CxxTexts", old[t][3])]) == ["a_ref", "b_ref", "c_ref"]
    @test all(t -> old[t][1:2] == new[t][1:2], ("a_ref", "b_ref", "c_ref"))
    # Which functions take a string now, by their own bodies.
    takes(t) = occursin("CxxTexts.text_arg(", new[t][3]) || occursin("CxxTexts.views_arg(", new[t][3])
    @test sort!(filter(takes, tags)) == ["g_wide", "k_path", "l_const", "o_views", "q_views"]
    @test sort!(filter(t -> occursin("string_inout(", new[t][3]) || occursin("text_inout(", new[t][3]), tags)) == ["a_ref", "b_ref", "c_ref", "l_ref"]
    # The rest of the bodies and signatures did not move.
    for t in ("a_const", "b_c", "c_int", "d_str", "d_wide", "e_c", "e_wide", "f_str", "f_wide", "g_int", "h_path", "h_str", "i_path", "i_c",
              "j_path", "j_void", "k_int", "m_path", "m_label", "n_label", "n_c", "o_strs", "q_int")
        @test new[t] == old[t]
    end

    # The signatures in a module; each body does to its first argument what the wrapper's does:
    # text becomes an object, or `pointer_arg` says whether the position takes it.
    function sandbox(methods; before = false)
        mod = Module()
        Core.eval(mod, :(Base.Experimental.@compiler_options compile=min optimize=0 infer=false))
        Core.eval(mod, :(const RepliBuild = $(RepliBuild)))
        for s in (:path, :Label, Symbol(_TP_W._sanitize_cpp_type_name(_TP_SV)), Symbol(_TP_W._sanitize_cpp_type_name(_TP_WV)))
            Core.eval(mod, :(struct $s; a::Csize_t; b::Ptr{UInt8}; end))
        end
        Core.eval(mod, :(is_strings(x) = x isa AbstractVector{<:AbstractString}))
        for t in tags
            (name, sig, body) = methods[t]
            arg = String(first(split(sig, "::")))
            P = t in ("a_ref", "b_ref", "c_ref") ? _tp_declared(_TP_S) : t in ("d_wide", "e_wide", "g_wide") ? _tp_declared(_TP_WS) :
                t in ("b_c", "e_c", "i_c", "n_c") ? "Cstring" : t == "c_int" ? "Ptr{Cint}" : t == "j_void" ? "Ptr{Cvoid}" :
                t in ("h_path", "j_path", "k_path", "l_const", "l_ref", "m_path") ? "Ptr{path}" : t in ("m_label", "n_label") ? "Ptr{Label}" :
                t in ("o_views", "q_views") ? _tp_declared(_TP_VV) : t == "o_strs" ? _tp_declared(_TP_VS) : ""
            ok = occursin("CxxTexts.text_arg(", body) ? "$arg isa AbstractString" :
                 occursin("CxxTexts.views_arg(", body) ? "is_strings($arg)" :
                 before && t in ("a_ref", "b_ref", "c_ref") ? "false" :
                 occursin(r"CxxTexts\.(?:string|text)_inout\(", body) ? "$arg isa Base.RefValue{<:AbstractString}" :
                 t == "o_strs" ? "is_strings($arg)" : isempty(P) || occursin("StdStrings.string_arg(", body) ? "true" : "false"
            out = !before && occursin(r"CxxTexts\.string_inout\(", body) ? "RepliBuild.CxxTexts.string_inout($arg isa Base.RefValue ? nothing : $arg, 32, \"\", \"\", true, \"\", nothing, \"f\"); " : ""
            Core.eval(mod, Meta.parse("$name($sig) = ($(out)$ok || RepliBuild.JITManager.pointer_arg($(isempty(P) ? "Ptr{Cvoid}" : P), $arg); :$t)"))
        end
        return mod
    end
    # A lasting string over characters of this file's: 16 bytes, their address and count.
    chars = Vector{UInt8}("abc")
    object = UInt[UInt(pointer(chars)), 3]
    lasting = RepliBuild.StdStrings.StdString(UInt8[], pointer(object), C_NULL, RepliBuild.StdStrings.Reader(:pointer_length, 0, 8))
    values_of(mod) = (g = n -> Base.invokelatest(getfield, mod, n); sv = g(Symbol(_TP_W._sanitize_cpp_type_name(_TP_SV)));
        held(T, name) = RepliBuild.CxxObjects.live!(RepliBuild.Owned{T}(RepliBuild.CxxObjects.Kind(name, sizeof(T), 8, false, true, true, "", "", "")));
        Pair{String,Any}["String" => "abc", "SubString" => SubString("xabcx", 2, 4), "Symbol" => :abc, "Ref{String}" => Ref("abc"),
            "Ref{SubString}" => Ref(SubString("abc", 1, 2)), "StdString" => lasting, "Vector{String}" => ["a"], "Vector{SubString}" => [SubString("a")],
            "Vector{UInt8}" => UInt8[1], "codeunits" => codeunits("ab"), "Ref{UInt8}" => Ref(0x01), "Ref of bytes" => Ref(ntuple(_ -> 0x00, 32)),
            "Ptr{UInt8}" => Ptr{UInt8}(8), "Ptr{Cvoid}" => Ptr{Cvoid}(8), "Cstring" => reinterpret(Cstring, Ptr{UInt8}(8)), "Ptr{path}" => Ptr{g(:path)}(8),
            "Int" => 3, "Float64" => 2.5, "nothing" => nothing, "Ref{Cint}" => Ref(Cint(1)), "Vector{Cint}" => Cint[1], "Vector{view}" => sv[],
            "a path" => held(g(:path), "path"), "a Label" => held(g(:Label), "Label"), "a wstring" => held(NTuple{32,UInt8}, _TP_WS),
            "Ref of a path" => Ref(held(g(:path), "path")), "a path's struct" => g(:path)(0, C_NULL)])
    function call(f, args)
        try
            return Base.invokelatest(f, args...)
        catch e
            e isa Union{MethodError, ArgumentError} || rethrow()
            e isa MethodError && e.f === f && return occursin("ambiguous", sprint(showerror, e)) ? :AMBIGUOUS : :NONE
            return :REFUSED
        end
    end
    (m_old, m_new) = (sandbox(old; before = true), sandbox(new))
    (v_old, v_new) = (values_of(m_old), values_of(m_new))
    moved = Dict{Tuple{String,String},Tuple{Symbol,Symbol}}()
    compared = 0
    for (name, members) in _TP_SETS, n in unique(length(m[3]) for m in members), (o, w) in zip(v_old, v_new)
        extra = n == 2 ? (Cint(1),) : ()
        a = GC.@preserve chars object call(Base.invokelatest(getfield, m_old, Symbol(name)), (o[2], extra...))
        b = GC.@preserve chars object call(Base.invokelatest(getfield, m_new, Symbol(name)), (w[2], extra...))
        compared += 1
        a == b || (moved[(name * (n == 2 ? "/2" : ""), o[1])] = (a, b))
    end
    @test compared == length(v_old) * (length(_TP_SETS) + 1) > 400
    # Every call that changed was an error before, and reaches the function that takes it now.
    @test all(m -> m[1] in (:NONE, :REFUSED), values(moved))
    @test Dict(k => v[2] for (k, v) in moved) == Dict(
        ("ref_const", "Ref{String}") => :a_ref, ("ref_const", "Ref{SubString}") => :a_ref,
        ("ref_c", "Ref{String}") => :b_ref, ("ref_c", "Ref{SubString}") => :b_ref,
        ("ref_int", "Ref{String}") => :c_ref, ("ref_int", "Ref{SubString}") => :c_ref,
        ("wide_int", "String") => :g_wide, ("wide_int", "SubString") => :g_wide, ("wide_int", "StdString") => :g_wide,
        ("path_int", "String") => :k_path, ("path_int", "SubString") => :k_path, ("path_int", "StdString") => :k_path,
        ("path_twin", "String") => :l_const, ("path_twin", "SubString") => :l_const, ("path_twin", "StdString") => :l_const,
        ("path_twin/2", "Ref{String}") => :l_ref, ("path_twin/2", "Ref{SubString}") => :l_ref,
        ("words_int", "Vector{String}") => :q_views, ("words_int", "Vector{SubString}") => :q_views)
    # Where a sibling took the string, it still does.
    now(name, x) = GC.@preserve chars object call(Base.invokelatest(getfield, m_new, Symbol(name)), (x,))
    @test [now(n, "abc") for n in ("ref_const", "ref_c", "wide_str", "wide_c", "wide_view", "path_str", "path_c", "label_c")] ==
          [:a_const, :b_c, :d_str, :e_c, :f_str, :h_str, :i_c, :n_c]
    @test now("words", ["a"]) === :o_strs && now("words", [SubString("a")]) === :o_strs
    # Two types of text beside each other: C++ would not choose, and neither takes one.
    @test now("path_two", "abc") === :NONE

    # One type read by one overload and written by the other, told apart by nothing else: both
    # stay the one signature they were.
    twins = Any[_tp_fn("same", "t_const", "same(p const&)", [_TP_P]), _tp_fn("same", "t_ref", "same(p&)", [("p", "path&", "Ref{path}")])]
    at(p) = (form = occursin("const", p["c_type"]) ? "AbstractString" : _TP_W._STRING_REF, key = "path", plan = nothing, out = nothing)
    @test isempty(_TP_W._text_positions(twins, Set{String}(), at, (_, _, _) -> false))
    @test length(_TP_W._text_positions(twins[1:1], Set{String}(), at, (_, _, _) -> false)) == 1

    # What the rule is for: with nothing refused, a string has two methods to go to.
    bad = _TP_W._text_positions(_TP_ALL, Set{String}(), p -> occursin("path", p["c_type"]) ?
        (form = "AbstractString", key = "path", plan = nothing, out = nothing) : nothing, (_, _, _) -> false)
    good = _TP_W._text_positions(_TP_ALL, Set{String}(), p -> occursin("path", p["c_type"]) ?
        (form = "AbstractString", key = "path", plan = nothing, out = nothing) : nothing, (p, _, _) -> p["c_type"] == _TP_SC[2])
    @test haskey(bad, ("h_path", 1)) && !haskey(good, ("h_path", 1)) && haskey(good, ("k_path", 1))
end

@testset "the wrapper's text" begin
    fns = Any[
        _tp_fn("cross", "_Z5cross", "cross(std::string&, std::string&)", [("a", "$_TP_S&", "Ref{$_TP_S}"), ("b", "$_TP_S&", "Ref{$_TP_S}")]; ret = ("void", "Cvoid")),
        _tp_fn("swap_out", "_Z4swap", "swap_out(std::string&)", [_TP_SR]; ret = (_TP_S, "Any")),
        merge(_tp_fn("_rb_new_Label", "_ZN15replibuild_new2n0E", "_rb_new_Label(std::string&)", [_TP_SR]; ret = ("Label*", "Ptr{Label}")),
              Dict{String,Any}("heap_constructor" => Dict{String,Any}("of" => "_ZN2tp5LabelC4ERSs", "omitted" => 0, "class" => "Label"))),
        _tp_fn("wtwice", "_Z6wtwice", "wtwice(std::wstring)", [("s", _TP_WS, "Any")]; ret = (_TP_WS, "Any")),
        _tp_fn("wkept", "_Z5wkept", "wkept()", Any[]; ret = ("const $_TP_WS&", "Ptr{Cvoid}")),
        _tp_fn("pext", "_Z4pext", "pext(std::filesystem::path)", [("p", "path", "path")]; ret = ("path", "path")),
        _tp_fn("label_twice", "_Z6ltwice", "label_twice(tp::Label const&)", [("l", "const Label&", "Ref{Label}")]; ret = ("Label", "Label")),
        _tp_fn("words", "_Z5words", "words(std::string const&)", [_TP_SC]; ret = (_TP_VV, "Any")),
        _tp_fn("total", "_Z5total", "total(views)", [_TP_VP])]
    code = _tp_generate(fns)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)
    body(name) = (m = match(Regex("\nfunction $name\\([^\n]*\n(.*?)\nend\n", "s"), code); m === nothing ? "" : String(m[1]))
    head(name) = (m = match(Regex("\nfunction ($name\\([^\n]*)\n"), code); m === nothing ? "" : String(m[1]))
    # Copied in, called, written back when the call returned, and ended either way.
    @test startswith(strip(split(body("cross"), '\n')[2]), "RepliBuild.CxxTexts.distinct_refs(a, b)")
    @test occursin(r"\(try RepliBuild\.CxxTexts\.written!\(_rb_u2, RepliBuild\.CxxTexts\.written!\(_rb_u1, GC\.@preserve _rb_u1 _rb_u2 .*finally RepliBuild\.CxxTexts\.settle!\(_rb_u1\); RepliBuild\.CxxTexts\.settle!\(_rb_u2\) end\)", body("cross"))
    @test occursin("RepliBuild.CxxTexts.kept_ref(s, \"_rb_new_Label\", \"Texts.std_string\")", body("_rb_new_Label")) && count("kept_ref(", code) == 1
    # A returned object is a Julia value before the write-back.
    @test occursin(r"written!\(_rb_u1, GC\.@preserve _rb_u1 \(.*; RepliBuild\.StdStrings\.take_string!\(_rb_ret, ", body("swap_out"))
    # A returned handle nothing read is a String, with the object beside it.
    for (name, T) in (("wtwice", "NTuple{32, UInt8}"), ("pext", "path"))
        @test endswith(head(name), "::String") && occursin("RepliBuild.CxxTexts.take!(_RB_TXT_", body(name))
        @test occursin("RepliBuild.CxxObjects.born!(_rb_ret)", body(name * "_held")) && occursin("slot($T, ", body(name * "_held"))
        @test occursin(Regex("^export .*\\b$(name)_held\\b", "m"), code)
    end
    @test endswith(head("wkept"), "::String") && occursin("RepliBuild.CxxTexts.read(_RB_TXT_2, ptr)", body("wkept")) && !isempty(body("wkept_ptr"))
    # A class of the library's still comes back as itself: its own functions read it.
    @test occursin("born!", body("label_twice")) && !endswith(head("label_twice"), "::String") && isempty(body("label_twice_held"))
    # By value the call takes the temporary the wrapper made.
    @test occursin("RepliBuild.CxxTexts.taken(_rb_u1)", body("wtwice")) && occursin("RepliBuild.CxxTexts.taken(_rb_u1)", body("pext"))
    # Views into an argument are read before it ends.
    @test endswith(head("words"), "::Vector{String}")
    @test occursin(r"\(try GC\.@preserve _rb_s1 \(.*RepliBuild\.CxxTexts\.strings\(_RB_TXTS_30, .*\)\) finally RepliBuild\.StdStrings\.release!\(_rb_s1\) end\)", body("words"))
    @test occursin("GC.@preserve _rb_a1 _rb_e1 ", body("total"))
    # The makers, not exported, and the constants the text names.
    for m in ("std_wstring", "std_u16string", "std_filesystem_path", "make_Label")
        @test occursin("\n$m(text::AbstractString) = RepliBuild.CxxTexts.lasting(", code) && !occursin(Regex("^export .*\\b$m\\b", "m"), code)
    end
    @test !occursin("std_wstring_view", code) && occursin("\nconst _RB_TXTS_30 = RepliBuild.CxxTexts.Views(", code)
    # Two makers of one name: the second steps aside.
    plans = Dict{String,Any}(_TP_WS => _TP_W._text_type_plan(_TP_WS, _tp_entry(2, 32, 4), _TP_NONE, _TP_ABI))
    @test [m.name for m in _TP_W._text_makers(plans, ["std_wstring"])] == ["make_std_wstring"]

    # A library built before the build asked: nothing here, but for `std::string&`.
    before = _tp_generate(fns[4:end]; own = _tp_own(texts = false))
    @test !occursin("CxxTexts", before) && !occursin("std_wstring", before) && occursin("function wtwice(", before)
    # ...and one of a convention this runtime does not serve is refused by name.
    p = _TP_W._text_type_plan("path", _tp_entry(1, 40, 1; version = 9), _TP_NONE, _TP_ABI)
    @test p isa String && occursin("follow convention 9", p) && occursin("RepliBuild.build again", p)
end
