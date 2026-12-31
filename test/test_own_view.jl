# test/test_own_view.jl — the members of a library's own view of characters (2026-12-31).
# Toolchain-free: synthetic metadata through the generator, and the runtime on Julia memory.
#
# A class the build's compiler said is a view of characters (the metadata's
# `ownership.views`: built from a pointer and a count, `data()` and `size()`, nothing owned)
# is wrapped as a class too, and two of its own members were read as any class's:
#
#   * `data()`, `begin()`, `end()` and `c_str()` return a `const char*` with no terminator
#     behind it, and were read as a C string, past the view's end. They are read to the end
#     the view itself gives (`_view_characters_plan`, `StdStrings.view_characters`).
#   * Its constructors and its assignment keep the address of what they are given, and were
#     given a `std::string` that ended with the call. A Julia string is refused there
#     (`_view_keeping`, `StdStrings.kept_by_view`), and so is a string passed to a
#     `const char*` as a copy (`kept_characters`).
#
# The evidence is the compiler's entry alone: with none, or for another class, the wrapper is
# byte for byte what it was. The live calls are devtests' test_own_view_live.jl.

using Test
using RepliBuild

const _OV_W = RepliBuild.Wrapper
const _OV_SS = RepliBuild.StdStrings
const _OV_C1 = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC1EPKcmRKS3_"
const _OV_D1 = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED1Ev"
const _OV_STR = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _OV_S = "RKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"
_ov_leaf(path, ct, off; size = 8) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => size)
const _OV_LAYOUT = Dict{String,Any}("char_type" => "char",
    "destructor" => replace(_OV_D1, "D1Ev" => "D4Ev"),
    "constructor" => replace(_OV_C1, "C1E" => "C4E"), "constructor_allocator" => true,
    "leaves" => Any[_ov_leaf("_M_dataplus._M_p", "char*", 0), _ov_leaf("_M_string_length", "size_t", 8),
                    _ov_leaf("_anon1._M_local_buf", "char[16]", 16; size = 16)])

_ov_row(sym) = Dict{String,Any}("symbol" => sym, "accessibility" => "public", "deleted" => false, "artificial" => false)
_ov_class(c) = Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "scope" => "ov",
    "constructors" => Any[_ov_row("_ZN2ov5$(c)C4EPKcm")],
    "methods" => Any[_ov_row("_ZNK2ov5$(c)4dataEv"), _ov_row("_ZNK2ov5$(c)4sizeEv")])
const _OV_ABI = Dict{String,Any}(
    _OV_STR => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => _OV_LAYOUT),
    "Slice" => _ov_class("Slice"), "Other" => _ov_class("Other"))
_ov_struct() = Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => "ov", "scopes" => Any["ov"], "members" => Any[
    Dict{String,Any}("name" => "p_", "c_type" => "const char*", "julia_type" => "Ptr{UInt8}", "offset" => "0x0", "size" => 8),
    Dict{String,Any}("name" => "n_", "c_type" => "size_t", "julia_type" => "Csize_t", "offset" => "0x8", "size" => 8)])
const _OV_STRUCTS = Dict{String,Any}("Slice" => _ov_struct(), "Other" => _ov_struct())

_ov_p(n, c, j) = Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j)
_ov_s(n = "s") = _ov_p(n, "const $(_OV_STR)&", "Ref{$(_OV_STR)}")
function _ov_fn(cls, name, sym, params = Any[]; ret = ("void", "Cvoid"), quiet = false, kw...)
    d = Dict{String,Any}("name" => name, "mangled" => sym, "demangled" => "ov::$cls::$name", "class" => "ov::$cls",
        "is_method" => true, "is_vararg" => false, "has_object_pointer" => true,
        "parameters" => Any[_ov_p("this", "$cls*", "Ptr{$cls}"), params...],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
    quiet && (d["is_noexcept"] = true; d["nounwind"] = true)
    foreach(((k, v),) -> d[string(k)] = v, kw)
    return d
end
const _OV_CS = ("const char*", "Cstring")
_ov_members(c) = Any[
    _ov_fn(c, "data", "_ZNK2ov5$(c)4dataEv"; ret = _OV_CS),
    _ov_fn(c, "begin", "_ZNK2ov5$(c)5beginEv"; ret = _OV_CS, quiet = true),
    _ov_fn(c, "end", "_ZNK2ov5$(c)3endEv"; ret = _OV_CS, quiet = true),
    _ov_fn(c, "c_str", "_ZNK2ov5$(c)5c_strEv"; ret = _OV_CS),
    _ov_fn(c, "kind", "_ZNK2ov5$(c)4kindEv"; ret = _OV_CS),
    _ov_fn(c, "find", "_ZNK2ov5$(c)4findEc", [_ov_p("c", "char", "Cchar")]; ret = _OV_CS),
    _ov_fn(c, c, "_ZN2ov5$(c)C1EPKcm", [_ov_p("p", "const char*", "Ptr{UInt8}"), _ov_p("n", "size_t", "Csize_t")]; quiet = true),
    _ov_fn(c, c, "_ZN2ov5$(c)C1E$(_OV_S)", [_ov_s()]),
    _ov_fn(c, "assign", "_ZN2ov5$(c)6assignE$(_OV_S)", [_ov_s()]),
    _ov_fn(c, "operator=", "_ZN2ov5$(c)aSE$(_OV_S)", [_ov_s()]),
    _ov_fn(c, "consume", "_ZN2ov5$(c)7consumeE$(_OV_S)", [_ov_s()]; ret = ("bool", "Bool")),
    _ov_fn(c, "starts_with", "_ZNK2ov5$(c)11starts_withE$(_OV_S)", [_ov_s()]; ret = ("bool", "Bool"))]
_ov_free(n, sym, c, j) = Dict{String,Any}("name" => n, "mangled" => sym, "demangled" => "ov::$n", "class" => "", "is_method" => false,
    "is_vararg" => false, "parameters" => Any[_ov_p("s", c, j)], "return_type" => Dict{String,Any}("c_type" => "size_t", "julia_type" => "Csize_t"))
const _OV_FNS = Any[_ov_members("Slice")..., _ov_members("Other")...,
                    _ov_free("length", "_ZN2ov6lengthERKNS_5SliceE", "const Slice&", "Ref{Slice}")]
const _OV_VIEWS = Dict{String,Any}("Slice" => Dict{String,Any}("size" => 16, "align" => 8, "version" => 2,
    "symbol" => "replibuild_own_view_3", "read_symbol" => "replibuild_own_viewread_3"))

const _OV_DIR = mktempdir()
write(joinpath(_OV_DIR, "replibuild.toml"), """
[project]
name = "ov"
root = "$(escape_string(_OV_DIR))"
[wrap]
language = "cpp"
[types]
strictness = "warn"
allow_unknown_structs = true
[cache]
enabled = false
""")
const _OV_CFG = RepliBuild.ConfigurationManager.load_config(joinpath(_OV_DIR, "replibuild.toml"))
const _OV_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))
function _ov_gen(views)
    own = Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[])
    views === nothing || (own["views"] = views)
    meta = Dict{String,Any}("functions" => deepcopy(_OV_FNS), "globals" => Dict{String,Any}(),
        "struct_definitions" => deepcopy(_OV_STRUCTS), "record_abi" => deepcopy(_OV_ABI), "ownership" => own)
    res = redirect_stdout(devnull) do
        Base.invokelatest(_OV_W.generate_introspective_module_cpp, _OV_CFG, _OV_LIB, meta, "Ov", _OV_W.create_type_registry(_OV_CFG), true)
    end
    return res isa Tuple ? String(first(res)) : String(res)
end
# The bodies of every method of `f`, one text.
_ov_body(code, f) = join((m.match for m in eachmatch(Regex("\\nfunction $f\\(.*?\\nend\\n", "s"), code)))
_ov_kept(code, f) = [String(m.captures[1]) for m in eachmatch(r"StdStrings\.(kept_\w+)\(", _ov_body(code, f))]

# What the build's reader does, for a view that is a pointer and a count.
function _ov_reader(o::Ptr{Cvoid}, p::Ptr{Ptr{UInt8}}, n::Ptr{Csize_t})::Cint
    v = unsafe_load(Ptr{Tuple{Ptr{UInt8},Csize_t}}(o))
    unsafe_store!(p, v[1]); unsafe_store!(n, v[2])
    return Cint(0)
end

@testset "The members of a library's own view of characters" begin

@testset "which functions, by the compiler's entry" begin
    chars(f; own_views = _OV_VIEWS) = _OV_W._view_characters_plan(f, _OV_STRUCTS, _OV_ABI; own_views)
    keeping(f; own_views = _OV_VIEWS) = _OV_W._view_keeping(f, _OV_STRUCTS, _OV_ABI; own_views)
    by(c) = Dict(f["mangled"] => f for f in _ov_members(c))
    named(ok) = sort!([f["name"] for f in _ov_members("Slice") if ok(f) !== nothing])
    @test named(chars) == ["begin", "c_str", "data", "end"]
    @test named(keeping) == ["Slice", "Slice", "assign", "operator="]
    data = by("Slice")["_ZNK2ov5Slice4dataEv"]
    @test chars(data) == (key = "Slice", symbol = "replibuild_own_viewread_3")
    # A class that only looks like one, no entry at all, and a free function: neither.
    @test all(f -> chars(f) === nothing && keeping(f) === nothing, _ov_members("Other"))
    @test all(f -> chars(f; own_views = Dict{String,Any}()) === nothing && keeping(f; own_views = Dict{String,Any}()) === nothing, _ov_members("Slice"))
    @test chars(last(_OV_FNS)) === nothing && keeping(last(_OV_FNS)) === nothing
    # A library with the builder alone (convention 1) has no reader.
    @test chars(data; own_views = Dict{String,Any}("Slice" => Dict{String,Any}("size" => 16, "symbol" => "b"))) === nothing
    # A static member, one that is no text, one with a parameter.
    @test chars(merge(data, Dict{String,Any}("has_object_pointer" => false))) === nothing
    @test chars(merge(data, Dict{String,Any}("return_type" => Dict{String,Any}("c_type" => "const signed char*", "julia_type" => "Ptr{Int8}")))) === nothing
    @test chars(_ov_fn("Slice", "data", "_ZNK2ov5Slice4dataEi", [_ov_p("i", "int", "Cint")]; ret = _OV_CS)) === nothing
    # A constructor inherited, and a call with default arguments left out, go by their class.
    @test keeping(_ov_fn("Slice", "Slice", "_ZN12replibuild_default2d3EPN2ov5SliceE", [_ov_s()];
                         default_arguments = Dict{String,Any}("of" => "_ZN2ov5SliceC4E", "omitted" => 1))) == "Slice"
end

code = _ov_gen(_OV_VIEWS)
old = _ov_gen(nothing)
@testset "the wrapper parses" begin
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)
end

@testset "characters are read to the view's end" begin
    for f in ("data", "begin", "end", "c_str")
        b = _ov_body(code, "ov_Slice_$f")
        @test occursin("::Union{String,Nothing}", b) && occursin("ptr == C_NULL && return nothing", b)
        @test occursin("s = RepliBuild.StdStrings.view_characters(ptr, RepliBuild.JITManager.pointer_arg(Ptr{Slice}, this), LIBRARY_PATH, " *
                       "\"replibuild_own_viewread_3\", \"ov_Slice_$f\")", b)
        @test occursin("[Tier 2]", b)                      # noexcept or not
        p = _ov_body(code, "ov_Slice_$(f)_ptr")
        @test occursin("::Cstring", p) && !occursin("view_characters", p)
    end
    for f in ("ov_Slice_kind", "ov_Slice_find", "ov_Other_data", "ov_Other_begin")
        @test occursin("unsafe_string(ptr)", _ov_body(code, f)) && _ov_body(code, f) == _ov_body(old, f)
    end
    # What the caller frees is a C string, whoever returns it.
    owned = _OV_W._cstring_wrapper_pair("f", "this::Any", "    ptr = g()", "    return g()", "free"; text = "read(ptr)")
    @test occursin("s = read(ptr)\n    libc_free(ptr)", owned)
    @test _OV_W._cstring_wrapper_pair("f", "x::Any", "    ptr = g()", "    return g()", "") ==
          _OV_W._cstring_wrapper_pair("f", "x::Any", "    ptr = g()", "    return g()", ""; text = "unsafe_string(ptr)")
end

@testset "what a view keeps is not made for the call" begin
    @test _ov_kept(code, "ov_Slice_Slice") == ["kept_characters", "kept_by_view"]
    @test _ov_kept(code, "ov_Slice_assign") == ["kept_by_view"] == _ov_kept(code, "ov_Slice_operatorassign")
    b = _ov_body(code, "ov_Slice_assign")
    @test occursin("StdStrings.kept_by_view(s, \"ov_Slice_assign\", \"Ov.std_string\", \"Slice\")", b)
    @test findfirst("kept_by_view", b) < findfirst("string_arg", b)          # before anything is built
    @test occursin("s::$(_OV_W._STD_STRING_PARAM)", b)                       # the signature is what it was
    # The members that read the string, and the class that is no view, take one.
    for f in ("ov_Slice_consume", "ov_Slice_starts_with", "ov_Other_Other", "ov_Other_assign", "ov_Other_operatorassign")
        @test occursin("string_arg(s, ", _ov_body(code, f)) && isempty(_ov_kept(code, f))
        @test _ov_body(code, f) == _ov_body(old, f) != ""
    end
    # A view taken for the length of a call is built over the Julia string, as it was.
    @test occursin("StdStrings.view_arg(s, 16, LIBRARY_PATH, \"replibuild_own_view_3\"", _ov_body(code, "length")) && isempty(_ov_kept(code, "length"))
end

@testset "metadata from before wraps as it did" begin
    @test !occursin(r"view_characters|kept_by_view|kept_characters", old)
    @test occursin("s = unsafe_string(ptr)", _ov_body(old, "ov_Slice_data"))
end

@testset "the runtime: from the pointer to the view's end" begin
    reader = @cfunction(_ov_reader, Cint, (Ptr{Cvoid}, Ptr{Ptr{UInt8}}, Ptr{Csize_t}))
    s = "ab\0cd and more"
    other = "another"
    read(p, n) = (v = Ref((pointer(s) + 1, Csize_t(n))); GC.@preserve v s other _OV_SS.view_characters(
        Cstring(p), (ptr = Base.unsafe_convert(Ptr{Cvoid}, v),), reader, "f"))
    GC.@preserve s other begin
        @test read(pointer(s) + 1, 4) == "b\0cd"
        @test read(pointer(s) + 3, 4) == "cd"               # a pointer into it
        @test read(pointer(s) + 5, 4) == ""                 # its end
        @test read(pointer(s) + 1, 0) == ""
        @test read(pointer(other), 4) == "another"          # not into it: a C string of its own
        @test read(pointer(s), 4) == "ab"                   # before it, too
    end
    lib = Base.Libc.Libdl.dlpath(Base.Libc.Libdl.dlopen(Base.libllvm_path()))
    @test_throws "not from the same build" _OV_SS.view_characters(Cstring(C_NULL), (ptr = C_NULL,), lib, "no_such", "f")
end

@testset "the runtime: what is refused" begin
    err(f) = try f(); nothing catch e; e end
    e = err(() -> _OV_SS.kept_by_view("text", "M_Slice", "M.std_string", "ns::Slice"))
    @test e isa ArgumentError
    @test all(t -> occursin(t, e.msg), ("M_Slice keeps the address", "`ns::Slice` is a view", "`String`", "s = M.std_string(text)", "takes the Julia string itself"))
    @test err(() -> _OV_SS.kept_by_view(SubString("text", 2), "f", "m", "V")) isa ArgumentError
    @test _OV_SS.kept_by_view(C_NULL, "f", "m", "V") === C_NULL
    # Characters: a String's are the caller's; a copy's are nobody's.
    s = "text"
    @test _OV_SS.kept_characters(s, "f", "V") === s && _OV_SS.kept_characters(pointer(s), "f", "V") === pointer(s)
    @test _OV_SS.kept_characters(codeunits(s), "f", "V") === codeunits(s) && _OV_SS.kept_characters(:sym, "f", "V") === :sym
    e = err(() -> _OV_SS.kept_characters(SubString(s, 2), "f", "V"))
    @test e isa ArgumentError && occursin("`SubString` is passed there as a copy", e.msg) && occursin("s = String(text)", e.msg)
end

@testset "negative check: with the two questions neutered the members are what they were" begin
    src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "ViewsCpp.jl"), String)
    names = ("_view_characters_plan", "_view_keeping")
    foreach(n -> Core.eval(_OV_W, :($(Symbol(n))(func, structs, record_abi; own_views) = nothing)), names)
    neutered = try _ov_gen(_OV_VIEWS) finally
        foreach(n -> Base.include_string(_OV_W, String(match(Regex("\\nfunction $n\\(.*?\\nend\\n", "s"), src).match)), names)
    end
    for f in ("data", "end", "Slice", "assign", "operatorassign")
        @test _ov_body(neutered, "ov_Slice_$f") == _ov_body(old, "ov_Slice_$f") != _ov_body(code, "ov_Slice_$f")
    end
    @test Base.invokelatest(_OV_W._view_keeping, _ov_members("Slice")[8], _OV_STRUCTS, _OV_ABI; own_views = _OV_VIEWS) == "Slice"
end

end
