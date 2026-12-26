#!/usr/bin/env julia
# test/test_string_beside_char_pointer.jl — a `const char*` overload and a
# `std::string` overload at one position (2026-12-19).
#
# Where an overload set disagrees on a position (an enum, an integer beside a
# `const char*`), the `const char*` position is typed strictly,
# `_CHAR_POINTER_UNION`, which names `AbstractString` as the `std::string`
# spelling (`_STD_STRING_PARAM`) does, and neither method is more specific for
# a `String`: jsoncpp's `Value(p, "text")` was a `MethodError` (ambiguous)
# between `Value(const char*)` and `Value(const String&)`. A string now goes
# to the `std::string` overload, as it does where the `const char*` position
# is `::Any`: `_string_beside_char_pointer` gives the `const char*` method
# `_CHAR_POINTER_BYTES` there, and only where the two methods are otherwise
# the same, so no call that reached a function before reaches another.
#
# No toolchain: the rule on synthetic chunks, Julia's own dispatch over them
# before and after, then the C++ generator on synthetic metadata. The live
# calls are devtests' test_overload_dispatch_live.jl.
#
# Negative check: make `_string_beside_char_pointer` return an empty list
# without changing its argument (`(chunk_lists) -> NTuple{3,String}[]`, the
# same signature): "the rule on chunks", "Julia's dispatch, before and after"
# and "the C++ generator" fail at their first assertion about a narrowed
# method.

using Test
using Libdl
using RepliBuild

const _SB_W = RepliBuild.Wrapper
const _SB_CU = _SB_W._CHAR_POINTER_UNION
const _SB_STD = _SB_W._STD_STRING_PARAM
const _SB_BYTES = _SB_W._CHAR_POINTER_BYTES
const _SB_STD_FACING = _SB_W._untyped_pointer_dropped(_SB_STD)

# One chunk as the C++ generator writes one: a docstring whose first line is
# the signature, and a definition whose body says which overload ran.
function _sb_chunk(name, tag, args; ret = "Cint")
    sig = join(("$(n)::$(t)" for (n, t) in args), ", ")
    return "\"\"\"\n    $(name)($(sig)) -> $(ret)\n\nWrapper for `$(tag)`\n\n# Metadata\n" *
           "- Mangled symbol: `$(tag)`\n\"\"\"\nfunction $(name)($(sig))\n    return :$(tag)\nend\n\n"
end

# The shapes, each a set of overloads of one name: `(name, [(tag, args)...])`.
const _SB_SETS = [
    # jsoncpp's `Value`: an enum beside both text overloads. Fires.
    ("table", [("t_kind", [("this", "Any"), ("k", "Kind")]),
               ("t_char", [("this", "Any"), ("name", _SB_CU)]),
               ("t_std", [("this", "Any"), ("name", _SB_STD)])]),
    # The same where another overload's receiver faces the string. Fires.
    ("facing", [("f_char", [("s", _SB_CU)]), ("f_kind", [("k", "Kind")]),
                ("f_std", [("s", _SB_STD_FACING)])]),
    # A view beside both (jsoncpp's `operator[]` with a strict position): the
    # view takes no string there already. Fires.
    ("viewed", [("v_char", [("this", "Any"), ("key", _SB_CU)]), ("v_std", [("this", "Any"), ("key", _SB_STD)]),
                ("v_view", [("this", "Any"), ("key", "string_view")]), ("v_int", [("this", "Any"), ("key", "Cint")])]),
    # Two spellings of one width elsewhere are one type (`_concrete_sig_type`). Fires.
    ("width", [("w_char", [("s", _SB_CU), ("n", "Cint")]), ("w_std", [("s", _SB_STD), ("n", "Int32")]),
               ("w_kind", [("k", "Kind"), ("n", "Cint")])]),
    # Told apart by another position: with an integer the string reaches the
    # `const char*` one today. Untouched.
    ("pick", [("p_kind", [("k", "Kind"), ("n", "Integer")]), ("p_char", [("s", _SB_CU), ("n", "Integer")]),
              ("p_std", [("s", _SB_STD), ("x", "Cdouble")])]),
    # Both applicable for a string and an `Int32`, told apart by the second
    # position (the second is more specific there). Untouched.
    ("overlap", [("o_char", [("s", _SB_CU), ("n", "Integer")]), ("o_std", [("s", _SB_STD), ("n", "Cint")]),
                 ("o_kind", [("k", "Kind"), ("n", "Integer")])]),
    # Two text positions: a `Cstring` beside a string reaches the
    # `const char*` one today. Untouched.
    ("two", [("two_char", [("a", _SB_CU), ("b", _SB_CU)]), ("two_std", [("a", _SB_STD), ("b", _SB_STD)]),
             ("two_kind", [("a", "Kind"), ("b", "Kind")])]),
    # A `std::string` the wrapper does not build: its position is not the
    # string spelling, and the `const char*` one keeps taking strings. Untouched.
    ("unbuilt", [("u_char", [("this", "Any"), ("s", _SB_CU)]), ("u_ref", [("this", "Any"), ("s", "Ref{basic_string_char}")]),
                 ("u_kind", [("this", "Any"), ("k", "Kind")])]),
    # No `std::string` overload at all. Untouched.
    ("plain", [("pl_char", [("s", _SB_CU)]), ("pl_kind", [("k", "Kind")])]),
]
const _SB_FIRES = Dict("t_char" => 2, "f_char" => 1, "v_char" => 2, "w_char" => 1)

_sb_chunks() = [_sb_chunk(name, tag, args) for (name, members) in _SB_SETS for (tag, args) in members]

# A module the chunks are evaluated in, with what they name.
function _sb_module(chunks)
    mod = Module()
    Core.eval(mod, :(module STLWrappers; struct CppString end; end))
    Core.eval(mod, :(const RepliBuild = $(mod)))
    Core.eval(mod, :(primitive type Kind 32 end))
    Core.eval(mod, :(struct string_view; p::Ptr{UInt8}; n::Csize_t; end))
    Core.eval(mod, :(struct basic_string_char; b::NTuple{32,UInt8}; end))
    Base.include_string(mod, join(chunks))
    return mod
end

# A value of each kind a caller passes.
function _sb_values(mod)
    s = "abc"
    return Any["abc", SubString("xabcx", 2, 4), reinterpret(Cstring, Ptr{UInt8}(8)), Ptr{UInt8}(8), Ptr{Int8}(8),
               UInt8[0x61, 0x00], mod.STLWrappers.CppString(), Ptr{Cvoid}(8), reinterpret(mod.Kind, UInt32(1)),
               Int(3), Int32(3), 2.5, mod.string_view(Ptr{UInt8}(8), 3), Ref(mod.basic_string_char(ntuple(_ -> 0x00, 32)))]
end

# What a call does: the overload that ran, or how it failed.
function _sb_call(f, args)
    try
        return Base.invokelatest(f, args...)
    catch e
        e isa MethodError || rethrow()
        return occursin("ambiguous", sprint(showerror, e)) ? :AMBIGUOUS : :NONE
    end
end

@testset "a const char* overload beside a std::string one" begin

@testset "the rule on chunks" begin
    chunks = _sb_chunks()
    before = copy(chunks)
    changed = _SB_W._string_beside_char_pointer([String[], chunks])
    # One change per method that fires, at its position.
    @test sort!([(c[1], parse(Int, c[2])) for c in changed]) ==
          sort!([("table", 2), ("facing", 1), ("viewed", 2), ("width", 1)])
    checked = 0
    for (i, (name, tag)) in enumerate([(n, t) for (n, ms) in _SB_SETS for (t, _) in ms])
        if haskey(_SB_FIRES, tag)
            # The definition and its docstring's signature line, and nothing else.
            a = split(before[i], '\n'); b = split(chunks[i], '\n')
            @test length(a) == length(b)
            differ = [k for k in eachindex(a) if a[k] != b[k]]
            @test length(differ) == 2
            @test all(k -> replace(b[k], _SB_BYTES => _SB_CU) == a[k], differ)
            @test count(l -> occursin(_SB_BYTES, l), b) == 2
            checked += 1
        else
            @test chunks[i] == before[i]
        end
    end
    @test checked == length(_SB_FIRES)
    # Run again on what it wrote: nothing more to change.
    again = copy(chunks)
    @test isempty(_SB_W._string_beside_char_pointer([again]))
    @test again == chunks
    # The chunks may be split over several lists (the struct section and the
    # function section): the methods of one name are read together.
    t = [_sb_chunk("table", tag, args) for (tag, args) in _SB_SETS[1][2]]
    lists = [t[1:1], t[2:3]]
    @test length(_SB_W._string_beside_char_pointer(lists)) == 1
    @test occursin("name::$(_SB_BYTES)", lists[2][1]) && lists[2][2] == t[3]
    # A definition with keyword arguments is not one the loop writes: left alone.
    kw = [replace(t[2], "name::$(_SB_CU))" => "name::$(_SB_CU); flag = false)"), t[3]]
    @test isempty(_SB_W._string_beside_char_pointer([kw]))
end

@testset "Julia's dispatch, before and after" begin
    chunks = _sb_chunks()
    old = _sb_module(chunks)
    _SB_W._string_beside_char_pointer([chunks])
    new = _sb_module(chunks)
    vals_old = _sb_values(old)
    vals_new = _sb_values(new)
    compared = 0
    moved = Tuple{String,Vector{String},Symbol,Symbol}[]
    for (name, members) in _SB_SETS
        n = length(first(members)[2])
        for idx in Iterators.product(ntuple(_ -> eachindex(vals_old), n)...)
            a = _sb_call(getfield(old, Symbol(name)), Any[vals_old[k] for k in idx])
            b = _sb_call(getfield(new, Symbol(name)), Any[vals_new[k] for k in idx])
            compared += 1
            a == b || push!(moved, (name, [string(typeof(vals_old[k])) for k in idx], a, b))
        end
    end
    @test compared == sum(length(_sb_values(old))^length(first(ms)[2]) for (_, ms) in _SB_SETS)
    # Every call that changed was an ambiguity, and reaches the `std::string`
    # overload now; the argument at the position is a string.
    @test !isempty(moved)
    @test all(m -> m[3] === :AMBIGUOUS, moved)
    @test all(m -> m[4] in (:t_std, :f_std, :v_std, :w_std), moved)
    @test all(m -> m[1] in ("table", "facing", "viewed", "width"), moved)
    @test all(m -> any(t -> t in ("String", "SubString{String}"), m[2]), moved)
    # The calls the issue is about.
    @test _sb_call(old.table, Any[Ptr{Cvoid}(8), "abc"]) === :AMBIGUOUS
    @test _sb_call(new.table, Any[Ptr{Cvoid}(8), "abc"]) === :t_std
    @test _sb_call(new.table, Any[Ptr{Cvoid}(8), SubString("xabcx", 2, 4)]) === :t_std
    @test _sb_call(new.table, Any[Ptr{Cvoid}(8), reinterpret(Cstring, Ptr{UInt8}(8))]) === :t_char
    @test _sb_call(new.table, Any[Ptr{Cvoid}(8), UInt8[0x61, 0x00]]) === :t_char
    @test _sb_call(new.table, Any[Ptr{Cvoid}(8), new.STLWrappers.CppString()]) === :t_std
    @test _sb_call(new.table, Any[Ptr{Cvoid}(8), reinterpret(new.Kind, UInt32(1))]) === :t_kind
    # The other side of the condition: what a string reaches where something
    # else tells the two apart, before and after alike.
    for m in (old, new)
        @test _sb_call(m.pick, Any["abc", 5]) === :p_char
        @test _sb_call(m.pick, Any["abc", 2.5]) === :p_std
        @test _sb_call(m.overlap, Any["abc", Int64(5)]) === :o_char
        @test _sb_call(m.two, Any[reinterpret(Cstring, Ptr{UInt8}(8)), "abc"]) === :two_char
        @test _sb_call(m.unbuilt, Any[Ptr{Cvoid}(8), "abc"]) === :u_char
    end
    # ...and why the rule needs it: the `const char*` one narrowed there
    # anyway, those calls would stop working.
    naive = replace.(_sb_chunks(), "s::$(_SB_CU), n::Integer" => "s::$(_SB_BYTES), n::Integer",
                     "a::$(_SB_CU), b::$(_SB_CU)" => "a::$(_SB_CU), b::$(_SB_BYTES)")
    nm = _sb_module(naive)
    @test _sb_call(nm.pick, Any["abc", 5]) === :NONE
    @test _sb_call(nm.overlap, Any["abc", Int64(5)]) === :NONE
    @test _sb_call(nm.two, Any[reinterpret(Cstring, Ptr{UInt8}(8)), "abc"]) === :NONE
end

@testset "the C++ generator" begin
    STR = "NSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"
    KEY = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
    C1 = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC1EPKcmRKS3_"
    D1 = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED1Ev"
    leaf(path, ct, off; size = 8) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => size)
    layout = Dict{String,Any}("char_type" => "char", "destructor" => replace(D1, "D1Ev" => "D4Ev"),
        "constructor" => replace(C1, "C1E" => "C4E"), "constructor_allocator" => true,
        "leaves" => Any[leaf("_M_dataplus._M_p", "char*", 0), leaf("_M_string_length", "size_t", 8),
                        leaf("_anon1._M_local_buf", "char[16]", 16; size = 16)])
    row(sym; deleted = false) = Dict{String,Any}("symbol" => sym, "deleted" => deleted, "artificial" => false,
                                                 "accessibility" => "public", "virtual" => false, "pure" => false)
    func(name, mangled, demangled, params; class = "od::Table", method = true, ret = ("int", "Cint")) = Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => demangled, "class" => class, "is_method" => method,
        "is_vararg" => false, "is_noexcept" => false, "exported" => true, "has_object_pointer" => method,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
    S = ("s", "const $KEY&", "Ref{$KEY}")
    P = ("s", "const char*", "Ptr{UInt8}")
    K = ("k", "od::Kind", "Kind")
    this(c) = ("this", "od::$c*", "Ptr{$c}")
    strd = "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&"
    functions = Any[
        func("put", "_ZN2od5Table3putENS_4KindE", "od::Table::put(od::Kind)", [this("Table"), K]),
        func("put", "_ZN2od5Table3putEPKc", "od::Table::put(char const*)", [this("Table"), P]),
        func("put", "_ZN2od5Table3putERK$STR", "od::Table::put($strd)", [this("Table"), S]),
        func("hold", "_ZN2od6Keeper4holdENS_4KindE", "od::Keeper::hold(od::Kind)", [this("Keeper"), K]; class = "od::Keeper"),
        func("hold", "_ZN2od6Keeper4holdEPKc", "od::Keeper::hold(char const*)", [this("Keeper"), P]; class = "od::Keeper"),
        func("hold", "_ZN2od6Keeper4holdERK$STR", "od::Keeper::hold($strd)", [this("Keeper"), S]; class = "od::Keeper"),
        func("mark", "_ZN2od5Label4markEPKc", "od::Label::mark(char const*)", [this("Label"), P]; class = "od::Label"),
        func("mark", "_ZN2od5Label4markERK$STR", "od::Label::mark($strd)", [this("Label"), S]; class = "od::Label"),
        func("pick", "_ZN2od4pickENS_4KindEi", "od::pick(od::Kind, int)", [K, ("n", "int", "Cint")]; class = "", method = false),
        func("pick", "_ZN2od4pickEPKci", "od::pick(char const*, int)", [P, ("n", "int", "Cint")]; class = "", method = false),
        func("pick", "_ZN2od4pickERK$(STR)d", "od::pick($strd, double)", [S, ("x", "double", "Cdouble")];
             class = "", method = false),
    ]
    rec(name) = Dict{String,Any}("name" => name, "kind" => "class", "byte_size" => "0x8",
                                 "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint",
                                                                   "offset" => "0x0", "size" => 4)])
    meta(ra) = Dict{String,Any}(
        "functions" => deepcopy(functions), "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "Table" => rec("Table"), "Keeper" => rec("Keeper"), "Label" => rec("Label"),
            "__enum__Kind" => Dict{String,Any}("kind" => "enum", "underlying_type" => "unsigned int", "byte_size" => "0x4",
                                               "enumerators" => Any[Dict{String,Any}("name" => "kEmpty", "value" => 0),
                                                                    Dict{String,Any}("name" => "kNamed", "value" => 1)])),
        "record_abi" => ra)
    built = Dict{String,Any}(KEY => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => layout),
                             "Keeper" => Dict{String,Any}("methods" => Any[
                                 row("_ZN2od6Keeper4holdERK$STR"), row("_ZN2od6Keeper4holdEOK$STR"; deleted = true)]))
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "stringbeside"
    root = "$(escape_string(dir))"
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    gen(ra) = (res = _SB_W.generate_introspective_module_cpp(cfg, libref, meta(ra), "StringBeside",
                                                             _SB_W.create_type_registry(cfg), true);
               res isa Tuple ? String(first(res)) : String(res))
    code = gen(built)
    heads(c, name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), c)])
    ex = Meta.parseall(code)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    @test allunique(_SB_W._method_sig_keys(code))
    @test _SB_W._assert_no_duplicate_methods(code, "StringBeside") === nothing

    # Beside an enum: the const char* overload takes bytes, the std::string one strings.
    @test heads(code, "od_Table_put") == sort!(["this::Any, k::Kind", "this::Any, s::$(_SB_BYTES)", "this::Any, s::$(_SB_STD)"])
    @test occursin("    od_Table_put(this::Any, s::$(_SB_BYTES)) -> ", code)
    # A function that keeps the string: the same, and its body refuses a Julia string.
    @test "this::Any, s::$(_SB_BYTES)" in heads(code, "od_Keeper_hold")
    m = match(r"\nfunction od_Keeper_hold\(this::Any, s::Union\{AbstractString, Ptr\{Cvoid\}[^\n]*\n(.*?)\nend\n"s, code)
    @test m !== nothing && occursin("StdStrings.kept_string(", m.captures[1])
    # With nothing else beside them, the const char* position is untyped, as before.
    @test heads(code, "od_Label_mark") == sort!(["this::Any, s::Any", "this::Any, s::$(_SB_STD)"])
    # Told apart by the second argument: untouched.
    @test heads(code, "pick") == sort!(["k::Kind, n::Integer", "s::$(_SB_CU), n::Integer", "s::$(_SB_STD), x::$(_SB_W._REAL_PARAMS[:noninteger])"])
    # Julia sends each argument where the rule says.
    sandbox = Module()
    Core.eval(sandbox, :(module STLWrappers; struct CppString end; end))
    Core.eval(sandbox, :(const RepliBuild = $(sandbox)))
    Core.eval(sandbox, :(primitive type Kind 32 end))
    for (i, h) in enumerate(heads(code, "od_Table_put"))
        Core.eval(sandbox, Meta.parse("f($h) = $i"))
    end
    which_head(args...) = heads(code, "od_Table_put")[Base.invokelatest(sandbox.f, args...)]
    @test which_head(Ptr{Cvoid}(8), "abc") == "this::Any, s::$(_SB_STD)"
    @test which_head(Ptr{Cvoid}(8), SubString("xabcx", 2, 4)) == "this::Any, s::$(_SB_STD)"
    @test which_head(Ptr{Cvoid}(8), reinterpret(Cstring, Ptr{UInt8}(8))) == "this::Any, s::$(_SB_BYTES)"
    @test which_head(Ptr{Cvoid}(8), UInt8[0x61, 0x00]) == "this::Any, s::$(_SB_BYTES)"
    @test which_head(Ptr{Cvoid}(8), reinterpret(sandbox.Kind, UInt32(1))) == "this::Any, k::Kind"

    # A std::string the wrapper does not build (no constructor facts): the
    # const char* overload keeps taking strings.
    unbuilt = gen(Dict{String,Any}("Keeper" => built["Keeper"]))
    @test !occursin(_SB_BYTES, unbuilt)
    @test "this::Any, s::$(_SB_CU)" in heads(unbuilt, "od_Table_put")
    @test !any(h -> occursin(_SB_STD, h), heads(unbuilt, "od_Table_put"))
end

end
