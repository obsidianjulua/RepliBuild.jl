#!/usr/bin/env julia
# test/test_view_overloads.jl — a Julia string where several overloads of one
# name take a view of characters (2026-12-31).
#
# A view takes no string where another overload takes text at the position
# (`_text_overload_positions`), and that counted another VIEW, and an overload
# no call could reach as well: toml++'s `parse(std::string_view,
# std::string_view)` beside `parse(std::string_view, std::string&&)` took no
# string at all for the document. `_views_taking_strings` gives those back,
# once every argument is spelled: where the overloads take the same view (a
# string tells them apart as the view does), or another argument keeps every
# call from both.
#
# No toolchain: the rule on spellings, then the C++ generator on synthetic
# metadata, with every combination of argument kinds dispatched by Julia over
# the methods it wrote before the rule and after. The live calls are devtests'
# test_view_overloads_live.jl.
#
# Negative check: make `_views_taking_strings` return `Set{Tuple{String,Int}}()`
# (the same signature): "the rule on spellings" and "Julia's dispatch" fail.

using Test
using Libdl
using RepliBuild

const _VO_W = RepliBuild.Wrapper
const _VO_SV = "basic_string_view<char, std::char_traits<char> >"
const _VO_SVJ = "basic_string_view_char_std_char_traits_char"
const _VO_STR = "basic_string<char, std::char_traits<char>, std::allocator<char> >"

@testset "overloads that take a view of characters" begin

@testset "two spellings no value is of both" begin
    m(t) = _VO_W._spelled_members(t)
    apart(a, b; structs = Set(["SV"])) = _VO_W._spelled_apart(m(a), m(b), structs) && _VO_W._spelled_apart(m(b), m(a), structs)
    CU = _VO_W._CHAR_POINTER_UNION
    @test apart("Integer", "Cdouble") && apart("Cint", "Clonglong") && apart("Cfloat", "Cdouble") && apart("Bool", "Cint")
    @test apart("Integer", CU) && apart("Cdouble", "SV") && apart("SV", CU) && apart("Ref{X}", "Union{AbstractString, SV}")
    # An abstract width takes every integer; two addresses, two texts, and what is not known may meet.
    @test !apart("Integer", "Cint") && !apart("Integer", "Bool") && !apart("Integer", "Integer")
    @test !apart("Ptr{X}", "Ref{Y}") && !apart("Union{AbstractString, SV}", CU) && !apart("SV", "SV")
    @test !apart("Any", "Cint") && !apart("Kind", "Cint") && !apart("Kind", "AbstractString") && !apart("Union{Cint, Kind}", "Cdouble")
    @test apart("SV", "Cint") && !apart("SV", "Cint"; structs = Set{String}())
end

@testset "the rule on spellings" begin
    S = _VO_W._STD_STRING_PARAM
    CU = _VO_W._CHAR_POINTER_UNION
    # Each function: its symbol, its arguments, which of them are views (key, by reference), and the receiver.
    row(types...; shift = 0, receiver = false) = (name = "f", shift = shift, receiver = receiver, types = String[types...])
    ask(rows, views; contested = Dict(m => Set(i for ((o, i), _) in views if o == m) for m in unique(first.(first.(views)))), may = (_, _) -> false) =
        _VO_W._views_taking_strings(Dict{String,Any}(rows...), contested, Dict{Tuple{String,Int},Tuple{String,Bool}}(views...), may)
    v = ("V", false)
    # toml++: one view first, told apart by the second.
    @test ask(["a" => row("SV", "Union{AbstractString, SV}"), "b" => row("SV", "Any")], [("a", 1) => v, ("b", 1) => v]) == Set([("a", 1), ("b", 1)])
    # Beside a C string and nothing else: it keeps the string, however it is spelled.
    @test isempty(ask(["a" => row("SV"), "b" => row(CU)], [("a", 1) => v]))
    @test isempty(ask(["a" => row("SV"), "b" => row("Cstring")], [("a", 1) => v]))
    @test isempty(ask(["a" => row("SV"), "b" => row("Any")], [("a", 1) => v]; may = (m, i) -> (m, i) == ("b", 1)))
    @test ask(["a" => row("SV"), "b" => row("Any")], [("a", 1) => v]) == Set([("a", 1)])
    # ...unless the other argument keeps every call from both.
    @test ask(["a" => row("SV", "Integer"), "b" => row(CU, "Cdouble")], [("a", 1) => v]) == Set([("a", 1)])
    @test isempty(ask(["a" => row("SV", "Integer"), "b" => row(CU, "Integer")], [("a", 1) => v]))
    @test isempty(ask(["a" => row("SV", "Integer"), "b" => row(S, "Any")], [("a", 1) => v]))
    # Two views waiting on each other's position are read as taking strings already.
    @test isempty(ask(["a" => row("SV", "SV"), "b" => row(CU, CU)], [("a", 1) => v, ("a", 2) => v]))
    # The functions of one view decide together.
    @test isempty(ask(["a" => row("SV", "Integer"), "b" => row("SV", "Cdouble"), "c" => row(CU, "Integer")], [("a", 1) => v, ("b", 1) => v]))
    # Two different views, or one by value and by reference: C++ has no better one, and neither has Julia.
    @test isempty(ask(["a" => row("SV"), "b" => row("OV")], [("a", 1) => v, ("b", 1) => ("O", false)]))
    @test isempty(ask(["a" => row("SV"), "b" => row("Ref{SV}")], [("a", 1) => v, ("b", 1) => ("V", true)]))
    @test ask(["a" => row("SV", "Integer"), "b" => row("OV", "Cdouble")], [("a", 1) => v, ("b", 1) => ("O", false)]) == Set([("a", 1), ("b", 1)])
    # The object of a member is no string, listed (`this` is parameter 1) or put in front (shift).
    @test ask(["a" => row("SV", "SV"), "b" => row("Any", "SV"; receiver = true)], [("a", 1) => v, ("a", 2) => v, ("b", 2) => v];
              may = (_, _) -> true) == Set([("a", 1), ("a", 2), ("b", 2)])
    @test ask(["a" => row("Any", "SV"; shift = 1, receiver = true), "b" => row(CU)], [("a", 1) => v]) == Set([("a", 1)])
    # Only what waits: a view that takes strings already is not answered about.
    @test isempty(ask(["a" => row("Union{AbstractString, SV}")], [("a", 1) => v]; contested = Dict{String,Set{Int}}()))
end

@testset "the C++ generator" begin
    leaf(path, ct, off; size = 8) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => size)
    layout = Dict{String,Any}("char_type" => "char", "destructor" => "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED4Ev",
        "constructor" => "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC4EPKcmRKS3_", "constructor_allocator" => true,
        "leaves" => Any[leaf("_M_dataplus._M_p", "char*", 0), leaf("_M_string_length", "size_t", 8),
                        leaf("_anon1._M_local_buf", "char[16]", 16; size = 16)])
    member(name, ct, jt, off) = Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => jt, "offset" => off, "size" => 8)
    V = (_VO_SV, _VO_SV)
    R = ("const $_VO_SV&", "Ref{$_VO_SV}")
    C = ("const char*", "Ptr{UInt8}")
    B = ("char*", "Ptr{UInt8}")
    S = ("const $_VO_STR&", "Ref{$_VO_STR}")
    M = ("$_VO_STR&&", "Ref{$_VO_STR}")
    I = ("int", "Cint")
    L = ("long long", "Clonglong")
    D = ("double", "Cdouble")
    P = ("void*", "Ptr{Cvoid}")
    K = ("vo::Kind", "Kind")
    # Each set: the overloads of one name; `:view` where a string newly reaches a view, `:same` where nothing may change.
    sets = [
        ("parse", :view, [[V, V], [V, M]]), ("at", :view, [[V, I], [V, D]]), ("ref", :view, [[R, I], [R, D]]),
        ("wide", :view, [[V, I], [V, L]]), ("pick", :view, [[V, I], [C, D]]), ("tell", :view, [[V, D], [S, I]]),
        ("three", :view, [[V, V], [V, C], [V, I]]), ("kinds", :view, [[V, K], [V, I]]), ("buffer", :view, [[V, I], [V, D], [B, I]]),
        ("raw", :view, [[V, I], [V, D], [P, I]]),
        ("add", :same, [[C], [V], [K]]), ("plain", :same, [[C], [V]]), ("text", :same, [[C], [V], [S], [I]]),
        ("both", :same, [[V, V], [C, C]]), ("over", :same, [[V, I], [V, D], [C, I]]), ("cross", :same, [[V, C], [C, V]]),
        ("byref", :same, [[V], [R]]), ("alone", :same, [[V, I]]), ("mix", :same, [[V, I], [S, I]]),
        ("enums", :same, [[V, K], [C, I]]),
    ]
    functions = Any[Dict{String,Any}(
        "name" => name, "mangled" => "_Zvo_$(name)_$k", "demangled" => "vo::$name(" * join(first.(ps), ", ") * ")", "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => false, "exported" => true,
        "parameters_source" => "dwarf", "return_type_source" => "dwarf",
        "parameters" => Any[Dict{String,Any}("name" => "a$i", "c_type" => c, "julia_type" => j, "position" => i - 1) for (i, (c, j)) in enumerate(ps)],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint")) for (name, _, over) in sets for (k, ps) in enumerate(over)]
    metadata = Dict{String,Any}(
        "functions" => functions, "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            _VO_SV => Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => "std", "toolchain" => true,
                                       "members" => Any[member("_M_len", "size_t", "Csize_t", "0x0"), member("_M_str", "const char*", "Ptr{UInt8}", "0x8")]),
            "__enum__Kind" => Dict{String,Any}("kind" => "enum", "underlying_type" => "unsigned int", "byte_size" => "0x4",
                                               "enumerators" => Any[Dict{String,Any}("name" => "kEmpty", "value" => 0), Dict{String,Any}("name" => "kNamed", "value" => 1)])),
        "record_abi" => Dict{String,Any}(_VO_SV => Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "scope" => "std"),
                                         _VO_STR => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => layout)),
        "ownership" => Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[], "views" => Dict{String,Any}(
            _VO_SV => Dict{String,Any}("size" => 16, "align" => 8, "symbol" => "replibuild_own_view_2"))))
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "viewoverloads"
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
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    gen() = (res = Base.invokelatest(_VO_W.generate_introspective_module_cpp, cfg, lib, deepcopy(metadata), "ViewOverloads",
                                     _VO_W.create_type_registry(cfg), true);
             res isa Tuple ? String(first(res)) : String(res))
    after = gen()
    @eval _VO_W _views_taking_strings(spellings::AbstractDict, contested::AbstractDict, views::AbstractDict, may_take)::Set{Tuple{String,Int}} = Set{Tuple{String,Int}}()
    before = try gen() finally
        src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "TakenBeside.jl"), String)
        Base.include_string(_VO_W, String(match(r"\nfunction _views_taking_strings\(.*?\nend\n"s, src).match))
    end
    for code in (before, after)
        ex = Meta.parseall(code)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
        @test allunique(_VO_W._method_sig_keys(code))
    end

    # The methods a wrapper has, each answering the symbol it calls, over the types they name.
    function dispatcher(code)
        mod = Module()
        Core.eval(mod, :(module STLWrappers; struct CppString end; end))
        Core.eval(mod, :(const RepliBuild = $(mod)))
        Core.eval(mod, :(primitive type Kind 32 end))
        Core.eval(mod, Meta.parse("struct $_VO_SVJ; n::Csize_t; p::Ptr{UInt8}; end"))
        Core.eval(mod, Meta.parse("struct $(_VO_W._sanitize_cpp_type_name(_VO_STR)); b::NTuple{32,UInt8}; end"))
        defined = 0
        for chunk in split(code, "\n\"\"\"\n    ")
            sym = match(r"Mangled symbol: `(_Zvo_\w+)`", chunk)
            head = match(r"\nfunction (\w+)\(([^\n]*?)\)(?:::[^\n]*)?\n", chunk)
            (sym === nothing || head === nothing) && continue
            Core.eval(mod, Meta.parse("function $(head[1])($(head[2])) :$(sym[1]) end"))
            defined += 1
        end
        @test defined == length(functions)
        return mod
    end
    (old, new) = (dispatcher(before), dispatcher(after))
    values(m) = Any["text" => "abc", "text" => SubString("xabcx", 2, 4), "view" => getfield(m, Symbol(_VO_SVJ))(3, Ptr{UInt8}(8)),
                    "viewref" => Ref(getfield(m, Symbol(_VO_SVJ))(3, Ptr{UInt8}(8))),
                    "cstring" => reinterpret(Cstring, Ptr{UInt8}(8)), "bytes" => UInt8[0x61, 0x00], "pointer" => Ptr{Cvoid}(8),
                    "string" => m.STLWrappers.CppString(), "enum" => reinterpret(m.Kind, UInt32(1)), "int" => 3, "int32" => Int32(3), "real" => 2.5]
    name_of(m, n) = isdefined(m, Symbol("vo_", n)) ? getfield(m, Symbol("vo_", n)) : getfield(m, Symbol(n))
    function call(f, args)
        try
            return Base.invokelatest(f, args...)
        catch e
            e isa MethodError || rethrow()
            return occursin("ambiguous", sprint(showerror, e)) ? :AMBIGUOUS : :NONE
        end
    end

    @testset "Julia's dispatch, before and after: $name" for (name, kind, over) in sets
        (vo, vn) = (values(old), values(new))
        takes_view(sym, j) = over[parse(Int, last(split(String(sym), '_')))][j] in (V, R)
        moved = 0
        compared = 0
        for idx in Iterators.product(ntuple(_ -> eachindex(vo), length(first(over)))...)
            a = call(name_of(old, name), Any[last(vo[k]) for k in idx])
            b = call(name_of(new, name), Any[last(vn[k]) for k in idx])
            compared += 1
            a == b && continue
            moved += 1
            # Only a call with a string, that reached nothing, or `raw`'s `void*`, which refuses one.
            strings = [j for j in eachindex(idx) if first(vo[idx[j]]) == "text"]
            @test !isempty(strings)
            @test a === :NONE || (a in (:_Zvo_raw_3, :_Zvo_buffer_3))
            # It reaches a function that takes a view where the string is; none is an ambiguity.
            @test !(b in (:NONE, :AMBIGUOUS)) && any(j -> takes_view(b, j), strings)
        end
        @test compared == length(vo)^length(first(over))
        @test (moved > 0) == (kind === :view)
        # A string is never a choice between two, before or after.
        kind === :view && @test all(b -> call(name_of(new, name), b) !== :AMBIGUOUS,
                                    [Any["abc", x] for x in last.(vn)])
    end

    @testset "the calls it is about" begin
        f(n, args...) = call(name_of(new, n), Any[args...])
        @test f("parse", "abc", "xy") === :_Zvo_parse_1
        @test f("at", "abc", 5) === :_Zvo_at_1 && f("at", "abc", 2.5) === :_Zvo_at_2
        @test f("wide", "abc", Int32(5)) === :_Zvo_wide_1 && f("wide", "abc", 5) === :_Zvo_wide_2
        @test f("pick", "abc", 5) === :_Zvo_pick_1 && f("pick", "abc", 2.5) === :_Zvo_pick_2
        @test f("tell", "abc", 2.5) === :_Zvo_tell_1 && f("tell", "abc", 5) === :_Zvo_tell_2
        @test f("add", "abc") === :_Zvo_add_1 && f("plain", "abc") === :_Zvo_plain_1
        @test f("both", "abc", "xy") === :_Zvo_both_2 && f("over", "abc", 5) === :_Zvo_over_3
        # The position that refuses a string, whichever method it is: nothing worked there.
        @test_throws MethodError RepliBuild.JITManager.pointer_arg(Ptr{Cvoid}, "abc")
        @test_throws ArgumentError RepliBuild.JITManager.pointer_arg(RepliBuild.JITManager.CharBuffer, "abc")
        # Each such method builds the view from the string.
        for sym in ("_Zvo_parse_1", "_Zvo_parse_2", "_Zvo_pick_1")
            chunk = only(c for c in split(after, "\n\"\"\"\n    ") if occursin("Mangled symbol: `$sym`", c))
            @test occursin("RepliBuild.StdStrings.view_arg(a1, 16, LIBRARY_PATH, \"replibuild_own_view_2\"", chunk)
        end
    end
end

end
