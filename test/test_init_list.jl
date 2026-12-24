#!/usr/bin/env julia
# test/test_init_list.jl — a Julia vector or tuple where C++ takes a list of
# initial values (a `std::initializer_list`) (2026-12-23).
#
#   * which parameters MAY be such a list is a name and a position
#     (`FunctionGen.list_key`); whether the type is one, and of what, is the
#     build's compiler's answer (`OwnershipUnit.LIST_PREAMBLE`), read off the
#     unit's IR and filed in the metadata's `ownership`, `lists`;
#   * what the wrapper carries and what it refuses, with why (`_list_plan`);
#   * how a position is spelled, beside every other kind of overload: Julia's
#     own dispatch before and after, over every kind of argument
#     (`_list_overload_positions`): no call that worked before reaches another
#     C++ function or has two to choose from;
#   * the runtime (`CxxArrays.list_arg`): conversions, copies, and that every
#     element built is ended once, with C functions made here;
#   * with no `lists` in the metadata the wrapper is what it was.
#
# No toolchain. The live calls are devtests' test_init_list_live.jl.
#
# Negative check: make `_list_overload_positions` return an empty `Dict` and
# "Julia's dispatch, before and after" fails in 99 places: a vector that went to
# the `std::vector`, or to the pointer, goes to the list.

using Test
using RepliBuild

const _IL_W = RepliBuild.Wrapper
const _IL_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _IL_OU = RepliBuild.OwnershipUnit
const _IL_CA = RepliBuild.CxxArrays
const _IL_CO = RepliBuild.CxxObjects

const _IL_STR = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
_il(e) = endswith(e, ">") ? "initializer_list<$e >" : "initializer_list<$e>"
_std(e) = "std::" * _il(e)

@testset "which parameters may be a list of initial values" begin
    key = _IL_FG.list_key
    L = _il("int")
    for c in (L, "const $L", "const $L&", "$L const&", "$L&&", "$L&")
        @test key(c) == L
    end
    @test key("std::$L") == "std::$L"
    @test key(_il("const il::Pt *")) == _il("const il::Pt *")      # a `*` inside is the element's
    for c in ("$L*", "const $L*", "$L*&", "$L[2]", "int", "void", "", "vector<$L >", "my_initializer_list<int>")
        @test key(c) === nothing
    end
    @test _IL_FG.array_position("const $L&") === :const_ref
    @test _IL_FG.array_position("$L&") === :ref                     # an object the function may write: not taken
    @test _IL_FG.list_element(L) == "int"
    @test _IL_FG.list_element("std::initializer_list<std::shared_ptr<il::Box> > const&") == "std::shared_ptr<il::Box>"
    @test _IL_FG.list_string_element(_il("std::__cxx11::$_IL_STR")) == _IL_STR
    @test _IL_FG.list_string_element(_il("std::basic_string<wchar_t, std::char_traits<wchar_t> >")) === nothing
    @test _IL_FG.list_string_element(L) === nothing
    # A list of lists: the key of the one inside.
    @test _IL_FG.list_inner(_il(_std("int"))) == L
    @test _IL_FG.list_inner(_il(_std(_std("il::Part")))) == _il(_std("il::Part"))
    @test _IL_FG.list_inner(L) === nothing && _IL_FG.list_inner(_il(_std("int") * " *")) === nothing
    # A class it holds: its entry's key, else its bare name.
    structs = Dict{String,Any}("Part" => Dict{String,Any}(), "Two" => Dict{String,Any}("conflict" => true), "__enum__Color" => Dict{String,Any}(),
                               "pair<int, double>" => Dict{String,Any}())
    class(e) = _IL_FG.list_class_element(_il(e), structs, Dict{String,Any}())
    @test class("il::Part") == "Part"
    @test class("il::Slab<unsigned int>") == "Slab<unsigned int>"
    @test class("std::pair<int, double>") == "pair<int, double>"         # the wrapper has a struct for this one
    for e in ("int", "unsigned long", "il::Part *", "il::Color", "il::Two", "std::__cxx11::$_IL_STR", _std("il::Part"),
              "std::pair<int, int>", "std::tuple<int, il::Part>", "std::complex<double>")
        @test class(e) === nothing
    end
end

_il_param(i, c, j) = Dict{String,Any}("name" => "a$i", "c_type" => c, "julia_type" => j, "position" => i - 1)
_il_fn(mangled, demangled, params; name, kw...) = merge(
    Dict{String,Any}("name" => name, "mangled" => mangled, "demangled" => demangled, "class" => "", "is_method" => false,
                     "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => false, "parameters_source" => "dwarf",
                     "return_type_source" => "dwarf", "parameters" => Any[_il_param(i, c, j) for (i, (c, j)) in enumerate(params)],
                     "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint")),
    Dict{String,Any}(String(k) => v for (k, v) in kw))

@testset "the plan: a row per type, and one for the string it holds" begin
    fns = Any[_il_fn("_Zf1", "il::f(std::initializer_list<int>)", [(_il("int"), _il("int"))]; name = "f"),
              _il_fn("_Zf2", "il::g(std::initializer_list<int> const&)", [("const $(_il("int"))&", "Ref{Any}")]; name = "g"),
              _il_fn("_Zf3", "il::h(std::initializer_list<std::__cxx11::$_IL_STR >)",
                     [(_il("std::__cxx11::$_IL_STR"), "Any")]; name = "h"),
              _il_fn("_Zf4", "il::w(std::initializer_list<int>&)", [("$(_il("double"))&", "Ref{Any}")]; name = "w")]
    plan = _IL_OU.plan(fns, Dict{String,Any}(), Dict{String,Any}(); demangle = _ -> nothing)
    c = plan["candidates"]
    ints = [r for r in c if r["key"] == _il("int")]
    @test !isempty(ints) && all(r -> r["list"] && r["list_only"] && r["list_key"] == _il("int"), ints)
    @test all(r -> r["expr"] == "std::initializer_list<int>", ints)              # the reference is cut, so it is one line
    @test all(r -> "<initializer_list>" in r["headers"], ints)
    strs = [r for r in c if r["key"] == _IL_STR]
    @test !isempty(strs) && all(r -> r["string"] && r["list_string"], strs)
    @test all(r -> _IL_OU.row_kind(r) === :string, strs)
    @test any(r -> r["expr"] == "std::__cxx11::$_IL_STR", strs)
    # `<string>` has the allocator its name spells: `<memory>` is left out.
    @test all(r -> !("<memory>" in r["headers"]), strs)
    @test all(r -> !("<memory>" in r["headers"]), [r for r in c if get(r, "list", false)])
    # A reference the function may write is no position a list is made for.
    @test !any(r -> r["key"] == _il("double"), c)
    @test _IL_OU.row_helpers(ints[1]) == ("end", "copy", "move", "listmake")

    # A list of lists has a row for the inner one, and a class a row that
    # copies it: apart from what crosses by value.
    more = Any[_il_fn("_Zg1", "il::p(std::initializer_list<std::initializer_list<il::Part> > const&)",
                      [("const $(_il(_std("il::Part")))&", "Ref{Any}")]; name = "p")]
    nested = _IL_OU.plan(more, Dict{String,Any}(), Dict{String,Any}(); demangle = _ -> nothing)["candidates"]
    of(k) = [r for r in nested if r["key"] == k]
    @test sort(unique(r["key"] for r in nested)) == sort([_il(_std("il::Part")), _il("il::Part"), "Part"])
    @test all(r -> r["list"] && r["list_only"], vcat(of(_il("il::Part")), of(_il(_std("il::Part")))))
    @test [r["expr"] for r in of(_il("il::Part"))] == ["std::initializer_list<il::Part>"]
    @test [r["expr"] for r in of("Part")] == ["il::Part"] && all(r -> r["list_elem"] && !haskey(r, "list"), of("Part"))

    # A std::function a list holds and a signature names keeps its entry with
    # the call's facts: it is no `list_elem`.
    F = "function<int (int)>"
    push!(more, _il_fn("_Zg2", "il::q(std::initializer_list<std::$F >)", [(_il("std::$F"), "Any")]; name = "q"))
    fn_rows() = [r for r in _IL_OU.plan(more, Dict{String,Any}(), Dict{String,Any}(); demangle = _ -> nothing)["candidates"] if r["key"] == F]
    @test !isempty(fn_rows()) && all(r -> r["list_elem"] && !haskey(r, "function"), fn_rows())
    push!(more, _il_fn("_Zg3", "il::r(std::$F const&)", [("const $F&", "Ref{Any}")]; name = "r"))
    @test !isempty(fn_rows()) && all(r -> r["function"] && !haskey(r, "list_elem"), fn_rows())

    # The library's own template of that name, with the same arguments: one
    # name for two types, and neither is asked about.
    push!(fns, _il_fn("_Zf5", "look::f(look::initializer_list<int>)", [(_il("int"), _il("int"))]; name = "k"))
    structs = Dict{String,Any}(_il("int") => Dict{String,Any}("scope" => "std", "toolchain" => true, "byte_size" => "0x10"))
    two = _IL_OU.plan(fns, structs, Dict{String,Any}(); demangle = _ -> nothing)
    @test !any(r -> r["key"] == _il("int"), two["candidates"])
    why = only(s["reason"] for s in two["skipped"] if s["key"] == _il("int"))
    @test occursin("`look::initializer_list`, `std::initializer_list`", why)
end

_il_row(id, expr; kw...) = merge(Dict{String,Any}("id" => id, "key" => expr, "expr" => "std::" * expr, "headers" => String[],
                                                  "from" => "parameter 1 of f", "list" => true, "list_only" => true,
                                                  "list_key" => expr, "c_type" => expr, "ret" => false, "bytes" => 16),
                                 Dict{String,Any}(String(k) => v for (k, v) in kw))

@testset "the unit's text" begin
    text = _IL_OU.unit_text(["<initializer_list>"], [_il_row(3, _il("int"))])
    @test occursin("\nRB_OWN_LIST_ROW(3, std::initializer_list<int>)", text)
    @test occursin("replibuild_own_listmake_##n", text)
    @test occursin("list_facts<n, $(_IL_OU.LIST_VERSION), ", text)
    @test collect(values(_IL_OU.row_of_line(text))) == [3]
    @test only([m.match for m in eachmatch(r"#include <[^>]*>", _IL_OU.LIST_PREAMBLE)]) == "#include <cstddef>"
    # Only a unit with such a row has the block.
    plain = _IL_OU.unit_text(String[], [Dict{String,Any}("id" => 0, "expr" => "T", "from" => "x")])
    @test !occursin("list_is", plain) && !occursin("RB_OWN_LIST_ROW", plain)
    @test _IL_OU.LIST_VERSION == _IL_CA.LIST_CONVENTION && _IL_OU.LIST_VERSION in _IL_CA.LIST_SERVED
end

# The IR a compiled unit states a row's facts with, as clang writes it.
function _il_ir(rows)
    io = IOBuffer()
    for (id, version, flags, size, align, kind, elem) in rows
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9own_factsILy$(id)ELy16ELy8ELy14EEEvv() {")
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force10list_factsILy$(id)ELy$(version)ELy$(flags)ELy$(size)ELy$(align)ELy$(kind)EEEvv() {")
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9list_elemILy$(id)E$(elem)EEvv() {")
        for h in ("end", "copy", "move", "listmake")
            println(io, "define dso_local i32 @replibuild_own_$(h)_$(id)(ptr %0) {")
        end
    end
    path = tempname() * ".ll"
    write(path, String(take!(io)))
    return path
end

@testset "what the compiler said, read back" begin
    ir = _il_ir([(1, 1, 0x07, 4, 4, 2, "i"), (2, 1, 0x0d, 16, 8, 12, "St10shared_ptrIiE"), (3, 1, 0, 0, 0, 0, "v"),
                 (4, 9, 0x07, 4, 4, 2, "i")])
    f = _IL_OU.list_facts(ir)
    @test f[1] == (version = 1, flags = 7, size = 4, align = 4, kind = 2)
    @test _IL_OU.list_elems(ir) == Dict(1 => "int", 2 => "std::shared_ptr<int>", 4 => "int")
    rows = [_il_row(1, _il("int")), _il_row(2, _il("std::shared_ptr<int>")), _il_row(3, "initializer_list<long>"),
            _il_row(4, _il("short"))]
    plan = _IL_OU.checked!(Dict{String,Any}("rows" => rows, "skipped" => Dict{String,Any}[]), ir)
    @test sort([r["id"] for r in plan["rows"]]) == [1, 2]
    meta = _IL_OU.metadata(plan, Dict{String,Any}(), Dict{String,Any}())
    @test sort(collect(keys(meta["lists"]))) == sort([_il("int"), _il("std::shared_ptr<int>")])
    l = meta["lists"][_il("int")]
    @test (l["version"], l["size"], l["align"], l["symbol"]) == (1, 16, 8, "replibuild_own_listmake_1")
    @test l["elem"] == Dict("size" => 4, "align" => 4, "kind" => 2, "type" => "int", "plain" => true, "copy" => true,
                            "ends" => false, "text" => false, "list" => false)
    e = meta["lists"][_il("std::shared_ptr<int>")]["elem"]
    @test (e["plain"], e["copy"], e["ends"], e["text"]) == (false, true, true, false)
    # No such list, and a unit of another convention: named, with why, and
    # nothing about them is in `types`.
    @test [n["key"] for n in meta["not_lists"]] == ["initializer_list<long>", _il("short")]
    @test all(n -> n["reason"] == _IL_OU.NOT_A_LIST, meta["not_lists"])
    @test isempty(meta["types"])
    # The class a list holds: its row's facts, apart from `types`; none for
    # plain data and for what C++ cannot copy.
    el(id, key, flags) = Dict{String,Any}("id" => id, "key" => key, "list_elem" => true, "size" => 16, "align" => 8, "flags" => flags,
                                          "from" => "x", "c_type" => key)
    em = _IL_OU.metadata(Dict{String,Any}("rows" => Any[el(5, "Part", 0x07), el(6, "Pt", 0x0e), el(7, "Seat", 0x01)], "skipped" => Any[]),
                         Dict{String,Any}(), Dict{String,Any}())
    @test collect(keys(em["elements"])) == ["Part"] && isempty(em["types"])
    @test em["elements"]["Part"]["copy_symbol"] == "replibuild_own_copy_5" && em["elements"]["Part"]["ends"]
    # A library with none has neither key.
    none = _IL_OU.metadata(Dict{String,Any}("rows" => Any[], "skipped" => Any[]), Dict{String,Any}(), Dict{String,Any}())
    @test !haskey(none, "lists") && !haskey(none, "not_lists") && !haskey(none, "elements")
    rm(ir)
end

# ── What the metadata says of one ────────────────────────────────────────────
_il_entry(id; size = 4, align = 4, kind = 2, type = "int", plain = true, copy = true, ends = false, text = false,
          list = false, version = 1) =
    Dict{String,Any}("version" => version, "size" => 16, "align" => 8, "symbol" => "replibuild_own_listmake_$id", "from" => "x",
                     "elem" => Dict{String,Any}("size" => size, "align" => align, "kind" => kind, "type" => type, "plain" => plain,
                                                "copy" => copy, "ends" => ends, "text" => text, "list" => list))
_il_type(id; size = 16, align = 8, ends = true, copy = true, kw...) =
    merge(Dict{String,Any}("size" => size, "align" => align, "ends" => ends, "copy" => copy, "move" => true, "bitwise" => false,
                           "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id",
                           "move_symbol" => "replibuild_own_move_$id"), Dict{String,Any}(String(k) => v for (k, v) in kw))
_il_member(name, ct, jt, off, size) =
    Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => jt, "offset" => off, "size" => size)
_il_struct(size, members; scope = "il", kw...) =
    merge(Dict{String,Any}("kind" => "struct", "byte_size" => size, "scope" => scope, "scopes" => Any[scope], "members" => Any[members...]),
          Dict{String,Any}(String(k) => v for (k, v) in kw))
_il_liststruct(elem, jt) = _il_struct("0x10", (_il_member("_M_array", "const $elem*", jt, "0x0", 8),
                                              _il_member("_M_len", "size_t", "Csize_t", "0x8", 8)); scope = "std", toolchain = true)

@testset "the plan of a parameter: what is carried, and why not" begin
    SP = "std::shared_ptr<il::Box>"
    lists = Dict{String,Any}(
        _il("int") => _il_entry(1), _il("il::Color") => _il_entry(2; kind = 8, type = "il::Color"),
        _il("bool") => _il_entry(3; size = 1, align = 1, kind = 1, type = "bool"),
        _il("il::Pt") => _il_entry(4; size = 16, align = 8, kind = 12, type = "il::Pt"),
        _il("il::Pt *") => _il_entry(5; size = 8, align = 8, kind = 5, type = "il::Pt*"),
        _il(SP) => _il_entry(6; size = 16, align = 8, kind = 12, type = SP, plain = false, ends = true),
        _il("std::__cxx11::$_IL_STR") => _il_entry(7; size = 32, align = 8, kind = 12, type = "std::__cxx11::$_IL_STR",
                                                   plain = false, ends = true, text = true),
        _il("il::Tag") => _il_entry(8; size = 16, align = 8, kind = 12, type = "il::Tag", plain = false, ends = true),
        _il(_std("int")) => _il_entry(10; size = 16, align = 8, kind = 12, type = _std("int"), list = true),
        _il(_std(_std("int"))) => _il_entry(16; size = 16, align = 8, kind = 12, type = _std(_std("int")), list = true),
        _il(_std(SP)) => _il_entry(17; size = 16, align = 8, kind = 12, type = _std(SP), list = true),
        _il("std::complex<double>") => _il_entry(18; size = 16, align = 8, kind = 12, type = "std::complex<double>"),
        _il("il::Part") => _il_entry(19; size = 16, align = 8, kind = 12, type = "il::Part", plain = false, ends = true),
        _il("il::Shape") => _il_entry(23; size = 16, align = 8, kind = 12, type = "il::Shape", plain = false, ends = true),
        # Refused.
        _il("il::Seat") => _il_entry(24; size = 4, kind = 12, type = "il::Seat", copy = false),
        _il(_std("il::Seat")) => _il_entry(25; size = 16, align = 8, kind = 12, type = _std("il::Seat"), list = true),
        _il("il::Odd") => _il_entry(26; size = 8, align = 8, kind = 12, type = "il::Odd", plain = false),
        _il(_std("il::Lost")) => _il_entry(27; size = 16, align = 8, kind = 12, type = _std("il::Lost"), list = true),
        _il("std::unique_ptr<int>") => _il_entry(9; size = 8, align = 8, kind = 12, type = "std::unique_ptr<int>", plain = false, copy = false, ends = true),
        _il("long double") => _il_entry(11; size = 16, align = 16, kind = 4, type = "long double"),
        _il("il::Wide") => _il_entry(12; size = 32, align = 32, kind = 12, type = "il::Wide"),
        _il("std::pair<int, int>") => _il_entry(13; size = 8, align = 4, kind = 12, type = "std::pair<int, int>", plain = false),
        _il("il::Gone") => _il_entry(14; size = 8, align = 8, kind = 12, type = "il::Gone"),
        _il("char") => _il_entry(15; size = 1, align = 1, kind = 13, type = "char", version = 2))
    types = Dict{String,Any}("shared_ptr<il::Box>" => _il_type(20), _IL_STR => _il_type(21; size = 32, string_symbol = "replibuild_own_string_21"),
                             "Tag" => _il_type(22))
    structs = Dict{String,Any}("Pt" => _il_struct("0x10", ()), "Tag" => _il_struct("0x10", ()), "Part" => _il_struct("0x10", ()))
    elements = Dict{String,Any}("Part" => _il_type(30), "Shape" => _il_type(31))
    for k in keys(lists)
        structs[k] = _il_liststruct("X", "Ptr{Cvoid}")
    end
    plan(e; c = "const $(_il(e))&", ct = "Ref{L}", own = lists, ty = types, kw...) =
        _IL_W._list_plan(c, ct, own, ty, structs; value_struct = n -> n in ("Pt", "Tag", "Part"), bound = n -> n == "L",
                         own_elements = elements, owners = n -> n == "Part" ? ["ManagedPart"] : String[],
                         own_skipped = Dict("Odd" => "does not compile: no operator", _il("il::Lost") => "does not compile: lost"), kw...)
    carried(p) = (p.elem, p.kind === nothing ? nothing : p.kind.id, p.text_symbol, p.vector, p.tuple)
    held(T) = "Union{RepliBuild.CxxObjects.Owned{$T}, RepliBuild.CxxObjects.Moved{$T}}"
    int = RepliBuild.CxxFunctions._scalar(2, 4)
    @test carried(plan("int")) == (int, nothing, "", "AbstractVector{$int}", "Tuple{Vararg{$int}}")
    @test carried(plan("il::Color"))[1] == int                              # an enum crosses as its integer
    @test carried(plan("bool"))[1] == "Bool"
    @test carried(plan("il::Pt"))[1] == "Pt"
    @test carried(plan("il::Pt *"))[1] == "Ptr{Cvoid}"
    B = "NTuple{16, UInt8}"
    tag = "Union{RepliBuild.CxxObjects.Owned{Tag}, RepliBuild.CxxObjects.Moved{Tag}, Tag}"
    @test carried(plan(SP)) == (B, 20, "", "AbstractVector{<:$(held(B))}", "Tuple{Vararg{$(held(B))}}")
    @test carried(plan("il::Tag")) == ("Tag", 22, "", "AbstractVector{<:$(tag)}", "Tuple{Vararg{$(tag)}}")
    # A class only lists hold: found in `elements`. What a caller has of one is
    # its struct, or what `new` made.
    part = "Union{RepliBuild.CxxObjects.Owned{Part}, RepliBuild.CxxObjects.Moved{Part}, Part, ManagedPart}"
    @test carried(plan("il::Part")) == ("Part", 30, "", "AbstractVector{<:$part}", "Tuple{Vararg{$part}}")
    @test carried(plan("il::Shape"))[1:2] == (B, 31)                         # no struct here: copied from its address
    @test carried(plan("std::complex<double>"))[1:2] == ("Base.ComplexF64", nothing)
    # Lists of lists, to any depth.
    row = "Union{AbstractVector{$int}, Tuple{Vararg{$int}}}"
    @test carried(plan(_std("int"))) == ("Vector{$int}", nothing, "", "AbstractVector{<:$row}", "Tuple{Vararg{$row}}")
    @test plan(_std("int")).inner.id == 1
    @test plan(_std(_std("int"))).elem == "Vector{Vector{$int}}" && plan(_std(_std("int"))).inner.inner.id == 1
    @test plan(_std(SP)).elem == "Vector{$B}" && plan(_std(SP)).inner.kind.id == 20
    @test carried(plan("std::__cxx11::$_IL_STR")) == ("String", 21, "replibuild_own_string_21", "AbstractVector{<:AbstractString}", "Tuple{Vararg{AbstractString}}")
    # By value the position needs a struct of the list's size to be passed as.
    @test plan("int"; c = _il("int"), ct = "L") isa NamedTuple && !plan("int"; c = _il("int"), ct = "L").byref
    @test plan("int"; c = _il("int"), ct = "Unknown") === nothing
    @test plan("int").byref && plan("int"; c = "$(_il("int"))&&").byref
    # A reference the function may write, a pointer, a type nothing says.
    @test plan("int"; c = "$(_il("int"))&") === nothing
    @test plan("int"; c = "$(_il("int"))*") === nothing
    @test plan("int"; own = Dict{String,Any}()) === nothing
    @test plan("int"; own = Dict{String,Any}(), own_skipped = Dict(_il("int") => _IL_OU.NOT_A_LIST)) === nothing
    for (e, why) in (("std::unique_ptr<int>", "(`std::unique_ptr<int>`) are built in place by C++ from each initializer, and cannot be copied; a wrapper can only copy"),
                     ("il::Seat", "are built in place by C++ from each initializer"),
                     (_std("il::Seat"), "its elements are lists a wrapper does not make. C++ `$(_il("il::Seat"))` takes no"),
                     (_std("il::Lost"), "which the build did not describe: does not compile: lost"),
                     ("il::Odd", "the build has no function that copies one: does not compile: no operator"),
                     ("long double", "a 16-byte floating-point value"),
                     ("il::Wide", "are aligned to 32 bytes"),
                     ("std::pair<int, int>", "are a std::pair or std::tuple the wrapper has no struct for"),
                     ("il::Gone", "the wrapper has no struct for its element type `il::Gone`"),
                     ("char", "follows convention 2"))
        r = plan(e)
        @test r isa String && startswith(r, "C++ `$(_il(e))` takes no Julia vector or tuple: ") && occursin(why, r)
    end
    # The build tried and could not ask.
    r = plan("int"; own = Dict{String,Any}(), own_skipped = Dict(_il("int") => "does not compile: no such header"))
    @test r isa String && occursin("does not compile: no such header", r)
    r = plan("int"; own = Dict{String,Any}(), own_skipped = Dict(_il("int") => "does not compile: 'S' is a private member of 'V'"))
    @test r isa String && endswith(r, "its element type is a private or protected member of a class, which no code outside the class can name")
    # An entry of that name that is not what the compiler said the element is
    # (another size, no destructor), and a string no function builds.
    @test plan(SP; ty = Dict{String,Any}("shared_ptr<il::Box>" => _il_type(20; size = 24))) isa String
    @test plan(SP; ty = Dict{String,Any}("shared_ptr<il::Box>" => _il_type(20; ends = false))) isa String
    r = plan("std::__cxx11::$_IL_STR"; ty = Dict{String,Any}(_IL_STR => _il_type(21; size = 32)))
    @test r isa String && occursin("compiled no function that builds its elements", r)
end

@testset "the vectors a pointer position takes" begin
    v = _IL_W._pointer_vector_types
    @test v("Ptr{Cvoid}") === :any && v("Ptr{Ptr{UInt8}}") === :any
    @test v("Cstring") == v("Ptr{UInt8}") == v("RepliBuild.JITManager.CharBuffer") == ["UInt8", "Int8"]
    @test v("Ptr{Cint}") == [string(Cint)] && v("Ptr{Pt}") == ["Pt"]
    @test v(nothing) === nothing && v("Ptr{RepliBuild.JITManager.Opaque}") === nothing
    @test v("Ptr{RepliBuild.JITManager.Code}") === nothing && v("RepliBuild.JITManager.ByValue{NTuple{16, UInt8}}") === nothing
end

# ── The wrapper, and Julia's dispatch over it ────────────────────────────────

const _IL_VEC = "vector<int, std::allocator<int> >"
const _IL_ARR = "array<int, 2>"
const _IL_ROWS = "vector<std::$_IL_VEC, std::allocator<std::$_IL_VEC > >"
const _IL_BOX = "shared_ptr<il::Box>"
_il_lp(e) = (_il(e), _il(e))
const _IL_P = Dict(
    :ints => _il_lp("int"), :doubles => _il_lp("double"), :colors => _il_lp("il::Color"), :points => _il_lp("il::Pt"),
    :boxes => _il_lp("std::$_IL_BOX"), :strings => _il_lp("std::$_IL_STR"),
    :vec => ("const $_IL_VEC&", "Ref{$_IL_VEC}"), :arr => ("const $_IL_ARR&", "Ref{$_IL_ARR}"),
    :intp => ("const int*", "Ptr{Cint}"), :pointp => ("const Pt*", "Ptr{Pt}"), :void => ("const void*", "Ptr{Cvoid}"),
    :text => ("const char*", "Ptr{UInt8}"), :argv => ("char**", "Ptr{Ptr{UInt8}}"), :color => ("Color", "Color"),
    :nested => _il_lp(_std("int")), :rows => ("const $_IL_ROWS&", "Ref{$_IL_ROWS}"),
    :box => (_IL_BOX, _IL_BOX), :point => ("Pt", "Pt"), :int => ("int", "Cint"), :double => ("double", "Cdouble"))
const _IL_DEM = Dict(:ints => _std("int"), :doubles => _std("double"), :colors => _std("il::Color"), :points => _std("il::Pt"),
                     :boxes => _std("std::$_IL_BOX"), :strings => _std("std::$_IL_STR"), :vec => "std::$_IL_VEC const&",
                     :arr => "std::array<int, 2ul> const&", :nested => _std(_std("int")), :rows => "std::$_IL_ROWS const&", :intp => "int const*", :pointp => "il::Pt const*", :void => "void const*",
                     :text => "char const*", :argv => "char**", :color => "il::Color", :box => "std::$_IL_BOX", :point => "il::Pt",
                     :int => "int", :double => "double")
# name => the overloads, each a list of parameters
const _IL_SETS = [
    "alone" => [[:ints]], "vector" => [[:ints], [:vec]], "dvector" => [[:doubles], [:vec]], "array" => [[:ints], [:arr]],
    "intp" => [[:ints], [:intp]], "dintp" => [[:doubles], [:intp]], "pointp" => [[:points], [:pointp]], "void" => [[:ints], [:void]],
    "text" => [[:ints], [:text]], "argv" => [[:strings], [:argv]], "enum" => [[:ints], [:color]], "box" => [[:boxes], [:box]],
    "two" => [[:ints], [:doubles]], "same" => [[:ints], [:colors]], "three" => [[:ints], [:vec], [:arr]],
    "onepoint" => [[:points], [:point]], "scalars" => [[:ints], [:int], [:double]],
    "second" => [[:ints, :int], [:vec, :double]], "crossed" => [[:ints, :intp], [:intp, :ints]],
    "depth" => [[:ints], [:nested]], "rows" => [[:nested], [:rows]], "deep3" => [[:nested], [:vec], [:arr]],
    "mixed" => [[:ints, :int], [:ints, :color], [:intp, :int]]]

function _il_wrapper(lists::Bool; sets = _IL_SETS)
    fns = Any[]
    for (name, members) in sets, (i, ps) in enumerate(members)
        push!(fns, _il_fn("_Z$(length(name))$(name)_$(i)_$(join(ps, '_'))", "$(name)($(join((_IL_DEM[p] for p in ps), ", ")))",
                          [_IL_P[p] for p in ps]; name = String(name)))
    end
    structs = Dict{String,Any}(
        "Pt" => _il_struct("0x10", (_il_member("x", "long long", "Clonglong", "0x0", 8), _il_member("y", "double", "Cdouble", "0x8", 8))),
        "Box" => _il_struct("0x4", (_il_member("v_", "int", "Cint", "0x0", 4),)),
        _IL_ARR => _il_struct("0x8", (_il_member("_M_elems", "int[2]", "NTuple{2, Cint}", "0x0", 8),); scope = "std", toolchain = true),
        "__enum__Color" => Dict{String,Any}("kind" => "enum", "name" => "Color", "underlying_type" => "Cint", "byte_size" => "0x4", "scope" => "il",
                                            "enumerators" => Any[Dict{String,Any}("name" => "Red", "value" => 0), Dict{String,Any}("name" => "Green", "value" => 5)]))
    for (e, jt) in (("int", "Ptr{Cint}"), ("double", "Ptr{Cdouble}"), ("il::Color", "Ptr{Cvoid}"), ("il::Pt", "Ptr{Cvoid}"),
                    ("std::$_IL_BOX", "Ptr{Cvoid}"), ("std::$_IL_STR", "Ptr{Cvoid}"), (_std("int"), "Ptr{Cvoid}"))
        structs[_il(e)] = _il_liststruct(e, jt)
    end
    byref(n) = Dict{String,Any}("byte_size" => n, "pass" => "reference", "scope" => "std")
    abi = Dict{String,Any}(_IL_BOX => byref("0x10"), _IL_VEC => byref("0x18"), _IL_ROWS => byref("0x18"), _IL_STR => byref("0x20"))
    own = Dict{String,Any}(
        "skipped" => Any[],
        "types" => Dict{String,Any}(_IL_BOX => _il_type(20), _IL_STR => _il_type(21; size = 32, string_symbol = "replibuild_own_string_21"),
                                    _IL_VEC => _il_type(22; size = 24), _IL_ROWS => _il_type(23; size = 24)),
        "arrays" => Dict{String,Any}(_IL_VEC => merge(_il_type(22; size = 24), Dict{String,Any}(
            "version" => 1, "make_symbol" => "replibuild_own_arrmake_22", "data_symbol" => "replibuild_own_arrdata_22", "builds" => true,
            "view" => false, "text" => false, "plain" => true, "writes" => false, "depth" => 1, "strides" => Any[],
            "leaf" => Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int"))),
            _IL_ROWS => merge(_il_type(23; size = 24), Dict{String,Any}(
            "version" => 1, "make_symbol" => "replibuild_own_arrmake_23", "data_symbol" => "replibuild_own_arrdata_23", "builds" => true,
            "view" => false, "text" => false, "plain" => true, "writes" => false, "depth" => 2, "strides" => Any[24],
            "leaf" => Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int")))),
        "fixed_arrays" => Dict{String,Any}(_IL_ARR => Dict{String,Any}("version" => 1, "size" => 8, "align" => 4, "counts" => Any[2],
            "elem" => Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int"))))
    lists && (own["lists"] = Dict{String,Any}(
        _il("int") => _il_entry(1), _il("double") => _il_entry(2; size = 8, align = 8, kind = 4, type = "double"),
        _il("il::Color") => _il_entry(3; kind = 8, type = "il::Color"),
        _il("il::Pt") => _il_entry(4; size = 16, align = 8, kind = 12, type = "il::Pt"),
        # (Its row before the one it holds: the constants are written the other way round.)
        _il(_std("int")) => _il_entry(0; size = 16, align = 8, kind = 12, type = _std("int"), list = true),
        _il("std::$_IL_BOX") => _il_entry(5; size = 16, align = 8, kind = 12, type = "std::$_IL_BOX", plain = false, ends = true),
        _il("std::$_IL_STR") => _il_entry(6; size = 32, align = 8, kind = 12, type = "std::$_IL_STR", plain = false, ends = true, text = true)))
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "il"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))
    meta = Dict{String,Any}("functions" => fns, "globals" => Dict{String,Any}(), "struct_definitions" => structs, "record_abi" => abi,
                            "ownership" => own)
    res = redirect_stdout(devnull) do
        _IL_W.generate_introspective_module_cpp(cfg, lib, meta, "Il", _IL_W.create_type_registry(cfg), true)
    end
    return res isa Tuple ? String(first(res)) : String(res)
end

# Every overload of the wrapper as a method that says which one ran, in a
# module that has the types the signatures name.
function _il_methods(code)
    mod = Module()
    Core.eval(mod, :(const RepliBuild = $RepliBuild))
    Core.eval(mod, :(struct Pt; x::Clonglong; y::Cdouble; end))
    Core.eval(mod, :(primitive type Color <: RepliBuild.OpenEnums.OpenEnum{Cint} 32 end))
    sigs = Dict{String,String}()
    tags = Dict{Method,Symbol}()
    for m in eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\nfunction (\w+)\(([^\n]*)\)(?:::[^\n]+)?\n", code)
        (sym, name, sig) = String.(m.captures)
        for t in eachmatch(r"\b(?:initializer_list|array|vector|shared_ptr)_\w+", sig)
            n = Symbol(t.match)
            isdefined(mod, n) || Core.eval(mod, :(struct $n; p::Ptr{Cvoid}; n::Csize_t; end))
        end
        f = Core.eval(mod, Meta.parse("$name($sig) = nothing"))
        for d in Base.invokelatest(methods, f)
            get!(tags, d, Symbol(sym))
        end
        sigs[sym] = sig
    end
    return (mod, sigs, tags)
end

# Which overload Julia calls for `args`, asked without calling (or compiling) it.
function _il_call(tags, @nospecialize(f), args::Vector{Any})
    T = Tuple{Any[typeof(x) for x in args]...}
    m = try Base.invokelatest(which, f, T) catch; nothing end
    m === nothing || return tags[m]
    return any(d -> Tuple{typeof(f),fieldtypes(T)...} <: d.sig, Base.invokelatest(methods, f)) ? :AMBIGUOUS : :NONE
end

# A value of each kind a caller passes.
_il_values(mod) = Base.invokelatest() do
    P = getfield(mod, :Pt); C = getfield(mod, :Color)
    L(n) = getfield(mod, n)(Ptr{Cvoid}(8), 1)
    k = _IL_CO.Kind("shared_ptr<il::Box>", 16, 8, false, true, true, "e", "c", "m")
    box = _IL_CO.born!(_IL_CO.Owned{NTuple{16,UInt8}}(k))
    red = reinterpret(C, Cint(0))
    Pair{String,Any}["Vector{Cint}" => Cint[1, 2], "Vector{Int}" => [1, 2], "a range" => 1:2, "Vector{Cdouble}" => [1.5, 2.5],
        "Vector{UInt8}" => UInt8[1, 0], "Vector{Any}" => Any[1, 2], "Vector{Pt}" => [P(1, 2.0)], "Vector{Color}" => [red],
        "Vector{String}" => ["a"], "Vector of boxes" => [box, box], "Vector of pointers" => Ptr{UInt8}[C_NULL],
        "Vector{Vector{Cint}}" => [Cint[1], Cint[2, 3]], "Vector{Vector{Int}}" => [[1], [2, 3]], "a vector of tuples" => [(Cint(1),), (Cint(2),)],
        "((1, 2), (3,))" => ((1, 2), (3,)), "((Cint,), Vector{Cint})" => ((Cint(1),), Cint[2]),
        "(1, 2)" => (1, 2), "(Cint, Cint)" => (Cint(1), Cint(2)), "(1.5,)" => (1.5,), "(1, 2, 3)" => (1, 2, 3), "()" => (),
        "(\"a\",)" => ("a",), "(box,)" => (box,), "a string" => "abc", "3" => 3, "Cint(3)" => Cint(3), "2.5" => 2.5,
        "Ptr{Cint}" => Ptr{Cint}(8), "C_NULL" => C_NULL, "Ref{Cint}" => Ref(Cint(1)), "Ref of a tuple" => Ref((Cint(1), Cint(2))),
        "Pt" => P(1, 2.0), "Color" => red, "a box" => box, "the ints struct" => L(:initializer_list_int),
        "Ref of it" => Ref(L(:initializer_list_int))]
end

# Whether a position takes `x`: what its body does with it (`JITManager.pointer_arg`,
# `CxxArrays`), asked of the runtime itself; a value position by its own signature.
function _il_takes(mod, p::Symbol, x)
    ok(f) = try f(); true catch; false end
    ptr(P) = ok(() -> RepliBuild.JITManager.pointer_arg(P, x))
    Base.invokelatest() do
        p === :vec ? (x isa AbstractVector ? ok(() -> _IL_CA._converted(Cint, x)) : ptr(Ptr{RepliBuild.JITManager.Opaque})) :
        p === :rows ? (x isa AbstractVector ? (all(e -> e isa AbstractVector, x) && ok(() -> foreach(e -> _IL_CA._converted(Cint, e), x))) :
                                              ptr(Ptr{RepliBuild.JITManager.Opaque})) :
        p === :arr ? (x isa Tuple ? ok(() -> _IL_CA.fixed_tuple(NTuple{2,Cint}, x)) : ptr(Ptr{RepliBuild.JITManager.Opaque})) :
        p === :intp ? ptr(Ptr{Cint}) : p === :pointp ? ptr(Ptr{getfield(mod, :Pt)}) : p === :void ? ptr(Ptr{Cvoid}) :
        p === :text ? ptr(Cstring) : p === :argv ? (ptr(Ptr{Ptr{UInt8}}) || x isa Vector{String}) :
        p === :color ? ok(() -> Cint(x)) : p === :box ? (x isa _IL_CO.Owned || x isa Ptr) :
        p === :int ? x isa Integer : p === :double ? x isa Cdouble : p === :point ? x isa getfield(mod, :Pt) :
        (p === :ints && x isa getfield(mod, :initializer_list_int)) ||
        ((x isa AbstractVector || x isa Tuple) &&
         (p === :nested ? all(e -> (e isa AbstractVector || e isa Tuple) && all(i -> i isa Integer, e), x) : p === :ints || p === :colors ? all(e -> e isa Union{Integer,Base.Enum}, x) : p === :doubles ? all(e -> e isa Real, x) :
          p === :points ? all(e -> e isa getfield(mod, :Pt), x) : p === :boxes ? all(e -> e isa _IL_CO.Owned, x) :
          all(e -> e isa AbstractString, x)))
    end
end

@testset "Julia's dispatch, before and after" begin
    (before, bsigs, btags) = _il_methods(_il_wrapper(false))
    (after, asigs, atags) = _il_methods(_il_wrapper(true))
    n_functions = sum(length(ms) for (_, ms) in _IL_SETS)
    @test length(bsigs) == length(asigs) == n_functions        # no overload of either wrapper is lost
    @test !any(s -> occursin("Tuple,", s) || occursin("Tuple{Vararg", s), values(bsigs))
    params = Dict("_Z$(length(n))$(n)_$(i)_$(join(ps, '_'))" => ps for (n, ms) in _IL_SETS for (i, ps) in enumerate(ms))
    lists = (:nested, :ints, :doubles, :colors, :points, :boxes, :strings)
    table = Dict{Tuple{String,String},Tuple{Symbol,Symbol}}()
    (calls, kept, gained) = (0, 0, 0)
    # What each position takes of each value, asked once.
    (vb, va) = (_il_values(before), _il_values(after))
    taken = Dict((m, p, i) => _il_takes(mod, p, vs[i].second)
                 for (m, mod, vs) in ((:before, before, vb), (:after, after, va)), p in keys(_IL_P), i in eachindex(vb))
    for (name, members) in _IL_SETS
        arity = length(members[1])
        (fb, fa) = Base.invokelatest(() -> (getfield(before, Symbol(name)), getfield(after, Symbol(name))))
        for idx in Iterators.product(ntuple(_ -> eachindex(vb), arity)...)
            calls += 1
            b = _il_call(btags, fb, Any[vb[i].second for i in idx])
            a = _il_call(atags, fa, Any[va[i].second for i in idx])
            what = join((vb[i].first for i in idx), ", ")
            table[(name, what)] = (b, a)
            # A call that reached a function which took what it was given
            # reaches the same one, and never two.
            worked = haskey(params, String(b)) &&
                     all(k -> taken[(:before, params[String(b)][k], idx[k])], 1:arity)
            if worked
                kept += 1
                a == b || @test (name, what, b) == (name, what, a)
            end
            # No call that one of the functions takes is left between two. An
            # empty tuple beside two lists is one C++ cannot place either; a
            # call neither takes was an error and is one.
            if a === :AMBIGUOUS
                takers = [i for (i, ps) in enumerate(members)
                          if all(k -> taken[(:after, ps[k], idx[k])], 1:arity)]
                length(takers) == 1 && @test (name, what, takers) == (name, what, a)
                length(takers) > 1 && @test (name, what) in (("two", "()"), ("depth", "()"))
            end
            if a !== b
                # What moved, moved to a list, for a vector or a tuple.
                gained += 1
                (a === :AMBIGUOUS || (haskey(params, String(a)) && any(p -> p in lists, params[String(a)]))) || @test (name, what, b, a) === nothing
            end
        end
    end
    n = length(_il_values(before))
    @test calls == sum(n^length(ms[1]) for (_, ms) in _IL_SETS)
    @test kept > 150 && gained > 500
    tag(name, i) = Symbol(only(k for k in keys(params) if startswith(k, "_Z$(length(name))$(name)_$(i)_")))
    goes(name, what) = table[(name, what)][2]
    # The table a reader of the manual can rely on. (1: the list.)
    for (name, what, to) in (
            ("alone", "Vector{Cint}", 1), ("alone", "Vector{Int}", 1), ("alone", "a range", 1), ("alone", "(1, 2)", 1), ("alone", "()", 1),
            ("vector", "Vector{Cint}", 2), ("vector", "Vector{Int}", 2), ("vector", "(1, 2)", 1), ("vector", "()", 1),
            ("dvector", "Vector{Cint}", 2), ("dvector", "(1.5,)", 1),
            ("array", "(1, 2)", 2), ("array", "Vector{Cint}", 1), ("array", "Vector{Int}", 1),
            ("intp", "Vector{Cint}", 2), ("intp", "(1, 2)", 1), ("intp", "Ptr{Cint}", 2),
            ("dintp", "Vector{Cint}", 2), ("dintp", "Vector{Cdouble}", 1), ("dintp", "(1.5,)", 1),
            ("pointp", "Vector{Pt}", 2), ("void", "Vector{Cint}", 2), ("void", "(1, 2)", 1),
            ("text", "Vector{UInt8}", 2), ("text", "a string", 2), ("text", "Vector{Cint}", 1), ("text", "(1, 2)", 1),
            ("argv", "Vector{String}", 2), ("argv", "(\"a\",)", 1),
            ("enum", "Vector{Cint}", 1), ("enum", "Color", 2), ("enum", "3", 2),
            ("box", "Vector of boxes", 1), ("box", "(box,)", 1), ("box", "a box", 2),
            ("two", "Vector{Cint}", 1), ("two", "Vector{Cdouble}", 2), ("two", "(1.5,)", 2), ("two", "(Cint, Cint)", 1),
            ("three", "Vector{Cint}", 2), ("three", "(1, 2)", 3), ("three", "the ints struct", 1),
            ("onepoint", "Vector{Pt}", 1), ("onepoint", "Pt", 2), ("scalars", "Vector{Int}", 1), ("scalars", "3", 2), ("scalars", "2.5", 3),
            ("depth", "Vector{Cint}", 1), ("depth", "Vector{Vector{Cint}}", 2), ("depth", "a vector of tuples", 2),
            ("depth", "((Cint,), Vector{Cint})", 2), ("depth", "(Cint, Cint)", 1),
            ("rows", "Vector{Vector{Cint}}", 2), ("rows", "Vector{Vector{Int}}", 2), ("rows", "((1, 2), (3,))", 1),
            ("rows", "((Cint,), Vector{Cint})", 1), ("deep3", "((1, 2), (3,))", 3), ("deep3", "Vector{Vector{Cint}}", 2),
            ("second", "(1, 2), 3", 1), ("second", "Vector{Cint}, 2.5", 2))
        @test (name, what, goes(name, what)) == (name, what, tag(name, to))
    end
    # Neither of two lists Julia cannot tell apart, and no conversion picks
    # between two it can.
    @test goes("same", "Vector{Cint}") === goes("same", "(1, 2)") === :NONE
    @test goes("two", "Vector{Int}") === :NONE
    @test goes("two", "()") === :AMBIGUOUS
end

@testset "the wrapper's text" begin
    (old, new) = (_il_wrapper(false), _il_wrapper(true))
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(new).args)
    @test !occursin("RB_LIST", old) && !occursin("list_arg", old)
    body(code, sym) = String(match(Regex("- Mangled symbol: `$sym`\n\"\"\"\n(function .*?\nend\n)", "s"), code).captures[1])
    b = body(new, "_Z5alone_1_ints")
    int = RepliBuild.CxxFunctions._scalar(2, 4)
    @test occursin("function alone(a1::Union{AbstractVector, Tuple, initializer_list_int})", b)
    @test occursin("_rb_l1 = RepliBuild.CxxArrays.list_arg($int, _RB_LIST_1, a1)", b)
    @test occursin("RepliBuild.CxxArrays.list_value(initializer_list_int, _rb_l1)", b)
    @test occursin("(try GC.@preserve _rb_l1 ", b) && occursin(" finally RepliBuild.CxxArrays.list_end!(_rb_l1) end)", b)
    @test occursin("list_arg(NTuple{16, UInt8}, _RB_LIST_5, a1)", body(new, "_Z3box_1_boxes"))
    @test occursin("list_arg(String, _RB_LIST_6, a1)", body(new, "_Z4argv_1_strings"))
    # A position that takes neither is what it was, to the byte.
    @test body(new, "_Z5three_1_ints") == body(old, "_Z5three_1_ints")
    @test body(new, "_Z4same_1_ints") == body(old, "_Z4same_1_ints")
    # The constants: sorted, one per type the text names, each with its kind.
    ids = [parse(Int, m.captures[1]) for m in eachmatch(r"\nconst _RB_LIST_(\d+) = ", new)]
    @test ids == [1, 0, 2, 4, 5, 6]                                    # colors (3) is named nowhere: two alike
    @test occursin("const _RB_LIST_5 = RepliBuild.CxxArrays.List(\"initializer_list<std::shared_ptr<il::Box> >\", 1, 16, 16, _RB_OWN_20, \"\", \"replibuild_own_listmake_5\", LIBRARY_PATH)", new)
    # A list of lists names the inner one's constant, which comes first.
    @test occursin("const _RB_LIST_0 = RepliBuild.CxxArrays.List(\"$(_il(_std("int")))\", 1, 16, 16, _RB_LIST_1, \"\", ", new)
    @test occursin("list_arg(Vector{$int}, _RB_LIST_0, a1)", body(new, "_Z5depth_2_nested"))
    @test occursin("_RB_OWN_21, \"replibuild_own_string_21\", \"replibuild_own_listmake_6\"", new)
    @test occursin("\nconst _RB_OWN_21 = ", new) && !occursin("\nconst _RB_OWN_21 = ", old)
    @test first(findfirst("const _RB_OWN_20 = ", new)) < first(findfirst("const _RB_LIST_5 = ", new))
    # A library with no such parameter: the metadata's `lists` moves nothing.
    none = ["vector" => [[:vec], [:int]], "array" => [[:arr]], "text" => [[:text]]]
    strip_time(s) = replace(s, r"(?:# Generated:|\"generated_at\")[^\n]*" => "", r"/tmp/[^\"/]*" => "", r"jl_\w+" => "")
    @test strip_time(_il_wrapper(true; sets = none)) == strip_time(_il_wrapper(false; sets = none))
end

# ── The runtime ──────────────────────────────────────────────────────────────

# Standing in for the build's functions: the list is the two words in the
# order (pointer, count); an element object is two words, a value and its own
# address, and building or ending one is written down.
const _IL_LIVE = Set{Ptr{Cvoid}}()
const _IL_LOG = Tuple{Symbol,Int}[]
_il_make(d::Ptr{Cvoid}, p::Ptr{Cvoid}, n::Csize_t)::Cint =
    (n == 99 && return Cint(2); unsafe_store!(Ptr{Ptr{Cvoid}}(d), p); unsafe_store!(Ptr{Csize_t}(d), n, 2); Cint(0))
_il_copy(d::Ptr{Cvoid}, s::Ptr{Cvoid})::Cint =
    (v = unsafe_load(Ptr{Int}(s)); v < 0 && return Cint(1);
     unsafe_store!(Ptr{Int}(d), v); unsafe_store!(Ptr{Ptr{Cvoid}}(d), d, 2); push!(_IL_LIVE, d); push!(_IL_LOG, (:copy, v)); Cint(0))
_il_end(p::Ptr{Cvoid})::Cvoid = (push!(_IL_LOG, (p in _IL_LIVE ? :end : :twice, unsafe_load(Ptr{Int}(p)))); delete!(_IL_LIVE, p); nothing)
_il_text(d::Ptr{Cvoid}, s::Ptr{UInt8}, n::Csize_t)::Cint =
    (unsafe_store!(Ptr{Int}(d), Int(n)); unsafe_store!(Ptr{Ptr{Cvoid}}(d), d, 2); push!(_IL_LIVE, d); push!(_IL_LOG, (:text, Int(n))); Cint(0))

function _il_list(elem_size, kind; text = "")
    l = _IL_CA.List("initializer_list<T>", 1, 16, elem_size, kind, text, "m", "lib")
    l.maker = @cfunction(_il_make, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t))
    l.texter = isempty(text) ? C_NULL : @cfunction(_il_text, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t))
    l.process = _IL_CO._PROCESS[]
    return l
end
function _il_kind(; copies = true)
    k = _IL_CO.Kind("il::T", 16, 8, true, copies, true, "e", "c", "m")
    k.ender = @cfunction(_il_end, Cvoid, (Ptr{Cvoid},))
    k.copier = @cfunction(_il_copy, Cint, (Ptr{Cvoid}, Ptr{Cvoid}))
    k.process = _IL_CO._PROCESS[]
    return k
end
const _IL_T = Tuple{Int,Int}
function _il_owned(k, v)
    o = _IL_CO.Owned{_IL_T}(k)
    GC.@preserve o unsafe_store!(Ptr{Int}(pointer_from_objref(o)), v)
    p = Ptr{Cvoid}(pointer_from_objref(o))
    push!(_IL_LIVE, p)
    return _IL_CO.live!(o)
end
# What the C++ side would read from a list.
function _il_read(::Type{E}, a) where {E}
    GC.@preserve a begin
        o = _IL_CA.list_pointer(a)
        return E[unsafe_load(Ptr{E}(unsafe_load(Ptr{Ptr{Cvoid}}(o))), i) for i in 1:unsafe_load(Ptr{Csize_t}(o), 2)]
    end
end

@testset "the runtime: plain elements" begin
    l = _il_list(4, nothing)
    arg(x) = _IL_CA.list_arg(Cint, l, x)
    for x in (Cint[1, 2, 3], [1, 2, 3], 1:3, (1, 2, 3), (0x01, 2, big(3)), Any[1, 2, 3], view([0, 1, 2, 3], 2:4))
        a = arg(x)
        @test a isa _IL_CA.ListArg && _il_read(Cint, a) == [1, 2, 3]
        @test _IL_CA.list_end!(a) === nothing
    end
    @test isempty(_il_read(Cint, arg(()))) && isempty(_il_read(Cint, arg(Int[])))
    # The caller's memory is not what C++ is given.
    v = Cint[1, 2]
    a = arg(v)
    @test pointer(a.elements) != pointer(v)
    @test_throws InexactError arg([1, 2^40])
    @test_throws InexactError arg((1.5,))
    @test_throws MethodError arg(["a"])
    @test _il_read(Bool, _IL_CA.list_arg(Bool, _il_list(1, nothing), (true, 0))) == [true, false]
    @test _il_read(Ptr{Cvoid}, _IL_CA.list_arg(Ptr{Cvoid}, _il_list(8, nothing), (Ptr{Cint}(8), C_NULL))) == [Ptr{Cvoid}(8), C_NULL]
    # What is no vector and no tuple passes as it came.
    for x in (Ptr{Cvoid}(8), Ref(1), 7, "text")
        @test arg(x) === x && _IL_CA.list_pointer(x) === x && _IL_CA.list_value(Int, x) === x && _IL_CA.list_end!(x) === nothing
    end
    # By value: the bytes, as the wrapper's struct of that size.
    (p, n) = GC.@preserve a _IL_CA.list_value(Tuple{Ptr{Cvoid},Csize_t}, a)
    @test p == pointer(a.elements) && n == 2
    @test_throws ErrorException _IL_CA.list_value(NTuple{3,Int}, a)
    # Neither order of the words gave a list of them: an error, and no call.
    e = try arg(1:99); nothing catch e; e end
    @test e isa ErrorException && occursin("was not made over 99 element(s) (status 2)", e.msg)
    # A wrapper of another build.
    @test_throws ErrorException _IL_CA.list_arg(Int64, l, [1])
    missing_fn = _IL_CA.List("L", 1, 16, 4, nothing, "", "replibuild_own_listmake_99", Base.libllvm_path())
    e = try _IL_CA.list_arg(Cint, missing_fn, [1]); nothing catch e; e end
    @test e isa ErrorException && occursin("replibuild_own_listmake_99", e.msg) && occursin("not from the same build", e.msg)
end

@testset "the runtime: elements that are objects" begin
    k = _il_kind()
    l = _il_list(16, k)
    arg(x) = _IL_CA.list_arg(_IL_T, l, x)
    (a, b) = (_il_owned(k, 1), _il_owned(k, 2))
    empty!(_IL_LOG)
    x = arg([a, b, a])
    values = _il_read(_IL_T, x)
    @test first.(values) == [1, 2, 1]
    # Built where it is, not moved there: each holds its own address.
    @test last.(values) == [Int(pointer(x.elements)) + 16 * (i - 1) for i in 1:3]
    @test _IL_LOG == [(:copy, 1), (:copy, 2), (:copy, 1)]
    _IL_CA.list_end!(x)
    @test _IL_LOG[4:end] == [(:end, 1), (:end, 2), (:end, 1)]        # last first
    _IL_CA.list_end!(x)
    finalize(x)
    @test length(_IL_LOG) == 6                                       # once
    @test _IL_CO.isalive(a) && _IL_CO.isalive(b)
    # The third cannot be made (its copy throws, it is another thing, it is
    # null): the two before it are ended, and that error is thrown.
    bad = _il_owned(k, -1)
    for (third, E) in ((bad, ErrorException), ("text", MethodError), (C_NULL, ArgumentError))
        empty!(_IL_LOG)
        @test_throws E arg(Any[a, b, third])
        @test _IL_LOG == [(:copy, 1), (:copy, 2), (:end, 2), (:end, 1)]
    end
    # A list nothing was called with (an argument after it was refused) is
    # ended when Julia collects it.
    empty!(_IL_LOG)
    y = arg((a,))
    finalize(y)
    @test _IL_LOG == [(:copy, 1), (:end, 1)]
    # Not made over its elements: they are ended.
    empty!(_IL_LOG)
    @test_throws ErrorException arg(fill(a, 99))
    @test count(==((:copy, 1)), _IL_LOG) == count(==((:end, 1)), _IL_LOG) == 99
    # `move`: copied, and spent when the call is over, not before.
    c = _il_owned(k, 3)
    z = arg((_IL_CO.move(c), a))
    @test _IL_CO.isalive(c)
    _IL_CA.list_end!(z)
    @test !_IL_CO.isalive(c) && _IL_CO.isalive(a)
    @test_throws ArgumentError arg((c,))
    # An address, and the bytes as a value.
    empty!(_IL_LOG)
    w = GC.@preserve b arg((Ptr{Cvoid}(pointer_from_objref(b)), (4, 0)))
    @test first.(_il_read(_IL_T, w)) == [2, 4]
    _IL_CA.list_end!(w)
    # Another type's object, and a type C++ does not copy.
    other = _IL_CO.live!(_IL_CO.Owned{_IL_T}(_IL_CO.Kind("il::U", 16, 8, false, true, true, "e", "c", "m")))
    @test_throws ArgumentError arg((other,))
    @test_throws ArgumentError _IL_CA.list_arg(_IL_T, _il_list(16, _il_kind(copies = false)), (a,))
    foreach(_IL_CO.release!, (a, b, bad))
    @test isempty(_IL_LIVE) && !any(e -> e[1] === :twice, _IL_LOG)
end

@testset "the runtime: lists of lists" begin
    # What C++ would read: each element of the block is a list's two words.
    rows(::Type{E}, a) where {E} = [E[unsafe_load(Ptr{E}(Ptr{Cvoid}(p)), i) for i in 1:n] for (p, n) in _il_read(Tuple{UInt,UInt}, a)]
    outer(inner) = _il_list(16, inner)
    l = outer(_il_list(4, nothing))
    arg(x) = _IL_CA.list_arg(Vector{Cint}, l, x)
    for x in ([[1, 2], Int[], [3]], ((1, 2), (), (3,)), Any[Cint[1, 2], (), 3:3])
        a = arg(x)
        @test GC.@preserve(a, rows(Cint, a)) == [[1, 2], [], [3]]
        @test _IL_CA.list_end!(a) === nothing
    end
    @test isempty(_il_read(Tuple{UInt,UInt}, arg(())))
    @test_throws InexactError arg([[1], [2^40]])
    e = try arg([1, 2]); nothing catch e; e end
    @test e isa ArgumentError && occursin("whose elements are lists themselves", e.msg)
    @test_throws ErrorException _IL_CA.list_arg(Cint, l, [[1]])           # a wrapper of another build
    three = outer(outer(_il_list(4, nothing)))
    a = _IL_CA.list_arg(Vector{Vector{Cint}}, three, [[[1], [2, 3]], []])
    @test length.(getfield.(a.inner, :inner)) == [2, 0]
    @test GC.@preserve(a, rows(Cint, a.inner[1])) == [[1], [2, 3]]

    # Objects at the bottom: each copied into its own row's block, ended once.
    k = _il_kind()
    ol = outer(_il_list(16, k))
    oarg(x) = _IL_CA.list_arg(Vector{_IL_T}, ol, x)
    (p, q, bad) = (_il_owned(k, 1), _il_owned(k, 2), _il_owned(k, -1))
    empty!(_IL_LOG)
    b = oarg([[p, q], (), (p,)])
    @test GC.@preserve(b, [first.(r) for r in rows(_IL_T, b)]) == [[1, 2], [], [1]]
    @test _IL_LOG == [(:copy, 1), (:copy, 2), (:copy, 1)]
    _IL_CA.list_end!(b)
    _IL_CA.list_end!(b)
    @test _IL_LOG[4:end] == [(:end, 1), (:end, 2), (:end, 1)]
    # Halfway through the second row: that row's and the first one's end.
    empty!(_IL_LOG)
    @test_throws ErrorException oarg([[p, q], [p, bad]])
    @test _IL_LOG == [(:copy, 1), (:copy, 2), (:copy, 1), (:end, 1), (:end, 2), (:end, 1)]
    # The outer list not made over them.
    empty!(_IL_LOG)
    @test_throws ErrorException oarg(fill([p], 99))
    @test count(x -> x[1] === :copy, _IL_LOG) == count(x -> x[1] === :end, _IL_LOG) == 99
    # `move` inside a row is spent with the call, and not when it was not made.
    r = _il_owned(k, 5)
    @test_throws ErrorException oarg([[_IL_CO.move(r)], [bad]])
    @test _IL_CO.isalive(r)
    c = oarg([[_IL_CO.move(r)]])
    @test _IL_CO.isalive(r)
    _IL_CA.list_end!(c)
    @test !_IL_CO.isalive(r)
    foreach(_IL_CO.release!, (p, q, bad))
    @test isempty(_IL_LIVE) && !any(x -> x[1] === :twice, _IL_LOG)
end

@testset "the runtime: strings" begin
    l = _il_list(16, _il_kind(); text = "t")
    empty!(_IL_LOG)
    a = _IL_CA.list_arg(String, l, ["abc", SubString("xhellox", 2, 6), ""])
    @test first.(_il_read(_IL_T, a)) == [3, 5, 0]
    _IL_CA.list_end!(a)
    @test _IL_LOG == [(:text, 3), (:text, 5), (:text, 0), (:end, 0), (:end, 5), (:end, 3)]
    empty!(_IL_LOG)
    e = try _IL_CA.list_arg(String, l, ("ab", 3)); nothing catch e; e end
    @test e isa ArgumentError && occursin("whose elements are strings", e.msg)
    @test _IL_LOG == [(:text, 2), (:end, 2)] && isempty(_IL_LIVE)
end
