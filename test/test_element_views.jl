# test/test_element_views.jl — a Julia vector where C++ takes a view of elements
# (2026-12-23). Toolchain-free: metadata and IR shaped like what clang 23 writes.
#
#   * A type that MAY be a view is nominated by `FunctionGen.element_view_key`: a
#     `span<…>` by name, or a record whose own declarations look like one. A view of
#     characters is the text path's.
#   * The build puts it to its compiler with an array's question; what the compiler says
#     owns its elements is no view (`OwnershipViews.jl`), whatever it declares.
#   * GeneratorCpp acts on that answer (`ViewsCpp.jl`), and `RepliBuild.CxxViews` makes and
#     reads one.
#
# The live calls are devtests' test_element_views_live.jl.

using Test
using RepliBuild

const _EV_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _EV_OU = RepliBuild.OwnershipUnit
const _EV_W = RepliBuild.Wrapper
const _EV_V = RepliBuild.CxxViews
const _EV_ANY = "18446744073709551615UL"

_ev_row(sym; access = "public") = Dict{String,Any}("symbol" => sym, "accessibility" => access, "deleted" => false)
_ev_abi(cls, ctor; access = "public", pass = "value", more = String[]) = Dict{String,Any}(
    "pass" => pass, "scope" => "ev", "byte_size" => "0x10",
    "constructors" => Any[_ev_row("_ZN2ev$(cls)C4$(ctor)"; access)],
    "methods" => Any[_ev_row("_ZNK2ev$(cls)$(m)Ev") for m in vcat(["4data", "4size"], more)])
_ev_def(members...) = Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => "ev", "decl_files" => Any["ev.hpp"],
    "members" => Any[Dict{String,Any}("name" => "m$i", "c_type" => t, "julia_type" => "Any", "offset" => i, "size" => 8)
                     for (i, t) in enumerate(members)])
const _EV_ABI = Dict{String,Any}(
    "Slice<int>" => _ev_abi("5SliceIiE", "EPim"),
    "Tagged" => _ev_abi("6Tagged", "B3fooEPim"),
    "Text" => _ev_abi("4Text", "EPKcm"),
    "Closed" => _ev_abi("6Closed", "EPim"; access = "private"),
    "Inline" => _ev_abi("6Inline", "EPKim"),
    "Owner" => _ev_abi("5Owner", "EPKim"; pass = "reference"),
    "OwnVector" => _ev_abi("9OwnVector", "EPKim"; pass = "reference", more = ["5begin", "3end"]),
    "Nested" => _ev_abi("6Nested", "EPim"),
    "Plain" => Dict{String,Any}("pass" => "value"))
const _EV_STRUCTS = Dict{String,Any}(
    "Slice<int>" => _ev_def("int*", "size_t"), "Tagged" => _ev_def("int *const", "size_t"), "Text" => _ev_def("const char*", "size_t"),
    "Closed" => _ev_def("int*", "size_t"), "Inline" => _ev_def("int[4]", "size_t"), "Owner" => _ev_def("int*", "size_t"),
    "OwnVector" => _ev_def("int*", "size_t"), "Nested" => _ev_def("Slice<int>", "int"), "Plain" => _ev_def("int*", "size_t"))

@testset "which types may be a view of elements" begin
    key(c) = _EV_FG.element_view_key(c, _EV_STRUCTS, _EV_ABI)
    span = "span<const int, $_EV_ANY>"
    for c in (span, "const $span&", "$span&&", "$span&", "std::$span", "const std::$span&")
        @test key(c) == span
    end
    @test key("const ev::Slice<int>&") == "Slice<int>" == key("Slice<int>")
    @test key("Tagged") == "Tagged"
    @test key("Nested") == "Nested"                     # the pointer is a member's
    @test key("const Owner&") == "Owner"                # only nominated: the compiler refuses it
    for c in ("$span*", "$span[2]", "const Slice<int>*", "int", "", "void", "vector<int, std::allocator<int> >",
              "Text", "const Text&", "Closed", "Inline", "Plain", "Unknown", "myspan<int>",
              "basic_string_view<char, std::char_traits<char> >", "function<void (Slice<int> &)>")
        @test (c, key(c)) == (c, nothing)
    end
    # A class that owns its elements and can be walked is asked about as a container.
    @test key("OwnVector") == "OwnVector"
    nominee(abi) = _EV_OU._elem_view_nominee("const OwnVector&", _EV_STRUCTS, abi)
    @test nominee(_EV_ABI) === nothing
    # ...with no such fact too (Jolt's `Array`), and as a view where C++ passes its bytes.
    pass(p) = merge(_EV_ABI, Dict("OwnVector" => merge(_EV_ABI["OwnVector"], Dict("pass" => p))))
    @test nominee(pass(nothing)) === nothing
    @test nominee(pass("value")) == "OwnVector"
    @test _EV_OU._elem_view_nominee("const Owner&", _EV_STRUCTS, _EV_ABI) == "Owner"
end

_ev_fn(name, mangled, demangled, ret, params...; class = "ev") = Dict{String,Any}(
    "name" => name, "mangled" => mangled, "demangled" => demangled, "class" => class, "is_method" => false, "is_vararg" => false,
    "has_object_pointer" => false, "parameters_source" => "dwarf", "return_type_source" => "dwarf",
    "parameters" => Any[Dict{String,Any}("name" => "a$i", "c_type" => c, "julia_type" => "Any") for (i, c) in enumerate(params)],
    "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => "Any"))
const _EV_FNS = Any[
    _ev_fn("sum", "_ZN2ev3sumESt4spanIKiLm18446744073709551615EE", "ev::sum(std::span<int const, 18446744073709551615ul>)", "long",
           "span<const int, $_EV_ANY>"),
    _ev_fn("fill", "_ZN2ev4fillERKNS_5SliceIiEE", "ev::fill(ev::Slice<int> const&)", "void", "const Slice<int>&"),
    _ev_fn("kept", "_ZN2ev4keptEv", "ev::kept()", "Slice<int>"),
    _ev_fn("own", "_ZN2ev3ownERKNS_5OwnerE", "ev::own(ev::Owner const&)", "long", "const Owner&"),
    _ev_fn("grow", "_ZN2ev4growERNS_6NestedE", "ev::grow(ev::Nested&)", "void", "Nested&")]

@testset "the rows of the unit" begin
    plan = _EV_OU.plan(_EV_FNS, _EV_STRUCTS, _EV_ABI)
    rows = plan["candidates"]
    of(k) = [r for r in rows if r["key"] == k]
    for k in ("span<const int, $_EV_ANY>", "Slice<int>", "Owner")
        @test !isempty(of(k)) && all(r -> r["elem_view"] == true && r["array_only"] == true && r["array_key"] == k, of(k))
        @test all(r -> _EV_OU.row_kind(r) === :array, of(k))
    end
    @test any(r -> r["expr"] == "std::span<const int, $_EV_ANY>" && "<span>" in r["headers"], of("span<const int, $_EV_ANY>"))
    # A reference the function may write is no view made for a call.
    @test isempty(of("Nested"))
    # A class some function takes by value through an address owns something: a plain row.
    by_value = _EV_OU.plan(vcat(_EV_FNS, Any[_ev_fn("eat", "_ZN2ev3eatENS_5OwnerE", "ev::eat(ev::Owner)", "void", "Owner")]),
                           _EV_STRUCTS, _EV_ABI)["candidates"]
    @test all(r -> _EV_OU.row_kind(r) === :plain, (r for r in by_value if r["key"] == "Owner"))
    # A library with none has no such row, and its unit no such text.
    @test !any(r -> haskey(r, "elem_view"), _EV_OU.plan(_EV_FNS[5:5], _EV_STRUCTS, _EV_ABI)["candidates"])
end

# The IR a compiled unit states its answers in: `flags` as an array's.
function _ev_ir(rows)
    io = IOBuffer()
    for (id, size, own, flags) in rows
        println(io, "define weak_odr void @_ZN16replibuild_force9own_factsILy$(id)ELy$(size)ELy8ELy$(own)EEEvv() {")
        println(io, "define weak_odr void @_ZN16replibuild_force9arr_factsILy$(id)ELy1ELy$(flags)ENS_9arr_codesIJLy1ELy4ELy4ELy2EEEEEEvv() {")
        println(io, "define weak_odr void @_ZN16replibuild_force8arr_leafILy$(id)EiEEvv() {")
        for h in ("end", "copy", "move", "arrmake", "arrdata")
            println(io, "define i32 @replibuild_own_$(h)_$(id)() {")
        end
    end
    path = tempname() * ".ll"
    write(path, take!(io))
    return path
end
const _EV_ALL = _EV_OU.ARR_IS | _EV_OU.ARR_BUILDS | _EV_OU.ARR_PLAIN

function _ev_metadata()
    plan = _EV_OU.plan(_EV_FNS, _EV_STRUCTS, _EV_ABI)
    rows = _EV_OU.winners(plan["candidates"])
    flags = Dict("Owner" => _EV_ALL, "Slice<int>" => _EV_ALL | _EV_OU.ARR_VIEW | _EV_OU.ARR_WRITES)
    ir = _ev_ir([(r["id"], 16, _EV_OU.COPYABLE | _EV_OU.MOVABLE | (r["key"] == "Owner" ? _EV_OU.ENDS : _EV_OU.BITWISE),
                  get(flags, r["key"], _EV_ALL | _EV_OU.ARR_VIEW)) for r in rows])
    checked = _EV_OU.checked!(Dict{String,Any}("rows" => rows, "skipped" => Dict{String,Any}[]), ir)
    return _EV_OU.metadata(checked, _EV_STRUCTS, _EV_ABI)
end

@testset "the compiler's answer decides" begin
    own = _ev_metadata()
    views = own["element_views"]
    @test sort!(collect(keys(views))) == ["Slice<int>", "span<const int, $_EV_ANY>"]
    @test views["Slice<int>"]["writes"] && !views["span<const int, $_EV_ANY>"]["writes"]
    @test views["Slice<int>"]["leaf"]["type"] == "int"
    # What owns its elements is none, and says why.
    @test own["not_element_views"] == [Dict{String,Any}("key" => "Owner", "reason" => _EV_OU.NOT_A_VIEW)]
    # Not among the arrays that own theirs, nor among what a wrapper holds and ends.
    @test !haskey(own, "arrays") && !haskey(own, "not_arrays") && isempty(own["types"])
end

@testset "what a wrapper does with one" begin
    views = _ev_metadata()["element_views"]
    plan(k, e = views[k]) = _EV_W._elem_view_plan(k, e, _EV_STRUCTS)
    p = plan("Slice<int>")
    @test (p.jtype, p.vector, p.writes, p.chars, p.extent, p.size, p.builds) == ("Vector{Int32}", "AbstractVector{Int32}", true, false, -1, 16, true)
    @test _EV_W._elem_view_plan("x", nothing, _EV_STRUCTS) === nothing
    # A library built for another convention is refused by name, before any call.
    @test occursin("convention 99", plan("Slice<int>", merge(views["Slice<int>"], Dict{String,Any}("version" => 99))))
    @test occursin("not plain data", plan("Slice<int>", merge(views["Slice<int>"], Dict{String,Any}("plain" => false))))
    ext = _EV_W._view_extent
    @test ext("span<const int, 4UL>") == 4 && ext("span<int, 0>") == 0
    @test ext("span<const int, $_EV_ANY>") == ext("Slice<int>") == ext("Span<std::array<int, 4> >") == -1
    # By value the call needs the module's struct, of the compiler's size.
    @test _EV_W._elem_view_struct(p, "Slice_int", _EV_STRUCTS, ==("Slice_int"))
    @test !_EV_W._elem_view_struct(p, "Slice_int", _EV_STRUCTS, _ -> false)
    @test !_EV_W._elem_view_struct(merge(p, (size = 24,)), "Slice_int", _EV_STRUCTS, _ -> true)
end

@testset "the runtime: what is viewed where it is" begin
    block(E, x; chars = false) = _EV_V._block(E, chars, x)
    v = Cint[1, 2, 3, 4]
    @test block(Cint, v) && block(Cint, @view(v[2:3])) && block(Cint, Memory{Cint}(undef, 2))
    @test !block(Cint, @view(v[1:2:3])) && !block(Cint, 1:3) && !block(Cint, Int64[1]) && !block(Cint, Any[1]) && !block(Cint, UInt32[1])
    # A `char` is a byte of either sign; a signed char is not.
    @test block(Cchar, UInt8[1]; chars = true) && block(Cchar, Int8[1]; chars = true)
    @test block(Cchar, UInt8[1]) == (Cchar === UInt8)
    # The memory of a string is no block a function may write.
    @test !block(UInt8, codeunits("ab"))
    # Anything that is no vector passes through.
    shape = RepliBuild.CxxArrays.Shape(RepliBuild.CxxObjects.Kind("ev::Slice<int>", 16, 8, false, true, true, "e", "c", "m"), 1, 1, Int[], false, 4,
                                       "make", "data", "no such library")
    @test _EV_V.view_arg(Vector{Cint}, shape, true, false, -1, 7) === 7
    @test _EV_V.view_pointer(7) === 7 && _EV_V.view_value(Int, 7) === 7
    e = try _EV_V._refuse_writes(Cdouble, 1:3) catch e; e end
    @test e isa ArgumentError && occursin("Vector{Float64}", e.msg)
end
