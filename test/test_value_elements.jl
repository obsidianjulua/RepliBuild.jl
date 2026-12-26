#!/usr/bin/env julia
# test/test_value_elements.jl — a container whose elements have no address: going
# through one gives values (`std::vector<bool>`) (2026-12-25).
#
#   * the build asks its compiler that question of the types it said are no array and no
#     container, and of the classes inside a container, in a unit of its own: where the
#     answer is no, the unit the library gets is what it was (`ask_values!`);
#   * where it is yes, the row is a container's with functions that copy elements, filed
#     with a convention number an older RepliBuild refuses (`VALUES_VERSION`);
#   * the tree: one such container by itself and inside others, in the types a wrapper names;
#   * the runtime, with C functions made here: reading, writing back into a `BitVector`,
#     a view by index, and an object that says one thing and gives another.
#
# No toolchain. The live calls are devtests' test_value_elements_live.jl.

using Test
using RepliBuild

const _VE_OU = RepliBuild.OwnershipUnit
const _VE_CC = RepliBuild.CxxContainers
const _VE_CO = RepliBuild.CxxObjects
const _VE_W = RepliBuild.Wrapper
const _VE_BITS = "vector<bool, std::allocator<bool> >"

_ve_row(id, key; kw...) = merge(Dict{String,Any}("id" => id, "key" => key, "expr" => "std::" * key, "headers" => String[],
                                                 "from" => "parameter 1 of f", "c_type" => key, "ret" => false, "bytes" => nothing),
                                Dict{String,Any}(String(k) => v for (k, v) in kw))
_ve_array(id, key; kw...) = _ve_row(id, key; array = true, array_only = true, array_key = key, kw...)

# The IR a compiled unit states its rows' facts with, as clang writes it.
function _ve_ir(; arrays = [], containers = [], values = [])
    io = IOBuffer()
    l(n) = "Ly$(n)E"
    head(id, helpers, size) = begin
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9own_factsI$(l(id))$(l(size))$(l(8))$(l(7))EEvv() {")
        foreach(h -> println(io, "define dso_local i32 @replibuild_own_$(h)_$(id)(ptr %0) {"), helpers)
    end
    for (id, flags) in arrays
        head(id, ("end", "copy", "move", "arrmake", "arrdata"), 40)
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9arr_factsI$(l(id))$(l(1))$(l(flags))NS_9arr_codesIJEEEEEvv() {")
    end
    for (id, kind) in containers
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9ctr_factsI$(l(id))$(l(2))NS_9ctr_codesIJ$(l(kind))$(l(0))EEEEEvv() {")
    end
    for (id, version, codes) in values
        head(id, _VE_OU.row_helpers(Dict{String,Any}("container" => true, "values" => true)), 40)
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9val_factsI$(l(id))$(l(version))NS_9val_codesIJ$(join(l.(codes)))EEEEEvv() {")
        println(io, "define weak_odr dso_local void @_ZN16replibuild_force9val_typesI$(l(id))St6vectorIbSaIbEEbEEvv() {")
    end
    path = tempname() * ".ll"
    write(path, String(take!(io)))
    return path
end
const _VE_YES = (_VE_OU.VALUES_VERSION, [1, 3, 1, 1, 1])

@testset "which rows are asked, and what a yes makes of one" begin
    rows() = Dict{String,Any}[_ve_array(1, _VE_BITS; leaf_fixed = true),                             # no array
                              _ve_array(2, "vector<int>"),                                          # an array
                              _ve_row(3, "Bits"; container = true, container_key = "Bits"),         # no container
                              _ve_row(4, "Bag"; container = true, container_key = "Bag"),           # a container
                              _ve_row(5, "part"; part_name = "std::" * _VE_BITS),                   # inside one
                              _ve_row(6, "Token"),                                                  # a class by value: nothing nominated it
                              _ve_array(7, "Span"; elem_view = true)]
    ir = _ve_ir(arrays = [(1, 0), (2, 1), (7, 0)], containers = [(3, 0), (4, 1)])
    asked = Int[]
    rs = rows()
    answer(some) = (append!(asked, [r["id"] for r in some]);
                    Dict(id => (version = _VE_YES[1], codes = _VE_YES[2]) for id in (1, 5)))
    @test _VE_OU.ask_values!(answer, rs, ir)
    @test asked == [1, 3, 5]
    @test [_VE_OU.row_kind(r) for r in rs] == [:values, :array, :container, :container, :values, :plain, :array]
    @test (rs[1]["container_key"], rs[1]["container_only"], haskey(rs[1], "array"), haskey(rs[1], "leaf_fixed")) == (_VE_BITS, true, false, false)
    @test _VE_OU.row_helpers(rs[1]) == ("end", "copy", "move", "valread", "valmake", "valassign")
    # Each is asked once: the next compile of the unit asks nothing.
    @test !_VE_OU.ask_values!(_ -> error("asked again"), rs, ir)

    # No to all: the unit's text is what it was, to the byte.
    rs = rows()
    before = _VE_OU.unit_text(["<vector>"], rs)
    @test !_VE_OU.ask_values!(some -> Dict(r["id"] => (version = 3, codes = [0]) for r in some), rs, ir)
    @test _VE_OU.unit_text(["<vector>"], rs) == before
    @test !occursin("val_", before)
    # An answer of a convention this one does not know, or a form it does not, is none.
    for codes in ([7, 3, 1, 1, 1], [1, 3], Int[])
        @test !_VE_OU.ask_values!(some -> Dict(r["id"] => (version = 3, codes = codes) for r in some), rows(), ir)
    end
    @test !_VE_OU.ask_values!(some -> Dict(r["id"] => (version = 9, codes = _VE_YES[2]) for r in some), rows(), ir)
    # A unit with nothing to ask about compiles no question.
    @test !_VE_OU.ask_values!(_ -> error("asked"), Dict{String,Any}[_ve_row(0, "Token")], ir)
end

@testset "the unit's text" begin
    r = _ve_row(4, _VE_BITS; container = true, values = true, container_only = true, container_key = _VE_BITS)
    text = _VE_OU.unit_text(["<vector>"], [r])
    @test occursin("\nRB_OWN_VAL_ROW(4, std::$_VE_BITS)", text)
    @test collect(values(_VE_OU.row_of_line(text))) == [4]
    @test !occursin("ctr_facts", text)                              # the containers' own block is not needed
    @test occursin("val_facts<n, $(_VE_OU.VALUES_VERSION), ", _VE_OU.VALUES_PREAMBLE)
    @test [m.match for m in eachmatch(r"#include <[^>]*>", _VE_OU.VALUES_PREAMBLE)] == ["#include <cstddef>"]
    @test [m.captures[1] for m in eachmatch(r"^namespace (\w+)"m, _VE_OU.VALUES_PREAMBLE)] == ["replibuild_force"]
    @test !occursin("vector<bool>", replace(_VE_OU.VALUES_PREAMBLE, r"//[^\n]*" => ""))      # no type is named
    q = _VE_OU.values_question(["<map>"], [merge(r, Dict{String,Any}("expr" => "typename replibuild_force::ctr_part<2, std::map<int, X>>::type"))])
    @test occursin("ctr_part", _VE_OU.CONTAINER_PREAMBLE) && occursin(_VE_OU.CONTAINER_PREAMBLE, q)
    @test collect(values(_VE_OU.row_of_line(q))) == [4]
    # The numbers: one series, and the runtime serves both.
    @test _VE_OU.VALUES_VERSION == _VE_CC.VALUES_CONVENTION && _VE_OU.VALUES_VERSION in _VE_CC.SERVED
    @test _VE_OU.VALUES_VERSION != _VE_OU.CONTAINER_VERSION
    @test _VE_OU.PART_VALUE ∉ (_VE_OU.PART_PLAIN, _VE_OU.PART_TEXT, _VE_OU.PART_ARRAY, _VE_OU.PART_CONTAINER, _VE_OU.PART_OBJECT)
end

# The metadata of a unit with one such row, as the build files it.
function _ve_metadata(; codes = _VE_YES[2], version = _VE_YES[1], part = false)
    r = _ve_row(4, _VE_BITS; container = true, values = true, container_only = true, container_key = _VE_BITS)
    part && (r["part_name"] = "std::" * _VE_BITS)
    plan = Dict{String,Any}("rows" => Any[r], "skipped" => Dict{String,Any}[])
    _VE_OU.checked!(plan, _ve_ir(values = [(4, version, codes)]))
    return _VE_OU.metadata(plan, Dict{String,Any}(), Dict{String,Any}())
end

@testset "what the metadata says" begin
    own = _ve_metadata()
    e = own["containers"][_VE_BITS]
    @test (e["version"], e["form"], e["builds"], e["assigns"], e["block"], e["finds"], e["size"]) == (3, "range", true, true, false, false, 40)
    @test e["type"] == "std::vector<bool, std::allocator<bool> >"
    @test only(e["parts"]) == Dict("class" => _VE_OU.PART_VALUE, "size" => 1, "align" => 1, "kind" => 1, "type" => "bool")
    @test (e["where_symbol"], e["make_symbol"], e["assign_symbol"]) == ("replibuild_own_valread_4", "replibuild_own_valmake_4", "replibuild_own_valassign_4")
    @test !haskey(e, "find_symbol") && !haskey(e, "data_symbol")
    @test isempty(own["types"]) && !haskey(own, "arrays") && !haskey(own, "not_containers")
    @test haskey(_ve_metadata(part = true)["parts"], "std::" * _VE_BITS)
    @test _ve_metadata(codes = [2, 3, 4, 4, 2])["containers"][_VE_BITS]["form"] == "set"
    @test !haskey(_ve_metadata(codes = [0]), "containers")
end

_ve_context(own) = _VE_W._ContainerContext(get(own, "containers", Dict{String,Any}()), get(own, "parts", Dict{String,Any}()), Dict{String,Any}(),
                                           Dict{String,Any}(), Dict{String,Any}(), _ -> false, (_, _) -> nothing, Dict{Int,Any}(), Dict{Int,Any}())

@testset "the plan and its constant" begin
    own = _ve_metadata()
    ctx = _ve_context(own)
    p = _VE_W._container_plan(_VE_BITS, ctx)
    @test (p.jtype, p.rtype, p.vector, p.form, p.builds) == ("Vector{Bool}", "Vector{Bool}", "AbstractVector{Bool}", "range", true)
    text = _VE_W._container_chunk("$(_VE_W._container_const(p.kind))", ctx.nodes)
    @test occursin("(RepliBuild.CxxContainers.Value(1),), \"replibuild_own_valread_4\", \"replibuild_own_valmake_4\", " *
                   "\"replibuild_own_valassign_4\", LIBRARY_PATH)", text)
    # Inside another: the node of the part is its own, whatever class the outer one said it is.
    inner = "std::" * _VE_BITS
    part(class) = Dict{String,Any}("class" => class, "size" => 40, "align" => 8, "kind" => 12, "type" => inner)
    outer = merge(own["containers"][_VE_BITS], Dict{String,Any}("version" => 2, "type" => "std::vector<$inner >", "end_symbol" => "replibuild_own_end_9",
                                                                "parts" => Any[part(_VE_OU.PART_OBJECT)]))
    ctx = _ve_context(Dict{String,Any}("containers" => Dict{String,Any}("rows" => outer), "parts" => _ve_metadata(part = true)["parts"]))
    @test _VE_W._container_plan("rows", ctx).jtype == "Vector{Vector{Bool}}"
    @test _VE_W._container_plan("rows", ctx).vector == "AbstractVector{<:AbstractVector{Bool}}"
    # One of a convention nobody serves says so by its number, and an older RepliBuild
    # (which serves up to 2) refuses this one the same way.
    late = Dict{String,Any}("containers" => Dict{String,Any}("rows" => merge(outer, Dict{String,Any}("version" => 99))))
    @test occursin("follow convention 99", _VE_W._container_plan("rows", _ve_context(late)))
    # Metadata with no entry for it: nothing, as before.
    @test _VE_W._container_plan(_VE_BITS, _ve_context(Dict{String,Any}())) === nothing
end

# A container of bits: the object is the key of a `BitVector` here.
const _VE_ALL = Dict{Int,BitVector}()
const _VE_NEXT = Ref(0)
const _VE_LIES = Ref(0)                       # what the object says beyond what it holds
_ve_obj(p) = _VE_ALL[unsafe_load(Ptr{Int}(p))]
function _ve_read(o::Ptr{Cvoid}, from::Csize_t, out::Ptr{Cvoid}, cap::Csize_t)::Clonglong
    b = _ve_obj(o)
    from >= length(b) + _VE_LIES[] || cap == 0 || for k in 0:min(Int(cap), length(b) + _VE_LIES[] - Int(from))-1
        from + k < length(b) || return Clonglong(-2)
        unsafe_store!(Ptr{Bool}(out), b[from + k + 1], k + 1)
    end
    return Clonglong(length(b) + _VE_LIES[])
end
function _ve_make(d::Ptr{Cvoid}, c::Ptr{_VE_CC.Column}, n::Csize_t, ::Csize_t)::Cint
    col = unsafe_load(c)
    _VE_ALL[_VE_NEXT[] += 1] = BitVector([unsafe_load(Ptr{Bool}(col.p + i * col.stride)) for i in 0:Int(n)-1])
    unsafe_store!(Ptr{Int}(d), _VE_NEXT[])
    return Cint(0)
end
_ve_end(p::Ptr{Cvoid})::Cvoid = (delete!(_VE_ALL, unsafe_load(Ptr{Int}(p))); nothing)
function _ve_shape(form = :range)
    k = _VE_CO.Kind("T", 8, 8, true, true, true, "e", "c", "m")
    k.ender = @cfunction(_ve_end, Cvoid, (Ptr{Cvoid},))
    k.process = _VE_CO._PROCESS[]
    s = _VE_CC.Shape(k, 3, form, (_VE_CC.Value(1),), "w", "m", "a", "lib")
    s.finder = @cfunction(_ve_read, Clonglong, (Ptr{Cvoid}, Csize_t, Ptr{Cvoid}, Csize_t))
    s.maker = @cfunction(_ve_make, Cint, (Ptr{Cvoid}, Ptr{_VE_CC.Column}, Csize_t, Csize_t))
    s.process = _VE_CO._PROCESS[]
    return s
end
const _VE_B = NTuple{8,UInt8}
const _VE_P = Ptr{RepliBuild.JITManager.Opaque}

@testset "the runtime: values both ways" begin
    s = _ve_shape()
    J = Vector{Bool}
    for n in (0, 1, 63, 64, 65, 1000), T in (Vector{Bool}, BitVector)
        v = T(Bool[i % 3 == 0 for i in 1:n])
        a = _VE_CC.container_arg(J, _VE_B, s, _VE_P, false, v)
        @test GC.@preserve(a, _VE_CC.read(J, s, a.ptr)) == v
        _VE_CO.settle!(a)
    end
    @test isempty(_VE_ALL)
    @test_throws InexactError _VE_CC.container_arg(J, _VE_B, s, _VE_P, false, [1, 2])
    @test isempty(_VE_ALL)
    # Written back into the caller's own, a BitVector or a Vector.
    flip!(a) = GC.@preserve a (k = unsafe_load(Ptr{Int}(a.ptr)); _VE_ALL[k] = vcat(.!_VE_ALL[k], true); nothing)
    for x in (BitVector([1, 0]), Bool[1, 0], [1, 0])
        want = typeof(x)([0, 1, 1])
        a = _VE_CC.container_inout(J, _VE_B, s, _VE_P, x)
        _VE_CC.written!(a, flip!(a))
        _VE_CC.settle!(a)
        @test x == want && typeof(x) == typeof(want)
    end
    @test_throws ArgumentError _VE_CC.container_inout(J, _VE_B, s, _VE_P, view(trues(3), 1:2))
    b = trues(2)
    @test_throws ArgumentError _VE_CC.distinct_outputs(b, b)
    @test isempty(_VE_ALL)
    # A container of anything but `Bool`s is not written into one.
    ints = _VE_CC.Shape(_VE_CO.Kind("T", 8, 8, true, true, true, "e", "c", "m"), 2, :range, (_VE_CC.Plain(4),), "w", "m", "a", "lib")
    @test !_VE_CC._writable(Vector{Int32}, ints, trues(2)) && _VE_CC._writable(Vector{Int32}, ints, [1])
    # The wrapper and the library disagree: an error, not a wrong read.
    @test_throws ErrorException _VE_CC.read(Vector{Int32}, s, Ptr{Cvoid}(8))
    # One that says it holds more than it gives.
    a = _VE_CC.container_arg(J, _VE_B, s, _VE_P, false, [true])
    _VE_LIES[] = 1
    e = try GC.@preserve(a, _VE_CC.read(J, s, a.ptr)); nothing catch err; err end
    _VE_LIES[] = 0
    @test e isa ErrorException && occursin("another number of elements", e.msg)
    _VE_CO.settle!(a)
end

@testset "the runtime: a view by index" begin
    E = RepliBuild.CxxElements
    s = _ve_shape()
    E.holds!(s, Vector{Bool})
    bits = Bool[i % 3 == 0 for i in 1:130]
    o = E.lasting(Vector{Bool}, _VE_B, s, BitVector(bits))
    v = E.elements(o)
    @test v isa AbstractVector{Bool} && length(v) == 130 && eltype(v) == Bool
    @test [v[i] for i in 1:130] == bits == collect(v) == [x for x in v] == copy(v)
    @test_throws BoundsError v[131]
    @test_throws BoundsError v[0]
    @test_throws ArgumentError v[1] = true
    # What the library does to it is seen: nothing is kept.
    _VE_ALL[_VE_NEXT[]] = BitVector([1])
    @test length(v) == 1 && v == [true] && occursin("1 element(s) of a C++ `T`", summary(v))
    t = _ve_shape(:set)
    @test E._view(Set{Bool}, t, E.Root(o, 0), "") == Set([true])
    RepliBuild.release!(o)
    @test isempty(_VE_ALL)
end
