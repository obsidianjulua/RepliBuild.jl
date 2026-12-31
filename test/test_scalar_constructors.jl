# =============================================================================
# `V3(1, 2, 3)` for a record whose members are behind an anonymous union, with no
# compiler (2026-12-31)
#
#     struct V3 { union { float x, r; }; union { float y, g; }; union { float z, b; }; };
#
# Julia's constructor took the three unions, so the members were given by name
# alone (the Hub's glm). `_scalar_constructor_chunk` adds the constructor C++'s
# `V3{1, 2, 3}` is, only where one list of members can be meant.
# test_scalar_constructors_live.jl lets C check the values.
# =============================================================================

using Test
using RepliBuild

const _SC_W = RepliBuild.Wrapper

_sc_mem(n, t, off, size; kw...) = merge(
    Dict{String,Any}("name" => n, "c_type" => t, "julia_type" => t, "offset" => "0x" * string(off; base = 16), "size" => size),
    Dict{String,Any}(String(k) => v for (k, v) in kw))
_sc_rec(kind, size, members...; kw...) = merge(
    Dict{String,Any}("kind" => kind, "byte_size" => "0x" * string(size; base = 16), "members" => Any[members...]),
    Dict{String,Any}(String(k) => v for (k, v) in kw))
_sc_anon(t, off, size) = _sc_mem("_anon1", t, off, size; anonymous_member = true)

# What the chunk adds for the records `defs`, the one called `V` held as bytes
# behind readers of `names`.
function _sc_chunk(defs, names; functions = "", fields = "    _data::NTuple{16, UInt8}\n")
    text = "struct V\n" * fields * "end\nfunction Base.getproperty(x::V, s::Symbol)\n" *
           join("    s === :$n && return 0f0\n" for n in names) * "    return getfield(x, s)\nend\n"
    out = IOBuffer()
    chunk = mktemp() do path, io
        c = redirect_stdout(io) do
            _SC_W._scalar_constructor_chunk(text, defs, identity, m -> get(defs, m["julia_type"], nothing),
                                            _SC_W.make_cpp_identifier, text * functions)
        end
        flush(io)
        write(out, read(path, String))
        c
    end
    return (chunk, String(take!(out)))
end
_sc_added(r) = (m = match(r"^function V\((.*)\)$"m, r[1]); m === nothing ? nothing : replace(m.captures[1], "::_RB_SCALAR" => ""))

const _SC_XYZ = _sc_rec("struct", 12, _sc_mem("x", "Cfloat", 0, 4), _sc_mem("y", "Cfloat", 4, 4), _sc_mem("z", "Cfloat", 8, 4); anonymous = true)
const _SC_RGB = _sc_rec("struct", 12, _sc_mem("r", "Cfloat", 0, 4), _sc_mem("g", "Cfloat", 4, 4), _sc_mem("b", "Cfloat", 8, 4); anonymous = true)
_sc_union(members...) = Dict{String,Any}("V" => _sc_rec("struct", 12, _sc_anon("U", 0, 12)), "XYZ" => _SC_XYZ, "RGB" => _SC_RGB,
                                         "U" => _sc_rec("union", 12, members...; anonymous = true))

@testset "A constructor from the members behind an anonymous union" begin
    xyz = ["x", "y", "z"]
    @testset "what is added" begin
        # The first struct of the union, whatever else it holds.
        whole = _sc_union(_sc_anon("XYZ", 0, 12), _sc_anon("RGB", 0, 12), _sc_mem("data", "NTuple{3, Cfloat}", 0, 12))
        r = _sc_chunk(whole, xyz)
        @test _sc_added(r) == "x, y, z"
        @test r[2] == ""
        # A union for each component.
        each_ = Dict{String,Any}("V" => _sc_rec("struct", 8, _sc_anon("A", 0, 4), _sc_anon("B", 4, 4)),
                                 "A" => _sc_rec("union", 4, _sc_mem("x", "Cfloat", 0, 4), _sc_mem("r", "Cfloat", 0, 4); anonymous = true),
                                 "B" => _sc_rec("union", 4, _sc_mem("y", "Cfloat", 0, 4), _sc_mem("g", "Cfloat", 0, 4); anonymous = true))
        @test _sc_added(_sc_chunk(each_, xyz)) == "x, y"
        # A packed struct held as bytes, an enumerator and an address among its members.
        packed = Dict{String,Any}("__enum__K" => Dict{String,Any}(), "V" => _sc_rec("struct", 13, _sc_mem("c", "UInt8", 0, 1),
                                                                                   _sc_mem("k", "K", 1, 4), _sc_mem("p", "Ptr{Cvoid}", 5, 8)))
        @test _sc_added(_sc_chunk(packed, ["c", "k", "p"])) == "c, k, p"
    end

    @testset "what is not" begin
        ints = _sc_rec("struct", 12, _sc_mem("i", "Cint", 0, 4), _sc_mem("j", "Cint", 4, 4), _sc_mem("k", "Cint", 8, 4); anonymous = true)
        # Another list of as many scalars, of other types: said.
        two = merge(_sc_union(_sc_anon("XYZ", 0, 12), _sc_anon("I", 0, 12)), Dict{String,Any}("I" => ints))
        r = _sc_chunk(two, xyz)
        @test _sc_added(r) === nothing
        @test occursin("could take the same number of values of other types", r[2]) && occursin(": V", r[2])
        # A function of the name with as many arguments, fixed or variable: said.
        whole = _sc_union(_sc_anon("XYZ", 0, 12), _sc_anon("RGB", 0, 12))
        for f in ("function V(a::Any, b::Any, c::Any)\n    return 0\nend\n", "V(a, rest...) = 0\n")
            r = _sc_chunk(whole, xyz; functions = f)
            @test _sc_added(r) === nothing
            @test occursin("a function of their name takes as many arguments", r[2])
        end
        @test _sc_added(_sc_chunk(whole, xyz; functions = "V(a, b) = 0\n")) == "x, y, z"

        silent(defs, names = xyz; kw...) = (r = _sc_chunk(defs, names; kw...); r == ("", ""))
        # Not every byte is one of the members': a gap, a tail, or an overlap.
        tail = _sc_union(_sc_anon("XYZ", 0, 12)); tail["V"]["byte_size"] = "0x10"
        @test silent(tail)
        gap = Dict{String,Any}("V" => _sc_rec("struct", 12, _sc_mem("x", "Cint", 0, 4), _sc_mem("y", "Cint", 8, 4)))
        @test silent(gap)
        # An array, a record or a bitfield among the first members; a record named
        # like a number; a table of virtual functions; a base class.
        @test silent(_sc_union(_sc_mem("data", "NTuple{3, Cfloat}", 0, 12), _sc_anon("XYZ", 0, 12)))
        one(m; kw...) = Dict{String,Any}("V" => _sc_rec("struct", 8, m, _sc_mem("y", "Cint", 4, 4); kw...))
        @test silent(one(_sc_mem("x", "Other", 0, 4)))
        @test silent(one(_sc_mem("x", "Cint", 0, 4; bit_size = 3)))
        @test silent(merge(one(_sc_mem("x", "Int32", 0, 4)), Dict{String,Any}("Int32" => _sc_rec("struct", 4))))
        @test silent(one(_sc_mem("_vptr\$V", "Ptr{Cvoid}", 0, 4)), ["_vptr_V", "y"])
        @test silent(one(_sc_mem("x", "Cint", 0, 4); base_classes = Any[Dict("name" => "B")]))
        # The members are the struct's own fields: Julia's constructor takes them.
        @test silent(one(_sc_mem("x", "Cint", 0, 4)); fields = "    x::Cint\n    y::Cint\n")
        # A member the record does not answer.
        @test _sc_added(_sc_chunk(whole, ["x", "y"])) === nothing
    end

    @testset "beside Julia's own constructor" begin
        m = Module(:SCProbe)
        Core.eval(m, :(using Base))
        structs = "struct U\n    data::NTuple{4, UInt8}\nend\nU() = U((0x00, 0x00, 0x00, 0x00))\n" *
                  "struct V\n    _anon1::U\n    _anon2::U\nend\nV() = V(U(), U())\n" *
                  "function Base.getproperty(x::V, s::Symbol)\n    s === :x && return reinterpret(Cfloat, getfield(x, 1).data)\n" *
                  "    s === :y && return reinterpret(Cfloat, getfield(x, 2).data)\n    return getfield(x, s)\nend\n"
        defs = Dict{String,Any}("V" => _sc_rec("struct", 8, _sc_anon("A", 0, 4), _sc_anon("A", 4, 4)))
        defs["V"]["members"][2]["julia_type"] = "B"
        defs["A"] = _sc_rec("union", 4, _sc_mem("x", "Cfloat", 0, 4); anonymous = true)
        defs["B"] = _sc_rec("union", 4, _sc_mem("y", "Cfloat", 0, 4); anonymous = true)
        chunk = _SC_W._scalar_constructor_chunk(structs, defs, identity, x -> get(defs, x["julia_type"], nothing), _SC_W.make_cpp_identifier, structs)
        Base.include_string(m, structs * chunk)
        v = m.V(1, 2.5)
        @test (v.x, v.y) === (1f0, 2.5f0)
        @test m.V(getfield(v, 1), getfield(v, 2)) === v
        @test_throws MethodError m.V(1)
        @test_throws Exception m.V("1", "2")
        @test isempty(Test.detect_ambiguities(m))
    end
end
