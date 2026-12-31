# =============================================================================
# What a struct of fields takes and gives, with no compiler (2026-12-31)
#
#  * `OpenEnums`: an enumerator converts to an integer, as C converts it where
#    an `unsigned int flags` member is assigned one.
#  * `_member_constructor_chunk`: a padded struct takes its members alone,
#    beside Julia's constructor with every field, and is left as it is where
#    another method takes as many arguments. Both generators write it.
#  * `RepliBuild.text`: the text in a `char name[N]` member.
#
# test_struct_values_live.jl calls a library.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _SV_W = RepliBuild.Wrapper

module SVEnum
import RepliBuild
primitive type op <: RepliBuild.OpenEnums.OpenEnum{Cint} 32 end
RepliBuild.OpenEnums.enumerators(::Type{op}) = (:OP_NEG => -1, :OP_ADD => 7)
struct custom; id::Cuint; ids::NTuple{2, UInt8}; end
end

# The text of a chunk, evaluated after the struct section it is written for.
function _sv_load(structs, members_of; defined = structs, extra = "")
    chunk = _SV_W._member_constructor_chunk(structs, members_of, defined)
    m = Module(:SVProbe)
    Core.eval(m, :(using Base))
    Base.include_string(m, structs * "\n" * extra * "\n" * chunk)
    return (m, chunk)
end

function _sv_generate(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "structvalues"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    mem(n, c, j, off, size) = Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "offset" => off, "size" => size)
    md = Dict{String,Any}(
        "functions" => Any[Dict{String,Any}(
            "name" => "seen", "mangled" => "seen", "demangled" => "seen", "class" => "", "is_method" => false,
            "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true, "has_object_pointer" => false,
            "parameters" => Any[Dict{String,Any}("name" => "r", "c_type" => "const rec*", "julia_type" => "Ptr{rec}")],
            "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))],
        "struct_definitions" => Dict{String,Any}("rec" => Dict{String,Any}(
            "kind" => "struct", "byte_size" => "0x18", "scope" => "", "base_classes" => Any[],
            "members" => Any[mem("id", "unsigned int", "Cuint", "0x0", 4), mem("name", "const char*", "Ptr{UInt8}", "0x8", 8),
                             mem("s", "short", "Cshort", "0x10", 2)])),
        "globals" => Dict{String,Any}(), "timestamp" => "2026-12-31T00:00:00")
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    f = lang == "c" ? _SV_W.generate_introspective_module_c : _SV_W.generate_introspective_module_cpp
    out = f(cfg, lib, md, "StructValues", _SV_W.create_type_registry(cfg), false)
    return out isa Tuple ? String(first(out)) : String(out)
end

@testset "What a struct of fields takes and gives" begin
    @testset "an enumerator where an integer is stored" begin
        add, neg = SVEnum.op(7), SVEnum.op(-1)
        for T in (Cint, Cuint, Int64, UInt8, Int128)
            @test convert(T, add) === T(7)
        end
        c = SVEnum.custom(add, (add, 1))
        @test (c.id, c.ids) === (Cuint(7), (0x07, 0x01))
        @test_throws InexactError convert(Cuint, neg)
        # What worked is what it was.
        @test convert(SVEnum.op, add) === add
        @test convert(SVEnum.op, 7) === add
        @test convert(Any, add) === add
        @test convert(Union{Int,SVEnum.op}, add) === add
        @test [1, add] isa Vector{Any}
        @test isempty(Test.detect_ambiguities(RepliBuild.OpenEnums))
    end

    @testset "a constructor from the members alone" begin
        structs = "struct rec\n    id::Cuint\n    _pad_0::NTuple{4, UInt8}\n    v::Cdouble\n    s::Int16\n    _pad_tail::NTuple{6, UInt8}\nend\n" *
                  "function rec()\n    return rec(0, ntuple(_ -> 0x00, 4), 0, 0, ntuple(_ -> 0x00, 6))\nend\n"
        members = Dict("rec" => Set(["id", "v", "s"]))
        (m, chunk) = _sv_load(structs, members)
        @test m.rec(1, 2, 3) === m.rec(Cuint(1), (0x00, 0x00, 0x00, 0x00), 2.0, Int16(3), ntuple(_ -> 0x00, 6))
        @test m.rec(1, (0x01, 0x02, 0x03, 0x04), 2, 3, ntuple(_ -> 0x05, 6))._pad_0 === (0x01, 0x02, 0x03, 0x04)
        @test occursin("rec(id, v, s) =", chunk)

        # A function of the library's that takes as many values keeps its calls,
        # with fixed, optional or variable arguments; another arity is no matter.
        for (def, left) in (("function rec(a::Any, b::Any, c::Any)::Cint\n    return 0\nend\n", true),
                            ("rec(a, b, c = 1) = 0\n", true), ("rec(a::Integer, rest...) = 0\n", true),
                            ("function rec(path::Any, buf::Any)::Cint\n    return 0\nend\n", false))
            out = redirect_stdout(() -> _SV_W._member_constructor_chunk(structs, members, structs * def), devnull)
            @test (def, isempty(out)) == (def, left)
        end

        # Which field is padding is the caller's knowledge, never its name.
        own = "struct own\n    _pad_0::NTuple{2, UInt8}\n    _pad_0_::NTuple{2, UInt8}\n    own::Cint\n    Base::Cint\nend\n"
        (m2, _) = _sv_load(own, Dict("own" => Set(["_pad_0", "own", "Base"])))
        o = m2.own((0x01, 0x02), 3, 4)
        @test (o._pad_0, o._pad_0_, o.own, o.Base) === ((0x01, 0x02), (0x00, 0x00), Cint(3), Cint(4))

        # Nothing to add: no padding, or padding alone.
        flat = "struct flat\n    a::Cint\n    tag::NTuple{4, UInt8}\nend\n"
        @test _SV_W._member_constructor_chunk(flat, Dict("flat" => Set(["a", "tag"])), flat) == ""
        void = "struct void\n    _pad_tail::NTuple{4, UInt8}\nend\n"
        @test _SV_W._member_constructor_chunk(void, Dict("void" => Set{String}()), void) == ""
    end

    @testset "both generators write it" begin
        for lang in ("c", "cpp")
            text = redirect_stdout(() -> _sv_generate(lang), devnull)
            @test (lang, occursin(r"^rec\(id, name, s\) = "m, text)) == (lang, true)
            @test (lang, occursin(r"^    _pad_0::NTuple\{4, UInt8\}$"m, text)) == (lang, true)
            @test _SV_W._assert_wrapper_loadable(text, "StructValues") === nothing
        end
    end

    @testset "the text in a char array" begin
        @test RepliBuild.text((0x6d, 0x6f, 0x76, 0x00, 0x7a)) == "mov"
        @test RepliBuild.text((0x61, 0x62)) == "ab"
        @test RepliBuild.text((0x00, 0x61)) == ""
        @test RepliBuild.text(()) == ""
        @test RepliBuild.text(reinterpret.(Int8, (0xc3, 0xa9, 0x00))) == "é"
        @test codeunits(RepliBuild.text((0xff, 0x00))) == [0xff]
        @test RepliBuild.text((0x61, 0x00, 0x62, 0x63), 2) == ["a", "bc"]
        @test_throws ArgumentError RepliBuild.text((0x61, 0x00, 0x62), 2)
        @test_throws ArgumentError RepliBuild.text((0x61, 0x00), 0)
        @test_throws MethodError RepliBuild.text((1, 2))
    end
end
