# `member_offset` takes the name the struct gives a member (2026-12-06).
#
# C's `int type;` is the field `type_` (a word Julia keeps for itself gets a
# `_`), and the layout table keyed the C spelling: in the Hub's cjson,
# `fieldnames(cJSON)` showed `:type_` and `member_offset(:cJSON, :type_)` was
# refused, its error listing `type`. The table now keys every member by the
# field the emitted struct has, and keeps the C spelling as a second key of
# the same offset, since it worked up to 4.6.1; the error lists the struct's
# own names. A byte blob reads its members at the C spelling and keeps it.
#
# Toolchain-free: both generators run on metadata written here, and the
# modules are loaded in this process. The live twin, on a compiled library,
# is test_member_offset_names_live.jl.

using Test
using Libdl
using RepliBuild

const MON_W = RepliBuild.Wrapper
const MON_CM = RepliBuild.ConfigurationManager

# Bindings made after this file's world: read them at the latest.
mon_g(m, s) = Base.invokelatest(getfield, m, s)

mon_member(name, jt, ct, off, size) = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct, "offset" => off, "size" => size)

# struct S { int type; double end; char function; int plain; };
# union  U { int type; float f; };
function mon_metadata(lang)
    S = Dict{String,Any}("kind" => "struct", "byte_size" => "0x18", "members" => Any[
        mon_member("type", "Cint", "int", "0x0", 4),
        mon_member("end", "Cdouble", "double", "0x8", 8),
        mon_member("function", "Cchar", "char", "0x10", 1),
        mon_member("plain", "Cint", "int", "0x14", 4)])
    U = Dict{String,Any}("kind" => "union", "byte_size" => "0x4", "members" => Any[
        mon_member("type", "Cint", "int", "0x0", 4),
        mon_member("f", "Cfloat", "float", "0x0", 4)])
    sum_fn = Dict{String,Any}(
        "name" => "s_sum", "mangled" => lang == "c" ? "s_sum" : "_Z5s_sumPK1S",
        "demangled" => lang == "c" ? "s_sum" : "s_sum(S const*)", "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true,
        "parameters" => Any[Dict{String,Any}("name" => "s", "c_type" => "const S *", "julia_type" => "Ptr{S}"),
                            Dict{String,Any}("name" => "u", "c_type" => "const U *", "julia_type" => "Ptr{U}")],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    return Dict{String,Any}(
        "functions" => Any[sum_fn],
        "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}("S" => S, "U" => U),
        "function_pointer_typedefs" => Dict{String,Any}())
end

function mon_module(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "mon$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = MON_CM.load_config(joinpath(dir, "replibuild.toml"))
    # The module's `__init__` opens its library; any library that loads will do.
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    name = lang == "c" ? "MonC" : "MonCpp"
    gen = lang == "c" ? MON_W.generate_introspective_module_c : MON_W.generate_introspective_module_cpp
    res = gen(cfg, libref, mon_metadata(lang), name, MON_W.create_type_registry(cfg), false)
    code = res isa AbstractString ? String(res) : String(first(res))
    holder = Module(Symbol(name, "Holder"))
    Base.include_string(holder, code)
    return (code, mon_g(holder, Symbol(name)))
end

function mon_check(lang)
    (code, M) = mon_module(lang)
    S = mon_g(M, :S)
    member_offset = mon_g(M, :member_offset)
    offsets = mon_g(M, :STRUCT_OFFSETS)

    @test :type_ in fieldnames(S) && :end_ in fieldnames(S) && :function_ in fieldnames(S)
    checked = 0
    for (i, f) in enumerate(fieldnames(S))
        startswith(string(f), "_pad") && continue
        @test (f, Base.invokelatest(member_offset, :S, f)) == (f, Int(fieldoffset(S, i)))
        checked += 1
    end
    @test checked == 4

    # The C spelling gives the same offset, and both are keys of the table.
    for (c, f) in ((:type, :type_), (:end, :end_), (:function, :function_))
        @test Base.invokelatest(member_offset, :S, c) == Base.invokelatest(member_offset, :S, f)
        @test offsets[:S][c] == offsets[:S][f]
    end
    @test mon_g(M, :STRUCT_MEMBER_C_NAMES)[:S] ==
          Dict(:type => :type_, :end => :end_, :function => :function_)

    # The error lists the names the struct has.
    err = try Base.invokelatest(member_offset, :S, :nope); nothing catch e; sprint(showerror, e) end
    @test err !== nothing
    listed = split(last(split(err, "Members: ")), ", ")
    @test sort(listed) == ["end_", "function_", "plain", "type_"]

    # A union is read at the C spelling, and keeps it.
    @test Base.invokelatest(member_offset, :U, :type) == 0
    @test !haskey(offsets[:U], :type_)
    @test !haskey(mon_g(M, :STRUCT_MEMBER_C_NAMES), :U)
end

@testset "member_offset takes the struct's field names" begin
    @testset "C" begin
        mon_check("c")
    end
    @testset "C++" begin
        mon_check("cpp")
    end
end

@testset "the layout table without a renamed member is what it was" begin
    structs = Dict{String,Any}("V" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x8",
        "members" => Any[mon_member("x", "Cint", "int", "0x0", 4), mon_member("y", "Cint", "int", "0x4", 4)]))
    plain = MON_W._layout_chunk(structs, Set(["V"]), identity)
    with_fields = MON_W._layout_chunk(structs, Set(["V"]), identity;
                                      field_name = MON_W.make_c_identifier,
                                      fields = Dict("V" => Set(["x", "y"])))
    @test plain == with_fields
    @test !occursin("STRUCT_MEMBER_C_NAMES", plain)

    # Fields read off the text: a struct's, a mutable struct's, no constructor.
    fs = MON_W._emitted_struct_fields("""
    struct A
        type_::Cint
        _pad_0::NTuple{4, UInt8}
        b
    end
    mutable struct B
        _data::NTuple{4, UInt8}
        B() = new()
    end
    """)
    @test fs["A"] == Set(["type_", "_pad_0", "b"])
    @test fs["B"] == Set(["_data"])
end
