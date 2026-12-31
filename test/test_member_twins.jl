# Two members of one record that the generators' field namers give one name:
# `_` and `__` (oneDNN's nGEN), `a_b` and `a__b`, `end` and `end_`. The struct had
# a duplicate field and the module did not load. `_twin_member_fields` gives each a
# field of its own, and the layout table and the C++ padding gate read the same
# answer. Toolchain-free; the live twin is test_member_twins_live.jl.

using Test
using Libdl
using RepliBuild

const MT_W = RepliBuild.Wrapper

mt_member(name, jt, ct, off, size) = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct, "offset" => "0x" * string(off; base = 16), "size" => size)
mt_record(size, members...; bases = Any[]) = Dict{String,Any}(
    "kind" => "struct", "byte_size" => "0x" * string(size; base = 16), "members" => Any[members...],
    "base_classes" => bases)

@testset "each member has a field of its own" begin
    for namer in (MT_W.make_c_identifier, MT_W.make_cpp_identifier)
        twins(raws...) = MT_W._twin_member_fields(collect(String, raws), namer)
        # No pair: nothing is said, and the fields are what they were.
        @test isempty(twins("__", "type", "a__b", "x"))
        @test isempty(twins())
        # The member that spells the shared name keeps it, in either order.
        @test twins("_", "__", "imm") == twins("__", "_", "imm") == Dict("_" => "_", "__" => "__", "imm" => "imm")
        @test twins("a__b", "a_b") == Dict("a_b" => "a_b", "a__b" => "a__b")
        # Neither spells it: neither gets it.
        @test twins("a__b", "a___b") == Dict("a__b" => "a__b", "a___b" => "a___b")
        # A word Julia parses is its own field; one it does not takes a `_` more,
        # after the members that have a spelling to keep.
        @test twins("type", "type_") == Dict("type" => "type", "type_" => "type_")
        @test twins("end", "end_") == Dict("end" => "end__", "end_" => "end_")
        @test twins("end", "end_", "end__") == Dict("end" => "end___", "end_" => "end_", "end__" => "end__")
        # clang's vtable pointer beside a member of its cut name.
        @test twins("_vptr\$B", "_vptr_B") == Dict("_vptr\$B" => "_vptr_B_", "_vptr_B" => "_vptr_B")

        field = MT_W._member_field_namer(twins("_", "__"), namer)
        @test (field("_"), field("__"), field("type"), field("_vptr\$B")) == ("_", "__", "type_", "_vptr_B")
    end
end

function mt_generate(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "mt$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    sd = Dict{String,Any}(
        "Pad" => mt_record(16, mt_member("_", "UInt64", "uint64_t", 0, 8), mt_member("__", "UInt32", "uint32_t", 8, 4),
                           mt_member("imm", "UInt32", "uint32_t", 12, 4)),
        "Word" => mt_record(8, mt_member("end", "Cint", "int", 0, 4), mt_member("end_", "Cint", "int", 4, 4)),
        "Lone" => mt_record(8, mt_member("__", "Cint", "int", 0, 4), mt_member("type", "Cint", "int", 4, 4)))
    lang == "cpp" && (sd["Low"] = mt_record(4, mt_member("a_b", "Cint", "int", 0, 4));
                      sd["High"] = mt_record(8, mt_member("a__b", "Cint", "int", 4, 4);
                          bases = Any[Dict{String,Any}("type" => "Low", "offset" => 0, "virtual" => false)]))
    records = sort!([k for k in keys(sd)])
    fn = Dict{String,Any}("name" => "take", "mangled" => lang == "c" ? "take" : "_Z4takev", "demangled" => "take",
        "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true,
        "parameters" => Any[Dict{String,Any}("name" => lowercase(r), "c_type" => "$r *", "julia_type" => "Ptr{$r}") for r in records],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    md = Dict{String,Any}("functions" => Any[fn], "globals" => Dict{String,Any}(), "struct_definitions" => sd,
                          "function_pointer_typedefs" => Dict{String,Any}())
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    gen = lang == "c" ? MT_W.generate_introspective_module_c : MT_W.generate_introspective_module_cpp
    res = gen(cfg, libref, md, "MemberTwins", MT_W.create_type_registry(cfg), false)
    return res isa AbstractString ? String(res) : String(first(res))
end

mt_g(m, s) = Base.invokelatest(getfield, m, s)

@testset "the module loads and names each member: $lang" for lang in ("c", "cpp")
    holder = Module(Symbol("MemberTwinsHolder", lang))
    Base.include_string(holder, mt_generate(lang))
    M = mt_g(holder, :MemberTwins)
    @test fieldnames(mt_g(M, :Pad)) == (:_, :__, :imm)
    @test fieldnames(mt_g(M, :Word)) == (:end__, :end_)
    @test fieldnames(mt_g(M, :Lone)) == (:_, :type_)
    offsets = mt_g(M, :STRUCT_OFFSETS)
    @test (offsets[:Pad][:_], offsets[:Pad][:__], offsets[:Pad][:imm]) == (0, 8, 12)
    @test (offsets[:Word][:end], offsets[:Word][:end__], offsets[:Word][:end_]) == (0, 0, 4)
    @test (offsets[:Lone][:_], offsets[:Lone][:__], offsets[:Lone][:type]) == (0, 0, 4)
    w = Base.invokelatest(mt_g(M, :Word), 1, 2)
    @test Base.invokelatest(getproperty, w, :end) == 1
    if lang == "cpp"
        @test fieldnames(mt_g(M, :High)) == (:a_b, :a__b)
        @test offsets[:High][:a__b] == 4
        @test !haskey(offsets[:High], :a_b)        # the base's, at 0: not this one's name
    end
end

@testset "the padding gate places each member" begin
    # float at 0, padding, double at 8: the padding is bytes 4 to 7 whichever
    # member the name `_` would stand for.
    sd = Dict{String,Any}("P" => mt_record(16, mt_member("_", "Cfloat", "float", 0, 4), mt_member("__", "Cdouble", "double", 8, 8)))
    text = "struct P\n    _::Cfloat\n    _pad_0::NTuple{4, UInt8}\n    __::Cdouble\nend\n"
    keys_ = Dict("P" => MT_W._twin_member_fields(["_", "__"], MT_W.make_cpp_identifier))
    @test MT_W.emitted_pad_ranges(text, sd, identity; member_keys = keys_)("P") == [4:7]
end
