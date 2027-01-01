# What a record held as bytes gives for its members, and which records are
# (2026-12-31; the Hub's capstone and tree-sitter).
#
# - An array of an enum had no layout in the C generator (`_field_layout`,
#   `_dwarf_member_align`), so capstone's `sh_reg r[6]` turned its record and
#   five around it, `cs_detail` included, into bytes, and had no accessor there.
# - An array of records in a record that is bytes for a good reason (packed, or
#   beside a named union) had no accessor; in C++ no array and no enum had one.
# - A pointer member of such a record was `Ptr{Cvoid}` whatever it points at.
# - C's member `type` was `type` on such a record and `type_` on a struct of
#   fields. Both names answer on both now.
#
# Toolchain-free: both generators run on metadata written here and the modules
# are loaded in this process. The live twin is test_blob_accessors_live.jl.

using Test
using Libdl
using RepliBuild

const BAC_W = RepliBuild.Wrapper
const BAC_CM = RepliBuild.ConfigurationManager

bac_g(m, s) = Base.invokelatest(getfield, m, s)
bac_call(f, args...; kw...) = Base.invokelatest(f, args...; kw...)
bac_get(x, s) = Base.invokelatest(getproperty, x, s)

bac_member(name, jt, ct, off, size; kw...) = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct, "offset" => "0x" * string(off; base = 16), "size" => size,
    (String(k) => v for (k, v) in kw)...)
bac_record(size, members...; kind = "struct", kw...) = Dict{String,Any}(
    "kind" => kind, "byte_size" => "0x" * string(size; base = 16), "members" => Any[members...],
    (String(k) => v for (k, v) in kw)...)

# enum Hue { NONE, RED, BLUE };  struct Pt { int x, y; };  union Un { int i; float f; };
# struct Zed { int z; };                               (sorts after its users)
# struct Pal { int type; enum Hue c[3]; };
# struct Any1 { int tag; union { double d; Pal p; }; };            (C only)
# packed struct Line { char c; Pt p[2]; Hue k[2]; Hue one; int type; Zed *z; Un *u; Un w[2]; char *s; Pal q; };
function bac_metadata(lang)
    sd = Dict{String,Any}(
        "__enum__Hue" => Dict{String,Any}("kind" => "enum", "underlying_type" => "unsigned int", "julia_type" => "Cuint",
            "byte_size" => 4,
            "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in (("NONE", 0), ("RED", 1), ("BLUE", 2))]),
        "Pt" => bac_record(8, bac_member("x", "Cint", "int", 0, 4), bac_member("y", "Cint", "int", 4, 4)),
        "Zed" => bac_record(4, bac_member("z", "Cint", "int", 0, 4)),
        "Un" => bac_record(4, bac_member("i", "Cint", "int", 0, 4), bac_member("f", "Cfloat", "float", 0, 4); kind = "union"),
        "Pal" => bac_record(16, bac_member("type", "Cint", "int", 0, 4), bac_member("c", "NTuple{3, Hue}", "Hue[3]", 4, 12)),
        "Line" => bac_record(77,
            bac_member("c", "Int8", "signed char", 0, 1),
            bac_member("p", "NTuple{2, Pt}", "Pt[2]", 1, 16),
            bac_member("k", "NTuple{2, Hue}", "Hue[2]", 17, 8),
            bac_member("one", "Hue", "Hue", 25, 4),
            bac_member("type", "Cint", "int", 29, 4),
            bac_member("z", "Ptr{Zed}", "Zed*", 33, 8),
            bac_member("u", "Ptr{Un}", "Un*", 41, 8),
            bac_member("w", "NTuple{2, Un}", "Un[2]", 49, 8),
            bac_member("s", "Cstring", "const char*", 57, 8),
            bac_member("raw", "NTuple{3, Cint}", "int[3]", 65, 12)))
    if lang == "c"
        sd["Any1_anon1"] = bac_record(16, bac_member("d", "Cdouble", "double", 0, 8),
                                      bac_member("p", "Pal", "Pal", 0, 16); kind = "union", anonymous = true)
        sd["Any1"] = bac_record(24, bac_member("tag", "Cint", "int", 0, 4),
                                bac_member("_anon1", "Any1_anon1", "Any1_anon1", 8, 16; anonymous_member = true))
    end
    ps = [Dict{String,Any}("name" => lowercase(r), "c_type" => "$r *", "julia_type" => "Ptr{$r}")
          for r in (lang == "c" ? ("Line", "Any1", "Pal") : ("Line", "Pal"))]
    fn = Dict{String,Any}("name" => "take", "mangled" => lang == "c" ? "take" : "_Z4takeP4LineP3Pal",
        "demangled" => lang == "c" ? "take" : "take(Line*, Pal*)", "class" => "", "is_method" => false,
        "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true, "parameters" => Any[ps...],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    return Dict{String,Any}("functions" => Any[fn], "globals" => Dict{String,Any}(), "struct_definitions" => sd,
                            "function_pointer_typedefs" => Dict{String,Any}())
end

function bac_module(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "bac$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [cache]
    enabled = false
    """)
    cfg = BAC_CM.load_config(joinpath(dir, "replibuild.toml"))
    # The module's `__init__` opens its library; any library that loads will do.
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    name = lang == "c" ? "BacC" : "BacCpp"
    gen = lang == "c" ? BAC_W.generate_introspective_module_c : BAC_W.generate_introspective_module_cpp
    res = gen(cfg, libref, bac_metadata(lang), name, BAC_W.create_type_registry(cfg), true)
    code = res isa AbstractString ? String(res) : String(first(res))
    holder = Module(Symbol(name, "Holder"))
    Base.include_string(holder, code)
    return (code, bac_g(holder, Symbol(name)))
end

@testset "members of records held as bytes" begin
    @testset "an array of an enum has a layout" begin
        enums = Dict("Hue" => (4, 4))
        none = Dict{String,Tuple{Int,Int}}()
        @test BAC_W._field_layout("NTuple{3, Hue}", "Hue[3]", none, enums) == ("NTuple{3, Hue}", 12, 4)
        @test BAC_W._field_layout("NTuple{3, Nope}", "Nope[3]", none, enums) === nothing
        align(jt) = BAC_W._dwarf_member_align(jt, "", Dict{String,Any}(), Dict{String,String}(), enums)
        @test align("NTuple{3, Hue}") == align("Hue") == 4
        @test align("NTuple{3, Nope}") === nothing

        sd = bac_metadata("c")["struct_definitions"]
        holds(k) = BAC_W._holds_enum_array(sd[k], sd, Dict{String,String}(), enums)
        @test [holds(k) for k in ("Pal", "Any1", "Any1_anon1")] == [true, true, true]
        @test [holds(k) for k in ("Pt", "Un", "Zed")] == [false, false, false]
    end

    @testset "a pointer is typed once the types are written" begin
        chunks = Any["a::$(BAC_W._blob_pointer_mark("Ptr{Pt}")) $(BAC_W._blob_pointer_mark("Ptr{Ptr{Pt}}"))",
                     "$(BAC_W._blob_pointer_mark("Ptr{Un}")) $(BAC_W._blob_pointer_mark("Cstring"))",
                     "$(BAC_W._blob_pointer_mark("Ptr{Cint}")) $(BAC_W._blob_pointer_mark("Ptr{Any}")) " *
                     "$(BAC_W._blob_pointer_mark("Ptr{Cvoid}")) $(BAC_W._blob_pointer_mark("Pt"))"]
        BAC_W._type_blob_pointers!(chunks, Set(["Pt"]))
        @test chunks == ["a::Ptr{Pt} Ptr{Ptr{Pt}}", "Ptr{Cvoid} Ptr{UInt8}",
                         "Ptr{Cint} Ptr{Cvoid} Ptr{Cvoid} Ptr{Cvoid}"]
    end

    @testset "the other name of a member" begin
        r(own, inj; fields) = BAC_W._member_respellings(own, inj, BAC_W.make_c_identifier; fields)
        @test r(["type", "x"], String[]; fields = true) == ["type" => "type_"]
        @test r(["type", "x"], String[]; fields = false) == ["type_" => "type"]
        @test r(["_anon1"], ["type"]; fields = true) == ["type_" => "type"]
        # Another member's name stays that member's.
        @test isempty(r(["type", "type_"], String[]; fields = false))
        @test r(["type"], ["type"]; fields = true) == Pair{String,String}[]
        # No second name: the text is what it always was.
        @test BAC_W._field_setter_chunk("V") == """
        setproperty(x::V, s::Symbol, v) = _rb_setfield_copy(x, s, v)
        Base.setproperty!(x::V, s::Symbol, v) = _rb_immutable_setfield_error(V, s)

        """
        @test BAC_W._field_getproperty_chunk("V", Pair{String,String}[], Tuple{String,String}[]) == ""
    end

    @testset "$lang" for lang in ("c", "cpp")
        (code, M) = bac_module(lang)
        @test !occursin("@pointee", code)
        @test !occursin("Left out, no accessor", code)
        # Nothing the text calls is a local's name: a library type of that name moves.
        @test isempty(BAC_W._local_type_shadows(code))
        (Pt, Pal, Line, Un, Hue) = (bac_g(M, s) for s in (:Pt, :Pal, :Line, :Un, :Hue))
        set = bac_g(M, :setproperty)

        @test fieldnames(Pal) == (:type_, :c)
        @test (sizeof(Pal), fieldtype(Pal, :c)) == (16, NTuple{3, Hue})
        @test fieldnames(Line) == (:_data,)

        l = bac_call(Line, ntuple(i -> UInt8(i), 77))
        at(T, off) = only(reinterpret(T, UInt8.(off+1:off+sizeof(T))))
        @test bac_get(l, :p) === (bac_call(Pt, at(Int32, 1), at(Int32, 5)), bac_call(Pt, at(Int32, 9), at(Int32, 13)))
        @test map(UInt32, bac_get(l, :k)) == (at(UInt32, 17), at(UInt32, 21))
        @test UInt32(bac_get(l, :one)) == at(UInt32, 25)
        @test bac_get(l, :raw) == (at(Int32, 65), at(Int32, 69), at(Int32, 73))
        @test bac_get(l, :type) == bac_get(l, :type_) == at(Int32, 29)
        @test map(u -> collect(getfield(u, 1)), bac_get(l, :w)) == (UInt8.(50:53), UInt8.(54:57))
        # `Zed` is written after `Line` or before it: named either way. A union
        # is a `mutable struct`: never the target of a typed pointer.
        @test typeof(bac_get(l, :z)) == Ptr{bac_g(M, :Zed)}
        @test typeof(bac_get(l, :u)) == Ptr{Cvoid}
        @test typeof(bac_get(l, :s)) == Ptr{UInt8}
        @test bac_get(bac_call(Line), :s) == C_NULL
        @test_throws ErrorException bac_get(l, :nope)

        # Written back through every setter, the bytes are the same; a changed
        # member changes its own bytes alone.
        for s in (:p, :k, :one, :raw, :w, :z, :type_)
            @test (s, bac_call(set, bac_call(Line), s, bac_get(l, s))._data) ==
                  (s, let d = Dict(:p => 1:16, :k => 17:24, :one => 25:28, :type_ => 29:32, :z => 33:40, :w => 49:56, :raw => 65:76)
                       ntuple(i -> i - 1 in d[s] ? UInt8(i) : 0x00, 77) end)
        end
        @test_throws Exception bac_call(set, l, :p, (bac_call(Pt),))
        @test_throws Exception bac_call(set, l, :w, (bac_call(Un),))

        # Both names on the struct of fields, and in the layout table of both.
        q = bac_call(Pal, 7, map(Hue, (1, 2, 0)))
        @test bac_get(q, :type) == bac_get(q, :type_) == 7
        @test bac_get(bac_call(set, q, :type, 8), :type_) == 8
        @test_throws Exception bac_get(q, :nope)
        off = bac_g(M, :member_offset)
        for T in (:Line, :Pal)
            @test bac_call(off, T, :type) == bac_call(off, T, :type_)
        end

        if lang == "c"
            with = bac_g(M, :with)
            A = bac_g(M, :Any1)
            @test fieldnames(A) == (:tag, :_pad_0, :_anon1)
            a = bac_call(set, bac_call(A), :p, q)
            @test bac_get(a, :p) === q
            @test bac_get(bac_call(with, a; p = q, tag = 3), :tag) == 3
            @test bac_get(bac_call(with, q; type = 9), :type_) == 9
            @test bac_get(bac_call(with, q; type_ = 9), :type) == 9
            @test_throws ArgumentError bac_call(with, bac_call(Pt); nope = 1)
            # What a record held as bytes had: its bytes, and a constructor from them.
            @test bac_call(Pal, bac_get(q, :_data)) === q
            @test collect(bac_get(q, :_data)) == reinterpret(UInt8, [q])
            # The module exports `setproperty`, so a struct that never was bytes takes
            # it too (test_record_setters.jl).
            @test bac_get(bac_call(set, bac_call(Pt), :y, 4), :y) == 4
        end
    end
end
