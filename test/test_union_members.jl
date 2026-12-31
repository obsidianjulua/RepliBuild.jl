# What a union answers for its members, and a record for an anonymous one's
# (2026-12-31; the Hub's tree-sitter, capstone and glm).
#
# - An enum member and an array member of a union had no accessor, and nothing
#   said so. A union among a union's members was read with
#   `unsafe_load(Ptr{T})`, which takes C's bytes for an object reference.
# - A scalar member's setter took the exact Julia type alone.
# - The names an anonymous member puts in the record around it could be read in
#   C and nothing else: not set with `with`, not located, not listed. In C++
#   they could not even be read.
#
# Toolchain-free: both generators run on metadata written here and the modules
# are loaded in this process. The live twin is test_union_members_live.jl.

using Test
using Libdl
using RepliBuild

const UM_W = RepliBuild.Wrapper

um_g(m, s) = Base.invokelatest(getfield, m, s)
um_call(f, args...; kw...) = Base.invokelatest(f, args...; kw...)
um_get(x, s) = Base.invokelatest(getproperty, x, s)
um_names(x) = Base.invokelatest(propertynames, x)

um_member(name, jt, ct, off, size; kw...) = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct,
    "offset" => off === nothing ? nothing : "0x" * string(off; base = 16), "size" => size,
    (String(k) => v for (k, v) in kw)...)
um_record(size, members...; kind = "struct", kw...) = Dict{String,Any}(
    "kind" => kind, "byte_size" => "0x" * string(size; base = 16), "members" => Any[members...],
    (String(k) => v for (k, v) in kw)...)

# enum Hue { NONE, RED, BLUE };  struct Pt { int x, y; };  union Un { int i; float f; };
# union Slot { int i; double d; unsigned char b; Hue k; Hue kb : 2; float v[2]; Pt p; Pt two[1]; Un n; Un ns[2];
#             Hue ks[2]; short g[2][2]; int *q; int *qs[1]; Pt *to; long double ld; };
# struct Op { int kind; union { int reg; long long imm; Pt m; struct { int a, c; }; int data[2]; int type; };
#             int size; };
# packed struct Opb { char tag; int odd; <the same union, float for a, c and data, and int kind2 : 3>; };
# union Taken { int row[2]; Hue one; int x; };      (the library has get_[Taken_]row(union Taken *))
um_float(owner) = owner == "Op" ? ("Cint", "int") : ("Cfloat", "float")
um_anon_union(owner) = um_record(8, um_member("reg", "Cint", "int", 0, 4), um_member("imm", "Clonglong", "long long", 0, 8),
    um_member("m", "Pt", "Pt", 0, 8),
    um_member("_anon1", "$(owner)_anon1_anon1", "$(owner)_anon1_anon1", 0, 8; anonymous_member = true),
    um_member("data", "NTuple{2, $(um_float(owner)[1])}", "$(um_float(owner)[2])[2]", 0, 8), um_member("type", "Cint", "int", 0, 4),
    (owner == "Op" ? () : (um_member("kind2", "Cint", "int", 0, 4; bit_size = 3, data_bit_offset = 0),))...;
    kind = "union", anonymous = true)
function um_metadata(lang)
    sd = Dict{String,Any}(
        "__enum__Hue" => Dict{String,Any}("kind" => "enum", "underlying_type" => "unsigned int", "julia_type" => "Cuint",
            "byte_size" => 4,
            "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in (("NONE", 0), ("RED", 1), ("BLUE", 2))]),
        "Pt" => um_record(8, um_member("x", "Cint", "int", 0, 4), um_member("y", "Cint", "int", 4, 4)),
        "Un" => um_record(4, um_member("i", "Cint", "int", 0, 4), um_member("f", "Cfloat", "float", 0, 4); kind = "union"),
        "Slot" => um_record(16, um_member("i", "Cint", "int", 0, 4), um_member("d", "Cdouble", "double", 0, 8),
            um_member("b", "Cuchar", "unsigned char", 0, 1), um_member("k", "Hue", "Hue", 0, 4),
            um_member("kb", "Hue", "Hue", 0, 4; bit_size = 2, data_bit_offset = 0),
            um_member("v", "NTuple{2, Cfloat}", "float[2]", 0, 8), um_member("p", "Pt", "Pt", 0, 8),
            um_member("two", "NTuple{1, Pt}", "Pt[1]", 0, 8), um_member("n", "Un", "Un", 0, 4),
            um_member("ns", "NTuple{2, Un}", "Un[2]", 0, 8), um_member("ks", "NTuple{2, Hue}", "Hue[2]", 0, 8),
            um_member("g", "NTuple{2, NTuple{2, Cshort}}", "short[2][2]", 0, 8),
            um_member("q", "Ptr{Cint}", "int*", 0, 8), um_member("qs", "NTuple{1, Ptr{Cint}}", "int*[1]", 0, 8),
            um_member("to", "Ptr{Pt}", "Pt*", 0, 8),
            um_member("ld", "Any", "long double", 0, 16); kind = "union"),
        "Taken" => um_record(8, um_member("row", "NTuple{2, Cint}", "int[2]", 0, 8), um_member("one", "Hue", "Hue", 0, 4),
            um_member("x", "Cint", "int", 0, 4); kind = "union"),
        "Op" => um_record(24, um_member("kind", "Cint", "int", 0, 4),
            um_member("_anon1", "Op_anon1", "Op_anon1", 8, 8; anonymous_member = true), um_member("size", "Cint", "int", 16, 4)),
        "Opb" => um_record(13, um_member("tag", "Int8", "signed char", 0, 1), um_member("odd", "Cint", "int", 1, 4),
            um_member("_anon1", "Opb_anon1", "Opb_anon1", 5, 8; anonymous_member = true)))
    for o in ("Op", "Opb")
        sd["$(o)_anon1"] = um_anon_union(o)
        sd["$(o)_anon1_anon1"] = um_record(8, um_member("a", um_float(o)..., 0, 4), um_member("c", um_float(o)..., 4, 4);
                                           anonymous = true)
    end
    row = lang == "c" ? "get_Taken_row" : "get_row"
    param(n, r) = Dict{String,Any}("name" => n, "c_type" => "$r *", "julia_type" => "Ptr{$r}")
    fn(name, ps, demangled) = Dict{String,Any}("name" => name, "mangled" => lang == "c" ? name : "_Z$(length(name))$name",
        "demangled" => lang == "c" ? name : demangled, "class" => "", "is_method" => false, "is_vararg" => false,
        "is_noexcept" => true, "nounwind" => true, "exported" => true, "parameters" => Any[ps...],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    fns = Any[fn("take", [param(lowercase(r), r) for r in ("Slot", "Op", "Opb")], "take(Slot*, Op*, Opb*)"),
              fn(row, [param("t", "Taken")], "$row(Taken*)")]
    return Dict{String,Any}("functions" => fns, "globals" => Dict{String,Any}(), "struct_definitions" => sd,
                            "function_pointer_typedefs" => Dict{String,Any}())
end

const UM_MODULES = Dict{String,Any}()
um_module(lang) = get!(() -> um_generate(lang), UM_MODULES, lang)
function um_generate(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "um$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    name = lang == "c" ? "UmC" : "UmCpp"
    gen = lang == "c" ? UM_W.generate_introspective_module_c : UM_W.generate_introspective_module_cpp
    res = gen(cfg, libref, um_metadata(lang), name, UM_W.create_type_registry(cfg), true)
    code = res isa AbstractString ? String(res) : String(first(res))
    holder = Module(Symbol(name, "Holder"))
    Base.include_string(holder, code)
    return (code, um_g(holder, Symbol(name)))
end

@testset "a union's members" begin
    @testset "$lang" for lang in ("c", "cpp")
        (code, M) = um_module(lang)
        @test isempty(UM_W._local_type_shadows(code))
        (Pt, Un, Slot, Hue) = (um_g(M, s) for s in (:Pt, :Un, :Slot, :Hue))
        fname(op, u, m) = Symbol(op, lang == "c" ? "_$(u)_" : "_", m, op == "set" ? "!" : "")
        get_(u, m, x) = um_call(um_g(M, fname("get", u, m)), x)
        set_(u, m, x, v) = um_call(um_g(M, fname("set", u, m)), x, v)
        bytes(x) = collect(getfield(x, 1))
        slot(b...) = um_call(Slot, ntuple(i -> i <= length(b) ? UInt8(b[i]) : 0x00, 16))

        u = slot(1:8...)
        at(T) = only(reinterpret(T, UInt8.(1:sizeof(T))))
        @testset "every member is read" begin
            @test get_("Slot", "i", u) === at(Int32)
            @test get_("Slot", "k", slot(2)) === um_g(M, :BLUE)
            @test get_("Slot", "v", u) === reinterpret(NTuple{2,Float32}, Tuple(UInt8.(1:8)))
            @test get_("Slot", "two", u) === (um_call(Pt, 0x04030201, 0x08070605),)
            @test map(Int, get_("Slot", "ks", slot(1, 0, 0, 0, 2))) == (1, 2)
            @test get_("Slot", "g", u) === ((Int16(0x0201), Int16(0x0403)), (Int16(0x0605), Int16(0x0807)))
            @test get_("Slot", "q", u) === Ptr{Cint}(UInt(0x0807060504030201))
            @test get_("Slot", "to", u) === Ptr{Pt}(UInt(0x0807060504030201))
            @test only(get_("Slot", "qs", u)) == Ptr{Cvoid}(UInt(0x0807060504030201))
        end

        @testset "and written, converted" begin
            back(m, v) = (x = slot(); set_("Slot", m, x, v); (get_("Slot", m, x), bytes(x)))
            @test back("i", 5)[1] === Int32(5)
            @test back("b", 5)[1] === 0x05
            @test back("d", 5)[1] === 5.0
            @test back("i", Int32(5)) == back("i", 0x05) == back("i", 5)
            @test back("k", 2)[1] === back("k", um_g(M, :BLUE))[1] === um_g(M, :BLUE)
            @test back("v", (1, 2.5))[1] === (1f0, 2.5f0)
            @test back("p", um_call(Pt, 3, 4))[1] === um_call(Pt, 3, 4)
            @test back("two", (um_call(Pt, 3, 4),))[1] === (um_call(Pt, 3, 4),)
            @test back("ks", (1, 2))[2][1:8] == [1, 0, 0, 0, 2, 0, 0, 0]
            @test back("q", Ptr{Cint}(UInt(64)))[1] === Ptr{Cint}(UInt(64))
            @test back("q", C_NULL)[1] === Ptr{Cint}(C_NULL)
            # What does not fit changes nothing.
            x = slot(1:8...)
            @test_throws InexactError set_("Slot", "b", x, 256)
            @test_throws InexactError set_("Slot", "i", x, 0.5)
            @test_throws Exception set_("Slot", "v", x, (1, 2, 3))
            @test bytes(x) == bytes(u)
        end

        # A named union is a `mutable struct`: built from its bytes. Through
        # `Ptr{Un}` it is C's bytes taken for a reference, which ends the
        # process, so the text is asked before a call is made.
        whole = occursin(r"Ptr\{(NTuple\{2, )?Un\}+\(", code)
        @test !whole
        whole || @testset "a union in a union" begin
            @test (n = get_("Slot", "n", u); n isa Un && bytes(n) == 1:4)
            @test map(bytes, get_("Slot", "ns", u)) == (1:4, 5:8)
            back(m, v) = (x = slot(); set_("Slot", m, x, v); bytes(x))
            un(b) = um_call(Un, ntuple(i -> UInt8(b), 4))
            @test back("n", un(7)) == [fill(0x07, 4); zeros(UInt8, 12)]
            @test back("ns", (un(7), un(8))) == [fill(0x07, 4); fill(0x08, 4); zeros(UInt8, 8)]
        end

        @testset "what has no accessor is named" begin
            @test occursin("# Left out, no accessor: kb, ld\nmutable struct Slot\n", code)
            @test !isdefined(M, fname("get", "Slot", "kb"))
        end

        @testset "a library function keeps its calls" begin
            T = um_g(M, :Taken)
            f = um_g(M, fname("get", "Taken", "row"))
            @test !any(m -> m.sig.parameters[2] === T, methods(f))
            @test um_g(M, fname("get", "Taken", "one")) isa Function
            @test get_("Taken", "x", um_call(T)) === Int32(0)
        end
    end
end

@testset "the names of an anonymous member" begin
    @testset "$lang: $R" for lang in ("c", "cpp"), (R, at) in ((:Op, 8), (:Opb, 5))
        (code, M) = um_module(lang)
        (T, Pt, set, off) = (um_g(M, s) for s in (R, :Pt, :setproperty, :member_offset))
        @test (fieldnames(T) == (:_data,)) == (R === :Opb)
        o = um_call(T)
        names = (:reg, :imm, :m, :a, :c, :data, :type)
        vals = Dict{Symbol,Any}(:reg => 5, :imm => -5, :m => um_call(Pt, 3, 4), :a => 1, :c => 2, :data => (1, 2), :type => 9)
        @testset "$n" for n in names
            x = um_call(set, o, n, vals[n])
            @test x isa T
            @test um_get(x, n) == vals[n]
            @test um_call(um_g(M, :setproperties), o; (n => vals[n],)...) === x
            @test um_call(off, R, n) == at + (n === :c ? 4 : 0)
            @test n in um_names(x)
            lang == "c" && @test um_call(um_g(M, :with), o; (n => vals[n],)...) === x
        end
        # Every name listed can be read, the fields first.
        @test um_names(o)[1:fieldcount(T)] == fieldnames(T)
        @test allunique(um_names(o)) && all(n -> (um_get(o, n); true), um_names(o))
        # C's `type` is the field `type_` too.
        @test um_get(um_call(set, o, :type_, 9), :type_) == 9
        @test um_call(off, R, :type_) == at
        # A bitfield is not one of them, nor is a name nobody has.
        for n in (:kind2, :nosuch)
            @test_throws Exception um_get(o, n)
            @test_throws Exception um_call(set, o, n, 1)
            @test_throws Exception um_call(off, R, n)
        end
        # The way in by the made-up name is what it was.
        inner = um_get(um_call(set, o, :imm, 7), :_anon1)
        @test um_get(inner, :imm) == 7
        lang == "cpp" && @test (um_call(um_g(M, :get_imm), inner), inner.data) === (Int64(7), (0x07, zeros(UInt8, 7)...))
        if R === :Op
            # `with` beside a field, and the record's own names.
            x = um_call(um_g(M, :setproperties), o; kind = 3, m = um_call(Pt, 1, 2), size = 4)
            @test (um_get(x, :kind), um_get(x, :m), um_get(x, :size)) == (3, um_call(Pt, 1, 2), 4)
        end
    end

    @testset "which name a record gives" begin
        field_name = UM_W.make_cpp_identifier
        anon(n, T) = um_member(n, T, T, 0, 8; anonymous_member = true)
        defs = Dict{String,Any}(T => um_record(8, (um_member(n, "Cint", "int", 0, 4) for n in ns)...)
                                for (T, ns) in ("Own" => ("x", "y", "z"), "Base1" => ("x", "p"), "Base2" => ("p", "q")))
        definition(m) = get(defs, m["julia_type"], nothing)
        reach = Dict{String,Any}(T => UM_W._record_reach([m["name"] for m in defs[T]["members"]]) for T in keys(defs))
        info = um_record(32, anon("_anon1", "Own"), um_member("z", "Cint", "int", 8, 4))
        members = Any[anon("_anon1", "Base1"), anon("B_anon1", "Base2"), anon("D_anon1", "Own"), um_member("z", "Cint", "int", 8, 4)]
        got = [(e.name, e.at) for e in UM_W._injected_members(members, info, reach, definition, field_name)]
        # `x` is the class's own, over its base's; `p` is two bases'; `z` is a member.
        @test sort(got) == [("q", 2), ("x", 3), ("y", 3)]
        # A record that holds itself ends.
        loop = um_record(8, anon("_anon1", "L"), um_member("a", "Cint", "int", 4, 4))
        @test UM_W._exposed_members(loop, m -> loop) == [("a", 4)]
    end
end
