# The constants of an anonymous enum are bound (2026-12-06).
#
# `enum { A, B = 4 };` declares constants and no type. Clang spells such an
# enum `(unnamed enum at …)`, and the header walk (`ClangJLBridge`) skipped it
# from its first version (2026-03-06): the regex extractor before it needed a
# name too, and the walk's data is keyed by enum name. So libvterm's
# `VTERM_PROP_CURSORSHAPE_*`, `VTERM_PROP_MOUSE_*`, `VTERM_UNDERLINE_*` and
# `VTERM_BASELINE_*`, which give its fields and properties their meaning, were
# bound nowhere. The walk now keeps them (`anon_enum_constants`), from the
# project's own headers only, each a `Cint` (C's type for an enumeration
# constant) unless a value of its enum does not fit one, which keeps the
# integer type the compiler gives the enum, and both generators bind them after the enum section, against everything the
# module binds by then (`_anon_enum_constants_chunk`): a constant whose name is
# taken is left out and reported, and a named enum's member keeps its name.
#
# The walk runs libclang in a child, as `test_header_enum_provenance.jl` does;
# the generators run on metadata written here.

using Test
using Libdl
using RepliBuild

const AE_CJB = RepliBuild.ClangJLBridge
const AE_W = RepliBuild.Wrapper
_ae_g(m, s) = Base.invokelatest(getfield, m, s)

@testset "the walk keeps an anonymous enum's constants" begin
    mktempdir() do dir
        inc, foreign = joinpath(dir, "inc"), joinpath(dir, "elsewhere")
        mkpath(inc); mkpath(foreign)
        write(joinpath(foreign, "foreign.h"), "enum { FOREIGN_A = 1 };\n")
        h = joinpath(inc, "api.h")
        write(h, """
            #include "$(escape_string(joinpath(foreign, "foreign.h")))"
            enum { A, B = 4 };
            enum Named { N1 = 1, N2 = 2 };
            typedef enum { T1, T2 } Tdef;
            enum { NEG = -1, POS = 3 };
            enum { WIDE = 0x100000000 };
            enum { TOP = 0xFFFFFFFFFFFFFFFFull };
            enum : unsigned char { SMALL = 7 };
            enum { HIGH = 0x80000000u };
            namespace ns { enum { IN_NS = 9 }; }
            struct S { enum { MEMBER_SCOPED = 5 } k; };
            """)
        r = AE_CJB.extract_header_types([h], String[])
        anon = r["anon_enum_constants"]
        names = first.(anon)
        # Declaration order, each a `Cint` where every value of its enum fits
        # one: clang gives an all-positive enum `unsigned int` on Linux and
        # `int` on Windows, and C gives the constants `int`, so the type does
        # not follow the host.
        @test anon[1:2] == [("A", "Cint", 0), ("B", "Cint", 4)]
        @test ("NEG", "Cint", -1) in anon && ("POS", "Cint", 3) in anon
        @test ("SMALL", "Cint", 7) in anon              # an `unsigned char` enum's too
        @test ("IN_NS", "Cint", 9) in anon              # namespaces are walked
        # An enum with a value no `Cint` holds keeps the compiler's type.
        high = only(filter(c -> c[1] == "HIGH", anon))
        @test high[3] == 2147483648 && high[2] != "Cint"
        @test high[2] in ("Cuint", "Clong", "Culong", "Clonglong", "Culonglong")
        wide = only(filter(c -> c[1] == "WIDE", anon))
        @test wide[3] == 4294967296 && wide[2] in ("Clong", "Culong", "Clonglong", "Culonglong")
        top = only(filter(c -> c[1] == "TOP", anon))
        @test top[3] == Int128(typemax(UInt64))         # past Int64, read whole
        @test top[2] in ("Culong", "Culonglong")
        # Only the project's headers, and a typedef'd enum is a named one.
        @test !("FOREIGN_A" in names)
        @test !("T1" in names) && haskey(r["enums"], "Tdef")
        @test haskey(r["enums"], "Named")
        # A member's enum is the struct's (not walked, as for named enums).
        @test !("MEMBER_SCOPED" in names)
    end
end

ae_ent(n, v) = Dict{String,Any}("name" => n, "value" => v)

function ae_module(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "anonenum$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    fn = Dict{String,Any}(
        "name" => "takes", "mangled" => lang == "c" ? "takes" : "_Z5takesi", "demangled" => "takes",
        "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => true,
        "nounwind" => true, "exported" => true,
        "parameters" => Any[Dict{String,Any}("name" => "x", "julia_type" => "Cint", "c_type" => "int")],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    meta = Dict{String,Any}(
        "functions" => Any[fn],
        "globals" => Dict{String,Any}(), "function_pointer_typedefs" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            # A named enum with a member `B` (the anonymous `B` must not take
            # it) and a member `SAME` an anonymous enum declares with its value.
            "__enum__Named" => Dict{String,Any}("kind" => "enum", "underlying_type" => "int", "julia_type" => "Cint",
                "byte_size" => "0x4", "enumerators" => Any[ae_ent("B", 1), ae_ent("N2", 2), ae_ent("SAME", 3)])),
        "header_anon_enum_constants" => Tuple{String,String,Int128}[
            ("A", "Cint", 0), ("B", "Cint", 4), ("SAME", "Cint", 3),
            ("takes", "Cint", 5),                         # the name of a function
            ("Named", "Cint", 6),                         # the name of an enum type
            ("NEG", "Cint", -1), ("TOP", "Culonglong", Int128(typemax(UInt64))),
            ("ccall", "Cint", 7)])                        # a name no module binds
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    gen = lang == "c" ? AE_W.generate_introspective_module_c : AE_W.generate_introspective_module_cpp
    name = lang == "c" ? "AnonEnumC" : "AnonEnumCpp"
    local res
    logs = Test.collect_test_logs() do
        res = gen(cfg, libref, meta, name, AE_W.create_type_registry(cfg), false)
    end
    code = res isa AbstractString ? String(res) : String(first(res))
    holder = Module(Symbol(name, "Holder"))
    Base.include_string(holder, code)
    said = join((string(l.message) for l in logs[1]), "\n")
    return (code, _ae_g(holder, Symbol(name)), said, name)
end

@testset "anonymous enum constants are bound: $lang" for lang in ("c", "cpp")
    (code, M, said, name) = ae_module(lang)
    @test AE_W._assert_no_duplicate_toplevel_names(code, name) === nothing

    # Bound, with the compiler's type and the value.
    @test _ae_g(M, :A) === Cint(0)
    @test _ae_g(M, :NEG) === Cint(-1)
    @test _ae_g(M, :TOP) === typemax(Culonglong)
    @test occursin(r"^const A = Cint\(0\)$"m, code)

    # A named enum's member keeps its name and value.
    Named = _ae_g(M, :Named)
    @test _ae_g(M, :B) === Named(1)
    @test !occursin("const B = Cint", code)
    # The same constant is not bound twice.
    @test _ae_g(M, :SAME) === Named(3)
    @test count(l -> occursin(r"^const SAME\b", l), split(code, '\n')) == 1
    # A function and an enum type keep their names.
    @test _ae_g(M, :takes) isa Function
    @test Named isa DataType
    @test !occursin(r"^const (takes|Named|ccall) ="m, code)

    # Each one left out is said.
    @test occursin("wrap: 3 constant(s) of anonymous enums bound, 5 not", said)
    @test occursin("`B` (= 4) is left out: an enumerator of `Named` (= 1) has the name", said)
    @test occursin("`SAME` is bound already, as an enumerator of `Named`", said)
    @test occursin("`takes` is left out: a function this module defines has the name", said)
    @test occursin("`Named` is left out: an enum type has the name", said)
    @test occursin("`ccall` is left out", said)
end

@testset "no anonymous enums, no section" begin
    @test AE_W._anon_enum_constants_chunk((), Dict{String,Symbol}(), Any[], Dict{String,Vector{String}}(), identity) == ""
end

# An unnamed enum declared inside a class (2026-12-10). ROOT's `TObject` has
# `enum { kIsOnHeap = 0x01000000, kNotDeleted, kZombie, … }`; the header walk
# does not walk a class, so these were bound nowhere. The build collects them
# from the debug information onto the class's entry
# (`Compiler._collect_class_anon_enum!`, `anon_enum_constants`), and the C++
# generator binds them after the header's, under the same rules. Live: the
# `sn` fixture (test_scoped_names_live.jl).
@testset "an unnamed enum inside a class" begin
    meta = Dict{String,Any}(
        "functions" => Any[], "globals" => Dict{String,Any}(), "function_pointer_typedefs" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "Obj" => Dict{String,Any}("kind" => "class", "byte_size" => "0x4",
                "members" => Any[Dict{String,Any}("name" => "n", "c_type" => "int", "julia_type" => "Cint",
                                                  "offset" => "0x0", "size" => 4)],
                "anon_enum_constants" => Any[Any["kIsOnHeap", "Cint", "16777216"], Any["kLimit", "Cint", "10"],
                                             Any["kTop", "Cuint", "4294967295"], Any["kShared", "Cint", "64"]]),
            "Pad" => Dict{String,Any}("kind" => "class", "byte_size" => "0x4",
                "members" => Any[Dict{String,Any}("name" => "m", "c_type" => "int", "julia_type" => "Cint",
                                                  "offset" => "0x0", "size" => 4)],
                # One name, one value: that constant. One name, another value: left out.
                "anon_enum_constants" => Any[Any["kShared", "Cint", "64"], Any["kLimit", "Cint", "20"]]),
            # An imported class's constants are its owner's.
            "Far" => Dict{String,Any}("kind" => "class", "byte_size" => "0x4", "members" => Any[],
                "imported" => Dict{String,Any}("module" => "Other", "name" => "Far", "kind" => "struct"),
                "anon_enum_constants" => Any[Any["kFar", "Cint", "1"]])))
    # A function already named like `Obj`'s qualified constant.
    taken_q = Dict{String,Symbol}("Obj_kTop" => :function)
    @test AE_W._class_anon_enum_constants(meta["struct_definitions"]) ==
          [("kIsOnHeap", "Cint", 16777216, "Obj"), ("kLimit", "Cint", 10, "Obj"),
           ("kTop", "Cuint", 4294967295, "Obj"), ("kShared", "Cint", 64, "Obj"),
           ("kShared", "Cint", 64, "Pad"), ("kLimit", "Cint", 20, "Pad")]
    consts = AE_W._class_anon_enum_constants(filter(kv -> kv.first != "Far", meta["struct_definitions"]))
    local text
    logs = Test.collect_test_logs() do
        text = AE_W._anon_enum_constants_chunk(consts, taken_q, Any[], Dict{String,Vector{String}}(),
                                               AE_W._sanitize_cpp_type_name)
    end
    said = join((string(l.message) for l in logs[1]), "\n")
    # Each under its class, as C++ writes `Obj::kIsOnHeap`; and bare where the
    # name has one value in every class that has it.
    @test occursin("\nconst Obj_kIsOnHeap = Cint(16777216)\n", text) && occursin("\nconst kIsOnHeap = Cint(16777216)\n", text)
    @test occursin("\nconst kTop = Cuint(4294967295)\n", text)
    @test occursin("\nconst Obj_kShared = Cint(64)\n", text) && occursin("\nconst Pad_kShared = Cint(64)\n", text)
    @test count(r"^const kShared ="m, text) == 1
    # Two values for one name: no bare name, each under its class. Before,
    # the first class in key order took it (a silent pick).
    @test occursin("\nconst Obj_kLimit = Cint(10)\n", text) && occursin("\nconst Pad_kLimit = Cint(20)\n", text)
    @test !occursin(r"^const kLimit ="m, text)
    @test occursin("`kLimit` names constants of several classes with different values", said)
    # A qualified name already taken is left out and said; the bare one still binds.
    @test !occursin("const Obj_kTop", text) && occursin("`Obj::kTop` is left out as `Obj_kTop`", said)
    @test !occursin("`kShared`", said)                               # the same constant twice says nothing
    @test !occursin("(from headers)", text)

    # Through the generator: bound after the enum section, beside the header's.
    (code, M, _, name) = let
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "classanon"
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
        md = deepcopy(meta)
        delete!(md["struct_definitions"], "Far")
        md["header_anon_enum_constants"] = Tuple{String,String,Int128}[("HDR", "Cint", 3)]
        libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
                 abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
        local res
        Test.collect_test_logs() do
            res = AE_W.generate_introspective_module_cpp(cfg, libref, md, "ClassAnon", AE_W.create_type_registry(cfg), false)
        end
        c = String(first(res))
        holder = Module(:ClassAnonHolder)
        Base.include_string(holder, c)
        (c, _ae_g(holder, :ClassAnon), nothing, "ClassAnon")
    end
    @test AE_W._assert_no_duplicate_toplevel_names(code, name) === nothing
    @test _ae_g(M, :kIsOnHeap) === Cint(16777216) && _ae_g(M, :kTop) === typemax(Cuint)
    @test !isdefined(M, :kLimit) && _ae_g(M, :Obj_kLimit) === Cint(10) && _ae_g(M, :Pad_kLimit) === Cint(20)
    @test _ae_g(M, :Obj_kIsOnHeap) === Cint(16777216) && _ae_g(M, :HDR) === Cint(3)
end
