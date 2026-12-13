# A byte blob's accessors name a member the way the struct of fields and the
# layout table do (2026-12-12; concurrencpp's GENERATOR-vptr-dollar-blob
# report).
#
# clang names a polymorphic class's vtable pointer `_vptr$Base`. A class the
# wrapper emits as a byte blob (a packed one; concurrencpp's `manual_executor`,
# whose `std::deque`, `std::mutex` and `alignas(64)` Julia fields cannot lay
# out) gets one `getproperty` branch per member, and the branch was written
# `if s === :_vptr$Base`: a call of `$`, which nothing binds. It is the first
# comparison every read and every `setproperty` makes, so EVERY member of such
# a blob was `UndefVarError: $`, and the module loaded. A struct of fields
# calls the member `_vptr_Base`, and so does `STRUCT_OFFSETS`; the blob's
# branches now answer that name (`_blob_member_name`), its C spelling wherever
# that is a plain symbol, as before. A docstring that names such a member
# (a bitfield record's, a union's) escapes the `$`, and `_assert_wrapper_parses`
# refuses a `$` outside a string or a quote.
#
# Toolchain-free: both generators run on metadata written here and the modules
# are loaded in this process. The live twin is test_vptr_blob_live.jl.

using Test
using Libdl
using RepliBuild

const BMN_W = RepliBuild.Wrapper
const BMN_CM = RepliBuild.ConfigurationManager

bmn_g(m, s) = Base.invokelatest(getfield, m, s)
bmn_call(f, args...; kw...) = Base.invokelatest(f, args...; kw...)
# A docstring's text, as the module evaluated it.
bmn_doc(m, s) = Base.invokelatest() do
    md = Base.Docs.meta(m)[Base.Docs.Binding(m, s)]
    join((join(string.(d.text)) for d in values(md.docs)), "\n")
end

bmn_member(name, jt, ct, off, size) = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct, "offset" => off, "size" => size)
bmn_bit(name, jt, ct, bits, at) = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct, "offset" => nothing, "size" => 4,
    "bit_size" => bits, "data_bit_offset" => at)

const BMN_VPTR = "function_ptr(int)**"

# C++:  struct Base { virtual ~Base(); };
#       struct __attribute__((packed)) Poly : Base { char flag; int n; };   (a blob)
#       struct __attribute__((packed)) Odd : Base { int a$_b; };            (a `$` of its own)
#       struct BF { virtual void f(); unsigned k : 3; };                    (a bitfield record)
#       union U { int u$v; float f; };
# C:    struct __attribute__((packed)) P { char c; int x$y; };              (a blob)
#       union CU { int u$v; float f; };
function bmn_metadata(lang)
    sd = Dict{String,Any}()
    if lang == "cpp"
        sd["Base"] = Dict{String,Any}("kind" => "struct", "byte_size" => "0x8", "members" => Any[
            bmn_member("_vptr\$Base", "Ptr{Cvoid}", BMN_VPTR, "0x0", 8)])
        poly_base = Any[Dict{String,Any}("type" => "Base", "offset" => 0, "virtual" => false,
                                         "accessibility" => "public")]
        sd["Poly"] = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10",
            "base_classes" => poly_base, "members" => Any[
            bmn_member("flag", "UInt8", "char", "0x8", 1),
            bmn_member("n", "Cint", "int", "0x9", 4)])
        sd["Odd"] = Dict{String,Any}("kind" => "struct", "byte_size" => "0xc",
            "base_classes" => poly_base, "members" => Any[
            bmn_member("a\$_b", "Cint", "int", "0x8", 4)])
        sd["BF"] = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "members" => Any[
            bmn_member("_vptr\$BF", "Ptr{Cvoid}", BMN_VPTR, "0x0", 8),
            bmn_bit("k", "Cuint", "unsigned int", 3, 64)])
        sd["U"] = Dict{String,Any}("kind" => "union", "byte_size" => "0x4", "members" => Any[
            bmn_member("u\$v", "Cint", "int", "0x0", 4),
            bmn_member("f", "Cfloat", "float", "0x0", 4)])
    else
        sd["P"] = Dict{String,Any}("kind" => "struct", "byte_size" => "0x5", "members" => Any[
            bmn_member("c", "UInt8", "char", "0x0", 1),
            bmn_member("x\$y", "Cint", "int", "0x1", 4)])
        sd["CU"] = Dict{String,Any}("kind" => "union", "byte_size" => "0x4", "members" => Any[
            bmn_member("u\$v", "Cint", "int", "0x0", 4),
            bmn_member("f", "Cfloat", "float", "0x0", 4)])
    end
    rec = lang == "cpp" ? "Poly" : "P"
    fn = Dict{String,Any}(
        "name" => "take", "mangled" => lang == "c" ? "take" : "_Z4takeP4Poly",
        "demangled" => lang == "c" ? "take" : "take(Poly*)", "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true,
        "parameters" => Any[Dict{String,Any}("name" => "p", "c_type" => "$rec *", "julia_type" => "Ptr{$rec}")],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    return Dict{String,Any}("functions" => Any[fn], "globals" => Dict{String,Any}(),
                            "struct_definitions" => sd, "function_pointer_typedefs" => Dict{String,Any}())
end

function bmn_module(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "bmn$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = BMN_CM.load_config(joinpath(dir, "replibuild.toml"))
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    name = lang == "c" ? "BmnC" : "BmnCpp"
    gen = lang == "c" ? BMN_W.generate_introspective_module_c : BMN_W.generate_introspective_module_cpp
    res = gen(cfg, libref, bmn_metadata(lang), name, BMN_W.create_type_registry(cfg), true)
    code = res isa AbstractString ? String(res) : String(first(res))
    holder = Module(Symbol(name, "Holder"))
    Base.include_string(holder, code)
    return (code, bmn_g(holder, Symbol(name)))
end

@testset "A byte blob's accessors name a member as the struct of fields does" begin
    @testset "the name: the C spelling where it is a symbol, else the field namer's" begin
        for namer in (BMN_W.make_cpp_identifier, BMN_W.make_c_identifier)
            @test BMN_W._blob_member_name("_vptr\$Base", namer) == "_vptr_Base"
            @test BMN_W._blob_member_name("_vptr\$_Base", namer) == "_vptr_Base"
            # A plain symbol is what it always was, keyword or not.
            for n in ("flag", "end", "__x", "type", "_anon1")
                @test BMN_W._blob_member_name(n, namer) == n
            end
            @test BMN_W._blob_member_name("true", namer) == "true_"
        end
        # A derived name that is another member's: no accessor, never the other's.
        ms = [Dict{String,Any}("name" => "a\$b"), Dict{String,Any}("name" => "a_b"),
              Dict{String,Any}("name" => nothing)]
        @test BMN_W._blob_member_names(ms, BMN_W.make_cpp_identifier) == [nothing, "a_b", nothing]
        @test BMN_W._doc_member_name("_vptr\$Base") == "_vptr\\\$Base"
    end

    @testset "C++: a polymorphic byte blob reads and writes" begin
        (code, M) = bmn_module("cpp")
        @test !occursin(":_vptr\$", code)
        @test occursin("if s === :_vptr_Base", code)
        @test occursin("if s === :_vptr_Base\n            unsafe_store!", code)   # the setter's branch
        Poly = bmn_g(M, :Poly)
        @test fieldnames(Poly) == (:_data,)
        bytes = ntuple(i -> i <= 8 ? UInt8(0x10 + i) : i == 9 ? 0x01 : i == 10 ? 0x07 : 0x00, 16)
        v = bmn_call(Poly, bytes)
        @test bmn_call(getproperty, v, :flag) == 0x01
        @test bmn_call(getproperty, v, :n) == Cint(7)
        @test bmn_call(getproperty, v, :_vptr_Base) == Ptr{Cvoid}(0x1817161514131211)
        w = bmn_call(bmn_g(M, :setproperty), v, :n, 41)
        @test bmn_call(getproperty, w, :n) == Cint(41)
        @test bmn_call(getproperty, w, :flag) == 0x01
        w = bmn_call(bmn_g(M, :setproperty), w, :_vptr_Base, Ptr{Cvoid}(UInt(0x42)))
        @test bmn_call(getproperty, w, :_vptr_Base) == Ptr{Cvoid}(UInt(0x42))
        @test bmn_call(getproperty, w, :n) == Cint(41)
        w = bmn_call(bmn_g(M, :setproperties), v; flag = 0x00, n = 3)
        @test (bmn_call(getproperty, w, :flag), bmn_call(getproperty, w, :n)) == (0x00, Cint(3))
        # The layout table names the vtable pointer as the accessor does.
        @test bmn_call(bmn_g(M, :member_offset), :c_Base, :_vptr_Base) == 0
        @test bmn_call(bmn_g(M, :member_offset), :Poly, :n) == 9

        @testset "a `\$` of the class's own: the namer's name, the C spelling kept in the table" begin
            Odd = bmn_g(M, :Odd)
            @test fieldnames(Odd) == (:_data,)
            o = bmn_call(Odd, ntuple(i -> i == 9 ? 0x05 : 0x00, 12))
            @test bmn_call(getproperty, o, :a_b) == Cint(5)
            @test bmn_call(bmn_g(M, :member_offset), :Odd, :a_b) == 8
            @test bmn_call(bmn_g(M, :member_offset), :Odd, :a__b) == 8   # what the table keyed before
        end

        @testset "docstrings escape the `\$`: a bitfield record's, a union's" begin
            @test occursin("member `_vptr\\\$BF`", code)
            @test occursin("union member `u\\\$v`", code)
            @test !occursin(r"`[A-Za-z_]*\$[A-Za-z]", replace(code, "\\\$" => ""))
            doc = bmn_doc(M, :get__vptr_BF)
            @test occursin("_vptr\$BF", doc)
            bf = bmn_call(bmn_g(M, :BF))
            @test bmn_call(bmn_g(M, :get__vptr_BF), bf) == C_NULL
            @test occursin("u\$v", bmn_doc(M, :get_u_v))
        end
    end

    @testset "C: a byte blob with a `\$` in a member's name reads and writes" begin
        (code, M) = bmn_module("c")
        @test !occursin(":x\$y", code)
        P = bmn_g(M, :P)
        @test fieldnames(P) == (:_data,)
        v = bmn_call(P, (0x02, 0x09, 0x00, 0x00, 0x00))
        @test bmn_call(getproperty, v, :x_y) == Cint(9)
        @test bmn_call(getproperty, v, :c) == 0x02
        w = bmn_call(bmn_g(M, :setproperty), v, :x_y, 12)
        @test bmn_call(getproperty, w, :x_y) == Cint(12)
        @test bmn_call(bmn_g(M, :member_offset), :P, :x_y) == 1
        @test occursin("u\$v", bmn_doc(M, :get_CU_u_v))
    end

    @testset "a `\$` outside a string or a quote is refused at write" begin
        bad = "module Bad\nf(x, s) = (s === :_vptr\$Base ? 1 : 2)\nend\n"
        @test_throws ErrorException BMN_W._assert_wrapper_parses(bad, "Bad")
        err = try BMN_W._assert_wrapper_parses(bad, "Bad"); "" catch e; sprint(showerror, e) end
        @test occursin("outside a string", err)
        # A string's interpolation, a quote's and a macro's are meant; a call
        # of `\$` inside a macro is not.
        ok = "module Ok\ng(s) = Base.error(\"no field \$s\")\nh(x) = quote \$x + 1 end\nk(x) = @eval f(\$x)\nend\n"
        @test BMN_W._assert_wrapper_parses(ok, "Ok") === nothing
        bad2 = "module Bad2\nf(x) = GC.@preserve x (x === :_vptr\$Base)\nend\n"
        @test_throws ErrorException BMN_W._assert_wrapper_parses(bad2, "Bad2")
    end
end
