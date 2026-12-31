# =============================================================================
# Enums, enumerators, records and members with names Julia or the wrapper has
# a use for (2026-11-28)
#
# What abi_fuzz's identifier mode still found once parameter names were fixed
# (test_argument_names.jl): 16 of 60 C units and 12 of 60 C++ units gave a
# module that did not load or a wrap that was refused, and five more an
# accessor that threw. All of it is ordinary C:
#
#   enum { ccall }; struct cglobal {…};     Julia lets no module bind either
#   struct Tuple {…}; enum { Union };       a docstring on a method names them
#                                           in the module it is in
#   enum quote {…}; enum __ {…};            the C generator declared an enum
#                                           under the library's spelling
#   struct _check_build_identity {…};       the wrapper's own function
#   struct S { char _pad_tail; … };         a field the wrapper adds itself
#   struct S { char baremodule; };          a field that does not parse
#   union x_ {…} as a member's type         declared `x`; an accessor's own
#                                           argument is `x`
#   member types named `quote`, `Ref`       spelled raw by a bitfield record's
#                                           getter
#
# and seeds 61 to 120 as C++ (2026-11-29):
#
#   struct S { struct NTuple n; };          the struct loop typed the member as
#                                           Base's `NTuple` (`enum NTuple` too)
#   struct N { struct Cint c[2]; };         the thunk laid the array out as C's
#                                           `int[2]`
#
# The answers are asked of Julia and of the wrapper's own text, never listed:
# the name screen (`_bindable_name`, `_doc_signature_refs`,
# `_own_function_clashes`, `_local_type_shadows`), `_reserved_word`, and
# `_own_field_name`.
#
# No compiler: the rules, and the text of both generators for made-up
# metadata. test_identifier_names_live.jl uses a library.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _IN_W = RepliBuild.Wrapper

_in_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

function _in_config(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "idnames$lang"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "$lang"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    return RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end

# Every top-level form of the module is one Julia lowers: `const ccall = …`,
# a struct with two fields of one name and a type named `__` are refused
# there, as they are when the file is included.
function _in_lowering_errors(text::AbstractString)
    errs = String[]
    ex = Meta.parseall(String(text))
    mod = first(e for e in ex.args if e isa Expr && e.head === :module)
    for e in mod.args[3].args
        e isa Expr || continue
        low = try
            Meta.lower(Main, e)
        catch err
            push!(errs, sprint(showerror, err))
            continue
        end
        (low isa Expr && low.head === :error) && push!(errs, string(low.args[1]))
    end
    return errs
end

_in_enum(under, pairs) = Dict{String,Any}(
    "kind" => "enum", "julia_type" => under, "underlying_type" => "unsigned int", "byte_size" => "0x4",
    "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in pairs])
_in_member(name, c, j, off, size; bits = nothing) = bits === nothing ?
    Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j, "offset" => off, "size" => size) :
    Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j, "offset" => nothing, "size" => size,
                     "data_bit_offset" => bits[1], "bit_size" => bits[2])
_in_record(kind, size, members) = Dict{String,Any}("kind" => kind, "byte_size" => size, "scope" => "",
                                                   "members" => Any[members...])

# The library of test/identifier_names_test, as its metadata would have it.
function _in_metadata(lang)
    sym(c, cpp) = lang == "c" ? c : cpp
    fn(name, mangled, demangled, params, ret) = Dict{String,Any}(
        "name" => name, "mangled" => sym(name, mangled), "demangled" => sym(name, demangled), "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true,
        "has_object_pointer" => false,
        "parameters" => Any[Dict{String,Any}("name" => p[1], "c_type" => p[2], "julia_type" => p[3]) for p in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
    return Dict{String,Any}(
        "functions" => Any[
            fn("quote_after", "_Z11quote_after5quote", "quote_after(quote)", [("q", "quote", "quote")], ("quote", "quote")),
            fn("padded_sum", "_Z10padded_sum6padded", "padded_sum(padded)", [("p", "padded", "padded")], ("int", "Cint")),
            fn("holder_sum", "_Z10holder_sumPK6holder", "holder_sum(holder const*)",
               [("h", "const holder*", "Ptr{holder}")], ("int", "Cint")),
        ],
        "struct_definitions" => Dict{String,Any}(
            "__enum__quote" => _in_enum("Cuint", ["QUOTE_A" => 0, "QUOTE_B" => 5, "QUOTE_C" => 6]),
            "__enum__macro" => _in_enum("Cuint", ["MODE_READ" => 1, "MODE_WRITE" => 2, "MODE_EXEC" => 4]),
            "__enum____" => _in_enum("Cuint", ["UNDER_ZERO" => 0, "UNDER_SEVEN" => 7, "UNDER_NINE" => 9]),
            "padded" => _in_record("struct", "0xc", [_in_member("_pad_0", "char", "UInt8", "0x0", 1),
                                                     _in_member("_pad_tail", "int", "Cint", "0x4", 4),
                                                     _in_member("baremodule", "char", "UInt8", "0x8", 1)]),
            "x_" => _in_record("union", "0x4", [_in_member("i", "int", "Cint", "0x0", 4),
                                                _in_member("f", "float", "Cfloat", "0x0", 4)]),
            "holder" => _in_record("struct", "0xc", [_in_member("bits", "unsigned int", "Cuint", nothing, 4; bits = (0, 3)),
                                                     _in_member("zero", "x_", "x_", "0x4", 4),
                                                     _in_member("q", "quote", "quote", "0x8", 4)]),
        ),
        "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}())
end

# The text of the one function `name`, signature to `end`.
function _in_body(text, name)
    m = match(Regex("^function \\Q$name\\E\\(.*?^end\$", "ms"), text)
    return m === nothing ? "" : String(m.match)
end

@testset "Names Julia or the wrapper has a use for" begin
    @testset "what Julia lets a module bind" begin
        for n in ("ccall", "cglobal")
            @test (n, _IN_W._bindable_name(n)) == (n, false)
        end
        # Ordinary names; and a reserved word, which is its emitter's to
        # escape or the sanitizer's to move, not this question.
        for n in ("x", "count", "Tuple", "__", "end", "quote", "where")
            @test (n, _IN_W._bindable_name(n)) == (n, true)
        end
        # It is Julia's answer: a module of the running Julia refuses both
        # shapes, and takes an ordinary name.
        m = Module(:T)
        @test_throws Exception Core.eval(m, Meta.parse("const ccall = 1"))
        @test_throws Exception Core.eval(m, Meta.parse("struct cglobal\n x::Int\nend"))
        @test Core.eval(m, Meta.parse("const ccall_ = 1")) == 1
        # An enumerator of that name is refused whatever the wrapper's text is.
        @test _IN_W._screen_enumerator("ccall") === :unbindable
        @test _IN_W._screen_enumerator("cglobal") === :unbindable
        @test _IN_W._screen_enumerator("eval") === :every_module
        @test _IN_W._screen_enumerator("KIND_PLAIN") === nothing
        @test occursin("`ccall`", _IN_W._screen_why(:unbindable, "ccall"))
    end

    @testset "an enumerator Julia will not bind takes its enum's name" begin
        chunks = _IN_W._EnumChunk[_IN_W._PendingEnum("Kind", "C enum: Kind (underlying type: unsigned int)", "Cuint",
                                                     Pair{String,Any}["KIND_PLAIN" => 0, "ccall" => 1, "cglobal" => 2])]
        (out, finals) = _IN_W._render_enum_chunks(chunks, Dict{String,Symbol}())
        text = join(out)
        @test finals["Kind"] == ["KIND_PLAIN", "Kind_ccall", "Kind_cglobal"]
        @test occursin("const KIND_PLAIN = Kind(0)", text)                 # byte for byte
        @test occursin("const Kind_ccall = Kind(1)", text) && occursin("const Kind_cglobal = Kind(2)", text)
        @test !occursin(r"^const (ccall|cglobal) ="m, text)
        @test occursin("Julia lets no module bind the name `ccall`; the enumerator is `Kind_ccall`.", text)
        @test _in_lowering_errors("module M\nimport RepliBuild\n$text\nend") == String[]
    end

    @testset "a record or an enum Julia will not bind moves; one the sanitizer renamed moves when asked" begin
        meta = Dict{String,Any}("struct_definitions" => Dict{String,Any}(
            "ccall" => _in_record("struct", "0x4", [_in_member("n", "int", "Cint", "0x0", 4)]),
            "__enum__cglobal" => _in_enum("Cuint", ["A" => 0]),
            "x_" => _in_record("union", "0x4", [_in_member("i", "int", "Cint", "0x0", 4)]),
            "plain" => _in_record("struct", "0x4", [_in_member("n", "int", "Cint", "0x0", 4)]),
            "_check_build_identity" => _in_record("struct", "0x4", [_in_member("v", "int", "Cint", "0x0", 4)])),
            "functions" => Any[])
        sc = _IN_W._NameScreen()
        out = _IN_W._screen_records(sc, meta, _IN_W._sanitize_c_type_name)
        @test sort!(collect(keys(out["struct_definitions"]))) ==
              ["__enum__c_cglobal", "_check_build_identity", "c_ccall", "plain", "x_"]
        @test sort!(collect(keys(meta["struct_definitions"]))) ==
              ["__enum__cglobal", "_check_build_identity", "ccall", "plain", "x_"]          # the library's own, untouched
        @test all(m -> m.why === :unbindable, sc.moves) && length(sc.moves) == 2
        @test sc.respelled == Dict("x" => "x_")
        @test "plain" in sc.kept[:type] && !("x" in sc.kept[:type])
        # A later generation the verdict told to move `x` and the wrapper's own function's namesake.
        sc2 = _IN_W._NameScreen(probe = false, move = Dict((:type, "x") => :own_use,
                                                           (:type, "_check_build_identity") => :own_binding))
        out2 = _IN_W._screen_records(sc2, meta, _IN_W._sanitize_c_type_name)
        @test sort!(collect(keys(out2["struct_definitions"]))) ==
              ["__enum__c_cglobal", "c_ccall", "c_check_build_identity", "c_x", "plain"]
        report = _IN_W._screen_report(sc2)
        @test "type `x_` is bound as `c_x`: the wrapper's own text uses `x`" in report
        # The name reported is the name declared: the sanitizer reads `c__check…` as `c_check…`.
        @test "type `_check_build_identity` is bound as `c_check_build_identity`: the wrapper itself binds " *
              "`_check_build_identity`" in report
        @test issorted(report)
    end

    # abi_fuzz identifier seed 38 as C, on Windows (2026-11-30): a library
    # `struct Float64` kept its name, since the wrapper's text never says
    # `Float64`, and GeneratorC's layout proof measured every member of that
    # type as Julia's eight-byte `Float64`. The record holding two of them got
    # a `_pad_tail` C does not have (48 bytes for 32). On Linux the struct is
    # 8 bytes, as Julia's is, and nothing showed.
    @testset "a record or an enum named like a Julia bits type moves in any text" begin
        # Julia's answer: a type of plain bits, which is what C scalars are spelled with.
        for n in ("Float64", "Int32", "UInt32", "Int16", "UInt8", "Bool", "Cint", "Clong", "Csize_t",
                  "Cstring", "Cvoid", "Int128", "ComplexF64")
            @test (n, _IN_W._record_name_refusal(n)) == (n, :scalar_type)
        end
        # Not one: an ordinary name, a function of Base, and types of Base
        # that are not plain bits (the text's own use of them is the verdict's).
        for n in ("plain", "length", "Tuple", "NTuple", "Ptr", "String", "Dict", "Integer", "Any", "Float64x")
            @test (n, _IN_W._record_name_refusal(n)) == (n, nothing)
        end
        @test _IN_W._record_name_refusal("ccall") === :unbindable
        @test occursin("`Float64`", _IN_W._screen_why(:scalar_type, "Float64"))

        # struct Float64 { int a, b, c; };   typedef struct { short s[3]; } UInt32;
        # enum Int16 { I16_LOW = 1, I16_HIGH = 70000 };
        # struct scalars { struct Float64 two[2]; UInt32 u; short t; enum Int16 e;
        #                  struct Float64 one; int tail; uint32_t w; int16_t h; };
        ints = [_in_member("a", "int", "Cint", "0x0", 4), _in_member("b", "int", "Cint", "0x4", 4),
                _in_member("c", "int", "Cint", "0x8", 4)]
        meta = Dict{String,Any}(
            "functions" => Any[], "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}(),
            "struct_definitions" => Dict{String,Any}(
                "Float64" => _in_record("struct", "0xc", ints),
                "plain" => _in_record("struct", "0xc", ints),
                "UInt32" => _in_record("struct", "0x6", [_in_member("s", "short[3]", "NTuple{3, Cshort}", "0x0", 6)]),
                "__enum__Int16" => _in_enum("Cuint", ["I16_LOW" => 1, "I16_HIGH" => 70000]),
                # The shape that was wrong: struct holder { struct Float64 two[2]; };
                "holder" => _in_record("struct", "0x18", [
                    _in_member("two", "Float64[2]", "NTuple{2, Float64}", "0x0", 24)]),
                "scalars" => _in_record("struct", "0x3c", [
                    _in_member("two", "Float64[2]", "NTuple{2, Float64}", "0x0", 24),
                    _in_member("u", "UInt32", "UInt32", "0x18", 6),
                    _in_member("t", "short", "Cshort", "0x1e", 2),
                    _in_member("e", "Int16", "Int16", "0x20", 4),
                    _in_member("one", "Float64", "Float64", "0x24", 12),
                    _in_member("tail", "int", "Cint", "0x30", 4),
                    # C's own scalars, which the metadata spells the same way.
                    _in_member("w", "uint32_t", "UInt32", "0x34", 4),
                    _in_member("h", "int16_t", "Int16", "0x38", 2)]),
                # The control: the same holder of a type with an ordinary name.
                "holds_plain" => _in_record("struct", "0x1c", [
                    _in_member("two", "plain[2]", "NTuple{2, plain}", "0x0", 24),
                    _in_member("tail", "int", "Cint", "0x18", 4)])))

        # The probe moves them, and so does a generation no verdict told to.
        for sc in (_IN_W._NameScreen(), _IN_W._NameScreen(probe = false))
            out = _IN_W._screen_records(sc, meta, _IN_W._sanitize_c_type_name)
            @test sort!(collect(keys(out["struct_definitions"]))) ==
                  ["__enum__c_Int16", "c_Float64", "c_UInt32", "holder", "holds_plain", "plain", "scalars"]
            @test sort!([m.from => m.to for m in sc.moves]) ==
                  ["Float64" => "c_Float64", "Int16" => "c_Int16", "UInt32" => "c_UInt32"]
            @test all(m -> m.kind === :type && m.why === :scalar_type, sc.moves)
            spelled = Dict(m["name"] => (m["c_type"], m["julia_type"]) for m in out["struct_definitions"]["scalars"]["members"])
            # A member follows its record; C's `uint32_t` and `int16_t` stay Julia's.
            @test spelled["two"] == ("c_Float64[2]", "NTuple{2, c_Float64}")
            @test spelled["one"] == ("c_Float64", "c_Float64")
            @test spelled["u"] == ("c_UInt32", "c_UInt32") && spelled["e"] == ("c_Int16", "c_Int16")
            @test spelled["w"] == ("uint32_t", "UInt32") && spelled["h"] == ("int16_t", "Int16")
        end
        @test sort!(collect(keys(meta["struct_definitions"]))) ==
              ["Float64", "UInt32", "__enum__Int16", "holder", "holds_plain", "plain", "scalars"]   # the library's own, untouched

        # A wrap: one generation, whose text stands, and whose structs are C's.
        cfg = _in_config("c")
        generations = Ref(0)
        ((code, _), screen, _) = mktemp() do path, io
            redirect_stdout(io) do
                _IN_W._screened_generations(meta, _IN_W._sanitize_c_type_name; what = "IdScalars") do md
                    generations[] += 1
                    (_IN_W.generate_introspective_module_c(cfg, _in_libref(), md, "IdScalars",
                                                           _IN_W.create_type_registry(cfg), true; abi = :sysv), nothing)
                end
            end
        end
        @test generations[] == 1
        report = _IN_W._screen_report(screen)
        for n in ("Float64", "Int16", "UInt32")
            @test count(startswith("type `$n` is bound as `c_$n`: "), report) == 1
        end
        @test !any(l -> occursin("`plain`", l) || occursin("`scalars`", l), report)
        @test _IN_W._assert_wrapper_loadable(code, "IdScalars") === nothing
        @test _in_lowering_errors(code) == String[]
        # The module declares no type of Julia's name, and the holder has no
        # field of one where the library's is meant.
        @test !occursin(r"^(primitive type|struct|mutable struct|const) (Float64|UInt32|Int16)\b"m, code)
        @test occursin(r"^struct c_Float64$"m, code) && occursin(r"^struct c_UInt32$"m, code)
        @test occursin(r"^primitive type c_Int16 <: "m, code)
        body = match(r"^struct scalars\n(.*?)^end$"ms, code)
        @test body !== nothing
        fields = body === nothing ? String[] : String[strip(l) for l in split(body.captures[1], '\n') if !isempty(strip(l))]
        for f in ("two::NTuple{2, c_Float64}", "u::c_UInt32", "t::Cshort", "e::c_Int16", "one::c_Float64",
                  "tail::Cint", "w::UInt32", "h::Int16")
            @test f in fields
        end
        # Evaluated, the structs have C's sizes and offsets: no padding stands
        # where a member was measured as Julia's type. `holds_plain` is the
        # control, and reads the same.
        ex = Meta.parseall(code)
        mod = first(e for e in ex.args if e isa Expr && e.head === :module)
        host = Module(:IdScalarsHost)
        Core.eval(host, :(import RepliBuild))
        for e in mod.args[3].args
            (e isa Expr && (e.head === :struct || e.head === :primitive ||
                            (e.head === :macrocall && e.args[end] isa Expr && e.args[end].head === :struct))) || continue
            Core.eval(host, e)
        end
        # (Kept as `Float64`, `holder` was 32 bytes: two of the library's
        # struct and eight bytes of `_pad_tail`.)
        @test sizeof(Core.eval(host, :holder)) == 0x18
        S = Core.eval(host, :scalars)
        @test sizeof(S) == 0x3c
        for (m, off) in ((:two, 0), (:u, 24), (:t, 30), (:e, 32), (:one, 36), (:tail, 48), (:w, 52), (:h, 56))
            @test (m, Int(fieldoffset(S, Base.fieldindex(S, m)))) == (m, off)
        end
        @test sizeof(Core.eval(host, :c_Float64)) == 12 && sizeof(Core.eval(host, :c_UInt32)) == 6
        P = Core.eval(host, :holds_plain)
        @test sizeof(P) == 0x1c && Int(fieldoffset(P, Base.fieldindex(P, :tail))) == 24
    end

    @testset "reserved words, and a field the generator adds" begin
        @test _IN_W._reserved_word("baremodule") && _IN_W._reserved_word("end") && _IN_W._reserved_word("true")
        for n in ("where", "in", "isa", "ccall", "x", "primitive", "type", "")
            @test (n, _IN_W._reserved_word(n)) == (n, false)
        end
        @test _IN_W.make_c_identifier("baremodule") == "baremodule_"
        @test _IN_W.make_cpp_identifier("baremodule") == "baremodule_"
        # What the two functions did before is what they do.
        for (n, want) in ("end" => "end_", "type" => "type_", "nothing" => "nothing_", "where" => "where",
                          "in" => "in", "count" => "count", "ccall" => "ccall", "_pad_0" => "_pad_0", "x_" => "x_")
            @test (n, _IN_W.make_c_identifier(n)) == (n, want)
            @test (n, _IN_W.make_cpp_identifier(n)) == (n, want)
        end
        @test _IN_W._own_field_name("_pad_tail", Set(["a", "b"])) == "_pad_tail"
        @test _IN_W._own_field_name("_pad_tail", Set(["_pad_tail"])) == "_pad_tail_"
        @test _IN_W._own_field_name("_pad_0", Set(["_pad_0", "_pad_0_"])) == "_pad_0__"
    end

    @testset "what a docstring leaves to the module it is in" begin
        refs = _IN_W._doc_signature_refs()
        @test :Tuple in refs && :Union in refs
        documented = "module M\n\"\"\"doc\"\"\"\nfunction f(x) end\nend"
        plain = "module M\nfunction f(x) end\nend"
        @test issubset(["Tuple", "Union"], _IN_W._name_uses(documented).refs)
        @test isempty(intersect(["Tuple", "Union"], _IN_W._name_uses(plain).refs))
        # It is true of the running Julia: with `Tuple` or `Union` bound to
        # something else, a documented method is an error where it is defined.
        for n in ("Tuple", "Union")
            m = Module(:T)
            Core.eval(m, Meta.parse("const $n = 3"))
            @test Core.eval(m, Meta.parse("f(x::Int) = 1")) isa Function
            @test_throws Exception Core.eval(m, Meta.parse("\"doc\"\ng(x::Int) = 1"))
        end
    end

    @testset "a function's own name where it writes a type" begin
        sh(t) = sort!(collect(_IN_W._local_type_shadows(t)))
        @test sh("function getproperty(x::T, s::Symbol)\n r = Ref(1)\n return unsafe_load(Ptr{x}(p))\nend") == ["x"]
        @test sh("function get_m(s::T)::s\n return 1\nend") == ["s"]                    # the return type is converted to inside
        @test sh("function f(u::T, v::Cint)\n unsafe_store!(Ptr{Cint}(p), v)\nend") == String[]
        @test sh("function f(a)\n data = collect(a)\n return NTuple{4, data}\nend") == ["data"]
        @test sh("function f(a)\n y = a::v\n v = 1\n return y\nend") == ["v"]
        @test sh("f(x) = (y -> Ref{y}(1))(x)") == ["y"]
        # A `where` variable is a type. A parameter's own annotation is read outside the function.
        @test sh("function with(s::T; kw...) where {T}\n r = Ref{T}(s)\n return r[]\nend") == String[]
        @test sh("function f(x::Ptr{x})\n return 1\nend") == String[]
        @test sh("function f(x)\n g = (x::Int) -> x\n return g(x)\nend") == String[]
        # A constructor call and `convert`'s first argument write a type too
        # (a C++ byte blob's getter and setter of a member of the union `x`).
        @test sh("function getproperty(x::keeps, s::Symbol)\n bytes = getfield(x, 1)\n return x(bytes)\nend") == ["x"]
        @test sh("function f(x::keeps, v)\n return getfield(convert(x, v), 1)\nend") == ["x"]
        @test sh("function f(x::keeps, v)\n return getfield(Base.convert(x, v), 1)\nend") == ["x"]
        @test sh("function f(a)\n bytes = collect(a)\n return bytes(bytes)\nend") == ["bytes"]
        # A call of an argument's value, or of a local function, is not one.
        @test sh("function f(x::keeps, v)\n return convert(T, x)\nend") == String[]
        # A local assigned a type is converted to on purpose.
        @test sh("function f(x::T, s, v) where {T}\n ft = fieldtype(T, 1)\n return Base.convert(ft, v)\nend") == String[]
        @test sh("function f(x)\n g = function (y) y end\n function h(z) z end\n return g(h(x))\nend") == String[]
        @test sh("f(x) = g(x)") == String[]
        # No function, no local.
        @test sh("const A = Ptr{x}\nstruct S\n x::Ptr{x}\nend\nx = 1") == String[]
        @test _IN_W._name_uses("module M\nfunction f(x::T)\n return Ptr{x}\nend\nend").shadows == Set(["x"])
    end

    @testset "the verdict on a text" begin
        function asked(text; types = String[], functions = String[], respelled = Dict{String,String}())
            sc = _IN_W._NameScreen(probe = false)
            union!(sc.kept[:type], types)
            union!(sc.kept[:function], functions)
            merge!(sc.respelled, respelled)
            next = _IN_W._screen_verdict(sc, "module M\n$text\nend")
            return next === nothing ? Dict{Tuple{Symbol,String},Symbol}() : next.move
        end
        own = "function _check()\n return 1\nend\n"
        # The wrapper's function first, then the library's struct and its zero-initializer.
        @test asked(own * "struct _check\n v::Cint\nend\nfunction _check()\n return _check(0)\nend";
                    types = ["_check"]) == Dict((:type, "_check") => :own_binding)
        # ...or after it: one method, defined twice.
        @test asked("struct _check\n v::Cint\nend\n_check() = _check(0)\n" * own;
                    types = ["_check"]) == Dict((:type, "_check") => :own_binding)
        # An enum has no constructor the wrapper writes: any function of its name is another's.
        @test asked(own * "primitive type _check <: Integer 32 end"; types = ["_check"]) ==
              Dict((:type, "_check") => :own_binding)
        @test asked("primitive type E <: Integer 32 end\nfunction E(name)\n return 8\nend"; types = ["E"]) ==
              Dict((:type, "E") => :own_binding)
        # A struct and its zero-initializer alone: nothing to move.
        @test isempty(asked("struct plain\n v::Cint\nend\nplain() = plain(0)"; types = ["plain"]))
        # A helper after the struct, of another signature: both still answer.
        @test isempty(asked("struct size_of\n v::Cint\nend\nsize_of() = size_of(0)\nfunction size_of(name)\n return 8\nend";
                            types = ["size_of"]))
        # Where a library function has the name too, the function is the one that moves.
        conf = asked("struct conf\n v::Cint\nend\nconf() = conf(0)\nfunction conf()\n return 1\nend";
                     types = ["conf"], functions = ["conf"])
        @test conf == Dict((:function, "conf") => :type_constructor)
        # A type an accessor cannot name: its own argument has the name.
        acc = "struct x\n data::NTuple{4, UInt8}\nend\nstruct keeps\n _data::NTuple{8, UInt8}\nend\n" *
              "function getproperty(x::keeps, s::Symbol)\n return unsafe_load(Ptr{x}(p))\nend"
        @test asked(acc; types = ["x", "keeps"]) == Dict((:type, "x") => :own_use)
        @test asked(acc; types = ["keeps"], respelled = Dict("x" => "x_")) == Dict((:type, "x") => :own_use)
        @test isempty(asked(acc; types = ["keeps"]))            # no type of the library has the name
        @test isempty(asked(replace(acc, "x::keeps" => "obj::keeps"); types = ["x", "keeps"]))

        # A library `struct Tuple`: the probe moved it, and it stays moved where a docstring is.
        probe(text) = begin
            sc = _IN_W._NameScreen()
            push!(sc.met, (:type, "Tuple"))
            push!(sc.moves, _IN_W._NameMove(:type, "Tuple", "c_Tuple", :probe, "Tuple"))
            (_IN_W._screen_verdict(sc, text), sc)
        end
        (next, sc) = probe("module M\nstruct c_Tuple\n a::Cint\nend\n\"\"\"doc\"\"\"\nfunction f(t::c_Tuple)\n return 1\nend\nend")
        @test next === nothing && sc.moves[1].why === :own_use
        (next, _) = probe("module M\nstruct c_Tuple\n a::Cint\nend\nfunction f(t::c_Tuple)\n return 1\nend\nend")
        @test next !== nothing && !haskey(next.move, (:type, "Tuple"))        # nothing uses it: the library keeps its name
    end

    @testset "the C generator" begin
        cfg = _in_config("c")
        code = _IN_W.generate_introspective_module_c(cfg, _in_libref(), _in_metadata("c"), "IdNamesC",
                                                     _IN_W.create_type_registry(cfg), true; abi = :sysv)
        # Each enum is declared once, under the name its uses spell.
        @test count(r"^primitive type c_quote <: "m, code) == 1
        @test count(r"^primitive type c__ <: "m, code) == 1
        @test count(r"^const c_macro = Cuint$"m, code) == 1
        @test !occursin(r"^(primitive type|const|struct|mutable struct) (quote|macro|__)\b"m, code)
        @test !occursin(r"^(mutable )?struct (c_quote|c_macro|c__) (end|<:)"m, code)             # no empty stand-in
        @test occursin(r"^function quote_after\(q::Union\{c_quote, Integer\}\)::c_quote"m, code)
        # The library's members keep their names; the padding takes one beside them.
        @test occursin("struct padded\n    _pad_0::UInt8\n    _pad_0_::NTuple{3, UInt8}\n    _pad_tail::Cint\n" *
                       "    baremodule_::UInt8\n    _pad_tail_::NTuple{3, UInt8}\nend", code)
        # A bitfield record's getters spell a member's type as it is declared.
        @test occursin(r"^function get_q\(s::holder\)::c_quote"m, code)
        @test occursin("unsafe_load(Ptr{c_quote}(p))", _in_body(code, "get_q"))
        @test occursin(r"^function get_zero\(s::holder\)::x$"m, code)
        @test _IN_W._assert_wrapper_loadable(code, "IdNamesC") === nothing
        @test _in_lowering_errors(code) == String[]
    end

    @testset "the C++ generator" begin
        cfg = _in_config("cpp")
        res = Base.invokelatest(_IN_W.generate_introspective_module_cpp, cfg, _in_libref(), _in_metadata("cpp"),
                                "IdNamesCpp", _IN_W.create_type_registry(cfg), true)
        code = res isa Tuple ? String(first(res)) : String(res)
        @test count(r"^primitive type c_quote <: "m, code) == 1
        @test occursin("struct padded\n    _pad_0::UInt8\n    _pad_0_::NTuple{3, UInt8}\n    _pad_tail::Cint\n" *
                       "    baremodule_::UInt8\n    _pad_tail_::NTuple{3, UInt8}\nend", code)
        # The getter of a member whose type is an enum, and of one that is a
        # union (a record of bytes, built from them).
        @test occursin(r"^function get_q\(s::holder\)::c_quote"m, code)
        @test occursin("Ptr{c_quote}", _in_body(code, "get_q"))
        @test occursin(r"^function get_zero\(s::holder\)::x$"m, code)
        @test occursin("return x(ntuple(", _in_body(code, "get_zero"))
        @test !occursin("unsafe_load", _in_body(code, "get_zero"))
        # (A docstring's "Arguments" list names the library's types: it describes the C++ declaration.)
        @test !any(l -> !startswith(l, "- ") && occursin(r"::(quote|x_)\b|Ptr\{(quote|x_)\}", l), split(code, '\n'))
        @test _IN_W._assert_wrapper_loadable(code, "IdNamesCpp") === nothing
        @test _in_lowering_errors(code) == String[]
    end

    # abi_fuzz identifier seeds 90 and 106 (2026-11-29): a member whose type
    # is the library's `struct NTuple` or `enum NTuple` was typed as Base's
    # `NTuple` in the C++ wrapper's struct, a field of another size. The
    # sanitizer names such a type `c_NTuple`; the struct loop read the
    # member's spelling as Julia's before asking whether it names a record.
    @testset "a member typed by a record or enum named like a Julia type (C++)" begin
        cfg = _in_config("cpp")
        meta = Dict{String,Any}(
            "functions" => Any[Dict{String,Any}(
                "name" => "boxes_sum", "mangled" => "_Z9boxes_sum5boxes", "demangled" => "boxes_sum(boxes)",
                "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => false,
                "exported" => true, "has_object_pointer" => false,
                "parameters" => Any[Dict{String,Any}("name" => "x", "c_type" => "boxes", "julia_type" => "boxes")],
                "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))],
            "struct_definitions" => Dict{String,Any}(
                "NTuple" => _in_record("struct", "0x8", [_in_member("a", "signed char", "Int8", "0x0", 1),
                                                         _in_member("b", "int", "Cint", "0x4", 4)]),
                "__enum__Ptr" => _in_enum("Cint", ["PTR_LOW" => -2, "PTR_HIGH" => 9]),
                # Bullet's nested `enum _` (GJK's `eStatus::_`), emitted `c__`,
                # which the sanitizer reads again as `c_`.
                "__enum___" => _in_enum("Cuint", ["Valid" => 0, "Failed" => 2]),
                "boxes" => _in_record("struct", "0x30", [_in_member("one", "NTuple", "NTuple", "0x0", 8),
                                                         _in_member("p", "Ptr", "Ptr", "0x8", 4),
                                                         _in_member("two", "NTuple[2]", "NTuple{2, NTuple}", "0xc", 16),
                                                         _in_member("at", "const NTuple *", "Ptr{NTuple}", "0x20", 8),
                                                         _in_member("tag", "char", "UInt8", "0x28", 1),
                                                         _in_member("st", "_", "_", "0x2c", 4)])),
            "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}())
        res = Base.invokelatest(_IN_W.generate_introspective_module_cpp, cfg, _in_libref(), meta,
                                "IdNamesCppTypes", _IN_W.create_type_registry(cfg), true)
        code = res isa Tuple ? String(first(res)) : String(res)
        body = match(r"^struct boxes\n(.*?)^end$"ms, code)
        @test body !== nothing
        fields = body === nothing ? String[] : [strip(l) for l in split(body.captures[1], '\n') if !isempty(strip(l))]
        # Each member of the library's type is a field of the type the module emits.
        for f in ("one::c_NTuple", "p::c_Ptr", "two::NTuple{2, c_NTuple}", "at::Ptr{c_NTuple}", "tag::UInt8", "st::c__")
            @test f in fields
        end
        # No field type names Julia's `NTuple` or `Ptr` where the library's is meant.
        @test !any(f -> occursin(_IN_W._name_token("NTuple"), f) || occursin(_IN_W._name_token("Ptr"), f), fields)
        @test occursin(r"^struct c_NTuple$"m, code) && occursin(r"^primitive type c_Ptr <: "m, code)
        # The C spelling of a Julia type keeps Julia's meaning: only a name the
        # library declares is respelled.
        @test _IN_W._record_name_as_emitted("NTuple{2, UInt8}", Set(["NTuple"])) == "NTuple{2, UInt8}"
        @test _IN_W._record_name_as_emitted("Ptr{Cvoid}", Set(["NTuple", "Ptr"])) == "Ptr{Cvoid}"
        @test _IN_W._assert_wrapper_loadable(code, "IdNamesCppTypes") === nothing
        @test _in_lowering_errors(code) == String[]
    end

    # abi_fuzz identifier seed 117 (2026-11-29): an array member of the
    # library's `struct Cint` was laid out in the thunk as an array of C's
    # `int`, and the tail padding hid it: the record had its size and the
    # wrong bytes after its first eight.
    @testset "an array of a record named like a Julia scalar, in a thunk" begin
        T = RepliBuild.JLCSIRGenerator.TypeUtils
        SG = RepliBuild.JLCSIRGenerator.StructGen
        recs = Dict{String,Any}(
            "Cint" => _in_record("struct", "0x10", [_in_member("v", "long long", "Clonglong", "0x0", 8),
                                                    _in_member("w", "int", "Cint", "0x8", 4)]),
            "__enum__Cdouble" => _in_enum("Cuint", ["D0" => 0]),
            "pair_of" => _in_record("struct", "0x20", [_in_member("two", "Cint[2]", "NTuple{2, Cint}", "0x0", 32)]))
        # A name the library declares is its record or enum, in an array too.
        @test T.map_cpp_type("Cint[2]", recs) == "!llvm.array<2 x !llvm.struct<\"Cint\">>"
        @test T.map_cpp_type("Cint[2][3]", recs) == "!llvm.array<2 x !llvm.array<3 x !llvm.struct<\"Cint\">>>"
        @test T.map_cpp_type("Cdouble[4]", recs) == "!llvm.array<4 x !llvm.struct<\"Cdouble\">>"
        @test SG._member_mlir_type("const Cint[2]", recs) == "!llvm.array<2 x !llvm.struct<\"Cint\">>"
        # Without the records, or for C's own spellings, the scalar.
        @test T.map_cpp_type("Cint[2]") == "!llvm.array<2 x i32>"
        @test T.map_cpp_type("int[2]", recs) == "!llvm.array<2 x i32>"
        @test T.map_cpp_type("Cint *[2]", recs) == "!llvm.array<2 x !llvm.ptr>"
        # The body: one member of 32 bytes, the two records (an array's element
        # is its record's bytes), and no padding standing in for them.
        body = SG.get_llvm_equivalent_type_string("pair_of", recs["pair_of"], recs)
        @test body == "!llvm.struct<packed (!llvm.array<2 x !llvm.array<16 x i8>>) >"
        @test SG._mlir_layout(SG._member_mlir_type("Cint[2]", recs), recs) == (32, 8)
        @test SG._mlir_layout(body, recs)[1] == 32
    end
end
