# =============================================================================
# A C enum keeps the name 4.6.0 declared it under (2026-11-29)
#
# Up to 4.6.0 the C generator declared an enum under the library's own
# spelling while every signature and field spelled the sanitizer's. Since the
# identifier work (test_identifier_names.jl) the declaration follows the
# sanitizer, which renamed four enum types of the Hub's packages on a re-wrap:
#
#   curl        __socket_type                      ->  _socket_type
#   sundials    SUNErrCode_                        ->  SUNErrCode
#   miniaudio   ma_dr_wav__metadata_parser_stage   ->  ma_dr_wav_metadata_parser_stage
#   raylib      drwav__metadata_parser_stage       ->  drwav_metadata_parser_stage
#
# docs/src/support.md promises that a wrapper name which changes keeps its old
# name working. So the old spelling stays bound, as a `const` of the same
# type, wherever it was a name a module could bind and this one binds it
# nowhere else (`Wrapper._legacy_enum_type_aliases`). A spelling that never
# loaded (`quote`, `__`) or that Julia has a use for (`Ref`) gets none.
#
# No compiler: the rule, and the C generator's text for made-up metadata,
# loaded.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _EL_W = RepliBuild.Wrapper

_el_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

function _el_config()
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "enumlegacy"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "c"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    return RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end

_el_enum(under, c_under, pairs) = Dict{String,Any}(
    "kind" => "enum", "julia_type" => under, "underlying_type" => c_under, "byte_size" => "0x4",
    "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in pairs])

# The four shapes the Hub has, one enum that needs no alias, and three whose
# old spelling must not come back.
function _el_metadata()
    fn(name, params, ret) = Dict{String,Any}(
        "name" => name, "mangled" => name, "demangled" => name, "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true,
        "has_object_pointer" => false,
        "parameters" => Any[Dict{String,Any}("name" => p[1], "c_type" => p[2], "julia_type" => p[3]) for p in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
    return Dict{String,Any}(
        "functions" => Any[
            fn("err_text", [("code", "SUNErrCode_", "SUNErrCode_")], ("int", "Cint")),
            fn("sock_open", [("kind", "__socket_type", "__socket_type")], ("__socket_type", "__socket_type")),
            fn("stage_next", [("s", "wav__parser_stage", "wav__parser_stage")], ("int", "Cint")),
            fn("plain_next", [("p", "plain_kind", "plain_kind")], ("int", "Cint")),
        ],
        "struct_definitions" => Dict{String,Any}(
            # not a bitmask: values 0, 1, 2, 3 and negative ones
            "__enum__SUNErrCode_" => _el_enum("Cint", "int", ["SUN_ERR_MINIMUM" => -10000, "SUN_ERR_ARG" => -9999,
                                                              "SUN_SUCCESS" => 0]),
            "__enum____socket_type" => _el_enum("Cuint", "unsigned int", ["SOCK_STREAM_" => 1, "SOCK_DGRAM_" => 2,
                                                                          "SOCK_RAW_" => 3, "SOCK_RDM_" => 5]),
            "__enum__wav__parser_stage" => _el_enum("Cuint", "unsigned int", ["stage_count" => 0, "stage_read" => 1,
                                                                              "stage_done" => 3]),
            "__enum__plain_kind" => _el_enum("Cuint", "unsigned int", ["PLAIN_A" => 0, "PLAIN_B" => 1, "PLAIN_C" => 3]),
            "__enum__quote" => _el_enum("Cuint", "unsigned int", ["QUOTE_A" => 0, "QUOTE_B" => 5, "QUOTE_C" => 6]),
            "__enum____" => _el_enum("Cuint", "unsigned int", ["UNDER_ZERO" => 0, "UNDER_SEVEN" => 7, "UNDER_NINE" => 9]),
        ),
        "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}())
end

@testset "A C enum keeps the name 4.6.0 declared it under" begin
    @testset "the rule" begin
        al(pairs; taken = Set{String}()) = _EL_W._legacy_enum_type_aliases(pairs, taken)
        hub = ["__socket_type" => "_socket_type", "SUNErrCode_" => "SUNErrCode",
               "ma_dr_wav__metadata_parser_stage" => "ma_dr_wav_metadata_parser_stage",
               "drwav__metadata_parser_stage" => "drwav_metadata_parser_stage"]
        # Sorted by alias, each to the name it is declared under.
        @test al(hub) == sort(hub; by = first)
        @test length(al(hub)) == 4
        # A name the sanitizer leaves alone has one spelling.
        @test al(["plain_kind" => "plain_kind"]) == Pair{String,String}[]
        # A spelling that never loaded, or that no module can bind, stays gone.
        @test al(["quote" => "c_quote", "macro" => "c_macro", "baremodule" => "c_baremodule"]) == Pair{String,String}[]
        @test al(["__" => "c__", "_" => "c__"]) == Pair{String,String}[]
        @test al(["ccall" => "c_ccall", "cglobal" => "c_cglobal"]) == Pair{String,String}[]
        # ...and so does one Julia has a use for: the alias would take the name
        # from every body of the wrapper.
        @test al(["Ref" => "c_Ref", "Tuple" => "c_Tuple", "Ptr" => "c_Ptr", "Cint" => "c_Cint",
                  "eval" => "c_eval", "include" => "c_include"]) == Pair{String,String}[]
        # Not a plain identifier.
        @test al(["ns::E" => "ns_E", "enum E" => "enum_E", "" => "c_", "9lives" => "c_9lives"]) == Pair{String,String}[]
        # A name the module binds otherwise is that binding's.
        @test al(hub; taken = Set(["SUNErrCode_", "unrelated"])) == sort(filter(p -> first(p) != "SUNErrCode_", hub); by = first)
        # One old name, two declared names: neither. The same pair twice: once.
        @test al(["E_" => "E", "E_" => "c_E"]) == Pair{String,String}[]
        @test al(["E_" => "E", "E_" => "E"]) == ["E_" => "E"]
        @test al(["E_" => "E", "E_" => "c_E", "E_" => "E"]) == Pair{String,String}[]
        @test _EL_W._legacy_enum_alias_chunk(Pair{String,String}[]) == ""
        chunk = _EL_W._legacy_enum_alias_chunk(["E_" => "E", "F__g" => "F_g"])
        @test occursin("\nconst E_ = E\nconst F__g = F_g\n", chunk)
    end

    @testset "the C generator" begin
        cfg = _el_config()
        code = _EL_W.generate_introspective_module_c(cfg, _el_libref(), _el_metadata(), "EnumLegacy",
                                                     _EL_W.create_type_registry(cfg), true; abi = :sysv)
        # Declared once, under the name the signatures spell.
        @test count(r"^primitive type SUNErrCode <: "m, code) == 1
        @test count(r"^primitive type _socket_type <: "m, code) == 1
        @test count(r"^primitive type wav_parser_stage <: "m, code) == 1
        @test occursin(r"^function err_text\(code::Union\{SUNErrCode, Integer\}\)"m, code)
        # The old spelling, once each, as a constant of that type.
        @test count(r"^const SUNErrCode_ = SUNErrCode$"m, code) == 1
        @test count(r"^const __socket_type = _socket_type$"m, code) == 1
        @test count(r"^const wav__parser_stage = wav_parser_stage$"m, code) == 1
        @test count(r"^const \w+ = \w+$"m, match(r"# ── Enum types under the names.*?\n\n"s, code).match) == 3
        # No second type, and nothing for the names that need or deserve none.
        @test !occursin(r"^primitive type (SUNErrCode_|__socket_type|wav__parser_stage) "m, code)
        @test !occursin(r"^const (plain_kind|quote|__|macro) = "m, code)
        # The aliases come after the types they name.
        @test findfirst("const SUNErrCode_ = SUNErrCode", code).start >
              findfirst(r"^primitive type SUNErrCode <: "m, code).start
        # Exported, as 4.6.0 exported the type under that name.
        exports = match(r"^export (.*)$"m, code).captures[1]
        for n in ("SUNErrCode", "SUNErrCode_", "_socket_type", "__socket_type", "wav_parser_stage", "wav__parser_stage")
            @test n in strip.(split(exports, ","))
        end
        @test _EL_W._assert_wrapper_loadable(code, "EnumLegacy") === nothing

        # Loaded: the old name is the type, and builds its values.
        ex = Meta.parseall(code)
        @test !any(e -> e isa Expr && e.head in (:incomplete, :error), ex.args)
        mod = Core.eval(Main, first(e for e in ex.args if e isa Expr && e.head === :module))
        @test Base.invokelatest(getglobal, mod, :SUNErrCode_) === Base.invokelatest(getglobal, mod, :SUNErrCode)
        @test Base.invokelatest(getglobal, mod, :__socket_type) === Base.invokelatest(getglobal, mod, :_socket_type)
        @test Base.invokelatest(getglobal, mod, :wav__parser_stage) === Base.invokelatest(getglobal, mod, :wav_parser_stage)
        old = Base.invokelatest(getglobal, mod, :SUNErrCode_)
        @test Base.invokelatest(old, -9999) === Base.invokelatest(getglobal, mod, :SUN_ERR_ARG)
        @test !Base.invokelatest(isdefined, mod, :plain_kind_)
    end

    @testset "an old spelling the module binds otherwise is left to that binding" begin
        # Every name the generators derive goes through the same normalization
        # as a type's, so only a name the wrapper writes for itself can meet an
        # old spelling: an enum the library calls `__init__` is declared under
        # another name, and its old one is the module's own initializer.
        cfg = _el_config()
        md = _el_metadata()
        md["struct_definitions"]["__enum____init__"] =
            _el_enum("Cuint", "unsigned int", ["INIT_NONE" => 0, "INIT_HALF" => 1, "INIT_FULL" => 3])
        declared = _EL_W._sanitize_c_type_name("__init__")
        @test declared != "__init__"
        code = _EL_W.generate_introspective_module_c(cfg, _el_libref(), md, "EnumLegacyTaken",
                                                     _EL_W.create_type_registry(cfg), true; abi = :sysv)
        @test occursin(Regex("^primitive type \\Q$declared\\E <: ", "m"), code)
        @test count(r"^\s*function __init__\(\)"m, code) == 1          # the module's own, inside its load guard
        @test !occursin(r"^const __init__ = "m, code)
        @test count(r"^const __socket_type = _socket_type$"m, code) == 1        # the others are untouched
        @test count(r"^const SUNErrCode_ = SUNErrCode$"m, code) == 1
        @test _EL_W._assert_wrapper_loadable(code, "EnumLegacyTaken") === nothing
    end
end
