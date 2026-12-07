# A C wrapper's parameter of a bitmask enum takes any integer (2026-12-06).
#
# A bitmask enum is emitted as an integer alias (`const VTermModifier = Cuint`,
# `_bitflag_enum_chunk`), and a parameter of one was typed as the alias, which
# is exactly that integer type: in the Hub's libvterm,
# `vterm_keyboard_key(vt, KEY_ENTER, 0)` was a `MethodError` (`mod::UInt32`,
# and `0` is an `Int`) while every plain integer parameter and every open-enum
# parameter beside it took the `0`. The parameter is now an integer parameter
# (`_C_INTEGER_PARAM`), converted to the integer the alias names by
# `_integer_arg_conversion`, which range-checks: a value that does not fit is
# an `InexactError`, never a truncation. The `[wrap.varargs]` path's fixed
# parameters take the same answer. The C++ generator is unchanged: it already
# types such a position `::Any` and hands it to `ccall`, which converts with
# `convert` and so range-checks too.
#
# Toolchain-free: the calls go to the C runtime's `abs` and `snprintf`, declared
# here as taking the enum.

using Test
using Libdl
using RepliBuild

const BF_W = RepliBuild.Wrapper
_bf_g(m, s) = Base.invokelatest(getfield, m, s)
_bf_call(f, args...) = Base.invokelatest(f, args...)

# A Linux handle resolves a name through the library's dependencies, so
# libjulia's path reaches libc; Windows looks only in the named DLL.
const BF_LIBC = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
                abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
# msvcrt exports the function as `_snprintf`.
const BF_SNPRINTF = Sys.iswindows() ? "_snprintf" : "snprintf"

bf_ent(n, v) = Dict{String,Any}("name" => n, "value" => v)
bf_enum(jt, ct, members) = Dict{String,Any}("kind" => "enum", "underlying_type" => ct, "julia_type" => jt,
                                            "byte_size" => jt == "Csize_t" ? "0x8" : "0x4",
                                            "enumerators" => Any[bf_ent(n, v) for (n, v) in members])
bf_p(n, jt, ct = jt) = Dict{String,Any}("name" => n, "julia_type" => jt, "c_type" => ct)

function bf_module()
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "bitflagparams"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "c"
    [wrap.varargs]
    $BF_SNPRINTF = [["Cint"]]
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    fn(name, ps, ret; vararg = false) = Dict{String,Any}(
        "name" => name, "mangled" => name, "demangled" => name, "class" => "",
        "is_method" => false, "is_vararg" => vararg, "is_noexcept" => false, "exported" => true,
        "parameters" => Any[ps...], "return_type" => Dict{String,Any}("c_type" => ret[2], "julia_type" => ret[1], "size" => 4))
    meta = Dict{String,Any}(
        "functions" => Any[
            # `int abs(int)`, declared as taking and returning... a bitmask of int.
            fn("abs", [bf_p("flags", "Flags", "Flags")], ("Cint", "int")),
            # `int snprintf(char *buf, size_t n, const char *fmt, ...)`, its
            # count declared as a bitmask enum over `size_t`.
            fn(BF_SNPRINTF, [bf_p("buf", "Ptr{UInt8}", "char*"), bf_p("n", "Sizes", "Sizes"),
                             bf_p("fmt", "Ptr{UInt8}", "const char*"),
                             Dict{String,Any}("name" => "varargs...", "julia_type" => "", "c_type" => "...")],
               ("Cint", "int"); vararg = true)],
        "globals" => Dict{String,Any}(), "function_pointer_typedefs" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "__enum__Flags" => bf_enum("Cint", "int", [("FLAG_A", 1), ("FLAG_B", 2), ("FLAG_C", 4), ("FLAG_ALL", 7)]),
            "__enum__Sizes" => bf_enum("Csize_t", "unsigned long", [("SIZE_ONE", 1), ("SIZE_TWO", 2), ("SIZE_FOUR", 4), ("SIZE_64", 64)])))
    code = BF_W.generate_introspective_module_c(cfg, BF_LIBC, meta, "BitflagParams", BF_W.create_type_registry(cfg), false)
    holder = Module(:BitflagParamsHolder)
    Base.include_string(holder, code)
    return (code, _bf_g(holder, :BitflagParams))
end

const (BF_CODE, BF_M) = bf_module()

@testset "a bitmask enum parameter takes any integer" begin
    # The enum is still an integer alias with its constants.
    @test occursin(r"^const Flags = Cint$"m, BF_CODE)
    @test _bf_g(BF_M, :Flags) === Cint
    @test occursin(r"^function abs\(flags::Union\{Integer, Base\.Enum\}\)::Cint"m, BF_CODE)
    @test occursin("flags_c = Cint(flags)", BF_CODE)

    abs_ = _bf_g(BF_M, :abs)
    FLAG_A, FLAG_C = _bf_g(BF_M, :FLAG_A), _bf_g(BF_M, :FLAG_C)
    @test _bf_call(abs_, 0) == 0                        # "no flags"
    @test _bf_call(abs_, 5) == 5                        # an Int
    @test _bf_call(abs_, UInt16(4)) == 4                # another width
    @test _bf_call(abs_, FLAG_A | FLAG_C) == 5          # an OR of members
    @test _bf_call(abs_, FLAG_C) == 4                   # a member
    @test _bf_call(abs_, -3) == 3                       # the enum's type is signed
    # A value that does not fit the type is refused, not truncated.
    @test_throws InexactError _bf_call(abs_, 2^40)
    @test_throws InexactError _bf_call(abs_, UInt64(typemax(Cuint)))
end

@testset "a bitmask enum fixed parameter of a variadic call takes any integer" begin
    sig = "function $(BF_SNPRINTF)_Cint(buf::Any, n::Union{Integer, Base.Enum}, fmt::Any, va_1::Integer)"
    @test occursin("\n" * sig, BF_CODE)
    @test occursin("n_c = Csize_t(n)", BF_CODE)
    @test occursin("n_c::Sizes", BF_CODE)               # the call's type is the enum's
    f = _bf_g(BF_M, Symbol(BF_SNPRINTF, "_Cint"))
    buf = zeros(UInt8, 32)
    @test _bf_call(f, buf, 32, "%d", 42) == 2           # an Int count
    @test String(buf[1:2]) == "42"
    buf2 = zeros(UInt8, 32)
    @test _bf_call(f, buf2, _bf_g(BF_M, :SIZE_64), "%d", 7) == 1    # a member
    @test _bf_call(f, buf2, UInt8(4), "%d", 1234) == 4  # 3 characters written into 4
    @test String(buf2[1:3]) == "123"
    @test_throws InexactError _bf_call(f, buf2, -1, "%d", 7)        # not a size_t
end
