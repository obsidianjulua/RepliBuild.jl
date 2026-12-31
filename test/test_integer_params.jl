#!/usr/bin/env julia
# test/test_integer_params.jl — a C++ `unsigned char`, `signed char` or `uint8_t`
# to `int64_t` parameter takes any Julia integer, and no overload beside it loses
# a call (2026-12-31).
#
# The metadata spells these `UInt8` to `Int64`, which `_INTEGER_CTYPES` does not
# list, so each took exactly that type: `glm::u8vec4(255, 128, 0, 255)` was a
# `MethodError`. `_fixed_integer_positions` (`RealsCpp.jl`) relaxes one only where
# no other function of the name takes an integer there as something else.
#
# As test_real_params.jl: the generator writes one module twice, now and with
# `_fixed_integer_positions` answering "none", the wrapper as it was. Each `ccall`
# and `invoke` of the parsed text is replaced by a recorder, and every function is
# called with every kind of argument in both. No toolchain; the live calls are
# devtests' test_integer_params_live.jl.
#
# Negative checks: `_fixed_integer_positions` answering an empty Dict fails "what
# newly works"; without its `length(taken) == 1`, "every call that worked reaches
# the same function".

using Test
using Libdl
using RepliBuild

const _IP_W = RepliBuild.Wrapper

_ip_p(n, c, j) = Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j)
function _ip_f(name, sym, types...; tier2 = false, class = "", this = false, is_vararg = false)
    ps = Any[_ip_p("a$i", t...) for (i, t) in enumerate(types)]
    this && pushfirst!(ps, _ip_p("this", "$class*", "Ptr{$class}"))
    is_vararg && push!(ps, _ip_p("varargs...", "...", "Any"))
    full = isempty(class) ? name : "$class::$name"
    return Dict{String,Any}("name" => name, "mangled" => sym, "demangled" => "$full($(join(first.(types), ", ")))",
        "class" => class, "is_method" => !isempty(class), "is_vararg" => is_vararg, "is_noexcept" => !tier2, "nounwind" => !tier2,
        "exported" => true, "has_object_pointer" => this, "parameters" => ps,
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))
end

const _IP_UC = ("unsigned char", "UInt8")
const _IP_SC = ("signed char", "Int8")
const _IP_CH = ("char", "UInt8")
const _IP_I = ("int", "Cint")
const _IP_S = ("short", "Cshort")
const _IP_B = ("bool", "Bool")
const _IP_D = ("double", "Cdouble")
const _IP_E = ("Mode", "Mode")
const _IP_CS = ("const char*", "Ptr{UInt8}")
const _IP_REC = ("const Rec*", "Ptr{Rec}")
const _IP_VP = ("const void*", "Ptr{Cvoid}")
# Every width of its own, alone: name => (C type, the metadata's type).
const _IP_LONE = ["l_uchar" => _IP_UC, "l_cuchar" => ("const unsigned char", "UInt8"), "l_schar" => _IP_SC,
    "l_cschar" => ("const signed char", "Int8"), "l_u8" => ("uint8_t", "UInt8"), "l_i8" => ("int8_t", "Int8"),
    "l_u16" => ("uint16_t", "UInt16"), "l_i16" => ("int16_t", "Int16"), "l_u32" => ("uint32_t", "UInt32"),
    "l_i32" => ("int32_t", "Int32"), "l_u64" => ("uint64_t", "UInt64"), "l_i64" => ("int64_t", "Int64")]

const _IP_FUNCTIONS = vcat(
    [_ip_f(n, n, t) for (n, t) in _IP_LONE],
    [_ip_f("thunked", "thunked_us", _IP_UC, _IP_SC; tier2 = true), _ip_f("varf", "varf_u", _IP_UC; is_vararg = true)],
    [_ip_f("num", "num_u", _IP_UC), _ip_f("num", "num_i", _IP_I)],
    [_ip_f("numt", "numt_u", _IP_UC; tier2 = true), _ip_f("numt", "numt_i", _IP_I; tier2 = true)],
    [_ip_f("sho", "sho_u", _IP_UC), _ip_f("sho", "sho_s", _IP_S)],
    [_ip_f("sgn", "sgn_u", _IP_UC), _ip_f("sgn", "sgn_s", _IP_SC)],
    [_ip_f("chr", "chr_u", _IP_UC), _ip_f("chr", "chr_c", _IP_CH), _ip_f("chr", "chr_s", _IP_SC)],
    [_ip_f("boo", "boo_u", _IP_UC), _ip_f("boo", "boo_b", _IP_B)],
    [_ip_f("en", "en_u", _IP_UC), _ip_f("en", "en_m", _IP_E)],
    [_ip_f("flo", "flo_u", _IP_UC), _ip_f("flo", "flo_d", _IP_D)],
    [_ip_f("txt", "txt_u", _IP_UC), _ip_f("txt", "txt_s", _IP_CS)],
    [_ip_f("ptr", "ptr_u", _IP_UC), _ip_f("ptr", "ptr_r", _IP_REC)],
    [_ip_f("vp", "vp_u", _IP_UC; tier2 = true), _ip_f("vp", "vp_v", _IP_VP; tier2 = true)],
    # two arguments
    [_ip_f("same", "same_ui", _IP_UC, _IP_I), _ip_f("same", "same_us", _IP_UC, _IP_CS)],
    [_ip_f("cross", "cross_ui", _IP_UC, _IP_I), _ip_f("cross", "cross_iu", _IP_I, _IP_UC)],
    [_ip_f("boot", "boot_us", _IP_UC, _IP_S), _ip_f("boot", "boot_bv", _IP_B, _IP_VP)],
    # a member function beside a static one of its name
    [_ip_f("name", "Rec_name_m"; class = "Rec", this = true), _ip_f("name", "Rec_name_s", _IP_UC; class = "Rec")])

_ip_meta() = Dict{String,Any}("functions" => deepcopy(_IP_FUNCTIONS), "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}(),
    "struct_definitions" => Dict{String,Any}(
        "Rec" => Dict{String,Any}("kind" => "struct", "name" => "Rec", "byte_size" => "0x4",
            "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint", "offset" => "0x0", "size" => 4)]),
        "__enum__Mode" => Dict{String,Any}("kind" => "enum", "name" => "Mode", "byte_size" => "0x4",
            "underlying_type" => "unsigned int", "julia_type" => "Cuint",
            "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in ("MODE_A" => 0, "MODE_B" => 1, "MODE_C" => 7)])))

function _ip_generate()
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "integer_params"
    root = "$(escape_string(dir))"
    [wrap]
    language = "cpp"
    [wrap.varargs]
    varf = [["Cint"]]
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    res = redirect_stdout(devnull) do
        _IP_W.generate_introspective_module_cpp(cfg, lib, _ip_meta(), "IntegerParams", _IP_W.create_type_registry(cfg), true)
    end
    return res isa Tuple ? String(first(res)) : String(res)
end

# What a call of the wrapper gives C, with the C++ function's symbol.
struct _IPReached
    symbol::String
    values::Vector{Any}
end
function _ip_record(sym, types, args...)
    vals = Any[]
    for (T, a) in zip(types, args)
        v = Base.unsafe_convert(T, Base.cconvert(T, a))          # raises where the call would
        push!(vals, v isa Union{Ptr,Cstring} ? :address : v)
    end
    return _IPReached(String(sym), vals)
end
_ip_invoke(name, _, args...) =
    _IPReached(replace(String(name), r"^_mlir_ciface_|_thunk$" => ""), Any[a isa RepliBuild.JITManager.PointerArg ? :address : a for a in args])

_ip_recorded(x) = x
function _ip_recorded(x::Expr)
    if x.head === :macrocall && x.args[1] === Symbol("@ccall")
        c = x.args[end]
        c.head === :(::) && (c = c.args[1])
        s = c.args[1]                          # LIBRARY_PATH.var"symbol"
        as = [a for a in c.args[2:end] if !(a isa Expr && a.head === :parameters)]
        va = [b for a in c.args[2:end] if a isa Expr && a.head === :parameters for b in a.args]
        all = vcat(as, va)
        return :($(_ip_record)($(QuoteNode(s.args[2].value)), ($((a.args[2] for a in all)...),), $((a.args[1] for a in all)...)))
    end
    if x.head === :call && x.args[1] === :ccall && x.args[2] isa Expr && x.args[2].head === :tuple && x.args[2].args[1] isa QuoteNode
        return :($(_ip_record)($(x.args[2].args[1]), $(x.args[4]), $(map(_ip_recorded, x.args[5:end])...)))
    end
    if x.head === :call && x.args[1] == :(RepliBuild.JITManager.invoke)
        return :($(_ip_invoke)($(map(_ip_recorded, x.args[2:end])...)))
    end
    # (A declared return type would convert the record.)
    x.head === :function && Meta.isexpr(x.args[1], :(::)) && return Expr(:function, x.args[1].args[1], map(_ip_recorded, x.args[2:end])...)
    return Expr(x.head, map(_ip_recorded, x.args)...)
end

function _ip_module(text)
    text = replace(text, "RepliBuild.JITManager.initialize_global_jit(LIBRARY_PATH)" => "nothing")
    m = Module(:IntegerParamsProbe)
    for ex in Meta.parseall(text).args
        Core.eval(m, _ip_recorded(ex))
    end
    return Base.invokelatest(getfield, m, :IntegerParams)
end

# The wrapper as it is, and as it was.
const _IP_AFTER = _ip_generate()
@eval _IP_W _fixed_integer_positions(functions, struct_types, what_at, others) = Dict{String,Set{Int}}()
const _IP_BEFORE = Base.invokelatest(_ip_generate)
Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do          # (docstrings replaced)
    Base.include(_IP_W, joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "RealsCpp.jl"))
end

const _IP_NOW = _ip_module(_IP_AFTER)
const _IP_WAS = _ip_module(_IP_BEFORE)

# The symbol and the values a call reaches C with, or the kind of error.
function _ip_call(mod, name, args)
    r = try
        Base.invokelatest(Base.invokelatest(getfield, mod, name), args...)
    catch e
        e isa MethodError ? :MethodError : e isa InexactError ? :InexactError : :error
    end
    return r isa _IPReached ? (r.symbol, r.values) : r
end
_ip_heads(text, name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function $name\\((.*?)\\)(?:::\\S+)?\$", "m"), text)])

@testset "a fixed-width integer parameter takes any integer" begin

    @testset "the signatures" begin
        h(n) = _ip_heads(_IP_AFTER, n)
        for (n, (_, jt)) in _IP_LONE
            @test (n, h(n)) == (n, ["a1::Integer"])
            @test (n, _ip_heads(_IP_BEFORE, n)) == (n, ["a1::$jt"])
        end
        @test h("thunked") == ["a1::Integer, a2::Integer"]
        @test h("varf") == ["a1::Integer"] && h("varf_Cint") == ["a1::Integer, va_1::Integer"]
        # Two methods beside another integer, as they were.
        @test h("num") == h("numt") == h("sho") == ["a1::Integer", "a1::UInt8"]
        @test h("sgn") == ["a1::Int8", "a1::UInt8"] && h("boo") == ["a1::Bool", "a1::UInt8"]
        @test h("cross") == ["a1::Integer, a2::UInt8", "a1::UInt8, a2::Integer"]
        syms(t) = sort!([String(m.captures[1]) for m in eachmatch(r"Mangled symbol: `([^`]+)`", t)])
        @test allunique(_IP_W._method_sig_keys(_IP_AFTER))
        @test syms(_IP_AFTER) == syms(_IP_BEFORE) && length(syms(_IP_AFTER)) == length(_IP_FUNCTIONS) - 1   # (a variadic one names none)
    end

    # Every kind of argument, as each module has it.
    kinds(m) = (r = Ref(Base.invokelatest(getfield(m, :Rec), Cint(3)));
        Pair{String,Any}["Int" => 5, "Int32" => Int32(5), "UInt8" => 0x05, "Int8" => Int8(5), "BigInt" => big(5), "Bool" => true,
            "Int16" => Int16(5), "300" => 300, "-5" => -5, "Float64" => 1.0, "Float32" => 1.0f0, "Ptr" => Ptr{Cvoid}(0), "a Rec" => r,
            "enum" => getfield(m, :MODE_B), "String" => "1", "nothing" => nothing])
    was = Base.invokelatest(kinds, _IP_WAS)
    now = Base.invokelatest(kinds, _IP_NOW)
    same(a, b) = b isa Tuple && a[1] == b[1] && length(a[2]) == length(b[2]) &&
        all(((x, y),) -> isequal(x, y) || (x isa Base.Enum && Integer(x) == Integer(y)), zip(a[2], b[2]))

    checked = Ref(0); kept = Ref(0)
    moved = Dict{Tuple{String,Vector{String}},Any}()
    @testset "every call that worked reaches the same function, with the same values" begin
        names = unique(String[isempty(f["class"]) ? f["name"] : "$(f["class"])_$(f["name"])" for f in _IP_FUNCTIONS])
        for n in names, count_ in (1, 2)
            any(x -> x.nargs - 1 == count_, Base.invokelatest(methods, Base.invokelatest(getfield, _IP_WAS, Symbol(n)))) || continue
            for ix in Iterators.product(ntuple(_ -> eachindex(was), count_)...)
                what = first.(was[collect(ix)])
                a = _ip_call(_IP_WAS, Symbol(n), last.(was[collect(ix)]))
                b = _ip_call(_IP_NOW, Symbol(n), last.(now[collect(ix)]))
                checked[] += 1
                if a isa Tuple
                    kept[] += 1
                    same(a, b) || @test (n, what, b) == (n, what, a)
                elseif b != a
                    moved[(n, what)] = b
                end
            end
        end
        @test checked[] > 1000 && kept[] > 100
    end

    @testset "what newly works, and where it goes" begin
        to(n, args...) = get(moved, (n, collect(String, args)), nothing)
        for (n, (_, jt)) in _IP_LONE
            T = getfield(Base, Symbol(jt))
            for x in ("Int", "Int32", "UInt8", "Int8", "BigInt", "Int16")
                got = _ip_call(_IP_NOW, Symbol(n), (Dict(now)[x],))
                @test (n, x, got) == (n, x, (n, Any[T(5)])) && got[2][1] isa T
            end
        end
        # A value C's type does not hold.
        @test to("l_uchar", "300") === to("l_uchar", "-5") === to("l_schar", "300") === :InexactError
        # A thunk is given the C type's own width.
        t = to("thunked", "Int", "-5")
        @test t == ("thunked_us", Any[0x05, Int8(-5)]) && t[2][1] isa UInt8 && t[2][2] isa Int8
        @test to("varf", "Int") == ("varf_u", Any[0x05])
        # Beside what takes no integer.
        for (n, s) in ("flo" => "flo_u", "txt" => "txt_u", "ptr" => "ptr_u", "vp" => "vp_u", "Rec_name" => "Rec_name_s")
            @test (n, to(n, "Int")) == (n, (s, Any[0x05]))
        end
        @test to("same", "Int", "Int") == ("same_ui", Any[0x05, Int32(5)]) && to("same", "Int", "String") == ("same_us", Any[0x05, :address])
        # Beside an integer, a bool or an enum: nothing moved.
        @test !any(k -> k[1] in ("num", "numt", "sho", "sgn", "chr", "boo", "en", "cross", "boot"), keys(moved))
        # Integers alone (nothing else took one), and never a float.
        @test !any(kv -> kv[2] isa Tuple && any(in(("Float64", "Float32", "nothing")), kv[1][2]), moved)
    end
end
