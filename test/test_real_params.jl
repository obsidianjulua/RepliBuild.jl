#!/usr/bin/env julia
# test/test_real_params.jl — a C++ `double` or `float` parameter takes any Julia
# real number, and no overload beside it loses a call (2026-12-25).
#
# Such a position was the C type itself: `cx_make(1, 2)` was a `MethodError`
# where C++ converts and a C wrapper did. Beside other overloads of the name it
# takes only what none of them takes (`RealsCpp.jl`, `_real_levels`).
#
# The proof is a comparison. The generator writes one module twice, as it is and
# with `_real_levels` answering "the C type" everywhere, which is the wrapper as it
# was. Every call the wrapper makes (`ccall`, `JITManager.invoke`) is replaced in
# the parsed text by a recorder that converts the arguments as the call would and
# gives back the C++ function's symbol and its values, so each body's own
# conversions run. Then every function is called with every kind of argument in
# both. No toolchain; the live calls are devtests' test_real_params_live.jl.
#
# Negative checks: `:integer` ignored in `_real_levels` (integers taken beside an
# integer overload), or `:number` ignored (beside an enum), fail "every call that
# worked reaches the same function".

using Test
using Libdl
using RepliBuild

const _RP_W = RepliBuild.Wrapper

_rp_p(n, c, j) = Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j)
# One overload: `name`, its symbol, `(C type, Julia type)` per parameter. `tier2`: may throw, so it takes a thunk.
function _rp_f(name, sym, types...; tier2 = false, class = "", this = false, is_vararg = false, ret = ("int", "Cint"))
    ps = Any[_rp_p("a$i", t...) for (i, t) in enumerate(types)]
    this && pushfirst!(ps, _rp_p("this", "$class*", "Ptr{$class}"))
    is_vararg && push!(ps, _rp_p("varargs...", "...", "Any"))
    full = isempty(class) ? name : "$class::$name"
    return Dict{String,Any}("name" => name, "mangled" => sym, "demangled" => "$full($(join(first.(types), ", ")))",
        "class" => class, "is_method" => !isempty(class), "is_vararg" => is_vararg, "is_noexcept" => !tier2, "nounwind" => !tier2,
        "exported" => true, "has_object_pointer" => this, "parameters" => ps,
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
end

const _RP_D = ("double", "Cdouble")
const _RP_F = ("float", "Cfloat")
const _RP_I = ("int", "Cint")
const _RP_L = ("long", "Clong")
const _RP_B = ("bool", "Bool")
const _RP_E = ("Mode", "Mode")
const _RP_BITS = ("Bits", "Bits")
const _RP_CS = ("const char*", "Ptr{UInt8}")
const _RP_LD = ("long double", "Any")
const _RP_REC = ("const Rec*", "Ptr{Rec}")
const _RP_VP = ("const void*", "Ptr{Cvoid}")

_rp_enum(name, members...) = Dict{String,Any}("kind" => "enum", "name" => name, "byte_size" => "0x4",
    "underlying_type" => "unsigned int", "julia_type" => "Cuint",
    "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in members])
_rp_rec(name) = Dict{String,Any}("kind" => "struct", "name" => name, "byte_size" => "0x4",
    "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint", "offset" => "0x0", "size" => 4)])

# Every set of overloads, each function named for what it takes.
const _RP_FUNCTIONS = vcat(
    [_rp_f("lone", "lone_d", _RP_D), _rp_f("lone_f", "lone_f", _RP_F), _rp_f("lone_c", "lone_c", ("const double", "Cdouble")),
     _rp_f("thunked", "thunked_df", _RP_D, _RP_F; tier2 = true),
     _rp_f("varf", "varf_d", _RP_D; is_vararg = true)],
    [_rp_f("num", "num_i", _RP_I), _rp_f("num", "num_d", _RP_D)],
    [_rp_f("intf", "intf_i", _RP_I; tier2 = true), _rp_f("intf", "intf_f", _RP_F; tier2 = true)],
    [_rp_f("ints", "ints_i", _RP_I), _rp_f("ints", "ints_l", _RP_L), _rp_f("ints", "ints_d", _RP_D)],
    [_rp_f("ff", "ff_f", _RP_F), _rp_f("ff", "ff_d", _RP_D)],
    [_rp_f("ffi", "ffi_f", _RP_F), _rp_f("ffi", "ffi_d", _RP_D), _rp_f("ffi", "ffi_i", _RP_I)],
    [_rp_f("ld", "ld_d", _RP_D), _rp_f("ld", "ld_e", _RP_LD)],
    [_rp_f("boo", "boo_b", _RP_B), _rp_f("boo", "boo_d", _RP_D)],
    [_rp_f("txt", "txt_s", _RP_CS), _rp_f("txt", "txt_d", _RP_D)],
    [_rp_f("txti", "txti_s", _RP_CS), _rp_f("txti", "txti_d", _RP_D), _rp_f("txti", "txti_i", _RP_I)],
    [_rp_f("en", "en_m", _RP_E), _rp_f("en", "en_d", _RP_D)],
    [_rp_f("enp", "enp_m", _RP_E), _rp_f("enp", "enp_p", _RP_REC), _rp_f("enp", "enp_d", _RP_D)],
    [_rp_f("bits", "bits_b", _RP_BITS), _rp_f("bits", "bits_p", _RP_REC), _rp_f("bits", "bits_d", _RP_D)],
    [_rp_f("ptr", "ptr_r", _RP_REC), _rp_f("ptr", "ptr_d", _RP_D)],
    [_rp_f("vp", "vp_v", _RP_VP; tier2 = true), _rp_f("vp", "vp_d", _RP_D; tier2 = true)],
    # two arguments, told apart by either
    [_rp_f("cross", "cross_id", _RP_I, _RP_D), _rp_f("cross", "cross_di", _RP_D, _RP_I)],
    [_rp_f("both", "both_ii", _RP_I, _RP_I), _rp_f("both", "both_dd", _RP_D, _RP_D)],
    [_rp_f("steal", "steal_ip", _RP_I, _RP_VP), _rp_f("steal", "steal_dr", _RP_D, _RP_REC), _rp_f("steal", "steal_ds", _RP_D, _RP_CS)],
    [_rp_f("late", "late_pd", _RP_REC, _RP_D), _rp_f("late", "late_pi", _RP_REC, _RP_I)],
    # a member function beside a static one of its name
    [_rp_f("name", "Rec_name_m"; class = "Rec", this = true), _rp_f("name", "Rec_name_s", _RP_D; class = "Rec")])

_rp_meta() = Dict{String,Any}("functions" => deepcopy(_RP_FUNCTIONS), "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}(),
    "struct_definitions" => Dict{String,Any}("Rec" => _rp_rec("Rec"), "__enum__Mode" => _rp_enum("Mode", "MODE_A" => 0, "MODE_B" => 1, "MODE_C" => 7),
                                             "__enum__Bits" => _rp_enum("Bits", "BIT_1" => 1, "BIT_2" => 2, "BIT_4" => 4, "BIT_8" => 8)))

function _rp_generate()
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "real_params"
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
        _RP_W.generate_introspective_module_cpp(cfg, lib, _rp_meta(), "RealParams", _RP_W.create_type_registry(cfg), true)
    end
    return res isa Tuple ? String(first(res)) : String(res)
end

# What a call of the wrapper gives C, with the C++ function's symbol.
struct _RPReached
    symbol::String
    values::Vector{Any}
end
function _rp_record(sym, types, args...)
    vals = Any[]
    for (T, a) in zip(types, args)
        c = Base.cconvert(T, a)
        v = Base.unsafe_convert(T, c)          # raises where the call would
        push!(vals, v isa Union{Ptr,Cstring} ? :address : v)
    end
    return _RPReached(String(sym), vals)
end
_rp_invoke(name, _, args...) =
    _RPReached(replace(String(name), r"^_mlir_ciface_|_thunk$" => ""), Any[a isa RepliBuild.JITManager.PointerArg ? :address : a for a in args])

_rp_recorded(x) = x
function _rp_recorded(x::Expr)
    if x.head === :macrocall && x.args[1] === Symbol("@ccall")
        c = x.args[end]
        c.head === :(::) && (c = c.args[1])
        s = c.args[1]                          # LIBRARY_PATH.var"symbol"
        as = [a for a in c.args[2:end] if !(a isa Expr && a.head === :parameters)]
        va = [b for a in c.args[2:end] if a isa Expr && a.head === :parameters for b in a.args]
        all = vcat(as, va)
        return :($(_rp_record)($(QuoteNode(s.args[2].value)), ($((a.args[2] for a in all)...),), $((a.args[1] for a in all)...)))
    end
    if x.head === :call && x.args[1] === :ccall && x.args[2] isa Expr && x.args[2].head === :tuple && x.args[2].args[1] isa QuoteNode
        return :($(_rp_record)($(x.args[2].args[1]), $(x.args[4]), $(map(_rp_recorded, x.args[5:end])...)))
    end
    if x.head === :call && x.args[1] == :(RepliBuild.JITManager.invoke)
        return :($(_rp_invoke)($(map(_rp_recorded, x.args[2:end])...)))
    end
    # (A declared return type would convert the record.)
    x.head === :function && Meta.isexpr(x.args[1], :(::)) && return Expr(:function, x.args[1].args[1], map(_rp_recorded, x.args[2:end])...)
    return Expr(x.head, map(_rp_recorded, x.args)...)
end

function _rp_module(text)
    text = replace(text, "RepliBuild.JITManager.initialize_global_jit(LIBRARY_PATH)" => "nothing")
    m = Module(:RealParamsProbe)
    for ex in Meta.parseall(text).args
        Core.eval(m, _rp_recorded(ex))
    end
    return Base.invokelatest(getfield, m, :RealParams)
end

# The wrapper as it is, and as it was: with the C type at every such position.
const _RP_AFTER = _rp_generate()
@eval _RP_W _real_levels(kinds)::Vector{Union{Nothing,Symbol}} = Union{Nothing,Symbol}[nothing for _ in (isempty(kinds) ? () : first(kinds))]
const _RP_BEFORE = Base.invokelatest(_rp_generate)
Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do          # (docstrings replaced)
    Base.include(_RP_W, joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "RealsCpp.jl"))
end

const _RP_NOW = _rp_module(_RP_AFTER)
const _RP_WAS = _rp_module(_RP_BEFORE)

# The symbol and the values a call reaches C with, or the kind of error.
function _rp_call(mod, name, args)
    r = try
        Base.invokelatest(Base.invokelatest(getfield, mod, name), args...)
    catch e
        e isa MethodError ? :MethodError : :error
    end
    return r isa _RPReached ? (r.symbol, r.values) : r
end
_rp_heads(text, name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function $name\\((.*?)\\)(?:::\\S+)?\$", "m"), text)])

const _RP_ANY = "Base.Real"
const _RP_NOINT = "Union{Base.AbstractFloat, Base.Rational, Base.AbstractIrrational}"

@testset "a double or float parameter takes a real number" begin

    @testset "what a position takes" begin
        k = _RP_W._real_kind
        @test k("Cdouble") === k("Float64") === :Float64 && k("Cfloat") === :Float32
        @test k("Integer") === k("Cint") === k("Bool") === k("Clonglong") === k("Int128") === :integer
        @test k(_RP_W._C_INTEGER_PARAM) === :integer
        @test k("Any") === :number && k("Any"; anything = :none) === :none
        @test k("Mode"; is_enum = ==("Mode")) === :integer && k("Rec") === :none
        for s in (_RP_W._CHAR_POINTER_UNION, _RP_W._STD_STRING_PARAM, "Ref{Cdouble}", "Union{Ptr{Cdouble}, AbstractVector{Cdouble}}",
                  "NTuple{2, Cdouble}", "Union{Base.Complex, complex_double}", "Ptr{Cvoid}")
            @test (s, k(s)) == (s, :none)
        end
        for s in ("Float16", "Union{Nothing, Real}", "Union{Cdouble, Nothing}", "Base.Real", "Number")
            @test (s, k(s)) == (s, :number)
        end
    end

    @testset "how much, beside what" begin
        l(ks...) = _RP_W._real_levels([[k] for k in ks])[1]
        @test l(:Float64) === l(:Float64, :none) === l(:Float64, :Float64) === l(:Float32, :none, :Float32) === :any
        @test l(:Float64, :integer) === l(:integer, :none, :Float32) === :noninteger
        @test l(:Float64, :Float32) === l(:Float64, :number) === l(:Float32, :Float64, :integer) === l(:number, :integer, :Float64) === nothing
        @test _RP_W._real_levels([[:Float64, :integer], [:integer, :Float64]]) == [:noninteger, :noninteger]
        @test isempty(_RP_W._real_levels(Vector{Symbol}[])) && isempty(_RP_W._real_levels([Symbol[]]))
    end

    @testset "the signatures" begin
        h(n) = _rp_heads(_RP_AFTER, n)
        @test h("lone") == ["a1::$_RP_ANY"] && h("lone_f") == h("lone_c") == ["a1::$_RP_ANY"]
        @test h("thunked") == ["a1::$_RP_ANY, a2::$_RP_ANY"]
        @test h("varf") == ["a1::$_RP_ANY"] && h("varf_Cint") == ["a1::$_RP_ANY, va_1::Integer"]
        @test h("num") == sort(["a1::Integer", "a1::$_RP_NOINT"]) == h("intf")
        @test h("ff") == ["a1::Cdouble", "a1::Cfloat"]
        @test h("ld") == ["a1::Any", "a1::Cdouble"] == h("en")
        @test "a1::$_RP_NOINT" in h("boo") && "a1::$_RP_ANY" in h("txt") && "a1::$_RP_NOINT" in h("txti")
        @test "a1::$_RP_ANY" in h("ptr") && "a1::$_RP_NOINT" in h("enp") && "a1::$_RP_NOINT" in h("bits")
        @test h("Rec_name") == ["a1::$_RP_ANY", "this::Any"]
        # The prediction and the loop agree: nothing is defined twice, and nothing is lost.
        syms(t) = sort!([String(m.captures[1]) for m in eachmatch(r"Mangled symbol: `([^`]+)`", t)])
        @test allunique(_RP_W._method_sig_keys(_RP_AFTER))
        @test syms(_RP_AFTER) == syms(_RP_BEFORE) && length(syms(_RP_AFTER)) == length(_RP_FUNCTIONS) - 1   # (a variadic one names none)
    end

    rec = Ref(Base.invokelatest(getfield(_RP_WAS, :Rec), Cint(3)))
    recs = (was = rec, now = Ref(Base.invokelatest(getfield(_RP_NOW, :Rec), Cint(3))))
    # Every kind of argument, as each module has it.
    kinds(m, r) = Pair{String,Any}["Int" => 1, "Int32" => Int32(1), "UInt8" => 0x01, "BigInt" => big(1), "Bool" => true,
        "Float16" => Float16(1), "Float32" => 1.0f0, "Float64" => 1.0, "1.5" => 1.5, "BigFloat" => big(1.0), "Rational" => 1 // 1, "pi" => pi,
        "Complex" => 1.0 + 0im, "Ref" => Ref(1.0), "Ptr" => Ptr{Cvoid}(0), "Ptr{Rec}" => Ptr{getfield(m, :Rec)}(0), "a Rec" => r,
        "enum" => getfield(m, :MODE_B), "bits" => getfield(m, :BIT_2), "String" => "1", "Vector" => [1.0], "nothing" => nothing]
    was = Base.invokelatest(kinds, _RP_WAS, recs.was)
    now = Base.invokelatest(kinds, _RP_NOW, recs.now)
    same(a, b) = a isa Tuple && b isa Tuple ? a[1] == b[1] && length(a[2]) == length(b[2]) &&
        all(((x, y),) -> isequal(x, y) || (x isa Base.Enum && Integer(x) == Integer(y)), zip(a[2], b[2])) : false

    checked = Ref(0); kept = Ref(0)
    moved = Dict{Tuple{String,Vector{String}},Any}()
    @testset "every call that worked reaches the same function, with the same values" begin
        names = unique(String[isempty(f["class"]) ? f["name"] : "$(f["class"])_$(f["name"])" for f in _RP_FUNCTIONS])
        for n in names, count_ in (1, 2)
            hasn(m) = any(x -> x.nargs - 1 == count_, Base.invokelatest(methods, Base.invokelatest(getfield, m, Symbol(n))))
            hasn(_RP_WAS) || continue
            # (Of two arguments, one of each sort is enough: every pair is a method to compile.)
            pick = count_ == 1 ? eachindex(was) :
                findall(k -> k in ("Int", "Bool", "Float32", "Float64", "1.5", "Rational", "Ptr", "a Rec", "enum", "String"), first.(was))
            for ix in Iterators.product(ntuple(_ -> pick, count_)...)
                a = _rp_call(_RP_WAS, Symbol(n), last.(was[collect(ix)]))
                b = _rp_call(_RP_NOW, Symbol(n), last.(now[collect(ix)]))
                checked[] += 1
                if a isa Tuple
                    kept[] += 1
                    same(a, b) || @test (n, first.(was[collect(ix)]), b) == (n, first.(was[collect(ix)]), a)
                elseif b isa Tuple
                    moved[(n, first.(was[collect(ix)]))] = b
                end
            end
        end
        @test checked[] > 800 && kept[] > 100
    end

    @testset "what newly works, and where it goes" begin
        to(n, args...) = get(moved, (n, collect(String, args)), nothing)
        reals = ("Int", "Int32", "UInt8", "BigInt", "Bool", "Float16", "Float32", "BigFloat", "Rational", "pi")
        ints = reals[1:5]
        for r in reals
            v = r == "pi" ? Float64(pi) : 1.0
            @test (r, to("lone", r)) == (r, ("lone_d", Any[v])) && to("lone", r)[2][1] isa Cdouble
            r == "Float32" || @test (r, to("lone_f", r)) == (r, ("lone_f", Any[Float32(v)])) && to("lone_f", r)[2][1] isa Cfloat
            @test (r, to("ptr", r)) == (r, ("ptr_d", Any[v]))
            @test (r, to("vp", r)) == (r, ("vp_d", Any[v]))
            @test (r, to("txt", r)) == (r, ("txt_d", Any[v]))
            @test (r, to("Rec_name", r)) == (r, ("Rec_name_s", Any[v]))
            @test (r, to("varf", r)) == (r, ("varf_d", Any[v]))
        end
        @test to("lone_f", "Float64") == ("lone_f", Any[1.0f0]) && to("lone_f", "1.5") == ("lone_f", Any[1.5f0])
        # A thunk is given the C type's own width.
        t = to("thunked", "Int", "1.5")
        @test t == ("thunked_df", Any[1.0, 1.5f0]) && t[2][1] isa Cdouble && t[2][2] isa Cfloat
        # Beside an integer, a bool or an enum, integers never come here.
        for (n, d) in (("num", "num_d"), ("ints", "ints_d"), ("boo", "boo_d"), ("txti", "txti_d"), ("enp", "enp_d"), ("bits", "bits_d"))
            @test all(r -> (x = to(n, r); x === nothing || x[1] != d), ints)
            @test all(r -> (x = to(n, r); x !== nothing && x[1] == d), ("Float16", "Float32", "BigFloat", "Rational", "pi"))
        end
        @test to("intf", "Float64") == ("intf_f", Any[1.0f0])
        # Two floating types, a `long double`, an enum that takes any number: as it was.
        @test !any(k -> k[1] in ("ff", "ffi", "ld", "en"), keys(moved))
        # Never one of two C++ finds equally good.
        @test to("cross", "Int", "Int") === to("cross", "Float64", "Float64") === to("both", "Int", "Float64") === nothing
        @test to("cross", "Int", "Float32") == ("cross_id", Any[Int32(1), 1.0]) && to("cross", "Rational", "Int") == ("cross_di", Any[1.0, Int32(1)])
        @test to("both", "Float32", "1.5") == ("both_dd", Any[1.0, 1.5])
        @test to("steal", "Float32", "String") == ("steal_ds", Any[1.0, :address]) && to("steal", "Int", "String") === nothing
        # Only real numbers (a bitmask enum is an integer type).
        @test !any(k -> k[1] == "lone" && !(k[2][1] in (reals..., "bits")), keys(moved))
    end

    @testset "the conversion is Julia's" begin
        f(x) = _rp_call(_RP_NOW, :lone_f, (x,))
        @test f(1e300) == ("lone_f", Any[Inf32]) && isequal(f(NaN), ("lone_f", Any[NaN32])) && f(typemax(Int)) == ("lone_f", Any[Float32(typemax(Int))])
        @test f(0.1) == ("lone_f", Any[0.1f0]) && f(-Inf) == ("lone_f", Any[-Inf32])
        @test f(1 + 0im) === f("1") === f([1.0]) === :MethodError
    end

    @testset "the constructors of a factory class" begin
        fac(name, sym, ps...) = Dict{String,Any}("name" => name, "mangled" => sym, "parameters" => Any[_rp_p("a$i", t...) for (i, t) in enumerate(ps)])
        plan(fs...) = _RP_W._factory_ctor_plan(collect(fs), (n, m) -> n; is_enum = ==("Mode"))
        e = only(plan(fac("mk", "a", _RP_D, _RP_I)))
        @test e.sig_parts == ["a1::$_RP_ANY", "a2::Cint"] && e.passed == ["Cdouble(a1)", "a2"] && e.call_args == ["a1", "a2"] && !e.tagged
        both = plan(fac("mk_i", "a", _RP_I), fac("mk_d", "b", _RP_D))
        @test [x.sig_parts for x in both] == [["a1::Cint"], ["a1::$_RP_NOINT"]]
        @test [x.sig_parts for x in plan(fac("mk_f", "a", _RP_F), fac("mk_d", "b", _RP_D))] == [["a1::Cfloat"], ["a1::Cdouble"]]
        @test plan(fac("mk_e", "a", _RP_E), fac("mk_d", "b", _RP_D))[2].sig_parts == ["a1::$_RP_NOINT"]
        # A tagged one is called by its factory's name: nothing else stands beside it. A plain
        # one stands beside the tagged ones, whose shared signature is no pick of its own.
        three = plan(fac("mk_a", "a", _RP_I), fac("mk_b", "b", _RP_I), fac("mk_d", "c", _RP_D))
        @test [x.tagged for x in three] == [true, true, false] && three[3].sig_parts == ["a1::$_RP_NOINT"]
        two = plan(fac("mk_a", "a", _RP_D), fac("mk_b", "b", _RP_D))
        @test all(x -> x.tagged && x.sig_parts == ["a1::$_RP_ANY"], two)
    end
end
