# =============================================================================
# A C++ wrapper's variadic call takes a by-value verdict (2026-11-29)
#
#     struct fd { float a; double b; };
#     double take_fd_and(struct fd r, int n, ...);     // compiled as C++
#
# A variadic function is called through `[wrap.varargs]`'s `@ccall` and
# nothing else: the dialect makes no variadic call, so there is no thunk. A
# non-variadic C++ function that crosses a record by value goes to its thunk
# (`is_ccall_safe`), which lays the record out as C++ does; GeneratorCpp's
# variadic interception asked nothing about records, and the `@ccall` passed
# the Julia struct `a::Cfloat; _pad_0::NTuple{4, UInt8}; b::Cdouble`, whose
# padding bytes Julia classes INTEGER where C++ has SSE. `take_fd_and(fd, 0)`
# then read its count from the wrong register and ran off its argument list.
#
# The verdict is `vararg_crossing_refusals`: what `_plain_call_refusal` names
# (the reasons `is_ccall_safe` sends a function to its thunk for, one function
# for both), and every other record, union, standard-library container or
# type the table does not lay out. A function crossing only scalars, enums and
# addresses is emitted as before. The answer is the same on every convention.
# The live half is test_cpp_varargs_byvalue_live.jl.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _VB_W = RepliBuild.Wrapper
const _VB_C = RepliBuild.Compiler
const _VB_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

# Keyword arguments become entries of their own name (`vector_size`, `conflict`).
_vb_kw(kw) = (String(k) => v for (k, v) in kw)
_vb_m(n, jt, ct, off, sz; kw...) =
    Dict{String,Any}("name" => n, "julia_type" => jt, "c_type" => ct, "offset" => off, "size" => sz, _vb_kw(kw)...)
_vb_rec(size, members...; kind = "struct", kw...) =
    Dict{String,Any}("kind" => kind, "byte_size" => "0x" * string(size, base = 16),
                     "members" => Any[members...], "base_classes" => Any[], _vb_kw(kw)...)

const _VB_STRUCTS = Dict{String,Any}(
    # The padding case: natural, and the gate lets a `noexcept` function pass
    # it to a ccall.
    "fd" => _vb_rec(16, _vb_m("a", "Cfloat", "float", "0x0", 4), _vb_m("b", "Cdouble", "double", "0x8", 8)),
    # No padding beside the float: a ccall would carry this one right, and
    # the variadic path refuses it all the same (it proves nothing).
    "id" => _vb_rec(16, _vb_m("a", "Cint", "int", "0x0", 4), _vb_m("b", "Cdouble", "double", "0x8", 8)),
    "fu" => _vb_rec(8, _vb_m("f", "Cfloat", "float", "0x0", 4), _vb_m("d", "Cdouble", "double", "0x0", 8);
                    kind = "union"),
    "Empty" => _vb_rec(1),
    "Handle" => _vb_rec(8, _vb_m("p", "Ptr{Cvoid}", "void*", "0x0", 8); kind = "class"),
    "HasVec" => _vb_rec(16, _vb_m("v", "NTuple{4, Cfloat}", "float[4]", "0x0", 16; vector_size = 16)),
    "Dup" => _vb_rec(4, _vb_m("x", "Cint", "int", "0x0", 4); conflict = true, conflict_sizes = Any[4, 8]),
    "__enum__Mode" => Dict{String,Any}("kind" => "enum", "byte_size" => "0x4", "julia_type" => "Cuint",
                                       "underlying_type" => "unsigned int",
                                       "enumerators" => Any[Dict{String,Any}("name" => "MODE_A", "value" => 0),
                                                            Dict{String,Any}("name" => "MODE_B", "value" => 1)]),
)
const _VB_RA = Dict{String,Any}(
    "fd" => Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "empty" => false),
    "id" => Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "empty" => false),
    "Empty" => Dict{String,Any}("byte_size" => "0x1", "pass" => "value", "empty" => true),
    "Handle" => Dict{String,Any}("byte_size" => "0x8", "pass" => "reference", "empty" => false),
)

_vb_p(n, jt, ct; kw...) = Dict{String,Any}("name" => n, "julia_type" => jt, "c_type" => ct, _vb_kw(kw)...)
const _VB_INT = _vb_p("n", "Cint", "int")
const _VB_VA = _vb_p("varargs...", "Any", "...")
_vb_ret(jt, ct) = Dict{String,Any}("julia_type" => jt, "c_type" => ct)
_vb_fn(name, params, ret; noexcept = false, vararg = true) =
    Dict{String,Any}("name" => name, "mangled" => "_Z" * name, "demangled" => name, "is_vararg" => vararg,
                     "is_noexcept" => noexcept, "nounwind" => noexcept,
                     "parameters" => Any[params..., (vararg ? Any[_VB_VA] : Any[])...], "return_type" => ret)

# One parameter before `int n, ...`, and what the verdict says of it:
# `nothing` for a crossing the variadic `@ccall` keeps.
const _VB_PARAMS = [
    (_vb_p("r", "fd", "fd"), "takes `fd` by value (a record)"),
    (_vb_p("r", "fd", "const fd"), "takes `const fd` by value (a record)"),
    (_vb_p("r", "fd", "struct fd"), "takes `struct fd` by value (a record)"),
    (_vb_p("r", "id", "id"), "takes `id` by value (a record)"),
    (_vb_p("u", "fu", "fu"), "takes `fu` by value (a union)"),
    (_vb_p("e", "Empty", "Empty"), "takes `Empty` by value (an empty class, which the calling convention drops or pads)"),
    (_vb_p("h", "Handle", "Handle"), "takes `Handle` by value (a class C++ passes through the address of a temporary)"),
    (_vb_p("w", "HasVec", "HasVec"), "takes `HasVec` by value (a record holding a SIMD vector)"),
    (_vb_p("v", "NTuple{4, Cfloat}", "float[4]"; vector_size = 16), "takes `float[4]` by value (a SIMD vector)"),
    (_vb_p("x", "Int128", "__int128"), "takes `__int128` by value (a 128-bit integer, which a `ccall` passes as two halves)"),
    (_vb_p("x", "UInt128", "unsigned __int128"),
     "takes `unsigned __int128` by value (a 128-bit integer, which a `ccall` passes as two halves)"),
    (_vb_p("s", "NTuple{24, UInt8}", "std::vector<int>"), "takes `std::vector<int>` by value (a standard-library container)"),
    (_vb_p("d", "Dup", "Dup"), "takes `Dup` by value (a name several types in this library share)"),
    (_vb_p("q", "Any", "Decl"), "takes `Decl` by value (a type this library's debug information does not lay out)"),
    # What the variadic path keeps.
    (_vb_p("k", "Cint", "int"), nothing),
    (_vb_p("k", "Cdouble", "double"), nothing),
    (_vb_p("k", "Cfloat", "float"), nothing),
    (_vb_p("k", "Bool", "bool"), nothing),
    (_vb_p("k", "Csize_t", "size_t"), nothing),
    (_vb_p("k", "Ptr{UInt8}", "const char*"), nothing),
    (_vb_p("k", "Ptr{fd}", "fd*"), nothing),
    (_vb_p("k", "Ptr{fd}", "const fd*"), nothing),
    (_vb_p("k", "Ref{fd}", "const fd&"), nothing),
    (_vb_p("k", "Ptr{Cvoid}", "std::vector<int>*"), nothing),
    (_vb_p("k", "Ref{Cvoid}", "const std::vector<int>&"), nothing),
    (_vb_p("k", "Ptr{Cvoid}", "pair<fd *, int>*"), nothing),
    (_vb_p("k", "Mode", "Mode"), nothing),
    (_vb_p("k", "Mode", "enum Mode"), nothing),
]
const _VB_RETURNS = [
    (_vb_ret("fd", "fd"), "returns `fd` (a record)"),
    (_vb_ret("fu", "fu"), "returns `fu` (a union)"),
    (_vb_ret("Empty", "Empty"), "returns `Empty` (an empty class, which the calling convention drops or pads)"),
    (_vb_ret("NTuple{2, UInt64}", "__int128"), nothing),   # julia_type Int128 only: below
    (_vb_ret("Int128", "__int128"), "returns `__int128` (a 128-bit integer, which a `ccall` passes as two halves)"),
    (_vb_ret("Cvoid", "void"), nothing),
    (_vb_ret("Cint", "int"), nothing),
    (_vb_ret("Cdouble", "double"), nothing),
    (_vb_ret("Ptr{fd}", "fd*"), nothing),
    (_vb_ret("Mode", "Mode"), nothing),
]

# ── GeneratorCpp, end to end over synthetic metadata (the host's convention) ──
function _vb_config()
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "vabyvalue"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "cpp"
    [wrap.varargs]
    va_rec = [["Cint"]]
    va_ret = [["Cint"]]
    va_union = [["Cint"]]
    va_vec = [["Cint"]]
    va_i128 = [["Cint"]]
    va_empty = [["Cint"]]
    va_plain = [["Cint"], ["Cdouble", "Cstring"]]
    va_addr = [["Cint"]]
    log = [["Cint"]]
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    return RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end

function _vb_row(mangled, demangled, params, ret)
    r = only(_VB_C.parse_function_signatures([Dict{String,Any}("mangled" => mangled, "demangled" => demangled)]))
    r["parameters"] = Any[params...]
    r["return_type"] = ret
    r["is_noexcept"] = false
    r["is_vararg"] = true
    return r
end

const _VB_ROWS = [
    ("va_rec", _vb_row("_Z6va_rec2fdiz", "va_rec(fd, int, ...)", [_vb_p("r", "fd", "fd"), _VB_INT], _vb_ret("Cdouble", "double"))),
    ("va_ret", _vb_row("_Z6va_retiz", "va_ret(int, ...)", [_VB_INT], _vb_ret("fd", "fd"))),
    ("va_union", _vb_row("_Z8va_union2fuiz", "va_union(fu, int, ...)", [_vb_p("u", "fu", "fu"), _VB_INT], _vb_ret("Cdouble", "double"))),
    ("va_vec", _vb_row("_Z6va_vecDv4_fiz", "va_vec(float __vector(4), int, ...)",
                       [_vb_p("v", "NTuple{4, Cfloat}", "float[4]"; vector_size = 16), _VB_INT], _vb_ret("Cdouble", "double"))),
    ("va_i128", _vb_row("_Z7va_i128niz", "va_i128(__int128, int, ...)", [_vb_p("x", "Int128", "__int128"), _VB_INT], _vb_ret("Cdouble", "double"))),
    ("va_empty", _vb_row("_Z8va_empty5Emptyiz", "va_empty(Empty, int, ...)", [_vb_p("e", "Empty", "Empty"), _VB_INT], _vb_ret("Cdouble", "double"))),
    ("va_plain", _vb_row("_Z8va_plainPKciz", "va_plain(char const*, int, ...)",
                         [_vb_p("fmt", "Ptr{UInt8}", "const char*"), _VB_INT], _vb_ret("Cint", "int"))),
    ("va_addr", _vb_row("_Z7va_addrPK2fdRS0_4Modeiz", "va_addr(fd const*, fd const&, Mode, int, ...)",
                        [_vb_p("p", "Ptr{fd}", "const fd*"), _vb_p("r", "Ref{fd}", "const fd&"),
                         _vb_p("m", "Mode", "Mode"), _VB_INT], _vb_ret("Cdouble", "double"))),
    ("Logger_log", _vb_row("_ZN6Logger3logEPKcz", "Logger::log(char const*, ...)",
                           [_vb_p("fmt", "Ptr{UInt8}", "const char*")], _vb_ret("Cvoid", "void"))),
    # A variadic member of a class template: the metadata spells its receiver
    # `Ptr{Box<double>}`, a `@ccall` type position (ROOT's
    # `TVectorT<double>::TVectorT(int, int, double, ...)` refused the whole
    # Matrix wrapper, 2026-12-10). Box<double> is emitted, Bag<int> is not.
    ("Box_put", _vb_row("_ZN3BoxIdE3putEiz", "Box<double>::put(int, ...)",
                        [_vb_p("this", "Ptr{Box<double>}", "Box<double> *"), _VB_INT], _vb_ret("Cvoid", "void"))),
    ("Bag_put", _vb_row("_ZN3BagIiE3putEiz", "Bag<int>::put(int, ...)",
                        [_vb_p("this", "Ptr{Bag<int>}", "Bag<int> *"), _VB_INT], _vb_ret("Cvoid", "void"))),
]

@testset "A C++ wrapper's variadic call takes a by-value verdict" begin

@testset "the verdict, per crossing, on every convention" begin
    refusals(f, abi) = _VB_W.vararg_crossing_refusals(f, _VB_STRUCTS; record_abi = _VB_RA, abi)
    checked = 0
    for abi in (:sysv, :win64, :aapcs64)
        for (p, want) in _VB_PARAMS
            got = refusals(_vb_fn("va", [p, _VB_INT], _vb_ret("Cdouble", "double")), abi)
            @test (abi, p["c_type"], got) == (abi, p["c_type"], want === nothing ? String[] : [want])
            checked += 1
        end
        for (r, want) in _VB_RETURNS
            r["c_type"] == "__int128" && r["julia_type"] != "Int128" && continue
            got = refusals(_vb_fn("va", [_vb_p("fmt", "Ptr{UInt8}", "const char*")], r), abi)
            @test (abi, r["c_type"], got) == (abi, r["c_type"], want === nothing ? String[] : [want])
            checked += 1
        end
        # Every crossing is named, parameters first, the return last; the
        # varargs placeholder is none.
        f = _vb_fn("va", [_vb_p("r", "fd", "fd"), _VB_INT, _vb_p("u", "fu", "fu")], _vb_ret("fd", "fd"))
        @test refusals(f, abi) == ["takes `fd` by value (a record)", "takes `fu` by value (a union)",
                                   "returns `fd` (a record)"]
    end
    @test checked == 3 * (length(_VB_PARAMS) + length(_VB_RETURNS) - 1)
    # The host's answer is the default.
    f = _vb_fn("va", [_vb_p("r", "fd", "fd"), _VB_INT], _vb_ret("Cdouble", "double"))
    @test _VB_W.vararg_crossing_refusals(f, _VB_STRUCTS; record_abi = _VB_RA) ==
          ["takes `fd` by value (a record)"]
end

@testset "the gate asks the same reasons" begin
    # `is_ccall_safe` sends a `noexcept` function to its thunk for every
    # crossing `_plain_call_refusal` names, and the variadic verdict names
    # each of them too; a natural record (`fd`, `id`) still reaches the gate's
    # ccall, which the variadic path does not trust.
    gate(p) = _VB_W.is_ccall_safe(_vb_fn("f", [p, _VB_INT], _vb_ret("Cdouble", "double"); noexcept = true, vararg = false),
                                  _VB_STRUCTS; record_abi = _VB_RA)
    plain(p) = _VB_W._plain_call_refusal(p, _VB_STRUCTS, _VB_RA)
    want_gate = Dict("fd" => true, "const fd" => true, "struct fd" => true, "id" => true,
                     "fu" => false, "Empty" => false, "Handle" => false, "HasVec" => false, "float[4]" => false,
                     "__int128" => false, "unsigned __int128" => false, "std::vector<int>" => false,
                     "Dup" => false, "Decl" => false)
    checked = 0
    for (p, want) in _VB_PARAMS
        ct = p["c_type"]
        if want === nothing
            @test (ct, gate(p), plain(p)) == (ct, true, nothing)
        else
            @test (ct, gate(p)) == (ct, want_gate[ct])
            # Whatever the gate's shared reasons name, the variadic verdict names.
            plain(p) === nothing || @test (ct, occursin(plain(p), want)) == (ct, true)
        end
        checked += 1
    end
    @test checked == length(_VB_PARAMS)
    @test count(((p, w),) -> w !== nothing && plain(p) !== nothing, _VB_PARAMS) == 7
    # A throwing function goes to the thunk whatever it crosses.
    @test !_VB_W.is_ccall_safe(_vb_fn("f", [_VB_INT], _vb_ret("Cint", "int"); vararg = false), _VB_STRUCTS;
                               record_abi = _VB_RA)
end

@testset "GeneratorCpp: traps for what crosses by value, the rest as before" begin
    structs = deepcopy(_VB_STRUCTS)
    structs["Logger"] = _vb_rec(8, _vb_m("level", "Cint", "int", "0x0", 4), _vb_m("pad", "Cint", "int", "0x4", 4))
    structs["Box<double>"] = _vb_rec(8, _vb_m("v", "Cdouble", "double", "0x0", 8))
    md = Dict{String,Any}("functions" => Any[deepcopy(r) for (_, r) in _VB_ROWS], "struct_definitions" => structs,
                          "record_abi" => deepcopy(_VB_RA), "globals" => Dict{String,Any}(),
                          "timestamp" => "2026-11-29T00:00:00")
    cfg = _vb_config()
    out = _VB_W.generate_introspective_module_cpp(cfg, _VB_LIB, md, "VaByValue", _VB_W.create_type_registry(cfg), true)
    code = out isa Tuple ? String(first(out)) : String(out)
    body(f) = (m = match(Regex("\\nfunction $f\\(.*?\\n(.*?)\\nend\\n", "s"), code);
               m === nothing ? "" : String(m.captures[1]))
    sig(f) = (m = match(Regex("\\nfunction ($f\\(.*?)\\n", "s"), code); m === nothing ? "" : String(m.captures[1]))

    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)

    # `fd`'s reason is the padding one on SysV (`_plain_call_refusal`), "a
    # record" elsewhere: the prefix holds on every host.
    trapped = Dict("va_rec" => "takes `fd` by value (a record", "va_ret" => "returns `fd` (a record",
                   "va_union" => "takes `fu` by value (a union)", "va_vec" => "takes `float[4]` by value (a SIMD vector)",
                   "va_i128" => "takes `__int128` by value (a 128-bit integer",
                   "va_empty" => "takes `Empty` by value (an empty class")
    checked = 0
    for (f, why) in sort!(collect(trapped)), name in (f, f * "_Cint")
        b = body(name)
        @test (name, occursin("Base.error(\"ABI Safety Trap: cannot call '$name'. It is variadic and $why", b)) ==
              (name, true)
        @test (name, occursin("@ccall", b)) == (name, false)
        @test (name, sig(name)) == (name, "$name(args...)")
        checked += 1
    end
    @test checked == 2 * length(trapped)

    # Scalars, enums and addresses: the `@ccall`, exactly as the path wrote it
    # before the verdict (the text a wrap at 6c9c191 gives for these rows).
    @test sig("va_plain") == "va_plain(fmt::Any, n::Integer)::Cint"
    @test body("va_plain") == "    fmt_c = RepliBuild.JITManager.cstring_arg(fmt)\n    n_c = Cint(n)\n" *
                              "    return @ccall LIBRARY_PATH.var\"_Z8va_plainPKciz\"(fmt_c::Ptr{UInt8}, n_c::Cint;)::Cint"
    @test occursin("return @ccall LIBRARY_PATH.var\"_Z8va_plainPKciz\"(fmt_c::Ptr{UInt8}, n_c::Cint; va_1::Cdouble, va_2::Cstring)::Cint",
                   body("va_plain_Cdouble_Cstring"))
    @test sig("va_addr_Cint") == "va_addr_Cint(p::Any, r::Ref{fd}, m::Mode, n::Integer, va_1::Integer)::Cdouble"
    @test occursin("return @ccall LIBRARY_PATH.var\"_Z7va_addrPK2fdRS0_4Modeiz\"(p::Ptr{fd}, r::Ref{fd}, m::Mode, n_c::Cint; va_1::Cint)::Cdouble",
                   body("va_addr_Cint"))
    @test occursin("return @ccall LIBRARY_PATH.var\"_ZN6Logger3logEPKcz\"(this::Ptr{Logger}, fmt_c::Ptr{UInt8}; va_1::Cint)::Cvoid",
                   body("Logger_log_Cint"))
    # A class template's receiver is spelled as the plain path spells it: the
    # emitted struct's name, or the empty struct the module declares for a
    # class it does not lay out. Never the C++ spelling, which does not parse.
    calls = [String(m.match) for m in eachmatch(r"@ccall LIBRARY_PATH\.var\"_ZN3B[oa][xg]I[di]E3putEiz\"\([^)]*\)", code)]
    @test length(calls) == 2
    @test any(c -> occursin("_ZN3BoxIdE3putEiz\"(this::Ptr{Box_double}, n_c::Cint;)", c), calls)
    @test any(c -> occursin("_ZN3BagIiE3putEiz\"(this::Ptr{Bag_int}, n_c::Cint;)", c), calls)
    @test occursin("\nstruct Bag_int <: RepliBuild.NoLayout.Record;", code)
end

end
