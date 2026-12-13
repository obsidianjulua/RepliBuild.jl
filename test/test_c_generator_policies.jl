# =============================================================================
# C-generator policy regressions (library-free, CI-safe)
#
# Pins the v3.0.0 audit fixes at the emission level — synthetic DWARF
# metadata drives generate_introspective_module_c directly, so no toolchain
# or library build is needed. The generated module is also loaded against
# libjulia (any real loadable library satisfies load-time isfile/dlopen) for
# pieces that don't need the fixture's symbols:
#
# 1. [wrap.cstring_owned] TOML parse (+ malformed-value rejection)
# 2. Macro shims carry __attribute__((used, visibility("default"))) — a
#    -fvisibility=hidden project must not silently drop [wrap.macros]
# 3. Cstring return policy: Union{String,Nothing}, NULL → nothing, owned
#    buffers freed via the declared symbol, raw _ptr variant exported —
#    on the base wrapper AND the vararg @ccall path
# 4. ABI traps for ≤16B blobs by value on SysV: misaligned (packed)
#    all-integer params, and float-bearing params and returns (SSE class);
#    aligned all-integer blobs stay callable, and Win64 needs neither trap
# 5. Bitfield multi-byte accessors assemble the exact byte span (no
#    power-of-2 container overhanging the struct tail, no pointer stores)
# 6. Unresolved-type globals emit only a Ptr{Cvoid} _ptr accessor
# 7. Callback docs never fall back to an arbitrary typedef signature
# 8. The dead packed-struct branch stays dead (packed structs are blobs)
# =============================================================================

using Test
using RepliBuild
using Libdl

const _CM = RepliBuild.ConfigurationManager

"""Text of one top-level generated function, so an assertion about its body
cannot be satisfied — or defeated — by unrelated code elsewhere in the module."""
function _fn_body(code::AbstractString, header::AbstractString)
    i = findfirst(header, code)
    i === nothing && return ""
    rest = SubString(code, first(i))
    j = findfirst(r"\nend\b", rest)
    return j === nothing ? String(rest) : String(rest[1:last(j)])
end

function _policy_config(dir::String)
    toml = joinpath(dir, "replibuild.toml")
    write(toml, """
    [project]
    name = "policysynth"
    # escape_string: TOML basic strings take escapes, so a Windows path
    # (`C:\\Users\\...`) must not be interpolated raw — `\\U` fails to parse.
    root = "$(escape_string(dir))"

    [link]
    enable_lto = false

    [wrap]
    language = "c"
    shim_headers = ["synth.h"]

    [wrap.varargs]
    fmt_msg = [["Cint"]]

    [wrap.cstring_owned]
    make_msg = "shim_free"
    fmt_msg = "shim_free"

    [wrap.macros.SYNTH_OK]
    ret = "int"

    [wrap.macros.synth_init]
    ret = "int"
    args = ["void*", "int"]

    [types]
    strictness = "warn"
    allow_unknown_structs = true
    allow_function_pointers = true

    [cache]
    enabled = false
    """)
    return _CM.load_config(toml)
end

function _policy_metadata()
    structs = Dict{String,Any}(
        # Packed: val at offset 1 is misaligned → layout proof fails → blob;
        # all-integer, ≤16B → real SysV class is MEMORY, blob claims INTEGER
        "PackedInt" => Dict{String,Any}(
            "kind" => "struct", "byte_size" => "0x6",
            "members" => Any[
                Dict{String,Any}("name" => "tag", "julia_type" => "Cchar", "c_type" => "char", "offset" => "0x0", "size" => 1),
                Dict{String,Any}("name" => "val", "julia_type" => "Cint", "c_type" => "int", "offset" => "0x1", "size" => 4),
            ]),
        # Bitfields make it a blob. Its one eightbyte holds the float AND the
        # bitfield, and INTEGER wins that merge, so on SysV C passes it in RAX,
        # as the blob claims: a plain call (a float alone used to trap it). Win64
        # passes and returns any 8-byte record as an i64, blob included.
        "FloatBits" => Dict{String,Any}(
            "kind" => "struct", "byte_size" => "0x8",
            "members" => Any[
                Dict{String,Any}("name" => "f", "julia_type" => "Cfloat", "c_type" => "float", "offset" => "0x0", "size" => 4),
                Dict{String,Any}("name" => "flags", "julia_type" => "Cuint", "c_type" => "unsigned int", "bit_size" => 3, "data_bit_offset" => 32),
            ]),
        # Blob for a different reason (unresolvable member type) but aligned:
        # INTEGER class on both views → must stay callable
        "AlignedBlob" => Dict{String,Any}(
            "kind" => "struct", "byte_size" => "0x8",
            "members" => Any[
                Dict{String,Any}("name" => "m0", "julia_type" => "Any", "c_type" => "MysteryT", "offset" => "0x0", "size" => 4),
            ]),
        # 17-bit field starting at bit 45: spans bytes 5..7 of an 8-byte
        # struct — the old UInt32 container at byte 5 read/wrote byte 8 (OOB)
        "BitTail" => Dict{String,Any}(
            "kind" => "struct", "byte_size" => "0x8",
            "members" => Any[
                Dict{String,Any}("name" => "hdr", "julia_type" => "Cuint", "c_type" => "unsigned int", "offset" => "0x0", "size" => 4),
                Dict{String,Any}("name" => "x", "julia_type" => "Cuint", "c_type" => "unsigned int", "bit_size" => 17, "data_bit_offset" => 45),
            ]),
        # A bitmask: four single bits plus a combined member, exactly utf8proc's
        # shape. Must NOT become an `@enum`, which would reject SYNTH_A|SYNTH_B.
        "__enum__SynthFlags" => Dict{String,Any}(
            "kind" => "enum", "underlying_type" => "unsigned int", "julia_type" => "Cuint",
            "enumerators" => Any[
                Dict{String,Any}("name" => "SYNTH_A", "value" => 1),
                Dict{String,Any}("name" => "SYNTH_B", "value" => 2),
                Dict{String,Any}("name" => "SYNTH_C", "value" => 4),
                Dict{String,Any}("name" => "SYNTH_D", "value" => 8),
                Dict{String,Any}("name" => "SYNTH_CD", "value" => 12),
            ]),
        # An ordinary enumeration whose values are 0,1,2 — powers of two by
        # coincidence. The single most common enum shape there is, and the one a
        # careless bitflag rule turns into an untyped integer.
        "__enum__SynthMode" => Dict{String,Any}(
            "kind" => "enum", "underlying_type" => "int", "julia_type" => "Int32",
            "enumerators" => Any[
                Dict{String,Any}("name" => "SYNTH_OFF", "value" => 0),
                Dict{String,Any}("name" => "SYNTH_ON", "value" => 1),
                Dict{String,Any}("name" => "SYNTH_AUTO", "value" => 2),
            ]),
    )

    functions = Any[
        Dict{String,Any}("name" => "get_msg", "mangled" => "get_msg", "demangled" => "get_msg",
            "parameters" => Any[],
            "return_type" => Dict{String,Any}("julia_type" => "Cstring", "c_type" => "char*")),
        Dict{String,Any}("name" => "make_msg", "mangled" => "make_msg", "demangled" => "make_msg",
            "parameters" => Any[Dict{String,Any}("name" => "n", "julia_type" => "Cint", "c_type" => "int")],
            "return_type" => Dict{String,Any}("julia_type" => "Cstring", "c_type" => "char*")),
        Dict{String,Any}("name" => "fmt_msg", "mangled" => "fmt_msg", "demangled" => "fmt_msg",
            "is_vararg" => true,
            "parameters" => Any[
                Dict{String,Any}("name" => "fmt", "julia_type" => "Cstring", "c_type" => "const char*"),
                Dict{String,Any}("name" => "varargs...", "julia_type" => ""),
            ],
            "return_type" => Dict{String,Any}("julia_type" => "Cstring", "c_type" => "char*")),
        Dict{String,Any}("name" => "use_packed", "mangled" => "use_packed", "demangled" => "use_packed",
            "parameters" => Any[Dict{String,Any}("name" => "p", "julia_type" => "Any", "c_type" => "PackedInt")],
            "return_type" => Dict{String,Any}("julia_type" => "Cvoid", "c_type" => "void")),
        Dict{String,Any}("name" => "use_aligned", "mangled" => "use_aligned", "demangled" => "use_aligned",
            "parameters" => Any[Dict{String,Any}("name" => "p", "julia_type" => "Any", "c_type" => "AlignedBlob")],
            "return_type" => Dict{String,Any}("julia_type" => "Cvoid", "c_type" => "void")),
        Dict{String,Any}("name" => "use_floatbits", "mangled" => "use_floatbits", "demangled" => "use_floatbits",
            "parameters" => Any[Dict{String,Any}("name" => "p", "julia_type" => "Any", "c_type" => "FloatBits")],
            "return_type" => Dict{String,Any}("julia_type" => "Cvoid", "c_type" => "void")),
        Dict{String,Any}("name" => "make_floatbits", "mangled" => "make_floatbits", "demangled" => "make_floatbits",
            "parameters" => Any[],
            "return_type" => Dict{String,Any}("julia_type" => "Any", "c_type" => "FloatBits")),
        Dict{String,Any}("name" => "on_event", "mangled" => "on_event", "demangled" => "on_event",
            "parameters" => Any[Dict{String,Any}("name" => "cb", "julia_type" => "Ptr{Cvoid}", "c_type" => "void (*)(int)")],
            "return_type" => Dict{String,Any}("julia_type" => "Cvoid", "c_type" => "void")),
    ]

    return Dict{String,Any}(
        "functions" => functions,
        "struct_definitions" => structs,
        "globals" => Dict{String,Any}(
            "g_count" => Dict{String,Any}("julia_type" => "Cint"),
            "g_mystery" => Dict{String,Any}("julia_type" => "Any"),
        ),
        # No name relates to "cb"/"on_event": the old code still documented
        # this typedef's signature via the first-entry fallback
        "function_pointer_typedefs" => Dict{String,Any}(
            "WhollyUnrelated" => Dict{String,Any}("return_type" => "int", "parameters" => Any["double"]),
        ),
    )
end

@testset "C generator policies (v3.0.0)" begin
    dir = mktempdir()
    cfg = _policy_config(dir)

    @testset "[wrap.cstring_owned] parse" begin
        @test cfg.wrap.cstring_owned == Dict("make_msg" => "shim_free", "fmt_msg" => "shim_free")

        # Non-string value → warn + ignore, never a crash or silent misparse
        baddir = mktempdir()
        badtoml = joinpath(baddir, "replibuild.toml")
        write(badtoml, """
        [project]
        name = "badowned"
        root = "$(escape_string(baddir))"

        [wrap]
        language = "c"

        [wrap.cstring_owned]
        f = 3
        """)
        badcfg = @test_logs (:warn, r"cstring_owned") _CM.load_config(badtoml)
        @test isempty(badcfg.wrap.cstring_owned)
    end

    @testset "macro shims: exported on both object formats" begin
        files = RepliBuild.Compiler.generate_macro_shims(cfg, String[])
        @test length(files) == 1
        shim_txt = read(files[1], String)
        # One shim, two mechanisms, because the formats disagree about what
        # export MEANS. ELF exports by default and wants visibility("default")
        # only to survive -fvisibility=hidden (box2d3); PE exports nothing
        # unless asked and treats visibility() as inert, so a merely-defined
        # shim never reaches _pe_exported_names — the list the wrapper reads on
        # Windows — and the constant silently disappears from the module.
        @test occursin("#if defined(_WIN32)", shim_txt)
        @test occursin("#  define RB_SHIM_EXPORT __attribute__((used)) __declspec(dllexport)", shim_txt)
        @test occursin("#  define RB_SHIM_EXPORT __attribute__((used, visibility(\"default\")))", shim_txt)
        @test occursin("RB_SHIM_EXPORT int replibuild_shim_SYNTH_OK()", shim_txt)
        @test occursin("RB_SHIM_EXPORT int replibuild_shim_synth_init(void* arg0, int arg1)", shim_txt)
        # EVERY shim carries it, not just the two named above: one shim missing
        # the marker is one constant missing from the wrapper, with no error.
        @test count("RB_SHIM_EXPORT", shim_txt) == 2 + length(cfg.wrap.macros)
        # Value macro emits the bare name; function-like macro forwards args
        @test occursin("return SYNTH_OK;", shim_txt)
        @test occursin("return synth_init(arg0, arg1);", shim_txt)
        @test occursin("#include \"synth.h\"", shim_txt)
    end

    # Any real loadable library satisfies the generated module's load-time
    # check; functions whose symbols don't exist are simply never called.
    # libjulia is loaded in every Julia process on every OS — portable anchor.
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    registry = RepliBuild.Wrapper.create_type_registry(cfg)
    # Generated for SysV on every host, so the blob traps below exist wherever
    # this runs and `use_packed` really stops before its ccall. Win64 needs
    # neither trap; the same metadata generated for it is checked alongside.
    code = RepliBuild.Wrapper.generate_introspective_module_c(
        cfg, libref, _policy_metadata(), "PolicySynth", registry, true; abi = :sysv)
    code_w64 = RepliBuild.Wrapper.generate_introspective_module_c(
        cfg, libref, _policy_metadata(), "PolicySynthW64",
        RepliBuild.Wrapper.create_type_registry(cfg), true; abi = :win64)

    @testset "Cstring policy emission" begin
        # Base wrapper: Union return + NULL → nothing
        @test occursin("function get_msg()::Union{String,Nothing}", code)
        @test occursin("ptr == C_NULL && return nothing", code)
        # Borrowed return (not in cstring_owned): no free call in its body
        get_msg_block = match(r"function get_msg\(\)::Union\{String,Nothing\}.*?\nend"s, code)
        @test get_msg_block !== nothing
        @test !occursin("shim_free", get_msg_block.match)
        # Owned return: freed through the declared symbol after the copy
        @test occursin("ccall((:shim_free, LIBRARY_PATH), Cvoid, (Cstring,), ptr)", code)
        # Raw variants exist and are exported
        @test occursin("function get_msg_ptr()::Cstring", code)
        # A C integer parameter takes an enum as well (`_C_INTEGER_PARAM`).
        @test RepliBuild.Wrapper._C_INTEGER_PARAM == "Union{Integer, Base.Enum}"
        @test occursin("function make_msg_ptr(n::Union{Integer, Base.Enum})::Cstring", code)
        @test occursin(r"export [^\n]*get_msg_ptr", code)
        # Docstring shows what the wrapper returns, not the C-level type
        @test occursin("-> Union{String,Nothing}", code)

        # Vararg path: same policy on base + typed overload, @ccall form kept
        @test occursin("function fmt_msg(fmt::Cstring)::Union{String,Nothing}", code)
        @test occursin("ptr = @ccall LIBRARY_PATH.var\"fmt_msg\"(fmt::Cstring;)::Cstring", code)
        # Signature takes the WIDENED type (`Integer`), the @ccall keeps the
        # DECLARED one (`Cint`) — a `va_1::Cint` signature would reject the
        # Int64 literal every caller writes. See `_vararg_sig_type`.
        @test occursin("function fmt_msg_Cint(fmt::Cstring, va_1::Integer)::Union{String,Nothing}", code)
        @test occursin("ptr = @ccall LIBRARY_PATH.var\"fmt_msg\"(fmt::Cstring; va_1::Cint)::Cstring", code)
    end

    @testset "blob by-value traps: SysV only" begin
        # SysV: packed (misaligned) all-int ≤16B by value → loud trap
        @test occursin("ABI Safety Trap: cannot call 'use_packed'", code)
        @test occursin("takes `PackedInt` by value", code)
        # SysV: a float-bearing ≤16B blob whose eightbytes are INTEGER by its
        # facts (the float shares its eightbyte with the bitfield) → a plain
        # call, as a param and a return; the blob claims INTEGER, as C passes it.
        @test occursin("ccall((:use_floatbits, LIBRARY_PATH)", code)
        @test !occursin("ABI Safety Trap: cannot call 'use_floatbits'", code)
        @test occursin("ccall((:make_floatbits, LIBRARY_PATH)", code)
        @test !occursin("ABI Safety Trap: cannot call 'make_floatbits'", code)
        # Aligned blob (INTEGER class both views) → normal ccall survives
        @test occursin("ccall((:use_aligned, LIBRARY_PATH)", code)
        @test !occursin("ABI Safety Trap: cannot call 'use_aligned'", code)

        # Win64 passes and returns a record by size alone (6 bytes: by reference
        # to a copy; 8 bytes: an i64), and the blob has the record's size, so
        # both views agree whatever the members are, and either trap would only
        # cost a callable function.
        checked = 0
        for f in ("use_packed", "use_floatbits", "make_floatbits", "use_aligned")
            b = _fn_body(code_w64, "function $f(")
            @test (f, occursin("ccall((:$f, LIBRARY_PATH)", b)) == (f, true)
            @test (f, occursin("ABI Safety Trap", b)) == (f, false)
            checked += 1
        end
        @test checked == 4
    end

    @testset "bitfield byte-span accessors" begin
        # Exact span: bytes 5..7 (1-based 6..8), 3 bytes, no pointer container
        @test occursin("function get_x(s::BitTail)::UInt32", code)
        @test occursin("data[6 + i]", code)
        @test occursin("for i in 0:2", code)
        # The old bitfield setter wrote through a pointer container and could run
        # past the struct; the current one rebuilds a bounded byte array. Scoped
        # to `set_x` itself — a module-wide scan was only ever equivalent because
        # nothing else emitted a store, and blob-struct `setproperty` now does
        # (bounded, at exact DWARF offsets).
        @test !occursin("unsafe_store!", _fn_body(code, "function set_x(s::BitTail"))
        @test occursin("BitTail(NTuple{8, UInt8}(data))", _fn_body(code, "function set_x(s::BitTail"))
    end

    @testset "globals + callback docs + dead branch" begin
        # Resolved global: value getter + typed pointer
        @test occursin("function g_count()::Cint", code)
        @test occursin("function g_count_ptr()::Ptr{Cint}", code)
        # Unresolved global: pointer-only, Ptr{Cvoid}, no value getter
        @test occursin("function g_mystery_ptr()::Ptr{Cvoid}", code)
        @test !occursin("function g_mystery()", code)
        # Callback with no matching typedef: honest "unknown", never the
        # arbitrary first-typedef signature
        @test occursin("signature unknown", code)
        @test !occursin("WhollyUnrelated", code)
        # Packed structs are blobs; the old dedicated packed branch is gone
        @test occursin("byte blob for ABI safety", code)
        @test !occursin("C packed struct:", code)
    end

    @testset "bitflag enums emit as integer aliases" begin
        # A mask is emitted as an alias + constants, so `|` is Julia's own and
        # any value the C API accepts can be constructed. An `@enum` here would
        # reject SYNTH_A|SYNTH_B, which is the documented way to call the API.
        @test occursin("const SynthFlags = Cuint", code)
        @test occursin("const SYNTH_A = SynthFlags(1)", code)
        @test occursin("const SYNTH_CD = SynthFlags(12)", code)
        @test !occursin("@enum SynthFlags", code)

        # …and an ordinary enumeration is untouched. {0,1,2} is powers of two by
        # coincidence; losing its type would be a silent downgrade.
        @test occursin("primitive type SynthMode <: RepliBuild.OpenEnums.OpenEnum{Int32} 32 end", code)
        @test !occursin("const SynthMode = ", code)

        # The rule itself, at its boundaries. Bit DENSITY is what separates a
        # mask from an enumeration that happens to land on powers of two —
        # {0,1,2,65536} is libstdc++'s _Ios_Seekdir and passes every other test.
        _bf = RepliBuild.Wrapper._is_bitflag_enum
        @test _bf([1, 2, 4])
        @test _bf([0, 1, 2, 4])
        @test _bf([1, 2, 4, 7])                  # all-bits-set member
        @test _bf([1048576, 2097152, 4194304])   # high bits are fine; gaps are not
        @test !_bf([0, 1, 2])                    # <3 single bits, and contiguous
        @test !_bf([0, 1, 2, 3])                 # contiguous run
        @test !_bf([1, 2, 4, 100])               # bit 6 declared by nothing
        @test !_bf([0, 1, 2, 65536])             # sparse: _Ios_Seekdir
        @test !_bf([-1, 1, 2, 4])                # negative enumerator
        # Values a 64-bit unsigned enum can hold and Int64 cannot (2026-11-16,
        # Jolt's `EIterationStatus : uint64`): the test answers, it never
        # throws. `Int64(v)` on the first of these ended the whole wrap.
        @test !_bf(Signed[big(0xffff000000000000), 48, 0x0000ffff00000000, 32, 0x00000000ffffffff])
        @test _bf(Signed[big(1) << 60, big(1) << 61, big(1) << 62, big(1) << 63])   # a mask through bit 63
        @test _bf(Signed[1, 2, 4, big(typemax(UInt64))]) == false                   # all-ones is not in declared bits
        @test !_bf(Signed[big(1) << 200, 1, 2, 4])                                  # beyond any C type: no, not an error
        @test !_bf([1, 2])                       # too few
        # A run with one reserved value past a gap (abseil's `StatusCode`,
        # 0..16 and 20) is no run and passes every bit test; it names twelve
        # values that are several bits against five single bits.
        @test !_bf(vcat(0:16, 20))
        @test !_bf(vcat(1:10, 64))
        # Masks that name some unions of their bits are still masks (imgui's
        # ImGuiFocusedFlags_ {0,1,2,3,4,8}; its ImGuiTableFlags_ names seven
        # unions of 28 flags).
        @test _bf([0, 1, 2, 3, 4, 8])
        @test _bf([1, 2, 4, 8, 3, 12])           # as many unions as flags
        @test !_bf([1, 2, 4, 8, 3, 5, 6, 9, 10]) # more unions than flags

        # The C++ generator must reach the SAME decision. It has its own copy of
        # the emission site, and two generators diverging on one rule is the
        # failure this codebase keeps re-learning — so both are pinned here
        # rather than in separate files that can drift apart unnoticed.
        cppdir = mktempdir()
        write(joinpath(cppdir, "replibuild.toml"), """
        [project]
        name = "cppenumsynth"
        root = "$(escape_string(cppdir))"
        [wrap]
        language = "cpp"
        [types]
        strictness = "warn"
        allow_unknown_structs = true
        [cache]
        enabled = false
        """)
        cppcfg = _CM.load_config(joinpath(cppdir, "replibuild.toml"))
        cppmeta = Dict{String,Any}(
            "functions" => Any[],
            "globals" => Dict{String,Any}(),
            "struct_definitions" => Dict{String,Any}(
                "__enum__CppFlags" => Dict{String,Any}(
                    "kind" => "enum", "underlying_type" => "unsigned int", "julia_type" => "Cuint",
                    "enumerators" => Any[
                        Dict{String,Any}("name" => "CF_A", "value" => 1),
                        Dict{String,Any}("name" => "CF_B", "value" => 2),
                        Dict{String,Any}("name" => "CF_C", "value" => 4),
                        Dict{String,Any}("name" => "CF_D", "value" => 8),
                        Dict{String,Any}("name" => "CF_CD", "value" => 12),
                    ]),
                "__enum__CppMode" => Dict{String,Any}(
                    "kind" => "enum", "underlying_type" => "int", "julia_type" => "Int32",
                    "enumerators" => Any[
                        Dict{String,Any}("name" => "CM_OFF", "value" => 0),
                        Dict{String,Any}("name" => "CM_ON", "value" => 1),
                        Dict{String,Any}("name" => "CM_AUTO", "value" => 2),
                    ]),
            ))
        cppres = RepliBuild.Wrapper.generate_introspective_module_cpp(
            cppcfg, libref, cppmeta, "CppEnumSynth",
            RepliBuild.Wrapper.create_type_registry(cppcfg), true)
        cppcode = cppres isa Tuple ? cppres[1] : cppres
        @test occursin("const CppFlags = Cuint", cppcode)
        @test occursin("const CF_CD = CppFlags(12)", cppcode)
        @test !occursin("@enum CppFlags", cppcode)
        @test occursin("primitive type CppMode <: RepliBuild.OpenEnums.OpenEnum{Int32} 32 end", cppcode)
        # The alias and its members must still reach `export` — they are `const`
        # bindings now, not `@enum` members, and a different collector sees them.
        @test occursin(r"export[^\n]*\bCppFlags\b", cppcode)
        @test occursin(r"export[^\n]*\bCF_CD\b", cppcode)
    end

    @testset "generated module loads and behaves" begin
        genfile = joinpath(dir, "PolicySynth.jl")
        write(genfile, code)
        M = include(genfile)
        @test M isa Module

        # Bitfield round-trip on the tail-spanning field — the old container
        # accessor read/wrote past the 8-byte struct here
        s = M.BitTail()
        s2 = M.set_x(s, 0x1ffff)
        @test M.get_x(s2) === UInt32(0x1ffff)
        @test M.get_hdr(s2) === UInt32(0)          # neighbors untouched
        s3 = M.set_x(s2, 0)
        @test M.get_x(s3) === UInt32(0)
        @test s3._data == s._data                  # full round-trip, no residue
        # Negative values wrap (old code threw InexactError)
        @test M.get_x(M.set_x(s, -1)) === UInt32(0x1ffff)

        # Blob getproperty path still works (PackedInt stays a blob)
        p = M.PackedInt()
        @test p.val === Int32(0)

        # The trap fires before any ccall
        @test_throws ErrorException M.use_packed(p)
        trap_msg(f, args...) = try f(args...); "" catch e; sprint(showerror, e) end
        @test occursin("ABI Safety Trap", trap_msg(M.use_packed, p))
        # FloatBits is INTEGER by its facts, so its crossings reach the ccall:
        # the symbol is not in libjulia, so the lookup fails instead of a trap.
        for (f, args) in ((M.use_floatbits, (M.FloatBits(),)), (M.make_floatbits, ()))
            msg = trap_msg(() -> f(args...))
            @test (nameof(f), occursin("could not load symbol", msg)) == (nameof(f), true)
            @test (nameof(f), occursin("ABI Safety Trap", msg)) == (nameof(f), false)
        end

        # Raw _ptr variants are real callables
        @test isempty(methods(M.get_msg_ptr)) == false

        # The Win64 wrapper loads, and its blob crossings reach the ccall: the
        # symbol is not in libjulia, so the lookup fails instead of a trap.
        genfile64 = joinpath(dir, "PolicySynthW64.jl")
        write(genfile64, code_w64)
        M64 = include(genfile64)
        @test M64 isa Module
        for (f, args) in ((M64.use_packed, (M64.PackedInt(),)),
                          (M64.use_floatbits, (M64.FloatBits(),)),
                          (M64.make_floatbits, ()))
            msg = trap_msg(() -> f(args...))
            @test (nameof(f), occursin("could not load symbol", msg)) == (nameof(f), true)
            @test (nameof(f), occursin("ABI Safety Trap", msg)) == (nameof(f), false)
        end
    end
end
