# A record C aligns to 16 bytes or more is never handed to the library
# misplaced (2026-12-10).
#
# No storage Julia makes is aligned past 16 bytes: a `Ref`, an array, a struct
# holding the record. xxHash's `XXH3_state_s` is aligned to 64 (its members
# are `XXH_ALIGN_MEMBER(64, …)`), the library stores to it with aligned vector
# instructions, and in the Hub's xxhash a user struct `Holder(tag, s)` put the
# state 8 bytes past a multiple of 16: `XXH3_64bits_reset_withSeed` on it was a
# segmentation fault. `Ref(XXH3_state_s())` worked because it happened to land
# on 16.
#
# The wrapper now declares such a record to `RepliBuild.AlignedRecords`
# (`@over_aligned`, one line per record after the structs): `Ref(x)` is
# storage at the record's alignment, and every address of one a call is given
# is checked, so one that is not aligned is an `ArgumentError` before the
# library runs. Both generators, one derivation (`_record_storage_align`).
#
# At exactly 16 Julia's own storage is placed right (a `Ref`, an array, a
# stack slot), and a field of a struct is not where the record's Julia struct
# is aligned less (two `double`s: 8; a byte blob: 1): Jolt's `Vec3`, box2d3's
# `b2Vec2W`. Such a record is declared too, with the checks and Base's `Ref`;
# one Julia aligns to 16 itself (an `Int128` inside) is not.
#
# Toolchain-free: both generators run on metadata written here, the modules
# are loaded in this process, and the function the wrappers bind is libc's
# `memset` (declared here as taking the record), so the call that is refused
# or let through is the wrapper's own `ccall`. The live twin, on a compiled
# library, is test_over_aligned_records_live.jl.

using Test
using Libdl
using InteractiveUtils: code_llvm
using RepliBuild

const OAR_W = RepliBuild.Wrapper
const OAR_CM = RepliBuild.ConfigurationManager
const OAR_AR = RepliBuild.AlignedRecords
const OAR_JM = RepliBuild.JITManager

oar_g(m, s) = Base.invokelatest(getfield, m, s)
oar_call(f, args...) = Base.invokelatest(f, args...)

oar_member(name, jt, ct, off, size; align = nothing) = (d = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct, "offset" => off, "size" => size);
    align === nothing || (d["alignment"] = align); d)

# struct S  { XXH_ALIGN_MEMBER(64, uint64_t acc[8]); size_t n; };    128 bytes, 64-aligned
# struct O  { int tag; S s; };                                       192 bytes, 64 through S
# struct V  { alignas(16) double d[2]; };                            16, a Julia struct aligned 8
# struct OV { char c; V v; };                                        32, 16 through V
# struct L  { long double x; };                                      16, by the scalar
# struct I  { __int128 x; };                                         16, and Julia aligns Int128 so
# union  U  { alignas(64) unsigned char b[64]; double d; };          64, a mutable struct
# union  U16 { alignas(16) unsigned char b[16]; };                   16, a mutable struct: a heap object
oar_S() = Dict{String,Any}("kind" => "struct", "byte_size" => "0x80", "members" => Any[
    oar_member("acc", "NTuple{8, UInt64}", "uint64_t[8]", "0x0", 64; align = 64),
    oar_member("n", "Csize_t", "size_t", "0x40", 8)])
oar_O() = Dict{String,Any}("kind" => "struct", "byte_size" => "0xc0", "members" => Any[
    oar_member("tag", "Cint", "int", "0x0", 4),
    oar_member("s", "S", "S", "0x40", 128)])
oar_V() = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "members" => Any[
    oar_member("d", "NTuple{2, Cdouble}", "double[2]", "0x0", 16; align = 16)])
oar_U() = Dict{String,Any}("kind" => "union", "byte_size" => "0x40", "members" => Any[
    oar_member("b", "NTuple{64, UInt8}", "unsigned char[64]", "0x0", 64; align = 64),
    oar_member("d", "Cdouble", "double", "0x0", 8)])
oar_OV() = Dict{String,Any}("kind" => "struct", "byte_size" => "0x20", "members" => Any[
    oar_member("c", "Cchar", "char", "0x0", 1),
    oar_member("v", "V", "V", "0x10", 16)])
oar_L() = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "members" => Any[
    oar_member("x", "NTuple{2, UInt64}", "long double", "0x0", 16)])
oar_I() = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "members" => Any[
    oar_member("x", "Int128", "__int128", "0x0", 16)])
oar_U16() = Dict{String,Any}("kind" => "union", "byte_size" => "0x10", "members" => Any[
    oar_member("b", "NTuple{16, UInt8}", "unsigned char[16]", "0x0", 16; align = 16)])

oar_structs() = Dict{String,Any}("S" => oar_S(), "O" => oar_O(), "V" => oar_V(), "U" => oar_U(),
                                 "OV" => oar_OV(), "L" => oar_L(), "I" => oar_I(), "U16" => oar_U16())

# void *memset(S *s, int c, size_t n) and void *memmove(V *d, const void *s,
# size_t n): libc's, declared as the library's.
function oar_metadata(lang)
    p(name, ct, jt) = Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => jt)
    libc(name, params) = Dict{String,Any}(
        "name" => name, "mangled" => name, "demangled" => name, "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true, "parameters" => Any[params...],
        "return_type" => Dict{String,Any}("c_type" => "void *", "julia_type" => "Ptr{Cvoid}", "size" => 8))
    return Dict{String,Any}(
        "functions" => Any[
            libc("memset", (p("s", "S *", "Ptr{S}"), p("c", "int", "Cint"), p("n", "size_t", "Csize_t"))),
            libc("memmove", (p("d", "V *", "Ptr{V}"), p("s", "const void *", "Ptr{Cvoid}"),
                             p("n", "size_t", "Csize_t")))],
        "globals" => Dict{String,Any}(),
        "struct_definitions" => oar_structs(),
        "function_pointer_typedefs" => Dict{String,Any}())
end

function oar_module(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "oar$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = OAR_CM.load_config(joinpath(dir, "replibuild.toml"))
    # `memset` through the library handle: libc is a dependency of libjulia on
    # Linux; Windows resolves only a DLL's own exports, so name the C runtime.
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    name = lang == "c" ? "OarC" : "OarCpp"
    gen = lang == "c" ? OAR_W.generate_introspective_module_c : OAR_W.generate_introspective_module_cpp
    res = gen(cfg, libref, oar_metadata(lang), name, OAR_W.create_type_registry(cfg), false)
    code = res isa AbstractString ? String(res) : String(first(res))
    holder = Module(Symbol(name, "Holder"))
    Base.include_string(holder, code)
    return (code, oar_g(holder, Symbol(name)))
end

# Storage the library would allocate: 64-aligned, freed by the C runtime.
function oar_library_block(n)
    if Sys.iswindows()
        p = ccall((:_aligned_malloc, "msvcrt"), Ptr{Cvoid}, (Csize_t, Csize_t), n, 64)
        return (p, () -> ccall((:_aligned_free, "msvcrt"), Cvoid, (Ptr{Cvoid},), p))
    end
    pp = Ref(Ptr{Cvoid}())
    ccall(:posix_memalign, Cint, (Ptr{Ptr{Cvoid}}, Csize_t, Csize_t), pp, 64, n) == 0 || error("posix_memalign")
    return (pp[], () -> Libc.free(pp[]))
end

oar_mod(p) = Int(UInt(p) % 64)

# What a call does with `x`: C got an address that is a multiple of 64, or the
# wrapper refused it. Anything else (C got a misplaced one) is the bug.
function oar_outcome(fill, x, n)
    try
        return oar_mod(oar_call(fill, x, 0, n)) == 0 ? :aligned : :misplaced
    catch e
        e isa ArgumentError || rethrow()
        return :refused
    end
end

# The wrapper's methods are newer than this file's functions: run the checks
# in the latest world, as code that loads a wrapper and then calls it does.
oar_check(lang) = Base.invokelatest(oar_behaviour, oar_module(lang)...)

function oar_behaviour(code, M)
    S = oar_g(M, :S); O = oar_g(M, :O); U = oar_g(M, :U)
    fill = oar_g(M, :memset)
    n = sizeof(S)

    # Declared after the structs, the records whose alignment Julia's
    # placement does not give, and none other: S, O and U above 16; V, OV
    # (through V) and L (`long double`) at 16, whose Julia structs are aligned
    # 8. I is 16 too, and Julia aligns its `Int128` so; U16 is a heap object.
    declared = 0
    for (n, a) in (("O", 64), ("S", 64), ("U", 64), ("L", 16), ("OV", 16), ("V", 16))
        @test (n, occursin("\nRepliBuild.AlignedRecords.@over_aligned $n $a\n", code)) == (n, true)
        @test (n, OAR_AR.alignment(oar_g(M, Symbol(n)))) == (n, a)
        declared += 1
    end
    @test declared == 6
    @test !occursin("@over_aligned I ", code) && !occursin("@over_aligned U16 ", code)
    @test OAR_AR.alignment(oar_g(M, :I)) == 0 && Base.datatype_alignment(oar_g(M, :I)) == 16
    @test Base.datatype_alignment(oar_g(M, :V)) < 16
    @test findfirst("@over_aligned S", code).start > findfirst(r"\nstruct O\n", code).start
    @test sizeof(S) == 128 && sizeof(O) == 192          # still the C layout

    # `Ref(x)`, `Ref{S}()`, the zero-initializer: storage at 64, every time,
    # at top level and inside a function, and C gets that address.
    z = oar_call(S)
    r = Ref(z)
    @test r isa OAR_AR.AlignedRef{S}
    @test Ref{S}() isa OAR_AR.AlignedRef{S} && Ref{S}(z)[] == z
    fillref(f, z, n) = (r = Ref(z); oar_mod(f(r, 0x5a, n)) == 0 && r[].n == 0x5a5a5a5a5a5a5a5a)
    @test all(_ -> oar_call(fillref, fill, z, n), 1:300)
    @test all(_ -> oar_mod(oar_call(fill, Ref(z), 0, n)) == 0, 1:300)
    @test oar_mod(Base.unsafe_convert(Ptr{O}, Ref(oar_call(O)))) == 0  # O, through S

    # A `Ref` keeps where its value is in its buffer, not the address: a buffer
    # that was copied (a precompiled `const R = Ref(x)`) has the value at the
    # old offset, and the first use moves it to the aligned place.
    v = S(ntuple(i -> UInt64(i), 8), UInt64(99), ntuple(_ -> 0x00, 56))
    rv = Ref(v)
    o = rv.box.off
    o2 = o >= 16 ? o - 16 : o + 16
    copyto!(rv.box.mem, o2 + 1, rv.box.mem, o + 1, sizeof(S)); rv.box.off = o2
    @test rv[] == v && rv.box.off == o && oar_mod(Base.unsafe_convert(Ptr{S}, rv)) == 0
    # `pointer_from_objref(Ref(x))`, an idiom for a `RefValue`, raises here
    # instead of reading the storage's bookkeeping as the value.
    @test_throws ErrorException pointer_from_objref(rv)

    # The shape of what a user does: a struct of their own holding the record.
    # Julia puts `s` 8 bytes past a multiple of 16 (the Hub audit's segfault);
    # the wrapper refuses that address, and the library never touches it.
    Holder = Core.eval(Module(:OarUser), :(struct Holder; tag::UInt64; s::$S; end; Holder))
    rh = Ref(Base.invokelatest(Holder, UInt64(7), z))
    GC.@preserve rh begin
        p = Ptr{S}(pointer_from_objref(rh) + fieldoffset(Holder, 2))
        @test oar_mod(p) != 0
        err = try oar_call(fill, p, 0x5a, n); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("64 bytes", sprint(showerror, err))
        @test rh[].s == z                                   # untouched
        # An address the library allocated passes, and one 8 bytes into it does not.
        (lp, free) = oar_library_block(n)
        try
            @test oar_call(fill, lp, 0, n) == lp
            @test_throws ArgumentError oar_call(fill, lp + 8, 0, n)
            @test oar_call(fill, Ptr{S}(C_NULL), 0, 0) == C_NULL
        finally
            free()
        end
    end

    # Julia's own containers: C gets an aligned address or none.
    outcomes = Set{Symbol}()
    for _ in 1:200, x in (Base.RefValue{S}(z), [z], S[z, z, z, z], Memory{S}(undef, 2))
        o = oar_outcome(fill, x, n)
        push!(outcomes, o)
        @test o in (:aligned, :refused)
    end
    @test :refused in outcomes                               # the check ran

    # A union (a `mutable struct` of its bytes) keeps Base's `Ref` of the
    # object, so a function that fills it fills the object; its address is
    # checked like any other.
    u = oar_call(U)
    @test Ref(u) isa Base.RefValue{U}

    # At 16 Julia's own storage is placed right, and `Ref` stays Base's: only
    # a field of a struct of the caller's can be misplaced, 8 bytes past a
    # multiple of 16 after a `UInt64`, and that address is refused.
    V = oar_g(M, :V); move = oar_g(M, :memmove)
    v = oar_call(V)
    @test Ref(v) isa Base.RefValue{V} && Ref{V}() isa Base.RefValue{V}
    vref(f, v) = (local vr = Ref(v); UInt(f(vr, C_NULL, 0)) % 16 == 0)
    @test all(_ -> oar_call(vref, move, v), 1:300)
    @test all(_ -> UInt(oar_call(move, V[v, v, v], C_NULL, 0)) % 16 == 0, 1:300)
    H16 = Core.eval(Module(:OarUser16), :(struct H16; tag::UInt64; v::$V; end; H16))
    rh16 = Ref(Base.invokelatest(H16, UInt64(1), v))
    GC.@preserve rh16 begin
        p = Ptr{V}(pointer_from_objref(rh16) + fieldoffset(H16, 2))
        @test UInt(p) % 16 == 8
        @test_throws ArgumentError oar_call(move, p, C_NULL, 0)
        @test_throws ArgumentError OAR_JM.pointer_arg(Ptr{V}, p)
    end
    # ...and one a struct of the caller's places at a multiple of 16 is let through.
    H32 = Core.eval(Module(:OarUser32), :(struct H32; a::UInt64; b::UInt64; v::$V; end; H32))
    rh32 = Ref(Base.invokelatest(H32, UInt64(1), UInt64(2), v))
    GC.@preserve rh32 begin
        p = Ptr{V}(pointer_from_objref(rh32) + fieldoffset(H32, 3))
        @test oar_call(move, p, C_NULL, 0) == p
    end
    @test !occursin("gcframe", sprint(code_llvm, move, (Ptr{V}, Ptr{Cvoid}, Int)))

    # A call through a thunk asks `JITManager.pointer_arg` for the address,
    # which checks it the same way.
    GC.@preserve rh begin
        p = Ptr{S}(pointer_from_objref(rh) + fieldoffset(Holder, 2))
        @test_throws ArgumentError OAR_JM.pointer_arg(Ptr{S}, p)
        @test_throws ArgumentError OAR_JM.pointer_arg(Ptr{Cvoid}, p)
    end
    @test oar_mod(OAR_JM.pointer_arg(Ptr{S}, r).ptr) == 0
    @test OAR_JM.pointer_arg(Ptr{S}, Ptr{S}(C_NULL)).ptr == C_NULL
    @test OAR_JM.slot_address(r) == Ptr{Cvoid}(Base.unsafe_convert(Ptr{S}, r))
    @test OAR_JM.slot_value(r) == r[]

    # The check costs a call no GC frame: a C function that never returns to
    # its caller (longjmp) must not leave one behind.
    @test !occursin("gcframe", sprint(code_llvm, fill, (Ptr{S}, Int, Int)))
end

# Base's own reads and writes of an array of a declared record are Base's
# (2026-12-23). `collect(reinterpret(UInt8, [x]))` was a `MethodError`: Base
# converts the parent at `Ptr{T}`, which gives the checked value, and asks
# that for a `Ptr{UInt8}` (the Hub's boostmultiprecision). And `pointer(v)`
# was checked like an argument, so above 16, where most arrays are not at the
# record's alignment, `write(io, v)` was an `ArgumentError`.
#
# Declared as a wrapper declares them: fields, and a byte blob, at 16 and 64.
struct OarF16; a::NTuple{2, Cdouble}; b::NTuple{2, UInt64}; end
struct OarB16; _data::NTuple{32, UInt8}; end
struct OarF64; a::NTuple{6, UInt64}; b::NTuple{2, Cdouble}; end
struct OarB64; _data::NTuple{64, UInt8}; end
RepliBuild.AlignedRecords.@over_aligned OarF16 16
RepliBuild.AlignedRecords.@over_aligned OarB16 16
RepliBuild.AlignedRecords.@over_aligned OarF64 64
RepliBuild.AlignedRecords.@over_aligned OarB64 64

# The `k`th value of `T` and its bytes, neither through an array of `T`.
oar_bytes(::Type{T}, k) where {T} = UInt8[(7k + i) % 251 for i in 1:sizeof(T)]
oar_value(::Type{T}, k) where {T} =
    (b = oar_bytes(T, k); GC.@preserve b unsafe_load(Ptr{T}(pointer(b))))
oar_addr(v) = UInt(Base.unsafe_convert(Ptr{Cvoid}, Base.cconvert(Ptr{Cvoid}, v)))

# Containers of three values, made until one is at `A` and, above 16, one is
# not: both have to be reached, and Julia places them where it likes.
function oar_placed(make, A)
    hit = Dict{Bool,Any}(); kept = Any[]
    for _ in 1:20_000
        v = make(); push!(kept, v)
        get!(hit, oar_addr(v) % A == 0, v)
        length(hit) == (A > 16 ? 2 : 1) && break
    end
    return hit
end

# The record's own positions of a call: `memmove` declared as taking a `T*`.
oar_take_ptr(::Type{T}, x) where {T} = @ccall memmove(x::Ptr{T}, C_NULL::Ptr{Cvoid}, 0::Csize_t)::Ptr{Cvoid}
oar_take_ref(::Type{T}, x) where {T} = @ccall memmove(x::Ref{T}, C_NULL::Ptr{Cvoid}, 0::Csize_t)::Ptr{Cvoid}
oar_take_void(x) = @ccall memmove(x::Ptr{Cvoid}, C_NULL::Ptr{Cvoid}, 0::Csize_t)::Ptr{Cvoid}

function oar_base_operations(::Type{T}, make, vals, bytes) where {T}
    v = make(); n = sizeof(T)
    r = reinterpret(UInt8, v)
    @test length(r) == length(bytes) && collect(r) == bytes
    @test [r[i] for i in eachindex(r)] == bytes
    r[n + 1] = 0xee                                   # written through, and back
    @test reinterpret(UInt8, [v[2]])[1] == 0xee && v[1] == vals[1]
    r[n + 1] = bytes[n + 1]
    @test collect(v) == vals
    @test collect(reinterpret(T, copy(bytes))) == vals
    @test collect(reinterpret(NTuple{8, UInt8}, v)) == collect(reinterpret(NTuple{8, UInt8}, bytes))
    GC.@preserve v begin
        @test pointer(v) isa Ptr{T} && UInt(pointer(v)) == oar_addr(v)
        @test pointer(v, 2) == pointer(v) + n
        @test unsafe_load(pointer(v), 3) == vals[3]
        @test copy(unsafe_wrap(Array, pointer(v), 3)) == vals
        @test copy(unsafe_wrap(Array, Ptr{UInt8}(pointer(v)), 3n)) == bytes
        @test UInt(oar_take_void(v)) == oar_addr(v)    # `void*` is no record's position
    end
    for d in (Vector{T}(undef, 3), Memory{T}(undef, 3))
        @test collect(copyto!(d, v)) == vals
        if (d isa Memory) == (v isa Memory)         # Base has no method between the two
            d[2] = vals[1]
            @test collect(unsafe_copyto!(d, 1, v, 1, 3)) == vals
        end
        d[2] = vals[1]
        GC.@preserve d v unsafe_copyto!(pointer(d), pointer(v), 3)
        @test collect(d) == vals
    end
    io = IOBuffer()
    @test write(io, v) == 3n
    @test take!(io) == bytes
    w = make(); fill!(w, vals[1])
    @test collect(read!(IOBuffer(bytes), w)) == vals
    return nothing
end

# At a position that takes the record, an address that is not a multiple of
# `A` is refused: the container's, a reference to it, and `pointer`'s result.
function oar_positions(::Type{T}, v, A) where {T}
    aligned = oar_addr(v) % A == 0
    m = v isa Memory ? memoryref(v) : getfield(v, :ref)
    GC.@preserve v for f in (() -> oar_take_ptr(T, v), () -> oar_take_ptr(T, m),
                             () -> oar_take_ptr(T, pointer(v)), () -> oar_take_ref(T, pointer(v)),
                             () -> oar_take_ref(T, Ref(v, 1)), () -> oar_take_ref(T, m),
                             () -> OAR_JM.pointer_arg(Ptr{T}, v).ptr)
        if aligned
            @test UInt(f()) == oar_addr(v)
        else
            err = try f(); nothing catch e; e end
            @test err isa ArgumentError && occursin("multiple of $A bytes", sprint(showerror, err))
        end
    end
    # Eight bytes on is an address at neither alignment.
    GC.@preserve v @test_throws ArgumentError oar_take_ptr(T, Ptr{T}(oar_addr(v) + 8))
    return aligned
end

@testset "an array of an over-aligned record is Base's to read and write" begin
    reached = 0
    for (T, A) in ((OarF16, 16), (OarB16, 16), (OarF64, 64), (OarB64, 64))
        vals = T[oar_value(T, k) for k in 1:3]
        bytes = reduce(vcat, [oar_bytes(T, k) for k in 1:3])
        vec() = T[vals[1], vals[2], vals[3]]
        mem() = (m = Memory{T}(undef, 3); for i in 1:3; m[i] = vals[i]; end; m)
        @testset "$T, $(nameof(C))" for (C, make) in ((Vector, vec), (Memory, mem))
            placed = oar_placed(make, A)
            @test sort!(collect(keys(placed))) == (A > 16 ? [false, true] : [true])
            for (at, v) in placed
                oar_base_operations(T, () -> v, vals, bytes)
                @test oar_positions(T, v, A) == at
                reached += 1
            end
        end
    end
    @test reached == 12
    # The macro's methods are ambiguous with none of Base's.
    for (T, C) in Iterators.product((OarF16, OarB64), (Vector, Matrix, Memory))
        X = C === Memory ? Memory{T} : C{T}
        for (f, sig) in ((Base.pointer, Tuple{X}), (Base.cconvert, Tuple{Type{Ptr{T}}, X}),
                         (Base.unsafe_convert, Tuple{Type{Ptr{UInt8}}, OAR_AR.Checked{T, MemoryRef{T}}}),
                         (Base.unsafe_convert, Tuple{Type{Ptr{T}}, OAR_AR.Checked{T, MemoryRef{T}}}))
            @test which(f, sig).module in (OAR_AR, @__MODULE__)
        end
    end
    ours = filter(detect_ambiguities(OAR_AR, @__MODULE__, Base)) do (a, b)
        any(m -> occursin(r"Oar[FB]\d\d|AlignedRecords", string(m.sig)), (a, b))
    end
    @test isempty(ours)
end

@testset "a record aligned to 16 bytes or more is never handed to C misplaced" begin
    @testset "_record_storage_align" begin
        W = OAR_W
        ds = oar_structs()
        @test W._record_storage_align(ds["S"], ds) == 64           # by a member's alignas
        @test W._record_storage_align(ds["O"], ds) == 64           # by a record it holds
        @test W._record_storage_align(ds["U"], ds) == 64
        @test W._record_storage_align(ds["V"], ds) == 16           # by a member's alignas
        @test W._record_storage_align(ds["OV"], ds) == 16          # through V
        @test W._record_storage_align(ds["L"], ds) == 16           # `long double` measures 16
        @test W._record_storage_align(ds["I"], ds) == 16           # so does `__int128`
        @test W._record_storage_align(ds["U16"], ds) == 16
        eight = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "members" => Any[
            oar_member("a", "Cdouble", "double", "0x0", 8), oar_member("b", "Cdouble", "double", "0x8", 8)])
        @test W._record_storage_align(eight, ds) == 0              # below 16: nothing to place
        # A library record named like Julia's 16-aligned integer is that record
        # (Bullet's `struct Int128 { uint64_t low, high; }`, aligned 8), not the scalar.
        own128 = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "members" => Any[
            oar_member("low", "UInt64", "uint64_t", "0x0", 8), oar_member("high", "UInt64", "uint64_t", "0x8", 8)])
        r128 = Dict{String,Any}("kind" => "struct", "byte_size" => "0x28", "members" => Any[
            oar_member("numerator", "Int128", "Int128", "0x0", 16),
            oar_member("denominator", "Int128", "Int128", "0x10", 16),
            oar_member("sign", "Cint", "int", "0x20", 4)])
        @test W._record_storage_align(r128, merge(ds, Dict{String,Any}("Int128" => own128))) == 0
        @test W._record_storage_align(r128, ds) == 16              # with no such record, the scalar
        # The record's own alignment, and an array of over-aligned records.
        own = Dict{String,Any}("kind" => "struct", "byte_size" => "0x40", "alignment" => 32,
                               "members" => Any[oar_member("x", "Cint", "int", "0x0", 4)])
        arr = Dict{String,Any}("kind" => "struct", "byte_size" => "0x100", "members" => Any[
            oar_member("v", "NTuple{2, S}", "S[2]", "0x0", 256)])
        @test W._record_storage_align(own, ds) == 32
        @test W._record_storage_align(arr, ds) == 64
        # C++: a derived class is aligned to its base, which DWARF does not repeat.
        base = Dict{String,Any}("kind" => "class", "byte_size" => "0x20", "members" => Any[
            oar_member("v", "NTuple{8, Cfloat}", "float[8]", "0x0", 32; align = 32)])
        derived = Dict{String,Any}("kind" => "class", "byte_size" => "0x40", "members" => Any[
            oar_member("k", "Cint", "int", "0x20", 4)],
            "base_classes" => Any[Dict{String,Any}("type" => "B", "offset" => 0, "virtual" => false)])
        ds2 = merge(ds, Dict{String,Any}("B" => base, "D" => derived))
        @test W._record_storage_align(derived, ds2) == 32
        # A static member's `alignas` takes no storage in the record.
        stat = Dict{String,Any}("kind" => "class", "byte_size" => "0x8", "members" => Any[
            oar_member("k", "Clong", "long", "0x0", 8),
            Dict{String,Any}("name" => "shared", "julia_type" => "S", "c_type" => "S", "size" => 128, "alignment" => 64)])
        @test W._record_storage_align(stat, ds) == 0
        # A member nothing can measure is not a guess here: `_c_record_align`
        # calls this 576-byte record 64-aligned (the largest power of two
        # dividing its size), which would refuse every pointer the library
        # made for it at 16.
        guess = Dict{String,Any}("kind" => "struct", "byte_size" => "0x240", "members" => Any[
            oar_member("x", "Any", "struct mystery", "0x0", 576)])
        @test W._c_record_align(guess, ds) == 64
        @test W._record_storage_align(guess, ds) == 0
        # No such record, no text: a wrapper without one is what it was.
        @test W._over_aligned_chunk(Dict{String,Int}(), "struct S\n    x::Cint\nend\n") == ""
        @test W._over_aligned_chunk(Dict("S" => 64), "struct S end\n") == ""          # a placeholder
        # At 16: a struct Julia aligns less, a byte blob; not one Julia aligns
        # to 16 itself (through an `Int128`, at any depth), nor a mutable struct.
        text = "struct A\n    x::Int128\nend\nstruct B\n    a::A\n    c::Cint\nend\n" *
               "struct C\n    d::NTuple{2, Cdouble}\nend\nstruct D\n    _data::NTuple{16, UInt8}\nend\n" *
               "struct E\n    x::NTuple{2, UInt128}\nend\nmutable struct F\n    data::NTuple{16, UInt8}\nend\n"
        @test W._julia_aligned_16(text) == Set(["A", "B", "E"])
        chunk = W._over_aligned_chunk(Dict(n => 16 for n in ("A", "B", "C", "D", "E", "F")), text)
        @test [m.captures[1] for m in eachmatch(r"@over_aligned (\w+) 16", chunk)] == ["C", "D"]
        @test occursin("@over_aligned F 32", W._over_aligned_chunk(Dict("F" => 32), text))
        # The macro takes 16 and more, and only above 16 makes `Ref` its own.
        bad = try; macroexpand(@__MODULE__, :(RepliBuild.AlignedRecords.@over_aligned Foo 8)); nothing
              catch e; e; end
        @test bad isa ArgumentError || (bad isa LoadError && bad.error isa ArgumentError)
        @test !occursin(".Ref(", string(macroexpand(@__MODULE__, :(RepliBuild.AlignedRecords.@over_aligned Foo 16))))
        @test occursin(".Ref(", string(macroexpand(@__MODULE__, :(RepliBuild.AlignedRecords.@over_aligned Foo 32))))
    end
    @testset "C" begin
        oar_check("c")
    end
    @testset "C++" begin
        oar_check("cpp")
    end
end
