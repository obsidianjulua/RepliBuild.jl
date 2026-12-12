# A record C aligns above 16 bytes is never handed to the library misplaced
# (2026-12-10).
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
# struct V  { alignas(16) double d[2]; };                            16: Julia can place it
# union  U  { alignas(64) unsigned char b[64]; double d; };          64, a mutable struct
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

# void *memset(S *s, int c, size_t n): libc's, declared as the library's.
function oar_metadata(lang)
    p(name, ct, jt) = Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => jt)
    fill_fn = Dict{String,Any}(
        "name" => "memset", "mangled" => "memset", "demangled" => "memset", "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true,
        "parameters" => Any[p("s", "S *", "Ptr{S}"), p("c", "int", "Cint"), p("n", "size_t", "Csize_t")],
        "return_type" => Dict{String,Any}("c_type" => "void *", "julia_type" => "Ptr{Cvoid}", "size" => 8))
    return Dict{String,Any}(
        "functions" => Any[fill_fn],
        "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}("S" => oar_S(), "O" => oar_O(), "V" => oar_V(), "U" => oar_U()),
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

    # Declared after the structs, the records whose storage Julia cannot align
    # and none other: S by its member, O through S, U by its member; V is 16.
    @test occursin("\nRepliBuild.AlignedRecords.@over_aligned O 64\n", code)
    @test occursin("\nRepliBuild.AlignedRecords.@over_aligned S 64\n", code)
    @test occursin("\nRepliBuild.AlignedRecords.@over_aligned U 64\n", code)
    @test !occursin("@over_aligned V", code)
    @test findfirst("@over_aligned S", code).start > findfirst(r"\nstruct O\n", code).start
    @test OAR_AR.alignment(S) == 64 && OAR_AR.alignment(O) == 64 && OAR_AR.alignment(U) == 64
    @test OAR_AR.alignment(oar_g(M, :V)) == 0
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

@testset "a record C aligns above 16 bytes is never handed to C misplaced" begin
    @testset "_record_storage_align" begin
        W = OAR_W
        ds = Dict{String,Any}("S" => oar_S(), "O" => oar_O(), "V" => oar_V(), "U" => oar_U())
        @test W._record_storage_align(ds["S"], ds) == 64           # by a member's alignas
        @test W._record_storage_align(ds["O"], ds) == 64           # by a record it holds
        @test W._record_storage_align(ds["U"], ds) == 64
        @test W._record_storage_align(ds["V"], ds) == 0            # 16: Julia can place it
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
    end
    @testset "C" begin
        oar_check("c")
    end
    @testset "C++" begin
        oar_check("cpp")
    end
end
