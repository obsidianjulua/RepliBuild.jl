# SysVRecordABI.jl — how a by-value record crosses under x86-64 SysV, from its
# DWARF facts. Included by FunctionGen.jl, whose lookups (`_table_entry`,
# `_fuzzy_struct_lookup`, `_strip_top_cv`) it shares.
#
# The dialect used to classify a record from the LLVM body StructGen emits for
# it, and a body cannot carry what the convention asks: an explicit pad array is
# bytes like any other (an eightbyte of a float and padding went in a GPR), a
# tiled body spells a nested record, an enum or a union's members as bytes (a
# misaligned field inside went unseen, a packed record went in registers), a
# bitfield's storage unit sits at its byte offset with its whole type (which
# read as misaligned where C checks a bitfield's bits only), `long double` and
# `_Complex` were `!llvm.ptr`, and no body says `aligned(16)`. The facts are in
# the metadata: members at their offsets, bitfields by bit range, nested
# records, unions, the scalar kinds, DW_AT_alignment. This file classifies from
# them, FunctionGen states the verdict on each `jlcs.ffe_call`/`jlcs.try_call`
# (`sysv_args`, `sysv_ret`), and `buildCallShape` in JLCSPasses.cpp acts on it
# under the SysV target. The Win64 rules never read it: they cross a record by
# size alone.
#
# The rules are the ABI's as clang's X86_64ABIInfo and LLVM's llvm/ABI X86.cpp
# implement them (`test_sysv_abi_oracle.jl` diffs this against the latter):
#   * every eightbyte starts NO_CLASS; only fields classify, never padding;
#   * a nested record contributes its fields at their real offsets; an array
#     each element; a union every member at offset 0;
#   * a field not at a multiple of its type's alignment makes the record
#     MEMORY, except a bitfield, which classifies by its bit range with no
#     alignment check, and an unnamed bitfield, which is padding;
#   * integers, pointers and enums are INTEGER; `float`, `double`, `_Float16`
#     and both halves of a `_Complex` are SSE; `long double` is X87 with X87UP
#     above it; `__int128` is INTEGER in both eightbytes;
#   * a SIMD vector (`vector_size` in the metadata, whose `c_type` spells it as
#     the array of its lanes) classifies by its size, never lane by lane: up
#     to 4 bytes it is INTEGER, 8 bytes are SSE except `<1 x double>`, which
#     is MEMORY, and 16 bytes are (SSE, SSEUP), merged like any class: SSEUP
#     against SSE is SSE and against INTEGER is INTEGER, so a vector in a
#     union with the array of its lanes (Jolt's `Vec3`: `union { __m128;
#     float[4]; }`) is (SSE, SSE), two registers, as clang passes it
#     (`{ double, double }`), and one in a union with integers is
#     (INTEGER, INTEGER). Only where (SSE, SSEUP) survives the merge is the
#     record one SSE register, which no call statement states, so it is
#     `:unstated`. Over 16 bytes a
#     record holding one vector of its own size goes in a YMM or ZMM register
#     when the callee was compiled for AVX, which the metadata does not say;
#   * merge: equal stays, NO_CLASS yields, MEMORY wins, then INTEGER, then any
#     x87 class against another class is MEMORY, else SSE; afterwards an
#     X87UP not under X87 is MEMORY;
#   * over 16 bytes, or with a MEMORY eightbyte, the record is MEMORY; its
#     byval and sret slots take the record's alignment (at least 8), which is
#     DW_AT_alignment where clang wrote it and the members' alignment lowered
#     to what the layout shows otherwise (`__attribute__((packed))` writes none);
#   * X87 as an argument is MEMORY with the record's alignment (16); as a
#     return it is st0, which the thunk does not read, so FunctionGen traps it;
#   * a record whose fields are all NO_CLASS (padding only) is passed nowhere
#     and returned as void.
# A member whose kind cannot be read (an unknown spelling, a record with no
# definition) leaves a record of 16 bytes or less unclassifiable, and
# FunctionGen traps that too, as it did for a byte region that might hold a
# float. Over 16 bytes the class is MEMORY whatever the member is.

"""
    SysVRecordABI

How a record crosses by value under x86-64 SysV (`sysv_record_abi`).

  * `kind`: `:regs` (in registers, one class per eightbyte in `classes`),
    `:memory` (byval / sret, `align`), `:x87` (`long double` alone: an
    argument in memory, a return in st0), `:ignore` (only padding: no
    operand, a void return), `:unknown` (`reason` says what could not be
    read), `:unstated` (the class is known and no call statement states it:
    a 16-byte SIMD vector in one SSE register; `reason` says which).
  * `classes`: for `:regs`, `:int` or `:sse` per eightbyte C passes, and
    `:none` for a low eightbyte of padding C passes nowhere (the high one
    then travels alone, read from offset 8).
  * `size`, `align`: the record's bytes and alignment.
"""
struct SysVRecordABI
    kind::Symbol
    classes::Vector{Symbol}
    size::Int
    align::Int
    reason::String
end

# One classified piece of a record: a scalar, a bitfield, or a nested record's
# own position (`:place`, checked for alignment and nothing else).
struct _SysVLeaf
    bit::Int          # absolute bit offset in the record
    bits::Int         # width: a bitfield's declared width, else 8 × size
    kind::Symbol      # :int | :sse | :vec16 | :x87 | :place | :memory | :unknown | :unstated
    align::Int        # the type's alignment in bytes, for the misalignment check
    bitfield::Bool
    what::String
end

# Integer spellings and the bytes each has when the metadata gives no size (an
# array element). `long` follows the host: 8 on LP64, 4 on LLP64.
const _SYSV_INT_WIDTH = Dict{String,Int}(
    "char" => 1, "signed char" => 1, "unsigned char" => 1, "_Bool" => 1, "bool" => 1, "char8_t" => 1,
    "short" => 2, "short int" => 2, "signed short" => 2, "signed short int" => 2, "unsigned short" => 2,
    "unsigned short int" => 2, "short unsigned int" => 2, "char16_t" => 2,
    "int" => 4, "signed int" => 4, "signed" => 4, "unsigned" => 4, "unsigned int" => 4, "wchar_t" => sizeof(Cwchar_t),
    "char32_t" => 4,
    "long" => sizeof(Clong), "long int" => sizeof(Clong), "signed long" => sizeof(Clong),
    "signed long int" => sizeof(Clong), "unsigned long" => sizeof(Clong), "unsigned long int" => sizeof(Clong),
    "long unsigned int" => sizeof(Clong),
    "long long" => 8, "long long int" => 8, "signed long long" => 8, "signed long long int" => 8,
    "unsigned long long" => 8, "unsigned long long int" => 8, "long long unsigned int" => 8,
    "int8_t" => 1, "uint8_t" => 1, "int16_t" => 2, "uint16_t" => 2, "int32_t" => 4, "uint32_t" => 4,
    "int64_t" => 8, "uint64_t" => 8, "int_least8_t" => 1, "uint_least8_t" => 1, "int_least16_t" => 2,
    "uint_least16_t" => 2, "int_least32_t" => 4, "uint_least32_t" => 4, "int_least64_t" => 8, "uint_least64_t" => 8,
    "int_fast8_t" => 1, "uint_fast8_t" => 1, "int_fast16_t" => 8, "uint_fast16_t" => 8, "int_fast32_t" => 8,
    "uint_fast32_t" => 8, "int_fast64_t" => 8, "uint_fast64_t" => 8,
    "size_t" => 8, "ssize_t" => 8, "ptrdiff_t" => 8, "intptr_t" => 8, "uintptr_t" => 8, "intmax_t" => 8,
    "uintmax_t" => 8, "off_t" => 8, "time_t" => 8,
    "__int128" => 16, "unsigned __int128" => 16, "__int128_t" => 16, "__uint128_t" => 16,
)

# Julia spellings the metadata gives a member whose C spelling is a typedef
# (`typedef float real;` is `real` in `c_type` and `Cfloat` in `julia_type`).
const _SYSV_JULIA_SSE = Dict("Cfloat" => 4, "Float32" => 4, "Cdouble" => 8, "Float64" => 8, "Float16" => 2)
const _SYSV_JULIA_INT = Set(["Bool", "Cchar", "Cuchar", "UInt8", "Int8", "Cshort", "Cushort", "Int16", "UInt16",
                             "Cint", "Cuint", "Int32", "UInt32", "Clong", "Culong", "Clonglong", "Culonglong",
                             "Int64", "UInt64", "Csize_t", "Cssize_t", "Cptrdiff_t", "Cintmax_t", "Cuintmax_t",
                             "Cwchar_t", "Int128", "UInt128", "Int", "UInt", "Cstring", "Cwstring"])

# A spelling with its qualifiers cut where they qualify the type itself, and
# its whitespace collapsed. A qualifier inside template arguments is part of
# the type's NAME (`Ptr<const double>`, Eigen's `TransposeImpl<const
# Matrix<…>, Dense>`) and stays: cut there, the name was `Ptr< double>`, no
# record of the metadata, and every record holding one by value, as a member
# or a base, was refused as unclassifiable.
function _sysv_norm(t::AbstractString)
    s = String(t)
    io = IOBuffer()
    depth = 0
    i = firstindex(s)
    while i <= lastindex(s)
        c = s[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth = max(0, depth - 1)
        elseif depth == 0 && (i == firstindex(s) || !_sysv_ident_char(s[prevind(s, i)]))
            m = match(r"^(?:const|volatile|restrict|_Atomic)\b", SubString(s, i))
            if m !== nothing
                i = nextind(s, i, length(m.match))
                continue
            end
        end
        write(io, c)
        i = nextind(s, i)
    end
    return String(strip(replace(String(take!(io)), r"\s+" => " ")))
end
_sysv_ident_char(c::Char) = isletter(c) || isdigit(c) || c == '_'

# The scalar a C spelling names: `(kind, size, align)`, or `nothing`. `size` is
# the member's bytes where the metadata has them (a typedef'd integer is its
# own width), else the spelling's. A scalar's alignment is its size.
function _sysv_scalar(t::AbstractString, size::Int)
    t == "float" && return (:sse, 4, 4)
    t == "double" && return (:sse, 8, 8)
    t in ("_Float16", "__fp16", "__bf16", "half") && return (:sse, 2, 2)
    t == "long double" && return (:x87, 16, 16)
    if haskey(_SYSV_INT_WIDTH, t)
        n = size > 0 ? size : _SYSV_INT_WIDTH[t]
        return (:int, n, n)
    end
    # A spelling the MLIR type map knows that is not listed above (`int32`,
    # `Csize_t`): its width from the type. `f80` and `i128` are listed.
    mapped = map_cpp_type(String(t))
    im = match(r"^i(\d+)$", mapped)
    if im !== nothing
        n = max(cld(parse(Int, im.captures[1]), 8), 1)
        n = size > 0 ? size : n
        return (:int, n, n)
    end
    fm = match(r"^f(16|32|64)$", mapped)
    fm !== nothing && return (:sse, parse(Int, fm.captures[1]) ÷ 8, parse(Int, fm.captures[1]) ÷ 8)
    return nothing
end

# The scalar a Julia spelling names, for a member whose C spelling is a typedef.
function _sysv_julia_scalar(jt::AbstractString, size::Int)
    jt = String(strip(jt))
    haskey(_SYSV_JULIA_SSE, jt) && return (:sse, _SYSV_JULIA_SSE[jt], _SYSV_JULIA_SSE[jt])
    (startswith(jt, "Ptr{") || jt in ("Cstring", "Cwstring")) && return (:int, 8, 8)
    if jt in _SYSV_JULIA_INT
        n = size > 0 ? size : jt in ("Int128", "UInt128") ? 16 : 8
        return (:int, n, n)
    end
    return nothing
end

# Element type and count of a C array spelling, or `nothing`. A dimension with
# no bound (`T[]`, a flexible array member) counts as 0. A `(` in the element
# is a declarator (`int (*)[4]`, a pointer to an array) only outside template
# arguments: inside them it is part of the element's name, an enumerator or a
# narrow integer the compiler spells as a cast (`Cell<2, (Tag)1>[2]`, every GLM
# matrix) or a function type. The metadata's own `function_ptr(R; P)*` is an
# element like any pointer.
function _sysv_array(t::AbstractString)
    m = match(r"^(.*?)\s*((?:\[\d*\])+)$", t)
    m === nothing && return nothing
    elem = String(m.captures[1])
    occursin("(", _outside_template_args(elem)) && !startswith(elem, "function_ptr(") && return nothing
    dims = [isempty(d.captures[1]) ? 0 : parse(Int, d.captures[1]) for d in eachmatch(r"\[(\d*)\]", String(m.captures[2]))]
    return (String(strip(elem)), dims)
end

# The element of an `NTuple{N, T}` Julia spelling, else `"Any"`.
function _sysv_julia_elem(jt::AbstractString)
    m = match(r"^NTuple\{\d+,\s*(.+)\}$", strip(jt))
    return m === nothing ? "Any" : String(m.captures[1])
end

"""
    _sysv_type_leaves!(out, c_type, julia_type, size, bit, structs, seen, what; vectors = true)

The leaves of one member type at absolute bit offset `bit`. Returns the type's
alignment in bytes, or `nothing` when it could not be read (an `:unknown` leaf
was pushed then). `vectors` is `sysv_record_abi`'s.
"""
function _sysv_type_leaves!(out::Vector{_SysVLeaf}, c_type::AbstractString, julia_type::AbstractString,
                            size::Int, bit::Int, structs, seen::Set{String}, what::String;
                            vectors::Bool = true)
    t = _sysv_norm(c_type)
    t = String(replace(t, r"^(?:struct|union|enum|class) " => ""))
    unknown(why) = (push!(out, _SysVLeaf(bit, 8 * max(size, 0), :unknown, 1, false, "$what: $why")); nothing)

    (isempty(t) || t == "unknown") && return unknown("its type is not in the metadata")
    # The array first: `function_ptr(…)*[2]` is two pointers. A declarator is
    # read outside the template arguments, as everywhere: `Slot<int (*)(int)>`
    # is the record of that name, not the pointer inside it.
    arr = _sysv_array(t)
    outer = _outside_template_args(t)
    if arr === nothing && (endswith(t, "*") || endswith(t, "&") || occursin(r"\([*&]", outer) ||
                           startswith(t, "function_ptr"))
        push!(out, _SysVLeaf(bit, 64, :int, 8, false, what))
        return 8
    end

    if arr !== nothing
        elem, dims = arr
        if any(==(0), dims)
            push!(out, _SysVLeaf(bit, 0, :memory, 1, false, "$what: an array with no bound"))
            return nothing
        end
        n = prod(dims)
        esize = size > 0 ? size ÷ n : 0
        ejt = _sysv_julia_elem(julia_type)
        # One element gives the alignment and settles the element size.
        probe = _SysVLeaf[]
        al = _sysv_type_leaves!(probe, elem, ejt, esize, bit, structs, seen, "$what[]"; vectors)
        al === nothing && (append!(out, probe); return nothing)
        if esize == 0
            esize = _sysv_leaf_extent(probe, bit)
            esize == 0 && return unknown("the element size of `$t` is not in the metadata")
        end
        append!(out, probe)
        for i in 1:n-1
            _sysv_type_leaves!(out, elem, ejt, esize, bit + 8 * esize * i, structs, seen, "$what[$i]"; vectors)
        end
        return al
    end

    # A record of the library is that record, whatever its name spells
    # (`map_cpp_type(t, records)`).
    sc = (haskey(structs, t) || haskey(structs, "__enum__" * t)) ? nothing : _sysv_scalar(t, size)
    if sc !== nothing
        kind, n, al = sc
        push!(out, _SysVLeaf(bit, 8 * n, kind, al, false, what))
        return al
    end
    cm = match(r"^(?:_Complex|complex) (float|double|long double)$", t)
    if cm !== nothing
        kind, n, al = _sysv_scalar(String(cm.captures[1]), 0)
        push!(out, _SysVLeaf(bit, 8 * n, kind, al, false, "$what (real)"))
        push!(out, _SysVLeaf(bit + 8 * n, 8 * n, kind, al, false, "$what (imaginary)"))
        return al
    end

    entry, key = _table_entry(t, structs)
    if entry === :enum
        n = size > 0 ? size : something(_parse_num(get(structs[key], "byte_size", nothing)), 4)
        push!(out, _SysVLeaf(bit, 8 * n, :int, n, false, what))
        return n
    elseif entry === :layout
        key in seen && (note_record_cut(structs); return unknown("`$key` holds itself by value"))
        al = _sysv_record_align(key, structs, seen)
        push!(out, _SysVLeaf(bit, 8 * _sysv_record_size(structs[key]), :place, al, false, what))
        push!(seen, key)
        _sysv_record_leaves!(out, key, structs, bit, seen; vectors)
        delete!(seen, key)
        return al
    elseif entry === :direct
        # An STL container: its layout is not in the metadata.
        return unknown("`$t` is a toolchain type whose layout is not in the metadata")
    end

    sc = _sysv_julia_scalar(julia_type, size)
    if sc !== nothing
        kind, n, al = sc
        push!(out, _SysVLeaf(bit, 8 * n, kind, al, false, what))
        return al
    end
    return unknown("`$t` is neither a scalar the classifier knows nor a record in the metadata")
end

# The bytes from `bit` to the end of the last leaf pushed for one element.
function _sysv_leaf_extent(leaves::Vector{_SysVLeaf}, bit::Int)
    hi = maximum((l.bit + l.bits for l in leaves if l.kind !== :place); init = bit)
    return cld(hi - bit, 8)
end

_sysv_record_size(info) = something(_parse_num(get(info, "byte_size", nothing)), 0)

"""
    _sysv_record_leaves!(out, key, structs, base_bit, seen; vectors = true)

The leaves of record `key` placed at `base_bit`: its bases' and members' at
their offsets. A union's members all sit at its start. A member with no
position (a static) is not part of the object; an unnamed bitfield is padding.
A SIMD vector member classifies by its size (`_sysv_vector_leaves!`), or, with
`vectors` off, as the array of lanes its `c_type` spells.
"""
function _sysv_record_leaves!(out::Vector{_SysVLeaf}, key::String, structs, base_bit::Int, seen::Set{String};
                              vectors::Bool = true)
    info = structs[key]
    is_union = get(info, "kind", "struct") == "union"
    for b in get(info, "base_classes", [])
        bt = String(get(b, "type", ""))
        off = something(_parse_num(get(b, "offset", 0)), 0)
        if get(b, "virtual", false) == true
            push!(out, _SysVLeaf(base_bit, 0, :unknown, 1, false, "$key: a virtual base `$bt`"))
            continue
        end
        # An empty base (`parse_dwarf_dump` marks a 1-byte one) has no class and
        # no entry of its own: it adds nothing to the eightbytes.
        get(b, "empty", false) == true && continue
        _sysv_type_leaves!(out, bt, "Any", 0, base_bit + 8 * off, structs, seen, "$key's base `$bt`"; vectors)
    end
    for m in get(info, "members", [])
        # An empty record of the toolchain's (`std::monostate`): as an empty base.
        get(m, "empty", false) == true && continue
        name = String(get(m, "name", ""))
        bits = _parse_num(get(m, "bit_size", nothing))
        size = something(_parse_num(get(m, "size", 0)), 0)
        if bits !== nothing
            isempty(name) && continue                 # an unnamed bitfield is padding
            at = _parse_num(get(m, "data_bit_offset", nothing))
            at === nothing && !is_union &&
                (push!(out, _SysVLeaf(base_bit, bits, :unknown, 1, true, "$key.$name: a bitfield with no DW_AT_data_bit_offset")); continue)
            push!(out, _SysVLeaf(base_bit + something(at, 0), bits, :int, 1, true, "$key.$name"))
            continue
        end
        off = _parse_num(get(m, "offset", nothing))
        if off === nothing
            is_union || continue
            off = 0
        end
        vs = vectors ? _parse_num(get(m, "vector_size", nothing)) : nothing
        if vs !== nothing
            _sysv_vector_leaves!(out, String(get(m, "c_type", "")), size, vs, base_bit + 8 * off, "$key.$name")
            continue
        end
        if vectors && _sysv_vector_unrecorded(m)
            push!(out, _SysVLeaf(base_bit + 8 * off, 8 * size, :unknown, 1, false,
                                 "$key.$name: $(_SYSV_VECTOR_REBUILD)"))
            continue
        end
        # An enum the DWARF only declares is the integer it is, which the
        # build spells in `c_type` (`_declared_enum_member!`); one whose
        # declaration has no size is still its name, and says so.
        de = get(m, "declared_enum", nothing)
        if de !== nothing && replace(_sysv_norm(String(get(m, "c_type", ""))), r"(?:\s*\[\d*\])+$" => "") == _sysv_norm(String(de))
            push!(out, _SysVLeaf(base_bit + 8 * off, 8 * size, :unknown, 1, false,
                                 "$key.$name: `$de` is an enum this library's DWARF only declares, with no size"))
            continue
        end
        _sysv_type_leaves!(out, String(get(m, "c_type", "")), String(get(m, "julia_type", "Any")), size,
                           base_bit + 8 * off, structs, seen, "$key.$name"; vectors)
    end
    return out
end

# What a member that may be a vector says when its metadata cannot tell.
const _SYSV_VECTOR_REBUILD =
    "an array aligned to its own size, which is how a SIMD vector looked in metadata from before " *
    "`vector_size`, and this metadata cannot say which it is; rebuild the package (delete " *
    ".replibuild_cache/project_hash) and wrap again"

"""
    _sysv_vector_unrecorded(m) -> Bool

Whether the member `m` may be a SIMD vector that its metadata does not mark:
an array spelling whose `alignment` is its own size, with no `vector_size` key.
Metadata from before `vector_size` gave a vector exactly that alignment, and so
does `__attribute__((aligned))` on an array type (cglm's `vec4`), so the two are
one shape there. The parser now writes `vector_size` for a vector and `null`
for such an array, so this answers `true` for old metadata alone.
"""
function _sysv_vector_unrecorded(m)::Bool
    haskey(m, "vector_size") && return false
    size = something(_parse_num(get(m, "size", 0)), 0)
    al = _parse_num(get(m, "alignment", nothing))
    return al !== nothing && al == size && size > 0 && ispow2(size) &&
           _sysv_array(_sysv_norm(String(get(m, "c_type", "")))) !== nothing
end

"""
    crosses_as_vector(entry) -> Bool

Whether a parameter or return `entry` of the metadata crosses as a SIMD vector
by value: `vector_size` says so, and so does an array spelling (`float[4]`)
without the key. C and C++ never pass or return an array by value (DWARF gives a
parameter declared as one its pointer type), so the spelling settles it in
metadata from before `vector_size`, which must not reach a call: a re-wrap
without a rebuild emitted `ccall(…, float[4], …)` and the wrapper failed to
load. `thunk_crossings` and GeneratorC both ask this.
"""
crosses_as_vector(entry)::Bool = get(entry, "vector_size", nothing) !== nothing ||
    _sysv_array(_sysv_norm(String(get(entry, "c_type", "")))) !== nothing

"""
    vector_bytes(entry) -> Union{Int,Nothing}

The size of the SIMD vector a parameter or return `entry` crosses as, from its
`vector_size`; `nothing` when the metadata predates the key (`crosses_as_vector`
still says it is one, from its array spelling).
"""
vector_bytes(entry) = _parse_num(get(entry, "vector_size", nothing))

"""
    holds_vector(key, structs) -> Bool

Whether the record `key` holds a SIMD vector by value at any depth
(`_sysv_holds_vector`); `false` for a name the table does not hold. The C++
gate (`is_ccall_safe`) asks it: C passes such a record by the vector's size and
`ccall` by its lanes, so the record takes the thunk, which states its class
from DWARF.
"""
holds_vector(key, structs) =
    (key isa AbstractString && structs isa AbstractDict && haskey(structs, key)) ?
    record_memo(() -> _sysv_holds_vector(String(key), structs, Set{String}()), structs, :vector, String(key))::Bool : false

"""
    _sysv_vector_leaves!(out, c_type, size, vs, bit, what)

The leaves of a member that is a SIMD vector of `vs` bytes, or an array of them
(`size` bytes in all), at absolute bit `bit`. clang's `X86_64ABIInfo::classify`
on Linux, which LLVM's ABI library repeats: a vector of 4 bytes or less is
INTEGER (`<1 x float>` too, as gcc passes it), one of 8 bytes is SSE
(`<2 x int>` too) except `<1 x double>`, which is MEMORY, and one of 16 bytes
is (SSE, SSEUP), a `:vec16` leaf the record's merge decides. Each is aligned to its
size. `c_type` spells the vector as the array of its lanes, so the lane type
is what is left when the dimensions are cut.
"""
function _sysv_vector_leaves!(out::Vector{_SysVLeaf}, c_type::AbstractString, size::Int, vs::Int, bit::Int,
                              what::String)
    if vs <= 0 || size <= 0 || size % vs != 0
        push!(out, _SysVLeaf(bit, 8 * max(size, 0), :unknown, 1, false,
                             "$what: a SIMD vector whose size the metadata does not settle"))
        return out
    end
    lane = _sysv_norm(replace(String(c_type), r"(?:\s*\[\d*\])+$" => ""))
    for i in 0:(size ÷ vs - 1)
        at = bit + 8 * vs * i
        if vs <= 4
            push!(out, _SysVLeaf(at, 8 * vs, :int, vs, false, what))
        elseif vs == 8
            push!(out, _SysVLeaf(at, 64, lane == "double" ? :memory : :sse, 8, false, what))
        elseif vs == 16
            # (SSE, SSEUP): a class like any other until the merge is done.
            # Alone in its record it is one SSE register; beside another
            # member of the same bytes (a union) the merge decides.
            push!(out, _SysVLeaf(at, 128, :vec16, 16, false,
                                 "$what: a 16-byte SIMD vector, which SysV passes in one SSE register " *
                                 "(SSE, SSEUP) that no call statement states"))
        else
            push!(out, _SysVLeaf(at, 8 * vs, :unstated, vs, false,
                                 "$what: a $vs-byte SIMD vector, which SysV passes in one SSE register " *
                                 "(SSE, SSEUP) that no call statement states"))
        end
    end
    return out
end

# The alignment of one member type, or `nothing`: the same derivation as the
# leaves, read off a scratch list.
function _sysv_type_align(c_type, julia_type, size::Int, structs, seen::Set{String})
    scratch = _SysVLeaf[]
    return _sysv_type_leaves!(scratch, c_type, julia_type, size, 0, structs, seen, "")
end

"""
    _sysv_record_align(key, structs, seen; own = true) -> Int

The record's alignment: DW_AT_alignment where clang wrote it (it writes the
actual alignment whenever `aligned` or `#pragma pack` applies, and nothing for
a plain or `__attribute__((packed))` record), else the largest of its members'
and bases' alignments, lowered until the layout fits it: the size a multiple
and every placed member at a multiple of the smaller of it and the member's own.
`packed { char; long double; }` is 17 bytes, so 16 lowers to 1, which is what
clang gives it, and its byval slot is 8-aligned like clang's.

With `own = false` the record's own DW_AT_alignment is not read, and the
answer is the members' and bases' alone (a nested record's own attribute still
counts, through its type): clang's "unadjusted" alignment, which AAPCS64 reads
for an argument (`aapcs64_record_abi`).
"""
_sysv_record_align(key::String, structs, seen::Set{String} = Set{String}(); own::Bool = true)::Int =
    record_memo(() -> _sysv_read_align(key, structs, seen, own), structs, own ? :align : :align_unadjusted, key)

function _sysv_read_align(key::String, structs, seen::Set{String}, own::Bool)
    info = structs[key]
    explicit = own ? _parse_num(get(info, "alignment", nothing)) : nothing
    explicit !== nothing && explicit > 0 && return explicit
    size = _sysv_record_size(info)
    is_union = get(info, "kind", "struct") == "union"
    placed = Tuple{Int,Int}[]                       # (byte offset, type alignment)
    al = 1
    for b in get(info, "base_classes", [])
        get(b, "empty", false) == true && continue     # 1-byte empty: alignment 1
        a = _sysv_type_align(String(get(b, "type", "")), "Any", 0, structs, seen)
        a === nothing && continue
        al = max(al, a)
        push!(placed, (something(_parse_num(get(b, "offset", 0)), 0), a))
    end
    for m in get(info, "members", [])
        ma = _parse_num(get(m, "alignment", nothing))
        ma === nothing || (al = max(al, ma))
        (haskey(m, "bit_size") || get(m, "empty", false) == true) && continue   # a bitfield's unit is placed by its type, which C does not check
        off = _parse_num(get(m, "offset", nothing))
        off === nothing && (is_union || continue; off = 0)
        a = _sysv_type_align(String(get(m, "c_type", "")), String(get(m, "julia_type", "Any")),
                             something(_parse_num(get(m, "size", 0)), 0), structs, seen)
        a === nothing && continue
        al = max(al, a)
        push!(placed, (off, a))
    end
    fits(a) = (size == 0 || size % a == 0) && all(((off, ta),) -> off % min(a, ta) == 0, placed)
    while al > 1 && !fits(al)
        al ÷= 2
    end
    return al
end

# Rule 4's merge of a field's class into an eightbyte's.
function _sysv_merge(acc::Symbol, field::Symbol)
    (acc == field || field == :none) && return acc
    field == :memory && return :memory
    acc == :none && return field
    (acc == :int || field == :int) && return :int
    (field in (:x87, :x87up) || acc in (:x87, :x87up)) && return :memory
    return :sse                       # SSE against SSEUP included

end

"""
    sysv_record_abi(key, structs; vectors = true) -> SysVRecordABI

How the record `structs[key]` crosses by value under x86-64 SysV; see the head
of this file for the rules. With `vectors` off, a SIMD vector member is read as
the array of lanes its `c_type` spells, which is how Julia's `ccall` classifies
the `NTuple` that stands in for it (`sysv_vector_misread`).
"""
sysv_record_abi(key::AbstractString, structs; vectors::Bool = true)::SysVRecordABI =
    record_memo(() -> _sysv_read_record_abi(String(key), structs, vectors), structs,
                vectors ? :sysv : :sysv_lanes, String(key))

function _sysv_read_record_abi(key::String, structs, vectors::Bool)
    info = structs[key]
    size = _sysv_record_size(info)
    align = _sysv_record_align(key, structs)
    size == 0 && return SysVRecordABI(:ignore, Symbol[], 0, align, "")
    if size > 16
        # A record that is one vector of its own size travels in a YMM or ZMM
        # register when the callee was built for AVX (`-mavx`, `-march=`), and
        # in memory otherwise, and the metadata does not say how the callee was
        # built. That holds at any depth of single-member records: clang passes
        # `struct { struct { v8f v; } in; }` as one `<8 x float>` under `-mavx`
        # too (`_sysv_sole_vector`; a one-level check missed it, 2026-11-01).
        sole = vectors ? _sysv_sole_vector(key, structs, size, Set{String}()) : nothing
        if sole !== nothing
            path, how = sole
            how === :vector && return SysVRecordABI(:unknown, Symbol[], size, align,
                "$path: a $size-byte SIMD vector, which SysV passes in a YMM or ZMM register when the " *
                "callee was compiled for AVX, and the metadata does not say whether it was")
            return SysVRecordABI(:unknown, Symbol[], size, align, "$path: $(_SYSV_VECTOR_REBUILD)")
        end
        return SysVRecordABI(:memory, Symbol[], size, align, "")
    end

    leaves = _SysVLeaf[]
    _sysv_record_leaves!(leaves, key, structs, 0, Set{String}([key]); vectors)
    lo = hi = :none
    vec_what = ""
    for lf in leaves
        lf.kind === :memory && return SysVRecordABI(:memory, Symbol[], size, align, "")
        lf.kind in (:unknown, :unstated) && return SysVRecordABI(lf.kind, Symbol[], size, align, lf.what)
        if !lf.bitfield && lf.bit % (8 * lf.align) != 0
            return SysVRecordABI(:memory, Symbol[], size, align, "")
        end
        lf.kind === :place && continue
        if lf.kind === :x87
            lo = _sysv_merge(lo, :x87)
            hi = _sysv_merge(hi, :x87up)
        elseif lf.kind === :vec16
            # Aligned to 16 in a record of at most 16 bytes: it is at offset 0.
            lo = _sysv_merge(lo, :sse)
            hi = _sysv_merge(hi, :sseup)
            vec_what = lf.what
        else
            lf.bits == 0 && continue
            c = lf.kind === :sse ? :sse : :int
            eb_lo = lf.bit ÷ 64
            eb_hi = (lf.bit + lf.bits - 1) ÷ 64
            eb_hi > 1 && return SysVRecordABI(:unknown, Symbol[], size, align,
                                              "$(lf.what) ends past the record's 16 bytes")
            eb_lo == 0 && (lo = _sysv_merge(lo, c))
            eb_hi == 1 && (hi = _sysv_merge(hi, c))
        end
        (lo === :memory || hi === :memory) && break
    end
    # Rule 5: the post-merger cleanup.
    hi === :memory && (lo = :memory)
    hi === :x87up && lo !== :x87 && (lo = :memory)
    # An SSEUP not above an SSE is an SSE of its own.
    hi === :sseup && lo !== :sse && (hi = :sse)
    # (SSE, SSEUP) survived the merge: the record IS one 16-byte vector, in
    # one SSE register, which no call statement states yet.
    (hi === :sseup && lo === :sse) && return SysVRecordABI(:unstated, Symbol[], size, align, vec_what)
    lo === :memory && return SysVRecordABI(:memory, Symbol[], size, align, "")
    lo === :x87 && return SysVRecordABI(:x87, Symbol[], size, align, "")
    (lo === :none && hi === :none) && return SysVRecordABI(:ignore, Symbol[], size, align, "")
    classes = Symbol[lo]
    hi in (:int, :sse) && push!(classes, hi)
    return SysVRecordABI(:regs, classes, size, align, "")
end

"""
    _sysv_sole_vector(key, structs, size, seen) -> (path, :vector | :unrecorded) | nothing

The record `key`, of `size` bytes, as nothing but one SIMD vector of that size:
its only placed member (statics have no offset) is such a vector, or is a
record that is one, through any depth of single-member records and single
bases. `:unrecorded` when that member is an array its metadata cannot tell
from a vector (`_sysv_vector_unrecorded`).
"""
function _sysv_sole_vector(key::String, structs, size::Int, seen::Set{String})
    key in seen && return nothing
    push!(seen, key)
    info = get(structs, key, nothing)
    info isa AbstractDict || return nothing
    placed = [m for m in get(info, "members", []) if _parse_num(get(m, "offset", nothing)) !== nothing]
    bases = get(info, "base_classes", [])
    if length(placed) == 1 && isempty(bases)
        m = only(placed)
        _parse_num(get(m, "offset", nothing)) == 0 || return nothing
        path = "$key.$(get(m, "name", ""))"
        _parse_num(get(m, "vector_size", nothing)) == size && return (path, :vector)
        (_sysv_vector_unrecorded(m) && _parse_num(get(m, "size", 0)) == size) && return (path, :unrecorded)
        inner = _sysv_record_of(String(get(m, "c_type", "")), structs)
        return inner === nothing ? nothing : _sysv_sole_vector(inner, structs, size, seen)
    elseif isempty(placed) && length(bases) == 1
        b = only(bases)
        something(_parse_num(get(b, "offset", 0)), 0) == 0 || return nothing
        inner = _sysv_record_of(String(get(b, "type", "")), structs)
        return inner === nothing ? nothing : _sysv_sole_vector(inner, structs, size, seen)
    end
    return nothing
end

# The table key a member or base type names when it is a record with a layout,
# else `nothing` (a pointer, an array, a scalar, a declared-only type).
function _sysv_record_of(t::AbstractString, structs)
    t = String(replace(_sysv_norm(t), r"^(?:struct|union|enum|class) " => ""))
    (isempty(t) || occursin(r"[*&(\[]", _outside_template_args(t))) && return nothing
    entry, k = _table_entry(t, structs)
    return entry === :layout ? String(k) : nothing
end

"""
    sysv_call_fact(abi::SysVRecordABI) -> String

The statement FunctionGen puts on a call for a record crossing, which
`buildCallShape` reads: `mem:<align>` (the byval or sret alignment, at least 8),
`regs:<class>[,<class>]` (`int`, `sse`, or `none` for a low eightbyte of
padding), or `ignore`. An `:x87` record is `mem:16` as an argument; as a return
it is a trap (`sysv_trap_reason`), never a statement. `:unknown` and
`:unstated` are traps too.
"""
function sysv_call_fact(abi::SysVRecordABI)::String
    abi.kind === :ignore && return "ignore"
    abi.kind in (:memory, :x87) && return "mem:$(max(abi.align, 8))"
    abi.kind === :regs && return "regs:" * join(string.(abi.classes), ",")
    throw(ArgumentError("a `$(abi.kind)` record crossing has no call statement: $(abi.reason)"))
end

"""
    sysv_statement(key, structs) -> String

What the thunk generator states on a call for the record `key` crossing by
value: `sysv_call_fact` of its class, or nothing (`""`) for a record whose
class cannot be read or stated. Such a record reaches emission only on a host
whose convention does not read the statement: SysV refuses it first
(`sysv_trap_reason`), and Win64 crosses it by size. Throwing here took every
thunk of a Win64 library with it (CI, 2026-10-25).
"""
function sysv_statement(key, structs)::String
    abi = sysv_record_abi(key, structs)
    return abi.kind in (:unknown, :unstated) ? "" : sysv_call_fact(abi)
end

"""
    sysv_trap_reason(key, structs; ret, abi = host_record_abi()) -> Union{String,Nothing}

Why the thunk generator refuses to pass (`ret = false`) or return (`ret = true`)
the record `key` by value under `abi`, or `nothing`. SysV refuses a record of
16 bytes or less whose class it cannot read from DWARF, one whose class no call
statement states (a 16-byte SIMD vector), and a `long double` record as a
return, which C leaves in st0 where no thunk reads. Win64 crosses a record by
size alone, so it refuses nothing here. `:aapcs64` is `aapcs64_trap_reason`
(AAPCS64RecordABI.jl): the one dispatcher every caller asks, whatever the host.
"""
function sysv_trap_reason(key, structs; ret::Bool, abi::Symbol = host_record_abi())
    abi === :win64 && return nothing
    abi === :aapcs64 && return aapcs64_trap_reason(key, structs; ret)
    abi === :sysv || throw(ArgumentError("unknown record ABI `$abi`; expected :sysv, :win64 or :aapcs64"))
    (key === nothing || !haskey(structs, key)) && return nothing
    v = sysv_record_abi(key, structs)
    v.kind === :unknown &&
        return "whose SysV class cannot be read from DWARF ($(v.reason))"
    v.kind === :unstated &&
        return "which a thunk cannot pass the way SysV does ($(v.reason))"
    ret && v.kind === :x87 &&
        return "which SysV returns on the x87 stack (st0), where a thunk does not look: " *
               "the record is one `long double`"
    return nothing
end

"""
    sysv_vector_misread(key, structs) -> Union{String,Nothing}

Why a Tier-3 `ccall` would pass or return the record `key` in the wrong place
under SysV because it holds a SIMD vector, or `nothing`. The Julia type that
stands in for a vector is the `NTuple` of its lanes, and Julia's `ccall`
classifies that lane by lane, which is `sysv_record_abi` with `vectors` off. C
classifies the vector by its size. Where the two answers differ in kind or in
register classes, the call reads or writes the wrong registers: `{<4 x float>}`
in XMM0 and XMM1 where C uses XMM0 alone, `{<1 x float>}` in XMM0 where C uses
RDI. A record holding no vector, or one whose vectors classify as their lanes
do (`<2 x float>`), gives `nothing`. Alignment is not compared: a MEMORY-class
record's slot is decided from the compiler's own `byval` alignment
(GeneratorC's `_c_byval_param_shape`).
"""
function sysv_vector_misread(key, structs)::Union{String,Nothing}
    (key === nothing || !haskey(structs, key)) && return nothing
    holds_vector(key, structs) || return nothing
    c = sysv_record_abi(key, structs)
    j = sysv_record_abi(key, structs; vectors = false)
    (c.kind === j.kind && c.classes == j.classes) && return nothing
    c.kind === :unknown && return "whose SysV class this metadata does not settle ($(c.reason))"
    return "which holds a SIMD vector: C passes it $(_sysv_where(c)), and a ccall of the " *
           "Julia type standing in for it $(_sysv_where(j))"
end

# Whether the record `key` holds a SIMD vector by value at any depth: a member
# with `vector_size`, one that may be a vector its metadata does not mark
# (`_sysv_vector_unrecorded`), or a base or member record (an array of records
# holds its element) that holds one.
function _sysv_holds_vector(key::String, structs, seen::Set{String})::Bool
    key in seen && return false
    push!(seen, key)
    info = structs[key]
    info isa AbstractDict || return false
    held(t) = begin
        t = String(replace(_sysv_norm(t), r"^(?:struct|union|enum|class) " => ""))
        entry, k = _table_entry(String(replace(t, r"(?:\s*\[\d*\])+$" => "")), structs)
        entry === :layout && _sysv_holds_vector(k, structs, seen)
    end
    for m in get(info, "members", [])
        (get(m, "vector_size", nothing) !== nothing || _sysv_vector_unrecorded(m)) && return true
        held(String(get(m, "c_type", ""))) && return true
    end
    return any(b -> held(String(get(b, "type", ""))), get(info, "base_classes", []))
end

# Where a SysV verdict puts a record, in words.
function _sysv_where(v::SysVRecordABI)::String
    v.kind === :regs && return "in registers (" *
        join((c === :int ? "INTEGER" : c === :sse ? "SSE" : "padding" for c in v.classes), ", ") * ")"
    v.kind === :memory && return "in memory"
    v.kind === :ignore && return "nowhere"
    v.kind === :x87 && return "on the x87 stack"
    return "in a way RepliBuild cannot reproduce ($(v.reason))"
end
