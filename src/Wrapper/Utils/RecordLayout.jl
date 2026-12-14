# Wrapper/Utils/RecordLayout.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# A record's natural layout and alignment: `_record_natural_layout`,
# `_record_storage_align`, `_over_aligned_chunk`, `_is_struct_unsafe`.

# =============================================================================
# DISPATCH LOGIC HELPERS
# =============================================================================

"""
    _record_natural_layout(info, dwarf_structs; best_dwarf_key) -> Bool | nothing

Whether a record's DWARF layout is the one natural alignment gives, which is
the layout a Julia `struct` of the same member types has. In offset order each
member sits at the first offset after the previous member that is a multiple of
its type's alignment, and the record's size is the members' end rounded up to
the largest of those alignments. `__attribute__((packed))`, `#pragma pack` and
an explicit `aligned` break that, and so does a member record that is not
natural itself, at any depth.

Alignment is the member type's, never its size (`_c_scalar_layout`,
`_c_member_record`): an array's element type, a nested record's own members, an
enum's underlying integer. Taking a member's size as its alignment, capped at 8,
called `{ char; short[3]; }` and `{ float; Vec2; float; }` packed, and it never
looked inside a record two levels down.

A union, a record with a bitfield, or a record that holds either is not
natural: a Julia struct of fields has no overlapping fields and no bitfields,
so none reproduces them. Members without an offset (C++ static data members,
the `__clang_vtable` placeholder) take no storage here and are skipped. An
empty record is natural. `nothing` when some member type cannot be measured.

C's `is_c_lto_safe` and C++'s `_is_struct_unsafe` both ask this, so the two
generators get one answer.
"""
function _record_natural_layout(info, dwarf_structs;
                                best_dwarf_key::Dict{String,String} = Dict{String,String}())
    a = _natural_record_align(info, dwarf_structs, best_dwarf_key, Set{String}())
    return a === nothing ? nothing : a !== false
end

# The alignment of a record whose layout is natural; `false` when it is not,
# `nothing` when some member cannot be measured.
function _natural_record_align(info, dwarf_structs, best_dwarf_key::Dict{String,String},
                               seen::Set{String})
    get(info, "kind", "struct") == "union" && return false
    placed = Tuple{Int,Any}[]
    for m in get(info, "members", [])
        haskey(m, "bit_size") && return false
        raw = get(m, "offset", nothing)
        raw === nothing && continue
        push!(placed, (_parse_int_or_hex(raw), m))
    end
    isempty(placed) && return 1
    sort!(placed; by = first)
    cur = 0
    maxal = 1
    for (off, m) in placed
        lay = _natural_member_layout(m, dwarf_structs, best_dwarf_key, seen)
        lay isa Tuple || return lay
        (sz, al) = lay
        cur = _align_up(cur, al)
        off == cur || return false
        cur += sz
        maxal = max(maxal, al)
    end
    return _align_up(cur, maxal) == _parse_dwarf_size(info) ? maxal : false
end

# (size, alignment) of one member as natural layout places it, `false` when it
# is a union or a record that is not natural, `nothing` when it cannot be
# measured.
function _natural_member_layout(m, dwarf_structs, best_dwarf_key::Dict{String,String},
                                seen::Set{String})
    jt, ct, sz = get(m, "julia_type", "Any"), get(m, "c_type", ""), get(m, "size", 0)
    jt isa AbstractString || (jt = "Any")
    ct isa AbstractString || (ct = "")
    ct = String(strip(replace(ct, r"\b(?:const|volatile)\b" => "")))
    return _natural_type_layout(String(jt), ct, sz isa Integer ? Int(sz) : 0,
                                dwarf_structs, best_dwarf_key, seen)
end

function _natural_type_layout(jt::String, ct::String, size::Int, dwarf_structs,
                              best_dwarf_key::Dict{String,String}, seen::Set{String})
    # A pointer is never an aggregate; `long double` is spelled as an NTuple.
    if endswith(ct, "*") || endswith(ct, "&") || startswith(jt, "Ptr{") || jt == "Cstring" ||
       ct == "long double"
        return _c_scalar_layout(jt, ct, size, dwarf_structs)
    end
    nt = match(r"^NTuple\{(\d+),\s*(.+)\}$", jt)
    if nt !== nothing
        n = parse(Int, nt.captures[1])
        ejt = String(strip(nt.captures[2]))
        # `short[2][3]` is two `short[3]`: the element drops the first extent.
        ect = String(strip(replace(ct, r"\[\d*\]" => ""; count = 1)))
        el = _natural_type_layout(ejt, ect, (n > 0 && size > 0) ? size ÷ n : 0,
                                  dwarf_structs, best_dwarf_key, seen)
        el isa Tuple || return el
        return (n * el[1], el[2])
    end
    rec = _c_member_record(jt, ct, dwarf_structs, best_dwarf_key)
    if rec !== nothing
        key, rinfo = rec
        key in seen && return nothing          # a record cannot contain itself by value
        push!(seen, key)
        a = _natural_record_align(rinfo, dwarf_structs, best_dwarf_key, seen)
        delete!(seen, key)
        a isa Int || return a
        return (_parse_dwarf_size(rinfo), a)
    end
    return _c_scalar_layout(jt, ct, size, dwarf_structs)
end

"""
    _parse_int_or_hex(raw) -> Int

Parse a value that may be decimal, hex (0x…), or a non-string number.
Returns 0 on failure.
"""
function _parse_int_or_hex(raw)::Int
    s = raw isa String ? raw : string(raw)
    try
        (startswith(s, "0x") || startswith(s, "0X")) ? parse(Int, s[3:end], base=16) : parse(Int, s)
    catch
        0
    end
end

"""
    _parse_dwarf_size(s_info) -> Int

Parse byte_size from a DWARF struct info dict, handling both decimal and hex.
"""
function _parse_dwarf_size(s_info)::Int
    _parse_int_or_hex(get(s_info, "byte_size", "0"))
end

# Memoization cache for _is_struct_unsafe. Within a single wrap_introspective
# call the same `s_info` Dict is queried many times (once per function param
# and once per return). Keyed by object identity so we don't pay the cost of
# hashing nested Dicts. Bounded by the number of structs in DWARF, dropped
# when those Dicts go out of scope.
const _STRUCT_UNSAFE_CACHE = IdDict{Any,Bool}()

"""
    _record_storage_align(info, dwarf_structs; best_dwarf_key) -> Int

The alignment C requires of a record when it is 16 bytes or more
(`AlignedRecords.STORAGE_ALIGN`), else 0. Such a record is the wrapper's to
place: above 16 no storage Julia makes is aligned to it, and at 16 Julia's
own storage is (a `Ref`, an array, a heap object), but a field of another
struct is placed at the struct's Julia alignment, which may be 8 or 1. The
wrapper declares it to `RepliBuild.AlignedRecords` ([`_over_aligned_chunk`](@ref)
decides which): an address of one that is not aligned is refused before the
library is called, and above 16 its `Ref` is storage at that alignment. One
answer for both generators.

What counts is what DWARF states and what a member's type measures:
`DW_AT_alignment` on the record (`alignas`, `__attribute__((aligned))`), on a
member (an `alignas` member, an over-aligned typedef, a SIMD vector), the
alignment of a scalar member (`long double` and `__int128` are 16), and the
same of every record it holds by value at any depth (in an array too) and of
every base class, which C++ aligns the derived class to and DWARF does not
repeat on it. A member whose type cannot be measured adds nothing.
`_c_record_align` stands in for one with the largest power of two that
divides the record's size, which is safe for a return buffer and wrong here:
it would call a 576-byte record 64-aligned, and the wrapper would then refuse
the library's own pointers to it, which are aligned to what C really asks.
Below 16 nothing is declared: no instruction a compiler emits for an ordinary
access faults on an address misaligned for one (atomics aside).
"""
function _record_storage_align(info, dwarf_structs;
                               best_dwarf_key::Dict{String,String} = Dict{String,String}())
    info isa AbstractDict || return 0
    a = _stated_record_align(info, dwarf_structs, best_dwarf_key, Set{String}())
    return a >= AlignedRecords.STORAGE_ALIGN ? a : 0
end

function _stated_record_align(info, dwarf_structs, best_dwarf_key, seen::Set{String})
    al = _c_explicit_align(get(info, "alignment", nothing))
    for m in get(info, "members", [])
        m isa AbstractDict || continue
        # A C++ static data member or the `__clang_vtable` placeholder takes no
        # storage (`_c_record_align` skips them the same way).
        (get(m, "offset", nothing) === nothing && !haskey(m, "bit_size") &&
         !haskey(m, "data_bit_offset")) && continue
        al = max(al, _c_explicit_align(get(m, "alignment", nothing)))
        jt, ct = get(m, "julia_type", "Any"), get(m, "c_type", "")
        jt isa AbstractString || (jt = "Any")
        ct isa AbstractString || (ct = "")
        jt, ct = String(jt), String(strip(replace(ct, r"\b(?:const|volatile)\b" => "")))
        sz = get(m, "size", 0)
        sz = sz isa Integer ? Int(sz) : 0
        # An array's element: `NTuple{N, X}` and `X[N]`, at any rank.
        while (nt = match(r"^NTuple\{(\d+),\s*(.+)\}$", jt)) !== nothing
            n = parse(Int, nt.captures[1])
            jt = String(strip(nt.captures[2]))
            ct = String(strip(replace(ct, r"\[\d*\]" => ""; count = 1)))
            sz = (n > 0 && sz > 0) ? sz ÷ n : 0
        end
        rec = _member_record(jt, ct, dwarf_structs, best_dwarf_key)
        al = max(al, if rec !== nothing
            _held_record_align(rec, dwarf_structs, best_dwarf_key, seen)
        else
            something(_c_scalar_align(jt, ct, sz, dwarf_structs), 1)
        end)
    end
    for b in get(info, "base_classes", [])
        b isa AbstractDict || continue
        t = String(replace(String(get(b, "type", "")), r"^(?:class|struct)\s+" => ""))
        isempty(t) && continue
        rec = _c_member_record(t, t, dwarf_structs, best_dwarf_key)
        rec === nothing || (al = max(al, _held_record_align(rec, dwarf_structs, best_dwarf_key, seen)))
    end
    return al
end

# The record a member holds by value. A C spelling that is a record of the
# library is that record before any scalar table is asked: Bullet has its own
# `struct Int128` (two `uint64_t`, aligned 8), and a member of it is spelled
# `Int128`, which `_c_member_record` reads as Julia's 16-aligned integer. (A
# wrap's name screen moves such a record to `c_Int128` first; this does not
# rely on that.)
function _member_record(jt::String, ct::String, dwarf_structs, best_dwarf_key)
    info = get(dwarf_structs, ct, nothing)
    (info isa AbstractDict && haskey(info, "members")) && return (ct, info)
    return _c_member_record(jt, ct, dwarf_structs, best_dwarf_key)
end

function _held_record_align((key, rinfo), dwarf_structs, best_dwarf_key, seen::Set{String})
    key in seen && return 1                 # a record cannot hold itself by value
    push!(seen, key)
    a = _stated_record_align(rinfo, dwarf_structs, best_dwarf_key, seen)
    delete!(seen, key)
    return a
end

"""
    _julia_aligned_16(struct_text) -> Set{String}

The structs `struct_text` defines that Julia itself aligns to 16: one with a
field of a type Julia aligns so (`Int128`, `UInt128`, an `NTuple` of them),
or of a struct of the text that is one. Read off the field lines as the
generators write them. A struct not shown to be one counts as aligned less,
which can only declare it when it did not need to be.
"""
function _julia_aligned_16(struct_text::AbstractString)
    fields = Dict{String,Vector{String}}()
    for m in eachmatch(r"^struct ([A-Za-z_][A-Za-z0-9_]*)\n((?:    [^\n]*\n)*?)end$"m, struct_text)
        ts = String[]
        for line in eachsplit(String(m.captures[2]), '\n'; keepempty = false)
            fm = match(r"^    [A-Za-z_][A-Za-z0-9_!]*::(\S.*)$", line)
            fm === nothing || push!(ts, String(strip(fm.captures[1])))
        end
        fields[String(m.captures[1])] = ts
    end
    aligned = Set{String}()
    function sixteen(t)
        nt = match(r"^NTuple\{\d+,\s*(.+)\}$", t)
        nt === nothing || (t = String(strip(nt.captures[1])))
        return t in ("Int128", "UInt128") || t in aligned
    end
    changed = true
    while changed
        changed = false
        for (n, ts) in fields
            (n in aligned || !any(sixteen, ts)) && continue
            push!(aligned, n)
            changed = true
        end
    end
    return aligned
end

"""
    _over_aligned_chunk(over_aligned, struct_text) -> String

The wrapper's declarations of the records whose alignment Julia's placement
does not give, one `RepliBuild.AlignedRecords.@over_aligned <name>
<alignment>` line each, sorted by name, after every struct definition; ""
when there is none, so a wrapper with no such record is byte for byte what
it was. `over_aligned` is what the struct loop found
([`_record_storage_align`](@ref), keyed by the Julia name of the DWARF key
the loop emitted).

  * Above 16: every record `struct_text` defines with fields (`struct`, a
    byte blob, a `mutable struct` of its bytes). No storage Julia makes is
    aligned so.
  * At 16: a `struct` or a byte blob whose Julia struct is aligned less
    ([`_julia_aligned_16`](@ref)). Julia's own storage of it is at 16 (a
    `Ref`, an array element, a heap object), but a field of a struct of the
    caller's is placed at the Julia struct's alignment, 8 bytes past a
    multiple of 16 or worse. A `mutable struct` is a heap object of its own,
    and Julia places it at 16.

Never a placeholder, an owning type or a type another library owns: that
library's wrapper declared it, and a second declaration would define its
methods twice.
"""
function _over_aligned_chunk(over_aligned::AbstractDict, struct_text::AbstractString)
    isempty(over_aligned) && return ""
    kinds = _emitted_type_kinds(struct_text)
    sixteen = any(==(AlignedRecords.STORAGE_ALIGN), values(over_aligned)) ?
              _julia_aligned_16(struct_text) : Set{String}()
    declared(n) = (a = over_aligned[n]; k = get(kinds, n, "");
                   a > AlignedRecords.STORAGE_ALIGN ? k in ("struct", "blob", "mutable") :
                   (k == "blob" || (k == "struct" && !(n in sixteen))))
    names = sort!([n for n in keys(over_aligned) if declared(n)])
    isempty(names) && return ""
    io = IOBuffer()
    println(io, "# Records whose alignment Julia does not give where it places them: an address")
    println(io, "# of one that is not aligned is refused before the library is called, and a")
    println(io, "# `Ref(x)` of one aligned above 16 bytes is storage at its alignment")
    println(io, "# (`RepliBuild.AlignedRecords`).")
    for n in names
        println(io, "RepliBuild.AlignedRecords.@over_aligned ", n, " ", over_aligned[n])
    end
    println(io)
    return String(take!(io))
end

"""
    _is_struct_unsafe(s_info, dwarf_structs) -> Bool

Check if a struct type is unsafe for ccall (should route to MLIR).
Uses all available DWARF metadata: size, alignment, packing, polymorphism,
inheritance, and member types.
"""
function _is_struct_unsafe(s_info, dwarf_structs)::Bool
    # Only cache top-level queries (those that pass a non-empty dwarf_structs).
    # The recursive nested check at the bottom of this function passes an empty
    # dict to avoid cycles; caching those would produce wrong results when the
    # same struct is queried at the top level later.
    is_top_level = !isempty(dwarf_structs)
    if is_top_level
        cached = get(_STRUCT_UNSAFE_CACHE, s_info, nothing)
        cached !== nothing && return cached
    end
    result = _is_struct_unsafe_impl(s_info, dwarf_structs)
    is_top_level && (_STRUCT_UNSAFE_CACHE[s_info] = result)
    return result
end

function _is_struct_unsafe_impl(s_info, dwarf_structs)::Bool
    members = get(s_info, "members", [])

    # Not a natural layout (packed, `#pragma pack`, an explicit alignment, a
    # bitfield or union anywhere inside, or a member it cannot measure): no
    # Julia struct of these fields reproduces it. `_record_natural_layout`
    # walks every nested record itself, so it is asked at the top level only;
    # the nested calls below get no table to look types up in.
    if !isempty(dwarf_structs) && _record_natural_layout(s_info, dwarf_structs) !== true
        return true
    end

    # Over-aligned: C aligns the record above 8, so its hidden return buffer
    # and its by-value stack slot are aligned past what ccall gives the Julia
    # type standing in for it. The alignment is the record's own, any member's
    # `alignas`, and any nested record's, at any depth (`_c_record_align`, the
    # one derivation GeneratorC's sret buffer uses): `alignas` on a member puts
    # DW_AT_alignment on that member only, so a record over-aligned that way,
    # or one holding such a record, names no alignment of its own and has a
    # natural layout. Read only its own, such a record went to ccall and was
    # read from the wrong stack slot (2026-11-10). The nested calls below get
    # no table, so they keep the record's own alignment.
    alignment = if !isempty(dwarf_structs)
        _c_record_align(s_info, dwarf_structs)
    else
        _c_explicit_align(get(s_info, "alignment", nothing))
    end
    if alignment > 8
        return true
    end

    # Union: layout is overlapping, ccall can't handle by-value unions
    if get(s_info, "kind", "struct") == "union"
        return true
    end

    # Polymorphic: has vtable pointer, non-trivial copy/move semantics
    if get(s_info, "is_polymorphic", false) == true
        return true
    end

    # Inherits from another class: likely non-trivial layout (vptr, padding)
    base_classes = get(s_info, "base_classes", [])
    if !isempty(base_classes)
        return true
    end

    # Class keyword: C++ class defaults to private members, often non-POD.
    # Only flag if it also has members (empty tag classes are safe).
    if get(s_info, "kind", "struct") == "class" && !isempty(members)
        return true
    end

    # Member contains a nested struct that is itself unsafe
    for m in members
        m_type = strip(replace(get(m, "c_type", ""), r"\bconst\b" => ""))
        # Skip pointers and references — those are just addresses
        if endswith(m_type, "*") || endswith(m_type, "&") || contains(m_type, "*")
            continue
        end
        if haskey(dwarf_structs, m_type)
            nested = dwarf_structs[m_type]
            # Recursive check (one level deep to avoid cycles)
            if _is_struct_unsafe(nested, Dict{String,Any}())
                return true
            end
        end
    end

    return false
end

"""
Canonical set of C/C++ primitive type names that are safe for ccall.
Used by `is_ccall_safe()` to distinguish primitives from struct types
without fragile substring matching (e.g. `contains(ret_type, "int")`
would match "Point").
"""
const _CCALL_SAFE_PRIMITIVES = Set([
    "void", "int", "unsigned int", "signed int",
    "char", "unsigned char", "signed char",
    "short", "unsigned short", "short int",
    "long", "unsigned long", "long int", "long long", "unsigned long long",
    "float", "double",
    "bool", "_Bool",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t", "wchar_t",
])

"""
    _is_primitive_type(c_type::AbstractString) -> Bool

Check if a C type string (after stripping const/volatile/whitespace) is a
known primitive. Uses `_CCALL_SAFE_PRIMITIVES` set for O(1) lookup.
"""
function _is_primitive_type(c_type::AbstractString)::Bool
    cleaned = strip(replace(c_type, r"\b(const|volatile|restrict)\b" => ""))
    cleaned = strip(replace(cleaned, r"\s+" => " "))
    return cleaned in _CCALL_SAFE_PRIMITIVES
end

# is_ccall_safe() is defined in Wrapper/DispatchLogic.jl (included after TypesCpp.jl
# to have access to is_stl_container_type)
