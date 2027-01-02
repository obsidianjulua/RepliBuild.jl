# Julia-side (size, alignment) of primitive field types, used to reproduce C
# struct layouts exactly. Julia lays out isbits struct fields with natural
# alignment — identical to the C rules for these types on x86_64 SysV.
const _C_LONG_SA = let n = sizeof(Clong); (n, n) end
const _C_WCHAR_SA = let n = sizeof(Cwchar_t); (n, n) end
const _C_PRIM_FIELD_LAYOUT = Dict{String,Tuple{Int,Int}}(
    "Cchar" => (1, 1), "Cuchar" => (1, 1), "Int8" => (1, 1), "UInt8" => (1, 1), "Bool" => (1, 1),
    "Cshort" => (2, 2), "Cushort" => (2, 2), "Int16" => (2, 2), "UInt16" => (2, 2),
    "Cint" => (4, 4), "Cuint" => (4, 4), "Int32" => (4, 4), "UInt32" => (4, 4),
    "Cfloat" => (4, 4), "Float32" => (4, 4), "Cwchar_t" => _C_WCHAR_SA,
    "Clong" => _C_LONG_SA, "Culong" => _C_LONG_SA, "Clonglong" => (8, 8), "Culonglong" => (8, 8),
    "Int64" => (8, 8), "UInt64" => (8, 8), "Cdouble" => (8, 8), "Float64" => (8, 8),
    "Int128" => (16, 16), "UInt128" => (16, 16),
    "ComplexF32" => (8, 4), "ComplexF64" => (16, 8),
    "Csize_t" => (8, 8), "Cssize_t" => (8, 8), "Cptrdiff_t" => (8, 8),
    "Cintptr_t" => (8, 8), "Cuintptr_t" => (8, 8), "Cstring" => (8, 8),
)

_align_up(x::Int, a::Int) = a <= 1 ? x : (x + a - 1) & ~(a - 1)

# Julia field type + (size, align) for one struct member, or `nothing` when the
# member cannot be typed with exactly known layout. Struct-typed members are
# only accepted once the member's own struct has been emitted with verified
# named fields (`resolved_layouts`, topological emission order guarantees the
# member type is processed first).
function _field_layout(jt::String, ct::String,
                       resolved_layouts::Dict{String,Tuple{Int,Int}},
                       enum_layouts::Dict{String,Tuple{Int,Int}})
    # Pointers (incl. function pointers): 8/8 regardless of pointee
    if endswith(ct, "*") || endswith(ct, "&")
        return (startswith(jt, "Ptr{") || jt == "Cstring") ? (jt, 8, 8) : ("Ptr{Cvoid}", 8, 8)
    end
    startswith(jt, "Ptr{") && return (jt, 8, 8)
    if haskey(_C_PRIM_FIELD_LAYOUT, jt)
        sz, al = _C_PRIM_FIELD_LAYOUT[jt]
        return (jt, sz, al)
    end
    nt = match(r"^NTuple\{(\d+),\s*(.+)\}$", jt)
    if nt !== nothing
        n = parse(Int, nt.captures[1])
        elem = String(strip(nt.captures[2]))
        if haskey(_C_PRIM_FIELD_LAYOUT, elem)
            esz, eal = _C_PRIM_FIELD_LAYOUT[elem]
            return (jt, n * esz, eal)
        end
        # An enum is its integer, in an array as alone (below): left out here,
        # `sh_reg r[6]` had no layout and turned its record, and every record
        # holding that one, into bytes (the Hub's capstone, 2026-12-31).
        let en = _sanitize_c_type_name(elem)
            if haskey(enum_layouts, en)
                esz, eal = enum_layouts[en]
                return ("NTuple{$n, $en}", n * esz, eal)
            end
        end
        # `Later *slots[4]` is `NTuple{4, Ptr{Later}}`. The pointee's identity
        # does not change the width, and naming it here demands Later exist
        # before this struct — a mutual pointer cycle cannot be ordered.
        if startswith(elem, "Ptr{") || elem == "Cstring"
            return ("NTuple{$n, Ptr{Cvoid}}", n * 8, 8)
        end
        es = _sanitize_c_type_name(elem)
        if haskey(resolved_layouts, es)
            esz, eal = resolved_layouts[es]
            return ("NTuple{$n, $es}", n * esz, eal)
        end
        return nothing
    end
    base = _sanitize_c_type_name(jt == "Any" ? ct : jt)
    if haskey(enum_layouts, base)
        esz, eal = enum_layouts[base]
        return (base, esz, eal)
    end
    if haskey(resolved_layouts, base)
        ssz, sal = resolved_layouts[base]
        return (base, ssz, sal)
    end
    return nothing
end

"""
    _resolve_exact_layout(members, byte_size, resolved_layouts, enum_layouts)

Type every struct member with a Julia field type of exactly known size and
alignment, then prove that the emitter's layout (explicit align-1 `_pad_N`
fields filling DWARF offset gaps + Julia natural field alignment) reproduces
every DWARF member offset and the DWARF total size. On success returns
`(members′, max_align)` with `julia_type`/`size` rewritten; on any doubt
returns `nothing` and the caller keeps the opaque byte blob — exact or
opaque, never approximate.
"""
function _resolve_exact_layout(members::Vector, byte_size::Int,
                               resolved_layouts::Dict{String,Tuple{Int,Int}},
                               enum_layouts::Dict{String,Tuple{Int,Int}})
    byte_size <= 0 && return nothing
    isempty(members) && return nothing
    plans = Tuple{Any,String,Int,Int,Int}[]   # (member, ftype, fsize, falign, offset)
    for m in members
        haskey(m, "bit_size") && return nothing   # bitfields use the accessor path
        off_raw = get(m, "offset", nothing)
        off_raw === nothing && return nothing
        off = _parse_int_or_hex(off_raw)
        jt = String(get(m, "julia_type", "Any"))
        ct = String(strip(replace(String(get(m, "c_type", "")), r"\bconst\b" => "")))
        lay = _field_layout(jt, ct, resolved_layouts, enum_layouts)
        lay === nothing && return nothing
        push!(plans, (m, lay[1], lay[2], lay[3], off))
    end
    sort!(plans, by = p -> p[5])
    cur = 0
    maxal = 1
    for (_, _, fsize, falign, off) in plans
        off < cur && return nothing               # overlapping members (union-like)
        cur = max(cur, off)                       # explicit pad bytes (align 1)
        _align_up(cur, falign) == off || return nothing
        cur = off + fsize
        maxal = max(maxal, falign)
    end
    cur > byte_size && return nothing
    # Trailing pad bytes are align-1; Julia then rounds the struct size to maxal,
    # which must land exactly on the DWARF size.
    _align_up(byte_size, maxal) == byte_size || return nothing
    members′ = Vector{Any}(undef, length(plans))
    for (i, (m, ftype, fsize, _, _)) in enumerate(plans)
        m2 = copy(m)
        m2["julia_type"] = ftype
        m2["size"] = fsize
        members′[i] = m2
    end
    return (members′, maxal)
end

"""
    _dwarf_member_align(jt, ct, dwarf_structs, best_dwarf_key, enum_layouts, seen) -> Int | nothing
    _dwarf_aggregate_align(jname, dwarf_structs, best_dwarf_key, enum_layouts, seen) -> Int | nothing

Alignment of a DWARF-described type, derived structurally from its members.

`_field_layout` can only answer for types whose Julia field type already exists
— primitives, pointers, enums, and aggregates emitted with verified layout. An
anonymous union needs its alignment BEFORE any of that: the alignment is what
picks the storage type of the opaque region that stands in for it, and its
members may themselves be unemitted anonymous aggregates or bitfields.

Aggregates take the max over their members; a bitfield contributes the
alignment of its declared base type. `nothing` on any unknown leaf or on a
by-value cycle — an alignment that cannot be proven is never guessed.
"""
function _dwarf_member_align(jt::String, ct::String, dwarf_structs,
                             best_dwarf_key::Dict{String,String},
                             enum_layouts::Dict{String,Tuple{Int,Int}},
                             seen::Set{String}=Set{String}())
    ctc = String(strip(replace(ct, r"\bconst\b" => "")))
    (endswith(ctc, "*") || endswith(ctc, "&") || startswith(jt, "Ptr{") || jt == "Cstring") && return 8
    haskey(_C_PRIM_FIELD_LAYOUT, jt) && return _C_PRIM_FIELD_LAYOUT[jt][2]
    nt = match(r"^NTuple\{(\d+),\s*(.+)\}$", jt)
    if nt !== nothing
        elem = String(strip(nt.captures[2]))
        haskey(_C_PRIM_FIELD_LAYOUT, elem) && return _C_PRIM_FIELD_LAYOUT[elem][2]
        let en = _sanitize_c_type_name(elem)
            haskey(enum_layouts, en) && return enum_layouts[en][2]
        end
        return _dwarf_aggregate_align(_sanitize_c_type_name(elem), dwarf_structs,
                                      best_dwarf_key, enum_layouts, seen)
    end
    base = _sanitize_c_type_name(jt == "Any" ? ctc : jt)
    haskey(enum_layouts, base) && return enum_layouts[base][2]
    return _dwarf_aggregate_align(base, dwarf_structs, best_dwarf_key, enum_layouts, seen)
end

# DWARF entry for an aggregate addressed by its sanitized Julia name.
function _lookup_dwarf_agg(jname::String, dwarf_structs, best_dwarf_key::Dict{String,String})
    isempty(jname) && return nothing
    key = get(best_dwarf_key, jname, nothing)
    if key !== nothing && haskey(dwarf_structs, key)
        return dwarf_structs[key]
    elseif haskey(dwarf_structs, jname)
        return dwarf_structs[jname]
    end
    # Of several keys that sanitize to `jname`, the smallest: the first one met
    # was the first in the Dict's order, which changes with the Julia release.
    hit = nothing
    for sk in keys(dwarf_structs)
        k = String(sk)
        _sanitize_c_type_name(k) == jname && (hit === nothing || k < hit) && (hit = k)
    end
    return hit === nothing ? nothing : dwarf_structs[hit]
end

"""
    _exposed_member_names(jname, dwarf_structs, best_dwarf_key) -> Vector{String}

Names an aggregate exposes through `getproperty`: its own members, plus — for
each C11 anonymous member — the names that member's own type exposes, because C
injects an anonymous member's names into the enclosing scope (`n.x`, not
`n._anon1.x`): `_exposed_members`' answer. Each level only
needs its immediate injections, since the level below emits its own.
"""
function _exposed_member_names(jname::String, dwarf_structs,
                               best_dwarf_key::Dict{String,String})
    lookup = m -> _member_definition(m, dwarf_structs, best_dwarf_key)
    return String[n for (n, _) in _exposed_members(_lookup_dwarf_agg(jname, dwarf_structs, best_dwarf_key), lookup)]
end

# The definition of a member's type (`_exposed_members`).
function _member_definition(m, dwarf_structs, best_dwarf_key::Dict{String,String})
    t = _sanitize_c_type_name(String(get(m, "julia_type", "")))
    isempty(t) && (t = _sanitize_c_type_name(String(get(m, "c_type", ""))))
    return _lookup_dwarf_agg(t, dwarf_structs, best_dwarf_key)
end

function _dwarf_aggregate_align(jname::String, dwarf_structs,
                                best_dwarf_key::Dict{String,String},
                                enum_layouts::Dict{String,Tuple{Int,Int}},
                                seen::Set{String}=Set{String}())
    isempty(jname) && return nothing
    jname in seen && return nothing          # a type cannot contain itself by value
    info = _lookup_dwarf_agg(jname, dwarf_structs, best_dwarf_key)
    info === nothing && return nothing
    ms = get(info, "members", [])
    isempty(ms) && return nothing
    push!(seen, jname)
    al = 1
    for m in ms
        a = _dwarf_member_align(String(get(m, "julia_type", "Any")),
                                String(get(m, "c_type", "")),
                                dwarf_structs, best_dwarf_key, enum_layouts, seen)
        if a === nothing
            delete!(seen, jname)
            return nothing
        end
        al = max(al, a)
    end
    delete!(seen, jname)
    return al
end

"""
    _holds_enum_array(info, dwarf_structs, best_dwarf_key, enum_layouts) -> Bool

Whether a record has a member that is an array of an enum, or holds by value at
any depth a record that does. Up to 5.1.0 no such record was a struct of fields
(`_field_layout` had no layout for the array), so one that is now keeps what the
wrapper gave it as bytes: `setproperty`, `setproperties`, `_data`, and a
constructor from its bytes.
"""
function _holds_enum_array(info, dwarf_structs, best_dwarf_key::Dict{String,String},
                           enum_layouts::Dict{String,Tuple{Int,Int}}, seen::Set{String}=Set{String}())::Bool
    for m in get(info, "members", [])
        haskey(m, "bit_size") && continue
        jt = String(get(m, "julia_type", "Any"))
        (startswith(jt, "Ptr{") || haskey(_C_PRIM_FIELD_LAYOUT, jt)) && continue
        arr = _array_type_parts(jt)
        t = _sanitize_c_type_name(arr === nothing ? jt : arr[2])
        haskey(enum_layouts, t) && (arr === nothing ? continue : return true)
        (isempty(t) || t in seen) && continue
        push!(seen, t)
        inner = _lookup_dwarf_agg(t, dwarf_structs, best_dwarf_key)
        inner === nothing || !_holds_enum_array(inner, dwarf_structs, best_dwarf_key, enum_layouts, seen) ||
            return true
    end
    return false
end

# =============================================================================
# BY-VALUE RECORD CLASSIFICATION (Tier 3 ccall)
# =============================================================================

"""
    _c_record_abi() -> :sysv | :win64 | :aapcs64

The convention a C record crosses a Tier-3 `ccall` in: `host_record_abi()`,
since RepliBuild builds for its host (x86-64 SysV on Linux x86-64, Microsoft x64
on Windows, AAPCS64 on Linux AArch64) and refuses every other host at load. This
is the one place the C generator asks. Everything that classifies a by-value
record takes the answer as an `abi` argument, so a test can ask for any
convention on any host.
"""
_c_record_abi() = host_record_abi()

"""
    _c_class_window(abi) -> Int

The largest record whose register class the Julia type standing in for it can
misstate under `abi`, in bytes: 16 on SysV (above it every record is MEMORY
class), 64 on AAPCS64 (a homogeneous floating-point aggregate of four `long
double`s travels in registers at that size; above it everything is a pointer
to a copy), 0 on Win64 (a record has no register class there). The guards
that compare a blob's size against the window read it, never a literal 16.
"""
_c_class_window(abi::Symbol) = abi === :sysv ? 16 : abi === :aapcs64 ? 64 : 0

"""
    _c_scalar_layout(jt, ct, size, dwarf_structs) -> (size, alignment) | nothing
    _c_scalar_align(jt, ct, size, dwarf_structs) -> Int | nothing

Size and alignment of a member that is not a record or an array: a pointer, an
entry of `_C_PRIM_FIELD_LAYOUT`, an enum by its underlying integer, or `long
double` (16 and 16: an x87 value in a 16-byte slot, which the metadata spells
`NTuple{2, UInt64}`). An unknown scalar of 1, 2, 4 or 8 bytes is aligned to its
size, which holds for every x86-64 scalar of those sizes except `_Complex float`
(in the table). Never applied to an array or a record: that was C1.
"""
function _c_scalar_layout(jt::String, ct::String, size::Int, dwarf_structs)
    (endswith(ct, "*") || endswith(ct, "&") || startswith(jt, "Ptr{") || jt == "Cstring") && return (8, 8)
    ct == "long double" && return (16, 16)
    haskey(_C_PRIM_FIELD_LAYOUT, jt) && return _C_PRIM_FIELD_LAYOUT[jt]
    for cand in _c_type_name_candidates(jt, ct)
        e = get(dwarf_structs, "__enum__" * cand, nothing)
        e === nothing && continue
        ejt = get(e, "julia_type", "")
        (ejt isa AbstractString && haskey(_C_PRIM_FIELD_LAYOUT, ejt)) && return _C_PRIM_FIELD_LAYOUT[ejt]
        ebs = _parse_dwarf_size(e)
        return ebs in (1, 2, 4, 8) ? (ebs, ebs) : nothing
    end
    (size in (1, 2, 4, 8) && !occursin('[', ct)) && return (size, size)
    return nothing
end

_c_scalar_align(jt::String, ct::String, size::Int, dwarf_structs) =
    (l = _c_scalar_layout(jt, ct, size, dwarf_structs); l === nothing ? nothing : l[2])

# The names a member type may be keyed under: its Julia and C spellings, and
# for a C++ name each suffix after a `::` scope (`pugi::xml_node` is keyed
# `xml_node`), as FunctionGen's lookups try them.
function _c_type_name_candidates(jt::String, ct::String)
    out = String[]
    jt == "Any" || isempty(jt) || push!(out, jt)
    isempty(ct) || append!(out, JLCSIRGenerator.FunctionGen._scope_suffixes(ct))
    return unique!(out)
end

# The DWARF record a by-value member's type names, as `(key, info)`; `nothing`
# for a pointer, a primitive or an enum.
function _c_member_record(jt::String, ct::String, dwarf_structs,
                          best_dwarf_key::Dict{String,String})
    (endswith(ct, "*") || endswith(ct, "&") || startswith(jt, "Ptr{") || jt == "Cstring") && return nothing
    haskey(_C_PRIM_FIELD_LAYOUT, jt) && return nothing
    cands = _c_type_name_candidates(jt, ct)
    any(c -> haskey(dwarf_structs, "__enum__" * c), cands) && return nothing
    for cand in cands
        # Exact key, then the trailing-` >` spellings template nesting leaves.
        key = JLCSIRGenerator.FunctionGen._fuzzy_struct_lookup(cand, dwarf_structs)
        info = key === nothing ? nothing : dwarf_structs[key]
        info === nothing && (info = _lookup_dwarf_agg(_sanitize_c_type_name(cand), dwarf_structs, best_dwarf_key))
        (info !== nothing && haskey(info, "members")) && return (cand, info)
    end
    return nothing
end

"""
    _c_has_unaligned_field(info, dwarf_structs; best_dwarf_key) -> Bool | nothing

SysV's "contains unaligned fields", which makes a record MEMORY class (AMD64
psABI §3.2.3): some non-bitfield field, at any depth, sits at an offset from the
start of the outermost record that is not a multiple of its type's own
alignment. Clang checks every field of the record and of each nested record at
that absolute offset, an array at its base against its element's alignment, and
each element of an array of records (an element may itself be packed).

Alignment is the type's, never the member's size. `short m2[3]` is 6 bytes and
2-aligned; testing the size made `{ char m1; short m2[3]; }` look packed, and its
8-byte return went through a hidden pointer the callee never reads (C1). The
metadata records nested records and enums with `size = 0`, so the size test
never looked inside them either.

Bitfields are skipped, as clang skips them. `nothing` when some field's
alignment cannot be derived; each caller decides what that costs.
"""
function _c_has_unaligned_field(info, dwarf_structs;
                                best_dwarf_key::Dict{String,String} = Dict{String,String}(),
                                base::Int = 0, seen::Set{String} = Set{String}())
    is_union = get(info, "kind", "struct") == "union"
    for m in get(info, "members", [])
        haskey(m, "bit_size") && continue
        raw = get(m, "offset", nothing)
        raw === nothing && !is_union && return nothing
        off = base + (raw === nothing ? 0 : _parse_int_or_hex(raw))
        # Every by-value record goes through here, so a field the parser left
        # null must not throw where the wrap used to succeed.
        sz, jt, ct = get(m, "size", 0), get(m, "julia_type", "Any"), get(m, "c_type", "")
        jt isa AbstractString || (jt = "Any")
        ct isa AbstractString || (ct = "")
        ct = String(strip(replace(ct, r"\b(?:const|volatile)\b" => "")))
        r = _c_field_unaligned(String(jt), ct, sz isa Integer ? Int(sz) : 0,
                               off, dwarf_structs, best_dwarf_key, seen)
        r === nothing && return nothing
        r && return true
    end
    return false
end

function _c_field_unaligned(jt::String, ct::String, size::Int, off::Int, dwarf_structs,
                            best_dwarf_key::Dict{String,String}, seen::Set{String})
    # Scalars the array and record cases would misread: a pointer, and
    # `long double`, which the metadata spells as an NTuple.
    if endswith(ct, "*") || endswith(ct, "&") || startswith(jt, "Ptr{") || jt == "Cstring" ||
       ct == "long double"
        return off % _c_scalar_align(jt, ct, size, dwarf_structs) != 0
    end
    nt = match(r"^NTuple\{(\d+),\s*(.+)\}$", jt)
    if nt !== nothing
        n = parse(Int, nt.captures[1])
        ejt = String(strip(nt.captures[2]))
        # `short[2][3]` is two `short[3]`: the element drops the first extent.
        ect = String(strip(replace(ct, r"\[\d*\]" => ""; count = 1)))
        rec = _c_member_record(ejt, ect, dwarf_structs, best_dwarf_key)
        if rec === nothing
            # Scalar elements: an element's size is a multiple of its alignment,
            # so every element is aligned exactly when the base is.
            esz = (n > 0 && size > 0) ? size ÷ n : 0
            return _c_field_unaligned(ejt, ect, esz, off, dwarf_structs, best_dwarf_key, seen)
        end
        key, rinfo = rec
        rsz = _parse_dwarf_size(rinfo)
        (rsz <= 0 || key in seen) && return nothing
        push!(seen, key)
        try
            for i in 0:n-1
                r = _c_has_unaligned_field(rinfo, dwarf_structs; best_dwarf_key,
                                           base = off + i * rsz, seen)
                r === false || return r
            end
        finally
            delete!(seen, key)
        end
        return false
    end
    rec = _c_member_record(jt, ct, dwarf_structs, best_dwarf_key)
    if rec !== nothing
        key, rinfo = rec
        key in seen && return nothing          # a record cannot contain itself by value
        push!(seen, key)
        r = _c_has_unaligned_field(rinfo, dwarf_structs; best_dwarf_key, base = off, seen)
        delete!(seen, key)
        return r
    end
    a = _c_scalar_align(jt, ct, size, dwarf_structs)
    return a === nothing ? nothing : off % a != 0
end

"""
    _c_record_align(info, dwarf_structs; best_dwarf_key) -> Int

The alignment C gives a record, which is what a callee may assume of a hidden
return buffer. The largest of the record's own `DW_AT_alignment`
(`__attribute__((aligned(N)))`), each member's (`_Alignas`, or a member whose
type is an over-aligned typedef or a vector; the metadata records both as the
member's `alignment`), and each member type's alignment: a scalar's
(`_c_scalar_layout`, so `long double` is 16), a nested record's by this same
rule, an array's element's. A bitfield counts its declared type, as C does.

When some member type cannot be measured, the largest power of two that
divides the record's size stands in, up to 4096: C's alignment always divides
the size, so that bound is never too small. A packed record answers its
members' alignments, which is more than C's 1. Either way the answer can only
make a buffer more aligned than it needs to be, which is still a correct buffer.
"""
function _c_record_align(info, dwarf_structs;
                         best_dwarf_key::Dict{String,String} = Dict{String,String}(),
                         seen::Set{String} = Set{String}(), own::Bool = true)
    # `own = false`: the members' alone, without the record's own
    # DW_AT_alignment (a nested record's still counts, through its type). That
    # is clang's "unadjusted" alignment, which AAPCS64 reads for an argument
    # (`_c_register_pair_misplaced`).
    al = own ? _c_explicit_align(get(info, "alignment", nothing)) : 1
    for m in get(info, "members", [])
        # A member with no byte offset and no bits takes no storage: a C++
        # static data member or the `__clang_vtable` placeholder. A bitfield
        # has no byte offset either, and counts. C has neither of the others,
        # so this moves no C answer; C++'s `_is_struct_unsafe` asks too.
        (get(m, "offset", nothing) === nothing && !haskey(m, "bit_size") &&
         !haskey(m, "data_bit_offset")) && continue
        al = max(al, _c_explicit_align(get(m, "alignment", nothing)))
        sz, jt, ct = get(m, "size", 0), get(m, "julia_type", "Any"), get(m, "c_type", "")
        jt isa AbstractString || (jt = "Any")
        ct isa AbstractString || (ct = "")
        ct = String(strip(replace(ct, r"\b(?:const|volatile)\b" => "")))
        a = _c_type_align(String(jt), ct, sz isa Integer ? Int(sz) : 0,
                          dwarf_structs, best_dwarf_key, seen)
        if a === nothing
            n = _parse_dwarf_size(info)
            return max(al, n > 0 ? min(n & -n, 4096) : 1)
        end
        al = max(al, a)
    end
    return al
end

# A metadata `alignment` value (DW_AT_alignment) as an Int; 1 when absent.
function _c_explicit_align(v)
    v isa Integer && return max(Int(v), 1)
    v isa AbstractString && return max(something(tryparse(Int, v), 1), 1)
    return 1
end

function _c_type_align(jt::String, ct::String, size::Int, dwarf_structs,
                       best_dwarf_key::Dict{String,String}, seen::Set{String})
    # A pointer, and `long double`, which the metadata spells as an NTuple.
    if endswith(ct, "*") || endswith(ct, "&") || startswith(jt, "Ptr{") || jt == "Cstring" ||
       ct == "long double"
        return _c_scalar_align(jt, ct, size, dwarf_structs)
    end
    nt = match(r"^NTuple\{(\d+),\s*(.+)\}$", jt)
    if nt !== nothing
        n = parse(Int, nt.captures[1])
        ect = String(strip(replace(ct, r"\[\d*\]" => ""; count = 1)))
        return _c_type_align(String(strip(nt.captures[2])), ect,
                             (n > 0 && size > 0) ? size ÷ n : 0, dwarf_structs, best_dwarf_key, seen)
    end
    rec = _c_member_record(jt, ct, dwarf_structs, best_dwarf_key)
    if rec !== nothing
        key, rinfo = rec
        key in seen && return nothing          # a record cannot contain itself by value
        push!(seen, key)
        a = _c_record_align(rinfo, dwarf_structs; best_dwarf_key, seen)
        delete!(seen, key)
        return a
    end
    return _c_scalar_align(jt, ct, size, dwarf_structs)
end

"""
    _c_sret_buffer_align(record_align, stand_in_align) -> Int

The alignment a Tier-3 wrapper must give a hidden return buffer itself, or 0
when the buffer Julia's own lowering allocates will do.

Julia aligns that buffer to the type standing in for the record: 1 for an
`NTuple{N,UInt8}` blob, the largest field alignment for a struct of fields.
C's callee may assume the record's alignment ([`_c_record_align`](@ref)) and
store through the pointer with an instruction that faults when it is
misaligned. On x86-64 only accesses emitted for 16-byte or larger alignment do
(`movaps`, AVX's 32-byte forms), so the wrapper supplies the buffer when the
record's alignment is above both the stand-in's and 8. `stand_in_align` is
`nothing` for a stand-in that is not a plain value (a `mutable` placeholder),
which this does not decide.

`S16 get(void) { return g; }` with a 16-aligned `S16` compiles to `movaps
%xmm0, (%rcx)`, and Julia's buffer for a blob sat 8 bytes off: an access
violation on every call.
"""
_c_sret_buffer_align(record_align::Integer, stand_in_align::Union{Integer,Nothing}) =
    (stand_in_align !== nothing && record_align > max(stand_in_align, 8)) ? Int(record_align) : 0

"""
    _c_return_in_memory(byte_size, unaligned; abi = _c_record_abi()) -> Bool | nothing

Whether C returns a record of `byte_size` bytes through a hidden pointer (sret)
instead of in registers. `unaligned` is [`_c_has_unaligned_field`](@ref) for the
record; only SysV reads it.

  * `:win64`: by size alone. 1, 2, 4 and 8 bytes come back in RAX whatever the
    members are, packed or not; every other size goes through the hidden pointer.
  * `:sysv`: MEMORY class above 16 bytes or with an unaligned field, INTEGER or
    SSE registers otherwise. `nothing` when the record is at most 16 bytes and
    `unaligned` is `nothing`.
  * `:aapcs64`: registers at 16 bytes or less, whatever the members (field
    alignment never matters there). Above 16 a hidden pointer, EXCEPT for a
    homogeneous floating-point aggregate (four doubles, 32 bytes, come back in
    d0–d3), which this signature cannot see: `nothing`, which leaves the
    answer to Julia's own `ccall` lowering. That agrees with C wherever the
    stand-in's fields are the record's, and a stand-in that cannot reproduce
    the fields (a float-bearing blob) is refused by `_c_register_class_misstated`
    at any size inside `_c_class_window`.

Whether the wrapper must pass that pointer itself is
[`_c_explicit_sret`](@ref).
"""
function _c_return_in_memory(byte_size::Integer, unaligned::Union{Bool,Nothing};
                             abi::Symbol = _c_record_abi())
    abi === :win64 && return !(byte_size in (1, 2, 4, 8))
    abi === :aapcs64 && return byte_size > 16 ? nothing : false
    abi === :sysv || throw(ArgumentError("unknown C record ABI `$abi`; expected :sysv, :win64 or :aapcs64"))
    byte_size > 16 && return true
    return unaligned
end

"""
    _c_explicit_sret(byte_size, unaligned; abi = _c_record_abi()) -> Bool

Whether a Tier-3 wrapper must pass the hidden return pointer itself (an explicit
sret ccall: `Cvoid` return, `Ptr{Ret}` first argument) for a record C returns
through one ([`_c_return_in_memory`](@ref)).

Julia's own `ccall` lowering of the emitted type passes that pointer wherever it
agrees with C: on Win64 everywhere, since both decide by size alone, and on SysV
above 16 bytes. The one return it gets wrong is SysV with an unaligned field at
16 bytes or less, because a Julia type has no unaligned fields and its lowering
never applies that rule; only an explicit sret reaches the callee there. Above
16 bytes the answer is yes too, so the records BRANCH 0 is given keep the
explicit form they always had; there it is equivalent. On AAPCS64 never:
`_c_return_in_memory` is never `true` there, since a record over 16 bytes may be
an HFA that comes back in registers, and Julia's lowering tells the two apart
from the stand-in's fields where an explicit sret could not.

An explicit sret for a return that comes back in registers shifts every
argument by one and returns garbage, with no error (C1).
"""
function _c_explicit_sret(byte_size::Integer, unaligned::Union{Bool,Nothing};
                          abi::Symbol = _c_record_abi())
    _c_return_in_memory(byte_size, unaligned; abi) === true || return false
    return byte_size > 16 || abi === :sysv
end

"""
    _c_blob_param_misclassified(byte_size, unaligned; abi = _c_record_abi()) -> Bool

Whether a by-value parameter crosses differently as the record C declares and as
the `NTuple{N,UInt8}` blob standing in for it. `unaligned` is
[`_c_has_unaligned_field`](@ref) for the record.

  * `:sysv`: at 16 bytes or less, a record with an unaligned field is MEMORY
    class and goes on the stack, while the blob classifies INTEGER and goes in
    registers. A record whose alignment cannot be proven (`nothing`) counts as
    misclassified, so it is refused rather than guessed. Above 16 bytes both are
    MEMORY.
  * `:win64`: never. A record is passed by size alone (1, 2, 4 or 8 bytes in a
    register, anything else by reference to a copy), and the blob has the
    record's size.
  * `:aapcs64`: never. Field alignment plays no part in the convention: a
    packed record travels by its size like any other. A record's own alignment
    does, in one place ([`_c_register_pair_misplaced`](@ref)).

Float members are a separate hazard (an SSE eightbyte, or an AAPCS64 floating
register, the blob cannot claim): [`_c_register_class_misstated`](@ref).
"""
function _c_blob_param_misclassified(byte_size::Integer, unaligned::Union{Bool,Nothing};
                                     abi::Symbol = _c_record_abi())
    abi in (:win64, :aapcs64) && return false
    abi === :sysv || throw(ArgumentError("unknown C record ABI `$abi`; expected :sysv, :win64 or :aapcs64"))
    return byte_size <= 16 && unaligned !== false
end

"""
    _c_register_class_misstated(byte_size, class_risk; abi = _c_record_abi(), hfa = nothing) -> Bool

Whether a by-value record travels in other registers than the Julia type
standing in for it, when that type cannot reproduce the record's member types
(`class_risk`): the `NTuple{N,UInt8}` blob of a record with float members, or a
named-field struct holding an opaque region of mixed float and integer members
(`abi_class_risk`).

  * `:sysv`: at 16 bytes or less a record travels in eightbytes that its members
    class INTEGER or SSE, while the stand-in's element type claims one class for
    all of them: a float record goes in XMM registers and its blob in
    general-purpose ones. Refused when `class_risk`. Above 16 bytes both are
    MEMORY.
  * `:win64`: never. A record has no register class there. C passes and returns
    it by size alone (1, 2, 4 or 8 bytes as an integer of that width in a
    general-purpose register, any other size by reference to a copy or through
    a hidden return pointer), and Julia lowers a non-primitive type of the same
    size the same way (`abi_win64.cpp`). The stand-in has the record's size.
  * `:aapcs64`: at 64 bytes or less (`_c_class_window`). A homogeneous
    floating-point aggregate travels in one floating register per member, at
    any size up to four `long double`s, and Julia's lowering (`abi_aarch64.cpp`)
    finds the HFA in the stand-in's fields; a byte blob with float members, or
    an opaque region of mixed members, claims general registers (or a pointer
    to a copy) for a record that may be one. Refused when `class_risk`, unless
    `hfa` is `false`: the record's DWARF facts (`aapcs64_record_abi`) say it is
    no HFA, and a record that is not one travels by size, as its blob does.
    `TaggedValue` (an integer tag, flags and a union of an integer, a double
    and pointers, 24 bytes) returns through a hidden pointer on both views and
    was refused for the double it holds (first arm64 run of
    test_anonymous_unions, 2026-11-10). `hfa = true` or `nothing` (facts the
    classifier cannot read) keeps the refusal. Other conventions ignore it.
  * `:sysv`, with `sysv_classes`: the record's eightbyte classes from its DWARF
    facts (`sysv_record_abi`'s `classes` for a `:regs` record). A float member
    does not make an eightbyte SSE: the class is the merge of every member in
    it, and INTEGER wins, so a union of an integer and a double, or a float
    beside a bitfield, is INTEGER. When every eightbyte is INTEGER the blob
    (and a struct of fields over a byte region) claims exactly that, and the
    record is admitted whatever it holds: mpack's `mpack_tag_t` (an enum and a
    union of integers, a float and a double), 31 trap stubs until 2026-11-10.
    An SSE eightbyte, a low eightbyte of padding C passes nowhere (`:none`),
    or `nothing` (a MEMORY or unreadable record, or facts the caller has none
    of) keeps the refusal.

A SysV return that C makes through a hidden pointer has no class to misstate;
the caller exempts it with [`_c_return_in_memory`](@ref).
"""
function _c_register_class_misstated(byte_size::Integer, class_risk::Bool;
                                     abi::Symbol = _c_record_abi(), hfa::Union{Bool,Nothing} = nothing,
                                     sysv_classes::Union{AbstractVector,Nothing} = nothing)
    abi === :win64 && return false
    abi in (:sysv, :aapcs64) || throw(ArgumentError("unknown C record ABI `$abi`; expected :sysv, :win64 or :aapcs64"))
    abi === :aapcs64 && hfa === false && return false
    abi === :sysv && sysv_classes !== nothing && !isempty(sysv_classes) &&
        all(==(:int), sysv_classes) && return false
    return class_risk && byte_size <= _c_class_window(abi)
end

"""
    _c_byval_param_shape(byte_size, in_memory, slot_align, exact; abi = _c_record_abi())
        -> :own | :carrier | :trap

How a Tier-3 wrapper passes a record by value, given where C puts it.
`in_memory` is [`_c_return_in_memory`](@ref) for the record (SysV's MEMORY
class is one classification for arguments and returns), `slot_align` the
alignment C gives its stack slot, and `exact` whether that number is the
compiler's own ([`_c_byval_facts`](@ref)) rather than the DWARF model's
([`_c_record_align`](@ref)).

  * `:own`: Julia's own `byval` lands where C looks. On SysV, a record that is
    not MEMORY class (it travels in registers), or a slot aligned to 8 or less,
    which is what Julia's lowering gives every stand-in, since it writes no
    `align` on its `byval` and the backend takes `max(type, 8)`. On Win64, a
    record of 1, 2, 4 or 8 bytes (a register), or one by reference whose
    alignment is 8 or less.

  Win64 passes any other record by reference to a copy the caller aligns as the
  record is, and Julia's copy has the stand-in's alignment (4 for a tuple of
  floats, 8 for a struct of doubles), from which a callee's `movaps` faults. So
  a record aligned above 8 (a vector member, `_Alignas(16)`) crosses inside the
  carrier, whose copy is 16-aligned, at any size that is a multiple of 16; a
  size that is not one has no carrier and is refused. Here `in_memory` is "by
  reference", and DWARF's alignment is enough (`exact` is not asked): a copy
  aligned more than the callee reads is harmless, where a SysV slot placed by an
  over-estimate is not. 16 is also all Julia can give: a callee built for AVX
  that reads a 32-aligned record with `vmovaps ymm` is not covered, and the
  metadata does not say how the callee was built (the `:unknown` SysV says of
  the same record).
  * `:carrier`: the slot is 16-aligned, the number is exact, and the record is
    over 16 bytes and a multiple of 16: the wrapper copies the value into
    `_RB_ByVal16{N}` (`N` = size ÷ 16), a struct of `<2 x double>` chunks whose
    LLVM type is 16-aligned, so the backend places the slot at 16.
  * `:trap`: everything else above 8. Above 16 Julia cannot help: its allocas
    and heap are 16-aligned at most, and the byval copy from a buffer the
    backend assumes more aligned faults (a `<4 x double>` carrier segfaults,
    measured). A 16-aligned slot for a record whose size is not a multiple of
    16 (an alignment a typedef added) would move the next stack argument. At
    16 bytes or less a carrier would classify SSE and travel in XMM registers.
    An inexact 16 (metadata without `byval_params`) is refused rather than
    guessed; the trap says a rebuild records it.

`take2(Big24, D4A)` with `D4A` an `aligned(16)` record of four doubles: C reads
`D4A` at the 16-aligned slot after the 24-byte `Big24`, Julia's byval put it 8
bytes earlier, and the call returned 494.5 for 4883.5 with no error (W2,
2026-10-24). `take1(D4A)` passed, its slot being 16-aligned by luck.

  * `:aapcs64`: `:own`, always. A record of 16 bytes or less travels in
    registers, and one over 16 by a pointer to a copy whose alignment no
    AArch64 load checks (there is no `movaps`; unaligned loads are ordinary).
    The one placement Julia's copy can miss there is a register pair, not a
    slot: [`_c_register_pair_misplaced`](@ref).
"""
function _c_byval_param_shape(byte_size::Integer, in_memory::Union{Bool,Nothing},
                              slot_align::Integer, exact::Bool; abi::Symbol = _c_record_abi())
    abi === :aapcs64 && return :own
    if abi === :win64
        in_memory === true || return :own
        slot_align <= 8 && return :own
        byte_size % 16 == 0 && return :carrier
        return :trap
    end
    abi === :sysv || throw(ArgumentError("unknown C record ABI `$abi`; expected :sysv, :win64 or :aapcs64"))
    in_memory === true || return :own
    slot_align <= 8 && return :own
    (exact && slot_align == 16 && byte_size > 16 && byte_size % 16 == 0) && return :carrier
    return :trap
end

"""
    _c_register_pair_misplaced(byte_size, unadjusted_align, stand_in_align; abi) -> Bool

Whether AAPCS64 passes a by-value record in an even-numbered general register
pair where Julia's `ccall` would not. A record of 16 bytes or less whose
UNADJUSTED alignment is 16 (a member's own `alignas(16)`, a `__int128` or `long
double` member, a nested record with an `aligned(16)` of its own; never an
`aligned` on the record itself, which clang does not read for an argument) is
coerced to `i128`, which takes the next even pair (`x0:x1`, `x2:x3`, …), and
Julia's lowering (`abi_aarch64.cpp`) places the stand-in by the stand-in's
alignment: a byte blob or a struct of 8-aligned fields goes in the next pair
whatever its number. The callee then reads the wrong registers, with no error.
`stand_in_align` is `nothing` for a placeholder with no value layout, which
counts as misplaced. Other conventions have no such pair: `false`.
(Measured with clang 23: `struct { _Alignas(16) long long a; }` is `i128`,
`struct __attribute__((aligned(16))) { long long a; }` is `[2 x i64]`.)
"""
function _c_register_pair_misplaced(byte_size::Integer, unadjusted_align::Integer,
                                    stand_in_align::Union{Integer,Nothing}; abi::Symbol = _c_record_abi())
    abi === :aapcs64 || return false
    byte_size <= 16 && unadjusted_align >= 16 || return false
    return stand_in_align === nothing || stand_in_align < 16
end

"""
    _c_byval_facts(ir_facts, memory_params) -> Dict{Int,Int} | nothing

The slot alignment the compiler gave each MEMORY-class record parameter, by
parameter index. `ir_facts` is the function's `byval_params` metadata
(`Compiler._byval_definitions`: the `byval` parameters of its IR definition, in
order, each with the record's name and `align`), and `memory_params` the
`(index, DWARF key)` pairs of the parameters the DWARF model classifies MEMORY,
in signature order. Only a MEMORY-class record is `byval`, and a register-class
one is coerced into scalars that carry no name, so the two lists describe the
same parameters in the same order.

`nothing` when nothing was recorded (no key: ingest, or metadata from before
it), or when the lists disagree in length or in any record's name: the model and
the compiler then classified some parameter differently, and no alignment is
attributed to any of them.
"""
function _c_byval_facts(ir_facts, memory_params::Vector{Tuple{Int,String}})
    ir_facts isa AbstractVector || return nothing
    length(ir_facts) == length(memory_params) || return nothing
    out = Dict{Int,Int}()
    for (f, (i, rec)) in zip(ir_facts, memory_params)
        f isa AbstractDict || return nothing
        name, al = get(f, "record", nothing), get(f, "align", nothing)
        (name isa AbstractString && al isa Integer && al > 0) || return nothing
        _c_byval_record_matches(String(name), rec) || return nothing
        out[i] = Int(al)
    end
    return out
end

# The IR type name (`D4A`, `ns::T`) and the DWARF key spell the same record:
# equal, or equal once the IR name's scope is dropped, since types are keyed by
# their bare name.
_c_byval_record_matches(ir::String, dwarf::String) =
    ir == dwarf || String(last(split(ir, "::"))) == dwarf

# The phrase a slot refusal names a parameter with, and the trap body for them.
# `exact` says whether `slot_align` is the compiler's (`_c_byval_facts`).
function _c_slot_trap_phrase(jname::AbstractString, byte_size::Integer, slot_align::Integer,
                             exact::Bool; placeholder::Bool = false)::String
    why = if placeholder
        "its Julia type is a placeholder with no value layout to copy from"
    elseif !exact
        "this metadata does not record the slot alignment the compiler used; " *
        "rebuild the package (delete .replibuild_cache/project_hash) and wrap again, " *
        "which records it and passes a 16-byte-aligned slot through an aligned carrier"
    elseif slot_align > 16
        "Julia's stack and heap allocations are 16-byte-aligned at most, so no ccall can place it"
    elseif byte_size <= 16
        "a 16-byte carrier would travel in SSE registers, not in the slot"
    else
        "its $byte_size bytes are not a multiple of 16, so no carrier type has both its size and its alignment"
    end
    return "takes `$jname` by value in a $slot_align-byte-aligned stack slot ($why)"
end

# The phrase a Win64 refusal names a by-reference record with: the callee reads
# its copy with loads aligned as the record is, and Julia's copy is not.
function _c_win64_copy_trap_phrase(jname::AbstractString, byte_size::Integer, align::Integer;
                                   placeholder::Bool = false)::String
    why = placeholder ? "its Julia type is a placeholder with no value layout to copy from" :
          "its $byte_size bytes are not a multiple of 16, so no carrier type has both its size and its alignment"
    return "takes `$jname` by value, which Win64 passes by reference to a $align-byte-aligned copy ($why)"
end

# Why a SIMD vector crossing is refused on AAPCS64 (the C generator's phrase).
const _C_A64_VECTOR_WHY = "which AAPCS64 passes in a vector register where ccall passes the lanes one " *
                          "register each"

# One AAPCS64 register-pair refusal (`_c_register_pair_misplaced`), as the trap
# stub says it.
function _c_register_pair_trap_phrase(jname::AbstractString, byte_size::Integer;
                                      placeholder::Bool = false)::String
    why = placeholder ? "its Julia type is a placeholder with no value layout" :
          "the Julia type standing in for it is aligned below 16, so ccall passes it in the next pair whatever its number"
    return "takes `$jname` by value, a $byte_size-byte record aligned to 16 that AAPCS64 passes in an " *
           "even-numbered register pair ($why)"
end

# The x86-64 wording is the one every shipped wrapper carries, byte for byte;
# AAPCS64 gets its own.
_c_slot_trap_body(julia_name::AbstractString, crossings::Vector{String}; abi::Symbol = _c_record_abi()) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name' through ccall. It $(join(crossings, "; ")). " *
        (abi === :aapcs64 ?
         "Julia's ccall places a by-value record by the alignment of the Julia type standing in " *
         "for it, so the callee would look for it in the wrong register pair. " :
         "Julia's ccall passes a by-value record at the alignment of the Julia type standing in " *
         "for it, 8 at most, so the callee would read it from the wrong stack slot (SysV) or fault " *
         "on an aligned load from the copy (Win64). ") *
        "Use a pointer-taking variant of this C function.") * ")\n"

# The body of the register-window refusal (`blob_abi_offenders`), shared by the
# plain path and the `[wrap.varargs]` path. The window is the convention's
# (`_c_class_window`): 16 bytes on SysV, 64 on AAPCS64.
# The x86-64 wording is the one every shipped wrapper carries, byte for byte;
# AAPCS64 gets its own.
_c_blob_trap_body(julia_name::AbstractString, offenders::Vector{String}; abi::Symbol = _c_record_abi()) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name' through ccall. This function crosses an " *
        (abi === :aapcs64 ?
         "opaque byte-blob struct by value inside the AAPCS64 register window (≤64 bytes, " *
         "float-bearing): $(join(offenders, "; ")). A byte blob cannot reproduce the struct's real " *
         "argument classes (a homogeneous floating-point aggregate's floating registers), so the " *
         "call would silently corrupt data. " :
         "opaque byte-blob struct by value inside the SysV register window (≤16 bytes, " *
         "float-bearing or packed): $(join(offenders, "; ")). A byte blob cannot reproduce the " *
         "struct's real argument classes (SSE eightbytes, or MEMORY-class stack passing for " *
         "packed layouts), so the call would silently corrupt data. ") *
        "The struct is opaque because " *
        "its layout could not be reproduced exactly (packed layout, bitfields, or unresolvable " *
        "member types). Use a pointer-taking variant of this C function, or make the struct's " *
        "members resolvable.") * ")\n"

# The byte size of the Julia scalars a vector lane is spelled as.
const _C_JULIA_SCALAR_BYTES = Dict{String,Int}(
    "Int8" => 1, "UInt8" => 1, "Cchar" => 1, "Cuchar" => 1, "Bool" => 1,
    "Int16" => 2, "UInt16" => 2, "Cshort" => 2, "Cushort" => 2, "Float16" => 2,
    "Int32" => 4, "UInt32" => 4, "Cint" => 4, "Cuint" => 4, "Float32" => 4, "Cfloat" => 4,
    "Int64" => 8, "UInt64" => 8, "Clonglong" => 8, "Culonglong" => 8, "Float64" => 8, "Cdouble" => 8,
    "Csize_t" => 8, "Cssize_t" => 8, "Clong" => Sys.iswindows() ? 4 : 8, "Culong" => Sys.iswindows() ? 4 : 8)

# The body of the SIMD vector refusal (`vector_offenders`), shared by the plain
# path and the `[wrap.varargs]` path.
_c_vector_trap_body(julia_name::AbstractString, offenders::Vector{String}) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name' through ccall. It $(join(offenders, "; ")). " *
        "C passes a SIMD vector by its size: in the register that size picks on SysV, by " *
        "reference to a copy aligned to it on Win64. The Julia type standing in for it is the " *
        "tuple of its lanes, which ccall passes lane by lane or in a general register, and a " *
        "vector returned by value has no Julia type at all. The call would read or write the " *
        "wrong registers or memory. Use a variant of this C function that takes or returns the " *
        "vector through a pointer.") * ")\n"

# The body of the padding refusal (`pad_offenders`), shared by the plain path
# and the `[wrap.varargs]` path.
_c_padding_trap_body(julia_name::AbstractString, offenders::Vector{String}) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name' through ccall. It $(join(offenders, "; ")). " *
        "C passes a record of 16 bytes or less in registers its members pick, and its padding in " *
        "none: a `float` or `double` with padding beside it travels in a floating-point register, " *
        "and eight bytes no member covers travel nowhere. The Julia struct standing in for the " *
        "record holds that padding as bytes, which ccall passes in a general register, so the " *
        "call would read or write the wrong registers. Use a variant of this C function that " *
        "takes or returns the struct through a pointer.") * ")\n"

"""
    _c_padding_misstated(pad_ranges, classes) -> Bool

Whether a struct of fields with explicit padding (`_pad_0::NTuple{4, UInt8}`,
at the 0-based byte ranges `pad_ranges`) travels in other registers than the C
record it stands in for, on SysV at 16 bytes or less. `classes` are the
record's eightbyte classes from its DWARF facts (`sysv_record_abi`): one per
eightbyte a member covers.

Julia's `ccall` classes an eightbyte from every field in it, and padding
written as bytes is a field: INTEGER, which wins the merge. C classes it from
the members alone. So where the padding shares an eightbyte with nothing but
`float` or `double` members, C says SSE and Julia says INTEGER
(`struct { float a; double b; }`: the float is read from XMM0 and was sent in
RDI), and where it fills an eightbyte no member is in, C passes one register
fewer (`struct { int a; char b[3]; char c; int : 7; }`). Padding beside an
integer member is INTEGER on both views.

`ret`: the record is a return. C then leaves the register of a padding-only
eightbyte unset and Julia reads it into the padding, which nobody reads: only
a class that differs is a misstatement there.
"""
function _c_padding_misstated(pad_ranges, classes::Union{AbstractVector,Nothing}; ret::Bool = false)::Bool
    (classes === nothing || isempty(pad_ranges)) && return false
    for r in pad_ranges, k in (first(r) >> 3):(last(r) >> 3)
        class = k + 1 <= length(classes) ? classes[k + 1] : :none
        class === :int && continue
        (ret && class === :none) && continue
        return true
    end
    return false
end

"""
    _c_natural_layout(fields, byte_size, align) -> Bool

Whether Julia's own layout of a struct of `fields` with no padding field puts
each at its offset and ends at `byte_size` with alignment `align`. `fields`
are `(offset, size, alignment)` of each field's Julia type, in offset order;
`byte_size` and `align` are the C record's.
"""
function _c_natural_layout(fields, byte_size::Int, align::Int)::Bool
    isempty(fields) && return false
    cur = 0
    maxal = 1
    for (off, size, al) in fields
        _align_up(cur, al) == off || return false
        cur = off + size
        maxal = max(maxal, al)
    end
    return maxal == align && _align_up(cur, maxal) == byte_size
end

"""
    _c_padding_fields_dropped(pad_ranges, classes, fields, byte_size, align) -> Bool

Whether a struct of fields leaves out the padding fields the emitter would
write for it (`_pad_N` between members, `_pad_tail` after them, at the 0-based
byte ranges `pad_ranges`).

A padding field is bytes to Julia, and `ccall` classes an eightbyte from
every field in it, bytes INTEGER; C classes it from the members alone. Where
that differs (`_c_padding_misstated`, against the record's SysV classes from
its DWARF facts) and Julia's own alignment already makes the gap
(`_c_natural_layout`: `struct { float a; double b; }` is `a::Cfloat;
b::Cdouble` at the same offsets, size and alignment), the struct is written
without its padding fields, and `ccall` then classes it as C does. Every other
struct keeps them: a gap Julia's alignment does not make (twelve bytes of
which no member is in the last four) needs its bytes, and the call stays a
refusal.

The question is SysV's on every host, so the field list, which consumer code
names, does not depend on where the library was wrapped. Win64 and AAPCS64
pass such a record by its size and alignment, which the padding fields do not
change.
"""
_c_padding_fields_dropped(pad_ranges, classes, fields, byte_size::Int, align::Int)::Bool =
    !isempty(pad_ranges) && _c_padding_misstated(pad_ranges, classes) &&
    _c_natural_layout(fields, byte_size, align)

# Emitted once into a wrapper whose functions pass a record through
# `_RB_ByVal16` (`_c_byval_param_shape` → `:carrier`), ahead of the functions:
# a ccall type position resolves when the method is defined.
const _C_BYVAL16_HELPER = """
# A record C passes by value at 16-byte alignment (`aligned(16)`,
# `_Alignas(16)`, a vector or `__int128` member) crosses `ccall` inside this
# type: in a 16-aligned stack slot on SysV, by reference to a 16-aligned copy on
# Win64. Julia writes no alignment on its `byval` or its copy, so the backend
# takes the argument type's, and a `<2 x double>` chunk is 16-aligned where a
# struct of fields is 8. Only the bytes travel; the callee reads its own record.
struct _RB_ByVal16{N}
    chunks::NTuple{N, NTuple{2, VecElement{Float64}}}
end
@inline function _rb_byval16(v::T, ::Type{C}) where {T, C <: _RB_ByVal16}
    Base.sizeof(T) == Base.sizeof(C) ||
        Base.error("RepliBuild: \$T is \$(Base.sizeof(T)) bytes, its byval carrier \$C \$(Base.sizeof(C))")
    r = Base.RefValue{C}()
    Base.GC.@preserve r Base.unsafe_store!(Ptr{T}(Base.unsafe_convert(Ptr{C}, r)), v)
    return r[]
end

"""

"""
    _aligned_region_storage(byte_size, align; all_float=false) -> (elem_type, count) | nothing

Julia storage for a `byte_size`-byte opaque region that must carry a C
alignment of `align`.

`NTuple{N, UInt8}` is align 1 — embedding one where C wants align 8 silently
UNDER-ALIGNS the enclosing struct, and Julia then lays the following fields out
at the wrong offsets. So the element type is chosen to CARRY the alignment and
the count follows from the size. Refuses (rather than under-aligning) when the
size is not a whole number of elements, or when the alignment exceeds what a
Julia primitive can express.

`all_float` picks a floating-point element instead. SysV classifies an eightbyte
as SSE only when EVERY field overlapping it is float/double, so an integer
element is the correct class for any aggregate with a non-float member — but for
an all-float one (`union { float f; double d; }`) it would claim INTEGER where
the value travels in XMM.
"""
function _aligned_region_storage(byte_size::Int, align::Int; all_float::Bool=false)
    (byte_size <= 0 || align <= 0 || align > 8) && return nothing
    elem, esz = if all_float && align >= 8
        ("Float64", 8)
    elseif all_float && align >= 4
        ("Float32", 4)
    elseif align >= 8
        ("UInt64", 8)
    elseif align >= 4
        ("UInt32", 4)
    elseif align >= 2
        ("UInt16", 2)
    else
        ("UInt8", 1)
    end
    byte_size % esz == 0 || return nothing
    return (elem, byte_size ÷ esz)
end

# Is EVERY (transitive) member of this struct a float/double? The dual of
# `_struct_has_float_member`: that one asks "could this be SSE-class", this one
# asks "must it be". Unknown types answer false — an unprovable claim of
# uniform float class is worse than falling back to integer storage.
function _struct_all_float_members(struct_name::String, dwarf_structs, seen::Set{String}=Set{String}())
    struct_name in seen && return false
    push!(seen, struct_name)
    info = get(dwarf_structs, struct_name, nothing)
    info === nothing && return false
    ms = get(info, "members", [])
    isempty(ms) && return false
    for m in ms
        haskey(m, "bit_size") && return false
        ct = String(strip(get(m, "c_type", "")))
        (endswith(ct, "*") || endswith(ct, "&")) && return false
        base = String(strip(replace(replace(ct, r"\[\d*\]" => ""), r"\bconst\b" => "")))
        if base == "float" || base == "double"
            continue
        elseif haskey(dwarf_structs, base)
            _struct_all_float_members(base, dwarf_structs, seen) || return false
        else
            return false
        end
    end
    return true
end

# Does this struct (transitively) contain float/double members? Used to judge
# whether an opaque ≤16-byte blob is in the SysV SSE-class danger window.
# Unknown types count as risky.
function _struct_has_float_member(struct_name::String, dwarf_structs, seen::Set{String}=Set{String}())
    struct_name in seen && return false
    push!(seen, struct_name)
    info = get(dwarf_structs, struct_name, nothing)
    info === nothing && return true
    for m in get(info, "members", [])
        ct = String(strip(get(m, "c_type", "")))
        # An array is its element: `float*[4]` holds pointers, and so does
        # `function_ptr(void; float)*[2]`, whose `float` is in the signature.
        el = replace(ct, r"(?:\[\d*\])+$" => "")
        endswith(el, "*") && continue
        endswith(el, "&") && continue
        occursin("float", ct) && return true
        occursin("double", ct) && return true
        base = String(strip(replace(replace(ct, r"\[\d*\]" => ""), r"\bconst\b" => "")))
        if haskey(dwarf_structs, base) && _struct_has_float_member(base, dwarf_structs, seen)
            return true
        end
    end
    return false
end

# Every name the generator derives reads one plan of its functions'
# (`with_function_names`, `_function_name_plan`) and one of its types'
# (`with_type_names`, `_type_name_plan`), and every record it looks up one
# index of its records (`with_generator_scope`).
function generate_introspective_module_c(config::RepliBuildConfig, lib_path::String,
                                      metadata, module_name::String,
                                      registry::TypeRegistry, generate_docs::Bool,
                                      thunks_lib_path::String="";
                                      abi::Symbol = _c_record_abi(),
                                      emitted_facts::Union{Nothing,AbstractDict}=nothing)
    return with_type_names(metadata, :c) do
        with_generator_scope(metadata) do
            _generate_introspective_module_c(config, lib_path, metadata, module_name, registry,
                                             generate_docs, thunks_lib_path;
                                             abi = abi, emitted_facts = emitted_facts)
        end
    end
end

function _generate_introspective_module_c(config::RepliBuildConfig, lib_path::String,
                                      metadata, module_name::String,
                                      registry::TypeRegistry, generate_docs::Bool,
                                      thunks_lib_path::String="";
                                      abi::Symbol = _c_record_abi(),
                                      emitted_facts::Union{Nothing,AbstractDict}=nothing)
    abi in (:sysv, :win64, :aapcs64) ||
        throw(ArgumentError("unknown C record ABI `$abi`; expected :sysv, :win64 or :aapcs64"))

    # Track exported symbols
    exports = String[]

    # Header with metadata
    header = """
    # Auto-generated Julia wrapper for $(config.project.name)
    # Generated: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
    # Generator: RepliBuild Wrapper (Introspective: DWARF metadata)
    # Library: $(basename(lib_path))
    # Metadata: compilation_metadata.json

    module $module_name
    
    const Cintptr_t = Int
    const Cuintptr_t = UInt

    using Libdl
    import RepliBuild  # build-identity check: RepliBuild.SHA + pkgversion
    import Base: unsafe_convert

    # Resolve the library next to this file first: build artifacts travel as a
    # unit (wrapper + .so side by side, e.g. in ~/.replibuild/builds/<hash>/),
    # so the sibling copy is the one that belongs to this wrapper. The
    # generation-time absolute path is only a fallback — shared dirs like
    # ~/.replibuild/registry/julia/ get overwritten by later builds, stranding
    # any wrapper that baked them in.
    #
    # `repr` supplies the quotes AND the escaping. Hand-quoting as `\"\$(path)\"`
    # emits the path's own backslashes raw into generated Julia source, so on
    # Windows every wrapper baked `C:\\Users\\...` and failed to parse at `\\U`
    # ("invalid unicode escape sequence") — the generated module could not be
    # loaded at all. A path is data; it has to be escaped for the language it is
    # being written into, not concatenated into it.
    const LIBRARY_PATH = let baked = $(repr(abspath(lib_path)))
        # `directory` is this directory, unless a rebuild is replacing the set
        # while this file is being loaded.
        sibling = Base.joinpath($(OutputSets.LOOKUP), Base.basename(baked))
        Base.isfile(sibling) ? sibling : baked
    end
    const THUNKS_LIBRARY_PATH = let baked = $(repr(thunks_lib_path))
        sibling = Base.isempty(baked) ? \"\" : Base.joinpath(Base.dirname(LIBRARY_PATH), Base.basename(baked))
        !Base.isempty(sibling) && Base.isfile(sibling) ? sibling : baked
    end

    # Verify library exists
    if !Base.isfile(LIBRARY_PATH)
        Base.error("Library not found: \$LIBRARY_PATH (no sibling copy in \$(@__DIR__) either)")
    end

    $(_libc_free_block(lib_path))
    # ── Build identity ────────────────────────────────────────────────────────
    # This wrapper is portable SOURCE, but its contents are a snapshot of ONE
    # compilation: struct field offsets, blob byte sizes, enum values and the
    # sliced IR all come from the library named below. Point it at a different
    # build — a JLL, a distro package, a rebuild with different flags — and
    # nothing fails loudly; it just reads the wrong offsets. So the identity of
    # the library it was generated against travels with it.
    # Identity is the SHA-256 of the library file, not its GNU build ID. A build
    # ID only exists if the linker was asked for one, and the C bucket links
    # through Clang_unified_jll, which emits none by default — so that check sat
    # inert. A file hash needs no linker flag and behaves the same for C and C++.
    const BUILD_TARGET = \"$(Sys.MACHINE)\"
    const BUILD_GENERATOR = \"$(pkgversion(@__MODULE__) === nothing ? "" : pkgversion(@__MODULE__))\"
    const LIBRARY_SHA = \"$(_library_sha256(lib_path))\"

    \"\"\"
    Warn if this wrapper has drifted from what it was generated against.

    Two drifts, checked separately because they fail independently:

      * the LIBRARY changed under a wrapper that was not regenerated — struct
        offsets, enum values, blob sizes and any sliced IR go stale against the
        new binary;
      * the GENERATOR moved on under a library that did not — the wrapper is
        stale against RepliBuild's current codegen even though the .so matches.

    The file hash sees the first and is blind to the second; the version stamp
    is the reverse. Neither subsumes the other.

    Only warnings: a rebuild of the same source is usually fine, and refusing to
    load would break legitimate workflows. But layout drift is silent and
    unrecoverable at the call site, so the user gets told once. Tier 1, where
    this wrapper has any, protects itself separately and automatically through
    its own load-time symbol check.
    \"\"\"
    function _check_build_identity()
        if !Base.isempty(LIBRARY_SHA)
            actual = try
                Base.bytes2hex(Base.open(RepliBuild.SHA.sha256, LIBRARY_PATH))
            catch
                \"\"                                   # unreadable: nothing to compare
            end
            if !Base.isempty(actual) && actual != LIBRARY_SHA
                @warn \"\"\"
                $(module_name): the library loaded is NOT the build this wrapper was generated from.
                Struct layouts, enum values, blob sizes and any sliced IR in this wrapper are a
                snapshot of the original build; a mismatch can read wrong offsets with no error.
                Regenerate the wrapper against this library if the two are not known-compatible.\"\"\" *
                \"\\n  expected sha256: \$LIBRARY_SHA\\n  actual sha256:   \$actual\\n  library:         \$LIBRARY_PATH\" *
                \"\\n  generated for:   \$BUILD_TARGET by RepliBuild v\$BUILD_GENERATOR\"
            end
        end
        if !Base.isempty(BUILD_GENERATOR)
            running = try
                Base.string(Base.pkgversion(RepliBuild))
            catch
                \"\"                                   # RepliBuild absent: skip
            end
            if !Base.isempty(running) && running != BUILD_GENERATOR
                @warn \"\"\"
                $(module_name): this wrapper was generated by a different RepliBuild than the one loaded.
                The library itself may be fine — but codegen (struct layout, dispatch tiers, ABI
                handling) can have changed since, leaving this wrapper stale. Run wrap() again;
                a fix in what build() extracts also needs build(toml; clean=true) first.\"\"\" *
                \"\\n  wrapper generated by: RepliBuild v\$BUILD_GENERATOR\\n  currently loaded:     RepliBuild v\$running\"
            end
        end
        return nothing
    end

    # Flush C stdout so printf output appears immediately in the Julia REPL
    @inline _flush_cstdout() = ccall(:fflush, Cint, (Ptr{Cvoid},), C_NULL)

    \"\"\"
        with(s; field=value, ...) -> typeof(s)

    Copy a generated immutable struct with selected fields replaced — the
    idiomatic way to customize C `*Def`-style structs before passing them in:

        def = with(DefaultDef(); gravity = Vec2(0, -10))

    Padding fields are carried over untouched. Not exported; call as
    `$module_name.with(...)`.

    Byte-blob structs (a single `_data::NTuple{N,UInt8}`, used for layouts that
    could not be modelled field-by-field) have no real fields to rebuild from,
    so they are forwarded to `setproperties`, which writes at DWARF offsets.
    One verb either way. A field answers to its C name too.
    \"\"\"
    function with(s::T; kw...) where {T}
        Base.isempty(kw) && return s
        if Base.fieldnames(T) === (:_data,) && Base.isdefined(@__MODULE__, :setproperties)
            return setproperties(s; kw...)
        end
        # No local function here: a call of one reads as the construction of a
        # library type of its name (`_local_type_shadows`).
        _rb_c = Base.isdefined(@__MODULE__, :STRUCT_MEMBER_C_NAMES) ?
            Base.get(STRUCT_MEMBER_C_NAMES, Base.nameof(T), nothing) : nothing
        _rb_at = Base.map(Base.collect(Base.keys(kw))) do k
            i = Base.findfirst(==(k), Base.fieldnames(T))
            i === nothing && _rb_c !== nothing ?
                Base.findfirst(==(Base.get(_rb_c, k, k)), Base.fieldnames(T)) : i
        end
        # A record with a setter of its own takes names that are no field
        # (a C11 anonymous member's).
        if Base.any(Base.isnothing, _rb_at) && Base.isdefined(@__MODULE__, :setproperties) &&
           Base.hasmethod(setproperty, Base.Tuple{T, Base.Symbol, Any})
            return setproperties(s; kw...)
        end
        vals = Any[Base.getfield(s, f) for f in Base.fieldnames(T)]
        for ((k, v), i) in Base.zip(kw, _rb_at)
            i === nothing && Base.throw(ArgumentError(Base.string(T) * " has no field " * Base.string(k)))
            ft = Base.fieldtype(T, i)
            vals[i] = v isa ft ? v : Base.convert(ft, v)
        end
        return T(vals...)
    end

    """

    # Track if JIT is required (for virtual methods or complex ABI)
    requires_jit = false

    # Metadata section
    compiler_info = get(metadata, "compiler_info", Dict())
    lto_name = config.project.name

    # Every symbol the monolithic LTO module declares must resolve in the
    # consumer's process, or ORC deadlocks on first call instead of raising.
    # See _lto_unresolved_symbols. Whole-module, because the embedded module is
    # whole: over-demoting costs Tier 1 for this library and nothing else, and
    # the ccall path it falls back to is always correct.
    lto_unresolved = if config.link.enable_lto && !config.compile.aot_thunks
        _lto_unresolved_symbols(
            joinpath(get_output_path(config), "$(lto_name)_lto.ll"), lib_path)
    else
        String[]
    end
    if !isempty(lto_unresolved)
        @warn """
              Monolithic LTO (Tier 1 llvmcall) disabled for this wrapper: its LTO module
              declares $(length(lto_unresolved)) symbol(s) that '$(basename(lib_path))' and
              its dependencies cannot supply, and each would have deadlocked the JIT on
              first call rather than erroring. Those functions dispatch via ccall instead,
              which is always correct — only the zero-cost path is lost.

              On Windows this is expected for anything touching the C runtime: mingw links
              the CRT statically into the DLL, so the symbol is defined in the binary but
              not exported, and nothing in the process can bind it.""" symbols=lto_unresolved
    end

    lto_ir_block = if config.link.enable_lto && config.compile.aot_thunks
        # AOT thunks mode: skip monolithic LTO bitcode (avoids OOM/hang on large projects),
        # only load per-function thunks bitcode
        """
    const LTO_IR = UInt8[]  # Monolithic LTO disabled (AOT thunks mode)
    const THUNKS_LTO_IR_PATH = joinpath(@__DIR__, "$(lto_name)_thunks_lto.bc")
    const THUNKS_LTO_IR = isfile(THUNKS_LTO_IR_PATH) ? read(THUNKS_LTO_IR_PATH) : UInt8[]

    """
    elseif config.link.enable_lto && isempty(lto_unresolved)
        """
    # LTO: load LLVM bitcode at module parse time for Base.llvmcall zero-cost dispatch
    # Using bitcode (.bc) is significantly faster for Julia to parse than text IR (.ll)
    const LTO_IR_PATH = joinpath(@__DIR__, "$(lto_name)_lto.bc")
    const LTO_IR = isfile(LTO_IR_PATH) ? read(LTO_IR_PATH) : UInt8[]
    const THUNKS_LTO_IR_PATH = joinpath(@__DIR__, "$(lto_name)_thunks_lto.bc")
    const THUNKS_LTO_IR = isfile(THUNKS_LTO_IR_PATH) ? read(THUNKS_LTO_IR_PATH) : UInt8[]

    """
    elseif config.link.enable_lto
        # Pre-flight demotion: the bitcode is on disk but must not be bound.
        """
    const LTO_IR = UInt8[]  # LTO bitcode declares symbols this process cannot resolve
    const THUNKS_LTO_IR = UInt8[]

    """
    else
        """
    const LTO_IR = ""  # LTO disabled for this build
    const THUNKS_LTO_IR = ""

    """
    end
    metadata_section = """
    # =============================================================================
    # Compilation Metadata
    # =============================================================================

    const METADATA = Dict(
        "llvm_version" => "$(get(compiler_info, "llvm_version", "unknown"))",
        "clang_version" => "$(get(compiler_info, "clang_version", "unknown"))",
        "optimization" => "$(get(compiler_info, "optimization_level", "unknown"))",
        "target_triple" => "$(get(compiler_info, "target_triple", "unknown"))",
        "function_count" => $(get(metadata, "function_count", 0)),
        "generated_at" => "$(get(metadata, "timestamp", "unknown"))"
    )

    """ * lto_ir_block

    # Extract metadata
    functions = metadata["functions"]
    dwarf_structs = get(metadata, "struct_definitions", Dict())

    # =========================================================================
    # TIER 1 SLICE PRE-PASS (per-function llvmcall over bitcode slices)
    # =========================================================================
    # Slices every eligible function and returns `mangled => IR`; the emission
    # loop routes accepted functions through Base.llvmcall on the slice instead
    # of ccall. nothing ⇒ tier off. The `.ll` files are written afterwards by
    # _tier1_emit_slices!, from the post-dedup chunks, so only slices a call
    # site actually reads reach disk.
    tier1_slices = nothing
    tier1_const_owner = Dict{String,String}()   # _SLICE_* const => mangled symbol
    if config.wrap.tier1.enable && config.wrap.language == :c
        tier1_slices = _tier1_slice_prepass(config, functions, dwarf_structs, lib_path)
    else
        # Tier 1 off: clear any slices a previous Tier-1 wrap left behind.
        # The prepass owns the wipe when enabled; without this branch a config
        # flip from on to off ships orphan .ll files no call site reads
        # (found live on cjson, 84 orphans, 2026-07-31).
        rm(joinpath(get_output_path(config), "slices"), recursive=true, force=true)
    end

    # Layout registries shared between struct emission and function emission:
    # - resolved_layouts: julia struct name => (byte_size, alignment) for every
    #   struct emitted with VERIFIED named fields (eligible as inline members
    #   and ABI-exact for by-value crossings)
    # - blob_struct_sizes/float_risk also hold the named unions (bytes too).
    # - blob_struct_names/sizes/float_risk: structs that stayed opaque byte
    #   blobs; ≤16B float-bearing blobs may not cross the SysV ABI by value
    resolved_layouts = Dict{String,Tuple{Int,Int}}()
    blob_struct_names = Set{String}()
    blob_struct_sizes = Dict{String,Int}()
    # Named-field types whose Julia fields do NOT reproduce the SysV register
    # class — an opaque region standing in for a mixed float/integer aggregate,
    # and (transitively) anything that embeds one. Emission is topological, so
    # a member's risk is always known before its container is emitted.
    abi_class_risk = Set{String}()
    blob_float_risk = Dict{String,Bool}()
    # Per struct of fields: the byte ranges its explicit padding fields cover,
    # its members' included (`_c_padding_misstated`).
    explicit_pads = Dict{String,Vector{UnitRange{Int}}}()
    # A record's SysV eightbyte classes from its DWARF facts, whatever `abi` is:
    # whether a struct keeps its padding fields (`_c_padding_fields_dropped`)
    # must not depend on the host that wraps.
    _sysv_classes_any_host(key) = try
        v = JLCSIRGenerator.FunctionGen.sysv_record_abi(key, dwarf_structs)
        v.kind === :regs ? v.classes : nothing
    catch
        nothing
    end

    # Struct definitions
    # Collect all struct names from DWARF (excluding enums which have __enum__ prefix)
    struct_types = Set{String}()
    for (name, info) in dwarf_structs
        if !startswith(name, "__enum__") && haskey(info, "members")
            push!(struct_types, name)
        end
    end

    # Types an earlier library of the graph owns (TypeImports.jl): the pre-pass
    # gave their entries the owner's body for every reader of layouts, and
    # nothing in this wrapper defines them. Each emission loop below asks.
    _imported(k) = !_emits_type(k, get(dwarf_structs, k, nothing))
    imported_jl_names = Set{String}(_imported_type_names(dwarf_structs, _sanitize_c_type_name))
    # `__init__` checks the owners' manifests when there are any.
    _imports_init = isempty(imported_jl_names) ? "" : "\n_check_type_imports()"

    # Every record and enum is declared under `_sanitize_c_type_name` of its C
    # name, so a signature must spell it the same way. The metadata spells it
    # raw, and only names holding `<>`, `::` or other non-identifier characters
    # used to be re-spelled. A Julia keyword (`baremodule`) then reached a ccall
    # type position, and the wrapper failed to parse (abi_fuzz I1). Only names
    # the sanitizer changes are in the table, so an ordinary library's wrapper is
    # unchanged.
    _declared_as = Dict{String,String}()
    for k in keys(dwarf_structs)
        raw = String(chopprefix(String(k), "__enum__"))
        s = _sanitize_c_type_name(raw)
        s == raw || (_declared_as[raw] = s)
    end
    function _as_declared(t::AbstractString)::String
        m = match(r"^(Ptr|Ref)\{(.*)\}$", t)
        m === nothing && return get(_declared_as, t, String(t))
        return "$(m.captures[1]){$(_as_declared(m.captures[2]))}"
    end

    # =============================================================================
    # ENUM GENERATION (from DWARF)
    # =============================================================================

    # The enum section is held back as `_PendingEnum` records and rendered last
    # (`_render_enum_chunks`), once every other top-level name of the wrapper is
    # known: an enumerator that would rebind a record, a function, a global or
    # another enum's member is prefixed with its enum's name there. The text
    # still lands first in the file. Strings in this list are emitted verbatim.
    enum_chunks = _EnumChunk[]
    # The library's own spelling of each enum this module declares, beside the
    # name it is declared under, for the aliases that keep the spelling 4.6.0
    # declared it with (`_legacy_enum_type_aliases`).
    enum_raw_names = Pair{String,String}[]

    # Extract enums (stored with __enum__ prefix)
    enum_types = filter(k -> startswith(k, "__enum__"), keys(dwarf_structs))

    # Build set of enum names (without prefix) to exclude from struct generation
    enum_names = Set{String}()
    for enum_key in enum_types
        enum_name = replace(enum_key, "__enum__" => "")
        push!(enum_names, enum_name)
    end

    # Underlying-integer layout of each DWARF enum, for use as struct members
    enum_layouts = Dict{String,Tuple{Int,Int}}()
    for enum_key in enum_types
        enum_name = replace(enum_key, "__enum__" => "")
        ju = String(get(dwarf_structs[enum_key], "julia_type", "Int32"))
        (ju == "Any" || ju == "unknown") && (ju = "Int32")
        if haskey(_C_PRIM_FIELD_LAYOUT, ju)
            enum_layouts[_sanitize_c_type_name(enum_name)] = _C_PRIM_FIELD_LAYOUT[ju]
        end
    end

    if !isempty(enum_types)
        push!(enum_chunks, """
        # =============================================================================
        # Enum Definitions (from DWARF debug info)
        # =============================================================================

        """)

        # Across-enum dedup — the C mirror of GeneratorCpp.jl's. The loop below
        # drops repeated names and values WITHIN one enum; nothing watched for
        # the same member set arriving twice under two type names. A later
        # `@enum` rebinds every member, silently, and the module still loads:
        # onednn's `dnnl_f32` became a `key_type` (a std::map member typedef)
        # instead of a `dnnl_data_type_t`, so every ccall expecting the real
        # type raised MethodError. A C typedef'd enum can collide the same way,
        # and the two generators diverging on one decision is the failure this
        # codebase keeps re-learning.
        emitted_enum_sigs = Dict{Vector{Pair{String,Any}},String}()

        for enum_key in sort(collect(enum_types))
            enum_name = replace(enum_key, "__enum__" => "")
            enum_info = dwarf_structs[enum_key]
            # The type is declared as every signature and field spells it
            # (`_declared_as`): under the sanitizer's name. Declared raw, an
            # enum named `quote` or `macro` was text that does not parse, one
            # named `__` a type Julia refuses, and one named `primitive` left
            # its fields naming an empty placeholder `c_primitive`.
            jl_enum_name = _sanitize_c_type_name(enum_name)

            # Get enum metadata
            underlying_type = get(enum_info, "underlying_type", "int")
            julia_underlying = get(enum_info, "julia_type", "Int32")

            # Fallback to Int32 if type is unknown or Any
            if julia_underlying == "Any" || julia_underlying == "unknown"
                julia_underlying = "Int32"
            end

            enumerators = get(enum_info, "enumerators", [])

            # The owner's module defines it; `enum_layouts` above already has
            # its width for the fields of this type.
            _imported(enum_key) && continue
            push!(enum_raw_names, enum_name => jl_enum_name)

            if !isempty(enumerators)
                # Sanitize FIRST, then choose the shape. Both branches consume the
                # same pairs, so the emitted member spelling cannot depend on which
                # one runs — the bitflag path is a different container for identical
                # names and values, not a different naming decision. These are
                # the BASE names: `_render_enum_chunks` applies the collision
                # prefix and the keyword escape (`_enumerator_julia_name`).
                members = Pair{String,Any}[]
                seen_names = Set{String}()
                for enumerator in enumerators
                    name = _sanitize_enumerator(:c, get(enumerator, "name", "Unknown"))
                    name in seen_names && continue
                    push!(seen_names, name)
                    push!(members, name => _enumerator_value(get(enumerator, "value", 0), julia_underlying))
                end

                # Same member set already emitted under another name? Alias it,
                # do not re-bind every member. See the note at the loop head.
                enum_sig = sort(members, by=first)
                if haskey(emitted_enum_sigs, enum_sig)
                    canonical = emitted_enum_sigs[enum_sig]
                    if canonical != jl_enum_name
                        push!(enum_chunks, _PendingEnumAlias(jl_enum_name, canonical, """
                        # $enum_name is $canonical under a different DWARF spelling.
                        # Aliased rather than re-emitted: a second `@enum` would
                        # rebind every member name to this type and break ccalls
                        # expecting $canonical.
                        const $jl_enum_name = $canonical

                        """))
                    end
                    continue
                end
                emitted_enum_sigs[enum_sig] = jl_enum_name

                push!(enum_chunks, _PendingEnum(jl_enum_name,
                    "C enum: $enum_name (underlying type: $underlying_type)",
                    julia_underlying, members))
            else
                # Defined with no enumerators (`enum class byte : unsigned char
                # {};`): an integer type of its own. Never an alias of another
                # empty enum, which the member-set dedup above would make it.
                push!(enum_chunks, _PendingEnum(jl_enum_name,
                    "C enum: $enum_name (underlying type: $underlying_type, no enumerators)",
                    julia_underlying, Pair{String,Any}[]))
            end
        end

        push!(enum_chunks, "\n")
    end

    # =============================================================================
    # ENUM GENERATION (from Headers - supplementary)
    # =============================================================================
    # Add enums found in headers that weren't in DWARF (unused/optimized away)
    header_enums = get(metadata, "header_enums", Dict())
    if !isempty(header_enums)
        added_header_enums = 0
        # Sorted: emission order must not follow the Dict's (see the DWARF enums).
        for enum_name in sort!(collect(keys(header_enums)); by = string)
            members = header_enums[enum_name]
            # Skip if already defined from DWARF
            if enum_name in enum_names
                continue
            end

            if !isempty(members)
                if added_header_enums == 0
                    push!(enum_chunks, """
                    # =============================================================================
                    # Enum Definitions (from Headers - supplementary)
                    # =============================================================================
                    # These enums were not in DWARF (unused code eliminated by compiler)

                    """)
                end

                # Choose underlying type based on value range
                min_val = minimum(v for (_, v) in members)
                max_val = maximum(v for (_, v) in members)
                underlying = if min_val >= 0 && max_val > typemax(Int32)
                    "UInt32"
                elseif min_val < typemin(Int32) || max_val > typemax(Int32)
                    "Int64"
                else
                    "Cint"
                end

                # Sanitize first, then choose the shape — see the DWARF enum site
                # above. `emitted`, not `members`: the loop variable is taken.
                # Base names; the renderer prefixes and escapes.
                emitted = Pair{String,Any}[]
                seen_names = Set{String}()
                for (member_name, value) in members
                    n = _sanitize_enumerator(:c, member_name)
                    n in seen_names && continue
                    push!(seen_names, n)
                    push!(emitted, n => value)
                end

                push!(enum_raw_names, string(enum_name) => _sanitize_c_type_name(string(enum_name)))
                push!(enum_chunks, _PendingEnum(_sanitize_c_type_name(string(enum_name)),
                    "C enum: $enum_name (from header - not in DWARF)",
                    underlying, emitted))
                added_header_enums += 1
            end
        end

        if added_header_enums > 0
            push!(enum_chunks, "\n")
        end
    end

    # =============================================================================
    # STRUCT GENERATION (from DWARF)
    # =============================================================================

    # Create a mapping from sanitized Julia name back to raw C name for resolving dependencies
    julia_to_cpp_struct = Dict{String, String}()
    # Sorted, so of two names that sanitize alike the same one is kept every time.
    for struct_name in sort!(collect(struct_types))
        julia_to_cpp_struct[_sanitize_c_type_name(struct_name)] = struct_name
    end

    # Scan for ALL referenced struct types that need forward declarations.
    # This includes:
    # 1. Types referenced via Ptr{T} that have no DWARF definition (truly opaque)
    # 2. Types referenced via Ptr{T} that DO have definitions but may appear later
    #    in topological order (forward reference problem)
    # We use `mutable struct Foo end` for truly opaque types, and for defined types
    # we don't forward-declare (they'll be defined in topo order).
    opaque_structs = Set{String}()
    ptr_referenced_structs = Set{String}()  # Struct types referenced via Ptr{X}

    for (name, info) in dwarf_structs
        if !startswith(name, "__enum__") && haskey(info, "members")
            members = get(info, "members", [])
            for member in members
                julia_type = get(member, "julia_type", "Any")
                # Extract inner type from Ptr{T} (recursively for Ptr{Ptr{T}})
                inner = julia_type
                found_ptr = false
                while startswith(inner, "Ptr{") && endswith(inner, "}")
                    inner = inner[5:end-1]
                    found_ptr = true
                end

                # Scan for ALL struct type references in this julia_type
                # Handles: Ptr{Foo}, NTuple{N, Ptr{Foo}}, Ptr{Ptr{Foo}}, Ref{Foo}, etc.
                builtin_types = Set(["Cvoid", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Clong", "Culong", "Cshort", "Cushort",
                                     "Cchar", "Cuchar", "Cfloat", "Cdouble", "Bool", "UInt8", "Int8",
                                     "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64", "Csize_t",
                                     "Clonglong", "Culonglong", "Cptrdiff_t", "Cssize_t", "Cwchar_t",
                                     "Cstring", "Float32", "Float64", "ComplexF32", "ComplexF64",
                                     "Int128", "UInt128", "Any", "Nothing"])

                # Extract the base type by stripping known container prefixes
                base_ref = julia_type
                while true
                    if startswith(base_ref, "Ptr{") && endswith(base_ref, "}")
                        base_ref = base_ref[5:end-1]
                    elseif startswith(base_ref, "Ref{") && endswith(base_ref, "}")
                        base_ref = base_ref[5:end-1]
                    elseif startswith(base_ref, "NTuple{")
                        inner = peel_container_arg(base_ref)
                        if inner === nothing
                            break
                        end
                        base_ref = inner
                    else
                        break
                    end
                end
                
                base_ref = strip(base_ref)
                
                # If the inner type is not a builtin, register it
                if !(base_ref in builtin_types) && !isempty(base_ref)
                    # We compare the raw string with struct_types
                    if base_ref in struct_types
                        push!(ptr_referenced_structs, base_ref)
                    else
                        push!(opaque_structs, base_ref)
                    end
                end
            end
        end
    end

    # Also scan function parameter and return types for struct references.
    # Types like sqlite3_blob only appear in function signatures, not struct members.
    _builtin_types = Set(["Cvoid", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Clong", "Culong", "Cshort", "Cushort",
                          "Cchar", "Cuchar", "Cfloat", "Cdouble", "Bool", "UInt8", "Int8",
                          "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64", "Csize_t",
                          "Clonglong", "Culonglong", "Cptrdiff_t", "Cssize_t", "Cwchar_t",
                          "Cstring", "Float32", "Float64", "ComplexF32", "ComplexF64",
                                     "Int128", "UInt128", "Any", "Nothing"])
    for func in functions
        all_types = String[]
        for param in get(func, "parameters", [])
            push!(all_types, get(param, "julia_type", "Any"))
        end
        ret = get(func, "return_type", nothing)
        if !isnothing(ret)
            push!(all_types, get(ret, "julia_type", "Cvoid"))
        end
        for julia_type in all_types
            base_ref = julia_type
            while true
                if startswith(base_ref, "Ptr{") && endswith(base_ref, "}")
                    base_ref = base_ref[5:end-1]
                elseif startswith(base_ref, "Ref{") && endswith(base_ref, "}")
                    base_ref = base_ref[5:end-1]
                elseif startswith(base_ref, "NTuple{")
                    inner = peel_container_arg(base_ref)
                    if inner === nothing
                        break
                    end
                    base_ref = inner
                else
                    break
                end
            end
            base_ref = strip(base_ref)
            if !(base_ref in _builtin_types) && !isempty(base_ref)
                if base_ref in struct_types
                    push!(ptr_referenced_structs, base_ref)
                else
                    push!(opaque_structs, base_ref)
                end
            end
        end
    end

    struct_chunks = String[]
    # Records C aligns to 16 bytes or more, by Julia name (`_record_storage_align`),
    # declared after the structs (`_over_aligned_chunk`).
    over_aligned = Dict{String,Int}()
    union_accessor_chunks = String[]  # Deferred union accessors (emitted after all struct defs)
    # ...and those of the kinds of member that had none up to 5.1.0
    # (`_drop_shadowed_union_accessors!`).
    added_union_accessors = Set{String}()
    # The types of anonymous members, whose names the record around them sets
    # through a setter of their own; and what a byte blob's `getproperty` answers.
    anonymous_member_types = Set{String}(
        _sanitize_c_type_name(String(get(m, "julia_type", "")))
        for info in values(dwarf_structs) if info isa AbstractDict
        for m in get(info, "members", []) if get(m, "anonymous_member", false) == true)
    blob_answers = Dict{String,Vector{String}}()
    # The `get_`/`set_` functions of a bitfield record's plain members, which
    # give way to a library function of the same signature.
    bits_member_chunks = Set{String}()
    struct_member_fields = Dict{String,Set{String}}()  # the fields of a struct that are not padding
    blob_setters_emitted = false  # gates the one module-level `setproperties`
    field_setters_emitted = false  # gates the helper the field-struct setters call
    # The setters of the records `with` alone changes, written only beside a
    # `setproperties` (`_member_setter_chunk`).
    member_setters = String[]
    # Per byte blob, each member's C name => the name its accessors answer
    # (`_blob_member_name`): the layout table keys the member by it
    # (`_layout_chunk`'s `member_keys`). Also per struct of fields with two
    # members of one field name, each member's field (`_twin_member_fields`).
    blob_member_keys = Dict{String,Dict{String,String}}()

    # Emit forward declarations for:
    # 1. Truly opaque types (no DWARF definition) — as mutable struct
    # 2. Struct types referenced via Ptr{X} — as empty struct (will be redefined with fields later)
    # This ensures Ptr{X} fields can reference types defined later in the file.
    # BUT: skip forward declarations for types that will get a real DWARF definition,
    # since Julia doesn't allow redefining a struct with the same name.
    all_forward_decls = union(opaque_structs, ptr_referenced_structs)
    placeholder_sizes = _placeholder_sizes(metadata, _sanitize_c_type_name)

    # Build set of sanitized names that will get real DWARF definitions
    dwarf_defined_names = Set{String}()
    for (name, info) in dwarf_structs
        s = _sanitize_c_type_name(name)
        s = replace(s, "*" => "Ptr")
        s = replace(s, "&" => "Ref")
        s = replace(s, r"[^a-zA-Z0-9_]" => "_")
        push!(dwarf_defined_names, s)
    end
    # Also exclude enum names — they're already defined via @enum, under the
    # name a field or a signature spells them with.
    union!(dwarf_defined_names, enum_names)
    union!(dwarf_defined_names, (_sanitize_c_type_name(n) for n in enum_names))

    if !isempty(all_forward_decls)
        # The banner is taken back below when every candidate is filtered out.
        forward_banner_at = length(struct_chunks) + 1
        push!(struct_chunks, """
        # =============================================================================
        # Forward Declarations (Opaque + Ptr-referenced types)
        # =============================================================================

        """)
        seen_forward_decls = Set{String}()
        for name in sort(collect(all_forward_decls))
            # Skip blocklisted internal/system types
            name in _INTERNAL_TYPE_BLOCKLIST && continue

            # Sanitize
            s_name = _sanitize_c_type_name(name)
            s_name = replace(s_name, "*" => "Ptr")
            s_name = replace(s_name, "&" => "Ref")
            s_name = replace(s_name, r"[^a-zA-Z0-9_]" => "_")

            # Skip names that are Julia keywords or builtins
            if s_name in ("char", "int", "void", "bool", "float", "double", "long", "short")
                continue
            end

            # Skip duplicates (different C names can sanitize to the same Julia identifier)
            s_name in seen_forward_decls && continue
            push!(seen_forward_decls, s_name)

            # Skip forward declaration if this type will get a real DWARF definition later
            s_name in dwarf_defined_names && continue

            push!(struct_chunks, _placeholder_chunk(s_name, placeholder_sizes))
        end
        push!(struct_chunks, "\n")
        length(struct_chunks) == forward_banner_at + 1 &&
            deleteat!(struct_chunks, forward_banner_at:length(struct_chunks))
    end

    if !isempty(struct_types)
        push!(struct_chunks, """
        # =============================================================================
        # Struct Definitions (from DWARF debug info)
        # =============================================================================

        """)

        # Topologically sort structs by dependencies
        # Build dependency graph: struct_name => [dependencies]
        struct_deps = Dict{String, Set{String}}()
        struct_soft_deps = Dict{String, Set{String}}()

        for struct_name in struct_types
            deps = Set{String}()
            soft_deps = Set{String}()

            if haskey(dwarf_structs, struct_name)
                struct_info = dwarf_structs[struct_name]
                members = get(struct_info, "members", [])

                for member in members
                    julia_type = get(member, "julia_type", "Any")

                    # Extract type name from various wrapper types:
                    #   Ptr{Foo} -> Foo (soft dep)
                    #   NTuple{N, Foo} -> Foo (hard dep, needs full definition first)
                    #   Ref{Foo} -> Foo (hard dep)
                    #   Foo -> Foo (hard dep, direct by-value embedding)
                    dep_type = nothing
                    is_soft = false

                    if startswith(julia_type, "Ptr{")
                        inner = peel_container_arg(julia_type)
                        if inner !== nothing
                            dep_type = unwrap_foreign_type(inner)
                            is_soft = true
                        end
                    elseif startswith(julia_type, "NTuple{")
                        inner = peel_container_arg(julia_type)
                        if inner !== nothing
                            # `NTuple{N, Ptr{Later}}` does not need Later's layout, but
                            # Julia evaluates the name at struct-definition time.
                            # Order Later first. `_resolve_forward_ptr` rewrites
                            # a cycle to `Ptr{Cvoid}`.
                            if startswith(inner, "Ptr{")
                                dep_type = unwrap_foreign_type(inner)
                            else
                                dep_type = unwrap_foreign_type(inner)
                            end
                        end
                    elseif startswith(julia_type, "Ref{")
                        inner = peel_container_arg(julia_type)
                        if inner !== nothing
                            dep_type = unwrap_foreign_type(inner)
                        end
                    else
                        dep_type = julia_type
                    end

                    # An unnamed aggregate the build named with its record's name
                    # (`in__s::in_s_v`): the table is keyed by Julia names.
                    (dep_type !== nothing && occursin("::", dep_type)) &&
                        (dep_type = _sanitize_c_type_name(dep_type))
                    dep_type === nothing || (dep_type = _chosen_spelling(dep_type))
                    if !isnothing(dep_type) && haskey(julia_to_cpp_struct, dep_type)
                        cpp_dep = julia_to_cpp_struct[dep_type]
                        if cpp_dep != struct_name
                            if is_soft
                                push!(soft_deps, cpp_dep)
                            else
                                push!(deps, cpp_dep)
                            end
                        end
                    end
                end
            end

            struct_deps[struct_name] = deps
            struct_soft_deps[struct_name] = soft_deps
        end

        # Topological sort using Kahn's algorithm
        sorted_structs = String[]
        remaining_hard = Dict(k => copy(v) for (k, v) in struct_deps)
        remaining_soft = Dict(k => copy(v) for (k, v) in struct_soft_deps)

        while !isempty(remaining_hard)
            # Find structs with no hard AND no soft dependencies
            ready = [name for (name, deps) in remaining_hard if isempty(deps) && isempty(remaining_soft[name])]

            if isempty(ready)
                # Break soft dependency cycle: find structs with no hard dependencies
                ready = [name for (name, deps) in remaining_hard if isempty(deps)]
            end

            if isempty(ready)
                # Circular hard dependency - just take alphabetically first
                ready = [sort(collect(keys(remaining_hard)))[1]]
            end

            for name in sort(ready)
                push!(sorted_structs, name)
                delete!(remaining_hard, name)
                delete!(remaining_soft, name)

                # Remove this struct from all dependency lists
                for deps in values(remaining_hard)
                    delete!(deps, name)
                end
                for deps in values(remaining_soft)
                    delete!(deps, name)
                end
            end
        end

        # Helper to recursively flatten struct members from base classes
        function flatten_struct_members(s_name, visited=Set{String}())
            if s_name in visited
                return []
            end
            push!(visited, s_name)
            
            all_members = []
            if haskey(dwarf_structs, s_name)
                info = dwarf_structs[s_name]
                
                                own_members = get(info, "members", [])
                append!(all_members, own_members)
            end
            return all_members
        end

        # Pre-merge DWARF keys that sanitize to the same Julia name.
        # Multiple C++ template nesting depths (e.g., "Matrix<double,-1,-1> >" vs
        # "Matrix<double,-1,-1> > >") sanitize to the same identifier.
        # Keep the one with the largest byte_size and most members.
        best_dwarf_key = Dict{String, String}()  # sanitized_name -> best struct_name
        for struct_name in sorted_structs
            struct_name in enum_names && continue
            
            jname = _sanitize_c_type_name(struct_name)
            jname = replace(jname, "*" => "Ptr")
            jname = replace(jname, "&" => "Ref")
            jname = replace(jname, r"[^a-zA-Z0-9_]" => "_")
            
            if !haskey(best_dwarf_key, jname)
                best_dwarf_key[jname] = struct_name
            else
                old_key = best_dwarf_key[jname]
                if haskey(dwarf_structs, struct_name) && haskey(dwarf_structs, old_key)
                    old_info = dwarf_structs[old_key]
                    new_info = dwarf_structs[struct_name]
                    old_bs = try; s = get(old_info, "byte_size", "0"); startswith(string(s), "0x") ? parse(Int, string(s)[3:end], base=16) : parse(Int, string(s)); catch; 0; end
                    new_bs = try; s = get(new_info, "byte_size", "0"); startswith(string(s), "0x") ? parse(Int, string(s)[3:end], base=16) : parse(Int, string(s)); catch; 0; end
                    old_mc = length(get(old_info, "members", []))
                    new_mc = length(get(new_info, "members", []))
                    if new_bs > old_bs || (new_bs == old_bs && new_mc > old_mc)
                        best_dwarf_key[jname] = struct_name
                    end
                elseif haskey(dwarf_structs, struct_name) && !haskey(dwarf_structs, old_key)
                    best_dwarf_key[jname] = struct_name
                end
            end
        end

        seen_struct_defs = Set{String}()
        defined_struct_names = Set{String}()
        # A library record is measured without the system records that are here
        # only because a function points at one (`_adopt_pointee_records!`), so
        # none changes its shape by them; those see every layout.
        library_records = _library_records(dwarf_structs)
        pointee_layouts = Dict{String,Tuple{Int,Int}}()
        # The enums land before every struct in the file, so a field typed
        # `Ptr{E}` (`enum E *kinds`) names something already defined.
        union!(defined_struct_names, _pending_enum_type_names(enum_chunks))
        if @isdefined(seen_forward_decls)
            # Only seed with forward decls that were actually emitted (not DWARF-defined skips)
            for s in seen_forward_decls
                if !(s in dwarf_defined_names)
                    push!(defined_struct_names, s)
                end
            end
        end
        for struct_name in sorted_structs
            # Skip if this is actually an enum (enums are generated separately)
            if struct_name in enum_names
                continue
            end

            # Skip STL internal implementation types (they leak from DWARF when
            # template instantiation is forced, but are not useful to Julia users)

            # Skip compiler/libc internal types
            if struct_name in _INTERNAL_TYPE_BLOCKLIST
                continue
            end

            # Sanitize struct name for Julia (replace < > , with _)
            julia_struct_name = _sanitize_c_type_name(struct_name)
            julia_struct_name = replace(julia_struct_name, "*" => "Ptr")
            julia_struct_name = replace(julia_struct_name, "&" => "Ref")
            julia_struct_name = replace(julia_struct_name, r"[^a-zA-Z0-9_]" => "_")

            # Skip duplicate sanitized names — only process the "best" DWARF key
            # (the one with largest byte_size / most members)
            if julia_struct_name in seen_struct_defs
                continue
            end
            if haskey(best_dwarf_key, julia_struct_name) && best_dwarf_key[julia_struct_name] != struct_name
                continue
            end
            push!(seen_struct_defs, julia_struct_name)
            push!(defined_struct_names, julia_struct_name)
            pointee = _is_pointee(get(dwarf_structs, struct_name, nothing))
            layout_records = pointee ? dwarf_structs : library_records
            field_layouts = pointee ? merge!(pointee_layouts, resolved_layouts) : resolved_layouts

            # Imported: one `const` naming the owner's type is its whole definition
            # here. What a FIELD of this type measures as comes from the owner's
            # manifest, so a record embedding it still lays out exactly, and a
            # blob stays a blob for the by-value verdicts.
            if _imported(struct_name)
                imp = _import_of(dwarf_structs[struct_name])
                lay = get(imp, "layout", nothing)
                kind = String(get(imp, "kind", "struct"))
                if kind == "blob"
                    push!(blob_struct_names, julia_struct_name)
                    blob_struct_sizes[julia_struct_name] = _parse_dwarf_size(dwarf_structs[struct_name])
                    blob_float_risk[julia_struct_name] = get(imp, "class_risk", false) == true
                elseif lay isa AbstractVector && length(lay) == 2
                    field_layouts[julia_struct_name] = (Int(lay[1]), Int(lay[2]))
                end
                get(imp, "class_risk", false) == true && push!(abi_class_risk, julia_struct_name)
                continue
            end

            # A record C aligns to 16 bytes or more may be placed where C would
            # not put it; it is declared to `RepliBuild.AlignedRecords` after the
            # structs where Julia's placement falls short (`_over_aligned_chunk`
            # reads the final text and decides).
            let a = _record_storage_align(get(dwarf_structs, struct_name, nothing), layout_records;
                                          best_dwarf_key)
                a > 0 && (over_aligned[julia_struct_name] = a)
            end

            # Check if we have DWARF member information for this struct
            if haskey(dwarf_structs, struct_name)
                struct_info = dwarf_structs[struct_name]
                kind = get(struct_info, "kind", "struct")
                
                # SPECIAL HANDLING FOR UNIONS
                #
                # ANONYMOUS unions are deliberately excluded: this path emits a
                # `mutable struct` (its accessors need `pointer_from_objref`),
                # and a mutable type is a REFERENCE when used as a field, so it
                # can never be embedded in the parent that declared it — which is
                # the only thing an anonymous union is for. Those fall through to
                # the struct path, where overlapping members fail exact layout and
                # the opaque-region branch gives them an immutable, correctly
                # aligned, embeddable representation with `getproperty` accessors.
                #
                # So does a system union that is here because a function points at
                # one (`pthread_mutex_t`): an array of a `mutable struct` holds
                # references where C has the unions.
                if kind == "union" && get(struct_info, "anonymous", false) != true && !pointee
                    byte_size = _parse_dwarf_size(struct_info)
                    members = get(struct_info, "members", [])

                    if byte_size == 0
                        # Fallback if size missing
                        for m in members
                            m_size = get(m, "size", 0)
                            byte_size = max(byte_size, m_size)
                        end
                        if byte_size == 0; byte_size = 8; end # Panic fallback
                    end

                    push!(struct_chunks, """
                    # C union: $struct_name (size $byte_size bytes)
                    mutable struct $julia_struct_name
                        data::NTuple{$byte_size, UInt8}
                    end
                    $julia_struct_name() = $julia_struct_name(ntuple(i -> 0x00, $byte_size))

                    """)
                    push!(member_setters, _member_setter_chunk(julia_struct_name; signpost = false))
                    # A union is bytes too, and crosses by value as they do: the
                    # by-value verdict asks its size and whether a member is a
                    # float, as it asks a blob's. Left out of these tables, a
                    # union with a `float` in an eightbyte of its own, or with an
                    # unaligned member (`#pragma pack`), was passed in general
                    # registers where C reads an SSE register or the stack. Not
                    # in `blob_struct_names`: its field is `data`, and the
                    # accessors of a blob are not its own.
                    blob_struct_sizes[julia_struct_name] = byte_size
                    blob_float_risk[julia_struct_name] = _struct_has_float_member(struct_name, dwarf_structs)

                    # Collect all struct names being generated for reference
                    known_struct_names = Set{String}()
                    for sn in keys(dwarf_structs)
                        push!(known_struct_names, _sanitize_c_type_name(sn))
                    end

                    # Julia primitive types that are always available
                    julia_builtins = Set(["Cvoid", "Cint", "Cuint", "Cchar", "Cuchar",
                        "Cshort", "Cushort", "Clong", "Culong", "Clonglong", "Culonglong",
                        "Cfloat", "Cdouble", "Cstring", "Csize_t", "Cssize_t", "Cptrdiff_t",
                        "Bool", "Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32",
                        "Int64", "UInt64", "Float32", "Float64", "Nothing"])

                    # What a member that is no array is read as (`_union_member_type`).
                    _leaf = function (t, in_array)
                        startswith(t, "Vector{") && return nothing
                        # Sanitize member type name to match struct definitions
                        t = _sanitize_c_type_name(t)
                        # Check that Ptr{X} inner types are defined; fall back to Ptr{Cvoid} if not
                        ptr_match = match(r"^Ptr\{(.+)\}$", t)
                        if !isnothing(ptr_match)
                            in_array && return ("Ptr{Cvoid}", 0)      # as a byte blob reads one
                            inner = ptr_match.captures[1]
                            # Recursively unwrap nested Ptr{}
                            while (pm = match(r"^Ptr\{(.+)\}$", inner)) !== nothing
                                inner = pm.captures[1]
                            end
                            return (inner ∉ julia_builtins && inner ∉ known_struct_names ? "Ptr{Cvoid}" : t, 0)
                        end
                        (t in julia_builtins || haskey(_C_PRIM_FIELD_LAYOUT, t) || haskey(enum_layouts, t)) &&
                            return (t, 0)
                        t in known_struct_names || return nothing
                        # A named union is a `mutable struct`: built from its bytes.
                        u = _lookup_dwarf_agg(t, dwarf_structs, best_dwarf_key)
                        by_reference = u !== nothing && get(u, "kind", "struct") == "union" &&
                                       get(u, "anonymous", false) != true && !_is_pointee(u)
                        return (t, by_reference ? _parse_dwarf_size(u) : 0)
                    end

                    # Generate typed accessor functions for each union member
                    read_members = String[]
                    for m in members
                        m_name = get(m, "name", "")
                        m_julia_type = get(m, "julia_type", "Any")
                        if isempty(m_name) || m_julia_type == "Any"
                            continue
                        end
                        member_type = _union_member_type(m_julia_type, _leaf)
                        member_type === nothing && continue
                        added = _array_type_parts(m_julia_type) !== nothing || haskey(enum_layouts, member_type[1])
                        added && !_new_union_accessor(m) && continue

                        # Sanitize member name for Julia identifier
                        safe_m_name = replace(m_name, r"[^A-Za-z0-9_]" => "_")
                        # Scope accessor names to the union type to avoid collisions
                        # when multiple unions have members with the same name.
                        accessor_prefix = "$(julia_struct_name)_$(safe_m_name)"
                        accessors = _union_accessors(julia_struct_name, accessor_prefix, m_name, member_type[1];
                                                     elem_bytes = member_type[2])
                        append!(union_accessor_chunks, accessors)
                        added && union!(added_union_accessors, accessors)
                        push!(read_members, "s === :$m_name")
                        push!(exports, "get_$(accessor_prefix)")
                        push!(exports, "set_$(accessor_prefix)!")
                    end
                    _note_members_left_out!(struct_chunks, length(struct_chunks), members, read_members)

                    continue
                end

                # BUG FIX: Recursively get all members including base classes
                members = flatten_struct_members(struct_name)

                if !isempty(members)
                    # Sort members by offset to ensure correct order
                    sort!(members, by = m -> begin
                        off = get(m, "offset", "0x0")
                        isnothing(off) ? 0 : parse(Int, off)
                    end)

                    # Check if this struct has bitfield members
                    has_bitfields = any(m -> haskey(m, "bit_size"), members)

                    bits_header_at = length(struct_chunks) + 1
                    # The members with a `get_<name>` below; the rest get theirs
                    # with the setters, from the byte blob's accessors.
                    bits_getters = Set{String}()
                    if has_bitfields
                        byte_size = _parse_dwarf_size(struct_info)
                        if byte_size == 0; byte_size = 8; end

                        push!(blob_struct_names, julia_struct_name)
                        blob_struct_sizes[julia_struct_name] = byte_size
                        blob_float_risk[julia_struct_name] = _struct_has_float_member(struct_name, dwarf_structs)
                        push!(struct_chunks, """
                        # C struct with bitfields: $struct_name (size $byte_size bytes)
                        struct $julia_struct_name
                            _data::NTuple{$byte_size, UInt8}
                        end
                        $julia_struct_name() = $julia_struct_name(ntuple(i -> 0x00, $byte_size))

                        """)

                        # Generate accessor functions for each member
                        for member in members
                            member_name = get(member, "name", "unknown")
                            julia_type = get(member, "julia_type", "Any")
                            safe_member = replace(member_name, r"[^A-Za-z0-9_]" => "_")

                            # Sanitize julia_type to avoid < > in function signatures
                            sanitized_type = julia_type
                            if occursin(r"[<>]", julia_type)
                                if occursin(r"Ptr\{[^}]+\}", julia_type)
                                    type_match = match(r"Ptr\{([^}]+)\}", julia_type)
                                    if !isnothing(type_match)
                                        inner_type = String(type_match.captures[1])
                                        sanitized_type = "Ptr{$(_sanitize_c_type_name(inner_type))}"
                                    end
                                else
                                    sanitized_type = _sanitize_c_type_name(julia_type)
                                end
                            end
                            # A record or an enum, under the name it is declared
                            # with (`c_quote`, `c__`): spelled raw, a member of a
                            # type named `elseif` was text that does not parse.
                            julia_type = _as_declared(sanitized_type)

                            if haskey(member, "bit_size")
                                bit_size = member["bit_size"]

                                # Determine absolute bit offset
                                bit_offset = if haskey(member, "data_bit_offset")
                                    member["data_bit_offset"]
                                elseif haskey(member, "bit_offset_legacy")
                                    byte_off = _parse_int_or_hex(get(member, "offset", "0"))
                                    byte_off * 8 + member["bit_offset_legacy"]
                                else
                                    0
                                end

                                byte_pos = bit_offset >> 3
                                bit_within_byte = bit_offset & 7
                                mask = (1 << bit_size) - 1
                                # A signed field reads sign-extended as its declared
                                # type and its setter takes that type's range
                                # (`_bitfield_signed_type`); a `bool`'s setter stores
                                # `true` for any integer but zero, as C does.
                                signed_t = _bitfield_signed_type(member, dwarf_structs)
                                store_prelude = _bitfield_store_prelude("set_$(safe_member)", member, dwarf_structs)

                                # Getter with bit extraction
                                if bit_size <= 8 && bit_within_byte + bit_size <= 8
                                    # Single byte access
                                    getter_raw = "(getfield(s, :_data)[$(byte_pos + 1)] >> $bit_within_byte) & $(mask)"
                                    push!(struct_chunks, """
                                    \"\"\"Get bitfield `$(_doc_member_name(member_name))` ($bit_size bits) from `$julia_struct_name`.\"\"\"
                                    function get_$(safe_member)(s::$julia_struct_name)::$(something(signed_t, "UInt32"))
                                        return $(signed_t === nothing ? "UInt32($getter_raw)" :
                                                 _bitfield_sign_extend(getter_raw, bit_size, signed_t))
                                    end

                                    \"\"\"Set bitfield `$(_doc_member_name(member_name))` ($bit_size bits) in `$julia_struct_name` (returns new instance).\"\"\"
                                    function set_$(safe_member)(s::$julia_struct_name, v::Integer)::$julia_struct_name
                                    $(store_prelude)    data = collect(getfield(s, :_data))
                                        cleared = data[$(byte_pos + 1)] & ~UInt8($(mask) << $bit_within_byte)
                                        data[$(byte_pos + 1)] = cleared | UInt8((UInt32(v) & $(mask)) << $bit_within_byte)
                                        return $julia_struct_name(NTuple{$byte_size, UInt8}(data))
                                    end

                                    """)
                                else
                                    # Multi-byte bitfield — assemble exactly the spanned
                                    # bytes instead of loading a power-of-2 container.
                                    # A container that overhangs the spanned region can
                                    # read (getter) or WRITE (setter) past the struct
                                    # tail — an OOB heap write for fields near the end.
                                    n_bytes_span = (bit_within_byte + bit_size + 7) >> 3
                                    if byte_pos + n_bytes_span > byte_size
                                        @warn "Bitfield $member_name in $struct_name spans past DWARF byte_size ($byte_size B); clamping accessor to the recorded size"
                                        n_bytes_span = max(1, byte_size - byte_pos)
                                    end
                                    acc_type = n_bytes_span <= 8 ? "UInt64" : "UInt128"
                                    # Return the smallest unsigned type that fits the field
                                    ret_type = bit_size <= 16 ? "UInt16" :
                                               bit_size <= 32 ? "UInt32" : "UInt64"
                                    # Wrapping mask expression: valid up to bit_size == 64
                                    # ($acc_type(1) << 64 == 0, minus 1 wraps to all-ones)
                                    amask = "(($acc_type(1) << $bit_size) - $acc_type(1))"
                                    push!(struct_chunks, """
                                    \"\"\"Get bitfield `$(_doc_member_name(member_name))` ($bit_size bits) from `$julia_struct_name`.\"\"\"
                                    function get_$(safe_member)(s::$julia_struct_name)::$(something(signed_t, ret_type))
                                        data = getfield(s, :_data)
                                        acc = zero($acc_type)
                                        @inbounds for i in 0:$(n_bytes_span - 1)
                                            acc |= $acc_type(data[$(byte_pos + 1) + i]) << (8 * i)
                                        end
                                        return $(signed_t === nothing ? "$ret_type((acc >> $bit_within_byte) & $amask)" :
                                                 _bitfield_sign_extend("(acc >> $bit_within_byte) & $amask", bit_size, signed_t))
                                    end

                                    \"\"\"Set bitfield `$(_doc_member_name(member_name))` ($bit_size bits) in `$julia_struct_name` (returns new instance).\"\"\"
                                    function set_$(safe_member)(s::$julia_struct_name, v::Integer)::$julia_struct_name
                                    $(store_prelude)    data = collect(getfield(s, :_data))
                                        acc = zero($acc_type)
                                        @inbounds for i in 0:$(n_bytes_span - 1)
                                            acc |= $acc_type(data[$(byte_pos + 1) + i]) << (8 * i)
                                        end
                                        acc = (acc & ~($amask << $bit_within_byte)) | (((v % $acc_type) & $amask) << $bit_within_byte)
                                        @inbounds for i in 0:$(n_bytes_span - 1)
                                            data[$(byte_pos + 1) + i] = UInt8((acc >> (8 * i)) & 0xff)
                                        end
                                        return $julia_struct_name(NTuple{$byte_size, UInt8}(data))
                                    end

                                    """)
                                end
                                push!(exports, "get_$(safe_member)")
                                push!(exports, "set_$(safe_member)")
                            else
                                # Non-bitfield member in a bitfield struct — byte-offset accessor
                                byte_off = _parse_int_or_hex(get(member, "offset", "0"))
                                # The member type must be one the module will
                                # actually bind. `Any`/`NTuple` were the only
                                # exclusions, so a member whose struct type never
                                # gets defined (miniaudio: `memoryStream` typed
                                # ma_dr_flac__memory_stream) emitted an accessor
                                # naming an undeclared type — UndefVarError at
                                # include, whole module dead. dwarf_defined_names
                                # is computed BEFORE emission, so gating on it has
                                # no ordering hazard.
                                _acc_type_ok = julia_type in _JULIA_BUILTIN_TYPES ||
                                               julia_type in dwarf_defined_names ||
                                               !isnothing(match(r"^Ptr\{", julia_type))
                                if julia_type != "Any" && !startswith(julia_type, "NTuple{") && _acc_type_ok
                                    push!(struct_chunks, """
                                    \"\"\"Get non-bitfield member `$(_doc_member_name(member_name))` from `$julia_struct_name`.\"\"\"
                                    function get_$(safe_member)(s::$julia_struct_name)::$julia_type
                                        buf = collect(getfield(s, :_data))
                                        GC.@preserve buf begin
                                            p = pointer(buf) + $byte_off
                                            return unsafe_load(Ptr{$julia_type}(p))
                                        end
                                    end

                                    """)
                                    push!(bits_member_chunks, struct_chunks[end])
                                    push!(bits_getters, safe_member)
                                    push!(exports, "get_$(safe_member)")
                                end
                            end
                        end

                        # No `continue`: the byte blob path below writes
                        # `getproperty`, `setproperty` and what `with` needs, as
                        # for any record held as bytes, and the plain members'
                        # remaining `get_`/`set_` functions from those.
                    end

                    # Exact member-layout resolution: type every member with a
                    # Julia field type of known size+alignment — primitives,
                    # pointers, enums, NTuple{N,·}, and structs already emitted
                    # with verified named fields — then prove Julia's natural
                    # layout reproduces every DWARF offset and the total size.
                    # Anything unprovable keeps the opaque byte blob: exact or
                    # opaque, never approximate.
                    byte_size = _parse_dwarf_size(struct_info)
                    has_bitfields && byte_size == 0 && (byte_size = 8)   # as the struct above
                    layout_verified = false
                    struct_max_align = 1
                    exact_layout = _resolve_exact_layout(members, byte_size, field_layouts, enum_layouts)
                    if exact_layout !== nothing
                        members = exact_layout[1]
                        struct_max_align = exact_layout[2]
                        layout_verified = true
                    end

                    if !layout_verified && byte_size > 0
                        member_count = length(members)
                        _is_anon_agg = get(struct_info, "anonymous", false) == true || (pointee && kind == "union")
                        _float_risk = _struct_has_float_member(struct_name, dwarf_structs)

                        # An ANONYMOUS aggregate (a C11 `union {...};` member, or
                        # the type of a `union {...} u;` member) exists only to be
                        # EMBEDDED in its parent, so an align-1 `NTuple{N,UInt8}`
                        # is not good enough: it would under-align the parent and
                        # shift every field after it. When the alignment can be
                        # proven from DWARF, the region carries it in its element
                        # type and the aggregate becomes an ABI-exact embeddable
                        # member — which is what lets the parent keep its own named
                        # fields instead of collapsing to a blob (toml_datum_t).
                        #
                        # Withheld at ≤16 bytes with float risk: there the SysV
                        # register class depends on the real member types, and an
                        # integer-typed region would claim INTEGER where the struct
                        # travels in SSE. Those stay blobs so the existing
                        # by-value crossing guard still sees them.
                        _region = nothing
                        _region_align = 0
                        _all_float = _struct_all_float_members(struct_name, dwarf_structs)
                        if _is_anon_agg && !has_bitfields
                            _al = _dwarf_aggregate_align(julia_struct_name, layout_records,
                                                         best_dwarf_key, enum_layouts)
                            if _al !== nothing
                                _region = _aligned_region_storage(byte_size, _al;
                                                                  all_float=_all_float)
                                _region !== nothing && (_region_align = _al)
                            end
                        end

                        if has_bitfields
                            blob_header_at = bits_header_at
                        elseif _region !== nothing
                            _elem, _count = _region
                            field_layouts[julia_struct_name] = (byte_size, _region_align)
                            # MIXED float/non-float members: the region's single
                            # element type can only claim one SysV class for every
                            # eightbyte, and the real aggregate may split them
                            # (`union { double d; struct { int a; double b; } s; }`
                            # is INTEGER,SSE). Above 16 bytes it is MEMORY class on
                            # both views and none of this matters; at or below, the
                            # type is flagged so the by-value crossing guard still
                            # refuses loudly instead of miscompiling silently.
                            if byte_size <= 16 && _float_risk && !_all_float
                                push!(abi_class_risk, julia_struct_name)
                            end
                            blob_header_at = length(struct_chunks) + 1
                            push!(struct_chunks, """
                            # Anonymous C $kind: $struct_name ($member_count members,
                            # $byte_size-byte opaque region, alignment $_region_align)
                            struct $julia_struct_name
                                _data::NTuple{$_count, $_elem}
                            end

                            # Zero-initializer for $julia_struct_name
                            function $julia_struct_name()
                                return $julia_struct_name(ntuple(i -> $(_elem)(0), $_count))
                            end

                            """)
                        else
                            push!(blob_struct_names, julia_struct_name)
                            blob_struct_sizes[julia_struct_name] = byte_size
                            blob_float_risk[julia_struct_name] = _float_risk
                            blob_header_at = length(struct_chunks) + 1
                            push!(struct_chunks, """
                            # C struct: $struct_name ($member_count members, byte blob for ABI safety)
                            struct $julia_struct_name
                                _data::NTuple{$(byte_size), UInt8}
                            end

                            # Zero-initializer for $julia_struct_name
                            function $julia_struct_name()
                                return $julia_struct_name(ntuple(i -> 0x00, $byte_size))
                            end

                            """)
                        end

                        # Generate Base.getproperty accessor for named member access on byte-blob structs
                        _accessor_branches = String[]
                        # …and the matching writes. Built in the SAME loop off the
                        # same offset/type decision, so a member can never be
                        # readable but unsettable (see _blob_store_expr).
                        _setter_branches = String[]
                        _setter_delegates = String[]
                        _loadable_primitives = Dict(
                            "Cdouble" => ("Cdouble", 8), "Cfloat" => ("Cfloat", 4),
                            "Cint" => ("Cint", 4), "Cuint" => ("Cuint", 4),
                            "Clong" => ("Clong", sizeof(Clong)), "Culong" => ("Culong", sizeof(Culong)),
                            "Clonglong" => ("Clonglong", 8), "Culonglong" => ("Culonglong", 8),
                            "Cshort" => ("Cshort", 2), "Cushort" => ("Cushort", 2),
                            "Cchar" => ("Cchar", 1), "Cuchar" => ("Cuchar", 1),
                            "Csize_t" => ("Csize_t", 8), "Cptrdiff_t" => ("Cptrdiff_t", 8),
                            "Cssize_t" => ("Cssize_t", 8), "Bool" => ("Bool", 1),
                            "UInt8" => ("UInt8", 1), "Int8" => ("Int8", 1),
                            "UInt16" => ("UInt16", 2), "Int16" => ("Int16", 2),
                            "UInt32" => ("UInt32", 4), "Int32" => ("Int32", 4),
                            "UInt64" => ("UInt64", 8), "Int64" => ("Int64", 8),
                            "Float32" => ("Float32", 4), "Float64" => ("Float64", 8),
                        )
                        # Pre-compute in-context sizes for each member from offset gaps
                        _member_offsets = Int[]
                        for m in members
                            m_offset_str = get(m, "offset", nothing)
                            push!(_member_offsets, isnothing(m_offset_str) ? -1 : _parse_int_or_hex(m_offset_str))
                        end
                        # The name each member's branches answer: its C spelling,
                        # or the field namer's where that is not a symbol
                        # (`_blob_member_name`).
                        _blob_names = _blob_member_names(members, make_c_identifier)
                        for (mi, m) in enumerate(members)
                            m_name = _blob_names[mi]
                            isnothing(m_name) && continue
                            # A bitfield is read and written by its own accessors.
                            if haskey(m, "bit_size")
                                _safe = replace(String(m["name"]), r"[^A-Za-z0-9_]" => "_")
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        return get_$_safe(x)
                                    end""")
                                push!(_setter_delegates, """
                                    if s === :$m_name
                                        return set_$_safe(x, v)
                                    end""")
                                continue
                            end
                            m_offset = _member_offsets[mi]
                            m_offset < 0 && continue
                            m_julia_type = get(m, "julia_type", "")
                            m_c_type = strip(get(m, "c_type", ""))

                            # Compute available space for this member from offset gaps.
                            # Union members all sit at offset 0, so the gap to the
                            # "next" member is 0 — every one of them owns the whole
                            # aggregate instead.
                            available_size = byte_size - m_offset
                            if kind != "union"
                                next_offset = byte_size
                                for j in (mi+1):length(_member_offsets)
                                    if _member_offsets[j] >= 0
                                        next_offset = _member_offsets[j]
                                        break
                                    end
                                end
                                available_size = next_offset - m_offset
                            end

                            # Pointer types
                            # (the Ref temporary is the GC root that must be
                            # preserved — preserving `x`, an immutable value,
                            # would not keep the box alive)
                            if endswith(m_c_type, "*")
                                # Typed as a field of a struct is, once every
                                # type is written (`_type_blob_pointers!`).
                                _pt = _blob_pointer_mark(_as_declared(m_julia_type))
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        r = Ref(getfield(x, :_data))
                                        return GC.@preserve r unsafe_load(Ptr{$_pt}(pointer_from_objref(r) + $m_offset))
                                    end""")
                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :pointer))
                            # Primitive types we can unsafe_load directly
                            elseif haskey(_loadable_primitives, m_julia_type)
                                jt, _ = _loadable_primitives[m_julia_type]
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        r = Ref(getfield(x, :_data))
                                        return GC.@preserve r unsafe_load(Ptr{$jt}(pointer_from_objref(r) + $m_offset))
                                    end""")
                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :primitive; julia_type=jt))
                            # Enum members. `@enum T::U` is a primitive type of the
                            # underlying integer's size, so it loads like one — but it
                            # is not in _loadable_primitives, so every enum member of a
                            # blob struct used to be silently dropped (toml_datum_t
                            # lost `type`, which is the tag that says which union arm
                            # is live — the single most important field on the struct).
                            elseif haskey(enum_layouts, _sanitize_c_type_name(m_julia_type))
                                _ejt = _sanitize_c_type_name(m_julia_type)
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        r = Ref(getfield(x, :_data))
                                        return GC.@preserve r unsafe_load(Ptr{$_ejt}(pointer_from_objref(r) + $m_offset))
                                    end""")
                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :primitive; julia_type=_ejt))
                            # Fixed-size arrays (`char tag[16]`, `double raw[3]`) —
                            # NTuple loads directly and is exactly the member's size.
                            elseif startswith(m_julia_type, "NTuple{") &&
                                   match(r"^NTuple\{\d+,\s*(.+)\}$", m_julia_type) !== nothing &&
                                   haskey(_C_PRIM_FIELD_LAYOUT,
                                          String(strip(match(r"^NTuple\{\d+,\s*(.+)\}$", m_julia_type).captures[1])))
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        r = Ref(getfield(x, :_data))
                                        return GC.@preserve r unsafe_load(Ptr{$m_julia_type}(pointer_from_objref(r) + $m_offset))
                                    end""")
                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :primitive; julia_type=m_julia_type))
                            # `T *slots[4]` → `NTuple{4, Ptr{T}}`. Load as `Ptr{Cvoid}`:
                            # same width, and the pointee need not be declared yet.
                            elseif (let _el = peel_container_arg(m_julia_type)
                                    _el !== nothing && startswith(m_julia_type, "NTuple{") &&
                                        (startswith(_el, "Ptr{") || _el == "Cstring")
                                end)
                                _nm = match(r"^NTuple\{(\d+),", m_julia_type)
                                _load = _nm === nothing ? "Ptr{Cvoid}" : "NTuple{$(_nm.captures[1]), Ptr{Cvoid}}"
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        r = Ref(getfield(x, :_data))
                                        return GC.@preserve r unsafe_load(Ptr{$_load}(pointer_from_objref(r) + $m_offset))
                                    end""")
                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :primitive; julia_type=_load))
                            # `struct link links[8]`, `sh_reg r[6]`: the tuple a
                            # struct of fields has there. An element is a type
                            # emitted before this one with C's layout, a byte
                            # blob, or a named union, built from its bytes.
                            elseif _array_type_parts(m_julia_type) !== nothing
                                (_n, _el) = _array_type_parts(m_julia_type)
                                _es = _sanitize_c_type_name(_el)
                                _uinfo = haskey(resolved_layouts, _es) || _es in blob_struct_names ||
                                         haskey(enum_layouts, _es) ? nothing :
                                         _lookup_dwarf_agg(_es, dwarf_structs, best_dwarf_key)
                                _usize = _uinfo !== nothing && get(_uinfo, "kind", "struct") == "union" ?
                                         _parse_dwarf_size(_uinfo) : 0
                                if _uinfo === nothing ? (haskey(resolved_layouts, _es) || _es in blob_struct_names ||
                                                         haskey(enum_layouts, _es)) : _usize > 0
                                    (_g, _st) = _blob_array_branches("r", m_name, m_offset, _n, _es; elem_bytes = _usize)
                                    push!(_accessor_branches, _g)
                                    push!(_setter_branches, _st)
                                end
                            # Nested struct/union types — extract sub-blob
                            else
                                # Prefer the Julia type name: an anonymous aggregate
                                # is carried under a synthesized name that needs no
                                # sanitizing, and so is every plain C struct name.
                                m_sanitized = _sanitize_c_type_name(
                                    isempty(String(m_julia_type)) || m_julia_type == "Any" ?
                                    String(m_c_type) : String(m_julia_type))
                                # NOTE: this used to also require `m_sanitized !=
                                # m_c_type`, i.e. it only fired for names that HAD to
                                # be sanitized (C++ template spellings). Every plainly
                                # named nested struct — `toml_datum_t toptab;` — was
                                # therefore dropped from its parent's accessors. The
                                # dwarf_structs lookup below is the real guard.
                                if !isempty(m_sanitized)
                                    # Find the nested struct's byte_size using best_dwarf_key map
                                    nested_info = nothing
                                    best_key = get(best_dwarf_key, m_sanitized, nothing)
                                    if !isnothing(best_key) && haskey(dwarf_structs, best_key)
                                        nested_info = dwarf_structs[best_key]
                                    else
                                        # Fallback: search all structs for sanitized name match
                                        nested_info = _lookup_dwarf_agg(String(m_sanitized), dwarf_structs, best_dwarf_key)
                                    end
                                    if !isnothing(nested_info)
                                        nested_bs_str = get(nested_info, "byte_size", "0x0")
                                        nested_bs = isnothing(nested_bs_str) ? 0 :
                                            (startswith(string(nested_bs_str), "0x") ?
                                             parse(Int, string(nested_bs_str)[3:end], base=16) :
                                             parse(Int, string(nested_bs_str)))
                                        if nested_bs > 0
                                            if m_sanitized in blob_struct_names
                                                # Target is a byte-blob struct: its Julia bytes are
                                                # C's, so it is loaded whole (byte by byte through
                                                # `ntuple`, a 1768-byte one took 50 us)
                                                actual_size = min(nested_bs, available_size)
                                                if actual_size == nested_bs
                                                    push!(_accessor_branches, """
                                    if s === :$m_name
                                        r = Ref(getfield(x, :_data))
                                        return GC.@preserve r unsafe_load(Ptr{$m_sanitized}(pointer_from_objref(r) + $m_offset))
                                    end""")
                                                    push!(_setter_branches, _blob_store_expr(m_name, m_offset, :blob_struct_full;
                                                        struct_name=m_sanitized, nested_size=nested_bs))
                                                else
                                                    push!(_accessor_branches, """
                                    if s === :$m_name
                                        r = Ref(getfield(x, :_data))
                                        raw = GC.@preserve r ntuple(i -> unsafe_load(Ptr{UInt8}(pointer_from_objref(r) + $m_offset + i - 1)), $actual_size)
                                        padded = ntuple(i -> i <= $actual_size ? raw[i] : 0x00, $nested_bs)
                                        return $(m_sanitized)(padded)
                                    end""")
                                                    push!(_setter_branches, _blob_store_expr(m_name, m_offset, :blob_struct_partial;
                                                        struct_name=m_sanitized, nested_size=nested_bs, actual_size=actual_size))
                                                end
                                            else
                                                # Target is a normal typed struct — unsafe_load directly
                                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        r = Ref(getfield(x, :_data))
                                        return GC.@preserve r unsafe_load(Ptr{$m_sanitized}(pointer_from_objref(r) + $m_offset))
                                    end""")
                                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :typed_struct;
                                                    struct_name=m_sanitized))
                                            end
                                        end
                                    end
                                end
                            end
                        end
                        # C11 anonymous members inject their names into the
                        # enclosing scope — `n.x`, not `n._anon1.x`. A real member
                        # of THIS aggregate always wins (an injected name may never
                        # shadow a declared one), and each injected name is emitted
                        # once.
                        _real_names = Set{String}(String(get(m, "name", ""))
                                                  for m in members if !isnothing(get(m, "name", nothing)))
                        _injected = Set{String}()
                        for (mi, m) in enumerate(members)
                            get(m, "anonymous_member", false) == true || continue
                            _fname = _blob_names[mi]
                            isnothing(_fname) && continue
                            _inner = _sanitize_c_type_name(String(get(m, "julia_type", "")))
                            for _raw in _exposed_member_names(_inner, dwarf_structs, best_dwarf_key)
                                (_raw in _real_names || _raw in _injected) && continue
                                push!(_injected, _raw)
                                _nm = _blob_member_name(_raw, make_c_identifier)
                                push!(_accessor_branches, """
                                    if s === :$_nm
                                        return getproperty(getproperty(x, :$_fname), :$_nm)
                                    end""")
                                # An injected name writes through the member that
                                # declares it: set it on the inner value, then set
                                # that value back. Handled before the byte-write
                                # chain because it does not address `p` at all.
                                push!(_setter_delegates, """
                                    if s === :$_nm
                                        return setproperty(x, :$_fname, setproperty(getproperty(x, :$_fname), :$_nm, v))
                                    end""")
                            end
                        end

                        _note_members_left_out!(struct_chunks, blob_header_at, members, _accessor_branches;
                                                names = _blob_names)
                        blob_member_keys[julia_struct_name] = Dict{String,String}(
                            String(m["name"]) => n for (m, n) in zip(members, _blob_names) if n !== nothing)
                        _respelled = _member_respellings(filter(!isnothing, [get(m, "name", nothing) for m in members]),
                                                         sort!(collect(_injected)), make_c_identifier; fields = false)
                        if !isempty(_accessor_branches)
                            # Each branch is column-0 text; indented here to sit
                            # in the function body (whitespace only).
                            accessor_code = join(vcat(_respelling_lines(_respelled),
                                replace(join(_accessor_branches, "\n"), r"^(?=.)"m => "    ")), "\n")
                            push!(struct_chunks, """
                            function Base.getproperty(x::$julia_struct_name, s::Symbol)
                                s === :_data && return getfield(x, :_data)
                            $accessor_code
                                Base.error("type $julia_struct_name has no field \$s")
                            end

                            """)
                            blob_answers[julia_struct_name] = _branch_names(_accessor_branches)
                            push!(struct_chunks, _propertynames_chunk(julia_struct_name, blob_answers[julia_struct_name]))
                            filter!(!isempty, _setter_branches)
                            setter_code = _blob_setter_chunk(julia_struct_name, _setter_branches, _setter_delegates;
                                                              respelled = _respelled)
                            if !isempty(setter_code)
                                push!(struct_chunks, setter_code)
                                blob_setters_emitted = true
                            end
                        end
                        if has_bitfields
                            _chunks, _names = _bits_member_accessors(julia_struct_name, members, _blob_names,
                                                                     bits_getters, _accessor_branches, _setter_branches)
                            append!(struct_chunks, _chunks)
                            union!(bits_member_chunks, _chunks)
                            append!(exports, _names)
                        end

                        continue
                    end

                    # NOTE: packed structs (DWARF byte_size < natural aligned size)
                    # need no dedicated branch here — every `!layout_verified`
                    # struct with a positive byte_size already became an opaque
                    # blob (with getproperty accessors) in the branch above, which
                    # subsumes the old size-heuristic packed detection. Reaching
                    # this point means layout_verified == true or byte_size <= 0.

                    member_count = length(members)

                    current_offset = 0
                    pad_idx = 0
                    # The fields the library's own members are, so the padding
                    # this struct adds takes a name beside them (`_own_field_name`).
                    # Two members one field name would hold each keep their own
                    # (`_twin_member_fields`).
                    _twins = _twin_member_fields([String(get(m, "name", "unknown")) for m in members], make_c_identifier)
                    _field_of = _member_field_namer(_twins, make_c_identifier)
                    isempty(_twins) || (blob_member_keys[julia_struct_name] = _twins)
                    member_fields = Set{String}(_field_of(String(get(m, "name", "unknown"))) for m in members)
                    pad_ranges = UnitRange{Int}[]

                    # The padding this struct writes, and whether it may leave it
                    # out (`_c_padding_fields_dropped`): only a struct whose
                    # layout was proven, from its fields' Julia layouts.
                    drop_pads = false
                    if layout_verified
                        own_pads = UnitRange{Int}[]
                        fields = Tuple{Int,Int,Int}[]
                        end_offset = 0
                        for member in members
                            offset = _parse_int_or_hex(get(member, "offset", "0"))
                            offset > end_offset && push!(own_pads, end_offset:(offset - 1))
                            lay = _field_layout(String(get(member, "julia_type", "Any")),
                                                String(strip(replace(String(get(member, "c_type", "")), r"\bconst\b" => ""))),
                                                field_layouts, enum_layouts)
                            if lay === nothing
                                empty!(fields)
                                break
                            end
                            push!(fields, (offset, lay[2], lay[3]))
                            end_offset = max(end_offset, offset + lay[2])
                        end
                        byte_size > end_offset && push!(own_pads, end_offset:(byte_size - 1))
                        drop_pads = length(fields) == length(members) &&
                            _c_padding_fields_dropped(own_pads, _sysv_classes_any_host(struct_name), fields,
                                                      byte_size, _c_record_align(struct_info, layout_records;
                                                                                 best_dwarf_key = best_dwarf_key))
                    end

                    no_pads_note = drop_pads ?
                        "# No padding fields: Julia's alignment makes the same gaps, and\n" *
                        "# ccall then passes the struct in the registers C does.\n" : ""
                    push!(struct_chunks, """
                    # C struct: $struct_name ($member_count members)
                    $(no_pads_note)struct $julia_struct_name
                    """)

                    for member in members
                        member_name = get(member, "name", "unknown")
                        julia_type = get(member, "julia_type", "Any")
                        
                        offset = _parse_int_or_hex(get(member, "offset", "0"))
                        # The padding a member's own type carries, at this member.
                        let am = match(r"^NTuple\{(\d+),\s*([A-Za-z_][A-Za-z0-9_]*)\}$", String(julia_type)),
                            el = _as_declared(am === nothing ? String(julia_type) : String(am.captures[2])),
                            n = am === nothing ? 1 : parse(Int, am.captures[1])
                            if haskey(explicit_pads, el)
                                stride = get(field_layouts, el, (0, 0))[1]
                                for k in 0:n-1, r in explicit_pads[el]
                                    push!(pad_ranges, (offset + k * stride + first(r)):(offset + k * stride + last(r)))
                                end
                            end
                        end
                        
                        # Insert padding if needed (unless Julia's alignment makes
                        # the same gap: `drop_pads`)
                        if offset > current_offset && !drop_pads
                            pad_size = offset - current_offset
                            push!(pad_ranges, current_offset:(offset - 1))
                            push!(struct_chunks, "    $(_own_field_name("_pad_$(pad_idx)", member_fields))::NTuple{$(pad_size), UInt8}\n")
                            pad_idx += 1
                            current_offset = offset
                        elseif offset > current_offset
                            current_offset = offset
                        end

                        # Sanitize member name for Julia (replace invalid characters and keywords)
                        sanitized_name = _field_of(member_name)

                        # Sanitize member types that reference other structs with template syntax
                        # Only sanitize custom struct names, not built-in Julia types like NTuple
                        sanitized_type = julia_type

                        # Don't sanitize built-in Julia types (NTuple, Ptr{Cint}, etc.)
                        builtin_types = ["NTuple", "Ptr", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Cdouble", "Cfloat", "Clong", "Culong", "Cshort", "Cushort", "Cchar", "Cuchar", "Culonglong", "Clonglong", "Cvoid", "Csize_t", "Cptrdiff_t", "Cssize_t", "Cwchar_t", "Cstring", "Bool", "UInt8", "Int8", "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64", "Int128", "UInt128", "Float32", "Float64", "ComplexF32", "ComplexF64"]
                        is_builtin = any(startswith(julia_type, bt) for bt in builtin_types)

                        if !is_builtin || occursin(r"[<>]", julia_type)
                            if occursin(r"Ptr\{[^}]+\}", julia_type)
                                # Extract type from Ptr{Type} for custom struct references
                                type_match = match(r"Ptr\{([^}]+)\}", julia_type)
                                if !isnothing(type_match)
                                    inner_type = String(type_match.captures[1])
                                    # Only sanitize if inner type is a custom struct (contains template chars)
                                    if occursin(r"[<>]", inner_type)
                                        sanitized_inner = _sanitize_c_type_name(inner_type)
                                            sanitized_type = "Ptr{$sanitized_inner}"
                                    end
                                end
                            elseif occursin(r"[<>]", julia_type)
                                # Direct custom struct reference with template syntax
                                sanitized_type = _sanitize_c_type_name(julia_type)
                            end
                        end

                        # If the field is Ptr{X} and X hasn't been defined yet,
                        # substitute Ptr{Cvoid} to avoid UndefVarError (same ABI size).
                        sanitized_type = _resolve_forward_ptr(_chosen_spelling(sanitized_type), defined_struct_names)

                        push!(struct_chunks, "    $sanitized_name::$sanitized_type\n")
                        
                        # Update current offset
                        member_size = get(member, "size", 0)
                        # If size is 0 (e.g. unknown type), we can't reliably track offset
                        # But typically we rely on the next member's offset to insert padding
                        current_offset += member_size
                    end

                    # Add trailing padding if the struct size from DWARF is larger than the final offset
                    if byte_size > current_offset && !drop_pads
                        pad_size = byte_size - current_offset
                        push!(pad_ranges, current_offset:(byte_size - 1))
                        push!(struct_chunks, "    $(_own_field_name("_pad_tail", member_fields))::NTuple{$(pad_size), UInt8}\n")
                    end
                    struct_member_fields[julia_struct_name] = member_fields
                    isempty(pad_ranges) || (explicit_pads[julia_struct_name] = pad_ranges)

                    push!(struct_chunks, """
                    end

                    # Zero-initializer for $julia_struct_name
                    function $julia_struct_name()
                        ref = Ref{$julia_struct_name}()
                        GC.@preserve ref begin
                            ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), Base.unsafe_convert(Ptr{Cvoid}, ref), 0, sizeof($julia_struct_name))
                        end
                        return ref[]
                    end

                    """)

                    # A struct with real named fields still has to honour C11
                    # name injection: `union { ... };` with no member name puts
                    # its members in THIS scope. The synthetic `_anonN` field is
                    # the storage; these branches are the C-visible spelling.
                    # `getfield` fallthrough keeps every real field working, so
                    # this getproperty is purely additive.
                    _inject = Tuple{String,String}[]       # (C-visible name, field holding it)
                    _listed = String[]                     # those that can be read
                    _real_names = Set{String}(
                        _field_of(String(get(m, "name", "")))
                        for m in members if !isnothing(get(m, "name", nothing)))
                    _injected = Set{String}()
                    for member in members
                        get(member, "anonymous_member", false) == true || continue
                        _fname = get(member, "name", nothing)
                        isnothing(_fname) && continue
                        _fname = _field_of(String(_fname))
                        _inner = _sanitize_c_type_name(String(get(member, "julia_type", "")))
                        for _raw in _exposed_member_names(_inner, dwarf_structs, best_dwarf_key)
                            # A declared field of this struct always wins.
                            (_raw in _real_names || _raw in _injected) && continue
                            push!(_injected, _raw)
                            _nm = _blob_member_name(_raw, make_c_identifier)
                            push!(_inject, (_nm, _fname))
                            (!haskey(blob_answers, _inner) || _nm in blob_answers[_inner]) && push!(_listed, _nm)
                        end
                    end
                    _respelled = _member_respellings([String(get(m, "name", "unknown")) for m in members],
                                                     first.(_inject), _field_of; fields = true)
                    _was_bytes = byte_size > 0 &&
                                 _holds_enum_array(struct_info, dwarf_structs, best_dwarf_key, enum_layouts)
                    let _g = _field_getproperty_chunk(julia_struct_name, _respelled, _inject;
                                                      bytes = _was_bytes && !("_data" in member_fields) ? byte_size : 0)
                        isempty(_g) || push!(struct_chunks, _g)
                    end
                    let _n = _listed_names(_respelled, first.(_inject), _listed)
                        isempty(_n) || push!(struct_chunks, _propertynames_chunk(julia_struct_name, _n))
                    end
                    if _was_bytes
                        push!(struct_chunks, """
                        # From its bytes, as when this record was held as them.
                        function $julia_struct_name(_bytes::NTuple{$byte_size, UInt8})
                            r = Ref(_bytes)
                            return GC.@preserve r unsafe_load(Ptr{$julia_struct_name}(pointer_from_objref(r)))
                        end

                        """)
                    end
                    # `with` sets an anonymous member's names through this, and
                    # the member's own type sets them in its value.
                    if _was_bytes || !isempty(_inject) || julia_struct_name in anonymous_member_types
                        push!(struct_chunks, _field_setter_chunk(julia_struct_name; respelled = _respelled,
                                                                 injected = _inject))
                        field_setters_emitted = true
                        blob_setters_emitted = true
                    else
                        push!(member_setters, _member_setter_chunk(julia_struct_name; respelled = _respelled))
                    end

                    # Embedding a type whose region misstates its SysV class makes
                    # THIS struct misstate it too. Members are emitted first, so
                    # one hop per struct closes over the whole chain.
                    for member in members
                        _mt = _sanitize_c_type_name(String(get(member, "julia_type", "")))
                        if _mt in abi_class_risk
                            push!(abi_class_risk, julia_struct_name)
                            break
                        end
                    end

                    # Verified named-field structs become eligible as inline
                    # members of later structs (topological emission order) and
                    # are ABI-exact for by-value crossings.
                    if layout_verified
                        field_layouts[julia_struct_name] = (byte_size, struct_max_align)
                    end
                else
                    # Struct found but no members (empty struct or incomplete info)
                    # Use DWARF byte_size if available for correct ABI layout
                    opaque_size = _parse_dwarf_size(struct_info)
                    if opaque_size <= 0; opaque_size = 8; end
                    push!(struct_chunks, """
                    # Opaque struct: $struct_name (no member info, $opaque_size bytes from DWARF)
                    mutable struct $julia_struct_name
                        data::NTuple{$opaque_size, UInt8}
                    end

                    """)
                    push!(member_setters, _member_setter_chunk(julia_struct_name; signpost = false))
                end
            else
                # No DWARF info available — only safe behind Ptr{}, use pointer-sized placeholder
                push!(struct_chunks, """
                # Opaque struct: $struct_name (no DWARF info — use only via Ptr)
                mutable struct $julia_struct_name
                    data::NTuple{8, UInt8}
                end

                """)
                push!(member_setters, _member_setter_chunk(julia_struct_name; signpost = false))
            end
        end

        merge!(resolved_layouts, pointee_layouts)       # what every type measures as, from here on

        push!(struct_chunks, "\n")
        _type_blob_pointers!(struct_chunks,
                             union(_typed_return_names(join(struct_chunks)), _pending_enum_type_names(enum_chunks),
                                   _imported_value_type_names(dwarf_structs, _sanitize_c_type_name)))
    end

    # =============================================================================
    # GLOBAL VARIABLES GENERATION
    # =============================================================================
    
    global_vars = get(metadata, "globals", Dict())
    func_chunks = String[]

    if !isempty(global_vars)
        push!(func_chunks, """
        # =============================================================================
        # Global Variables
        # =============================================================================

        """)

        # Sorted: `globals` is a metadata Dict, iterated in hash order.
        for var_name in sort!(collect(keys(global_vars)); by = string)
            var_info = global_vars[var_name]
            julia_type = get(var_info, "julia_type", "Any")
            # Sanitize name. The value accessor and the pointer accessor are two
            # bindings, each screened on its own and both named from the
            # library's spelling: a value accessor the screen moves (`conf`
            # beside `struct conf`, as `conf_`) leaves `conf_ptr` its name.
            base_name = make_c_identifier(var_name)
            safe_name = _screened_function_name(base_name, var_name)
            ptr_name = _screened_function_name(base_name * "_ptr", var_name)

            # A global whose type didn't resolve cannot get a value getter:
            # `cglobal(..., Any)` + unsafe_load reads the memory as a boxed
            # Julia object pointer — garbage or a crash. Same for type names
            # that aren't clean Julia type expressions. Emit only the raw
            # pointer accessor for those.
            _type_usable = julia_type != "Any" && julia_type != "_UnsafeUnknown" &&
                           !occursin(r"[^A-Za-z0-9_{}, ]", julia_type)

            # A thread-local global is read through the accessor the build
            # compiled for it, in the calling thread (`_thread_local_global_chunk`).
            if _is_thread_local_global(var_info)
                push!(func_chunks, _thread_local_global_chunk(_type_usable ? safe_name : nothing, ptr_name,
                                                              var_name, julia_type, var_info))
                _type_usable && push!(exports, safe_name)
                push!(exports, ptr_name)
                continue
            end

            if _type_usable
                push!(func_chunks, """
                \"""
                    $safe_name()

                Get value of global variable `$var_name`.
                \"""
                function $safe_name()::$julia_type
                    ptr = cglobal((:$var_name, LIBRARY_PATH), $julia_type)
                    return unsafe_load(ptr)
                end

                \"""
                    $(ptr_name)()

                Get pointer to global variable `$var_name`.
                \"""
                function $(ptr_name)()::Ptr{$julia_type}
                    return cglobal((:$var_name, LIBRARY_PATH), $julia_type)
                end

                """)
                push!(exports, safe_name)
            else
                push!(func_chunks, """
                \"""
                    $(ptr_name)()

                Get pointer to global variable `$var_name` (type unresolved — raw pointer only).
                \"""
                function $(ptr_name)()::Ptr{Cvoid}
                    return cglobal((:$var_name, LIBRARY_PATH))
                end

                """)
            end

            push!(exports, ptr_name)
        end

        push!(func_chunks, "\n")
    end



    # Track exported function names
    # exports already initialized at top

    # Every type name the module will actually BIND, read back off the chunks
    # already emitted (enums + structs + forward declarations). Signature types
    # are resolved against this below: a `Ptr{X}` whose X is never declared is
    # an UndefVarError at module include, which kills the ENTIRE wrapper, not
    # just the one function.
    #
    # This is not hypothetical bookkeeping — `_INTERNAL_TYPE_BLOCKLIST`
    # deliberately suppresses the DECLARATION of system types that leak through
    # DWARF (`_IO_FILE` et al.), while nothing suppressed their USES, so any
    # library with a `FILE*` in its API generated an unloadable module
    # (miniaudio's ma_fopen/ma_wfopen, 2026-08-02). Degrading the pointer to
    # `Ptr{Cvoid}` is ABI-identical and keeps the function callable.
    emitted_type_names = _defined_type_names(join(enum_chunks) * join(struct_chunks))
    union!(emitted_type_names, imported_jl_names)     # the import `const` binds X
    # The enums are held back as pending records (`_PendingEnum`), which the
    # text scan above does not see: without their names a `Ptr{E}` was degraded
    # to `Ptr{Cvoid}` as if `E` were never declared.
    union!(emitted_type_names, _pending_enum_type_names(enum_chunks))
    # What a pointer or reference return may be typed with (`_typed_pointer_return`).
    typed_return_names = _typed_return_names(join(enum_chunks) * join(struct_chunks))
    union!(typed_return_names, _imported_value_type_names(dwarf_structs, _sanitize_c_type_name))
    union!(typed_return_names, _pending_enum_type_names(enum_chunks))

    # Union accessors were built during struct emission and screened against the
    # INTENDED struct set (`known_struct_names`). A type that was planned but
    # then skipped — dedup, blocklist, a DWARF-key collision — leaves an
    # accessor naming something the module never binds. Same class as the
    # signature fix, different path: miniaudio's `get_..._memoryStream` returned
    # `ma_dr_flac__memory_stream`, which no chunk defines. Drop those; the
    # member stays reachable through the parent struct's bytes.
    #
    # `_JULIA_TYPE_CTORS` is in the accepted set because the first regex, run
    # over `::Ptr{Cvoid}`, captures `Ptr` — the CONSTRUCTOR, not the type. No
    # wrapper defines `Ptr`, so screening it against `emitted_type_names`
    # rejected every pointer-typed accessor whatever its pointee, and the
    # emitter had already degraded genuinely-unresolvable pointees to
    # `Ptr{Cvoid}` before they got here. The second regex extracts the pointee,
    # which is the name that actually needs checking — so a `Ptr{X}` naming an
    # undeclared X is still caught, which is the miniaudio case above.
    rejected_type_names = Set{String}()
    filter!(union_accessor_chunks) do chunk
        used = String[]
        for re in (r"::([A-Za-z_][A-Za-z0-9_]*)", r"Ptr\{([A-Za-z_][A-Za-z0-9_]*)\}",
                   r"NTuple\{\d+, ([A-Za-z_][A-Za-z0-9_]*)", r"convert\(([A-Za-z_][A-Za-z0-9_]*),")
            for m in eachmatch(re, chunk)
                push!(used, m.captures[1])
            end
        end
        undeclared = filter(used) do t
            !(t in emitted_type_names || t in _JULIA_BUILTIN_TYPES || t in _JULIA_TYPE_CTORS)
        end
        union!(rejected_type_names, undeclared)
        isempty(undeclared)
    end
    _assert_no_bound_name_rejected(rejected_type_names, "Union accessor filter")

    # `_c_has_unaligned_field` per DWARF record, computed once: every function
    # that takes or returns the same record asks the same question.
    _unaligned_bdk = @isdefined(best_dwarf_key) ? best_dwarf_key : Dict{String,String}()
    _unaligned_memo = IdDict{Any,Union{Bool,Nothing}}()
    _rec_unaligned(info) = get!(_unaligned_memo, info) do
        _c_has_unaligned_field(info, dwarf_structs; best_dwarf_key = _unaligned_bdk)
    end
    # Whether C returns this record through a hidden pointer, on this target.
    # `info` is its DWARF entry, or `nothing` when that was not found.
    _ret_in_memory(size::Int, info) =
        _c_return_in_memory(size, info === nothing ? nothing : _rec_unaligned(info); abi)
    # The alignment C gives a record, and that of the Julia type emitted for it:
    # 1 for a byte blob, the proven field alignment for a struct of fields or an
    # aligned region, `nothing` for anything else (a `mutable` placeholder).
    _align_memo = IdDict{Any,Int}()
    _rec_align(info) = get!(_align_memo, info) do
        _c_record_align(info, dwarf_structs; best_dwarf_key = _unaligned_bdk)
    end
    # The same without the record's own attribute: what AAPCS64 reads for an
    # argument (`_c_register_pair_misplaced`).
    _unadjusted_memo = IdDict{Any,Int}()
    _rec_unadjusted_align(info) = get!(_unadjusted_memo, info) do
        _c_record_align(info, dwarf_structs; best_dwarf_key = _unaligned_bdk, own = false)
    end
    # Whether the record under a DWARF key is a homogeneous floating-point
    # aggregate by its facts (`aapcs64_record_abi`): `true`, `false`, or
    # `nothing` when the facts cannot say or there is no such record. Asked
    # under AAPCS64 alone (`_c_register_class_misstated`'s `hfa`).
    _hfa_memo = Dict{Any,Union{Bool,Nothing}}()
    _rec_hfa(key) = get!(_hfa_memo, key) do
        (abi === :aapcs64 && key isa AbstractString && haskey(dwarf_structs, key)) || return nothing
        v = try
            JLCSIRGenerator.FunctionGen.aapcs64_record_abi(key, dwarf_structs; ret = false)
        catch
            return nothing
        end
        v.kind === :hfa ? true : v.kind === :unknown ? nothing : false
    end
    # The record's SysV eightbyte classes from its facts (`sysv_record_abi`),
    # for a record that travels in registers; `nothing` for anything else (a
    # MEMORY record, unreadable facts, no such record). Asked under SysV alone
    # (`_c_register_class_misstated`'s `sysv_classes`).
    _sysv_classes_memo = Dict{Any,Union{Vector{Symbol},Nothing}}()
    _rec_sysv_classes(key) = get!(_sysv_classes_memo, key) do
        (abi === :sysv && key isa AbstractString && haskey(dwarf_structs, key)) || return nothing
        v = try
            JLCSIRGenerator.FunctionGen.sysv_record_abi(key, dwarf_structs)
        catch
            return nothing
        end
        v.kind === :regs ? v.classes : nothing
    end
    _stand_in_align(jname) =
        !(jname isa AbstractString) ? nothing :
        jname in blob_struct_names ? 1 :
        haskey(resolved_layouts, jname) ? resolved_layouts[jname][2] : nothing
    # The bytes of the tuple standing in for a bare vector (`NTuple{4, Float32}`),
    # or `nothing` for any other spelling.
    _c_stand_in_bytes(jname) = let m = match(r"^NTuple\{(\d+),\s*([A-Za-z0-9_]+)\}$", String(jname))
        m === nothing ? nothing : let el = get(_C_JULIA_SCALAR_BYTES, String(m.captures[2]), nothing)
            el === nothing ? nothing : parse(Int, m.captures[1]) * el
        end
    end

    # (`_declared_as` and `_as_declared`, the names a signature spells a record
    # or enum with, are defined ahead of the enum section: the accessors of a
    # record spell a member's type through them too.)
    # A copy: `params` shares its Dicts with the metadata.
    function _param_as_declared(p)
        q = copy(p)
        q["julia_type"] = _as_declared(String(get(p, "julia_type", "Any")))
        return q
    end

    # A parameter's `ccall` type, from its declared julia_type. The parameter
    # loop below spells each parameter so, and a callback's `@cfunction`
    # example spells the types of its signature so (`_callback_param_type`).
    function _ccall_param_type(julia_type::AbstractString, c_type_name::AbstractString)::String
        # A pointer to a type Julia cannot hold (`long double*`, `__int128*`) is
        # the address of a caller's buffer, as on the C++ side (`_pointee_safe_type`).
        julia_type = _pointee_safe_type(julia_type)
        # A `char` by value is the host's `char` (`_char_param_ctype`).
        julia_type = _char_param_ctype(julia_type, c_type_name)
        # Replace blocklisted internal types (e.g. _IO_FILE) with Cvoid
        let bm = match(r"^(Ref|Ptr)\{(.*)\}$", julia_type)
            if bm !== nothing && String(bm.captures[2]) in _INTERNAL_TYPE_BLOCKLIST
                julia_type = "Ptr{Cvoid}"
            end
        end

        # Sanitize C++ template types in parameter julia_type (e.g. "Ref{allocator<int> >}")
        if occursin(r"[<>]", julia_type)
            m = match(r"^(Ref|Ptr)\{(.*)\}$", julia_type)
            if m !== nothing
                wrapper_kw, inner = m.captures
                inner_safe = _sanitize_c_type_name(inner)
                julia_type = "$wrapper_kw{$inner_safe}"
            else
                julia_type = _sanitize_c_type_name(julia_type)
            end
        end
        # Also sanitize namespace separators (::) and other non-identifier chars
        # that can appear in Ptr{namespace::type} style references from DWARF
        # Allow spaces (e.g. "NTuple{4, UInt8}") to pass through unsanitized
        if occursin(r"::|[^A-Za-z0-9_{},\[\] ]", julia_type) && julia_type != "Any"
            m = match(r"^(Ref|Ptr)\{(.*)\}$", julia_type)
            if m !== nothing
                wrapper_kw, inner = m.captures
                inner_safe = _sanitize_c_type_name(inner)
                julia_type = isempty(inner_safe) ? "Ptr{Cvoid}" : "$wrapper_kw{$inner_safe}"
            else
                julia_type = _sanitize_c_type_name(julia_type)
            end
        end

        # Determine the actual C type for ccall
        # If julia_type is "Any" but c_type has a name, it's likely a struct
        actual_c_type = if julia_type == "Any" && !isempty(c_type_name) && c_type_name in struct_types
            _as_declared(c_type_name)  # the struct, as it is declared
        else
            julia_type
        end

        # Degrade Ptr{X} to Ptr{Cvoid} when X is never declared in this
        # module (blocklisted system type, or any name that reached a
        # signature without reaching the struct emitters). Same ABI.
        return _resolve_forward_ptr(actual_c_type, emitted_type_names)
    end
    _callback_type = _callback_param_type((jt, ct) -> _ccall_param_type(_as_declared(jt), ct),
                                          dwarf_structs)
    # The enums this module emits as open enums: a parameter of one takes an
    # integer too, converted to the enum, as C converts one implicitly.
    open_enum_names = _open_enum_type_names(enum_chunks)
    # The bitmask enums, integer aliases (`_bitflag_enum_chunk`): a parameter
    # of one is an integer parameter, converted to the integer it is an alias of.
    bitflag_enum_bases = _bitflag_enum_type_bases(enum_chunks)

    # =========================================================================
    # PER-FUNCTION BY-VALUE RECORD VERDICT — one answer for both emission paths
    # =========================================================================
    # The plain path below and the `[wrap.varargs]` branch (which `continue`s
    # before the plain path's guards, and until W5 applied only the conflict
    # trap) ask this about a function's by-value records:
    #
    #   * `blob_abi_offenders`: the register-window refusals. An opaque
    #     byte-blob struct inside the convention's window (`_c_class_window`:
    #     16 bytes on SysV, 64 on AAPCS64) with float members has unknowable
    #     register classes from its byte image (the record travels in SSE
    #     eightbytes or AAPCS64 floating registers, `NTuple{N,UInt8}` claims
    #     integer ones), and on SysV one with an unaligned member is MEMORY
    #     class where the blob classifies INTEGER. Either would silently read
    #     or write the wrong registers. Pointer crossings and blobs past the
    #     window (memory on both views) stay callable. Win64 gives a record no
    #     register class: C and Julia both pass and return it by size alone,
    #     so its window is empty (`_c_register_class_misstated`,
    #     `_c_blob_param_misclassified`).
    #   * `slot_traps` and `carriers`: a MEMORY-class record C passes in a
    #     stack slot aligned above 8 (`_c_byval_param_shape`). Julia's byval
    #     puts it at 8, one slot early whenever a stack-resident argument
    #     precedes it (W2). The compiler's own slot alignment (`byval_params`,
    #     matched to the parameters by `_c_byval_facts`) decides: a 16-aligned
    #     slot of an exact size goes through `_RB_ByVal16{N}` (`carriers`:
    #     parameter index => carrier type), anything else above 8 is refused
    #     with its reason.
    #   * `x87`: a `long double` crossing, the trap both generators emit.
    #   * `sret`: BRANCH 0's decision for the return, `nothing` or
    #     `(; type, size, align)`: a record C returns through a hidden pointer
    #     that Julia's own lowering would not pass (`_c_explicit_sret`), or
    #     whose buffer must be more aligned than the stand-in's
    #     (`_c_sret_buffer_align`, `align > 0`). `nothing` when any refusal
    #     above fires: a trap stub makes no call.
    #
    #   * `vector_offenders`: a SIMD vector crossing by value, bare or in a
    #     record, that ccall would place differently from C (see the block).
    #   * `pad_offenders`: a struct of fields whose padding, written as bytes,
    #     C passes in another register class or in none (`_c_padding_misstated`).
    #
    # `param_types` are the ccall types in parameter order (`_ccall_param_type`).
    needs_byval16 = Ref(false)
    # `FunctionGen.sysv_vector_misread` per DWARF record, computed once.
    _vector_memo = Dict{String,Union{String,Nothing}}()
    _vector_misread(key) = key isa AbstractString && haskey(dwarf_structs, key) ?
        get!(() -> JLCSIRGenerator.FunctionGen.sysv_vector_misread(key, dwarf_structs), _vector_memo, key) :
        nothing
    function _c_byvalue_verdict(func, param_types::Vector{String}, return_type)
        blob_abi_offenders = String[]
        let _rjt = String(get(return_type, "julia_type", "Any")),
            _rct = String(strip(replace(String(get(return_type, "c_type", "void")), r"\bconst\b" => "")))
            _rname = _rjt == "Any" ? _sanitize_c_type_name(_rct) : _rjt
            if haskey(blob_struct_sizes, _rname) && 1 <= get(blob_struct_sizes, _rname, 0) <= _c_class_window(abi)
                _rsz = blob_struct_sizes[_rname]
                _rinfo = get(dwarf_structs, _rct, nothing)
                _rkey = _rinfo !== nothing ? _rct : _fuzzy_dwarf_lookup(_rct, dwarf_structs)
                if _c_register_class_misstated(_rsz, get(blob_float_risk, _rname, true); abi, hfa = _rec_hfa(_rkey),
                                               sysv_classes = _rec_sysv_classes(_rkey))
                    # A record C returns through a hidden pointer has no register
                    # class to get wrong: the caller's buffer is exact even for a
                    # blob (BRANCH 0 passes it explicitly wherever Julia's own
                    # lowering would not). Only a register return is unfixable, and
                    # so is one whose class cannot be proven. Where C returns a
                    # record is per target; see `_c_return_in_memory`.
                    if _ret_in_memory(_rsz, _rinfo) !== true
                        push!(blob_abi_offenders, "returns `$_rname` by value")
                    end
                elseif abi === :sysv && _rinfo !== nothing && _ret_in_memory(_rsz, _rinfo) === nothing
                    # No float member, but no proof of the fields' alignment
                    # either: on SysV an unaligned field would make the record
                    # MEMORY class while its byte image comes back in registers.
                    # The parameter path refuses the same case
                    # (`_c_blob_param_misclassified`). Win64 decides by size
                    # alone, so `_c_return_in_memory` never answers `nothing`
                    # there; AAPCS64 answers it for every record over 16 bytes
                    # (an HFA or a hidden pointer, which the stand-in's fields
                    # settle), and an all-integer blob is no HFA.
                    push!(blob_abi_offenders, "returns `$_rname` by value")
                end
            end
            # Same refusal for a named-field struct that carries an opaque region
            # of mixed SysV class (see `abi_class_risk`): it has real fields, so
            # the blob test above never sees it, but its register class is just
            # as unknowable from the Julia side.
            if _rname in abi_class_risk && 1 <= get(resolved_layouts, _rname, (0, 0))[1] <= _c_class_window(abi) &&
               _c_register_class_misstated(resolved_layouts[_rname][1], true; abi,
                                           hfa = _rec_hfa(get(_unaligned_bdk, _rname, _rname)),
                                           sysv_classes = _rec_sysv_classes(get(_unaligned_bdk, _rname, _rname)))
                push!(blob_abi_offenders, "returns `$_rname` by value")
            end
        end
        # A ≤16B blob param with an unaligned member is MEMORY class in SysV —
        # passed on the stack — while its NTuple byte image classifies INTEGER
        # and travels in registers. That mismatch corrupts arguments silently
        # even with no float member, so trap it alongside the SSE-class
        # (float-risk) case. Aligned all-integer blobs classify INTEGER on both
        # views and stay callable; >16B blobs are MEMORY on both views. Win64
        # passes a record by size alone, as Julia passes the blob, so it has no
        # mismatch to trap. See `_c_blob_param_misclassified`; alignment is the
        # field type's (`_c_has_unaligned_field`), never its size.
        _blob_param_misaligned = function(jname::String)
            raw = get(_unaligned_bdk, jname, jname)
            info = get(dwarf_structs, raw, nothing)
            info === nothing && return false
            return _c_blob_param_misclassified(get(blob_struct_sizes, jname, 0), _rec_unaligned(info); abi)
        end
        for _pt in param_types
            if haskey(blob_struct_sizes, _pt) && 1 <= get(blob_struct_sizes, _pt, 0) <= _c_class_window(abi) &&
               (_c_register_class_misstated(blob_struct_sizes[_pt], get(blob_float_risk, _pt, true); abi,
                                            hfa = _rec_hfa(get(_unaligned_bdk, _pt, _pt)),
                                            sysv_classes = _rec_sysv_classes(get(_unaligned_bdk, _pt, _pt))) ||
                _blob_param_misaligned(_pt))
                push!(blob_abi_offenders, "takes `$_pt` by value")
            elseif _pt in abi_class_risk && 1 <= get(resolved_layouts, _pt, (0, 0))[1] <= _c_class_window(abi) &&
                   _c_register_class_misstated(resolved_layouts[_pt][1], true; abi,
                                               hfa = _rec_hfa(get(_unaligned_bdk, _pt, _pt)),
                                               sysv_classes = _rec_sysv_classes(get(_unaligned_bdk, _pt, _pt)))
                push!(blob_abi_offenders, "takes `$_pt` by value")
            end
        end

        # A struct of fields whose padding the emitter wrote as bytes, where C
        # passes that padding in another register class or in none
        # (`_c_padding_misstated`). SysV's alone, at 16 bytes or less: above
        # that the record is MEMORY on both views, Win64 passes by size, and
        # AAPCS64 by size unless every member is one floating type, which has
        # no padding.
        pad_offenders = String[]
        if abi === :sysv
            _pads_misstated = function (jname; ret::Bool = false)
                ranges = get(explicit_pads, jname, nothing)
                (ranges === nothing || !(1 <= get(resolved_layouts, jname, (0, 0))[1] <= 16)) && return false
                return _c_padding_misstated(ranges, _rec_sysv_classes(get(_unaligned_bdk, jname, jname)); ret)
            end
            let _rjt = String(get(return_type, "julia_type", "Any")),
                _rct = String(strip(replace(String(get(return_type, "c_type", "void")), r"\bconst\b" => "")))
                _rn = _rjt == "Any" ? _sanitize_c_type_name(_rct) : _rjt
                _pads_misstated(_rn; ret = true) && push!(pad_offenders, "returns `$_rn` by value")
            end
            for _pt in unique(param_types)
                _pads_misstated(_pt) && push!(pad_offenders, "takes `$_pt` by value")
            end
        end

        # A SIMD vector by value (`FunctionGen.crosses_as_vector`, which also
        # reads metadata from before `vector_size`). The Julia type standing in
        # for one is the `NTuple` of its lanes, which ccall classifies lane by
        # lane, while C classifies a vector by its size: `{<4 x float>}` goes
        # in XMM0 and XMM1 where C uses XMM0 alone. A vector returned by value
        # has no stand-in at all: its return type would be its C spelling
        # (`float[4]`), which Julia evaluates when the module loads, so the
        # whole wrapper failed to load, on both hosts. A vector argument, bare
        # or in a record, is misplaced on SysV only: Win64 passes it by size,
        # as Julia does (`FunctionGen.sysv_vector_misread`).
        vector_offenders = String[]
        slot_traps = String[]
        carriers = Dict{Int,String}()
        _vector_phrase(e) = let vs = get(e, "vector_size", nothing)
            "`$(get(e, "c_type", "?"))` ($(vs === nothing ? "" : "a $vs-byte ")SIMD vector)"
        end
        JLCSIRGenerator.FunctionGen.crosses_as_vector(return_type) &&
            push!(vector_offenders, "returns $(_vector_phrase(return_type)) by value")
        if abi === :sysv
            for p in get(func, "parameters", [])
                JLCSIRGenerator.FunctionGen.crosses_as_vector(p) &&
                    push!(vector_offenders, "takes $(_vector_phrase(p)) by value")
            end
            for _pt in param_types
                startswith(_pt, "Ptr{") && continue
                why = _vector_misread(get(_unaligned_bdk, _pt, _pt))
                why === nothing || push!(vector_offenders, "takes `$_pt` by value, $why")
            end
            # The return's record, when the spelling is one: a primitive,
            # pointer or void return used to scan every struct name through
            # `_fuzzy_dwarf_lookup`, once per function.
            let rct = String(strip(replace(String(get(return_type, "c_type", "void")), r"\bconst\b" => "")))
                if !(rct == "void" || isempty(rct) || occursin(r"[*&(\[]", rct) || _is_primitive_type(rct))
                    rkey = haskey(dwarf_structs, rct) ? rct : _fuzzy_dwarf_lookup(rct, dwarf_structs)
                    why = _vector_misread(rkey)
                    why === nothing || push!(vector_offenders, "returns `$rct` by value, $why")
                end
            end
        elseif abi === :aapcs64
            # AAPCS64 passes a bare vector in one vector register, and a record
            # that is a homogeneous vector aggregate in one per member; ccall
            # passes the `NTuple` standing in for a vector lane by lane (an HFA
            # of its lanes, one floating register each, or general registers),
            # and the thunk does not model the vector case either
            # (`aapcs64_record_abi`). Every vector crossing is refused.
            for p in get(func, "parameters", [])
                JLCSIRGenerator.FunctionGen.crosses_as_vector(p) &&
                    push!(vector_offenders, "takes $(_vector_phrase(p)) by value, $(_C_A64_VECTOR_WHY)")
            end
            for _pt in param_types
                startswith(_pt, "Ptr{") && continue
                JLCSIRGenerator.FunctionGen.holds_vector(get(_unaligned_bdk, _pt, _pt), dwarf_structs) &&
                    push!(vector_offenders, "takes `$_pt` by value, which holds a SIMD vector, $(_C_A64_VECTOR_WHY)")
            end
            let rct = String(strip(replace(String(get(return_type, "c_type", "void")), r"\bconst\b" => "")))
                if !(rct == "void" || isempty(rct) || occursin(r"[*&(\[]", rct) || _is_primitive_type(rct))
                    rkey = haskey(dwarf_structs, rct) ? rct : _fuzzy_dwarf_lookup(rct, dwarf_structs)
                    JLCSIRGenerator.FunctionGen.holds_vector(rkey, dwarf_structs) &&
                        push!(vector_offenders, "returns `$rct` by value, which holds a SIMD vector, $(_C_A64_VECTOR_WHY)")
                end
            end
        else
            # Win64 passes a bare vector by reference to a copy aligned to its
            # size, like a record over 8 bytes, never in a register: clang's
            # `take_v2f(<2 x float>)` reads through a pointer where ccall put
            # the lanes in RCX, and faulted. A vector of 16 bytes or more whose
            # tuple has its size crosses inside `_RB_ByVal16{N}` (the tuple's
            # own copy is 4-aligned, the carrier's 16, which is all Julia can
            # give: see `_c_byval_param_shape`). Refused: 8 bytes or less
            # (ccall passes a tuple that small in a register), a tuple that is
            # not the vector's size (`<3 x float>`: 16 bytes, a 12-byte tuple),
            # and a size this metadata does not record.
            for (i, p) in enumerate(get(func, "parameters", []))
                JLCSIRGenerator.FunctionGen.crosses_as_vector(p) || continue
                vs = JLCSIRGenerator.FunctionGen.vector_bytes(p)
                tup = i <= length(param_types) ? _c_stand_in_bytes(param_types[i]) : nothing
                if vs !== nothing && vs >= 16 && vs % 16 == 0 && tup == vs
                    carriers[i] = "_RB_ByVal16{$(vs ÷ 16)}"
                    needs_byval16[] = true
                    continue
                end
                why = vs === nothing ?
                    "whose size this metadata does not record; rebuild the package (delete .replibuild_cache/project_hash) and wrap again" :
                    vs <= 8 ? "which Win64 passes by reference to a copy where ccall passes a tuple of $vs bytes in a register" :
                    "whose Julia tuple ($(something(tup, "?")) bytes) is not the vector's size ($vs bytes)"
                push!(vector_offenders, "takes $(_vector_phrase(p)) by value, $why")
            end
        end

        # A MEMORY-class record in a stack slot C aligns above 8 (W2). The
        # parameters the DWARF model calls MEMORY, in order, are matched to the
        # `byval` parameters of the function's IR definition (`_c_byval_facts`):
        # the compiler's slot alignment is exact where DWARF is not (a `packed`
        # record with naturally placed members, an alignment only a typedef
        # carries). Without that record, the DWARF alignment decides between a
        # plain call and a refusal, never a carrier.
        if abi === :sysv
            memory_params = Tuple{Int,String}[]
            mem_info = Dict{Int,Any}()
            for (i, _pt) in enumerate(param_types)
                startswith(_pt, "Ptr{") && continue
                raw = get(_unaligned_bdk, _pt, _pt)
                info = get(dwarf_structs, raw, nothing)
                (info isa AbstractDict && haskey(info, "members")) || continue
                sz = _parse_dwarf_size(info)
                (sz > 0 && _ret_in_memory(sz, info) === true) || continue
                push!(memory_params, (i, raw))
                mem_info[i] = info
            end
            facts = _c_byval_facts(get(func, "byval_params", nothing), memory_params)
            for (i, raw) in memory_params
                info = mem_info[i]
                sz = _parse_dwarf_size(info)
                exact = facts !== nothing
                slot = exact ? facts[i] : _rec_align(info)
                shape = _c_byval_param_shape(sz, true, slot, exact; abi)
                shape === :own && continue
                placeholder = _stand_in_align(param_types[i]) === nothing
                if shape === :carrier && !placeholder
                    carriers[i] = "_RB_ByVal16{$(sz ÷ 16)}"
                    needs_byval16[] = true
                else
                    push!(slot_traps, _c_slot_trap_phrase(param_types[i], sz, slot, exact; placeholder))
                end
            end
        elseif abi === :aapcs64
            # AAPCS64: no slot and no copy to align (the copy's alignment is
            # read by no AArch64 load). What Julia's lowering can miss is the
            # even register pair a 16-aligned record of 16 bytes or less takes
            # (`_c_register_pair_misplaced`), decided by the record's
            # unadjusted alignment and the stand-in's.
            for (i, _pt) in enumerate(param_types)
                startswith(_pt, "Ptr{") && continue
                raw = get(_unaligned_bdk, _pt, _pt)
                info = get(dwarf_structs, raw, nothing)
                (info isa AbstractDict && haskey(info, "members")) || continue
                sz = _parse_dwarf_size(info)
                sz > 0 || continue
                sa = _stand_in_align(_pt)
                _c_register_pair_misplaced(sz, _rec_unadjusted_align(info), sa; abi) || continue
                push!(slot_traps, _c_register_pair_trap_phrase(_pt, sz; placeholder = sa === nothing))
            end
        else
            # Win64: a record by reference whose alignment the callee's loads
            # assume (`_c_byval_param_shape`): `{<4 x float>}` is read with
            # `movaps` from a copy Julia aligned to 4. The record's DWARF
            # alignment decides; a bare vector already has its carrier above.
            for (i, _pt) in enumerate(param_types)
                (startswith(_pt, "Ptr{") || haskey(carriers, i)) && continue
                raw = get(_unaligned_bdk, _pt, _pt)
                info = get(dwarf_structs, raw, nothing)
                (info isa AbstractDict && haskey(info, "members")) || continue
                sz = _parse_dwarf_size(info)
                sz > 0 || continue
                al = _rec_align(info)
                shape = _c_byval_param_shape(sz, !(sz in (1, 2, 4, 8)), al, false; abi)
                shape === :own && continue
                placeholder = _stand_in_align(_pt) === nothing
                if shape === :carrier && !placeholder
                    carriers[i] = "_RB_ByVal16{$(sz ÷ 16)}"
                    needs_byval16[] = true
                else
                    push!(slot_traps, _c_win64_copy_trap_phrase(_pt, sz, al; placeholder))
                end
            end
        end

        # BRANCH 0's return decision; its reasoning is at the branch. `c_safe`
        # (`is_c_lto_safe`) only nominates candidates: a return whose layout is
        # not natural.
        c_safe = is_c_lto_safe(func, dwarf_structs)
        sret_c_ret = get(return_type, "c_type", "void")
        cleaned_c_ret = String(strip(replace(sret_c_ret, r"\bconst\b" => "")))
        ret_struct_info = get(dwarf_structs, cleaned_c_ret, nothing)
        rs_size = ret_struct_info === nothing ? 0 : _parse_dwarf_size(ret_struct_info)
        sret_ret_type = return_type["julia_type"]
        if sret_ret_type == "Any" && sret_c_ret != "void"
            if haskey(dwarf_structs, sret_c_ret)
                sret_ret_type = _sanitize_c_type_name(sret_c_ret)
            else
                matched_key = _fuzzy_dwarf_lookup(sret_c_ret, dwarf_structs)
                if matched_key !== nothing
                    sret_ret_type = _sanitize_c_type_name(matched_key)
                end
            end
        end
        # A function that crosses a `long double` is a trap stub. BRANCH 0 must
        # leave it alone: its ccall would declare the `long double` as `Any`,
        # and `_assert_no_any_ccall_argument` would then refuse the whole
        # wrapper instead of one function (abi_fuzz C2).
        x87 = _x87_crossings(func)
        # A parameter the type map has no Julia type for (`_unmapped_crossings`)
        # and a 128-bit integer ccall would not place as C does
        # (`_c_int128_misplaced`): trap stubs, like `long double`'s. The
        # registers each parameter can take are an upper bound, exact for a
        # scalar and for a record whose SysV classes are known.
        fixed_params = [p for p in get(func, "parameters", []) if get(p, "name", "") != "varargs..."]
        unmapped = _unmapped_crossings(fixed_params, param_types)
        _gpr_upper = function (t::String)
            haskey(enum_layouts, t) && return 1               # an enum by value: its integer
            raw = get(_unaligned_bdk, t, t)
            info = get(dwarf_structs, raw, nothing)
            (info isa AbstractDict && haskey(info, "members")) || return _c_gpr_upper(t)
            classes = _rec_sysv_classes(raw)
            classes === nothing || return count(==(:int), classes)
            return _parse_dwarf_size(info) > 16 ? 0 : 2     # MEMORY, or a class not known
        end
        ret_jt = String(get(return_type, "julia_type", "Cvoid"))
        int128 = (ret_jt in _C_INT128_TYPES || any(in(_C_INT128_TYPES), param_types)) ?
            _c_int128_misplaced(param_types, Int[_gpr_upper(t) for t in param_types], ret_jt,
                                ret_struct_info !== nothing && _ret_in_memory(rs_size, ret_struct_info) !== false;
                                abi) : String[]
        sret_align = (ret_struct_info !== nothing && isempty(x87) &&
                      _ret_in_memory(rs_size, ret_struct_info) === true) ?
            _c_sret_buffer_align(_rec_align(ret_struct_info), _stand_in_align(sret_ret_type)) : 0
        needs_sret = isempty(x87) && (sret_align > 0 || (ret_struct_info !== nothing &&
            _c_explicit_sret(rs_size, _rec_unaligned(ret_struct_info); abi)))
        emit_sret = needs_sret && (!c_safe || rs_size <= 16 || sret_align > 0) &&
                    isempty(blob_abi_offenders) && isempty(pad_offenders) && isempty(vector_offenders) &&
                    isempty(slot_traps) && isempty(unmapped) && isempty(int128)
        sret = emit_sret ? (; type = String(sret_ret_type), size = rs_size, align = sret_align) : nothing
        return (; blob_abi_offenders, pad_offenders, vector_offenders, slot_traps, carriers, x87, unmapped,
                int128, sret, c_safe, cleaned_c_ret)
    end

    # What a callback passes by value that `@cfunction` would misplace
    # (`_CallbackTypes`): the verdict a plain call crossing the same types gets,
    # each refusal cut to the crossing it names.
    function _callback_misplaced(ret, params)::Vector{String}
        func = Dict{String,Any}("name" => "callback", "mangled" => "callback", "parameters" => params, "return_type" => ret)
        out = JLCSIRGenerator.FunctionGen.conflict_crossings(func, dwarf_structs)
        isempty(out) || return out
        for (e, how) in Iterators.flatten((((ret, "returns"),), ((p, "takes") for p in params)))
            t = String(e["julia_type"])
            t in emitted_type_names || continue             # a scalar or an address
            JLCSIRGenerator.FunctionGen.by_value_crossing(e["c_type"], dwarf_structs, Dict{String,Any}())[1] in (:layout, :enum) ||
                push!(out, "$how `$t` by value, whose layout is not known here")
        end
        isempty(out) || return out
        v = _c_byvalue_verdict(func, String[p["julia_type"] for p in params], ret)
        for phrase in Iterators.flatten((v.blob_abi_offenders, v.pad_offenders, v.vector_offenders, v.slot_traps, v.int128))
            m = match(r"^.*?\bby value\b", phrase)
            push!(out, m === nothing ? phrase : String(m.match))
        end
        # A small record C returns through a hidden pointer and Julia in registers.
        info = get(dwarf_structs, v.cleaned_c_ret, nothing)
        info isa AbstractDict && haskey(info, "members") &&
            _c_explicit_sret(_parse_dwarf_size(info), _rec_unaligned(info); abi) &&
            push!(out, "returns `$(ret["julia_type"])` by value")
        return out
    end
    _callback_types = _CallbackTypes(_callback_type, () -> emitted_type_names, _callback_misplaced)

    for func in functions
        func_name = func["name"]
        mangled = func["mangled"]
        demangled = func["demangled"]

        # No DIE describes this symbol, and it is no alias of a function that
        # has one: the signature in hand is a guess from the name (no
        # parameters, `Cint`), so the function is refused where it is defined
        # (`_lacks_debug_info`).
        if _lacks_debug_info(func)
            stub_name = _julia_function_name(func_name, mangled)
            push!(func_chunks, _no_debug_info_stub(stub_name, mangled, demangled, metadata, generate_docs))
            push!(exports, stub_name)
            continue
        end

        # =========================================================
        # TIERED DISPATCH DECISION
        # =========================================================
        
        # BUG FIX: Make copies to allow modification (injecting 'this', refining types) without affecting metadata
        params = copy(func["parameters"])
        return_type = copy(func["return_type"])
        is_vararg = get(func, "is_vararg", false)
        if !isempty(_declared_as)
            return_type["julia_type"] = _as_declared(String(get(return_type, "julia_type", "Cvoid")))
            params = Any[_param_as_declared(p) for p in params]
        end

        # BUG FIX: Refine return types (Ptr{Cvoid} -> Ptr{Struct})
        # If c_type indicates a pointer to a known struct, but julia_type is generic Ptr{Cvoid}, fix it.
        c_ret = get(return_type, "c_type", "")
        j_ret = get(return_type, "julia_type", "")
        
        if (j_ret == "Ptr{Cvoid}" || j_ret == "Any") && endswith(c_ret, "*")
             base_c = strip(c_ret[1:end-1])
             # Remove const/struct/class prefixes
             base_c = replace(base_c, r"^(const\s+|struct\s+|class\s+)+" => "")
             base_c = strip(base_c)
             
             if base_c in struct_types && !(base_c in _INTERNAL_TYPE_BLOCKLIST)
                 # Sanitize
                 safe_base = _sanitize_c_type_name(base_c)
                 return_type["julia_type"] = "Ptr{$safe_base}"
             end
        end

        # Replace blocklisted internal types in return type (e.g. Ptr{_IO_FILE} -> Ptr{Cvoid})
        let rm = match(r"^(Ref|Ptr)\{(.*)\}$", get(return_type, "julia_type", "Cvoid"))
            if rm !== nothing && String(rm.captures[2]) in _INTERNAL_TYPE_BLOCKLIST
                return_type["julia_type"] = "Ptr{Cvoid}"
            end
        end

        # A pointer return the steps above left untyped takes the type its
        # declaration names (`_typed_pointer_return`): `glfwCreateWindow` is
        # `Ptr{GLFWwindow}`, the type its parameters already had.
        let jt = String(get(return_type, "julia_type", "Cvoid"))
            if occursin(r"^(Ptr\{)*(Cvoid|Any)\}*$", jt)
                typed = _typed_pointer_return(String(get(return_type, "c_type", "")),
                                              typed_return_names, _sanitize_c_type_name)
                typed === nothing || (return_type["julia_type"] = typed)
            end
        end

        # BUG FIX: Sanitize return types that are template instantiations (e.g. Box<double> -> Box_double)
        # This handles by-value returns of template types
        ret_type_str = get(return_type, "julia_type", "Cvoid")
        if occursin(r"[<>]", ret_type_str) && !startswith(ret_type_str, "Ptr{") && !startswith(ret_type_str, "Ref{")
            safe_ret = _sanitize_c_type_name(ret_type_str)
            return_type["julia_type"] = safe_ret
        end

        # =========================================================
        # VARARGS INTERCEPTION
        # =========================================================
        if is_vararg
            # Sanitize function name for Julia (same logic as below)
            va_julia_name = _julia_function_name(func_name, mangled)

            overloads = get(config.wrap.varargs_overloads, func_name, Vector{Vector{String}}())
            if isempty(overloads)
                @warn "Varargs function '$func_name' has no overloads configured in [wrap.varargs]. Generating base wrapper only."
            end

            # THE FIXED PARAMS STILL NEED THE UNDECLARED-TYPE DEGRADATION.
            # This branch `continue`s past the emission loop below, and that is
            # where `_resolve_forward_ptr` runs — so a variadic function whose
            # FIXED parameters name a blocklisted system type shipped it raw.
            # libcurl's `curl_mfprintf(FILE *fd, const char *fmt, ...)` emitted
            # `fd::Ptr{_IO_FILE}` into an @ccall and killed the whole module at
            # include: the miniaudio class of 2026-08-02, reappearing on the one
            # path that skips the fix. Same shape as the Cstring-policy bug —
            # a branch that emits and `continue`s past shared policy.
            # `_ccall_param_type` is the plain path's whole parameter step: the
            # degradation, the blocklist, template sanitizing, and a by-value
            # record named only by its `c_type`.
            va_params = [copy(p) for p in params]
            for p in va_params
                p["name"] == "varargs..." && continue
                p["julia_type"] = _ccall_param_type(String(something(get(p, "julia_type", nothing), "Ptr{Cvoid}")),
                                                    String(something(get(p, "c_type", nothing), "")))
                # An open enum takes an integer too, as in the plain path, and
                # a bitmask enum is an integer parameter.
                p["julia_type"] in open_enum_names && (p["open_enum"] = true)
                haskey(bitflag_enum_bases, p["julia_type"]) &&
                    (p["bitflag_base"] = bitflag_enum_bases[p["julia_type"]])
            end
            va_return = copy(return_type)
            va_return["julia_type"] = _resolve_forward_ptr(get(va_return, "julia_type", "Cvoid"),
                                                           emitted_type_names)

            # `Any` IS NOT AN EMITTABLE CCALL RETURN TYPE — it is a crash.
            # `@ccall f(...)::Any` tells Julia the callee returns a
            # `jl_value_t*`, so the returned integer is dereferenced as a Julia
            # object: SIGSEGV inside dispatch, nowhere near the call. The
            # emission loop below never hits this because it BRANCHES on
            # `julia_return_type == "Any"` (that is its struct-return signal);
            # this path had no such branch and spliced the word straight into
            # the @ccall. libcurl shipped 18 of them — every `curl_*_setopt`
            # and `curl_easy_getinfo`, i.e. the entire configuration API.
            #
            # `Any` here means "the mapper could not name the type", and for an
            # enum return the real name is sitting in `c_type`. Prefer it when
            # the module actually emitted it (`curl_easy_setopt` → `CURLcode`,
            # which is what the non-variadic siblings already return); fall back
            # to Cvoid, which discards a value rather than corrupting one.
            if get(va_return, "julia_type", "") in ("Any", "unknown")
                cand = _sanitize_c_type_name(get(va_return, "c_type", ""))
                va_return["julia_type"] = cand in emitted_type_names ? cand : "Cvoid"
            end

            # The plain path's verdict on the fixed parameters and the return
            # (`_c_byvalue_verdict`), applied here too: the trap stubs in the
            # plain path's order (`long double`, then the register window, then
            # the stack slot), an over-aligned record inside its carrier, and
            # BRANCH 0's explicit sret. This branch used to `continue` past all
            # of them and @ccall the record by name (W5).
            va_fixed = [p for p in va_params if p["name"] != "varargs..."]
            vd = _c_byvalue_verdict(func, [String(p["julia_type"]) for p in va_fixed], va_return)
            for (i, carrier) in vd.carriers
                va_fixed[i]["byval_carrier"] = carrier
            end
            va_trap = !isempty(vd.x87) ? (n -> _x87_trap_body(n, vd.x87)) :
                      !isempty(vd.blob_abi_offenders) ? (n -> _c_blob_trap_body(n, vd.blob_abi_offenders; abi)) :
                      !isempty(vd.pad_offenders) ? (n -> _c_padding_trap_body(n, vd.pad_offenders)) :
                      !isempty(vd.vector_offenders) ? (n -> _c_vector_trap_body(n, vd.vector_offenders)) :
                      !isempty(vd.slot_traps) ? (n -> _c_slot_trap_body(n, vd.slot_traps; abi)) :
                      !isempty(vd.int128) ? (n -> _c_int128_trap_body(n, vd.int128)) :
                      !isempty(vd.unmapped) ? (n -> _unmapped_trap_body(n, vd.unmapped)) : nothing
            va_code, va_exports = generate_vararg_wrappers(
                func_name, mangled, va_julia_name,
                va_params, va_return, overloads,
                generate_docs, demangled, :c,
                cstring_free=get(config.wrap.cstring_owned, func_name, ""),
                conflicts=JLCSIRGenerator.FunctionGen.conflict_crossings(func, dwarf_structs),
                trap=va_trap, sret=vd.sret
            )
            push!(func_chunks, va_code)
            append!(exports, va_exports)
            continue  # Skip normal wrapper generation
        end

        # Build parameter list with ergonomic types
        param_names = String[]
        param_types = String[]  # C types for ccall
        julia_param_types = String[]  # Julia types for function signature (may differ)
        needs_conversion = Bool[]
        # Per parameter: the expression a pointer to plain `char` is bound to
        # (`_cstring_param_arg`: a string with `Cstring` semantics), or nothing.
        cstring_args = Union{Nothing,String}[]

        # A PARAMETER NAMED AFTER A TYPE IN THE CCALL TUPLE SHADOWS THAT TYPE.
        # `struct bufq *bufq` is ordinary C — the parameter and its struct share
        # a name — and it emitted
        #     function f(bufq::Any, ...)
        #         ccall(..., (Ptr{bufq}, ...), bufq, ...)
        # where `Ptr{bufq}` resolves to the LOCAL, not the type. Julia refuses
        # the method with "could not evaluate ccall argument type (it might
        # depend on a local variable)" — and because ccall resolves its argument
        # tuple EAGERLY at method definition, that one function takes the ENTIRE
        # module down at include, exactly like the undeclared-type class
        # `_assert_wrapper_loadable` was built for. Found via libcurl: 26
        # functions over 5 type names (dynhds, cshutdn, bufq, cpool, ssl_peer),
        # all 1004 of its functions dead on it. Reproduced with no library in
        # play, so it is the generator's bug and not curl's.
        #
        # Collected from the julia_type strings rather than from a struct
        # registry: what matters is only what LANDS in the tuple. `Ptr` and the
        # C scalar aliases come along, which is correct — a parameter named
        # `Ptr` or `Csize_t` would shadow just as fatally.
        _ccall_type_names = Set{String}()
        for p in params, m in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", get(p, "julia_type", ""))
            push!(_ccall_type_names, m.match)
        end
        for m in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", get(return_type, "julia_type", "Cvoid"))
            push!(_ccall_type_names, m.match)
        end

        for (i, param) in enumerate(params)
            # The library's name, as an identifier, where it can be an
            # argument's name (`_argument_name`): not a name Julia refuses or
            # the body is written with, not one an earlier parameter has, and
            # not a type the ccall tuple names (see above).
            safe_name = _argument_name(make_c_identifier(param["name"]), i;
                                       taken = param_names, avoid = _ccall_type_names)
            push!(param_names, safe_name)
            actual_c_type = _ccall_param_type(param["julia_type"], get(param, "c_type", ""))
            push!(param_types, actual_c_type)
            push!(cstring_args, _cstring_param_arg(safe_name, String(get(param, "c_type", "")), actual_c_type))

            # Map C integer types to natural Julia types with range checking
            if actual_c_type in _C_INTEGER_PARAM_CTYPES
                # An enum passes too (`_C_INTEGER_PARAM`): C converts one to
                # an integer silently, and `Cint(key)` below is defined for it.
                push!(julia_param_types, _C_INTEGER_PARAM)
                push!(needs_conversion, true)
            elseif actual_c_type in ("Cfloat", "Cdouble")
                # Same ergonomics as the integer path: accept any Real
                # (1/60 is Float64, literals are often Int) and convert.
                push!(julia_param_types, "Real")
                push!(needs_conversion, true)
            elseif actual_c_type in open_enum_names
                # An open enum by value takes any integer too, converted by
                # the enum's own constructor (any value of its width), as C
                # converts an integer to an enum implicitly.
                push!(julia_param_types, "Union{$actual_c_type, Integer}")
                push!(needs_conversion, true)
            elseif haskey(bitflag_enum_bases, actual_c_type)
                # A bitmask enum is an integer alias (`const VTermModifier =
                # Cuint`), so typed as itself it took only that exact integer
                # type and `0` was a `MethodError`. It is an integer
                # parameter, converted below to the integer it is an alias of.
                push!(julia_param_types, _C_INTEGER_PARAM)
                push!(needs_conversion, true)
            elseif startswith(actual_c_type, "Ptr{")
                # Relax pointer types to Any to allow Managed wrappers via Base.unsafe_convert
                push!(julia_param_types, "Any")
                push!(needs_conversion, false)
            else
                push!(julia_param_types, actual_c_type)
                push!(needs_conversion, false)
            end
        end

        # Julia function name. Shared with GeneratorCpp — see
        # `_julia_function_name` (Wrapper/Utils/FunctionNames.jl). The C copy of this list had
        # already drifted from the C++ one (no `@`, no `~`).
        julia_name = _julia_function_name(func_name, mangled)

        # Build function signature using ergonomic Julia types
        param_sig_parts = String[]
        for (name, typ) in zip(param_names, julia_param_types)
            if name == "varargs..."
                push!(param_sig_parts, name)
            else
                push!(param_sig_parts, "$name::$typ")
            end
        end
        param_sig = join(param_sig_parts, ", ")

        # Documentation
        doc_comment = ""
        if generate_docs
            # Build detailed argument documentation, detecting function pointers
            arg_docs = String[]
            callback_docs = String[]

            for param in params
                _param_docs!(arg_docs, callback_docs, param, metadata, registry, _callback_types)
            end

            # Build the docstring. Struct returns carry julia_type "Any" in the
            # metadata even though codegen resolves the concrete struct — show
            # the resolved name, not the sentinel.
            doc_ret = String(return_type["julia_type"])
            # Cstring returns are copied to String (NULL → nothing) — document
            # what the wrapper actually returns, not the C-level type.
            doc_ret == "Cstring" && (doc_ret = "Union{String,Nothing}")
            if doc_ret == "Any"
                _doc_rct = String(strip(replace(String(get(return_type, "c_type", "")), r"\bconst\b" => "")))
                if !isempty(_doc_rct) && (_doc_rct in struct_types || haskey(dwarf_structs, _doc_rct))
                    doc_ret = _sanitize_c_type_name(_doc_rct)
                end
            end
            doc_parts = """
            \"\"\"
                $julia_name($param_sig) -> $doc_ret

            Wrapper for `$demangled`

            $(_arguments_doc(arg_docs))# Returns
            - `$doc_ret`"""

            # Add callback documentation if any
            doc_parts *= _callback_section(callback_docs)

            doc_parts *= """


            # Metadata
            - Mangled symbol: `$mangled`
            \"\"\"
            """

            # Chomp the heredoc's trailing newline. Every splice site emits
            # `$doc_comment\nfunction ...`, so a docstring that ends in a
            # newline puts a BLANK LINE between itself and the definition —
            # and Julia's docstring attachment does not survive that. It fails
            # silently: the string is evaluated as a no-op literal and the
            # function ships undocumented. See _cstring_wrapper_pair, which
            # has always closed its `_ptr` docstring tight against `function`.
            doc_comment = chomp(doc_parts)
        end

        # =========================================================
        # PER-FUNCTION C SAFETY DECISION
        # =========================================================
        # C-specific gate: only packed struct returns and union-by-value
        # returns are unsafe.  Unlike C++ (which routes to MLIR), C thunks
        # are compiled by the same Clang that built the library — no LLVM
        # version mismatch, no sanitizing needed.  DAG is not wired to the
        # C path — Julia's internal LLVM handles the C ABI natively.
        # One verdict for the function's by-value records, shared with the
        # varargs path (`_c_byvalue_verdict` above): the SysV register-window
        # refusals, the over-aligned stack slots and their carriers, `long
        # double`, and BRANCH 0's return shape.
        (; blob_abi_offenders, pad_offenders, vector_offenders, slot_traps, carriers, x87, unmapped, int128, sret,
           c_safe, cleaned_c_ret) = _c_byvalue_verdict(func, param_types, return_type)
        # The ccall's parameter types and argument expressions, each
        # over-aligned record inside its carrier (`_rb_byval16`).
        ccall_param_types = [get(carriers, i, t) for (i, t) in enumerate(param_types)]
        ccall_arg_exprs = [haskey(carriers, i) ? "_rb_byval16($n, $(carriers[i]))" :
                           something(cstring_args[i], n)
                           for (i, n) in enumerate(param_names)]

        # A record whose name several types share in this library (two `.c`
        # files each defining their own `struct state`), or an enum whose
        # definitions differ in width, held by value at any depth: the Julia
        # type is the definition the metadata kept, which need not be this
        # function's. Trapped before BRANCH 0, so no sret buffer and no
        # convenience overload is emitted for it either; both would ccall.
        conflicts = JLCSIRGenerator.FunctionGen.conflict_crossings(func, dwarf_structs)
        if !isempty(conflicts)
            push!(func_chunks, """
            $doc_comment
            function $julia_name($param_sig)
            $(_conflict_trap_body(julia_name, conflicts))end

            """)
            push!(exports, julia_name)
            continue
        end

        # =========================================================
        # BRANCH 0: MEMORY-CLASS RETURN — explicit-sret ccall
        # =========================================================
        # A record C returns through a hidden pointer: the caller allocates
        # storage and passes its address as a hidden first argument. Where
        # Julia's own lowering would not pass it, we emit the ccall with that
        # exact shape (`Cvoid` return, `Ptr{Ret}` first arg) so it matches the
        # sret lowering of `Ret f(args...)`. No C thunk needed.
        #
        # Where C returns a record is per target (`_c_return_in_memory`): Win64
        # by size alone (1/2/4/8 bytes in RAX, packed or not), SysV above 16
        # bytes or with an unaligned field. Julia's lowering agrees except for
        # SysV with an unaligned field at 16 bytes or less, so that is the
        # return this branch exists for (`_c_explicit_sret`). Everything else
        # falls through to BRANCH 2's normal ccall. An explicit sret for a
        # register return shifts every argument by one and returns garbage,
        # with no error (C1: `{ char; short[3]; }`, 8 bytes).
        #
        # `c_safe` only nominates candidates: a return whose layout is not
        # natural (`_record_natural_layout`). At 16 bytes or less the explicit
        # sret is decided here whatever it says; above 16, a natural record
        # keeps the plain ccall, whose own lowering passes the hidden pointer.
        #
        # The buffer behind the hidden pointer must also have the record's
        # alignment. Julia's own lowering allocates it at the alignment of the
        # Julia type standing in for the record, and the callee may store to it
        # with `movaps`: so where the record is more aligned than its stand-in
        # (`_c_sret_buffer_align`), the wrapper passes a buffer it aligned
        # itself, whatever `c_safe` says. A function the `long double` trap
        # refuses below needs no buffer, and must not reach this branch (C2).
        # The decision itself (`sret`: type, size and buffer alignment, or
        # `nothing`) is `_c_byvalue_verdict`'s, so the varargs path makes the
        # same one. A function the `long double` trap refuses, or one with a
        # register-window or stack-slot refusal, never gets here: its ccall
        # would declare the `long double` as `Any`, and
        # `_assert_no_any_ccall_argument` would then refuse the whole wrapper
        # instead of one function (abi_fuzz C2).
        if sret !== nothing
            sret_ret_type, rs_size, sret_align = sret.type, sret.size, sret.align
            sret_ccall_types = "(Ptr{$sret_ret_type}, $(join(ccall_param_types, ", "))$(isempty(ccall_param_types) ? "" : ","))"
            sret_ccall_args  = "ret_buf, $(join(ccall_arg_exprs, ", "))"

            func_def = if sret_align > 0
                # Over-allocate by `align - 1` bytes and start the record at
                # the first aligned address inside.
                sret_mask = sret_align - 1
                """
                $doc_comment
                function $julia_name($param_sig)
                    # `$cleaned_c_ret` is $sret_align-byte aligned in C: the buffer must be too.
                    ret_buf = Ref{NTuple{$(rs_size + sret_mask), UInt8}}()
                    GC.@preserve ret_buf begin
                        ret_ptr = Ptr{$sret_ret_type}((UInt(Base.unsafe_convert(Ptr{Cvoid}, ret_buf)) + $sret_mask) & ~UInt($sret_mask))
                        ccall((:$mangled, LIBRARY_PATH), Cvoid, $sret_ccall_types, ret_ptr, $(join(ccall_arg_exprs, ", ")))
                        return unsafe_load(ret_ptr)
                    end
                end

                """
            else
                """
                $doc_comment
                function $julia_name($param_sig)
                    ret_buf = Ref($sret_ret_type())
                    GC.@preserve ret_buf begin
                        ccall((:$mangled, LIBRARY_PATH), Cvoid, $sret_ccall_types, $sret_ccall_args)
                    end
                    return ret_buf[]
                end

                """
            end

            push!(func_chunks, func_def)
            push!(exports, julia_name)
            continue
        end
        # else: BRANCH 2 — a register return, or Julia's own sret

        # =========================================================
        # BRANCH 2: CCALL (Fast Path) - Existing Logic
        # =========================================================

        # Build conversion logic for parameters
        conversion_code = ""
        ccall_param_names = String[]

        for (i, (name, c_type, needs_conv)) in enumerate(zip(param_names, param_types, needs_conversion))
            if needs_conv
                converted_name = "$(name)_c"
                push!(ccall_param_names, converted_name)

                # Generate range-checked conversion (a bitmask enum's to the
                # integer it is an alias of)
                conversion_code *= "    $converted_name = $(_integer_arg_conversion(get(bitflag_enum_bases, c_type, c_type), name))\n"
            elseif cstring_args[i] !== nothing
                # A string with `Cstring` semantics, bound to a name: the
                # llvmcall paths below derive their own names from these.
                converted_name = "$(name)_c"
                push!(ccall_param_names, converted_name)
                conversion_code *= "    $converted_name = $(cstring_args[i])\n"
            else
                # The name, or the record inside its carrier (`carriers`).
                push!(ccall_param_names, ccall_arg_exprs[i])
            end
        end

        ccall_args = join(ccall_param_names, ", ")

        # ccall needs tuple expression (Type1, Type2) not Tuple{Type1, Type2}
        ccall_types = if isempty(ccall_param_types)
            "()"
        else
            "($(join(ccall_param_types, ", ")),)"  # Note: trailing comma for single-element tuples
        end

        # llvmcall needs Tuple{Type1, Type2} — built from raw param_types (no trailing comma)
        # CRITICAL: Ref{T} in Julia maps to ptr addrspace(10) in LLVM, but C IR uses
        # plain ptr (addrspace 0). For llvmcall we must use Ptr{T} and convert explicitly.
        llvmcall_param_types = String[]
        llvmcall_arg_names = String[]
        llvmcall_ref_args = String[]  # args that need GC.@preserve
        llvmcall_conversion_lines = String[]
        for (i, pt) in enumerate(param_types)
            arg_name = ccall_param_names[i]
            m_ref = match(r"^Ref\{(.+)\}$", pt)
            m_ptr = match(r"^Ptr\{(.+)\}$", pt)
            if m_ref !== nothing
                # Ref{T} → Ptr{T}: llvmcall sees Ref as ptr addrspace(10),
                # but C IR uses plain ptr (addrspace 0)
                inner_type = m_ref.captures[1]
                push!(llvmcall_param_types, "Ptr{$inner_type}")
                ptr_name = "__ptr_$(arg_name)"
                push!(llvmcall_arg_names, ptr_name)
                push!(llvmcall_ref_args, arg_name)
                push!(llvmcall_conversion_lines, "$ptr_name = Base.unsafe_convert(Ptr{$inner_type}, $arg_name)")
            elseif m_ptr !== nothing
                # Ptr{T} params: the Julia signature is relaxed to ::Any,
                # so callers may pass Ref{T} or Vector{T}. ccall auto-converts
                # via cconvert/unsafe_convert, but llvmcall doesn't.
                # Mirror ccall's conversion chain here.
                push!(llvmcall_param_types, pt)
                ptr_name = "__ptr_$(arg_name)"
                cc_name = "__cc_$(arg_name)"
                push!(llvmcall_arg_names, ptr_name)
                push!(llvmcall_ref_args, cc_name)  # preserve cconvert result (holds the GC root)
                push!(llvmcall_conversion_lines, "$cc_name = Base.cconvert($pt, $arg_name)")
                push!(llvmcall_conversion_lines, "$ptr_name = Base.unsafe_convert($pt, $cc_name)")
            else
                push!(llvmcall_param_types, pt)
                push!(llvmcall_arg_names, arg_name)
            end
        end
        llvmcall_types = isempty(llvmcall_param_types) ? "" : join(llvmcall_param_types, ", ")
        llvmcall_args = join(llvmcall_arg_names, ", ")
        has_ref_params = !isempty(llvmcall_ref_args)

        # Generate function body based on return type and conversions
        julia_return_type = return_type["julia_type"]
        c_return_type = return_type["c_type"]

        # A returned pointer to an undeclared type is the same load-blocking
        # class as a parameter one (see emitted_type_names above).
        julia_return_type = _resolve_forward_ptr(julia_return_type, emitted_type_names)

        # Check if return type is a struct (not primitive, not pointer)
        is_struct_return = julia_return_type == "Any" && _aggregate_return_spelling(c_return_type) && c_return_type != "unknown"
        
        # Also detect resolved struct returns: julia_return_type was mapped to a
        # known struct name (e.g. Matrix_double_minus_1...) but is_struct_return
        # missed it because julia_return_type != "Any".
        returns_known_struct = is_struct_return ||
            haskey(julia_to_cpp_struct, julia_return_type) ||
            c_return_type in struct_types

        # Build the llvmcall expression with proper Ref{T} → Ptr{T} handling.
        # ccall handles Ref{T} → C pointer automatically, but llvmcall sees Ref{T}
        # as ptr addrspace(10) while C IR uses plain ptr (addrspace 0).
        function _wrap_ffi_callsite(call_expr, indent)
            if !has_ref_params
                return "$(indent)return $call_expr"
            end
            lines = String[]
            for l in llvmcall_conversion_lines
                push!(lines, "$indent$l")
            end
            preserve_list = join(llvmcall_ref_args, " ")
            push!(lines, "$(indent)GC.@preserve $preserve_list begin")
            push!(lines, "$(indent)    return $call_expr")
            push!(lines, "$(indent)end")
            return join(lines, "\n")
        end
        function _build_llvmcall_expr(ret_type_str, indent="        "; ir_src::String="LTO_IR")
            call_expr = "Base.llvmcall(($ir_src, \"$mangled\"), $ret_type_str, Tuple{$llvmcall_types}, $llvmcall_args)"
            return _wrap_ffi_callsite(call_expr, indent)
        end
        # Tier-1 call sites route through the per-function @generated kernel
        # (ccall-vs-llvmcall decided at generation time); same conversion and
        # GC.@preserve discipline as a direct llvmcall.
        _build_kernel_call(kernel, indent="        ") =
            _wrap_ffi_callsite("$kernel($llvmcall_args)", indent)

        # llvmcall shape gate: safe for primitive/pointer args only.
        # Struct-by-value params are excluded because Base.llvmcall doesn't
        # reliably map Julia struct layouts to LLVM aggregate types.
        #
        # `Bool` is excluded for a narrower but just as fatal reason: Julia
        # passes a Bool across the llvmcall boundary as **i8**, while clang
        # emits a C `_Bool` parameter as **i1 zeroext**. The slice therefore
        # declares `i1` and llvmcall refuses the call with
        #     Malformed llvmcall: argument N type i1 does not match
        #     expected argument type i8
        # `Base.llvmcall` resolves at CODEGEN — i.e. on the FIRST CALL — so this
        # never surfaces at wrap time or module load, only when a user calls the
        # function. ccall converts Bool→i1 correctly, so Tier 3 is right here;
        # per the standing doctrine (llvmcall is a passenger tier, any doubt
        # resolves to ccall) these demote rather than getting a conversion shim.
        # Found 2026-08-01 via mpack_write_bool; latent in blake3
        # (blake3_hash_many) and box2d3 too.
        lto_shape_ok = !returns_known_struct &&
            julia_return_type != "Cstring" &&
            julia_return_type != "Bool" &&
            !any(t -> t == "Cstring", param_types) &&
            !any(t -> t == "Bool", param_types) &&
            !any(t -> t in struct_types, param_types)

        # A record inside its byval carrier is a ccall shape only; neither
        # llvmcall path takes it.
        lto_shape_ok = lto_shape_ok && isempty(carriers)

        # Whole-module LTO path (legacy, scale-limited — see CLAUDE.md caveats)
        lto_eligible = config.link.enable_lto && lto_shape_ok && !_is_blocking(mangled)

        # Tier 1 sliced llvmcall: the pre-pass produced a verified slice AND
        # the ABI shape gates pass AND the C safety gate passes. Takes
        # precedence over the whole-module path.
        tier1_this = tier1_slices !== nothing && haskey(tier1_slices, mangled) &&
            lto_shape_ok && c_safe

        # Check for _UnsafeUnknown trap to prevent segfaults
        has_unknown_param = any(t -> t == "_UnsafeUnknown", param_types)
        is_unknown_return = julia_return_type == "_UnsafeUnknown"

        # A return the type map has no Julia type for: still `Any`, and not the
        # by-value record the struct-return branch below names (whose name the
        # module binds). That branch would write its C spelling as a type. The
        # refusals that say more (a vector, `long double`) are asked first.
        if julia_return_type == "Any" &&
           !(is_struct_return && (occursin(r"[<>]", c_return_type) ? _sanitize_c_type_name(c_return_type) :
                                                                      c_return_type) in emitted_type_names)
            unmapped = vcat(unmapped, _unmapped_return(c_return_type))
        end

        if !isempty(x87)
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_x87_trap_body(julia_name, x87))end

            """
        elseif !isempty(blob_abi_offenders)
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_c_blob_trap_body(julia_name, blob_abi_offenders; abi))end

            """
        elseif !isempty(pad_offenders)
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_c_padding_trap_body(julia_name, pad_offenders))end

            """
        elseif !isempty(vector_offenders)
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_c_vector_trap_body(julia_name, vector_offenders))end

            """
        elseif !isempty(slot_traps)
            # A MEMORY-class record in a stack slot C aligns above 8 that no
            # carrier can reproduce (`_c_byval_param_shape`): the phrase says
            # why, and whether a rebuild would record the alignment.
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_c_slot_trap_body(julia_name, slot_traps; abi))end

            """
        elseif !isempty(int128)
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_c_int128_trap_body(julia_name, int128))end

            """
        elseif !isempty(unmapped)
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_unmapped_trap_body(julia_name, unmapped))end

            """
        elseif has_unknown_param || is_unknown_return
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
                Base.error(\"\"\"
                FFI Safety Trap: Cannot call function '$julia_name'.
                One or more types could not be mapped to Julia safely:
                Return type: $julia_return_type (C: $c_return_type)
                Parameter types: $(join(param_types, ", "))

                To fix this, map the type under [types.custom] in replibuild.toml
                (for example MyHandle = "Ptr{Cvoid}"), then build and wrap again.
                Calling this function would have caused a segmentation fault.
                \"\"\")
            end

            """
        elseif is_struct_return
            # Struct-valued return - Julia uses the struct type directly
            # ccall will handle struct returns automatically if the Julia type matches
            
            # Sanitize C return type if it contains template chars (Box<int> -> Box_int)
            safe_c_ret = c_return_type
            if occursin(r"[<>]", safe_c_ret)
                 safe_c_ret = _sanitize_c_type_name(safe_c_ret)
            end

            if lto_eligible
                llvmcall_body = _build_llvmcall_expr(safe_c_ret)
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$safe_c_ret
                $conversion_code    if !isempty(LTO_IR)
                $llvmcall_body
                    else
                        return ccall((:$mangled, LIBRARY_PATH), $safe_c_ret, $ccall_types, $ccall_args)
                    end
                end

                """
            else
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$safe_c_ret
                $conversion_code    return ccall((:$mangled, LIBRARY_PATH), $safe_c_ret, $ccall_types, $ccall_args)
                end

                """
            end
        elseif haskey(func, "counted")
            # A pointer with its length in a parameter (`[wrap.lengths]`).
            counted = _counted_plan(func, param_sig_parts, param_names, 0, julia_return_type,
                                    get(config.wrap.cstring_owned, func_name, ""))
            _ct_call = "ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)"
            func_def = _counted_wrapper_pair(julia_name, param_sig, counted, doc_comment, "$conversion_code    ", _ct_call,
                _within_call(_ct_call, _pointer_arguments(ccall_param_names, param_types, counted), String[]))
            push!(exports, "$(julia_name)_ptr")
        elseif julia_return_type == "Cstring"
            # Cstring return: NULL → nothing, else copy to String; owned buffers
            # ([wrap.cstring_owned]) are freed through the library's own
            # deallocator after the copy. A raw `_ptr` variant is emitted
            # alongside for callers that need the pointer itself (lifetime
            # management, passing along, avoiding the copy).
            cstring_free_sym = get(config.wrap.cstring_owned, func_name, "")
            _cs_call = "ccall((:$mangled, LIBRARY_PATH), Cstring, $ccall_types, $ccall_args)"
            # The characters may be a string argument's: read inside the call
            # (`_text_arguments`).
            _cs_within = _within_call(_cs_call, _text_arguments(ccall_param_names, param_types), String[])
            func_def = _cstring_wrapper_pair(julia_name, param_sig,
                "$conversion_code    ptr = $_cs_call",
                "$conversion_code    return $_cs_call",
                cstring_free_sym; doc_comment=doc_comment, head="$conversion_code    ", within=_cs_within)
            push!(exports, "$(julia_name)_ptr")
        elseif !isempty(conversion_code)
            # Has parameter conversions
            if tier1_this
                slice_const = _slice_const_name!(tier1_const_owner, mangled)
                kernel = _tier1_kernel_name(slice_const)
                kernel_chunk = _tier1_kernel_chunk(slice_const, kernel, mangled,
                                                   julia_return_type,
                                                   llvmcall_param_types, llvmcall_arg_names)
                call_body = _build_kernel_call(kernel, "    ")
                func_def = """
                $kernel_chunk
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                $conversion_code$call_body
                end

                """
            elseif lto_eligible
                llvmcall_body = _build_llvmcall_expr(julia_return_type)
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                $conversion_code    if !isempty(LTO_IR)
                $llvmcall_body
                    else
                        return ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)
                    end
                end

                """
            else
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                $conversion_code    return ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)
                end

                """
            end
        else
            # Standard wrapper - no conversions needed
            if tier1_this
                slice_const = _slice_const_name!(tier1_const_owner, mangled)
                kernel = _tier1_kernel_name(slice_const)
                kernel_chunk = _tier1_kernel_chunk(slice_const, kernel, mangled,
                                                   julia_return_type,
                                                   llvmcall_param_types, llvmcall_arg_names)
                call_body = _build_kernel_call(kernel, "    ")
                func_def = """
                $kernel_chunk
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                $call_body
                end

                """
            elseif lto_eligible
                llvmcall_body = _build_llvmcall_expr(julia_return_type)
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                    if !isempty(LTO_IR)
                $llvmcall_body
                    else
                        return ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)
                    end
                end

                """
            else
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                    ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)
                end

                """
            end
        end

        push!(func_chunks, func_def)
        push!(exports, julia_name)

        # Generate convenience wrappers for ergonomic APIs
        # One type: const primitive array pointers -> accept Vector directly with GC.@preserve
        #
        # Deliberately NOT emitted: struct-by-value overloads for Ptr{Struct} params
        # (f(x::MyStruct) passing Ref(local copy) to the ccall). A C function taking
        # T* may free, mutate-and-retain, or store that pointer; handing it a pointer
        # into a temporary Julia-owned copy is undefined behavior for every such
        # function (crash-proven: cJSON_Delete(::cJSON) → glibc double-free abort).
        # Ownership is not recoverable from DWARF, so no name heuristic can gate this
        # safely. The base wrapper's ::Any params already accept Ref(x)/pointers.

        has_array_ptr_params = false
        array_ptr_indices = Int[]
        convenience_param_types = String[]
        convenience_param_names = String[]

        for (i, (ptype, pname)) in enumerate(zip(param_types, param_names))
            # Non-C-prefixed pointer types (struct pointers, Ptr{Int32}-style aliases)
            # pass through unchanged (no by-value overload — see note above); this arm
            # also keeps them out of the array-pointer heuristic below.
            if startswith(ptype, "Ptr{") && !startswith(ptype, "Ptr{C") && ptype != "Ptr{Cvoid}"
                push!(convenience_param_types, ptype)
                push!(convenience_param_names, pname)
            # Check if this is Ptr{Cdouble}, Ptr{Cfloat}, Ptr{Cint}, etc. (array pointers)
            # These benefit from Vector{T} wrapper with automatic GC.@preserve
            elseif ptype in ["Ptr{Cdouble}", "Ptr{Cfloat}", "Ptr{Cint}", "Ptr{Cuint}",
                             "Ptr{Int32}", "Ptr{Int64}", "Ptr{UInt32}", "Ptr{UInt64}",
                             "Ptr{Float32}", "Ptr{Float64}"]
                # Check if parameter name suggests it's an input array (not output)
                # Common patterns: x, y, data, array, vector, signal, values, input, src
                pname_lower = lowercase(pname)
                is_likely_input = any(pattern -> contains(pname_lower, pattern),
                    ["x", "y", "data", "array", "vec", "signal", "value", "input", "src", "coef"])

                # Also check if it's NOT likely an output
                is_likely_output = any(pattern -> contains(pname_lower, pattern),
                    ["out", "result", "dest", "dst", "buffer"])

                if is_likely_input && !is_likely_output
                    has_array_ptr_params = true
                    push!(array_ptr_indices, i)
                    # Convert Ptr{Cdouble} -> Vector{Float64}, etc.
                    elem_type = replace(ptype, "Ptr{" => "", "}" => "")
                    julia_vec_type = if elem_type == "Cdouble"
                        "Vector{Float64}"
                    elseif elem_type == "Cfloat"
                        "Vector{Float32}"
                    elseif elem_type in ["Cint", "Int32"]
                        "Vector{Int32}"
                    elseif elem_type in ["Cuint", "UInt32"]
                        "Vector{UInt32}"
                    elseif elem_type == "Int64"
                        "Vector{Int64}"
                    elseif elem_type == "UInt64"
                        "Vector{UInt64}"
                    elseif elem_type == "Float64"
                        "Vector{Float64}"
                    elseif elem_type == "Float32"
                        "Vector{Float32}"
                    else
                        ptype  # Fallback to pointer type
                    end
                    push!(convenience_param_types, julia_vec_type)
                    push!(convenience_param_names, pname)
                else
                    push!(convenience_param_types, ptype)
                    push!(convenience_param_names, pname)
                end
            else
                push!(convenience_param_types, ptype)
                push!(convenience_param_names, pname)
            end
        end

        # Generate convenience wrapper if we have array pointer parameters
        if has_array_ptr_params && !haskey(func, "counted")
            convenience_sig = join(["$pname::$ptype" for (pname, ptype) in zip(convenience_param_names, convenience_param_types)], ", ")

            # Resolve the return type the same way the base wrapper does. For a
            # struct-valued return, julia_return_type is the "Any" sentinel — using
            # it as the ccall return type makes Julia treat the returned struct as a
            # boxed object pointer and segfault. Mirror the base wrapper's safe_c_ret.
            convenience_ret_type = julia_return_type
            if is_struct_return
                convenience_ret_type = occursin(r"[<>]", c_return_type) ?
                    _sanitize_c_type_name(c_return_type) : c_return_type
            end

            # Build the ccall arguments
            convenience_ccall_args = String[]
            for (i, pname) in enumerate(param_names)
                if i in array_ptr_indices
                    # Array parameter: use pointer()
                    push!(convenience_ccall_args, "pointer($pname)")
                else
                    # Regular parameter: pass as-is
                    push!(convenience_ccall_args, pname)
                end
            end
            convenience_ccall = join(convenience_ccall_args, ", ")

            # The vectors backing pointer() must stay rooted across the call
            preserve_vars = join([param_names[i] for i in array_ptr_indices], " ")

            if julia_return_type == "Cstring"
                # Match the base wrapper's Cstring policy (NULL → nothing,
                # String copy, [wrap.cstring_owned] free)
                convenience_func = """
                # Convenience wrapper - accepts arrays directly with automatic GC preservation
                function $julia_name($convenience_sig)::Union{String,Nothing}
                    ptr = GC.@preserve $preserve_vars begin
                        ccall((:$mangled, LIBRARY_PATH), Cstring, $ccall_types, $convenience_ccall)
                    end
                $(_cstring_policy_lines(get(config.wrap.cstring_owned, func_name, "")))
                end

                """
            else
                convenience_func = """
                # Convenience wrapper - accepts arrays directly with automatic GC preservation
                function $julia_name($convenience_sig)::$convenience_ret_type
                    return GC.@preserve $preserve_vars begin
                        ccall((:$mangled, LIBRARY_PATH), $convenience_ret_type, $ccall_types, $convenience_ccall)
                    end
                end

                """
            end

            push!(func_chunks, convenience_func)
        end
    end
    # Export statement (unique to handle overloaded functions)
    # Include enum types, enum values, struct types, and functions
    all_exports = copy(exports)

    # Enum types and enumerators go here, in `sort!(collect(enum_types))`
    # order (the Sets follow the metadata file's key order, which differs
    # between JSON majors), but are spliced in below once `_render_enum_chunks`
    # has settled each enumerator's final name: the export list must carry the
    # spelling the `@enum` binds (`_enumerator_julia_name`), and that is
    # decided against the rest of the module (GeneratorCpp does the same).
    enum_exports_at = length(all_exports) + 1

    # Add struct types (filter internal/compiler types)
    for struct_name in sort!(collect(struct_types))
        if !(struct_name in enum_names)
            # Sanitize struct name for export
            julia_struct_name = _sanitize_c_type_name(struct_name)
            julia_struct_name = replace(julia_struct_name, "*" => "Ptr")
            julia_struct_name = replace(julia_struct_name, "&" => "Ref")
            julia_struct_name = replace(julia_struct_name, r"[^a-zA-Z0-9_]" => "_")
            # Skip internal/compiler types
            if julia_struct_name in _INTERNAL_TYPE_BLOCKLIST || struct_name in _INTERNAL_TYPE_BLOCKLIST
                continue
            end
            push!(all_exports, julia_struct_name)
        end
    end

    # Every record `with` works on gets a `setproperty`, or none does: a library with no
    # record that needs a setter keeps `with` alone, and gains no exported name.
    if blob_setters_emitted && !isempty(member_setters)
        field_setters_emitted = true
        append!(struct_chunks, member_setters)
        push!(struct_chunks, _member_setter_helper_chunk())
    end

    # The bulk setter, once, only if some struct actually got a `setproperty`.
    # Skipped outright if the library already owns the name: our definition
    # takes no type-annotated argument, so it would not merely add a method —
    # it would shadow the library's own `setproperties` for every call. The
    # per-struct `setproperty` methods are safe either way (they dispatch on a
    # concrete blob type, and `_dedup_method_chunks` settles exact collisions).
    field_setters_emitted && push!(struct_chunks, _field_setter_helpers_chunk())
    if blob_setters_emitted
        if !("setproperties" in all_exports)
            push!(struct_chunks, _blob_setproperties_chunk())
            push!(all_exports, "setproperties")
        else
            @warn "wrap: the library exports `setproperties`; skipping the generated " *
                  "bulk field setter. Use `setproperty(x, :field, v)` per field."
        end
        "setproperty" in all_exports || push!(all_exports, "setproperty")
    end

    # NOTE: `export_statement` is built just before the return, not here — it is
    # filtered against the definitions that actually ship, and `_dedup_method_chunks`,
    # `_tier1_emit_slices!` and `tier1_registry` all land between this point and
    # the final join.

    # Footer
    footer = """

    end # module $module_name
    """

    # Unbuffer C stdout so printf output is visible in the Julia REPL.
    # Must be in __init__ (not module body) for precompilation safety.
    # Build-identity check, shared by every __init__ variant below.
    _identity_snippet = "_check_build_identity()" * _imports_init

    # Pre-load [ingest] extra_link_libs. Must precede every dlopen below,
    # so it is spliced at the TOP of each __init__ variant, not appended
    # with the other snippets.
    _preload_snippet = _extra_link_libs_snippet(config) * _link_dir_preload_snippet(config)

    # `stdout` is an exported data symbol in glibc, and is NOT a symbol at all on
    # Windows: the UCRT declares it as a macro over `__acrt_iob_func(1)`. So
    # `cglobal(:stdout, …)` throws "could not load symbol" there — and because
    # this runs inside `__init__`, it took the entire generated module down with
    # it, turning a cosmetic buffering tweak into "the wrapper cannot be loaded".
    #
    # The branch is emitted as `@static if` rather than resolved here, so the
    # decision belongs to the machine that LOADS the wrapper, not the one that
    # generated it. And the whole thing is best-effort: a module that could not
    # unbuffer someone else's stdout is still a working module.
    _setvbuf_snippet = """
            # Unbuffer C stdout so printf output appears immediately in the REPL
            try
                c_stdout = @static if Sys.iswindows()
                    ccall(:__acrt_iob_func, Ptr{Cvoid}, (Cuint,), 1)
                else
                    unsafe_load(cglobal(:stdout, Ptr{Cvoid}))
                end
                if c_stdout != C_NULL
                    ccall(:setvbuf, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint, Csize_t), c_stdout, C_NULL, 2, 0)
                end
            catch e
                @debug "could not unbuffer the C runtime's stdout" exception=e
            end"""

    # Generate initialization block. `__init__` is written from its steps at
    # one indentation (`_init_function`); a template would leave each
    # interpolated snippet at its own column.
    init_block = if config.compile.aot_thunks
        """
        # Library handles for manual management if needed
        const LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
        const THUNKS_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

        """ * _init_function([
            _preload_snippet,
            """
            # Load main library explicitly to ensure symbols are available
            LIB_HANDLE[] = Libdl.dlopen(LIBRARY_PATH, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)

            # Load AOT thunks library if it was successfully generated
            if !isempty(THUNKS_LIBRARY_PATH) && isfile(THUNKS_LIBRARY_PATH)
                # Not a bare `dlopen`: the thunks import `jlcs_catch_current_exception`
                # from libJLCS, which has to be the same copy `MLIRNative` ccalls and
                # is on no loader search path on PE. See `open_thunks_library`.
                THUNKS_HANDLE[] = RepliBuild.JITManager.open_thunks_library(THUNKS_LIBRARY_PATH)
            elseif $requires_jit
                @warn "AOT Thunks library not found, but advanced FFI features are required. These features will fail at runtime."
            end
            """,
            _identity_snippet,
            _setvbuf_snippet]) * "\n"
    else
        if requires_jit
            _init_function([
                _preload_snippet,
                """
                # Initialize the global JIT context with this library's vtables
                RepliBuild.JITManager.initialize_global_jit(LIBRARY_PATH)
                """,
                _identity_snippet,
                _setvbuf_snippet]) * "\n"
        else
            """
            # Library handle for manual management if needed
            const LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

            """ * _init_function([
                _preload_snippet,
                """
                # Load library explicitly to ensure symbols are available
                LIB_HANDLE[] = Libdl.dlopen(LIBRARY_PATH, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
                """,
                _identity_snippet,
                _setvbuf_snippet]) * "\n"
        end
    end

    # Same precompilation-safety dedup as the C++ generator: exactly one
    # definition per dispatch signature (last one wins, as include() would).
    # The byval carrier, ahead of the first function that names it in a ccall
    # type tuple (`_c_byvalue_verdict`); a wrapper with no such function has no
    # trace of it.
    needs_byval16[] && pushfirst!(func_chunks, _C_BYVAL16_HELPER)

    # A function whose own underscores were kept still answers to the name it
    # shared, where that is not ambiguous (`_underscore_legacy_aliases`).
    _check_counted_overloads(func_chunks)
    (func_chunks, _legacy_names, _legacy_pairs) = _underscore_legacy_aliases(func_chunks)
    append!(all_exports, filter(n -> !startswith(n, "_rb_"), _legacy_names))
    func_chunks = _dedup_method_chunks(func_chunks)
    _drop_shadowed_member_accessors!(struct_chunks, bits_member_chunks, func_chunks)
    _drop_shadowed_union_accessors!(union_accessor_chunks, added_union_accessors, func_chunks)

    # Slices are written from the FINAL chunks, after dedup — see the docstring.
    tier1_emitted, tier1_declares = tier1_slices === nothing ?
        (String[], Dict{String,Vector{String}}()) :
        _tier1_emit_slices!(config, func_chunks, tier1_slices, tier1_const_owner)

    # Tier-1 registry. Returns an EMPTY STRING when no slices were emitted, so a
    # wrapper built with `[wrap.tier1] enable = false` carries no llvmcall surface
    # at all — no TIER1_FUNCTIONS, no TIER1_DECLARES, no unreachable
    # `_slice_symbols_resolve`, and none of the explanatory comment for a
    # mechanism it does not use. Defined in Tier1C.jl.
    tier1_registry = _tier1_registry_chunk(tier1_emitted, tier1_declares)

    # Each section is joined ONCE and reused for both the export filter and the
    # file, so the list of names exported and the text defining them cannot be
    # built from different inputs — which is exactly how 102 undefined exports
    # reached the Hub (see `_export_statement`). Must stay below the dedup, the
    # slice emission, and `tier1_registry` (which defines TIER1_FUNCTIONS et al).
    _structs  = _split_wide_readers(join(struct_chunks))
    _unions   = join(union_accessor_chunks)
    _funcs    = join(func_chunks)

    # Derived from the FINAL chunks, like the slices and TIER1_FUNCTIONS above:
    # what dispatches how, and the layout facts consumers were re-parsing out of
    # compilation_metadata.json. The enum section is not text yet; its type
    # names are known.
    (_tiers, _kernels) = _dispatch_facts(func_chunks; forwards = _legacy_pairs)
    # First, right after the structs: the records whose alignment Julia's placement
    # does not give, which the wrapper's own text (`T()`'s `Ref{T}()`) and every
    # caller then place through `RepliBuild.AlignedRecords` (`_over_aligned_chunk`).
    _layout_names = setdiff(union(_defined_type_names(_structs), _pending_enum_type_names(enum_chunks)),
                            imported_jl_names)
    # What two types that differ only in underscores were called before
    # (`_underscore_type_aliases`).
    _moved_aliases = _underscore_type_aliases(
        metadata, _layout_names,
        union(keys(_toplevel_names(_structs * _unions * _funcs)), imported_jl_names,
              (String(first(m)) for c in enum_chunks if c isa _PendingEnum for m in c.members)), :c)
    introspection = _over_aligned_chunk(over_aligned, _structs) *
                    _dispatch_tier_chunk(_tiers, _kernels) *
                    _layout_chunk(dwarf_structs, _layout_names, _sanitize_c_type_name;
                                  aliases = _moved_aliases,
                                  field_name = make_c_identifier,
                                  fields = _emitted_struct_fields(_structs * _unions),
                                  member_keys = blob_member_keys,
                                  member_type = m -> _member_definition(m, dwarf_structs, _unaligned_bdk),
                                  sized = _sized_placeholders(_structs, placeholder_sizes)) *
                    _underscore_type_alias_chunk(_moved_aliases)
    # A padded struct also takes its members alone (`_member_constructor_chunk`).
    introspection *= _member_constructor_chunk(_structs, struct_member_fields, _structs * _unions * _funcs)
    # One whose members are behind an anonymous union, too (`_scalar_constructor_chunk`).
    introspection *= _scalar_constructor_chunk(
        _structs, dwarf_structs, k -> (n = String(_sanitize_c_type_name(k)); get(_unaligned_bdk, n, k) == k ? n : nothing),
        m -> _member_definition(m, dwarf_structs, _unaligned_bdk), make_c_identifier, _structs * _unions * _funcs)
    # The records with a callback among their members: their docstrings say what
    # each is called with (`_callback_member_docs_chunk`).
    if generate_docs
        records = Tuple{String,String,Vector{Tuple{String,Any}}}[]
        for key in sort!(String[String(k) for k in keys(dwarf_structs)])
            info = dwarf_structs[key]
            (info isa AbstractDict && !startswith(key, "__enum__") && _emits_type(key, info)) || continue
            members = get(info, "members", [])
            any(_is_callback_member, members) || continue
            jname = String(_sanitize_c_type_name(key))
            get(_unaligned_bdk, jname, key) == key || continue
            # A record held as bytes is read at the names its accessors answer to.
            keys_of = get(blob_member_keys, jname, nothing)
            field(raw) = keys_of === nothing ? String(make_c_identifier(raw)) : String(get(keys_of, raw, raw))
            push!(records, (jname, key, Tuple{String,Any}[(field(String(get(m, "name", ""))), m) for m in members]))
        end
        introspection *= _callback_member_docs_chunk(records, _structs, metadata, registry, _callback_types; kind = "C type")
    end

    # The enum section last, against every other top-level name the module
    # binds, read off the text it will be written with (minus the enums and
    # the export line). An enumerator that would rebind one of them is
    # prefixed with its enum's name (`_render_enum_chunks`).
    # Imported types and their enumerators first, against the names the rest
    # of the module binds; then the own enums against everything, imports included.
    own_text = header * init_block * metadata_section * _structs * _unions *
               tier1_registry * introspection * _funcs * footer
    (imports_section, imported_enum_names) =
        _type_imports_chunk(dwarf_structs, _sanitize_c_type_name, metadata, get_output_path(config),
                            _toplevel_names(own_text);
                            pending = union(_pending_enum_type_names(enum_chunks),
                                            (String(first(m)) for c in enum_chunks if c isa _PendingEnum
                                             for m in c.members)))
    taken = _toplevel_names(own_text * imports_section)
    (rendered_enums, enum_member_names) = _render_enum_chunks(enum_chunks, taken)
    # An enum whose declared name is not the library's spelling also answers
    # to that spelling, the name 4.6.0 declared it under, where nothing else
    # this module binds has it: its types, its enumerators as bound, and
    # everything `taken` holds.
    legacy_enum_aliases = _legacy_enum_type_aliases(
        enum_raw_names,
        union(Set{String}(keys(taken)), _pending_enum_type_names(enum_chunks),
              Set{String}(Iterators.flatten(values(enum_member_names)))))
    # An enumerator that was prefixed only because dropped underscores made it
    # collide also answers to that name (`_underscore_enumerator_aliases`).
    underscore_aliases = _underscore_enumerator_aliases(
        enum_chunks, enum_member_names, union(keys(taken), first.(legacy_enum_aliases)), :c)
    _report_type_names()
    # The constants of anonymous enums, against everything bound by now
    # (`_anon_enum_constants_chunk`).
    _enums = join(rendered_enums) * _legacy_enum_alias_chunk(legacy_enum_aliases) *
             _underscore_enumerator_alias_chunk(underscore_aliases) *
             _anon_enum_constants_chunk(get(metadata, "header_anon_enum_constants", ()), taken, enum_chunks,
                                        enum_member_names, _sanitize_c_type_name;
                                        also = vcat(first.(legacy_enum_aliases), first.(underscore_aliases)),
                                        enumerator = n -> _sanitize_enumerator(:c, n))

    # The library's typedef names of the types, which give way to every name
    # bound by now (`_typedef_aliases`).
    (_typedef_names, _typedefs_refused) = _typedef_aliases(
        metadata, union(_layout_names, imported_jl_names), union(keys(taken), keys(_toplevel_names(_enums))),
        vcat(legacy_enum_aliases, _moved_aliases), _sanitize_c_type_name,
        (jt, ct) -> _ccall_param_type(_as_declared(jt), ct))
    _report_typedef_aliases(_typedefs_refused)
    introspection *= _typedef_alias_chunk(_typedef_names, introspection)

    # The enum segment of the export list, at the position recorded above, in
    # the names the `@enum`s bind. An alias carries its canonical's members; an
    # imported enum's are the aliases the import section bound.
    enum_exports = String[]
    for enum_key in sort!(collect(enum_types))
        enum_name = _sanitize_c_type_name(replace(enum_key, "__enum__" => ""))   # as declared
        push!(enum_exports, enum_name)
        append!(enum_exports, get(enum_member_names, enum_name,
                                  get(imported_enum_names, enum_name, String[])))
    end
    # ...and the old spellings, which 4.6.0 exported as the types' names.
    append!(enum_exports, first.(legacy_enum_aliases), first.(_moved_aliases), first.(underscore_aliases),
            first.(_typedef_names))
    splice!(all_exports, enum_exports_at:enum_exports_at-1, enum_exports)

    export_statement = _export_statement(all_exports,
                                         imports_section * _enums * _structs * _unions * tier1_registry *
                                         introspection * _funcs)

    if emitted_facts !== nothing
        # What a wrap leaves for the libraries after it (`_type_manifest`).
        emitted_facts["layouts"] = Dict{String,Any}(k => Any[v[1], v[2]] for (k, v) in resolved_layouts)
        emitted_facts["class_risk"] = union(abi_class_risk,
                                            Set{String}(k for (k, v) in blob_float_risk if v == true))
        emitted_facts["enumerators"] = _enumerator_facts(enum_chunks, enum_member_names)
    end
    return join([header, init_block, metadata_section, imports_section, _enums, _structs, _unions,
                 tier1_registry, introspection, export_statement, _funcs, footer])
end

