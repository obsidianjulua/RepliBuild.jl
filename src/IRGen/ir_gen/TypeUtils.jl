module TypeUtils

# C's `long` is 32 bits on Windows and 64 on Unix, and the width has to match
# what the wrapper emits on the other side of the thunk. See the constant's
# docstring in RepliBuild.jl.
import ...C_LONG_MLIR, ...C_LONG_DOUBLE_MLIR
import ...C_WCHAR_MLIR
import SHA
using Base.ScopedValues: ScopedValue, with
import ...stl_container_size

export map_cpp_type, get_llvm_signature, get_stl_container_size
export mlir_string_literal, mlir_struct_ref, mlir_struct_name, alias_safe_name

"""
    alias_safe_name(name) -> String

The identifier a record's MLIR type alias is built from (`!Struct_<id>`): the
C++ name with every character outside `[A-Za-z0-9_]` replaced by `_`, and,
when that replacement changed anything, a 12-hex digest of the real name after
it. The replacement alone is not injective: Boost.JSON's
`parse_number_helper<true, '+'>` and `parse_number_helper<true, '-'>` both came
out as `parse_number_helper_true______`, and MLIR refused the module for a
"redefinition of type alias id", taking every thunk in the library with it
(2026-10-31). A name that needs no replacement keeps its alias as it was.
"""
function alias_safe_name(name::AbstractString)
    safe = replace(String(name), r"[^a-zA-Z0-9_]" => "_")
    safe == name && return safe
    return safe * "_" * bytes2hex(SHA.sha256(String(name)))[1:12]
end

"""
    mlir_string_literal(s) -> String

`s` as an MLIR string literal, quotes included. MLIR's lexer knows the escapes
`\\\\`, `\\"`, `\\n`, `\\t` and `\\NN` (two hex digits) and refuses every other
backslash as "unknown escape in string literal", which fails the parse of the
whole module and with it every thunk in the library. C++ type names reach these
literals as `!llvm.struct<"…">` and `!jlcs.c_struct<"…">`, and clang spells a
`(unsigned char)3` template argument as `'\\x03'` (Boost.Charconv's
`cache_block_count_t<true, (unsigned char)'\\x03'>`, Boost.JSON's
`parse_number_helper<false, '\\x00'>`, 2026-10-31). Every name written into an
MLIR string goes through here, and `mlir_struct_name` reads it back.
"""
mlir_string_literal(s::AbstractString) =
    "\"" * replace(String(s), "\\" => "\\\\", "\"" => "\\\"") * "\""

"""
    mlir_struct_ref(name) -> String

The bare named reference `!llvm.struct<"name">`, with the name escaped.
"""
mlir_struct_ref(name::AbstractString) = "!llvm.struct<" * mlir_string_literal(name) * ">"

# The name inside `!llvm.struct<"…"` (bare ref, opaque, or with a body) or
# `!jlcs.c_struct<"…"`, as written by `mlir_string_literal`: an escaped quote
# or backslash is part of the name.
const _MLIR_STRUCT_NAME = r"^!(?:llvm\.struct|jlcs\.c_struct)<\"((?:[^\"\\]|\\.)*)\""

"""
    mlir_struct_name(t) -> Union{String, Nothing}

The C++ name a struct spelling carries, unescaped, or `nothing` when `t` is not
a named struct spelling. The inverse of `mlir_string_literal` for the name.
"""
function mlir_struct_name(t::AbstractString)
    m = match(_MLIR_STRUCT_NAME, strip(t))
    m === nothing && return nothing
    return replace(String(m.captures[1]), "\\\"" => "\"", "\\\\" => "\\")
end

"""
    map_cpp_type(type_str::String) -> String

Map C++ type string to MLIR type.
"""
map_cpp_type(type_str::String) = _map_cpp_type(type_str, nothing)

# The table itself. `records` is `map_cpp_type(t, records)`'s, handed on to an
# array's element: `Cint length[2]` is an array of the library's `struct
# Cint` when there is one, as a bare `Cint` member is that record. Read
# without them, the element was C's `int`, and a 48-byte record holding two
# 24-byte `Cint`s had a body of `[2 x i32]` and 40 bytes of tail padding: the
# right size, the wrong bytes at every member after the first (abi_fuzz
# identifier seed 117, 2026-11-29).
function _map_cpp_type(type_str::String, records)
    # Basic types
    if type_str == "void"
        return "" # Void return usually means no value
    elseif type_str == "int" || type_str == "int32_t" || type_str == "int32" || type_str == "Cint" || type_str == "unsigned int" || type_str == "uint32_t" || type_str == "uint32" || type_str == "Cuint"
        return "i32"
    # The Unicode character types are base types, as `wchar_t` is: unsigned
    # integers of 8, 16 and 32 bits. Left out, each fell to the struct-name
    # branch at the end (`!llvm.struct<"char16_t">`), and a function taking one
    # by value was refused as a record with no layout.
    elseif type_str == "char8_t"
        return "i8"
    elseif type_str == "char16_t"
        return "i16"
    elseif type_str == "char32_t"
        return "i32"
    # `long` is the one integer spelling whose width moves with the platform:
    # 32 bits on Win64 (LLP64), 64 on Unix64 (LP64). It used to sit in the i64
    # bucket below with everything else, which silently widened every `long`
    # parameter and return on Windows. `Clong`/`Culong` are the Julia spellings
    # of the same C type and follow it. Everything in the next branch is 64 bits
    # on both platforms.
    elseif type_str == "long" || type_str == "unsigned long" ||
           type_str == "long int" || type_str == "unsigned long int" ||
           type_str == "signed long" || type_str == "signed long int" ||
           type_str == "Clong" || type_str == "Culong"
        return C_LONG_MLIR
    elseif type_str == "wchar_t" || type_str == "Cwchar_t"
        return C_WCHAR_MLIR
    elseif type_str == "long long" || type_str == "int64_t" || type_str == "int64" || type_str == "size_t" || type_str == "Csize_t" || type_str == "uint64_t" || type_str == "uint64" || type_str == "unsigned long long"
        return "i64"
    elseif type_str == "float" || type_str == "float32" || type_str == "Cfloat"
        return "f32"
    elseif type_str == "double" || type_str == "float64" || type_str == "Cdouble"
        return "f64"
    elseif type_str == "bool" || type_str == "_Bool" || type_str == "Bool"
        return "i1"
    # `uint8_t` and the `signed/unsigned char` spellings were missing here. The
    # gap was invisible while arrays mapped to `!llvm.ptr` without ever looking
    # at the element type; once they recurse, `uint8_t[16]` resolves its element
    # through this function and `uint8_t` fell to the struct-name branch below as
    # `!llvm.struct<"uint8_t">` (undefined), while `unsigned char` missed even
    # that (the space fails the identifier regex) and became `!llvm.ptr`.
    # ggml's quant blocks are declared entirely in these spellings.
    elseif type_str == "char" || type_str == "int8_t" || type_str == "int8" ||
           type_str == "uint8" || type_str == "uint8_t" || type_str == "UInt8" ||
           type_str == "unsigned char" || type_str == "signed char" || type_str == "Cchar" ||
           type_str == "Cuchar"
        return "i8"
    elseif type_str == "short" || type_str == "int16_t" || type_str == "int16" || type_str == "unsigned short" || type_str == "uint16_t" || type_str == "uint16"
        return "i16"
    # C built-in types that DWARF may strip qualifiers from
    elseif type_str == "ptrdiff_t" || type_str == "ssize_t" || type_str == "intptr_t" || type_str == "uintptr_t"
        return "i64"
    # The three types a record can hold that are neither a word nor a double.
    # Each used to map to `!llvm.ptr` (or to a named struct no definition
    # backs), so a 16-byte `{ long double x; }` or `{ _Complex double z; }`
    # emitted as 8 bytes and `{ __int128 x; }` as 16 bytes of alignment 1,
    # against the rule that an emitted struct is its DWARF size and layout.
    # `f80` is LLVM's x86 extended precision: 10 bytes stored, 16 allocated
    # and 16-aligned, which is what `long double` is on x86-64; on AArch64 it
    # is IEEE quad, `f128` (`C_LONG_DOUBLE_MLIR`). A `_Complex` is its two
    # parts side by side, as clang lays it out.
    elseif type_str == "long double"
        return C_LONG_DOUBLE_MLIR
    elseif type_str == "complex float" || type_str == "_Complex float"
        return "!llvm.struct<(f32, f32)>"
    elseif type_str == "complex double" || type_str == "_Complex double"
        return "!llvm.struct<(f64, f64)>"
    elseif type_str == "complex long double" || type_str == "_Complex long double"
        return "!llvm.struct<($C_LONG_DOUBLE_MLIR, $C_LONG_DOUBLE_MLIR)>"
    elseif type_str == "__int128" || type_str == "unsigned __int128" || type_str == "__int128 unsigned" ||
           type_str == "__int128_t" || type_str == "__uint128_t" || type_str == "Int128" || type_str == "UInt128"
        return "i128"
    elseif type_str == "_Float16" || type_str == "__fp16" || type_str == "Float16"
        return "f16"
    elseif type_str == "complex"
        # `_Complex` with its element type lost: metadata from a parser that
        # recorded only the tag. The size is unknown; keep the old answer.
        return "!llvm.ptr"
    # Fixed-size arrays — MUST be tested before the pointer branch below, or
    # `char *[4]` matches on the '*' and collapses to a single pointer.
    #
    # There was no array case at all: `int8_t[32]` matched nothing, fell through
    # to the `!llvm.ptr` fallback, and claimed 8 bytes at align 8 instead of 32
    # bytes at align 1. That is why every ggml quant block failed layout —
    # `block_q8_0` reported `qs` "needs align 8 but sits at offset 2", and the
    # neighbouring blocks reported overlaps and past-the-end members for the
    # same reason. It also matters more than usual here because DWARF gives
    # these members `size = 0`, so the member record cannot supply the size
    # either; the mapped type is the only source of truth for the layout.
    #
    # The element must be a plain type name (optionally pointer-qualified), or
    # the metadata's spelling of a function pointer, `function_ptr(R; P)*`:
    # taken for one pointer, an array of two crossed a thunk with only its
    # first (`_sysv_array` reads the same two). No other paren is let in:
    # `int (*)[4]` is a POINTER to an array, 8 bytes, not an array member.
    elseif (am = match(r"^((?:[A-Za-z_][A-Za-z0-9_ ]*?|function_ptr\(.*\)\s*\*)\s*\**)\s*((?:\[\d*\])+)$",
                       type_str)) !== nothing
        elem = map_cpp_type(String(strip(String(am.captures[1]))), records)
        isempty(elem) && return "!llvm.ptr"   # T = void: no sensible element
        # Innermost dimension binds tightest: `T[4][8]` is 4 arrays of 8 T.
        dims = [isempty(d.captures[1]) ? 0 : parse(Int, d.captures[1])
                for d in eachmatch(r"\[(\d*)\]", String(am.captures[2]))]
        t = elem
        for n in Iterators.reverse(dims)
            t = "!llvm.array<$n x $t>"
        end
        return t
    elseif endswith(type_str, "*") || contains(type_str, "*") ||
           endswith(type_str, "&") || contains(type_str, "&") || # references are pointers in the ABI
           type_str == "unknown" # simplified pointer check
        return "!llvm.ptr"
    # Struct types?
    # If it matches a known struct name, we should return !llvm.struct<name> equivalent?
    # For now, let's treat unknown types as !llvm.ptr, but we might need to change this for pass-by-value.
    else
        # Check if it looks like a struct name (Alphanumeric)
        if occursin(r"^[A-Za-z0-9_]+$", type_str) && type_str != "Any"
             # Return as struct type alias (we will define these)
             return mlir_struct_ref(type_str)
        end
    end

    # Fallback
    # @warn "Unknown C++ type encountered: $type_str. Defaulting to !llvm.ptr."
    return "!llvm.ptr" 
end

"""
    map_cpp_type(type_str, records) -> String

`map_cpp_type` for a spelling read against a library's records (its
`struct_definitions`): a name that is one of them is that record or enum,
before it is anything else. The scalar map also answers Julia's spellings of
the C types (`Bool`, `Cint`, `UInt8`, `Cdouble`), and a library may declare a
`struct Bool`. Read as C's `bool`, its by-value return was a thunk returning
one byte where the wrapper took the record's sixteen (2026-11-17).
"""
function map_cpp_type(type_str::AbstractString, records)
    t = String(type_str)
    (records isa AbstractDict && occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", t) &&
     (haskey(records, t) || haskey(records, "__enum__" * t))) && return mlir_struct_ref(t)
    return _map_cpp_type(t, records)
end

"""
    get_llvm_signature(method) -> (String, String)

Get LLVM return type and argument types string from a method object.
Expects object to have `return_type` and `parameters` fields.
"""
function get_llvm_signature(method)
    # Map return type
    ret_type = map_cpp_type(getfield(method, :return_type))
    
    # Map parameters
    # Implicit 'this' pointer is always first arg for virtual methods
    arg_types = ["!llvm.ptr"]
    
    for param_type in getfield(method, :parameters)
        push!(arg_types, map_cpp_type(param_type))
    end
    
    return (ret_type, join(arg_types, ", "))
end

"""
    get_stl_container_size(c_type::String) -> Int

Returns the exact ABI byte size of common STL containers on x86_64 SysV.
Returns 0 if unknown. The table is `RepliBuild.stl_container_size`, which the
Builder reads too.
"""
get_stl_container_size(c_type::String)::Int = stl_container_size(c_type)


"""
    RecordIndex(structs)

What the lookups of one wrap know about one record table (`struct_definitions`):

  * `names`: a key without its trailing ` >` => the smallest key so spelled,
    `_fuzzy_struct_lookup`'s answer for a spelling that is no key itself;
  * `memo`: answers derived from the table alone, kept by whoever derives them
    (`record_memo`);
  * `cuts`: how many walks so far met a record they were already inside
    (`note_record_cut`), whose answer depends on where they started.

Good only while the table does not change, so one exists only inside
`with_record_index`.
"""
struct RecordIndex
    structs::Any
    names::Dict{String,String}
    memo::Dict{Tuple{Symbol,String},Any}
    cuts::Threads.Atomic{Int}
    lock::ReentrantLock                     # `memo`'s
end

_trimmed_key(s::AbstractString) = String(rstrip(s, [' ', '>']))

function RecordIndex(structs)
    names = Dict{String,String}()
    for k in keys(structs)
        s = String(k)
        n = _trimmed_key(s)
        (!haskey(names, n) || s < names[n]) && (names[n] = s)
    end
    return RecordIndex(structs, names, Dict{Tuple{Symbol,String},Any}(), Threads.Atomic{Int}(0), ReentrantLock())
end

const _RECORD_INDEX = ScopedValue{Union{Nothing,RecordIndex}}(nothing)

"""
    with_record_index(f, structs)

Run `f` with every record lookup in `structs` answered from one index
(`RecordIndex`), built here. `structs` must not change while `f` runs. Both
generators' entry points and `generate_jlcs_ir` run inside it, and one started
inside another for the same table shares its index.

Without it a spelling the table does not have cost a pass over every key: three
functions on a vector class of 6,000 small records made 296,000 of them
(2026-12-31).
"""
function with_record_index(f, structs)
    (structs isa AbstractDict && _record_index(structs) === nothing) || return f()
    return with(f, _RECORD_INDEX => RecordIndex(structs))
end

# The index in force for exactly this table, or `nothing`.
function _record_index(structs)::Union{Nothing,RecordIndex}
    ix = _RECORD_INDEX[]
    return ix !== nothing && ix.structs === structs ? ix : nothing
end

"""
    record_memo(f, structs, what, key)

`f()`, asked once per `(what, key)` inside `with_record_index` for this table
and every time outside it. `f` must read nothing but the table and `key`, and
its answer is shared: nobody changes it. An answer reached by a walk that was
cut at a record it was inside of is not kept.
"""
function record_memo(f, structs, what::Symbol, key::String)
    ix = _record_index(structs)
    ix === nothing && return f()
    id = (what, key)
    had = lock(() -> get(ix.memo, id, ix), ix.lock)        # `ix`: no answer yet
    had === ix || return had
    cuts = ix.cuts[]
    v = f()
    ix.cuts[] == cuts && lock(() -> ix.memo[id] = v, ix.lock)
    return v
end

"A walk of `structs` stopped at a record it was already inside of (`record_memo`)."
function note_record_cut(structs)
    ix = _record_index(structs)
    ix === nothing || Threads.atomic_add!(ix.cuts, 1)
    return nothing
end

"""
    _fuzzy_struct_lookup(c_type, structs) -> Union{String, Nothing}

Fuzzy-match a C type name against struct definition keys.
DWARF keys often have trailing " >" nesting artifacts from template types.
Of several fuzzy matches, the smallest key: the first one met was the first in
the Dict's order, so a thunk's by-value layout could change with the Julia
release. The wrapper side's `_fuzzy_dwarf_lookup` is this function. Here, below
StructGen and FunctionGen, so a struct body's member and a signature's
parameter find a record the same way.

Inside `with_record_index` a spelling that is no key is one Dict lookup;
outside it, a pass over the keys.
"""
function _fuzzy_struct_lookup(c_type::String, structs::Any)
    haskey(structs, c_type) && return c_type
    key = c_type * " >"
    haskey(structs, key) && return key
    ix = _record_index(structs)
    return ix === nothing ? _scan_struct_keys(_trimmed_key(c_type), structs) :
                            get(ix.names, _trimmed_key(c_type), nothing)
end

# The smallest key that is `trimmed` up to trailing ` >`, by looking at each.
function _scan_struct_keys(trimmed::String, structs)
    hit = nothing
    for k in keys(structs)
        s = String(k)
        rstrip(s, [' ', '>']) == trimmed && (hit === nothing || s < hit) && (hit = s)
    end
    return hit
end

end
