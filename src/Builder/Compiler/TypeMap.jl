# Compiler/TypeMap.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# C and C++ type spellings -> Julia types and sizes: `dwarf_type_to_julia`,
# `get_type_size`, `cpp_to_julia_type`.

# =============================================================================
# DWARF DEBUG INFO PARSING - Type Extraction
# =============================================================================

# Comprehensive C/C++ → Julia type map. Hoisted to module scope so it is
# allocated once at module load, not once per call to dwarf_type_to_julia.
const _DWARF_TYPE_MAP = Dict{String,String}(
    # Void
    "void" => "Cvoid",

    # Boolean
    "bool" => "Bool",
    "_Bool" => "Bool",

    # Character types
    "char" => "Cchar",
    "signed char" => "Int8",
    "unsigned char" => "Cuchar",
    "wchar_t" => "Cwchar_t",
    "char8_t" => "UInt8",
    "char16_t" => "UInt16",
    "char32_t" => "UInt32",

    # Standard integers (platform-dependent sizes)
    "short" => "Cshort",
    "short int" => "Cshort",
    "signed short" => "Cshort",
    "signed short int" => "Cshort",
    "unsigned short" => "Cushort",
    "unsigned short int" => "Cushort",

    "int" => "Cint",
    "signed int" => "Cint",
    "signed" => "Cint",
    "unsigned int" => "Cuint",
    "unsigned" => "Cuint",

    "long" => "Clong",
    "long int" => "Clong",
    "signed long" => "Clong",
    "signed long int" => "Clong",
    "unsigned long" => "Culong",
    "unsigned long int" => "Culong",

    "long long" => "Clonglong",
    "long long int" => "Clonglong",
    "signed long long" => "Clonglong",
    "signed long long int" => "Clonglong",
    "unsigned long long" => "Culonglong",
    "unsigned long long int" => "Culonglong",

    # Fixed-width integers (stdint.h)
    "int8_t" => "Int8",
    "int16_t" => "Int16",
    "int32_t" => "Int32",
    "int64_t" => "Int64",
    "uint8_t" => "UInt8",
    "uint16_t" => "UInt16",
    "uint32_t" => "UInt32",
    "uint64_t" => "UInt64",

    # Floating point
    "float" => "Cfloat",
    "double" => "Cdouble",
    "long double" => "NTuple{2, UInt64}",  # 80-bit extended precision in 16-byte slot

    # Size types
    "size_t" => "Csize_t",
    "ssize_t" => "Cssize_t",
    "ptrdiff_t" => "Cptrdiff_t",
    "intptr_t" => "Cintptr_t",
    "uintptr_t" => "Cuintptr_t",

    # Time types
    "time_t" => "Ctime_t",

    # Special types. DWARF names the unsigned one `unsigned __int128` (clang)
    # or `__int128 unsigned` (GCC); `__uint128_t` is a typedef of it.
    "__int128" => "Int128",
    "__int128_t" => "Int128",
    "unsigned __int128" => "UInt128",
    "__int128 unsigned" => "UInt128",
    "__uint128_t" => "UInt128",

    # C11 _Complex types
    "_Complex float" => "ComplexF32",
    "_Complex double" => "ComplexF64",
    "complex float" => "ComplexF32",
    "complex double" => "ComplexF64",
    "float _Complex" => "ComplexF32",
    "double _Complex" => "ComplexF64",
    # DWARF spells every width `complex`; `_complex_base_name` rewrites it
    # to one of these before the lookup.
    "complex float" => "ComplexF32",
    "complex double" => "ComplexF64",
    "complex long double" => "ComplexF64",
)

"""
    _complex_base_name(nbytes) -> String

DWARF names every C `_Complex` width `complex`. The byte size is the element
width doubled: 8 is `float`, 16 is `double`, 32 is `long double`. An unknown
size stays `complex`, which maps to `Any` and is refused rather than guessed.
"""
function _complex_base_name(nbytes::Int)::String
    nbytes == 8 && return "complex float"
    nbytes == 16 && return "complex double"
    nbytes == 32 && return "complex long double"
    return "complex"
end

"""
Comprehensive C/C++ type to Julia type mapping.
Handles all standard C/C++ types including sized integers, pointers, and qualifiers.
"""
function dwarf_type_to_julia(c_type::AbstractString)::String
    # Clean up type (remove extra spaces, trailing qualifiers)
    c_type = strip(c_type)

    # Direct match
    if haskey(_DWARF_TYPE_MAP, c_type)
        return _DWARF_TYPE_MAP[c_type]
    end

    # Handle pointer types (T*)
    if endswith(c_type, "*")
        # Strip pointer and get base type
        base_type = strip(replace(c_type, r"\*$" => ""))
        base_type = replace(base_type, r"\bconst\b" => "")
        base_type = replace(base_type, r"\bvolatile\b" => "")
        base_type = strip(base_type)

        # Special case: char* / i8* → Cstring (null-terminated C strings). Only
        # plain `char` is text: `signed char*` is bytes, `Ptr{Int8}` on every
        # host (`Cchar` is `UInt8` on AArch64), as `int8_t*` and `unsigned
        # char*` already are; a `Cstring` return copied {-1, -2, 0} into a
        # `String`. Metadata written before says `Cstring`, which the wrap
        # corrects from the return's `c_type` (`Wrapper._signed_char_returns!`).
        if base_type == "char" || base_type == "i8"
            return "Cstring"
        end
        base_type == "signed char" && return "Ptr{Int8}"

        # void* → Ptr{Cvoid}
        if base_type == "void" || isempty(base_type)
            return "Ptr{Cvoid}"
        end

        # Nested pointers: T** → Ptr{Ptr{...}}
        if endswith(base_type, "*")
            inner = dwarf_type_to_julia(base_type)
            return "Ptr{$inner}"
        end

        # Resolve base type through the type map
        julia_base = dwarf_type_to_julia(base_type)
        if julia_base != "Any"
            return "Ptr{$julia_base}"
        end

        # Unknown base type — keep as Ptr{Cvoid}
        return "Ptr{Cvoid}"
    end

    # Handle reference types (T& and T&&: both are an address at the ABI level —
    # stripping one `&` from `T&&` gave `Ref{Ref{T}}`)
    if endswith(c_type, "&")
        base_type = strip(replace(c_type, r"&&?$" => ""))
        base_type = replace(base_type, r"\bconst\b" => "")
        base_type = replace(base_type, r"\bvolatile\b" => "")
        base_type = strip(base_type)

        julia_base = dwarf_type_to_julia(base_type)
        if julia_base != "Any"
            return "Ref{$julia_base}"
        end
        return "Ref{Cvoid}"
    end

    # Handle const/volatile qualifiers
    if startswith(c_type, "const ") || startswith(c_type, "volatile ")
        clean_type = replace(c_type, "const " => "")
        clean_type = replace(clean_type, "volatile " => "")
        return dwarf_type_to_julia(strip(clean_type))
    end

    # Unknown type - return Any for safety
    return "Any"
end

"""
    as_return_julia_type(c_type, mapped) -> String

Adjust a mapped Julia type for a RETURN position.

Only C++ reference types differ. A `T&` is an ADDRESS at the ABI level — the
callee returns a pointer and the reference-ness is a source-language fiction —
but both type mappers render it `Ref{T}`, because in a PARAMETER position that
is correct *and* ergonomic: the caller passes a `Ref` and Julia converts it to a
pointer at the boundary.

In a return position `Ref{T}` is neither. `JITManager._invoke_call` allocates the
result buffer as `Ref{T}()`, so a `Ref{Cvoid}` return asks for
`Ref{Ref{Cvoid}}()` — an undefined reference whose `unsafe_convert` raises
`UndefRefError` *before the call is ever made*. `ImGui::GetIO()`
(`ImGuiIO&`, DWARF size 8) died exactly there.

Reported as `Ref{Nothing}` because `Cvoid === Nothing`, which reads like a
void-return bug and is why this was mis-filed as one.
"""
function as_return_julia_type(c_type::AbstractString, mapped::AbstractString)::String
    endswith(strip(String(c_type)), "&") || return String(mapped)
    m = match(r"^Ref\{(.*)\}$", String(mapped))
    return m === nothing ? String(mapped) : "Ptr{$(m.captures[1])}"
end

# C/C++ → byte size. `long` and `wchar_t` follow the host ABI (Julia's Clong /
# Cwchar_t); everything else is the same on LP64 and LLP64 x86_64.
# `get_type_size` feeds packed-detection / `_is_struct_unsafe`. A miss returns
# 0, which poisons those checks — so DWARF spellings like `long int` have to
# land in this table, not fall through.
const _C_LONG_BYTES = sizeof(Clong)
const _C_WCHAR_BYTES = sizeof(Cwchar_t)
const _C_TYPE_SIZE_MAP = Dict{String,Int}(
    "void" => 0,
    "bool" => 1, "_Bool" => 1,
    "char" => 1, "signed char" => 1, "unsigned char" => 1,
    "int8_t" => 1, "uint8_t" => 1,
    "short" => 2, "unsigned short" => 2,
    "int16_t" => 2, "uint16_t" => 2,
    "int" => 4, "unsigned int" => 4,
    "int32_t" => 4, "uint32_t" => 4,
    "long" => _C_LONG_BYTES, "unsigned long" => _C_LONG_BYTES,
    "Clong" => _C_LONG_BYTES, "Culong" => _C_LONG_BYTES,
    "long long" => 8, "unsigned long long" => 8,
    "int64_t" => 8, "uint64_t" => 8,
    "float" => 4,
    "double" => 8,
    "long double" => 16,
    "size_t" => 8, "ssize_t" => 8,
    "ptrdiff_t" => 8,
    "intptr_t" => 8, "uintptr_t" => 8,
    "wchar_t" => _C_WCHAR_BYTES, "Cwchar_t" => _C_WCHAR_BYTES,
    "char8_t" => 1, "char16_t" => 2, "char32_t" => 4,
    "__int128" => 16, "__uint128_t" => 16,
    "__int128_t" => 16, "unsigned __int128" => 16, "__int128 unsigned" => 16,
)

"""
    _c_type_size_key(c_type) -> String

Strip cv-qualifiers and fold DWARF/clang spellings (`long int` → `long`) so
the size table has one entry per ABI type.
"""
function _c_type_size_key(c_type::AbstractString)::String
    s = replace(strip(String(c_type)), r"\b(const|volatile|mutable)\b\s*" => "")
    s = strip(replace(s, r"\s+" => " "))
    s = replace(s, r"\blong int\b" => "long")
    s = replace(s, r"\bshort int\b" => "short")
    s = replace(s, r"^signed long$" => "long")
    s = replace(s, r"^signed short$" => "short")
    s = replace(s, r"^signed int$" => "int")
    s = replace(s, r"^signed$" => "int")
    return s
end

"""
Get type size in bytes from C/C++ type name.
"""
function get_type_size(c_type::AbstractString)::Int
    stripped = _c_type_size_key(c_type)

    # Pointers/references are word-sized on every x86_64 ABI we target.
    if endswith(stripped, "*") || endswith(stripped, "&")
        return 8
    end

    return get(_C_TYPE_SIZE_MAP, stripped, 0)
end

"""
Convert C++ type to Julia type.
Basic type mapping - can be enhanced with type registry.

# Arguments
- `cpp_type`: C++ type string
- `struct_names`: Set of known struct/class names from DWARF
- `enum_names`: Set of known enum names from DWARF
"""
const _CPP_TO_JULIA_TYPE_MAP = Dict{String,String}(
    "int" => "Cint",
    "unsigned int" => "Cuint",
    "long" => "Clong",
    "unsigned long" => "Culong",
    "short" => "Cshort",
    "unsigned short" => "Cushort",
    "char" => "UInt8",
    "unsigned char" => "UInt8",
    "float" => "Cfloat",
    "double" => "Cdouble",
    "bool" => "Bool",
    "_Bool" => "Bool",
    "void" => "Cvoid",

    # NO `char*` / `const char*` ENTRY, DELIBERATELY. Two used to sit here
    # mapping to `Cstring`, and they were unreachable: `cpp_to_julia_type` peels
    # trailing `*` BEFORE consulting this map, so a pointer never reaches a
    # pointer-spelled key. They read as if this map unified the two type
    # mappings, and it does not.
    #
    # It must not. `dwarf_type_to_julia` (RETURN types) maps `char*` to
    # `Cstring`, which is what the whole Cstring return policy is built on —
    # `_cstring_wrapper_pair`, the `_ptr` siblings, `_assert_cstring_policy`.
    # This map serves PARAMETERS and gives `Ptr{UInt8}`. Two answers to one C
    # spelling, on purpose, because they answer different questions. Re-adding a
    # `char*` key here would not change behaviour (still unreachable) but would
    # re-plant the idea that these should agree. See the 2026-08-20 note.

    # DWARF's CANONICAL INTEGER SPELLINGS. DWARF emits the expanded form
    # (`long int`, `short int`, `signed char`), and this map only had the short
    # ones — so those parameters resolved to `Any` while the return path typed
    # them correctly. Measured across the Hub: 11 parameters affected, so the
    # gap is narrow, but every one of these is an ordinary integer with nothing
    # subtle about its ABI.
    "signed" => "Cint",
    "signed int" => "Cint",
    "unsigned" => "Cuint",
    "signed char" => "Int8",
    "short int" => "Cshort",
    "signed short" => "Cshort",
    "signed short int" => "Cshort",
    "unsigned short int" => "Cushort",
    "long int" => "Clong",
    "signed long" => "Clong",
    "signed long int" => "Clong",
    "unsigned long int" => "Culong",
    "long long int" => "Clonglong",
    "signed long long" => "Clonglong",
    "signed long long int" => "Clonglong",
    "unsigned long long int" => "Culonglong",
    "wchar_t" => "Cwchar_t",
    "char8_t" => "UInt8",
    "char16_t" => "UInt16",
    "char32_t" => "UInt32",
    "time_t" => "Ctime_t",

    # `__int128` and `unsigned __int128` (GCC's DWARF: `__int128 unsigned`;
    # `__int128_t`/`__uint128_t` are typedefs of them) are INTEGER class in
    # both eightbytes. `Int128`/`UInt128` are the Julia types, and `ccall`
    # passes one as C does only while both halves fit in registers; the C
    # generator refuses the positions where it does not
    # (`Wrapper._c_int128_misplaced`), and a thunk passes `i128`.
    "__int128" => "Int128",
    "__int128_t" => "Int128",
    "unsigned __int128" => "UInt128",
    "__int128 unsigned" => "UInt128",
    "__uint128_t" => "UInt128",

    # `long double` is DELIBERATELY ABSENT. It is x87 80-bit, SysV class X87,
    # passed on the x87 stack — NOT in the integer registers an `NTuple{2,UInt64}`
    # would claim. The return map answers `NTuple{2, UInt64}`, which is a storage
    # size, not a calling convention. Typing it here would convert a loud `Any`
    # into a silently mis-passed argument, which is strictly worse. 6 parameters
    # in fmt hit this and should keep failing visibly until the classifier grows
    # an X87 path.
    "size_t" => "Csize_t",
    "ssize_t" => "Cssize_t",
    "ptrdiff_t" => "Cptrdiff_t",
    "intptr_t" => "Cintptr_t",
    "uintptr_t" => "Cuintptr_t",
    "int8_t" => "Int8",
    "uint8_t" => "UInt8",
    "int16_t" => "Int16",
    "uint16_t" => "UInt16",
    "int32_t" => "Int32",
    "uint32_t" => "UInt32",
    "int64_t" => "Int64",
    "uint64_t" => "UInt64",
    "long long" => "Clonglong",
    "unsigned long long" => "Culonglong",
    # C11 _Complex types
    "_Complex float" => "ComplexF32",
    "_Complex double" => "ComplexF64",
    "complex float" => "ComplexF32",
    "complex double" => "ComplexF64",
    "float _Complex" => "ComplexF32",
    "double _Complex" => "ComplexF64",
    "complex float" => "ComplexF32",
    "complex double" => "ComplexF64",
    "complex long double" => "ComplexF64",
)

const _CPP_INTERNAL_TYPE_BLOCKLIST = Set{String}([
    "__va_list_tag", "__mbstate_t", "_va_list_tag", "_mbstate_t", "max_align_t",
])

function cpp_to_julia_type(cpp_type::AbstractString,
                           struct_names::Set{String}=Set{String}(),
                           enum_names::Set{String}=Set{String}())::String
    # Strip qualifiers
    cpp_type = strip(cpp_type)
    cpp_type = replace(cpp_type, r"^const\s+" => "")
    cpp_type = replace(cpp_type, r"^volatile\s+" => "")

    # Clean up internal compiler types to avoid leaking them
    base_type_for_check = strip(replace(cpp_type, r"[*&\[\]\s\d]+$" => ""))
    if base_type_for_check in _CPP_INTERNAL_TYPE_BLOCKLIST
        cpp_type = replace(cpp_type, base_type_for_check => "void")
    end

    type_map = _CPP_TO_JULIA_TYPE_MAP

    # Strip _Atomic qualifier — same ABI layout as the underlying type
    cpp_type = replace(cpp_type, r"\b_Atomic\b\s*" => "")
    cpp_type = strip(cpp_type)

    # Handle arrays: type[size] or type[size1][size2]
    # Examples: "double[3]" -> "NTuple{3, Cdouble}"
    #           "int[3][4]" -> "NTuple{12, Cint}"  (flattened)
    # The extents are the trailing run only. An element can hold brackets of
    # its own: `function_ptr(void; int[4]*)*[2]` is two function pointers, and
    # `int[4]*[2]` two pointers, where the first `[` gave eight of each.
    if contains(cpp_type, "[") && contains(cpp_type, "]")
        # Extract element type and dimensions
        array_match = match(r"^(.+?)((?:\[\d+\])+)$", cpp_type)
        if !isnothing(array_match)
            element_type_str = strip(array_match.captures[1])
            dims_str = array_match.captures[2]

            # Parse dimensions: [3][4] -> [3, 4]
            dims = Int[]
            for dim_match in eachmatch(r"\[(\d+)\]", dims_str)
                push!(dims, parse(Int, dim_match.captures[1]))
            end

            if !isempty(dims)
                # Calculate total size (product of dimensions)
                total_size = prod(dims)

                # Map element type to Julia (with struct/enum awareness)
                element_julia_type = cpp_to_julia_type(element_type_str, struct_names, enum_names)

                # Return as NTuple (flattened)
                return "NTuple{$total_size, $element_julia_type}"
            end
        end
    end

    # Handle function pointers (and pointers to function pointers)
    # First, strip trailing '*' if present, and then check for "function_ptr("
    temp_cpp_type = replace(cpp_type, r"\*+$" => "") # Temporarily strip pointers for the check
    if startswith(temp_cpp_type, "function_ptr(")
        return "Ptr{Cvoid}"
    end

    # Check if it's a user-defined struct/class (before pointer handling)
    base_type = replace(cpp_type, r"[*&\s]+$" => "")  # Strip pointer/ref/spaces
    base_type = strip(base_type)

    if base_type in struct_names
        # A reference is to what is in front of it, which may be a pointer:
        # `X*&` and `X* const&` (DWARF: `const X*&`) are the address of an
        # `X*`, `Ref{Ptr{X}}`. Counting only the stars at the end of the
        # spelling typed them `Ref{X}`, one level short, so the callee read the
        # object's bytes as a pointer (and wrote one into them).
        if endswith(cpp_type, "&")
            inner = strip(replace(cpp_type, r"&&?$" => ""))
            return "Ref{$(cpp_to_julia_type(inner, struct_names, enum_names))}"
        end
        # Count pointer levels: sqlite3** → 2, sqlite3* → 1
        ptr_suffix = match(r"(\*+)\s*$", cpp_type)
        if !isnothing(ptr_suffix)
            ptr_count = length(ptr_suffix.captures[1])
            result = base_type
            for _ in 1:ptr_count
                result = "Ptr{$result}"
            end
            return result
        elseif contains(cpp_type, "&")
            return "Ref{$base_type}"
        else
            return base_type  # Use struct name directly
        end
    end

    # An enum BY VALUE is used by name (the type the wrapper emits for it). A
    # pointer or reference to one is an address, typed by the branches below
    # like a pointer to any scalar: `E*` is `Ptr{E}`, `E**` `Ptr{Ptr{E}}`,
    # `E&` and `const E&` `Ref{E}`. Returning the name for those too wrapped
    # `void out(enum E *)` as taking the enum's VALUE, and C wrote through it
    # as an address.
    if cpp_type in enum_names
        return String(cpp_type)
    end

    # Handle pointers (for non-struct types)
    if endswith(cpp_type, "*")
        # Map the base type first, then wrap in Ptr{}
        base = strip(cpp_type[1:end-1])
        base_julia = cpp_to_julia_type(base, struct_names, enum_names)
        # If base mapped to a specific type, use it; otherwise fall back to Ptr{Cvoid}.
        # An enum maps to its own name.
        if base_julia != "Any" && (base_julia != base || base in enum_names)
            return "Ptr{$base_julia}"
        else
            return "Ptr{Cvoid}"
        end
    end

    # Handle references (for non-struct types). `T&&` is one reference, not two.
    if endswith(cpp_type, "&")
        base = strip(replace(cpp_type, r"&&?$" => ""))
        return "Ref{$(cpp_to_julia_type(base, struct_names, enum_names))}"
    end

    # Fallback to type map or Any
    return get(type_map, cpp_type, "Any")
end
