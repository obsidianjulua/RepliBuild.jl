# Wrapper/Utils/Signatures.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Dispatch signatures and argument conversions: concrete C types, integer,
# `char` and bitfield conversions, `_method_sig_keys`.

const _FUNC_SIG_RE = r"^function\s+([A-Za-z_][A-Za-z0-9_!.]*)\((.*?)\)(?:::\S.*)?\s*$"m

"""
    _split_toplevel_commas(s) -> Vector{SubString}

Split on commas at bracket depth 0. A parameter's TYPE may contain commas —
`Union{AbstractString,Cstring}`, `NTuple{8,UInt8}`, `Dict{Symbol,Int}` — and a
flat `split(s, ',')` turns one argument into two, silently changing the
dispatch key this module keys dedup on. Depth is tracked over `{}`, `()` and
`[]` and clamped at 0 so an unbalanced closer can't drive it negative.
"""
function _split_toplevel_commas(s::AbstractString)
    parts = SubString{String}[]
    str = String(s)
    depth = 0
    start = 1
    for (i, c) in pairs(str)
        if c in ('{', '(', '[')
            depth += 1
        elseif c in ('}', ')', ']')
            depth = max(0, depth - 1)
        elseif c == ',' && depth == 0
            push!(parts, SubString(str, start, prevind(str, i)))
            start = nextind(str, i)
        end
    end
    push!(parts, SubString(str, start))
    return parts
end

# The Julia type each C alias names on this host, by name: `Cint` → `Int32`.
# The aliases are not injective per host: `Cint === Clong` on LLP64 (Windows),
# `Clong === Clonglong` and `Culong === Csize_t` on LP64 (Linux). Two spellings
# of one width are one dispatch signature, and a module that defines it twice
# is "Method overwriting is not permitted during Module precompilation" in
# every consumer (2026-10-31). Anything that predicts or compares a signature
# compares these, never the spellings: `_integer_width_overloads` decides
# strictness by them, and `_method_sig_keys` keys by them.
const _C_ALIAS_CONCRETE = Dict{String,String}(
    n => string(getfield(Base, Symbol(n))) for n in
    ("Cchar", "Cuchar", "Cshort", "Cushort", "Cint", "Cuint", "Clong", "Culong",
     "Clonglong", "Culonglong", "Csize_t", "Cssize_t", "Cintmax_t", "Cuintmax_t",
     "Cptrdiff_t", "Cwchar_t", "Cfloat", "Cdouble"))

"The concrete type name a C alias stands for on this host; any other name as is."
_concrete_ctype(t::AbstractString) = get(_C_ALIAS_CONCRETE, String(t), String(t))

"A signature type with every C alias in it spelled concretely (`Ptr{Csize_t}` → `Ptr{UInt64}`), and `Base.ComplexF64` as `ComplexF64`."
_concrete_sig_type(t::AbstractString) =
    replace(replace(String(t), r"\bBase\.(?=ComplexF(?:32|64)\b)" => ""),
            r"\b[A-Z][A-Za-z0-9_]*\b" => s -> get(_C_ALIAS_CONCRETE, s, s))

"""
    _C_INTEGER_PARAM

The Julia type a C wrapper's integer parameter takes: any `Integer`, and any
enum. C converts an enumerator to an integer silently and APIs are written
for that: raylib declares `enum KeyboardKey` and `bool IsKeyDown(int key)`,
and every raylib program says `IsKeyDown(KEY_SPACE)`. An open enum is not an
`Integer` (so `KEY_SPACE + 1` stays an error), and `::Integer` refused the
call before the body's `Cint(key)`, which Base defines for every `Enum`, ran.
GeneratorC and the C arm of the shared varargs path spell the position
through this. C++ keeps `Integer`: an overload set can hold `f(int)` beside
`f(E)`, whose `::Any` method this union would take the enum from.
"""
const _C_INTEGER_PARAM = "Union{Integer, Base.Enum}"

"""
The ccall types a C wrapper relaxes to `_C_INTEGER_PARAM` and converts in the
body: the C aliases, and the fixed-width types the metadata spells for
`int32_t`, `uint8_t` and the rest. Without the second group `add_i32(10, 32)`
was a MethodError (an `Int` literal is not an `Int32`), and so was an
enumerator. GeneratorC and the C arm of the varargs path read this one list.
"""
const _C_INTEGER_PARAM_CTYPES = ("Cint", "Cuint", "Clong", "Culong", "Cshort", "Cushort",
                                 "Clonglong", "Culonglong", "Csize_t", "Cssize_t",
                                 "Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32", "Int64", "UInt64",
                                 "Cchar")

"""
    _char_param_ctype(julia_type, c_type) -> String

The ccall type of a parameter taken BY VALUE as a character type, from its C
spelling: plain `char` is `Cchar`, the host's `char` (`Int8` on x86-64,
`UInt8` on AArch64), and `signed char` is `Int8` on every host. The metadata
spells a plain `char` parameter `UInt8` (the parameter map's answer, which
`char*` positions rely on) and `signed char` `Cchar`, and `ccall` extends an
`i8` by the Julia type's sign: a `UInt8` is passed `zeroext` where clang's
callee reads a `char` `signext` on x86-64. Any other parameter keeps
`julia_type`, a pointer to `char` included. Both generators' parameter step
(`_ccall_param_type`) asks this, so a re-wrap fixes old metadata.
"""
function _char_param_ctype(julia_type::AbstractString, c_type::AbstractString)::String
    ct = strip(replace(String(c_type), r"\b(?:const|volatile)\b" => ""))
    ct == "char" && julia_type in ("UInt8", "Int8", "Cchar") && return "Cchar"
    ct == "signed char" && julia_type in ("Int8", "Cchar") && return "Int8"
    return String(julia_type)
end

"""
    _integer_arg_conversion(ctype, name) -> String

The expression a wrapper body converts an integer argument `name` to its C
type `ctype` with. `Cint(x)` for every integer but plain `char`: C converts
any integer to a `char` implicitly, and `char` is signed on one host and
unsigned on another, so `0x41`, `65` and `Cchar(65)` are one argument, and so
are `250` and `Cchar(-6)` on a signed-`char` host. Any value that is a valid
`char` or a valid byte (-128..255) is taken as its byte; anything else is an
`InexactError`. An enum passes through `Integer`, as `Cint(e)` does. The C
generator, the C arm of the varargs path, and both C++ bodies (`ccall` and
Tier 2) convert through this, and so is a real number at a `double` or `float`
(`Cdouble(x)`: rounded, and infinite where a `float` cannot hold it).
"""
_integer_arg_conversion(ctype::AbstractString, name::AbstractString) =
    ctype == "Cchar" ?
        "(let v = Base.Integer($name); -128 <= v <= 255 || Base.throw(Base.InexactError(:Cchar, Cchar, $name)); v % Cchar end)" :
        "$ctype($name)"

"""
    _open_enum_type_names(chunks) -> Set{String}

The enum types of an enum section (`_EnumChunk`s) that are open enums
(`_open_enum_chunk`), an alias of one included: every pending enum but a
bitmask, which is an integer alias (`_is_bitflag_enum`, decided on the same
values the renderer decides on).
"""
function _open_enum_type_names(chunks)::Set{String}
    open = Set{String}(c.name for c in chunks
                       if c isa _PendingEnum && !_is_bitflag_enum(last.(c.members)))
    for c in chunks
        c isa _PendingEnumAlias && c.canonical in open && push!(open, c.name)
    end
    return open
end

"""
    _bitflag_enum_type_bases(chunks) -> Dict{String,String}

The enum types of an enum section that are bitmasks, emitted as an integer
alias (`_bitflag_enum_chunk`, decided on the same values the renderer decides
on), each with the integer type it is an alias of; an alias of one included.

A C wrapper's parameter of such a type takes any integer, as one of the C
integer types does (`_C_INTEGER_PARAM`), converted to that type by
`_integer_arg_conversion`, which range-checks (2026-12-06). It was the alias
itself, which is exactly the integer type: libvterm's `vterm_keyboard_key(vt,
KEY_ENTER, 0)` was a `MethodError`, since `mod::VTermModifier` is
`mod::UInt32` and `0` is an `Int`, while every plain integer and open-enum
parameter beside it took the `0`.
"""
function _bitflag_enum_type_bases(chunks)::Dict{String,String}
    out = Dict{String,String}()
    for c in chunks
        c isa _PendingEnum && !isempty(c.members) && _is_bitflag_enum(last.(c.members)) &&
            (out[c.name] = c.julia_underlying)
    end
    for c in chunks
        c isa _PendingEnumAlias && haskey(out, c.canonical) && (out[c.name] = out[c.canonical])
    end
    return out
end

"""
    _bitfield_signed_type(member, dwarf_structs) -> Union{Nothing,String}

The Julia type a SIGNED bitfield is read as, or `nothing` for one read as
unsigned. A bitfield's value is its declared type's: `int c:7` holds
-64..63, `unsigned d:17` 0..131071. The type is the member's declared one
(`Cint`, `Int64`), plain `char` the host's (`Cchar`), and an enum's its
underlying integer's (`__enum__<name>`'s `julia_type`), which is how the
compiler reads an enum bitfield. A width the type cannot hold (C++ allows
`int x:40`) is `nothing`, as are `bool` and every unsigned type.
"""
function _bitfield_signed_type(member, dwarf_structs)::Union{Nothing,String}
    bits = get(member, "bit_size", 0)
    bits isa Integer || return nothing
    t = _bitfield_value_type(member, dwarf_structs)
    width = get(Dict("Int8" => 8, "Int16" => 16, "Int32" => 32, "Int64" => 64), _concrete_ctype(t), 0)
    return 1 <= bits <= width ? t : nothing
end

"""
    _bitfield_value_type(member, dwarf_structs) -> String

The Julia spelling of the type a bitfield's value has: its declared type's,
plain `char` the host's `Cchar`, and an enum's its underlying integer's.
"""
function _bitfield_value_type(member, dwarf_structs)::String
    ct = String(strip(replace(String(get(member, "c_type", "")), r"\b(?:const|volatile)\b" => "")))
    ct == "char" && return "Cchar"
    ct == "signed char" && return "Int8"
    name = replace(ct, r"^enum\s+" => "")
    key = "__enum__" * name
    haskey(dwarf_structs, key) || (key = "__enum__" * last(split(name, "::")))
    return haskey(dwarf_structs, key) ? String(get(dwarf_structs[key], "julia_type", "")) :
                                        String(get(member, "julia_type", ""))
end

"""
    _bitfield_store_prelude(setter, member, dwarf_structs) -> String

The first lines of a bitfield's setter, which make `v` the value C stores
before the setter keeps the field's low bits. Both generators write their
setters with it.

- A signed field: `_bitfield_signed_store`, its range or an `InexactError`.
- A `bool` field: C converts to `bool` before it stores, so any integer but
  zero is `true`. Kept by its low bits, 2, 4 and 256 were `false`.
- An unsigned one: nothing. C keeps the low bits there too.
"""
function _bitfield_store_prelude(setter::AbstractString, member, dwarf_structs)::String
    signed_t = _bitfield_signed_type(member, dwarf_structs)
    signed_t === nothing || return _bitfield_signed_store(setter, member["bit_size"], signed_t)
    _bitfield_value_type(member, dwarf_structs) == "Bool" && return "    v = !Base.iszero(v)\n"
    return ""
end

"""
    _bitfield_sign_extend(raw, bits, T) -> String

The expression reading a signed bitfield from `raw`, the field's `bits` bits
as an unsigned integer: shifted to the top of 64 bits and back as `Int64`,
an arithmetic shift, then narrowed to `T` (which holds it:
`_bitfield_signed_type`).
"""
_bitfield_sign_extend(raw::AbstractString, bits::Integer, T::AbstractString) =
    "(Base.reinterpret(Int64, Base.UInt64($raw) << $(64 - bits)) >> $(64 - bits)) % $T"

"""
    _bitfield_signed_store(setter, bits, T) -> String

The first lines of a signed bitfield's setter: a value outside the field's
range (-2^(bits-1) .. 2^(bits-1)-1) is an `InexactError`, as a conversion
to a type that narrow would be, and one inside is rebound to its two's
complement bits, which the setter's unsigned store takes as it takes an
unsigned field's value.
"""
function _bitfield_signed_store(setter::AbstractString, bits::Integer, T::AbstractString)
    lo = -(Int128(1) << (bits - 1))
    hi = (Int128(1) << (bits - 1)) - 1
    mask = (UInt128(1) << bits) - 1
    return "    ($lo <= v <= $hi) || Base.throw(Base.InexactError(:$setter, $T, v))\n" *
           "    v = (v % UInt64) & Base.UInt64($mask)\n"
end

"""
    _method_sig_keys(chunk) -> Vector{String}

Dispatch-significant signature keys (`name(argtype,argtype,…)`) for every
top-level `function` definition in an emitted code chunk. Keyword arguments
and default values are ignored — they don't participate in dispatch. A C
alias is keyed by the type it names on this host (`_concrete_sig_type`), so
`x::Clong` and `x::Clonglong` are one key where they are one type.
"""
function _method_sig_keys(chunk::AbstractString)
    keys = String[]
    for m in eachmatch(_FUNC_SIG_RE, chunk)
        name = m.captures[1]
        args = first(split(m.captures[2], ';'; limit=2))   # drop kwargs
        argtypes = String[]
        if !isempty(strip(args))
            for a in _split_toplevel_commas(args)
                a = strip(first(split(a, '='; limit=2)))   # drop default value
                isempty(a) && continue
                push!(argtypes, occursin("::", a) ?
                      _concrete_sig_type(strip(last(split(a, "::"; limit=2)))) : "Any")
            end
        end
        push!(keys, string(name, "(", join(argtypes, ","), ")"))
    end
    return keys
end

"""
    _aggregate_return_spelling(c_type) -> Bool

Whether a return's C spelling, once the type map has left its Julia type
`Any`, is a value of a record rather than a pointer or `void`: the declarator
test of the plain-call paths (`is_struct_return` in both generators, the
varargs path's trap), read outside the template arguments
(`_outside_template_args`). A `*` or `void` inside them is not the type's:
`std::vector<T>::iterator` is libstdc++'s `__normal_iterator<T *, …>`, an
8-byte record, and read over the whole spelling it was taken for a pointer, so
neither the struct return nor the trap fired and the call declared `Any` as
its return, which refused the whole wrapper (toml++'s `path::begin()`,
2026-12-11). Empty and `unknown` are the caller's business.
"""
function _aggregate_return_spelling(c_type::AbstractString)::Bool
    outer = _outside_template_args(c_type)
    return !occursin('*', outer) && !occursin("void", outer)
end
