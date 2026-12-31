# Wrapper/Utils/Identifiers.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Words Julia reserves and types it already has, the generator's own field
# names, and a parameter's name (`_argument_name`).

# Complete set of Julia reserved keywords and soft keywords for enum member escaping
const _JULIA_KEYWORDS = Set([
    "baremodule", "begin", "break", "catch", "const", "continue", "do",
    "else", "elseif", "end", "export", "false", "finally", "for",
    "function", "global", "if", "import", "in", "let", "local",
    "macro", "module", "mutable", "nothing", "quote", "return",
    "struct", "true", "try", "type", "using", "while", "abstract",
    "primitive", "where", "isa",
    # Not technically reserved but conflict as identifiers in enum context
    "and", "or", "not",
])

# Julia types a foreign signature may name without the generator declaring them.
# `Int128` / `UInt128` / `ComplexF32` / `ComplexF64` are in Base. Emitting
# `struct Int128 end` for `__int128` shadows Base and every call with a real
# `Int128` misses the method. Both generators consult this one set.
const _FOREIGN_BUILTIN_TYPES = Set{String}([
    "Cvoid", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Clong", "Culong",
    "Cshort", "Cushort", "Cchar", "Cuchar", "Cfloat", "Cdouble", "Bool",
    "UInt8", "Int8", "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64",
    "UInt128", "Int128", "Csize_t", "Clonglong", "Culonglong", "Cptrdiff_t",
    "Cssize_t", "Cwchar_t", "Cstring", "Float32", "Float64",
    "ComplexF32", "ComplexF64", "Any", "Nothing",
])

# Index of the `}` that closes the `{` at `open_at`, or 0 if the braces do not
# balance. Byte-oriented: these spellings are ASCII.
function _brace_close(s::AbstractString, open_at::Int)::Int
    depth = 0
    i = open_at
    n = lastindex(s)
    while i <= n
        c = s[i]
        if c == '{'
            depth += 1
        elseif c == '}'
            depth -= 1
            depth == 0 && return i
        end
        i = nextind(s, i)
    end
    return 0
end

"""
    peel_container_arg(spelling) -> Union{String,Nothing}

The type argument of a `Ptr{T}`, `Ref{T}`, or `NTuple{N, T}` that is the whole
string, matched on braces. `NTuple{4, Ptr{Later}}` yields `Ptr{Later}`. A
`[^}]` scan of the same spelling stops at the inner `}` and invents a type
named `Ptr{Later`.
"""
function peel_container_arg(spelling::AbstractString)::Union{String,Nothing}
    s = String(strip(spelling))
    prefix = if startswith(s, "NTuple{")
        "NTuple{"
    elseif startswith(s, "Ptr{")
        "Ptr{"
    elseif startswith(s, "Ref{")
        "Ref{"
    else
        return nothing
    end
    open_at = ncodeunits(prefix)          # '{' — these prefixes are ASCII
    close_at = _brace_close(s, open_at)
    (close_at == 0 || close_at != lastindex(s)) && return nothing
    payload = s[nextind(s, open_at):prevind(s, close_at)]
    if prefix == "NTuple{"
        m = match(r"^\d+\s*,\s*(.*)$"s, payload)
        return m === nothing ? nothing : String(strip(m.captures[1]))
    end
    return String(strip(payload))
end

"""
    unwrap_foreign_type(spelling) -> String

Peel `Ptr` / `Ref` / `NTuple` until a bare name remains.
`NTuple{4, Ptr{Later}}` → `Later`.
"""
function unwrap_foreign_type(spelling::AbstractString)::String
    s = String(strip(spelling))
    while true
        inner = peel_container_arg(s)
        inner === nothing && return s
        s = inner
    end
end

"""Escape a name if it's a Julia keyword, using var\"...\" syntax."""
function _escape_keyword(name::String)::String
    if name in _JULIA_KEYWORDS
        return "var\"$name\""
    end
    return name
end

const _RESERVED_WORD = Dict{String,Bool}()
const _RESERVED_WORD_LOCK = ReentrantLock()

"""
    _reserved_word(name) -> Bool

Whether Julia's parser refuses `name` as a plain identifier: `baremodule = 1`
does not parse, `where = 1` and `ccall = 1` do. Asked of the running Julia.
The two identifier functions (`make_c_identifier`, `make_cpp_identifier`) keep
a list from before this existed, which lacked `baremodule`: a struct member of
that name was a field that does not parse, and the whole wrap was refused.
"""
function _reserved_word(name::AbstractString)::Bool
    n = String(name)
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", n) || return false
    return lock(_RESERVED_WORD_LOCK) do
        get!(_RESERVED_WORD, n) do
            ex = try
                Meta.parse("$n = 1"; raise = false)
            catch
                return true
            end
            return !(ex isa Expr && ex.head === :(=) && ex.args[1] === Symbol(n))
        end
    end
end

"""
    _own_field_name(base, member_fields) -> String

The name of a field the generator adds to a struct by itself (`_pad_0`,
`_pad_tail`): `base`, with a `_` more for as long as a member of the library's
has that name. C lets a member be called `_pad_tail`; two fields of one name
are a struct Julia refuses.
"""
function _own_field_name(base::AbstractString, member_fields)::String
    n = String(base)
    while n in member_fields
        n *= "_"
    end
    return n
end

"""
    _twin_member_fields(raws, field_name) -> Dict{String,String}

C name => field, for a record with two members the generator's field namer
(`make_c_identifier`, `make_cpp_identifier`) gives one name: `_` and `__`
(oneDNN's nGEN names its padding so), `a_b` and `a__b`, `end` and `end_`. Two
fields of one name are a struct Julia refuses, and with it the module. The
member that spells the shared name itself keeps it; each of the others takes its
own C spelling where Julia parses that, else the shared name with a `_` more
until it is free. Empty for a record with no such pair, whose fields are named
as they always were. `raws` are the members' DWARF names, inherited ones
included. Read through `_member_field_namer`.
"""
function _twin_member_fields(raws, field_name::Function)::Dict{String,String}
    raws = String[String(r) for r in raws]
    clean = String[replace(r, '$' => '_') for r in raws]
    shared = String[String(field_name(c)) for c in clean]
    out = Dict{String,String}()
    allunique(shared) && return out
    alone(i) = count(==(shared[i]), shared) == 1
    taken = Set{String}(shared)
    rest = Int[]
    for i in eachindex(raws)
        if alone(i) || (raws[i] == shared[i] && !haskey(out, raws[i]))
            out[raws[i]] = shared[i]
        elseif occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", clean[i]) && !_reserved_word(clean[i]) && !(clean[i] in taken)
            out[raws[i]] = clean[i]
            push!(taken, clean[i])
        else
            push!(rest, i)
        end
    end
    for i in rest
        out[raws[i]] = _own_field_name(shared[i], taken)
        push!(taken, out[raws[i]])
    end
    return out
end

"""
    _member_field_namer(twins, field_name) -> Function

The field namer of one record: `field_name`, but for the members of
`_twin_member_fields`. It takes a member's DWARF name, `\$` cut or not.
"""
_member_field_namer(twins::AbstractDict, field_name::Function) =
    raw -> String(get(() -> field_name(replace(String(raw), '$' => '_')), twins, String(raw)))

# =============================================================================
# PARAMETER NAMES
# =============================================================================

# A wrapper's function is written with the library's own parameter names, and
# inside that function the name means the argument. So a parameter must not
# take a name its own function body is written with, or one Julia will not
# read back as an argument:
#
#   int f(int ccall);        "ccall" is not a valid function argument name
#   int f(int _, int __);    all-underscore identifiers are write-only
#   int f(int Base);         `Base.unsafe_convert(...)` reads the argument
#   int f(int Ptr);          `Ptr{Cvoid}` in the body's own `ccall`
#   int f(int LIBRARY_PATH); the library every `ccall` names
#
# All are legal C. The first two gave a wrapper that did not load, the rest a
# function that threw when called (abi_fuzz's identifier mode, 2026-11-28).
#
# A name that works is left alone, whatever it looks like: `in`, `where` and
# `isa` are words Julia reads between two values, and they are arguments like
# any other (curl's and libwebp's `in`, pcre2's `where`). No body written for
# a library's function uses one of them that way.

# The wrapper's own names every foreign-call body is written with.
const _BODY_OWN_NAMES = ("LIBRARY_PATH",)

const _ARGUMENT_NAME_VERDICTS = Dict{String,Bool}()
const _ARGUMENT_NAME_LOCK = ReentrantLock()

"""
    _argument_reads_as_itself(name) -> Bool

Whether a wrapper function can take an argument named `name` and still mean
what its body says. Asked of Julia, with no list of words kept here:

  * Julia must parse and lower `function f(name) … name … end` (`ccall`,
    `cglobal`, an all-underscore name and every reserved word fail there);
  * it must not be bound in `Core` or `Base` to anything but a function: a
    body names types (`Ptr`, `Cint`), modules (`Base`, `GC`) and constants
    (`C_NULL`, `nothing`) bare. A function of `Base` is always called as
    `Base.f` by generated text, so `count`, `size` and `read` stay as they are;
  * it must not be `RepliBuild`, or one of the wrapper's own names a body is
    written with (`_BODY_OWN_NAMES`).
"""
function _argument_reads_as_itself(name::AbstractString)::Bool
    n = String(name)
    return lock(_ARGUMENT_NAME_LOCK) do
        get!(() -> _argument_name_verdict(n), _ARGUMENT_NAME_VERDICTS, n)
    end
end

function _argument_name_verdict(n::String)::Bool
    (isempty(n) || !Base.isidentifier(n)) && return false
    ex = Meta.parse("function f($n::Any)\n    return $n\nend"; raise = false)
    (ex isa Expr && ex.head === :function) || return false
    lowered = try
        Meta.lower(Main, ex)
    catch
        return false
    end
    (lowered isa Expr && lowered.head === :error) && return false
    s = Symbol(n)
    (n == "RepliBuild" || n in _BODY_OWN_NAMES) && return false
    for m in (Core, Base)
        (isdefined(m, s) && !Base.isdeprecated(m, s)) || continue
        return getfield(m, s) isa Function
    end
    return true
end

"""
    _argument_name(name, i; taken, avoid) -> String

The name parameter `i` of a wrapper function is written with. `name` is the
library's, already an identifier (`make_c_identifier`, `make_cpp_identifier`).
It is kept wherever it can be: positional arguments are called by position,
but the name is what the function's documentation and its error messages say.

  * An empty or all-underscore name is `arg<i>`.
  * A name that would not read as the argument (`_argument_reads_as_itself`)
    gets a `_`: `ccall_`, `Ptr_`, `Base_`.
  * A name already `taken` by an earlier parameter, or in `avoid`, gets
    `_<i>`, as it always did. `avoid` is what only the caller knows its body
    is written with: the types the function's own call names, a method
    proxy's receiver `obj`, the function a constructor calls.

Every emitter that writes a signature from the library's parameter names asks
this: both generators' function loops, the `[wrap.varargs]` path, and the C++
factory constructors and method proxies.
"""
function _argument_name(name::AbstractString, i::Integer; taken = (), avoid = ())::String
    n = String(name)
    if isempty(n) || all(==('_'), n)
        n = "arg$(i)"
    elseif !_argument_reads_as_itself(n)
        n = _argument_reads_as_itself(n * "_") ? n * "_" : "arg$(i)"
    end
    (n in taken || n in avoid) && (n = "$(n)_$(i)")
    return n
end
