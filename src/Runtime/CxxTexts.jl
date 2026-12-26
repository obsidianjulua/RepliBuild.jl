# CxxTexts.jl — a Julia string where C++ takes or returns text that is no
# `std::string`: `std::wstring`, `std::u8string`, `std::u16string`, `std::u32string`, their
# views, `std::filesystem::path`, a class of the library's that owns its characters; and a
# vector of strings where C++ takes an array of views of characters.
#
# The build compiled the functions that build and read one (`OwnershipUnit.TEXT_PREAMBLE`):
#
#     replibuild_own_textmake_<n>(d, p, len)     one of the len characters at p, built at d
#     replibuild_own_textread_<n>(o, p, len)     where the characters of the one at o are
#     replibuild_own_textmany_<n>(d, in, len)    len views at d, one per pointer and count
#     replibuild_own_textscan_<n>(o, out, len)   the pointer and count of each of len views
#
# so no layout is known here. How the characters are encoded is their size, which the
# build's compiler stated: 1 byte UTF-8, 2 UTF-16, 4 UTF-32.
#
# Generated wrappers name this module. It loads after `CxxArrays`: what is built is an
# object Julia holds (`CxxObjects.Owned`), and goes where any held object goes.

module CxxTexts

import Libdl
import ..CxxObjects
import ..CxxObjects: Kind, Owned, Moved
import ..CxxArrays
import ..StdStrings

"The convention of the functions named here (`OwnershipUnit.TEXT_VERSION`, which is this number)."
const CONVENTION = 1

"The conventions this runtime serves. A wrapper is generated only for metadata of one of them (`Wrapper._text_type_plan`)."
const SERVED = 1:1

"A pointer and a count of characters, as the functions take and give them."
struct In
    p::Ptr{Cvoid}
    n::Csize_t
end

# ── Julia text as characters of a size, and back ─────────────────────────────

"""
    units(size, x) -> Vector or String

The characters of the Julia string `x` in the encoding of characters of `size` bytes, by
Julia's `transcode`: UTF-8 (the string itself), UTF-16 or UTF-32. A string that is not
valid UTF-8 has no such characters and is an `InvalidCharError`, as `transcode` to UTF-32
makes it; a lone surrogate is passed on as it is, as `transcode` does.
"""
function units(size::Int, x::AbstractString)
    s = String(x)::String
    size == 1 && return s
    for c in s
        Base.ismalformed(c) && throw(Base.InvalidCharError{Char}(c))
    end
    return size == 2 ? transcode(UInt16, s) : transcode(UInt32, s)
end

"""
    text(size, p, n) -> String

The `n` characters of `size` bytes at `p`, copied into a `String` (`transcode`). A UTF-32
value past `0x1fffff` is no code point, and an error.
"""
function text(size::Int, p::Ptr, n::Integer)::String
    n == 0 && return ""
    p == C_NULL && error("RepliBuild: C++ text of $(Int(n)) character(s) points at none (its `data()` is null).")
    size == 1 && return unsafe_string(Ptr{UInt8}(p), n)
    return size == 2 ? transcode(String, unsafe_copy(UInt16, p, n)) : transcode(String, unsafe_copy(UInt32, p, n))
end
function unsafe_copy(::Type{C}, p::Ptr, n::Integer) where {C}
    v = Vector{C}(undef, Int(n))
    GC.@preserve v unsafe_copyto!(pointer(v), Ptr{C}(p), Int(n))
    return v
end
_size(u::String) = sizeof(u)
_size(u::Vector) = length(u)

# ── One type of text ─────────────────────────────────────────────────────────

"""
    Text(kind, version, unit, make_symbol, read_symbol, library)

One type of text of a wrapped library, as the build's compiler described it (the
metadata's `ownership`, `texts`): its ownership `kind`, the size of a character, and the
two functions the build compiled for it, found in `library` at first use.
"""
mutable struct Text
    const kind::Kind
    const version::Int
    const unit::Int
    const make_symbol::String
    const read_symbol::String
    const library::String
    maker::Ptr{Cvoid}
    reader::Ptr{Cvoid}
    process::UInt
    Text(kind::Kind, version, unit, make_symbol, read_symbol, library) =
        new(kind, Int(version), Int(unit), String(make_symbol), String(read_symbol), String(library), C_NULL, C_NULL, UInt(0))
end

const _LOCK = ReentrantLock()

function _find(library, sym, what)
    p = Libdl.dlsym(Libdl.dlopen(library), Symbol(sym); throw_error = false)
    p === nothing && error("RepliBuild: `$library` has no `$sym`, a function its wrapper makes or reads $what with. The " *
                           "wrapper and the library are not from the same build: run RepliBuild.build and RepliBuild.wrap again.")
    return Ptr{Cvoid}(p)
end

function resolve!(t::Text)
    t.process == CxxObjects._PROCESS[] && return t
    lock(_LOCK) do
        t.process == CxxObjects._PROCESS[] && return
        CxxObjects.resolve!(t.kind, t.library)
        what = "a C++ `$(t.kind.name)`"
        t.maker = _find(t.library, t.make_symbol, what)
        t.reader = _find(t.library, t.read_symbol, what)
        t.process = CxxObjects._PROCESS[]
    end
    return t
end

"""
    is_text!(t) -> t

Say that an object of `t`'s kind that Julia holds is text, so that `String(x)` reads it.
A wrapper writes one line per type it names.
"""
is_text!(t::Text) = (t.kind.text = t; t)

@noinline _not_built(t::Text, rc, n) =
    error(rc == 1 ? "building a C++ `$(t.kind.name)` from a Julia string of $n character(s) threw a C++ exception; nothing was " *
                    "built and the function was not called." :
                    "a C++ `$(t.kind.name)` was not built from a Julia string (status $rc): what its constructor made does not " *
                    "hold those characters. The function was not called.")

# The object made from `u`, in storage of its own; ended when Julia collects it, or sooner.
function _made(::Type{T}, t::Text, u) where {T}
    resolve!(t)
    o = CxxObjects.slot(T, t.kind, t.library)
    rc = GC.@preserve u o ccall(t.maker, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), pointer_from_objref(o), pointer(u), _size(u))
    rc == 0 || _not_built(t, rc, _size(u))
    return CxxObjects.born!(o)
end

"""
    lasting(T, t, x) -> Owned{T}

The object of `t`'s type holding the text `x`, which lasts until Julia collects it or
`RepliBuild.release!` ends it: what a generated module's makers (`std_wstring`) return.
"""
lasting(::Type{T}, t::Text, x::AbstractString) where {T} = _made(T, t, units(t.unit, x))

# ── A position that takes one ────────────────────────────────────────────────

"""
    TextArg{T}

A C++ text object made from a Julia string for one call: `object`, the object, and
`units`, the characters it was made from (a view is over them). `target` is the `Ref` whose
text the function may write (`text_inout`), else `nothing`. Both live as long as this
does, which the wrapper holds across the call and ends after it (`settle!`).
"""
struct TextArg{T}
    object::Owned{T}
    units::Union{String,Vector{UInt16},Vector{UInt32}}
    target::Union{Nothing,Base.RefValue}
    text::Text
end

"""
    text_arg(T, t, x)

What a wrapper makes of `x` where C++ takes text of `t`'s type by value, by `const&` or by
`&&`: a Julia string becomes a `TextArg`, its characters in the type's encoding
(`units`); anything else is returned as it is, and goes where it always went. `T` is the
Julia type the object is held as.
"""
text_arg(::Type{T}, t::Text, x) where {T} = x
function text_arg(::Type{T}, t::Text, x::AbstractString) where {T}
    u = units(t.unit, x)
    return TextArg{T}(_made(T, t, u), u, nothing, t)
end

"""
    text_inout(T, t, x, fname)

...where C++ takes it by a reference that is not `const`, and may write it: a `Ref` of a
string. After the call `written!` puts what the function left there in the `Ref`. A bare
string is refused, since what the function wrote would be lost.
"""
text_inout(::Type{T}, t::Text, x, fname) where {T} = x
text_inout(::Type{T}, t::Text, x::AbstractString, fname) where {T} = _refuse_bare(t.kind.name, fname)
function text_inout(::Type{T}, t::Text, x::Base.RefValue{<:AbstractString}, fname) where {T}
    u = units(t.unit, x[])
    return TextArg{T}(_made(T, t, u), u, x, t)
end
@noinline _refuse_bare(name, fname) = throw(ArgumentError(
    "$fname may write the C++ `$name` it is given (a reference that is not `const`), and a Julia string cannot be written: what " *
    "the function wrote would be lost. Pass a `Ref`, and read it after the call: `r = Ref(text); f(r); r[]`."))

"What the call is given for `text_arg`'s answer: the object, or the argument as it came."
given(a::TextArg) = a.object
given(x) = x
"...where C++ takes it by value: the call takes the temporary, and nothing copies it."
taken(a::TextArg) = CxxObjects.move(a.object)
taken(x) = x
"...and where it is a view, by value: its bytes, as the wrapper's struct."
view_value(a::TextArg) = a.object[]
view_value(x) = x

"""
    written!(a, result) -> result

The call has returned: put the text it left in the `Ref` it was given. A call that throws
leaves the `Ref` as it was.
"""
written!(x, result) = result
function written!(a::TextArg, result)
    r = a.target
    r === nothing || GC.@preserve a _set!(r, read(a.text, Ptr{Cvoid}(CxxObjects.address(a.object))))
    return result
end
_set!(r::Base.RefValue{S}, s::String) where {S<:AbstractString} = (r[] = convert(S, s); nothing)

"After the call, whether it returned or threw: end the object made for it."
settle!(a::TextArg) = CxxObjects.release!(a.object)
settle!(x) = nothing

"Refuse one `Ref` given at two positions the function writes: C++ would see one object, and a wrapper passes two."
function distinct_refs(xs...)
    for i in 1:length(xs), j in i+1:length(xs)
        (xs[i] isa Base.RefValue && xs[i] === xs[j]) &&
            throw(ArgumentError("one `Ref` was given at two parameters the function writes. C++ would see one string at both and a " *
                                "wrapper passes two copies, so the result would be whichever was written back last. Pass two."))
    end
    return nothing
end

# ── A `std::string` the function writes ──────────────────────────────────────

"""
    StringInOut

A `std::string` built from the text of a `Ref` for one call (`arg`, as a parameter's
temporary is), and the `Ref`, `target`, whose text it becomes when the call has returned.
"""
struct StringInOut
    arg::StdStrings.StringArg
    reader::StdStrings.Reader
    target::Base.RefValue
end

"""
    string_inout(x, bytes, lib, ctor, takes_allocator, dtor, reader, fname)

What a wrapper makes of `x` where C++ takes a `std::string&`, which it may write:

  * a `Ref` of a string: a `std::string` built from its text as a parameter's temporary is
    (`StdStrings.string_arg`), ended after the call (`settle!`); once the call has returned
    the `Ref` holds what the function left (`written!`);
  * a bare Julia string is an `ArgumentError`: it cannot be written, and what the function
    wrote would be lost. The refusal is out of line, so a pointer's path holds nothing new;
  * anything else as it came: a lasting string (`std_string`), a `CppString` and a pointer
    are objects the function writes where they are.
"""
@inline string_inout(x, bytes, lib, ctor, takes_allocator, dtor, reader, fname) = x
@inline string_inout(x::StdStrings.StdString, bytes, lib, ctor, takes_allocator, dtor, reader, fname) = x
@inline string_inout(x::AbstractString, bytes, lib, ctor, takes_allocator, dtor, reader, fname) = _refuse_bare_string(fname)
function string_inout(x::Base.RefValue{<:AbstractString}, bytes::Int, lib, ctor, takes_allocator, dtor, reader, fname)
    x[] isa StdStrings.StdString && return x[]
    a = ctor isa StdStrings.Builder ? StdStrings.string_arg(x[], bytes, lib, ctor, dtor, fname) :
        StdStrings.string_arg(x[], bytes, lib, ctor, takes_allocator, dtor, fname)
    return StringInOut(a, reader, x)
end
@noinline _refuse_bare_string(fname) = throw(ArgumentError(
    "$fname may write the `std::string` it is given (a `std::string&`), and a Julia string cannot be written: what the function " *
    "wrote would be lost. Pass a `Ref`, and read it after the call: `r = Ref(text); f(r); r[]`; or a string that lasts, " *
    "from the module's `std_string(text)`, which reads what C++ writes into it."))

"""
    kept_ref(x, fname, maker) -> x

What a constructor does first with an argument it takes by a reference it may write
(`std::string&`): the object it makes usually keeps the reference and writes later, when a
string built for this call is gone. So a `Ref` of a Julia string is refused there, naming
`maker`, the call that makes a string that lasts. Anything else passes.
"""
@inline kept_ref(x, fname, maker) = x
@inline kept_ref(x::Base.RefValue{<:AbstractString}, fname, maker) = _refuse_kept(fname, maker)
@inline kept_ref(x::Base.RefValue{StdStrings.StdString}, fname, maker) = x
@noinline _refuse_kept(fname, maker) = throw(ArgumentError(
    "$fname is a constructor, and the object may keep the reference to the string it is given and write to it later, when a " *
    "string made for this call has ended. Make one that lasts, `s = $maker(text)`, keep `s` for as long as the object uses it, " *
    "and pass `s`: `String(s)` reads what C++ wrote."))
given(a::StringInOut) = a.arg.ptr
settle!(a::StringInOut) = StdStrings.release!(a.arg)
written!(a::StringInOut, result) = (GC.@preserve a _set!(a.target, StdStrings.read_string(a.arg.ptr, a.reader)); result)

# ── Reading one ──────────────────────────────────────────────────────────────

"""
    read(t, p) -> String

The text of the C++ object at `p`, copied. The object is left as it is.
"""
function read(t::Text, p::Ptr)::String
    p == C_NULL && throw(ArgumentError("a null pointer was given where a C++ `$(t.kind.name)` is read."))
    resolve!(t)
    (d, n) = (Ref{Ptr{Cvoid}}(C_NULL), Ref{Csize_t}(0))
    rc = ccall(t.reader, Cint, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Csize_t}), p, d, n)
    rc == 0 || error("reading a C++ `$(t.kind.name)` $(rc == 1 ? "threw a C++ exception" : "failed (status $rc)").")
    return text(t.unit, d[], n[])
end

"The end of a wrapper call returning text by value: the object in `slot`, where C++ built it, is read and ended, even when the read throws."
function take!(t::Text, o::Owned)::String
    CxxObjects.live!(o)
    try
        return GC.@preserve o read(t, Ptr{Cvoid}(pointer_from_objref(o)))
    finally
        CxxObjects.release!(o)
    end
end

@noinline _refuse_text(o::Owned) =
    throw(ArgumentError("a held C++ `$(CxxObjects._kind(o).name)` is no text this wrapper can read."))

"The text of a held C++ object that is text (`std_wstring(\"…\")`, what a `_held` function returns), copied, as it is now."
function Base.String(o::Owned)
    t = CxxObjects._kind(CxxObjects._alive(o)).text
    t isa Text || _refuse_text(o)
    return GC.@preserve o read(t, Ptr{Cvoid}(CxxObjects.address(o)))
end

# ── Views of characters that are an array's elements ─────────────────────────

"""
    Views(name, version, unit, size, many_symbol, scan_symbol, library)

The views of characters an array, a view of elements or a list of initial values holds,
as the build's compiler described them: `name`, what holds them; the size of a character
and of a view; and the functions that make and read a block of them.
"""
mutable struct Views
    const name::String
    const version::Int
    const unit::Int
    const size::Int
    const many_symbol::String
    const scan_symbol::String
    const library::String
    maker::Ptr{Cvoid}
    reader::Ptr{Cvoid}
    process::UInt
    Views(name, version, unit, size, many_symbol, scan_symbol, library) =
        new(String(name), Int(version), Int(unit), Int(size), String(many_symbol), String(scan_symbol), String(library), C_NULL, C_NULL, UInt(0))
end
function resolve!(v::Views)
    v.process == CxxObjects._PROCESS[] && return v
    lock(_LOCK) do
        v.process == CxxObjects._PROCESS[] && return
        what = "the elements of a C++ `$(v.name)`"
        v.maker = _find(v.library, v.many_symbol, what)
        v.reader = _find(v.library, v.scan_symbol, what)
        v.process = CxxObjects._PROCESS[]
    end
    return v
end

"""
    ViewsArg

Julia strings given where C++ takes views of characters: `elements`, the views (in as
many levels of vectors as were given), over the strings in `keep`. The wrapper holds it
across the call: the views are good for that long and no longer.
"""
struct ViewsArg
    elements::Vector
    keep::Vector{Any}
end

# Whether `x` holds strings, at the level `E` names one or deeper. A vector of `Any` says by
# what is in it.
_strings(x::Union{AbstractVector{<:AbstractString},Tuple{AbstractString,Vararg{AbstractString}}}) = true
_strings(x::Union{AbstractVector,Tuple}) = !CxxArrays.is_object(x) && !isempty(x) &&
    (eltype(x) === Any || eltype(x) <: Union{AbstractVector,Tuple}) &&
    all(e -> e isa AbstractString || (e isa Union{AbstractVector,Tuple} && (isempty(e) || _strings(e))), x) &&
    any(e -> e isa AbstractString || !isempty(e), x)
_strings(x) = false

"""
    views_arg(J, v, x)

What a wrapper makes of `x` where C++ takes an array, a view or a list of views of
characters: Julia strings (a vector or a tuple, or vectors of them) become a `ViewsArg`,
whose `views_given` is the vector of views the position takes, `J`. Nothing is copied but
where the characters' encoding is another. Anything else is returned as it is.
"""
views_arg(::Type{J}, v::Views, x) where {J} = x
views_arg(::Type{J}, v::Views, x::Base.RefValue{<:AbstractVector}) where {J} = _strings(x[]) ? views_arg(J, v, x[]) : x
function views_arg(::Type{J}, v::Views, x::Union{AbstractVector,Tuple}) where {J}
    _strings(x) || return x
    resolve!(v)
    keep = Any[]
    return ViewsArg(_views(J, v, keep, x), keep)
end
function _views(::Type{Vector{E}}, v::Views, keep::Vector{Any}, x)::Vector{E} where {E}
    E <: Vector && return E[_views(E, v, keep, e) for e in x]
    (isbitstype(E) && sizeof(E) == v.size) || _refuse_views(v, E)
    all(e -> e isa AbstractString, x) || throw(ArgumentError("the elements of a C++ `$(v.name)` are text: strings go there."))
    us = Any[units(v.unit, e) for e in x]
    append!(keep, us)
    ins = In[In(pointer(u), _size(u)) for u in us]
    out = Vector{E}(undef, length(ins))
    rc = GC.@preserve us ins out ccall(v.maker, Cint, (Ptr{Cvoid}, Ptr{In}, Csize_t), pointer(out), pointer(ins), length(ins))
    rc == 0 || error("making the views a C++ `$(v.name)` holds over $(length(ins)) Julia string(s) failed (status $rc); the function " *
                     "was not called.")
    return out
end
@noinline _refuse_views(v::Views, @nospecialize(E)) =
    error("RepliBuild: the wrapper holds a view in a C++ `$(v.name)` as a `$E`, and the library says it is $(v.size) byte(s). " *
          "Run RepliBuild.build and RepliBuild.wrap again.")

"What the position is given: the views, or the argument as it came."
views_given(a::ViewsArg) = a.elements
views_given(x) = x

"""
    strings(v, x) -> Vector

The views of characters in `x`, a vector the wrapper read from C++ (or vectors of them), each
read into a `String`. The characters are somebody else's: a wrapper calls this before
anything the call was given ends.
"""
strings(v::Views, x::Vector{<:Vector}) = [strings(v, e) for e in x]
function strings(v::Views, x::Vector{E})::Vector{String} where {E}
    resolve!(v)
    (isbitstype(E) && sizeof(E) == v.size) || _refuse_views(v, E)
    out = Vector{In}(undef, length(x))
    rc = GC.@preserve x out ccall(v.reader, Cint, (Ptr{Cvoid}, Ptr{In}, Csize_t), pointer(x), pointer(out), length(x))
    rc == 0 || error("reading the views a C++ `$(v.name)` holds failed (status $rc).")
    return String[text(v.unit, e.p, e.n) for e in out]
end

end # module CxxTexts
