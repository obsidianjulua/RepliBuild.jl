# CxxMembers.jl — how a data member of a live C++ object is read and written.
#
# `CxxObjects.member` and `setmember!` find where a member is; what is there is one of
# the forms below, which a generated wrapper names per member (`CxxObjects.members`)
# from what the build's compiler said about its type (the metadata's
# `ownership.members`, `Builder/OwnershipMembers.jl`). No member's layout is known here:
# a container's elements, a string's characters and an atomic's value go through
# functions the build compiled into the wrapped library.
#
#     replibuild_own_settext_<n>(o, p, len)   set the string at o
#     replibuild_own_setobj_<n>(to, from)     move-assign one object over another
#     replibuild_own_cellload_<n>(o, out)     the atomic's value
#     replibuild_own_cellstore_<n>(o, in)     ...and another in its place
#
# A write makes the new value first and has C++ assign it, so an error on the way
# leaves the member as it was, and what the member held is ended by C++, once.
#
# It loads after `CxxContainers`, whose shapes and `CxxArrays`' it uses.

module CxxMembers

import Libdl
import ..CxxObjects
import ..CxxObjects: read_member, write_member!, write_field!, record_type, held_type, _refuse_write, _refuse_member
import ..CxxArrays
import ..CxxTuples
import ..CxxContainers
import ..CxxTexts
import ..StdStrings

"The convention of the functions named here (`OwnershipUnit.MEMBER_VERSION`, which is this number)."
const CONVENTION = 1

"The conventions this runtime serves. A wrapper names a member's form only for metadata of one of them (`_member_accesses`)."
const SERVED = 1:1

"""
    Routine(symbol, library)

One function the build compiled into `library`, found at first use and once per process.
"""
mutable struct Routine
    const symbol::String
    const library::String
    pointer::Ptr{Cvoid}
    process::UInt
    Routine(symbol, library) = new(String(symbol), String(library), C_NULL, UInt(0))
end
function address(f::Routine)
    f.process == CxxObjects._PROCESS[] && return f.pointer
    p = Libdl.dlsym(Libdl.dlopen(f.library), Symbol(f.symbol); throw_error = false)
    p === nothing && error("RepliBuild: `$(f.library)` has no `$(f.symbol)`, a function its wrapper reads or writes a member " *
                           "with. The wrapper and the library are not from the same build: run RepliBuild.build and " *
                           "RepliBuild.wrap again.")
    f.pointer = Ptr{Cvoid}(p)
    f.process = CxxObjects._PROCESS[]
    return f.pointer
end

# ── The forms ────────────────────────────────────────────────────────────────

"Plain data of type `F`: its bytes are the value. A record held by value is one a path goes on through."
struct Field{F} end
"""
Plain data whose C++ type the wrapper has no struct for, so that it reads as its bytes, `F`,
and which the build's compiler says is a `J`: a `std::array` (a tuple) or a `std::complex`
(a number). It is written from a `J`, or from the bytes as before.
"""
struct Bytes{J,F} end
"""
A `std::pair` or a `std::tuple` of plain data the wrapper has no struct for, so that it reads
as its bytes, `F`: written from a `Pair` or a tuple (`L`, its `CxxTuples.Layout`), or from the
bytes as before.
"""
struct Packed{L,F} end
"`Field{F}` for a member C++ does not copy as its bytes, or of a type the wrapper cannot name: it reads as its field does, and is not written, for `why`."
struct Object{F}
    why::String
end
"A `std::string`: read by the layout the build recorded, written by its own `assign`."
struct Text
    reader::StdStrings.Reader
    set::Routine
end
"An array of plain data or text (`CxxArrays`), read as `J`."
struct Elements{J}
    shape::CxxArrays.Shape
    set::Routine
end
"Any other container, an optional or a variant (`CxxContainers`), named by `J`."
struct Container{J}
    shape::CxxContainers.Shape
end
"An atomic, or a class with its `load()` and `store(v)`, of an `E`."
struct Cell{E}
    name::String
    load::Routine
    store::Routine
end
"A smart pointer to the C++ class `name`: read as the address it holds, a `Ptr{P}` or `nothing`."
struct Pointer{P}
    name::String
    get::Routine
end
"""
A view of characters (`std::string_view`, a library's own): read as a `String` by the
build's function for its type, and not written. `F` is the wrapper's struct of the C++
type `name`, for a path to go on through, or `Cvoid` where it has none.
"""
struct Characters{F}
    name::String
    get::Routine
end
"""
Text beside `std::string` (a wide string, a path): read as a `String`, written from one, by
the functions the build compiled for its type. `F` is the wrapper's struct of it, for a path
to go on through, or `Cvoid`.
"""
struct Chars{F}
    text::CxxTexts.Text
    set::Routine
end
"A member no one may write: read as `access` reads it."
struct ReadOnly{A}
    access::A
    why::String
end

record_type(::Field{F}) where {F} = F <: Union{Tuple,Number,Ptr,Base.Enum} ? nothing : F
record_type(::Object{F}) where {F} = F <: Tuple ? nothing : F
record_type(::Characters{F}) where {F} = F === Cvoid ? nothing : F
record_type(::Chars{F}) where {F} = F === Cvoid ? nothing : F
held_type(::Chars{F}) where {F} = F
record_type(a::ReadOnly) = record_type(a.access)
held_type(::Field{F}) where {F} = F
record_type(::Bytes) = nothing
held_type(::Bytes{J,F}) where {J,F} = F
record_type(::Packed) = nothing
held_type(::Packed{L,F}) where {L,F} = F
held_type(::Object{F}) where {F} = F
held_type(::Characters{F}) where {F} = F
held_type(::Cell{E}) where {E} = Cvoid
held_type(a::ReadOnly) = held_type(a.access)
CxxObjects.check_writable(a::ReadOnly, T, name::Symbol) = _refuse_write(T, name, a.why)

# ── Reading ──────────────────────────────────────────────────────────────────

# A named union or a record with bitfields is a `mutable struct` of its bytes in a
# wrapper, and is made from them; every other field type is its bytes.
_bytes_type(::Type{F}) where {F} = (!isbitstype(F) && isstructtype(F) && fieldcount(F) == 1 && isbitstype(fieldtype(F, 1))) ?
                                   fieldtype(F, 1) : nothing
function _load(::Type{F}, p::Ptr{Cvoid}) where {F}
    isbitstype(F) && return unsafe_load(Ptr{F}(p))
    B = _bytes_type(F)
    B === nothing && throw(ArgumentError("a member held as a `$F` is not plain bits, and is not read here."))
    return F(unsafe_load(Ptr{B}(p)))
end
read_member(::Field{F}, p::Ptr{Cvoid}) where {F} = _load(F, p)
read_member(::Bytes{J,F}, p::Ptr{Cvoid}) where {J,F} = _load(F, p)
read_member(::Packed{L,F}, p::Ptr{Cvoid}) where {L,F} = _load(F, p)
read_member(::Object{F}, p::Ptr{Cvoid}) where {F} = _load(F, p)
read_member(a::Text, p::Ptr{Cvoid}) = StdStrings.read_string(p, a.reader)
read_member(a::Elements{J}, p::Ptr{Cvoid}) where {J} = CxxArrays.read(J, a.shape, p)
read_member(a::Container{J}, p::Ptr{Cvoid}) where {J} = CxxContainers.read(J, a.shape, p)
function read_member(a::Cell{E}, p::Ptr{Cvoid}) where {E}
    out = Ref{E}()
    rc = GC.@preserve out ccall(address(a.load), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), p, Base.unsafe_convert(Ptr{Cvoid}, out))
    rc == 0 || error("loading a C++ `$(a.name)` threw a C++ exception.")
    return out[]
end
function read_member(a::Pointer{P}, p::Ptr{Cvoid}) where {P}
    q = ccall(address(a.get), Ptr{Cvoid}, (Ptr{Cvoid},), p)
    return q == C_NULL ? nothing : Ptr{P}(q)
end
read_member(a::Characters, p::Ptr{Cvoid}) = StdStrings.read_view(p, address(a.get), a.name)
read_member(a::Chars, p::Ptr{Cvoid}) = CxxTexts.read(a.text, p)
read_member(a::ReadOnly, p::Ptr{Cvoid}) = read_member(a.access, p)

const _Held = Union{CxxObjects.Owned,CxxObjects.Moved}

# ── Writing ──────────────────────────────────────────────────────────────────

@noinline _refuse_value(@nospecialize(T), name::Symbol, @nospecialize(x), what) =
    throw(ArgumentError("a `$(typeof(x))` was given for `$name` of a C++ `$T`, which takes $what. The member is as it was."))
@noinline _assign_failed(what, rc) =
    rc == 2 ? throw(ArgumentError("a C++ `$what` cannot be assigned (C++ gives it no move assignment). The member is as it was.")) :
              error("assigning a C++ `$what` threw a C++ exception.")

write_member!(a::ReadOnly, ::Ptr{Cvoid}, x, T, name::Symbol) = _refuse_write(T, name, a.why)
write_member!(a::Object, ::Ptr{Cvoid}, x, T, name::Symbol) = _refuse_write(T, name, a.why)
write_member!(a::Characters, ::Ptr{Cvoid}, x, T, name::Symbol) =
    _refuse_write(T, name, "it is a view of characters (a C++ `$(a.name)`), which holds no text of its own: it would go on pointing at " *
                           "the Julia string's characters, which Julia may free once this call is over. Call a function of the " *
                           "library that sets it")
write_member!(a::Pointer, ::Ptr{Cvoid}, x, T, name::Symbol) =
    _refuse_write(T, name, "it is a smart pointer to a C++ `$(a.name)`, and which side then owns the object is not something an " *
                           "assignment from Julia can say. Call a function of the library that sets it")
function write_member!(a::Text, p::Ptr{Cvoid}, x, T, name::Symbol)
    x isa AbstractString || _refuse_value(T, name, x, "a string")
    s = x isa String ? x : String(x)::String
    rc = GC.@preserve s ccall(address(a.set), Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t), p, pointer(s), sizeof(s))
    rc == 0 || error("assigning a string of $(sizeof(s)) byte(s) to `$name` of a C++ `$T` threw a C++ exception; the member is as it was.")
    return
end
function write_member!(a::Chars, p::Ptr{Cvoid}, x, T, name::Symbol)
    k = a.text.kind
    B = NTuple{k.size,UInt8}
    b = x isa _Held ? CxxObjects.byvalue(_holds(x), k, a.text.library, x) :
        x isa AbstractString ? (o = CxxTexts.lasting(B, a.text, x); CxxObjects.Passed{B}(CxxObjects.address(o), o, o, nothing)) :
        _refuse_value(T, name, x, "a string")
    return _assign!(address(a.set), p, b, k)
end
function write_member!(a::Elements{J}, p::Ptr{Cvoid}, x, T, name::Symbol) where {J}
    k = a.shape.kind
    set = address(a.set)
    b = x isa _Held ? CxxObjects.byvalue(NTuple{k.size,UInt8}, k, a.shape.library, x) :
        CxxArrays._elements(x) ? CxxArrays._built(J, NTuple{k.size,UInt8}, a.shape, x) : _refuse_value(T, name, x, "a vector (`$J`)")
    return _assign!(set, p, b, k)
end
function write_member!(a::Container{J}, p::Ptr{Cvoid}, x, T, name::Symbol) where {J}
    # A held object of the very type, as a by-value parameter takes one.
    (x isa _Held && CxxContainers._same_kind(a.shape, x)) || return CxxContainers.assign!(J, a.shape, p, x)
    k = a.shape.kind
    CxxContainers._ready(J, a.shape)
    return _assign!(a.shape.assigner, p, CxxObjects.byvalue(_holds(x), k, a.shape.library, x), k)
end
_holds(::Union{CxxObjects.Owned{B},CxxObjects.Moved{B}}) where {B} = B
# Move-assign what `b` was made as over the object at `p`; `b` is ended either way.
function _assign!(set::Ptr{Cvoid}, p::Ptr{Cvoid}, b::CxxObjects.Passed, k::CxxObjects.Kind)
    try
        rc = GC.@preserve b ccall(set, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), p, b.ptr)
        rc == 0 || _assign_failed(k.name, rc)
    finally
        CxxObjects.settle!(b)
    end
    return
end
function write_member!(a::Cell{E}, p::Ptr{Cvoid}, x, T, name::Symbol) where {E}
    v = Ref{E}(_value(E, x, T, name))
    rc = GC.@preserve v ccall(address(a.store), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), p, Base.unsafe_convert(Ptr{Cvoid}, v))
    rc == 0 || error("storing to a C++ `$(a.name)` threw a C++ exception.")
    return
end
write_member!(::Field{F}, p::Ptr{Cvoid}, x, T, name::Symbol) where {F} = _store!(F, p, x, T, name)
write_member!(::Bytes{J,F}, p::Ptr{Cvoid}, x, T, name::Symbol) where {J,F} =
    x isa F ? _store!(F, p, x, T, name) : _store!(J, p, x, T, name)

function write_member!(::Packed{L,F}, p::Ptr{Cvoid}, x, T, name::Symbol) where {L,F}
    x isa F && return _store!(F, p, x, T, name)
    CxxTuples._is_value(L, x) || _refuse_value(T, name, x, "a `$(CxxTuples._shown(L))`")
    return CxxTuples.write!(L, p, x)
end

function _store!(::Type{F}, p::Ptr{Cvoid}, x, T, name::Symbol) where {F}
    if isbitstype(F)
        unsafe_store!(Ptr{F}(p), _value(F, x, T, name))
    else
        B = _bytes_type(F)
        (B !== nothing && x isa F) || _refuse_value(T, name, x, "a `$F`")
        unsafe_store!(Ptr{B}(p), getfield(x, 1))
    end
    return
end

# `x` as plain data of type `F`: a number, an enumerator or its integer, a pointer, a
# tuple or a vector of as many elements for an array, a struct of the type or an object
# held as one. A number that does not fit is `convert`'s own error.
function _value(::Type{F}, x, T, name::Symbol) where {F}
    x isa F && return x
    x isa CxxObjects.Owned{F} && return x[]
    F <: Ptr && return x isa Ptr ? F(x) : _refuse_value(T, name, x, "a pointer (`$F`; `C_NULL` for none)")
    # The wrapper's struct of a `std::array` or a `std::complex`: from the tuple or the number it is.
    J = CxxArrays.twin(F)
    J === F || return reinterpret(F, _value(J, x, T, name))
    # ...and of a `std::pair` or a `std::tuple`: element by element.
    L = CxxTuples.layout(F)
    if L !== nothing
        CxxTuples._is_value(L, x) || _refuse_value(T, name, x, "a `$(CxxTuples._shown(L))`")
        return CxxTuples.value(F, L, x)
    end
    if F <: Tuple
        (x isa Union{Tuple,AbstractVector} && length(x) == fieldcount(F)) || _refuse_value(T, name, x, "$(fieldcount(F)) values (`$F`)")
        y = Tuple(x)
        return ntuple(i -> _value(fieldtype(F, i), y[i], T, name), Val(fieldcount(F)))::F
    end
    takes = F <: Base.Enum ? x isa Integer : F <: Real ? x isa Union{Real,Base.Enum,AbstractChar} : F <: Number && x isa Number
    takes || _refuse_value(T, name, x, "a `$F`")
    return CxxArrays._element(F, x)
end

# A field the wrapper said nothing of: plain data, in a wrapper whose build looked. One
# held as bytes may be anything (a wrapper made before said nothing of any member).
function write_field!(p::Ptr{F}, x, ::Type{T}, name::Symbol) where {F,T}
    _opaque(F) && _refuse_write(T, name, "the wrapper holds it as a `$F` and does not say what its bytes are")
    return _store!(F, Ptr{Cvoid}(p), x, T, name)
end
_opaque(::Type{F}) where {F} = F <: NTuple{N,UInt8} where {N} ||
    (isstructtype(F) && !(F <: Tuple) && (!isempty(CxxObjects.text_members(F)) || !isempty(CxxObjects.members(F))))

end # module CxxMembers
