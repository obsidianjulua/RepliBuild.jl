# CxxObjects.jl — a C++ object Julia holds where C++ built it.
#
# A C++ function that returns a `std::vector`, a `std::map`, a
# `std::unique_ptr` or a class with a destructor builds the object in storage
# its caller supplies. C++ never moves such an object by copying its bytes: it
# may point into itself (a `std::list`'s first node points at the list), and
# something has to run its destructor exactly once. A generated wrapper used to
# copy the bytes into a Julia value and drop the storage: the copy was invalid
# wherever the object pointed into itself, and nothing ever ended it.
#
# `Owned{T}` is that storage, kept: a Julia object whose first field is the
# C++ object, so the object's address is the Julia object's and never changes
# (Julia's collector does not move objects). When Julia collects it, a
# finalizer runs the destructor the compiler compiled for the type
# (`replibuild_own_end_<n>`, `Builder/OwnershipUnit.jl`). The same rule as the
# Rust front end's owned values: one holder, ended once.
#
# Passing one on:
#   * where C++ takes a pointer or a reference, the object's address passes;
#   * where C++ takes it BY VALUE, C++ gets a copy made by the type's own copy
#     constructor and the caller keeps its object (John, 2026-11-27: "by
#     value"). A type that cannot be copied (`std::unique_ptr`) is moved: the
#     call takes it, and the Julia object is spent. `move(x)` asks for that
#     on purpose, for a caller who is finished with a large object.
#
# Generated wrappers name this module. It loads after `JITManager`, whose
# pointer conversion (`pointer_arg`) it extends for an owned object.

module CxxObjects

import Libdl
import ..BlockingCalls
import ..CxxClasses
import ..JITManager
import ..StdStrings

export Owned, Kind, Moved, move, release!, isalive, member, setmember!, pointee

# An object's states. UNBORN is storage C++ has not built into yet.
const UNBORN = 0x00
const LIVE   = 0x01
const ENDED  = 0x02   # its destructor ran: released, or collected
const SPENT  = 0x03   # moved into a C++ call, which took it; ended there

# A value no two processes share: a `Kind`'s function addresses are this
# process's, and a wrapper precompiled into a package carries its `Kind`s
# from the process that compiled it.
const _PROCESS = Ref{UInt}(0)
const _LOCK = ReentrantLock()

function __init__()
    # Not `rand`: loading a package must not move the caller's random stream.
    _PROCESS[] = (UInt(Libc.getpid()) << 32) ⊻ UInt(time_ns()) | UInt(1)
    return nothing
end

"""
One C++ type an object of a kind is made from, as C++ converts it by itself
(`converts_from!`): its name, the function the build compiled for the pair, and
whether a copy of the source is enough (`copies`) or the source goes (`moves`).
"""
mutable struct Conversion
    const from::String
    const symbol::String
    const copies::Bool
    const moves::Bool
    maker::Ptr{Cvoid}
end

"The convention of the functions `converts_from!` names (`OwnershipUnit.CONV_VERSION`)."
const CONVERSION_VERSION = 1

"""
    Kind(name, size, align, ends, copies, moves, end_symbol, copy_symbol, move_symbol)

What the compiler said about one C++ type a library returns or takes by value
(the metadata's `ownership`), and the three functions the build compiled for
it. A wrapper holds one per type. `name` is the C++ type, for messages;
`ends` whether its destructor has anything to do; `copies` and `moves` whether
C++ can copy- and move-construct one.

The functions' addresses are found in the wrapped library at first use
(`resolve!`), never when the wrapper is written or precompiled; `library` is
the file they were found in, for messages.
"""
mutable struct Kind
    const name::String
    const size::Int
    const align::Int
    const ends::Bool
    const copies::Bool
    const moves::Bool
    const end_symbol::String
    const copy_symbol::String
    const move_symbol::String
    ender::Ptr{Cvoid}
    copier::Ptr{Cvoid}
    mover::Ptr{Cvoid}
    process::UInt
    library::String
    # For a `std::function` type, how one is called (`CxxFunctions.Signature`,
    # which sets it); `nothing` for every other type.
    call::Any
    # For a smart pointer, what it points at (`points_at!`, which sets them):
    # the wrapper's struct for the class (`Cvoid` where it has none; `nothing`
    # for every type that is no smart pointer), its C++ name, the structs of
    # the bases it begins with, and the function that reads the stored pointer.
    pointee::Any
    pointee_name::String
    pointee_bases::Tuple
    pointee_symbol::String
    getter::Ptr{Cvoid}
    # For a smart pointer an object Julia implements can be given to, what
    # makes one of such an object (`CxxOverrides.held_by!`); else `nothing`.
    takes::Any
    # For a container, what it holds (`CxxElements.Contents`, which `CxxElements.holds!`
    # sets); `nothing` for every other type.
    contents::Any
    # For text that is no `std::string`, how it is read (`CxxTexts.Text`, which
    # `CxxTexts.is_text!` sets); `nothing` for every other type.
    text::Any
    # Whether its destructor waits (`waits!`, which sets it).
    waits::Bool
    # For a smart pointer, the ones C++ makes one from (`converts_from!`).
    conversions::Vector{Conversion}
    Kind(name, size, align, ends, copies, moves, end_symbol, copy_symbol, move_symbol) =
        new(String(name), Int(size), Int(align), Bool(ends), Bool(copies), Bool(moves),
            String(end_symbol), String(copy_symbol), String(move_symbol), C_NULL, C_NULL, C_NULL, UInt(0), "",
            nothing, nothing, "", (), "", C_NULL, nothing, nothing, nothing, false, Conversion[])
end

"""
    resolve!(kind, library) -> kind

Find `kind`'s three functions in `library`, once per process. A library built
before the wrapper asked for them (or a wrapper pointed at another library)
is an error that says to build again: a wrapper never ends an object with a
function it could not find.
"""
function resolve!(kind::Kind, library::AbstractString)
    kind.process == _PROCESS[] && return kind
    lock(_LOCK) do
        kind.process == _PROCESS[] && return
        handle = Libdl.dlopen(library)
        find(sym) = begin
            p = Libdl.dlsym(handle, Symbol(sym); throw_error = false)
            p === nothing && error("RepliBuild: `$library` has no `$sym`, the function its wrapper ends, copies or " *
                                   "moves a C++ `$(kind.name)` with. The wrapper and the library are not from the " *
                                   "same build: run RepliBuild.build and RepliBuild.wrap again.")
            Ptr{Cvoid}(p)
        end
        kind.ender = find(kind.end_symbol)
        kind.copier = find(kind.copy_symbol)
        kind.mover = find(kind.move_symbol)
        kind.getter = isempty(kind.pointee_symbol) ? C_NULL : find(kind.pointee_symbol)
        foreach(c -> c.maker = find(c.symbol), kind.conversions)
        kind.library = String(library)
        kind.process = _PROCESS[]
    end
    return kind
end

"""
    Owned{T}

A C++ object Julia holds where C++ built it. `T` is the Julia type its bytes
have (`NTuple{24, UInt8}` for a `std::vector`, the wrapper's struct for a
class with fields). The C++ object is the Julia object's first field, so its
address is fixed for as long as Julia holds it.

  * `x[]` is a copy of the bytes as a `T`, and `x.field` reads a member of a
    `T` that has fields ([`member`](@ref)). Both read the object where it is, and
    [`setmember!`](@ref) writes a member there.
  * It passes wherever C++ takes a pointer or a reference to the type, and
    where C++ takes the type by value (a copy, or a move for a type that
    cannot be copied; see [`move`](@ref)).
  * Its destructor runs when Julia collects it, or at once with
    [`release!`](@ref). Julia's collector does not see the memory a C++ object
    owns: release a large one when you are finished with it.
"""
mutable struct Owned{T}
    bytes::T
    kind::Kind
    state::UInt8
    function Owned{T}(kind::Kind) where {T}
        o = new{T}()
        setfield!(o, :kind, kind)
        setfield!(o, :state, UNBORN)
        return o
    end
end

_kind(o::Owned) = getfield(o, :kind)
_state(o::Owned) = getfield(o, :state)

"""
    slot(T, kind, library) -> Owned{T}

Storage for an object of `kind` that C++ is about to build: uninitialized, and
not yet an object. The wrapper hands its address to the call
(`JITManager.slot_address`) and calls [`born!`](@ref) once the call has
returned; a call that throws leaves storage nothing has to end.
"""
function slot(::Type{T}, kind::Kind, library::AbstractString) where {T}
    isbitstype(T) || error("RepliBuild: cannot hold a C++ `$(kind.name)` as `$T`: it has no fixed C layout.")
    sizeof(T) == kind.size ||
        error("RepliBuild: the wrapper holds a C++ `$(kind.name)` in $(sizeof(T)) bytes and the library says it is " *
              "$(kind.size). The wrapper and the library are not from the same build: run RepliBuild.build and " *
              "RepliBuild.wrap again.")
    resolve!(kind, library)
    return Owned{T}(kind)
end

"""
    born!(x) -> x

C++ has built the object in `x`'s storage: from here on `x` is that object,
and its destructor runs when Julia collects it.
"""
function born!(o::Owned)
    setfield!(o, :state, LIVE)
    _kind(o).ends && finalizer(_end, o)
    return o
end

"""
    live!(x) -> x

`born!` for storage that never leaves the wrapper that made it: C++ has built
the object, and the wrapper ends it itself when the call is over (`settle!`,
`release!`). No finalizer is registered, so nothing ends it if the wrapper
does not.
"""
live!(o::Owned) = (setfield!(o, :state, LIVE); o)

# The finalizer, and `release!`. It must not throw and must not switch tasks:
# a state check and one C call.
function _end(o::Owned)
    _state(o) == LIVE || return nothing
    setfield!(o, :state, ENDED)
    p = _kind(o).ender
    (_kind(o).ends && p != C_NULL) || return nothing
    if _kind(o).waits
        # `o` is an argument here, so it stays where it is while the collector runs.
        GC.@preserve o BlockingCalls.@gc_safe ccall(p, Cvoid, (Ptr{Cvoid},), pointer_from_objref(o))
    else
        ccall(p, Cvoid, (Ptr{Cvoid},), pointer_from_objref(o))
    end
    return nothing
end

"""
    waits!(kind) -> kind

The destructor of `kind` waits for something (the recipe names it in `[wrap]
blocking`): an object Julia holds is ended by a call during which the collector
may run (`BlockingCalls`). A wrapper writes a line per such kind.
"""
waits!(k::Kind) = (k.waits = true; k)

"""
    release!(x) -> nothing

Run `x`'s destructor now instead of when Julia collects it. Using `x`
afterwards is an error; releasing it twice is not.
"""
release!(o::Owned) = _end(o)

"Whether `x` is still an object: not released, and not moved into a call."
isalive(o::Owned) = _state(o) == LIVE

@noinline function _refuse_dead(o::Owned)
    s = _state(o)
    how = s == SPENT ? "was moved into a C++ call, which took it, and is no longer an object. " *
                       "To keep an object you pass by value, pass it without `move`, or pass `copy(x)`." :
          s == ENDED ? "was released, and is no longer an object." :
                       "was never built: the call that would have made it did not return."
    throw(ArgumentError("this C++ `$(_kind(o).name)` $how"))
end
@inline _alive(o::Owned) = (_state(o) == LIVE || _refuse_dead(o); o)

"The address of the C++ object `x` holds. Valid while `x` is reachable; keep it so with `GC.@preserve`."
address(o::Owned) = (_alive(o); pointer_from_objref(o))

Base.getindex(o::Owned) = getfield(_alive(o), :bytes)
function Base.getproperty(o::Owned{T}, name::Symbol) where {T}
    d = _described(T, name)
    if d !== nothing
        _alive(o)
        return GC.@preserve o read_member(d[2], Ptr{Cvoid}(pointer_from_objref(o)) + d[1])
    end
    if !hasfield(T, name)
        # A name the struct answers beside its fields: an anonymous union's member.
        name in _answered(o) &&
            return getproperty(getfield(_alive(o), :bytes), name)
        error("a C++ `$(_kind(o).name)` held as `$T` has no field `$name`")
    end
    r = _text_reader(T, name)
    r === nothing && return getfield(getfield(_alive(o), :bytes), name)
    # A `std::string` member: read from the object where it is.
    _alive(o)
    return GC.@preserve o StdStrings.read_string(pointer_from_objref(o) + fieldoffset(T, Base.fieldindex(T, name)), r)
end
Base.propertynames(o::Owned{T}) where {T} =
    _laid_out(T) ? (union(_answered(o), keys(members(T)))...,) : fieldnames(T)
# The names a struct of fields answers. Of one held as bytes only `members` says
# what may be read here (`CxxMembers`).
_answered(o::Owned{T}) where {T} =
    _laid_out(T) && fieldnames(T) !== (:_data,) ? propertynames(getfield(o, :bytes)) : fieldnames(T)

# ── A member of an object ────────────────────────────────────────────────────
#
# A member is read and written where the object is, and never through a copy of
# its struct. What the wrapper knows of one beyond its field is `members`: how a
# container, a string, a smart pointer or an atomic is read and written by the
# functions the build compiled, which members C++ does not let anyone write, and
# where a member of a class the wrapper holds as bytes is (`CxxMembers` has the
# forms; its `read_member` and `write_member!` do both).

"""
    members(T) -> NamedTuple

What a wrapper knows of the members of its struct (or factory class) `T` beyond their
fields: `(offset, access)` per member, by name. A wrapper defines a method per type
that has one a field does not say everything about; a member with no entry is the
field's plain data. Any other type has none.
"""
members(::Type) = NamedTuple()

"`read_member(access, p)`: the Julia value of the member at `p`, a copy (`CxxMembers`)."
function read_member end
"`write_member!(access, p, x, T, name)`: write the Julia value `x` over the member at `p`, `name` of a `T` (`CxxMembers`)."
function write_member! end
"The record a member is held as, for a path to go on through, or `nothing` (`CxxMembers`)."
record_type(access) = nothing
"Refuse a write to a member of the record at a member no one may write (`CxxMembers.ReadOnly`)."
check_writable(access, T, name::Symbol) = nothing

# The member's `(offset, access)`, or `nothing`.
@inline function _described(::Type{T}, name::Symbol) where {T}
    ms = members(T)
    return haskey(ms, name) ? ms[name] : nothing
end

# A `std::string` that is a member:
#
# A record's `std::string` member is a field of bytes in the wrapper's struct,
# and those bytes mean something only where the C++ object is: libstdc++'s
# string holds a pointer to its own characters, into itself for a short one,
# and a copy of the bytes is stale as soon as the string changes. So a member
# is read from the object IN PLACE, and never from a copied struct value: from
# an object Julia holds (`o.name`), or through a pointer to one the library
# owns (`member(p, :name)`).

"""
    text_members(T) -> Tuple

The `std::string` members of the wrapper struct `T` that can be read: one
`(field, reader)` per member, the field's name in `T` and the
`StdStrings.Reader` for the string's layout as the build recorded it. A
wrapper defines a method per struct that has one; any other type has none.
Where `members(T)` has the member too, that is what is asked (it also says how
one is written).
"""
text_members(::Type) = ()

function _text_reader(::Type{T}, name::Symbol) where {T}
    for (field, reader) in text_members(T)
        field === name && return reader::StdStrings.Reader
    end
    return nothing
end

@noinline _refuse_member(@nospecialize(T), name::Symbol, why::AbstractString) =
    throw(ArgumentError("`$name` of a C++ `$T` cannot be read here: $why"))

"""
    member(x, path::Symbol...) -> value

Read a member of the C++ object `x` from where the object is: `x` is an object
Julia holds (one a call returned, a `Managed` object, a factory class's object), or a
pointer the library returned (`Ptr{T}`). `member(x, :a, :b)` is C++'s `x.a.b`,
through records held by value.

The value is a copy, as the member is now, and no later change reaches it:

  * a container is a `Vector`, a `Set`, a `Dict`, a value or `nothing`, as a function
    returning one gives it; a `std::string` a `String`;
  * an atomic is its value, loaded;
  * a smart pointer is the address of what it points at, typed where the wrapper has
    the class (`Ptr{X}`), and `nothing` when it is empty. It is still the member's:
    the address is good while the object holds it;
  * any other member is its field's value.

A struct VALUE copied out of C++ (`unsafe_load(p)`, a field of one) has the member's
bytes and nothing to read them with: a `std::string` or a container points at what it
owns, and the copy does not follow when the member changes or is ended. Read the
member from the object. [`setmember!`](@ref) writes one.
"""
function member(o::Owned{T}, path::Symbol...) where {T}
    _alive(o)
    return GC.@preserve o _member(T, Ptr{Cvoid}(pointer_from_objref(o)), path...)
end
function member(p::Ptr{T}, path::Symbol...) where {T}
    p == C_NULL && throw(ArgumentError("a null `Ptr{$T}` has no members to read."))
    return _member(T, Ptr{Cvoid}(p), path...)
end
member(r::Base.RefValue{<:Owned}, path::Symbol...) = member(r[], path...)
function member(x, path::Symbol...)
    (T, p) = _object_of(x)
    return GC.@preserve x _member(T, p, path...)
end

"""
    setmember!(x, path::Symbol..., value) -> x

Write a member of the C++ object `x` from the Julia value `value`, where the object is:
`setmember!(x, :a, :b, v)` is C++'s `x.a.b = v`. `x` and the path are what
[`member`](@ref) takes, and the value what a function taking the member's type takes: a
vector, a set, a dictionary, a value or `nothing` for a container, a string for a
`std::string`, a number for an atomic, a value of the field's type for plain data.

The new value is made first and then assigned by C++, which ends what the member held,
so a value that does not fit is an error that leaves the member as it was. Refused, as
an `ArgumentError`: a `const` member, a reference, a smart pointer, and an object of a
class C++ does not copy as bytes (write its members, by a longer path).

The object is the library's: whether it may be changed now, and whether another thread
reads it, is for the caller to know.
"""
function setmember!(o::Owned{T}, args...) where {T}
    _alive(o)
    (path, v) = _path_and_value(args)
    GC.@preserve o _set_member!(T, Ptr{Cvoid}(pointer_from_objref(o)), v, path...)
    return o
end
function setmember!(p::Ptr{T}, args...) where {T}
    p == C_NULL && throw(ArgumentError("a null `Ptr{$T}` has no members to write."))
    (path, v) = _path_and_value(args)
    _set_member!(T, Ptr{Cvoid}(p), v, path...)
    return p
end
setmember!(r::Base.RefValue{<:Owned}, args...) = (setmember!(r[], args...); r)
function setmember!(x, args...)
    (path, v) = _path_and_value(args)
    (T, p) = _object_of(x)
    GC.@preserve x _set_member!(T, p, v, path...)
    return x
end

function _path_and_value(args::Tuple)
    (length(args) >= 2 && all(a -> a isa Symbol, Base.front(args))) ||
        throw(ArgumentError("name the member to write and give its value: `setmember!(x, :name, value)`."))
    return (Base.front(args)::Tuple{Vararg{Symbol}}, last(args))
end

"""
    member_classes(T) -> NamedTuple

The class of each member of a wrapper's `T` whose field does not say it: the
wrapper's struct for a member held as bytes, or [`Refers`](@ref) for a C++
reference. A wrapper defines a method per type that has one.
"""
member_classes(::Type) = NamedTuple()

"A member that is a C++ reference to a `P` (`Cvoid` where the wrapper has no type for it): what it holds is the address."
struct Refers{P} end

"The type a member's form says its field has, or `Cvoid` (`CxxMembers`)."
held_type(access) = Cvoid

"""
    memberptr(x, path::Symbol...) -> Ptr

The address of a member of the C++ object `x`: C++'s `&x.a.b` for
`memberptr(x, :a, :b)`. `x` and the path are what [`member`](@ref) takes. The pointer
is typed as the wrapper's struct for the member's class (`Ptr{Part}`) or as the plain
data it is (`Ptr{Cint}`; an array's is its first element's), and is a `Ptr{Cvoid}`
where the wrapper has no type for it, as for a `std::string`. A C++ reference gives
the address of what it refers to.

It is how an object held by value inside another is passed on: it goes where C++
takes a pointer or a reference to the member's class, and as the object of its methods.

    RepliBuild.memberptr(mesh, :extras)        # Ptr{Value}, the mesh's own

The address is good while the object that holds the member lives where it is. Nothing
about the pointer keeps it: hold `x` (`GC.@preserve x`) for as long as you use it.
A bitfield has no address, and a struct value copied out of C++ holds no object.
"""
function memberptr(o::Owned{T}, path::Symbol...) where {T}
    _alive(o)
    return GC.@preserve o _member_address(T, Ptr{Cvoid}(pointer_from_objref(o)), path...)
end
function memberptr(p::Ptr{T}, path::Symbol...) where {T}
    p == C_NULL && throw(ArgumentError("a null `Ptr{$T}` has no members to point at."))
    return _member_address(T, Ptr{Cvoid}(p), path...)
end
memberptr(r::Base.RefValue{<:Owned}, path::Symbol...) = memberptr(r[], path...)
function memberptr(x, path::Symbol...)
    (T, p) = _object_of(x)
    return GC.@preserve x _member_address(T, p, path...)
end

_member_address(::Type{T}, ::Ptr{Cvoid}) where {T} =
    throw(ArgumentError("name the member to point at: `memberptr(x, :name)`."))
function _member_address(::Type{T}, p::Ptr{Cvoid}, name::Symbol, rest::Symbol...) where {T}
    d = _described(T, name)
    (F, q) = d === nothing ? _field_at(T, p, name) : (held_type(d[2]), p + d[1])
    classes = member_classes(T)
    C = haskey(classes, name) ? classes[name] : nothing
    if isempty(rest)
        C === nothing && return Ptr{_pointed(F)}(q)
        C <: Refers && return _referred(C, q)
        return Ptr{C}(q)
    end
    H = C === nothing ? F : C
    (H <: Refers || H === Cvoid || !isstructtype(H) || H <: Tuple) &&
        _refuse_member(T, name, "a path goes on only through a record held by value, and it is none")
    return _member_address(H, q, rest...)
end
_referred(::Type{Refers{P}}, q::Ptr{Cvoid}) where {P} = Ptr{P}(unsafe_load(Ptr{Ptr{Cvoid}}(q)))
# What the address of a field held as `F` points at: an array's is its first
# element's, and bytes say nothing of what they are.
_pointed(::Type{F}) where {F} =
    !(F <: Tuple) ? F : (fieldcount(F) == 0 || fieldtype(F, 1) === UInt8) ? Cvoid : fieldtype(F, 1)

# The class and the address of the object an owning Julia object holds by a
# `handle` (`Managed<X>`, a factory class's struct). A struct value holds no object.
function _object_of(x)
    X = typeof(x)
    if isstructtype(X) && hasfield(X, :handle) && fieldtype(X, :handle) <: Ptr && ismutabletype(X)
        p = Ptr{Cvoid}(applicable(Base.unsafe_convert, Ptr{Cvoid}, x) ? Base.unsafe_convert(Ptr{Cvoid}, x) : getfield(x, :handle))
        p == C_NULL && throw(ArgumentError("this `$X` holds no object (its handle is null)."))
        return (JITManager.held_class(X), p)
    end
    _refuse_copied(X)
end
@noinline _refuse_copied(@nospecialize(X)) =
    throw(ArgumentError("a `$X` is a copy of a C++ object's bytes, not the object: what a member owns (a string's characters, a " *
                        "container's elements) is not in the copy, which does not follow when the member changes or is ended. Read " *
                        "or write the member through the object itself: one a call returned, a `Managed` object, or a `Ptr` to it."))

_member(::Type{T}, ::Ptr{Cvoid}) where {T} =
    throw(ArgumentError("name the member to read: `member(x, :name)`."))
function _member(::Type{T}, p::Ptr{Cvoid}, name::Symbol, rest::Symbol...) where {T}
    d = _described(T, name)
    if d !== nothing
        isempty(rest) && return read_member(d[2], p + d[1])
        return _member(_through(T, name, d[2]), p + d[1], rest...)
    end
    (F, q) = _field_at(T, p, name)
    if isempty(rest)
        r = _text_reader(T, name)
        r === nothing || return StdStrings.read_string(q, r)
        isbitstype(F) || _refuse_member(T, name, "it is held as a `$F`, which is not plain bits; use the wrapper's accessors for it")
        return unsafe_load(Ptr{F}(q))
    end
    return _member(F, q, rest...)
end
function _set_member!(::Type{T}, p::Ptr{Cvoid}, v, name::Symbol, rest::Symbol...) where {T}
    d = _described(T, name)
    if d !== nothing
        if !isempty(rest)
            check_writable(d[2], T, name)
            return _set_member!(_through(T, name, d[2]), p + d[1], v, rest...)
        end
        write_member!(d[2], p + d[1], v, T, name)
        return
    end
    (F, q) = _field_at(T, p, name)
    isempty(rest) || return _set_member!(F, q, v, rest...)
    _text_reader(T, name) === nothing ||
        _refuse_write(T, name, "the build compiled no function that writes it. A library built by an earlier RepliBuild gets one from " *
                                "RepliBuild.build and RepliBuild.wrap")
    write_field!(Ptr{F}(q), v, T, name)
    return
end
# `write_field!(p, x, T, name)`: write `x` as the plain data a field with nothing
# said of it is (`CxxMembers`).
function write_field! end

# The field's type and address, where the wrapper has only the field to go by.
function _field_at(::Type{T}, p::Ptr{Cvoid}, name::Symbol) where {T}
    (isstructtype(T) && hasfield(T, name)) ||
        _refuse_member(T, name, "the wrapper's `$T` has no field of that name" *
                                (isstructtype(T) && fieldcount(T) == 0 ? " (it stands for a type the wrapper does not lay out)" :
                                 "; a bitfield is read by its own accessor and has no address"))
    i = Base.fieldindex(T, name)
    return (fieldtype(T, i), p + fieldoffset(T, i))
end
function _through(::Type{T}, name::Symbol, access) where {T}
    F = record_type(access)
    F === nothing && _refuse_member(T, name, "a path goes on only through a record held by value, and it is none")
    return F
end
@noinline _refuse_write(@nospecialize(T), name::Symbol, why::AbstractString) =
    throw(ArgumentError("`$name` of a C++ `$T` cannot be written: $why."))

# Where C++ takes a pointer or reference to the type, the object's own address
# passes: at a `ccall` position typed `Ptr{Cvoid}`, `Ptr{T}` or `Ref{T}`, and at
# a thunk's pointer position (`JITManager.pointer_arg`, below).
Base.unsafe_convert(::Type{Ptr{Cvoid}}, o::Owned) = address(o)
Base.unsafe_convert(::Type{Ptr{T}}, o::Owned{T}) where {T} = Ptr{T}(address(o))
Base.unsafe_convert(::Type{Ptr{Cvoid}}, o::Owned{Cvoid}) = address(o)   # the two above meet here
Base.cconvert(::Type{Ref{T}}, o::Owned{T}) where {T} = o
Base.cconvert(::Type{Ref{T}}, r::Base.RefValue{Owned{T}}) where {T} = r[]
Base.unsafe_convert(::Type{Ref{T}}, o::Owned{T}) where {T} = Ptr{T}(address(o))

# ── A held object at a pointer position of another type ─────────────────────
#
# A thunk's pointer position, `this` included, is told the type it points at
# (`pointer_arg(Ptr{X}, x)`). An object passes there as its own address only
# where it can be that object: a held `std::shared_ptr<Box>` is 16 bytes of
# smart pointer, and given to `Box::get()` as `this` the method read those
# bytes as a `Box` (a wrong value, or a hang or a crash where the method locks
# a mutex in them). So:
#
#   * a position of the object's own Julia type takes its address;
#   * a position of the type a smart pointer points at, or of a base that type
#     begins with, takes the object it points at, as `sp->f()` does in C++
#     (`points_at!`: the build's compiler said what the type points at, and
#     compiled the function that returns the stored pointer). One that points
#     at nothing is an `ArgumentError`;
#   * a position of a type the wrapper lays out (a struct with fields) refuses
#     an object held as bytes (`NTuple{N, UInt8}`: a container, a smart
#     pointer, a class with no layout): the object is not that type, and an
#     `ArgumentError` names both;
#   * every other position takes the object's address as it always did: a
#     `void*`, a type the wrapper has no layout for (`Opaque`, a placeholder
#     such as a reference to the smart pointer itself), and a laid-out type
#     given an object of another laid-out type (a base class it begins with).

# A struct of the wrapper's with fields: the C++ type has a layout here.
_laid_out(::Type{X}) where {X} = isconcretetype(X) && isstructtype(X) && !(X <: Tuple) && fieldcount(X) > 0

# A wrapper type as its own name says it (`Box`, not `Main.M.Box`).
_shown(@nospecialize(X)) = X isa DataType ? String(nameof(X)) : string(X)

@noinline function _refuse_position(::Type{X}, o::Owned) where {X}
    k = _kind(o)
    x = _shown(X)
    points = k.pointee === nothing ? "" :
        k.pointee === Cvoid ?
        " It points at a C++ `$(k.pointee_name)`, which this wrapper has no struct for; " *
        "`RepliBuild.pointee(x)` is its address." :
        " It points at a C++ `$(k.pointee_name)`, which passes where C++ takes " *
        ("a `$(_shown(k.pointee))`" * (isempty(k.pointee_bases) ? "" :
                                        " or a base it begins with (" * join(("`$(_shown(b))`" for b in k.pointee_bases), ", ") * ")") *
         "; `RepliBuild.pointee(x)` is its address.")
    throw(ArgumentError("a C++ `$(k.name)` was passed where C++ takes a `$x` (a pointer or a reference to one, " *
                        "or the object of a method): it is not a `$x`, and its own bytes would be read as one." * points))
end

# Whether a position whose pointee is `X` wants the object `k` points at.
_wants_pointee(k::Kind, ::Type{X}) where {X} =
    k.pointee !== nothing && X !== Cvoid && (X === k.pointee || any(b -> b === X, k.pointee_bases))

@noinline _refuse_no_pointee(o::Owned) =
    throw(ArgumentError("a C++ `$(_kind(o).name)` is no smart pointer the build knows: its compiler found no " *
                        "`operator->` or `get()` that returns a pointer to an object of a class."))
@noinline _refuse_null_pointee(o::Owned) =
    throw(ArgumentError("this C++ `$(_kind(o).name)` points at no object (it is empty): there is nothing to pass."))

# The address of the object a held smart pointer points at, read by the
# function the build compiled for its type (`replibuild_own_ptr_<n>`). Never
# null: a smart pointer that points at nothing is refused.
function _pointee_address(o::Owned)
    k = _kind(_alive(o))
    k.getter == C_NULL && _refuse_no_pointee(o)
    p = GC.@preserve o ccall(k.getter, Ptr{Cvoid}, (Ptr{Cvoid},), pointer_from_objref(o))
    p == C_NULL && _refuse_null_pointee(o)
    return p
end

"""
    pointee(x) -> Ptr

The address of the object the C++ smart pointer `x` points at, typed as the
wrapper's struct for that class (`Ptr{Box}` for a `std::shared_ptr<Box>`),
or `Ptr{Cvoid}` where the wrapper has none: what `x.get()` gives in C++. It
passes wherever a `Ptr` does.

`x` is a smart pointer a wrapper returned (`std::shared_ptr`,
`std::unique_ptr`, or any class whose `operator->` or `get()` returns a
pointer to an object; the build's compiler says which). One that points at
nothing is an `ArgumentError`, and so is an object that is no smart pointer.

The address is valid while `x` holds the object: keep `x` reachable for as
long as you use it (`GC.@preserve x`). A held smart pointer also passes
directly where C++ takes the object it points at, which needs no address.
"""
function pointee(o::Owned)
    p = _pointee_address(o)
    P = _kind(o).pointee
    return P isa Type ? Ptr{P}(p) : p
end
pointee(r::Base.RefValue{<:Owned}) = pointee(r[])

"""
    points_at!(kind, name, symbol, [P, bases]) -> kind

What the build's compiler said a smart pointer type points at: the class
`name` (C++'s spelling), the function `symbol` the build compiled to read the
stored pointer, `P` the wrapper's struct for the class (`Cvoid` where it has
none) and `bases`, the structs of the bases it begins with (at offset 0,
whose pointer is the object's own). A wrapper writes one line per such kind,
after its structs.
"""
function points_at!(k::Kind, name::AbstractString, symbol::AbstractString, ::Type{P} = Cvoid,
                    bases::Tuple = ()) where {P}
    k.pointee = P
    k.pointee_name = String(name)
    k.pointee_symbol = String(symbol)
    k.pointee_bases = bases
    k.getter = C_NULL
    k.process = UInt(0)                 # `resolve!` finds the function too
    return k
end

"""
    _position_address(X, x) -> Ptr{Cvoid}

The address a held object passes at a pointer position whose pointee is `X`,
or an `ArgumentError` when it is no `X` (the rules above).
"""
function _position_address(::Type{X}, o::Owned{T}) where {X, T}
    _alive(o)
    X === T && return pointer_from_objref(o)
    _wants_pointee(_kind(o), X) && return _pointee_address(o)
    (_laid_out(X) && !_laid_out(T)) && _refuse_position(X, o)
    t = JITManager._position(Ptr{X})
    t === nothing && return pointer_from_objref(o)
    return _related_address(t, T, o)
end

# The same where the wrapper says which classes there are: the object of
# another class is refused, and one of a derived class passes at its base part.
@noinline function _related_address(@nospecialize(t::CxxClasses.Position), @nospecialize(T::Type), o::Owned)
    k = _kind(o)
    p = Ptr{Cvoid}(pointer_from_objref(o))
    want = CxxClasses.position_name(t)
    if want !== Symbol("") && k.pointee !== nothing && !isempty(k.pointee_name) &&
       !CxxClasses.same_name(Symbol(k.name), want)
        # A smart pointer to a class the position names, which has no struct here.
        CxxClasses.same_name(Symbol(k.pointee_name), want) && return _pointee_address(o)
        if k.pointee !== Cvoid
            (how, at, _) = CxxClasses.relation(t, k.pointee)
            (how === :derives && at isa Int) && return _pointee_address(o) + at
        end
    end
    if CxxClasses.class_of(T) !== nothing
        # (Held under its own name, whatever struct stands for its bytes.)
        CxxClasses.named_relation(t, Symbol(k.name)) === :is && return p
        return p + JITManager._object_at_position(t, T, o)
    end
    CxxClasses.named_relation(t, Symbol(k.name)) === :unrelated &&
        CxxClasses.refuse(t, "a held C++ `$(k.name)`")
    return p
end

# A thunk's pointer position. `Ref(x)` was how a returned container was
# passed by reference while it was its bytes: a `Ref` of an owned object
# passes the object, never the address of the `Ref`. Neither is a C string or
# a function's code.
function JITManager._pointer_arg(::Type{P}, o::Owned) where {P}
    P <: Ptr && P !== Ptr{JITManager.Code} || JITManager._refuse_pointer_arg(P, o)
    return JITManager.PointerArg(_position_address(eltype(P), o), o)
end
function JITManager._pointer_arg(::Type{P}, r::Base.RefValue{<:Owned}) where {P}
    P <: Ptr && P !== Ptr{JITManager.Code} || JITManager._refuse_pointer_arg(P, r)
    return JITManager.PointerArg(_position_address(eltype(P), r[]), r)
end

# A lasting `std::string` (`StdStrings.StdString`) is an object: at a pointer
# or reference position (`std::string&`, which the function may write) it is
# passed by its address and stays the caller's. It is also text, and where C
# takes characters (`const char*`, bytes) it is passed as any Julia string is,
# a copy of its characters.
function JITManager._pointer_arg(::Type{P}, s::StdStrings.StdString) where {P}
    (P === Cstring || P === JITManager.CharBuffer || P === Ptr{UInt8} || P === Ptr{Int8}) &&
        return Base.invoke(JITManager._pointer_arg, Tuple{Type{P}, AbstractString}, P, s)
    P <: Ptr && P !== Ptr{JITManager.Code} || JITManager._refuse_pointer_arg(P, s)
    JITManager._object_at(P, StdStrings.StdString, s)
    return JITManager.PointerArg(StdStrings.address(s), s)
end

# (Its characters are `char`, whatever its allocator: `StdStrings.Reader`.)
CxxClasses.object_names(::Type{StdStrings.StdString}) = (Symbol("basic_string<char>"),)

release!(s::StdStrings.StdString) = StdStrings._end_lasting!(s)
isalive(s::StdStrings.StdString) = StdStrings.isalive(s)

# A reference to a class others derive from (`JITManager.ClassRef{C}`): the
# object, where its class is `C` or derives from it, at its `C` part; a smart
# pointer by the object it points at, the same way. A held object of any
# other type is refused there, as the position's signature refused it before
# it took objects of derived classes.
function JITManager._class_arg(::Type{C}, o::Owned{X}) where {C, X}
    _alive(o)
    k = _kind(o)
    if X !== C && k.pointee isa Type && k.pointee !== Cvoid
        return JITManager.PointerArg(JITManager._as_base(C, k.pointee, _pointee_address(o), o), o)
    end
    return JITManager.PointerArg(JITManager._as_base(C, X, Ptr{Cvoid}(pointer_from_objref(o)), o), o)
end
function JITManager._class_arg(::Type{C}, r::Base.RefValue{<:Owned}) where {C}
    a = JITManager._class_arg(C, r[])
    return JITManager.PointerArg(a.ptr, r)
end

# A plain call's `Ptr{X}` (a `noexcept` method's `this`): the object a smart
# pointer points at, where `X` is that type or a base it begins with. Any
# other held object of another type is refused, as it was (no method).
function Base.unsafe_convert(::Type{Ptr{X}}, o::Owned) where {X}
    _wants_pointee(_kind(_alive(o)), X) || _refuse_position(X, o)
    return Ptr{X}(_pointee_address(o))
end

"""
    referred(Ref{T}, x)

What a plain call passes at a `T&` (`Ref{T}`) that also takes a held smart
pointer: for one, the object it points at (`_position_address`); anything else
as it came, for `ccall` to convert as it always did.
"""
@inline referred(::Type{Ref{T}}, x) where {T} = x
@inline referred(::Type{Ref{T}}, x::Union{Owned{T}, Base.RefValue{Owned{T}}}) where {T} = x
@inline referred(::Type{Ref{T}}, x::Union{Owned, Base.RefValue{<:Owned}}) where {T} = JITManager.pointer_arg(Ptr{T}, x)

function Base.show(io::IO, o::Owned{T}) where {T}
    s = _state(o)
    print(io, "Owned C++ ", _kind(o).name, " (", sizeof(T), " bytes, ",
          s == LIVE ? "live" : s == SPENT ? "moved into a call" : s == ENDED ? "released" : "not built", ")")
end

# ── Passing by value ─────────────────────────────────────────────────────────

"""
    Moved{T}

`move(x)`: an owned object given to a by-value parameter to be taken, not
copied.
"""
struct Moved{T}
    object::Owned{T}
end

"""
    move(x) -> Moved

Give `x` to a C++ by-value parameter without copying it: the call takes the
object, as `f(std::move(x))` does, and `x` is spent afterwards. For a caller
who is finished with a large object. Without it a by-value parameter gets a
copy and `x` stays yours.
"""
move(o::Owned) = Moved(_alive(o))

@noinline _refuse_copy(k::Kind) =
    throw(ArgumentError("a C++ `$(k.name)` cannot be copied (its copy constructor is deleted, or does not compile). " *
                        "Pass `RepliBuild.move(x)` to give it to the call."))
@noinline _copy_failed(k::Kind, rc) =
    error(rc == 2 ? "a C++ `$(k.name)` cannot be copied or moved that way" :
                    "copying a C++ `$(k.name)` threw a C++ exception")

"""
    Base.copy(x::Owned) -> Owned

A second object, made by the type's own copy constructor. An error for a type
C++ cannot copy.
"""
function Base.copy(o::Owned{T}) where {T}
    k = _kind(_alive(o))
    k.copies || _refuse_copy(k)
    c = Owned{T}(k)
    rc = GC.@preserve o c ccall(k.copier, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), pointer_from_objref(c), pointer_from_objref(o))
    rc == 0 || _copy_failed(k, rc)
    return born!(c)
end

"""
    Passed{T}

One argument for a parameter C++ takes by value through an address
(`byvalue`): `ptr`, what the call is given; `keep`, what holds the storage
behind it; `temp`, the copy made for the call, which `settle!` ends after it;
and `spend`, the caller's own object when the call takes it, which `settle!`
ends and marks spent.
"""
struct Passed{T}
    ptr::Ptr{Cvoid}
    keep::Any
    temp::Union{Nothing,Owned{T}}
    spend::Union{Nothing,Owned{T}}
end

# Where a kind's functions are, for the refusal below: its library's file name.
_kind_library(k::Kind) = isempty(k.library) ? "" : " (" * basename(k.library) * ")"

# Two wrappers of a graph each hold a kind for a type one library owns and the
# other passes by value; they are taken for one type when the names are equal,
# so a name spelled two ways is this refusal, with both names and libraries.
@noinline function _refuse_kind(k::Kind, o::Owned)
    have = _kind(o)
    two = !isempty(k.library) && !isempty(have.library) && k.library != have.library
    throw(ArgumentError("a C++ `$(have.name)`$(_kind_library(have)) was passed where the function takes a " *
                        "`$(k.name)`$(_kind_library(k)) by value." *
                        (two ? " The two libraries' wrappers name the C++ type each holds differently: if " *
                               "they are one type, that is a spelling of its name the two builds do not share." : "")))
end

"""
    byvalue(T, kind, library, x) -> Passed{T}

What a C++ by-value parameter of `kind` gets for the Julia argument `x`:

  * an [`Owned`](@ref) of a type C++ can copy: a temporary made by the copy
    constructor, which `settle!` ends after the call. The caller's object is
    untouched;
  * an `Owned` of a type C++ cannot copy, or `move(x)`: the object itself.
    The call takes it, and `settle!` ends what is left and marks it spent;
  * a smart pointer to a class derived from the one `kind` points at: a
    temporary C++ makes from it (`converts_from!`), sharing the object where
    that can be shared, and taking it from `x`, which is spent, where it
    cannot (`std::unique_ptr`) or `move(x)` says so;
  * anything else that names an object's address (a pointer, a `Ref` of the
    bytes a wrapper used to return, the bytes themselves, an STL wrapper's
    object; `JITManager.pointer_arg` decides): a temporary copied from that
    address when the type can be copied, else that address, as before.

A smart pointer parameter also takes the owning type of an object whose
virtual functions are Julia's: the call gets a smart pointer that owns it
(`CxxOverrides.held_by!`).
"""
function byvalue(::Type{T}, kind::Kind, library::AbstractString, x) where {T}
    resolve!(kind, library)
    return _byvalue(T, kind, x)
end
function _byvalue(::Type{T}, k::Kind, o::Owned{T}) where {T}
    _alive(o)
    (_kind(o) === k || _kind(o).name == k.name) || return _byvalue_converted(T, k, o, false)
    k.copies || return Passed{T}(pointer_from_objref(o), o, nothing, o)
    c = _copy_from(T, k, pointer_from_objref(o), o)
    return Passed{T}(pointer_from_objref(c), c, c, nothing)
end
function _byvalue(::Type{T}, k::Kind, m::Moved{T}) where {T}
    o = _alive(m.object)
    (_kind(o) === k || _kind(o).name == k.name) || return _byvalue_converted(T, k, o, true)
    return Passed{T}(pointer_from_objref(o), o, nothing, o)
end
# An object held as another Julia type of its bytes (a container a module's maker made,
# held as the wrapper's struct of it): one of the very type is copied all the same.
function _byvalue(::Type{T}, k::Kind, x::Union{Owned,Moved}) where {T}
    o = _alive(x isa Moved ? x.object : x)
    (_kind(o).name == k.name && k.copies && x isa Owned) || return _byvalue_converted(T, k, o, x isa Moved)
    c = _copy_from(T, k, pointer_from_objref(o), o)
    return Passed{T}(pointer_from_objref(c), c, c, nothing)
end
# (A `Ref` of one passes the object, as at a reference: never the `Ref`'s own word.)
_byvalue(::Type{T}, k::Kind, r::Base.RefValue{<:Owned}) where {T} = _byvalue(T, k, r[])
function _byvalue(::Type{T}, k::Kind, x) where {T}
    if k.takes !== nothing
        p = k.takes(T, k, x)
        p === nothing || return p::Passed{T}
    end
    # The owning type of an object of a class is no smart pointer: its address
    # would be read as one's bytes.
    (k.pointee === nothing || JITManager.held_class(typeof(x)) === typeof(x)) || _refuse_owner(k, x)
    a = JITManager.named_value(Symbol(k.name), T, x)
    (k.copies && a.ptr != C_NULL) || return Passed{T}(a.ptr, a.keep, nothing, nothing)
    c = _copy_from(T, k, a.ptr, a.keep)
    return Passed{T}(pointer_from_objref(c), c, c, nothing)
end

@noinline _refuse_owner(k::Kind, x) = throw(ArgumentError(
    "a `$(typeof(x))` cannot be given to a C++ `$(k.name)` taken by value: the library has no function that would make " *
    "one owning its object. Pass a smart pointer the library returned."))

# ── Made from another type ──────────────────────────────────────────────────
#
# `f(std::shared_ptr<Base>)` takes a `std::shared_ptr<Derived>` in C++, which makes the
# one it takes: another object, its stored pointer moved to the base's part, its owners
# the first one's. So does the wrapper, through the function the build compiled for the
# pair (`Builder/OwnershipConversions.jl`). Nothing here reads one smart pointer's bytes
# as another's.

"""
    converts_from!(kind, from, symbol, copies, moves) -> kind

C++ makes an object of `kind` from one of the type `from`, and the library's
function `symbol` does: from a copy (`copies`), or from the object itself
(`moves`). A wrapper writes one line per pair, after its kinds.
"""
function converts_from!(k::Kind, from::AbstractString, symbol::AbstractString, copies::Bool, moves::Bool)
    push!(k.conversions, Conversion(_type_spelling(from), String(symbol), copies, moves, C_NULL))
    k.process = UInt(0)                 # `resolve!` finds the function too
    return k
end

# A type's name as either of its spellings gives it: `std::shared_ptr<X>` where a
# container's element was named by the compiler, `shared_ptr<X>` by the debug information.
_type_spelling(name::AbstractString) =
    replace(strip(String(name)), r"(?<!\w)\s+|\s+(?!\w)" => "", r"^(?:::)?std::(?:__\w+::)?" => "")

function _conversion(k::Kind, have::Kind)::Union{Nothing,Conversion}
    isempty(k.conversions) && return nothing
    name = _type_spelling(have.name)
    i = findfirst(c -> c.from == name, k.conversions)
    return i === nothing ? nothing : k.conversions[i]
end

# The object of kind `k` (resolved already) made by `c` from `o`. With `take`, `o` is
# what it was made of, and is spent.
function _make_from(::Type{T}, k::Kind, c::Conversion, o::Owned, take::Bool) where {T}
    made = Owned{T}(k)
    rc = GC.@preserve o made ccall(c.maker, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint), pointer_from_objref(made),
                                   pointer_from_objref(o), take)
    rc == 0 || error("making a C++ `$(k.name)` from a `$(_kind(o).name)` " *
                     (rc == 2 ? "is not something C++ does that way" : "threw a C++ exception"))
    born!(made)
    take && _spend(o)
    return made
end

# ...as a by-value parameter's temporary, or the refusal where there is no such conversion.
function _byvalue_converted(::Type{T}, k::Kind, o::Owned, moved::Bool) where {T}
    c = _conversion(k, _kind(o))
    c === nothing && _refuse_kind(k, o)
    made = _make_from(T, k, c, o, moved || !c.copies)
    return Passed{T}(pointer_from_objref(made), made, made, nothing)
end

"What `converted` gives a call: `arg`, what goes on to the position, and `temp`, the object made for the call, which `settle!` ends."
struct Converted
    arg::Any
    temp::Union{Nothing,Owned}
end

"""
    converted(T, kind, library, x) -> Converted

What a `const&` or `&&` to a smart pointer of `kind` gets for `x`: where `x` is a smart
pointer C++ makes one from (`converts_from!`), the one made, which lives for the call and
shares the object; anything else as it came, for the position to judge. One that could
only be made by taking the object from `x` (a `std::unique_ptr`) is refused: C++ asks for
a `std::move` there.
"""
function converted(::Type{T}, kind::Kind, library::AbstractString, @nospecialize(x)) where {T}
    o = x isa Owned ? x : (x isa Base.RefValue{<:Owned} && isassigned(x)) ? x[] : nothing
    (o === nothing || _kind(o) === kind || _kind(o).name == kind.name) && return Converted(x, nothing)
    c = _conversion(kind, _kind(_alive(o)))
    c === nothing && return Converted(x, nothing)
    c.copies || _refuse_taking(kind, o)
    resolve!(kind, library)
    made = _make_from(T, kind, c, o, false)
    return Converted(made, made)
end
@noinline _refuse_taking(k::Kind, o::Owned) = throw(ArgumentError(
    "a C++ `$(_kind(o).name)` was passed where the function takes a reference to a `$(k.name)`. One can be made of the other " *
    "only by taking its object from it, which C++ does at a reference only when the caller writes `std::move`."))

# A temporary copy-constructed from the object at `src`, which `keep` holds.
function _copy_from(::Type{T}, k::Kind, src::Ptr{Cvoid}, keep) where {T}
    c = Owned{T}(k)
    rc = GC.@preserve keep c ccall(k.copier, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), pointer_from_objref(c), src)
    rc == 0 || _copy_failed(k, rc)
    return born!(c)
end

"""
    copy_into!(T, kind, dst, x) -> Union{Nothing,Owned}

Copy-construct at `dst`, storage for one object of `kind`, from what a by-value
parameter of the type takes for `x` (`byvalue`): an [`Owned`](@ref) of it, a
pointer to one, a `Ref` of its bytes, the bytes themselves. What is built at
`dst` is the caller's to end. `move(x)` is copied too, and its object is
returned for the caller to spend once the call it is made for is over;
`nothing` otherwise. An error builds nothing. `kind` is resolved already.
"""
function copy_into!(::Type{T}, k::Kind, dst::Ptr{Cvoid}, x) where {T}
    k.copies || _refuse_copy(k)
    (src, keep, spend) = _copy_source(T, k, x)
    src == C_NULL && throw(ArgumentError("a null pointer was given where C++ copies a `$(k.name)`."))
    rc = GC.@preserve keep ccall(k.copier, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), dst, src)
    rc == 0 || _copy_failed(k, rc)
    return spend
end
function _copy_source(::Type{T}, k::Kind, o::Owned{T}) where {T}
    _alive(o)
    (_kind(o) === k || _kind(o).name == k.name) || _refuse_kind(k, o)
    return (pointer_from_objref(o), o, nothing)
end
_copy_source(::Type{T}, k::Kind, m::Moved{T}) where {T} = (_copy_source(T, k, m.object)[1], m.object, m.object)
_copy_source(::Type{T}, k::Kind, x::Union{Owned,Moved}) where {T} = _refuse_kind(k, x isa Moved ? x.object : x)
function _copy_source(::Type{T}, k::Kind, x) where {T}
    a = JITManager.named_value(Symbol(k.name), T, x)
    return (a.ptr, a, nothing)
end

"""
    overload(args, takes) -> Int

Which of several C++ functions the held objects among `args` are for: `takes[i]` is the
C++ types function `i` takes at those arguments. The one function every argument is an
object for, by the type it was built as, or `0`: where an argument is no object Julia
holds (an address, bytes) nothing says, and where two functions fit neither is chosen.
"""
function overload(args::Tuple, takes::Tuple)
    held(x) = x isa Owned ? x : x isa Moved ? x.object : (x isa Base.RefValue{<:Owned} && isassigned(x)) ? x[] : nothing
    objects = map(held, args)
    any(isnothing, objects) && return 0
    fits = findall(names -> all(((o, n),) -> CxxClasses.same_name(Symbol(_kind(o).name), Symbol(n)), zip(objects, names)), collect(takes))
    return length(fits) == 1 ? only(fits) : 0
end

"""
    Lent{A}

One argument for a by-value parameter whose temporary the THUNK makes, with
the class's own copy or move constructor (`FunctionGen.value_temporary`: a
library class with a layout here): `arg` is what the call is given, the
caller's value or its owned object, read where it is; `spend` is that object
when the call takes it.
"""
struct Lent{A,T}
    arg::A
    spend::Union{Nothing,Owned{T}}
end

"""
    lend(T, kind, library, x) -> Lent

What a by-value parameter of a library class gets for `x`: a plain `T` as it
is; an [`Owned`](@ref), which the thunk copies from where it is, and which is
spent after the call when C++ can only move it or the caller said `move(x)`.
"""
function lend(::Type{T}, kind::Kind, library::AbstractString, x) where {T}
    resolve!(kind, library)
    return _lend(T, kind, x)
end
_lend(::Type{T}, k::Kind, x::T) where {T} = Lent{T,T}(x, nothing)
function _lend(::Type{T}, k::Kind, o::Owned{T}) where {T}
    _alive(o)
    (_kind(o) === k || _kind(o).name == k.name) || _refuse_kind(k, o)
    return Lent{Owned{T},T}(o, k.copies ? nothing : o)
end
function _lend(::Type{T}, k::Kind, m::Moved{T}) where {T}
    o = _alive(m.object)
    (_kind(o) === k || _kind(o).name == k.name) || _refuse_kind(k, o)
    return Lent{Owned{T},T}(o, o)
end

"""
    settle!(a) -> nothing

After the call: end the temporary it was given, or what is left of the object
it took, which is spent from here on. C++'s caller destroys a by-value
argument when the call returns; this is that.
"""
function settle!(a::Passed)
    a.temp === nothing || _end(a.temp)
    _spend(a.spend)
    return nothing
end
settle!(a::Lent) = (_spend(a.spend); nothing)
settle!(a::Converted) = (a.temp === nothing || _end(a.temp); nothing)

_spend(::Nothing) = nothing
function _spend(o::Owned)
    _end(o)
    setfield!(o, :state, SPENT)
    return nothing
end

end # module CxxObjects
