# CxxExceptions.jl — the C++ object behind an exception a wrapped call threw.
#
# A thunk catches what C++ throws in libJLCS, which keeps the exception itself
# (a `std::exception_ptr`) beside its message; the `JITManager.CxxException`
# Julia sees holds it. What a library says about an error is often in that
# object and not in `what()`: a code, a position in a file, a nested exception.
#
# Seeing the object as one of the library's classes is a question for C++. The
# build compiles one function per exception class it knows
# (`replibuild_own_excas_<n>`, `OwnershipUnit.EXC_PREAMBLE`), which rethrows the
# kept exception and catches it as that class: the address of the class's part
# of the object, or null when the object is none. Nothing here reads the
# object's layout, its vtable or its type information.
#
# Generated wrappers name this module. It loads after `CxxObjects`, whose
# `release!`, `isalive` and `member` it extends, and after `JITManager`, whose
# pointer conversion (`pointer_arg`) it extends for an exception's object.

module CxxExceptions

import Libdl
import ..JITManager
import ..MLIRNative
import ..CxxObjects
import ..JITManager: CxxException, CaughtException

export exception_object, ExceptionObject

"""
    ClassRow(name, symbol, library)

How an exception is seen as one wrapper struct: the C++ class's `name`, the
function the build compiled for it (`symbol`) and the `library` it is in. A
wrapper defines `class_row(::Type{T})` for every struct whose class has one.
"""
struct ClassRow
    name::String
    symbol::String
    library::String
end

"""
    NoClassRow(name, reason)

What a wrapper says of a class the build tried to compile a function for and
could not, with the compiler's reason.
"""
struct NoClassRow
    name::String
    reason::String
end

"`class_row(T) -> ClassRow | NoClassRow | nothing`: `nothing` for a type no wrapper has a line for."
class_row(::Type) = nothing

@noinline _refuse_released(what) = throw(ArgumentError(
    "the C++ exception object $what was released (`RepliBuild.release!`), and is no longer an object."))

# What libJLCS holds the exception by. Checked on every use.
function _handle(c::CaughtException, what)
    h = @atomic c.handle
    h == C_NULL && _refuse_released(what)
    return h
end

# The address of the `row` part of the exception `c` holds, null when the
# object is no such class. Not cached: this runs when something was thrown.
function _seen_as(row::ClassRow, c::CaughtException, what)
    kept = MLIRNative.exception_pointer(_handle(c, what))
    lib = Libdl.dlopen(row.library)
    try
        f = Libdl.dlsym(lib, Symbol(row.symbol); throw_error = false)
        f === nothing && error("RepliBuild: `$(row.library)` has no `$(row.symbol)`, the function its wrapper sees a C++ " *
                               "exception as a `$(row.name)` with. The wrapper and the library are not from the same " *
                               "build: run RepliBuild.build and RepliBuild.wrap again.")
        return GC.@preserve c ccall(f, Ptr{Cvoid}, (Ptr{Cvoid},), kept)
    finally
        Libdl.dlclose(lib)          # the wrapper's own open keeps it loaded
    end
end

"""
    ExceptionObject{T} <: Ref{T}

The C++ object an exception threw, as the wrapper's struct `T`
([`exception_object`](@ref)). It passes wherever a pointer or a reference to a
`T` does, a method's object included; where C++ takes a base of `T`, C++ finds
that part. `x.name` reads a member where the object is, a `std::string` as a
`String`. It keeps the object alive.
"""
struct ExceptionObject{T} <: Ref{T}
    address::Ptr{T}
    caught::CaughtException
    type::String
end

function _address(x::ExceptionObject)
    _handle(getfield(x, :caught), "(a `$(getfield(x, :type))`)")
    return getfield(x, :address)
end

"""
    exception_object(e, T) -> ExceptionObject{T} | nothing

The C++ object the exception `e` threw, seen as the wrapper's struct `T`: what
`catch (const T& x)` gives in C++. `T` is the object's class or a base of it;
`nothing` when it is neither.

```julia
try
    F.parse_int("zz")
catch e
    x = RepliBuild.exception_object(e, F.Exception)
    x === nothing || println(F.Exception_displayText(x))
end
```

The object lives as long as `e` or `x` does, or until `RepliBuild.release!(e)`.

A `T` the build knows as no exception class is an `ArgumentError` that says
why. It knows a class of the library that derives from `std::exception`, one
the library's own code throws, and the bases of those.
"""
function exception_object(e::CxxException, ::Type{T}) where {T}
    row = class_row(T)
    row isa ClassRow || _refuse_class(T, row)
    e.object === nothing && throw(ArgumentError(
        "this C++ exception has no object to look at: only its message crossed (`$(e.message)`)."))
    p = _seen_as(row, e.object, "(a `$(e.type)`)")
    return p == C_NULL ? nothing : ExceptionObject{T}(Ptr{T}(p), e.object, e.type)
end

@noinline function _refuse_class(@nospecialize(T), row)
    why = row isa NoClassRow ?
        "the build could not compile the function that sees an exception as a C++ `$(row.name)`: $(row.reason)" :
        "it is no exception class this wrapper knows. The build knows a class of the library that derives from " *
        "`std::exception`, one the library's own code throws, and the bases of those. A package built by a RepliBuild " *
        "from before exception objects knows none: run RepliBuild.build and RepliBuild.wrap again."
    throw(ArgumentError("a C++ exception cannot be seen as a `$T`: $why"))
end

CxxObjects.release!(e::CxxException) = (e.object === nothing || JITManager._release_caught!(e.object); nothing)
CxxObjects.isalive(e::CxxException) = e.object !== nothing && (@atomic e.object.handle) != C_NULL
CxxObjects.isalive(x::ExceptionObject) = (@atomic getfield(x, :caught).handle) != C_NULL

# ── Its members ─────────────────────────────────────────────────────────────

CxxObjects.member(x::ExceptionObject, path::Symbol...) = GC.@preserve x CxxObjects.member(_address(x), path...)
Base.getproperty(x::ExceptionObject, name::Symbol) = CxxObjects.member(x, name)
Base.propertynames(::ExceptionObject{T}) where {T} = fieldnames(T)
function Base.getindex(x::ExceptionObject{T}) where {T}
    isbitstype(T) || throw(ArgumentError("a C++ `$T` is not plain bits; read its members (`x.name`)."))
    return GC.@preserve x unsafe_load(_address(x))
end
Base.show(io::IO, x::ExceptionObject{T}) where {T} =
    print(io, "C++ exception object ", getfield(x, :type), ", as ", T, CxxObjects.isalive(x) ? "" : " (released)")

# ── Passing it on ───────────────────────────────────────────────────────────

# The address the object passes at where C++ takes an `X`: its own at a `T`,
# C++'s own conversion where `X` is another class the build has a function
# for (a base need not begin the object), and its own again where the wrapper
# says nothing about `X` (a `void*`, a type with no struct here).
function _position_address(::Type{X}, x::ExceptionObject{T}) where {X, T}
    p = Ptr{Cvoid}(_address(x))
    X === T && return p
    row = class_row(X)
    row isa ClassRow || return p
    q = _seen_as(row, getfield(x, :caught), "")
    q == C_NULL && throw(ArgumentError("a C++ exception of class `$(getfield(x, :type))` was passed where C++ takes a " *
                                       "`$(row.name)`, which it is not."))
    return q
end

function JITManager._pointer_arg(::Type{P}, x::ExceptionObject) where {P}
    P <: Ptr && P !== Ptr{JITManager.Code} || JITManager._refuse_pointer_arg(P, x)
    return JITManager.PointerArg(_position_address(eltype(P), x), x)
end
function JITManager._class_arg(::Type{C}, x::ExceptionObject{T}) where {C, T}
    class_row(C) isa ClassRow && return JITManager.PointerArg(_position_address(C, x), x)
    return JITManager.PointerArg(JITManager._as_base(C, T, Ptr{Cvoid}(_address(x)), x), x)
end

# A plain call's `Ptr{X}`, `Ref{X}` and `void*`.
Base.unsafe_convert(::Type{Ptr{X}}, x::ExceptionObject) where {X} = Ptr{X}(_position_address(X, x))

end # module CxxExceptions
