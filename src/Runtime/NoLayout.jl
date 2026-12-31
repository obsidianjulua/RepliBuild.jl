"""
    RepliBuild.NoLayout

What a generated wrapper's type is when the wrapper can name a C or C++ type and
cannot lay it out: a struct the library only declares (`struct ctx;`), or one of
a system header or of the C++ standard library that only a pointer reaches.

Such a type is there to be pointed at (`Ptr{T}`), and has no bytes. As a plain
`struct T end` it was also a value, and the ways the manual gives to allocate an
out-parameter all worked on it: `Ref(T())` is the address of an object of no
size, and a function that fills a `struct sockaddr_in *` wrote sixteen bytes
over whatever Julia kept there, with no error (libuv, 2026-12-31).

So the wrapper declares it a [`Record`](@ref), and every way to ask Julia for one,
or to pass Julia's storage of one, is an `ArgumentError` that says what the type
is, how large the build says it is, and what to pass instead. Every method is
written once, here, for the supertype. What a caller really has passes as it
did: a `Ptr` of any type, a byte buffer, `C_NULL`.

The refusals are out of line, so a call that passes a `Ptr` compiles to what it
was.
"""
module NoLayout

"""
    Record

The supertype of a wrapper's types that have no layout. None has a value.
"""
abstract type Record end

"""
    Never

The type of the argument of a `Record`'s one inner constructor, which is there
so that Julia writes no `T()`. It has no value either.
"""
struct Never
    Never() = throw(ArgumentError("`RepliBuild.NoLayout.Never` has no value"))
end

"""
    byte_size(::Type{T}) -> Int

The size of the C type `T` stands for, as the build read it, where it did; 0
where the library only declares the type or the metadata does not say. The
wrapper writes one method per type whose size is known.
"""
byte_size(::Type) = 0

"""
    refuse(T)

The error of every attempt to have a `T` in Julia.
"""
@noinline function refuse(::Type{T}) where {T}
    n = byte_size(T)
    name = nameof(T)
    throw(ArgumentError(n > 0 ?
        "`$name` is $n bytes in C, and this wrapper has no Julia struct for it, so Julia cannot make one " *
        "(it would have no bytes, and the library would write over other memory). Allocate the bytes and pass " *
        "a pointer to them: `buf = zeros(UInt8, $n); GC.@preserve buf f(Ptr{$(parentmodule(T)).$name}(pointer(buf)))`, " *
        "then read them from `buf`." :
        "`$name` has no layout in this wrapper: the build recorded no definition of it (the library only declares " *
        "it, or the package was built by an older RepliBuild: build it again), so its size is not known and Julia " *
        "cannot make one. Use a pointer the library returned (a `Ptr{$name}`); a function " *
        "that hands one out through a `$name **` takes `Ref(Ptr{$(parentmodule(T)).$name}(C_NULL))`."))
end

# `T()`, `T(x)`. A function of the library with the type's name is a method of
# the type itself, more specific than this one, and stays what it was.
(::Type{T})(args...) where {T<:Record} = refuse(T)

# Storage of one: `Ref{T}()`, `Ref{T}(x)`, `Ref(x)`, `zeros(T, n)`.
# (`unsafe_load(p::Ptr{T})` does give the one instance of a type of no size.)
Base.Ref{T}() where {T<:Record} = refuse(T)
Base.Ref{T}(x) where {T<:Record} = refuse(T)
Base.Ref(::T) where {T<:Record} = refuse(T)
Base.zero(::Type{T}) where {T<:Record} = refuse(T)
Base.zero(::T) where {T<:Record} = refuse(T)

# Storage made another way (`Vector{T}(undef, 1)`, `Memory{T}(undef, 1)`,
# `Base.RefValue{T}()`, `Ref{Tuple{T}}()`): Julia makes it, and it is refused where
# its address is taken for a call, WHATEVER type of pointer the function takes. An
# array converts to any `Ptr{P}`, so asked only at a `Ptr{T}` one of a
# `sockaddr_storage` passed at a `struct sockaddr *`, and C wrote 16 bytes there.
#
# `_Held` is what a method can say of an element that has a `Record` in it: one, and
# a tuple with one among its first four. A struct of the caller's own with such a
# field has no type to dispatch on; `held` finds it, for a thunk's arguments
# (`JITManager.pointer_arg`).
const _Held = Union{Record, Tuple{Record, Vararg}, Tuple{Any, Record, Vararg}, Tuple{Any, Any, Record, Vararg},
                    Tuple{Any, Any, Any, Record, Vararg}}

const _PointerLike = Union{Ptr, Cstring, Cwstring}
const _RefTo{T} = Union{Base.RefValue{T}, Base.RefArray{T}}
const _Storage{T} = Union{_RefTo{T}, Base.GenericMemoryRef{<:Any, T}, Array{T}, Base.GenericMemory{<:Any, T}}

# One method per method of Base's it would be ambiguous with. A view, a reshaped
# and a reinterpreted array ask for their parent's address and are refused there,
# and so is a `Ref` of a tuple at a `Ref{T}`, by `unsafe_convert`.
Base.cconvert(P::Type{Ptr{S}}, x::_Storage{<:_Held}) where {S} = _refuse_storage(P, x)
Base.cconvert(P::Type{Ptr{S}}, x::Array{<:_Held}) where {S<:_PointerLike} = _refuse_storage(P, x)
Base.cconvert(P::Type{Ref{S}}, x::Union{Array{<:_Held}, Base.GenericMemory{<:Any, <:_Held}}) where {S} = _refuse_storage(P, x)
Base.cconvert(P::Type{Ref{S}}, x::Array{<:_Held}) where {S<:_PointerLike} = _refuse_storage(P, x)
Base.cconvert(P::Type{Ref{S}}, x::Union{_RefTo{<:Record}, Base.GenericMemoryRef{<:Any, <:Record}}) where {S} = _refuse_storage(P, x)
Base.cconvert(P::Type{Ref{T}}, x::Base.GenericMemoryRef{<:Any, Tuple{T, Vararg{T, N}}}) where {N, T<:Record} = _refuse_storage(P, x)
Base.cconvert(::Type{Ref{T}}, ::T) where {T<:Record} = refuse(T)
Base.cconvert(::Type{Ref{T}}, ::Tuple{T, Vararg{T}}) where {T<:Record} = refuse(T)
# The address asked for without the conversion (`Base.unsafe_convert(Ptr{T}, r)`).
Base.unsafe_convert(P::Union{Type{Ptr{T}}, Type{Ptr{Cvoid}}}, x::Base.RefValue{T}) where {T<:_Held} = _refuse_address(P, x)
Base.unsafe_convert(P::Union{Type{Ptr{T}}, Type{Ptr{Cvoid}}}, x::Base.RefArray{T}) where {T<:_Held} = _refuse_address(P, x)
Base.unsafe_convert(P::Type{Ptr{T}}, x::Array{T}) where {T<:_Held} = _refuse_address(P, x)

# `Union{}` is below every type, so an `Array{Union{}}` (`Union{}[]`) meets the
# methods above and holds no `Record`: it converts as Base converts it.
@inline function _refuse_storage(::Type{P}, x::_Storage{T}) where {P, T}
    T === Union{} && return _as_base(P, x)
    refuse(held(T))
end
Base.cconvert(P::Type{Ptr{S}}, x::Array{Union{}}) where {S<:_PointerLike} = _as_base(P, x)
Base.cconvert(P::Type{Ref{S}}, x::Array{Union{}}) where {S<:_PointerLike} = _as_base(P, x)
_as_base(::Type, x::Union{_RefTo, Base.GenericMemoryRef, Base.GenericMemory}) = x
_as_base(::Type, x::Array) = getfield(x, :ref)
@inline function _refuse_address(::Type{P}, x::_Storage{T}) where {P, T}
    T === Union{} && return P(_base_address(x))
    refuse(held(T))
end
_base_address(x::Base.RefValue) = pointer_from_objref(x)
_base_address(x::Base.RefArray) = Base.unsafe_convert(Ptr{Union{}}, x.x)
_base_address(x::Array) = Base.unsafe_convert(Ptr{Cvoid}, getfield(x, :ref))

"""
    held(T) -> Type or nothing

The [`Record`](@ref) an object of type `T` would have to hold in place: `T` itself,
or one in a field of a plain-data `T` (a tuple, a struct of the caller's), at any
depth; `nothing` where there is none, `Ptr{T}` included. Known when the caller is
compiled, so asking costs a call nothing.
"""
Base.@assume_effects :foldable function held(::Type{T}) where {T}
    T === Union{} && return nothing
    T <: Record && return T
    if T isa Union
        r = held(T.a)
        return r === nothing ? held(T.b) : r
    end
    isbitstype(T) || return nothing
    for i in 1:fieldcount(T)
        r = held(fieldtype(T, i))
        r === nothing || return r
    end
    return nothing
end

"""
    check_storage(T)

[`refuse`](@ref) an argument that is the address of a `T`, when a `T` holds a
[`Record`](@ref).
"""
@inline function check_storage(::Type{T}) where {T}
    r = held(T)
    r === nothing || refuse(r)
    return nothing
end

end # module NoLayout
