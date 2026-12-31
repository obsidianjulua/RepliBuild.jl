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

# Storage made another way (`Vector{T}(undef, 1)`, `Base.RefValue{T}()`), where a
# `ccall` would take its address.
const _Storage{T} = Union{Base.RefValue{T}, Base.RefArray{T}, Array{T}, Base.GenericMemory{<:Any, T}}
Base.cconvert(::Type{Ptr{T}}, ::_Storage{T}) where {T<:Record} = refuse(T)
Base.cconvert(::Type{Ref{T}}, ::_Storage{T}) where {T<:Record} = refuse(T)
Base.cconvert(::Type{Ptr{Cvoid}}, ::_Storage{T}) where {T<:Record} = refuse(T)
Base.cconvert(::Type{Ref{T}}, ::T) where {T<:Record} = refuse(T)

end # module NoLayout
