"""
    ReturnedLengths

What a generated wrapper reads at the pointer a function returned when the
recipe says, in `[wrap.lengths]`, which parameter holds how long it is: that
many characters as a `String`, or that many elements as a `Vector`, copied.
Which functions, and which parameter, is `Wrapper/Utils/ReturnedLengths.jl`'s.
"""
module ReturnedLengths

import ..NoLayout

"""
    copied(String, ptr, n) -> String
    copied(T, ptr, n) -> Vector{T}

The `n` characters, or the `n` elements of type `T`, at `ptr`, which is not
null. The copy is of bytes: a zero byte is one of them, and the address need not
be aligned for a `T`. Not inlined, so a wrapper holds nothing for it.
"""
@noinline copied(::Type{String}, ptr, n::Union{Integer,Base.Enum})::String =
    Base.unsafe_string(Base.reinterpret(Ptr{UInt8}, ptr), _count(n))

@noinline function copied(::Type{T}, ptr, n::Union{Integer,Base.Enum})::Vector{T} where {T}
    NoLayout.check_storage(T)
    (isbitstype(T) && sizeof(T) > 0) ||
        throw(ArgumentError("`$T` has no fields in this wrapper, so no elements of it can be read"))
    out = Vector{T}(undef, _count(n))
    GC.@preserve out unsafe_copyto!(Ptr{UInt8}(pointer(out)), Base.reinterpret(Ptr{UInt8}, ptr), sizeof(out))
    return out
end

function _count(n)::Int
    i = Integer(n)
    0 <= i <= typemax(Int) || throw(ArgumentError("the library returned a pointer and the length $i, which is no length"))
    return Int(i)
end

end # module ReturnedLengths
