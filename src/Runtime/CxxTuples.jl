"""
    CxxTuples

A Julia `Pair` or `Tuple` where C++ takes a `std::pair` or a `std::tuple` of plain data.

Each element is a value of its own at a place in the object only the C++ library decides (a
`std::tuple<int, double, char>` has its last element first in one of them, and Julia's
`Tuple` its first), so the two are never each other's bytes: every element is converted and
put where the build's compiler said it is (`OwnershipUnit.TUPLE_PREAMBLE`), and read from
there. No member of the C++ type is named here or in a wrapper.

A wrapper has one `Layout` per type, and for its own struct of the type a method of
`layout` and the conversions both ways.
"""
module CxxTuples

import ..CxxArrays
import ..JITManager

"The convention of the facts a `Layout` is written from (`OwnershipUnit.TUPLE_VERSION`, which is this number)."
const CONVENTION = 1

"The conventions this runtime reads."
const SERVED = 1:1

"""
    Layout{J, Offsets, Size, IsPair}

What the build's compiler said of one C++ type: `J`, the `Tuple` of its elements' Julia types
in the order C++ counts them, the offset of each, the size of the object, and whether it is a
`std::pair`, which a `Pair` stands for as well as a tuple of two.
"""
struct Layout{J<:Tuple,Offsets,Size,IsPair} end

"""
    layout(T) -> nothing | Type{<:Layout}

The `Layout` of the C++ type a wrapper's struct `T` is, where that is a pair or a tuple; a
wrapper has a method for each such struct.
"""
layout(::Type) = nothing

# The Julia values a wrapper takes for one, and a `Ref` of one: with as many elements.
# (A `Ref` of another tuple is bytes, as the position took it before.)
_is_value(::Type{<:Layout{J,O,S,IsPair}}, x) where {J,O,S,IsPair} = x isa Tuple || (IsPair && x isa Pair)
_is_ref(::Type{<:Layout{J,O,S,IsPair}}, x) where {J,O,S,IsPair} =
    (IsPair && x isa Base.RefValue{<:Pair}) || (x isa Base.RefValue{<:Tuple} && fieldcount(eltype(x)) == fieldcount(J))

_shown(::Type{<:Layout{J,O,S,IsPair}}) where {J,O,S,IsPair} = IsPair ? "Pair{$(fieldtype(J, 1)), $(fieldtype(J, 2))}" : string(J)

@noinline _refuse_count(@nospecialize(L), n::Int) =
    throw(ArgumentError("a tuple of $n element(s) was given where C++ takes a `$(_shown(L))`."))
@noinline _refuse_out(@nospecialize(L), @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes a `$(_shown(L))` it writes (a reference that is not " *
                        "`const`). Pass a `Ref` of one, and read it after the call: `r = Ref(x); f(r); r[]`."))

@inline function _elements(L::Type{<:Layout{J}}, x::Tuple) where {J}
    length(x) == fieldcount(J) || _refuse_count(L, length(x))
    return x
end
@inline _elements(::Type{<:Layout}, x::Pair) = (x.first, x.second)

# Storage of the object's size, aligned as a word (and, in a `Ref`, to 16).
_words(::Type{<:Layout{J,O,S}}) where {J,O,S} = NTuple{(S + 7) ÷ 8,UInt64}

@generated function _put!(p::Ptr{UInt8}, ::Type{<:Layout{J,O}}, x::Tuple) where {J,O}
    puts = Any[:(unsafe_store!(Ptr{$(fieldtype(J, i))}(p + $(O[i])), CxxArrays._element($(fieldtype(J, i)), x[$i]))) for i in 1:fieldcount(J)]
    return Expr(:block, Expr(:meta, :inline), puts..., :(return nothing))
end
@generated function _get(p::Ptr{UInt8}, ::Type{<:Layout{J,O}}) where {J,O}
    return Expr(:block, Expr(:meta, :inline), Expr(:tuple, Any[:(unsafe_load(Ptr{$(fieldtype(J, i))}(p + $(O[i])))) for i in 1:fieldcount(J)]...))
end

# `x` as the C++ object, its padding zero. An element that does not fit is the
# conversion's own error.
@inline function _stored(L::Type{<:Layout}, x)
    r = Ref(_zeros(_words(L)))
    v = _elements(L, x)
    GC.@preserve r _put!(Ptr{UInt8}(Base.unsafe_convert(Ptr{Cvoid}, r)), L, v)
    return r
end
_zeros(::Type{NTuple{N,UInt64}}) where {N} = ntuple(_ -> UInt64(0), Val(N))

"""
    value(T, L, x) -> T

The `Pair` or tuple `x` as the wrapper's struct `T` of the C++ type, which is its bytes.
"""
@inline function value(::Type{T}, L::Type{<:Layout{J,O,S}}, x) where {T,J,O,S}
    sizeof(T) == S || error("internal error: `$T` is not the $S bytes of a C++ `$(_shown(L))`")
    r = _stored(L, x)
    return GC.@preserve r unsafe_load(Ptr{T}(Base.unsafe_convert(Ptr{Cvoid}, r)))
end

"""
    elements(L, x) -> Tuple

The elements of the C++ object whose bytes the struct `x` is, in the order C++ counts them.
"""
@inline function elements(L::Type{<:Layout{J,O,S}}, x::T) where {J,O,S,T}
    sizeof(T) == S || error("internal error: `$T` is not the $S bytes of a C++ `$(_shown(L))`")
    r = Ref(x)
    return GC.@preserve r _get(Ptr{UInt8}(Base.unsafe_convert(Ptr{Cvoid}, r)), L)
end
@inline pair(L::Type{<:Layout}, x) = (t = elements(L, x); t[1] => t[2])

"""
    tuple_value(T, L, x)

What a wrapper passes where C++ takes one BY VALUE: a `Pair` or a tuple as the struct `T`;
anything else as it came, which is what the position took before.
"""
@inline tuple_value(::Type{T}, L::Type{<:Layout}, x) where {T} = _is_value(L, x) ? value(T, L, x) : x

"""
    tuple_arg(L, P, x) -> JITManager.PointerArg

What a wrapper passes where C++ takes one by `const&` or by `&&`: the address of a copy made
from a `Pair`, a tuple or a `Ref` of one, which lasts for the call; anything else as the
position took it before (`JITManager.pointer_arg(P, x)`).
"""
function tuple_arg(L::Type{<:Layout}, ::Type{P}, x) where {P}
    (_is_value(L, x) || _is_ref(L, x)) || return JITManager.pointer_arg(P, x)
    r = _stored(L, x isa Base.RefValue ? x[] : x)
    return JITManager.PointerArg(Base.unsafe_convert(Ptr{Cvoid}, r), r)
end

"""
What a wrapper passes where C++ takes one it writes: `ptr`, the address the call is given;
`keep`, what is behind it; and `target`, the caller's `Ref`, which `written!` sets to what the
call left (`nothing` where the caller passed a C++ object, which the library wrote in place).
"""
struct Out{L}
    ptr::Ptr{Cvoid}
    keep::Any
    target::Union{Nothing,Base.RefValue}
end

"""
    tuple_out(L, P, x) -> Out{L}

What a wrapper passes where C++ takes one by a reference that is not `const`: a copy of what
a `Ref` of a `Pair` or a tuple holds, written back into the `Ref` once the call has returned
(`CxxArrays.written!`). A `Pair` or a tuple itself cannot be written, and is an
`ArgumentError`. Anything else as the position took it before.
"""
function tuple_out(L::Type{<:Layout}, ::Type{P}, x) where {P}
    if _is_ref(L, x)
        r = _stored(L, x[])
        return Out{L}(Base.unsafe_convert(Ptr{Cvoid}, r), r, x)
    end
    _is_value(L, x) && _refuse_out(L, x)
    a = JITManager.pointer_arg(P, x)
    return Out{L}(a.ptr, a.keep, nothing)
end

# The call has returned: the caller's `Ref` holds what the function left, as a value of the
# `Ref`'s own type. One that does not fit raises here, with the `Ref` as it was.
function CxxArrays.written!(o::Out{L}, result) where {L}
    o.target === nothing && return result
    t = GC.@preserve o _get(Ptr{UInt8}(o.ptr), L)
    _write_back!(o.target, t)
    return result
end
_write_back!(r::Base.RefValue{T}, t::Tuple) where {T<:Pair} = (r[] = convert(T, t[1] => t[2]); nothing)
_write_back!(r::Base.RefValue{T}, t::Tuple) where {T<:Tuple} = (r[] = convert(T, t); nothing)
CxxArrays.settle!(::Out) = nothing

"""
    distinct_outputs(xs...) -> nothing

Refuse one `Ref` given at two such positions of one call (`CxxArrays.distinct_outputs`): C++
would see one object at both, and the wrapper passes two copies.
"""
function distinct_outputs(xs...)
    for i in 1:length(xs), j in i+1:length(xs)
        (xs[i] isa Base.RefValue{<:Union{Pair,Tuple}} && xs[i] === xs[j]) &&
            throw(ArgumentError("one `Ref` was given at two parameters the function writes. C++ would see one object at both " *
                                "and a wrapper passes two copies, so the result would be whichever was written back last. " *
                                "Pass two."))
    end
    return nothing
end

"Write the `Pair` or tuple `x` as the C++ object at `p`, once all of it is converted (a member the wrapper has no struct for, `CxxMembers.Packed`)."
function write!(L::Type{<:Layout{J,O,S}}, p::Ptr{Cvoid}, x) where {J,O,S}
    r = _stored(L, x)
    GC.@preserve r Base.unsafe_copyto!(Ptr{UInt8}(p), Ptr{UInt8}(Base.unsafe_convert(Ptr{Cvoid}, r)), S)
    return
end

end # module CxxTuples
