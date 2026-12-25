# CxxViews.jl — a Julia vector where C++ takes a view of elements.
#
# A C++ view (`std::span<const T>`, `std::span<T>`, abseil's `Span<T>`, a library's own)
# is a pointer and a count over memory somebody else has. For the length of a call
# that memory can be a Julia vector's own: the view is made over it by the function
# the build compiled for the type (`OwnershipUnit.ARRAY_PREAMBLE`, an array's
# `arrmake`), which asks the object it made whether `data()` is that memory. Nothing is
# copied, and nothing is ended: a view is trivially destructible, which is part of what
# the build's compiler said of the type.
#
# Generated wrappers name this module. It loads after `CxxArrays`, whose `Shape`
# (what the compiler said about the type, and its two functions) it uses.

module CxxViews

import ..CxxArrays
import ..CxxArrays: Shape

"""
    ViewArg

A view made for one call: `object` holds the C++ object, and `elements` the Julia
vector whose memory it names (the caller's, or a converted copy). Both live as long
as this object, which the wrapper holds across the call.
"""
struct ViewArg
    object::Vector{UInt8}
    elements::AbstractVector
end

# A vector whose elements are one block of memory Julia can write.
const _Block{E} = Union{Vector{E}, Memory{E}, Base.FastContiguousSubArray{E,1,<:Union{Array{E},Memory{E}}}}
_block(::Type{E}, ::Bool, x::_Block{E}) where {E} = true
# A `char` is a byte, whichever sign it has.
_block(::Type{Cchar}, chars::Bool, x::_Block{UInt8}) = chars || Cchar === UInt8
_block(::Type{Cchar}, chars::Bool, x::_Block{Int8}) = chars || Cchar === Int8
_block(::Type, ::Bool, x) = false

@noinline _refuse_writes(::Type{E}, @nospecialize(x)) where {E} =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes a view it writes its elements through. The function " *
                        "writes into the vector it is given, so that has to be a `Vector{$(CxxArrays.twin(E))}`, or a contiguous view " *
                        "of one. Pass `v = Vector{$(CxxArrays.twin(E))}(x)` and read the result from `v`."))
@noinline _refuse_extent(s::Shape, n, extent) =
    throw(ArgumentError("a vector of $n element(s) was given where C++ takes a view of exactly $extent (`$(s.kind.name)`)."))
@noinline _failed(s::Shape, rc, n) =
    error("a C++ `$(s.kind.name)` was not made over $n element(s) (status $rc): the type's constructor did not make a view " *
          "of that memory. The function was not called.")

"""
    view_arg(Vector{E}, shape, writes, chars, extent, x)

What a wrapper makes of `x` where C++ takes a view of elements by value, by `const&` or
by `&&`. A Julia vector becomes a `ViewArg`:

  * a `Vector{E}`, or a contiguous view of one, is viewed where it is, and so is one of the
    Julia type whose bytes `E` is (`CxxArrays.twin`: `ComplexF64`);
  * any other vector is converted to a `Vector{E}` for the call, element by element as an
    array's is (an integer that does not fit is an `InexactError`), except where the
    library writes through the view (`writes`): what it wrote would be lost, so that is an
    `ArgumentError`.

`chars` says the elements are plain `char`s, which bytes of either sign are; `extent` is the
one length the type takes, or -1. Anything else than a vector is returned as it is, and goes
where it always went.

The view is good for the call and no longer: a function that keeps it keeps a pointer
into memory Julia may free.
"""
view_arg(::Type{<:Vector}, s::Shape, writes::Bool, chars::Bool, extent::Int, x) = x
function view_arg(::Type{Vector{E}}, s::Shape, writes::Bool, chars::Bool, extent::Int, x::AbstractVector) where {E}
    CxxArrays._checked(Vector{E}, s)
    v = _block(E, chars, x) || _block(CxxArrays.twin(E), false, x) || (chars && !writes && x isa Base.CodeUnits{UInt8,String}) ? x :
        writes ? _refuse_writes(E, x) : CxxArrays._converted(E, x)
    n = length(v)
    (extent < 0 || n == extent) || _refuse_extent(s, n, extent)
    object = zeros(UInt8, s.kind.size)
    rc = GC.@preserve v object ccall(s.maker, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
                                     pointer(object), Ptr{Cvoid}(pointer(v)), n)
    rc == 0 || _failed(s, rc, n)
    return ViewArg(object, v)
end

"What a by-reference parameter is given: the address of the view `view_arg` made, or anything else as it is."
view_pointer(a::ViewArg) = Ptr{Cvoid}(pointer(a.object))
view_pointer(x) = x

"""
    view_value(T, a)

What a by-value parameter of the wrapper's type `T` is given: the view `view_arg` made, read
as a `T` (the wrapper's struct is the C layout, and a view is its bytes), or anything else as
it is.
"""
function view_value(::Type{T}, a::ViewArg) where {T}
    (isbitstype(T) && sizeof(T) == length(a.object)) || _refuse_value(T, a)
    return GC.@preserve a unsafe_load(Ptr{T}(pointer(a.object)))
end
view_value(::Type{T}, x) where {T} = x

@noinline _refuse_value(@nospecialize(T), a::ViewArg) =
    error("RepliBuild: a C++ view of $(length(a.object)) bytes cannot be passed as `$T`. The wrapper and the library are " *
          "not from the same build: run RepliBuild.build and RepliBuild.wrap again.")

"""
    read_value(J, shape, x) -> J

The elements a view a call returned is over, copied into the Julia vector `J` names: `x` is
the wrapper's struct of the view, whose bytes the view is. The library owns those elements
and nothing says for how long, so they are read at once.
"""
function read_value(::Type{J}, s::Shape, x) where {J}
    (isbits(x) && sizeof(x) == s.kind.size) || _refuse_value_read(s, x)
    r = Ref(x)
    return GC.@preserve r CxxArrays.read(J, s, Base.unsafe_convert(Ptr{Cvoid}, r))
end

@noinline _refuse_value_read(s::Shape, @nospecialize(x)) =
    error("RepliBuild: a `$(typeof(x))` is not the $(s.kind.size) bytes of a C++ `$(s.kind.name)`. The wrapper and the " *
          "library are not from the same build: run RepliBuild.build and RepliBuild.wrap again.")

end # module CxxViews
