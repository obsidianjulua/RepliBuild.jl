# CxxArrays.jl — a Julia vector where C++ takes or returns an array.
#
# A C++ function that takes a `std::vector<T>` wants an object that owns its
# elements, and one that returns a `std::vector<T>` hands back such an object.
# Julia's `Vector{T}` is not one: its memory is Julia's. So the elements are
# COPIED each way, by functions the build compiled into the wrapped library
# for the type (`Builder/OwnershipUnit.jl`, `ARRAY_PREAMBLE`):
#
#     replibuild_own_arrmake_<n>(d, p, len)      construct at d from len elements at p
#     replibuild_own_arrdata_<n>(o, level, out)  where the elements of the object
#                                                at o are, and how many
#
# The type's own constructor builds it and its own `data()` and `size()` say
# where the elements are: nothing here reads a `std::vector`'s layout, so
# libstdc++, libc++ and a library's own array class are the same code.
#
# What the build's compiler said about the type is a `Shape`, one per type in a
# generated wrapper. An array of arrays (`std::vector<std::vector<T>>`) has
# more than one LEVEL: its elements are handed over as one `In` (a pointer and
# a count) per inner array, and read back level by level. A level that is a
# string is a `String` on this side.
#
# The Julia type a wrapper names for an array says all of it: `Vector{Cint}`,
# `Vector{Vector{Point64}}`, `Vector{String}`. Its last element type is the
# LEAF, plain bits of the size the compiler stated.
#
# Generated wrappers name this module. It loads after `CxxObjects`, whose
# storage (`Owned`) and by-value argument (`Passed`) it uses.

module CxxArrays

import Libdl
import ..CxxObjects
import ..CxxObjects: Kind, Owned, Passed
import ..JITManager

"""
The convention of the two functions a `Shape` names (`OwnershipUnit.ARRAY_VERSION`,
which is this number): what `arrmake` and `arrdata` take, and what a level of
arrays is handed over as (`In`).
"""
const CONVENTION = 1

"The conventions this runtime serves. A wrapper is generated only for metadata of one of them (`GeneratorCpp._array_plan`)."
const SERVED = 1:1

"What a level's elements are handed over as, and given back as: where they are and how many (`arr_in` in the unit)."
struct In
    p::Ptr{Cvoid}
    n::Csize_t
end

"""
    Shape(kind, version, depth, strides, text, leaf_size, make_symbol, data_symbol, library)

One array type of a wrapped library, as the build's compiler described it (the
metadata's `ownership`, `arrays`): its ownership `kind` (size, and the function
that ends one), how many levels of arrays it is (`depth`), the size of an
object of each level under the first (`strides`), whether its last level is a
string (`text`), the size of a leaf, and the two functions the build compiled
for it. Their addresses are found in `library` at first use (`resolve!`),
never when the wrapper is written or precompiled.
"""
mutable struct Shape
    const kind::Kind
    const version::Int
    const depth::Int
    const strides::Vector{Int}
    const text::Bool
    const leaf_size::Int
    const make_symbol::String
    const data_symbol::String
    const library::String
    maker::Ptr{Cvoid}
    reader::Ptr{Cvoid}
    process::UInt
    Shape(kind::Kind, version, depth, strides, text, leaf_size, make_symbol, data_symbol, library) =
        new(kind, Int(version), Int(depth), Int[Int(s) for s in strides], Bool(text), Int(leaf_size),
            String(make_symbol), String(data_symbol), String(library), C_NULL, C_NULL, UInt(0))
end

const _LOCK = ReentrantLock()

"""
    resolve!(shape) -> shape

Find `shape`'s two functions, and its kind's three, in its library, once per
process. A library built before the wrapper asked for them is an error that
says to build again.
"""
function resolve!(s::Shape)
    s.process == CxxObjects._PROCESS[] && return s
    lock(_LOCK) do
        s.process == CxxObjects._PROCESS[] && return
        CxxObjects.resolve!(s.kind, s.library)
        handle = Libdl.dlopen(s.library)
        find(sym) = begin
            p = Libdl.dlsym(handle, Symbol(sym); throw_error = false)
            p === nothing && error("RepliBuild: `$(s.library)` has no `$sym`, the function its wrapper builds or reads a " *
                                   "C++ `$(s.kind.name)` with. The wrapper and the library are not from the same " *
                                   "build: run RepliBuild.build and RepliBuild.wrap again.")
            Ptr{Cvoid}(p)
        end
        s.maker = find(s.make_symbol)
        s.reader = find(s.data_symbol)
        s.process = CxxObjects._PROCESS[]
    end
    return s
end

# ── The Julia type of an array ───────────────────────────────────────────────

# A level: an array of what follows, or a string.
_is_level(::Type{<:Vector}) = true
_is_level(::Type{String}) = true
_is_level(::Type) = false

_depth(::Type{Vector{E}}) where {E} = _is_level(E) ? 1 + _depth(E) : 1
_depth(::Type{String}) = 1
_leaf(::Type{Vector{E}}) where {E} = _is_level(E) ? _leaf(E) : E
_leaf(::Type{String}) = UInt8
_ends_in_text(::Type{Vector{E}}) where {E} = _is_level(E) && _ends_in_text(E)
_ends_in_text(::Type{String}) = true

@noinline _refuse_shape(@nospecialize(J), s::Shape) =
    error("RepliBuild: the wrapper passes a C++ `$(s.kind.name)` as `$J`, and the library says it is $(s.depth) " *
          "level(s) of arrays over $(s.text ? "text" : "elements of $(s.leaf_size) byte(s)"). The wrapper and the " *
          "library are not from the same build: run RepliBuild.build and RepliBuild.wrap again.")

# `J` is what `shape` describes: as many levels, a leaf of plain bits of the
# size the compiler stated, text where it said text.
function _checked(::Type{J}, s::Shape) where {J}
    L = _leaf(J)
    (_depth(J) == s.depth && isbitstype(L) && sizeof(L) == s.leaf_size && _ends_in_text(J) == s.text &&
     length(s.strides) == s.depth - 1) || _refuse_shape(J, s)
    return resolve!(s)
end

# ── A Julia vector given where C++ takes an array ────────────────────────────

"""
    is_object(x) -> Bool

Whether the `AbstractVector` `x` is itself a C++ object, passed as it is and
never copied element by element: the STL wrapper's `CppVector`, which is a
`std::vector`. Any other `AbstractVector` is elements.
"""
is_object(x) = false

_elements(x) = x isa AbstractVector && !is_object(x)

@noinline _refuse_elements(@nospecialize(J), @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes an array whose elements are passed as `$J`: " *
                        (J === String ? "a string goes there." : "a vector goes there.")))

@noinline _build_failed(s::Shape, rc, n) =
    error(rc == 1 ? "building a C++ `$(s.kind.name)` from $n element(s) threw a C++ exception (out of memory, or more " *
                    "elements than the type holds); nothing was built and the function was not called." :
                    "a C++ `$(s.kind.name)` was not built from $n element(s) (status $rc): the type's constructor did " *
                    "not make an array of them. Nothing was built and the function was not called.")

# One element as the leaf type `E`: what `convert` gives, so an integer that
# does not fit is an `InexactError` as it is for a scalar parameter. An
# enumerator is its integer, as a scalar parameter takes one.
_element(::Type{E}, e) where {E} = convert(E, e)::E
_element(::Type{E}, e::Base.Enum) where {E<:Integer} = E(e)::E
# ...and where the element is an enum, an integer is the enumerator of that value.
_element(::Type{E}, e::Integer) where {E<:Base.Enum} = E(e)::E
# A tuple for a fixed array (`std::array<double, 2>` is `NTuple{2, Cdouble}`):
# each of its elements as the element type (`fixed_tuple`).
_element(::Type{T}, e::Tuple) where {T<:Tuple} = fixed_tuple(T, e)

function _converted(::Type{E}, x) where {E}
    v = Vector{E}(undef, length(x))
    i = 0
    for e in x
        i += 1
        @inbounds v[i] = _element(E, e)
    end
    return v
end

"""
    twin(T) -> Type

The Julia type whose bytes a wrapper's struct `T` also is, where the build's compiler
says so: `ComplexF64` for a `std::complex<double>`, the tuple for a `std::array`. A
wrapper has a method for each such struct, beside the conversions both ways. `T`
itself for any other type.
"""
twin(::Type{T}) where {T} = T

# What the builder is given for `x`, as elements of `J`: where they are and
# how many. Everything the pointer leads to is pushed to `keep`, which the
# caller preserves across the call. A leaf vector of the right element type is
# passed where it is, and so is one of its `twin`; any other is converted first, element by element
# (`_element`: an element that does not fit is the conversion's error).
function _lower!(keep::Vector{Any}, ::Type{Vector{E}}, x) where {E}
    x isa AbstractVector || _refuse_elements(Vector{E}, x)
    if _is_level(E)
        n = length(x)
        ins = Vector{In}(undef, n)
        i = 0
        for xi in x
            i += 1
            (p, m) = _lower!(keep, E, xi)
            @inbounds ins[i] = In(p, m)
        end
        push!(keep, ins)
        return (Ptr{Cvoid}(pointer(ins)), n)
    end
    v = x isa Union{Vector{E},Vector{twin(E)}} ? x : _converted(E, x)
    push!(keep, v)
    return (Ptr{Cvoid}(pointer(v)), length(v))
end
function _lower!(keep::Vector{Any}, ::Type{String}, x)
    x isa AbstractString || _refuse_elements(String, x)
    s = x isa String ? x : String(x)::String
    push!(keep, s)
    return (Ptr{Cvoid}(pointer(s)), sizeof(s))
end

# The C++ object built from the Julia vector `x`, in storage of its own.
# `CxxObjects.settle!` ends it after the call. It is born like any object
# Julia holds, so that one a wrapper never settles (an argument after it was
# refused before the call was made) is ended when Julia collects it.
function _built(::Type{J}, ::Type{T}, s::Shape, x) where {J,T}
    _checked(J, s)
    keep = Any[]
    (p, n) = _lower!(keep, J, x)
    o = CxxObjects.slot(T, s.kind, s.library)
    rc = GC.@preserve keep o ccall(s.maker, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), pointer_from_objref(o), p, n)
    rc == 0 || _build_failed(s, rc, n)
    CxxObjects.born!(o)
    return Passed{T}(pointer_from_objref(o), o, o, nothing)
end

"""
    array_arg(J, T, shape, P, by_value, x) -> CxxObjects.Passed{T}

What a wrapper passes where C++ takes an array by value, by `const&` or by
`&&`, for the Julia argument `x`:

  * a Julia vector (any `AbstractVector` that is not itself a C++ object,
    `is_object`; or a `Ref` of one): a C++ object of `shape`, built by the
    function the build compiled for the type from a copy of `x`'s elements.
    C++ owns its storage, so the copy is the point; `CxxObjects.settle!` ends
    it after the call. `J` is the Julia type the elements are passed as
    (`Vector{Cint}`, `Vector{Vector{Point64}}`, `Vector{String}`): a vector of
    another element type is converted to it first, and an element that does
    not fit is the conversion's error, before any C++ runs;
  * anything else, as the position took it before: by value what
    `CxxObjects.byvalue` takes (an object Julia holds, which C++ copies; a
    `CppVector`; a pointer), by reference what `JITManager.pointer_arg(P, x)`
    takes.

`T` is the Julia type the object's bytes have (`NTuple{24, UInt8}`).
"""
function array_arg(::Type{J}, ::Type{T}, s::Shape, ::Type{P}, by_value::Bool, x) where {J,T,P}
    _elements(x) && return _built(J, T, s, x)
    (x isa Base.RefValue && _elements(x[])) && return _built(J, T, s, x[])
    by_value && return CxxObjects.byvalue(T, s.kind, s.library, x)
    a = JITManager.pointer_arg(P, x)
    return Passed{T}(a.ptr, a.keep, nothing, nothing)
end

# ── A Julia vector the library writes: an out-parameter ──────────────────────
#
# A function that takes `std::vector<T>&` reads the caller's vector, changes
# it, or fills it. C++ gets a vector of its own built from the Julia vector's
# elements; when the call has returned, what C++ left in it is written back:
# the Julia vector is resized and overwritten. A call that throws writes
# nothing back.

"""
    InOut{T,J}

One argument for an out-parameter (a reference to an array that is not
`const`): `ptr`, what the call is given; `keep`, what holds the storage behind
it; `temp`, the C++ object built from the caller's Julia vector, which
`settle!` ends after the call; `target`, that Julia vector, which `written!`
overwrites with what the call left in `temp` (`nothing` where the caller
passed a C++ object, which the library wrote in place); and the array's
`shape`. `J` is the Julia type the elements cross as.
"""
struct InOut{T,J}
    ptr::Ptr{Cvoid}
    keep::Any
    temp::Union{Nothing,Owned{T}}
    target::Union{Nothing,Vector}
    shape::Shape
end

@noinline _refuse_out(@nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes an array it writes (a reference that is not " *
                        "`const`). What the function leaves there is written back into the Julia vector, which has " *
                        "to be a `Vector`: one Julia can resize. Pass `collect(x)` and read the result from that."))

"""
    array_inout(J, T, shape, P, x) -> InOut{T,J}

What a wrapper passes where C++ takes an array by a reference that is not
`const`, for the Julia argument `x`:

  * a `Vector` (or a `Ref` of one): a C++ object of `shape` built from a copy
    of its elements, as `array_arg` builds one. After the call `written!`
    overwrites the `Vector` with what the function left, and `settle!` ends
    the C++ object;
  * any other vector of elements (a range, a view, a `Tuple` is none) is an
    `ArgumentError`: the result could not be written back into it;
  * anything else, as the position took it before (`JITManager.pointer_arg(P,
    x)`: an object Julia holds, a `CppVector`, a pointer): the library writes
    that object where it is, and nothing is copied.
"""
function array_inout(::Type{J}, ::Type{T}, s::Shape, ::Type{P}, x) where {J,T,P}
    x isa Vector && return _inout(J, T, s, x)
    (x isa Base.RefValue && x[] isa Vector) && return _inout(J, T, s, x[])
    (_elements(x) || (x isa Base.RefValue && _elements(x[]))) && _refuse_out(x isa Base.RefValue ? x[] : x)
    a = JITManager.pointer_arg(P, x)
    return InOut{T,J}(a.ptr, a.keep, nothing, nothing, s)
end
function _inout(::Type{J}, ::Type{T}, s::Shape, x::Vector) where {J,T}
    b = _built(J, T, s, x)
    return InOut{T,J}(b.ptr, b.keep, b.temp, x, s)
end

"""
    written!(a::InOut, result) -> result

The call has returned: overwrite the caller's Julia vector with what the
function left in the C++ one, and pass the call's `result` on. A wrapper
writes `written!(a, <the call>)`, so this runs only when the call returned; a
call that throws leaves the Julia vector as it was.

The vector is resized to what C++ holds. A vector of the elements' own type is
written directly; one of another element type gets each element converted to
its own (`convert`), and when one does not convert, that error is raised with
the vector untouched, after the C++ function has run.
"""
function written!(a::InOut{T,J}, result) where {T,J}
    x = a.target
    x === nothing && return result
    GC.@preserve a _write_back!(x, J, a.shape, a.ptr)
    return result
end

# A leaf vector of the elements' own type: resized, and the elements copied in.
function _write_back!(x::Vector{E}, ::Type{Vector{E}}, s::Shape, p::Ptr{Cvoid}) where {E}
    if _is_level(E)
        new = read(Vector{E}, s, p)
        resize!(x, length(new))
        copyto!(x, new)
        return x
    end
    _checked(Vector{E}, s)
    d = _at(s, p, 0, Ref(In(C_NULL, 0)))
    n = Int(d.n)
    resize!(x, n)
    n > 0 && GC.@preserve x unsafe_copyto!(pointer(x), Ptr{E}(d.p), n)
    return x
end
# Any other `Vector`: the result converted to its type first, so that an
# element that does not convert leaves it untouched.
function _write_back!(x::Vector, ::Type{J}, s::Shape, p::Ptr{Cvoid}) where {J}
    new = _as_vector(typeof(x), read(J, s, p))
    resize!(x, length(new))
    copyto!(x, new)
    return x
end

_as_vector(::Type{V}, v::Vector) where {V<:Vector} = convert(V, v)::V
# (Enumerators into a vector of integers: Base converts an enum by its constructor.)
_as_vector(::Type{Vector{T}}, v::Vector{<:Base.Enum}) where {T<:Integer} = T[T(e) for e in v]

"""
    settle!(a::InOut) -> nothing

After the call, whether it returned or threw: end the C++ object built for it.
Nothing for an object the caller passed.
"""
settle!(a::InOut) = (a.temp === nothing || CxxObjects.release!(a.temp); nothing)

_out_target(x) = x isa Vector ? x : (x isa Base.RefValue && x[] isa Vector) ? x[] : nothing

"""
    distinct_outputs(xs...) -> nothing

Refuse one Julia `Vector` given at two out-parameters of one call. C++ would
see one object at both; a wrapper builds two, and which result the Julia
vector ended with would be the wrapper's choice. An `ArgumentError`, before
anything is built. (The same vector at a `const&` and at an out-parameter is
fine: the function reads a copy made before the call.)
"""
function distinct_outputs(xs...)
    for i in 1:length(xs), j in i+1:length(xs)
        (a, b) = (_out_target(xs[i]), _out_target(xs[j]))
        (a !== nothing && a === b) &&
            throw(ArgumentError("one Julia vector was given at two parameters the function writes. C++ would see one " *
                                "object at both and a wrapper passes two copies, so the result would be whichever " *
                                "was written back last. Pass two vectors, or one C++ object (from a `_held` function) " *
                                "where one object is meant."))
    end
    return nothing
end

# ── A Julia tuple where C++ takes a fixed array ──────────────────────────────
#
# A `std::array<T, N>` of plain data is N elements of T and nothing else (the
# build's compiler says so: `OwnershipUnit.FIXED_PREAMBLE`), which is what an
# `NTuple{N, T}` is in memory. So a tuple goes where one is taken: by value its
# bytes, by reference the address of a copy, and where the function writes it,
# the address of a `Ref` of exactly that tuple type, which it writes in place.
# Nothing is built and nothing is ended.
#
# A `std::complex<double>` is the same case with a number for the tuple: `T` below is
# then `ComplexF64`.

const _Fixed = Union{Tuple,Complex}
_family(::Type{<:Tuple}) = Tuple
_family(::Type{<:Complex}) = Complex

@noinline _refuse_count(@nospecialize(T), @nospecialize(x)) =
    throw(ArgumentError("a tuple of $(length(x)) element(s) was given where C++ takes a fixed array of " *
                        "$(fieldcount(T)), passed as `$T`."))

"""
    fixed_tuple(T, x) -> T

The tuple `x` as the fixed array's Julia type `T` (`NTuple{2, Cdouble}`,
`NTuple{3, NTuple{3, Cdouble}}`): each element converted as an array's element
is (`_element`: an integer that does not fit is an `InexactError`, an
enumerator is its integer), a tuple inside it the same way. A tuple of another
length is an `ArgumentError`. Anything else is `convert`ed, which the wrapper
defines for its own struct of the same array (`Base.convert` beside the
struct).
"""
function fixed_tuple(::Type{NTuple{N,E}}, x::Tuple) where {N,E}
    length(x) == N || _refuse_count(NTuple{N,E}, x)
    return ntuple(i -> _element(E, x[i]), Val(N))::NTuple{N,E}
end
fixed_tuple(::Type{T}, x) where {T<:_Fixed} = convert(T, x)::T

"""
    fixed_value(T, x)

What a wrapper passes where C++ takes a fixed array BY VALUE, for `x`: a tuple
(or a `Ref` of one) as `T` (`fixed_tuple`), whose bytes the array is; anything
else as it came, which is what the position took before (the wrapper's struct
of the array).
"""
fixed_value(::Type{T}, x::Tuple) where {T<:Tuple} = fixed_tuple(T, x)
fixed_value(::Type{T}, x::Base.RefValue{<:Tuple}) where {T<:Tuple} = fixed_tuple(T, x[])
fixed_value(::Type{T}, x::Complex) where {T<:Complex} = fixed_tuple(T, x)
fixed_value(::Type{T}, x) where {T<:_Fixed} = x

"""
    fixed_arg(T, P, x) -> JITManager.PointerArg

What a wrapper passes where C++ takes a fixed array by `const&` or by `&&`, for
`x`: a tuple as `T` (`fixed_tuple`), in storage of its own for the length of
the call, by its address; a `Ref` of exactly `T` by its own address; a `Ref`
of another tuple, converted, by the address of the copy; anything else as the
position took it before (`JITManager.pointer_arg(P, x)`).
"""
function fixed_arg(::Type{T}, ::Type{P}, x) where {T<:_Fixed,P}
    F = _family(T)
    if x isa F || (x isa Base.RefValue{<:F} && !(x isa Base.RefValue{T}))
        r = Ref{T}(fixed_tuple(T, x isa F ? x : x[]))
        return JITManager.PointerArg(Base.unsafe_convert(Ptr{Cvoid}, r), r)
    end
    x isa Base.RefValue{T} && return JITManager.PointerArg(Base.unsafe_convert(Ptr{Cvoid}, x), x)
    return JITManager.pointer_arg(P, x)
end

@noinline _refuse_fixed_out(@nospecialize(T), @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes a fixed array it writes (a reference that is " *
                        "not `const`). It writes the elements where they are, so pass a `Ref{$T}`, which holds " *
                        "exactly them, and read it after the call: `r = Ref{$T}(…); f(r); r[]`."))
@noinline _refuse_fixed_out(@nospecialize(T::Type{<:Complex}), @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes a complex number it writes (a reference that is " *
                        "not `const`). Pass a `Ref{$T}`, and read it after the call: `r = Ref{$T}(…); f(r); r[]`."))

"""
    fixed_out(T, P, x) -> JITManager.PointerArg

What a wrapper passes where C++ takes a fixed array by a reference that is not
`const`, which the function may write: a `Ref` of exactly `T`, by its address,
so that what the function writes is in it when the call returns. A tuple, or a
`Ref` of another tuple type, is an `ArgumentError` naming the `Ref` to pass: a
tuple cannot be written, and the function would write another type's bytes.
Anything else as the position took it before (`JITManager.pointer_arg(P, x)`).
"""
function fixed_out(::Type{T}, ::Type{P}, x) where {T<:_Fixed,P}
    x isa Base.RefValue{T} && return JITManager.PointerArg(Base.unsafe_convert(Ptr{Cvoid}, x), x)
    F = _family(T)
    (x isa F || x isa Base.RefValue{<:F}) && _refuse_fixed_out(T, x)
    return JITManager.pointer_arg(P, x)
end

# ── A Julia vector or tuple where C++ takes a list of initial values ─────────
#
# C++ writes `f({a, b, c})` for a function that takes a `std::initializer_list<T>`:
# the compiler makes an array of `T` that lasts for the call and hands over a
# small object naming it. A wrapper does the same: the elements go into a block
# Julia holds for the call, and the object is made over it by the function the
# build compiled for the type (`OwnershipUnit.LIST_PREAMBLE`):
#
#     replibuild_own_listmake_<n>(d, p, len)    make at d a list of the len elements at p
#
# which asks the object it made what it holds. Nothing here knows the layout.
#
# The elements are the values themselves where C++ copies one by its bytes;
# strings built from Julia strings; or copies made by the type's own copy
# constructor. Each one built is ended once, after the call, or at once when a
# later one cannot be made.

"""
The convention of the function a `List` names (`OwnershipUnit.LIST_VERSION`,
which is this number): what `listmake` takes and answers.
"""
const LIST_CONVENTION = 1

"The conventions this runtime serves. A wrapper is generated only for metadata of one of them (`GeneratorCpp._list_plan`)."
const LIST_SERVED = 1:1

"""
    List(name, version, size, elem_size, elem, text_symbol, make_symbol, library)

One type of a list of initial values of a wrapped library, as the build's
compiler described it (the metadata's `ownership`, `lists`): its C++ `name`, the
object's `size`, the size of an element, and the function that makes one.
`elem` is the element's ownership kind where each element is an object that is
built and ended (a string, a `std::shared_ptr`), `nothing` where it is its
bytes, the inner list's own `List` where the elements are lists themselves, and
the element's `CxxContainers.Shape` where each is built from a Julia value (a
`std::pair`);
`text_symbol` the function that builds one from characters where the
elements are strings, else empty. Addresses are found in `library` at first use
(`resolve!`), never when the wrapper is written or precompiled.
"""
mutable struct List
    const name::String
    const version::Int
    const size::Int
    const elem_size::Int
    const elem::Any                  # `nothing`, a `Kind`, a `List`, or a container's shape (`CxxContainers`)
    const text_symbol::String
    const make_symbol::String
    const library::String
    maker::Ptr{Cvoid}
    texter::Ptr{Cvoid}
    process::UInt
    List(name, version, size, elem_size, elem, text_symbol, make_symbol, library) =
        new(String(name), Int(version), Int(size), Int(elem_size), elem, String(text_symbol), String(make_symbol),
            String(library), C_NULL, C_NULL, UInt(0))
end

# What an element that is built is ended by, and how its functions are found.
# (`CxxContainers`, which loads after this module, adds its `Shape`.)
_element_kind(k) = k
_resolve_element!(::Nothing, library) = nothing
_resolve_element!(k::Kind, library) = CxxObjects.resolve!(k, library)
_resolve_element!(l::List, library) = resolve!(l)

"""
    resolve!(list) -> list

Find `list`'s functions, and its element kind's three, in its library, once per
process. A library built before the wrapper asked for them is an error that
says to build again.
"""
function resolve!(l::List)
    l.process == CxxObjects._PROCESS[] && return l
    lock(_LOCK) do
        l.process == CxxObjects._PROCESS[] && return
        _resolve_element!(l.elem, l.library)
        handle = Libdl.dlopen(l.library)
        find(sym) = begin
            p = Libdl.dlsym(handle, Symbol(sym); throw_error = false)
            p === nothing && error("RepliBuild: `$(l.library)` has no `$sym`, a function its wrapper makes a C++ " *
                                   "`$(l.name)` with. The wrapper and the library are not from the same build: run " *
                                   "RepliBuild.build and RepliBuild.wrap again.")
            Ptr{Cvoid}(p)
        end
        l.maker = find(l.make_symbol)
        l.texter = isempty(l.text_symbol) ? C_NULL : find(l.text_symbol)
        l.process = CxxObjects._PROCESS[]
    end
    return l
end

"""
    ListArg

A list of initial values made for one call: `object` holds the C++ list, and
`elements` the block it names, a `Vector` of plain elements or the bytes of
objects. `built` is how many objects in the block are to be ended, and `spend`
the caller's objects given with `move`. Both blocks live as long as this
object, which the wrapper holds across the call and ends after it
(`list_end!`); one no call was made with is ended when Julia collects it.
A list of lists holds the lists in its block in `inner`: each one's words are
in the block, and its own elements live, and end, with it.
"""
mutable struct ListArg
    const list::List
    const object::Vector{UInt8}
    const elements::Vector
    const spend::Vector{Any}
    const inner::Vector{ListArg}
    built::Int
end

@noinline _refuse_list_type(@nospecialize(E), l::List) =
    error("RepliBuild: the wrapper passes the elements of a C++ `$(l.name)` as `$E`, and the library says each is " *
          "$(l.elem_size) byte(s). The wrapper and the library are not from the same build: run RepliBuild.build and " *
          "RepliBuild.wrap again.")
@noinline _refuse_text_element(l::List, @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given as an element of a C++ `$(l.name)`, whose elements are strings: " *
                        "a Julia string goes there."))
@noinline _refuse_inner(l::List, @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given as an element of a C++ `$(l.name)`, whose elements are lists " *
                        "themselves: a vector or a tuple goes there."))
@noinline _text_failed(l::List, rc) =
    error("building an element of a C++ `$(l.name)` from a Julia string $(rc == 1 ? "threw a C++ exception" : "failed (status $rc)"); " *
          "the function was not called.")
@noinline _list_failed(l::List, rc, n) =
    error("a C++ `$(l.name)` was not made over $n element(s) (status $rc): neither way of writing its two words gave a " *
          "list that names those elements. The function was not called.")
@noinline _refuse_length(n, i) =
    throw(DimensionMismatch("a collection that said it holds $n element(s) gave $i"))

# One element of `list`, built at `p`; the caller's object to spend, or `nothing`.
_build_element!(::Type{E}, l::List, p::Ptr{Cvoid}, x) where {E} = _build_element!(E, l.elem, p, x)
_build_element!(::Type{E}, k::Kind, p::Ptr{Cvoid}, x) where {E} = CxxObjects.copy_into!(E, k, p, x)
# Whether `elem` builds an element from a Julia value of the type `E` names.
_is_built_from(elem, ::Type) = false
function _build_element!(::Type{String}, l::List, p::Ptr{Cvoid}, x)
    x isa AbstractString || _refuse_text_element(l, x)
    s = String(x)
    rc = GC.@preserve s ccall(l.texter, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t), p, pointer(s), sizeof(s))
    rc == 0 || _text_failed(l, rc)
    return nothing
end

# End the objects built in the block, last first, as C++ ends an array's. Also
# the finalizer, so it must not throw and must not switch tasks.
function _end_elements!(a::ListArg)
    while !isempty(a.inner)
        _end_elements!(pop!(a.inner))
    end
    k = _element_kind(a.list.elem)
    (k isa Kind && k.ends) || (a.built = 0; return nothing)
    while a.built > 0
        a.built -= 1
        GC.@preserve a ccall(k.ender, Cvoid, (Ptr{Cvoid},), pointer(a.elements) + a.built * a.list.elem_size)
    end
    return nothing
end

"""
    list_arg(E, list, x)

What a wrapper makes of `x` where C++ takes a list of initial values by value,
by `const&` or by `&&`. A Julia vector or tuple becomes a `ListArg`: each
element as `E`, in a block of its own.

  * Plain elements are converted as an array's are (`_element`: an integer that
    does not fit is an `InexactError`, an enumerator is its integer).
  * `E === String`: a C++ string built from each Julia string.
  * `E === Vector{F}`: a list of lists. Each element is a vector or a tuple,
    of any length, made into a list of `F` the same way; what the block holds
    is that list's words.
  * Any other object: a copy made by the type's copy constructor from what a
    by-value parameter of it takes (`CxxObjects.copy_into!`). The caller's
    objects stay the caller's, except one given with `move`.

When an element cannot be made, the ones already built are ended and its error
is thrown: no C++ function ran. Anything else is returned as it is, and goes
where it always went.

The block is good for the call and no longer, as in C++: a function that keeps
the list keeps the address of elements that are gone.
"""
list_arg(::Type{E}, l::List, x) where {E} = x
function list_arg(::Type{E}, l::List, x::Union{AbstractVector,Tuple}) where {E}
    resolve!(l)
    n = length(x)
    k = l.elem
    k isa List && return _nested_list(E, l, k, x, n)
    _is_built_from(k, E) || (E === String ? (k !== nothing && l.texter != C_NULL) :
                    (isbitstype(E) && sizeof(E) == l.elem_size)) || _refuse_list_type(E, l)
    k = _element_kind(k)
    k === nothing || k.size == l.elem_size || _refuse_list_type(E, l)
    block = k === nothing ? Vector{E}(undef, n) : Vector{UInt8}(undef, n * l.elem_size)
    a = ListArg(l, zeros(UInt8, l.size), block, Any[], ListArg[], 0)
    if k === nothing
        i = 0
        for e in x
            i += 1
            i <= n || _refuse_length(n, i)
            block[i] = _element(E, e)
        end
        i == n || _refuse_length(n, i)
    else
        k.ends && finalizer(_end_elements!, a)
        try
            i = 0
            for e in x
                i += 1
                i <= n || _refuse_length(n, i)
                s = GC.@preserve a _build_element!(E, l, Ptr{Cvoid}(pointer(block) + (i - 1) * l.elem_size), e)
                a.built = i
                s === nothing || push!(a.spend, s)
            end
            i == n || _refuse_length(n, i)
        catch
            _end_elements!(a)
            rethrow()
        end
    end
    return _made!(a, n)
end

# The list object, made over the block that is filled.
function _made!(a::ListArg, n::Int)
    l = a.list
    rc = GC.@preserve a ccall(l.maker, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
                              pointer(a.object), Ptr{Cvoid}(pointer(a.elements)), n)
    if rc != 0
        _end_elements!(a)
        _list_failed(l, rc, n)
    end
    return a
end

# A list of lists: each element made into a list of its own, whose words are
# what the block holds. A made list is two words of plain data (the build's
# compiler said so), so its bytes are the element.
_nested_list(::Type{E}, l::List, ::List, x, ::Int) where {E} = _refuse_list_type(E, l)
function _nested_list(::Type{Vector{F}}, l::List, k::List, x, n::Int) where {F}
    k.size == l.elem_size || _refuse_list_type(Vector{F}, l)
    a = ListArg(l, zeros(UInt8, l.size), Vector{UInt8}(undef, n * k.size), Any[], ListArg[], 0)
    try
        for e in x
            (e isa AbstractVector || e isa Tuple) || _refuse_inner(l, e)
            i = length(a.inner) + 1
            i <= n || _refuse_length(n, i)
            push!(a.inner, list_arg(F, k, e))
            copyto!(a.elements, (i - 1) * k.size + 1, a.inner[i].object, 1, k.size)
        end
        length(a.inner) == n || _refuse_length(n, length(a.inner))
    catch
        _end_elements!(a)
        rethrow()
    end
    return _made!(a, n)
end

"What a by-reference parameter is given: the address of the list `list_arg` made, or anything else as it is."
list_pointer(a::ListArg) = Ptr{Cvoid}(pointer(a.object))
list_pointer(x) = x

"""
    list_value(T, a)

What a by-value parameter of the wrapper's type `T` is given: the list
`list_arg` made, read as a `T` (the wrapper's struct is the C layout, and a list
is its bytes), or anything else as it is.
"""
function list_value(::Type{T}, a::ListArg) where {T}
    (isbitstype(T) && sizeof(T) == length(a.object)) || _refuse_list_value(T, a.list)
    return GC.@preserve a unsafe_load(Ptr{T}(pointer(a.object)))
end
list_value(::Type{T}, x) where {T} = x

@noinline _refuse_list_value(@nospecialize(T), l::List) =
    error("RepliBuild: a C++ `$(l.name)` of $(l.size) bytes cannot be passed as `$T`. The wrapper and the library are " *
          "not from the same build: run RepliBuild.build and RepliBuild.wrap again.")

"""
    list_end!(a) -> nothing

After the call, whether it returned or threw: end every element built for it,
and what is left of each object given with `move`. Nothing for a value that
passed through.
"""
function list_end!(a::ListArg)
    while !isempty(a.inner)
        list_end!(pop!(a.inner))
    end
    _end_elements!(a)
    while !isempty(a.spend)
        CxxObjects._spend(pop!(a.spend))
    end
    return nothing
end
list_end!(x) = nothing

# ── A Julia vector read from a C++ array ─────────────────────────────────────

@noinline _read_failed(s::Shape, rc, level) =
    error("RepliBuild: `$(s.data_symbol)` gave no elements for a C++ `$(s.kind.name)` at level $level (status $rc). " *
          "The wrapper and the library are not from the same build: run RepliBuild.build and RepliBuild.wrap again.")

@inline function _at(s::Shape, obj::Ptr{Cvoid}, level::Int, out::Base.RefValue{In})
    rc = ccall(s.reader, Cint, (Ptr{Cvoid}, Csize_t, Ptr{In}), obj, level, out)
    rc == 0 || _read_failed(s, rc, level)
    return out[]
end

function _read(::Type{Vector{E}}, s::Shape, obj::Ptr{Cvoid}, level::Int, out::Base.RefValue{In}) where {E}
    d = _at(s, obj, level, out)
    n = Int(d.n)
    v = Vector{E}(undef, n)
    if _is_level(E)
        stride = s.strides[level + 1]
        for i in 1:n
            @inbounds v[i] = _read(E, s, d.p + (i - 1) * stride, level + 1, out)
        end
    elseif n > 0
        GC.@preserve v unsafe_copyto!(pointer(v), Ptr{E}(d.p), n)
    end
    return v
end
function _read(::Type{String}, s::Shape, obj::Ptr{Cvoid}, level::Int, out::Base.RefValue{In})
    d = _at(s, obj, level, out)
    return d.n == 0 ? "" : unsafe_string(Ptr{UInt8}(d.p), d.n)
end

"""
    read(J, shape, p) -> J

The elements of the C++ array at `p`, copied into the Julia value `J` names
(`Vector{Cint}`, `Vector{Vector{Point64}}`, `Vector{String}`): where they are
and how many is asked of the object, level by level, through the function the
build compiled for the type. The object is left as it is; the copy is Julia's,
and no later change to the object reaches it.
"""
function read(::Type{J}, s::Shape, p::Ptr) where {J}
    p == C_NULL && throw(ArgumentError("a null pointer was given where a C++ `$(s.kind.name)` is read."))
    _checked(J, s)
    return _read(J, s, Ptr{Cvoid}(p), 0, Ref(In(C_NULL, 0)))
end

"""
    take!(J, shape, slot) -> J

The end of a wrapper call returning an array by value: the C++ object is in
`slot` (`CxxObjects.slot`), where the callee built it. Its elements are copied
into a `J`, and its destructor runs, even when the read throws. The Julia
value is all that outlives the call.
"""
function take!(::Type{J}, s::Shape, o::Owned) where {J}
    CxxObjects.live!(o)
    try
        return GC.@preserve o read(J, s, Ptr{Cvoid}(pointer_from_objref(o)))
    finally
        CxxObjects.release!(o)
    end
end

end # module CxxArrays
