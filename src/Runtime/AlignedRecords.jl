"""
    RepliBuild.AlignedRecords

What a generated wrapper gives a C or C++ record whose alignment Julia's
placement does not give: a check on every address of one that Julia code
passes to the library, and, above 16 bytes, storage at that alignment where
Julia code asks for storage (`Ref`).

No storage Julia makes is aligned past 16 bytes. A type can claim more (a
tuple of `VecElement`s claims its size), and Julia then lays out fields at that
alignment, but the objects it allocates (a `Ref`, an array, a struct holding
one) start at 16 at most, on the heap and on the stack. xxHash's
`XXH3_state_s` is aligned to 64, and the library stores to it with aligned
vector instructions: a struct holding one at 8 bytes past a multiple of 16 is
a segmentation fault in `XXH3_64bits_reset` (the Hub's xxhash, 2026-12-10).
A `Ref` of one worked because it happened to land on 16.

So the wrapper keeps the record's Julia struct (it is the C layout in size and
offsets, and a value of it is read like any other), and declares it with
[`@over_aligned`](@ref), which adds:

  * `Ref(x)`, `Ref{T}()` and `Ref{T}(x)` are an [`AlignedRef`](@ref): storage
    this module allocates and aligns. That is what a Julia caller holds when
    the library does not allocate the record itself.
  * every address of a `T` given to a function as `Ptr{T}` or `Ref{T}`, from a
    `Ptr`, a `Ref`, an `Array` or a `Memory`, is checked at the call: one that
    is not a multiple of the alignment is an `ArgumentError` before the library
    runs. A pointer the library allocated is aligned and passes; one computed
    from a struct holding the record is not, and does not.

A record C aligns to exactly 16 is declared too where its Julia struct is
aligned less (8 bytes for two `double`s, 1 for a byte blob): Julia's own
storage of it is at 16 (a `Ref`, an array element, a heap object, a stack
slot), but a field of a struct of the caller's is placed at the Julia
struct's alignment, 8 bytes past a multiple of 16 for a struct after a
`UInt64`, and the library's `movaps` faults there. Such a record gets the
checks and keeps Base's `Ref`, which is aligned already.

A wrapper writes one `@over_aligned` line per such record, after the record's
definition (`Wrapper._over_aligned_chunk`, which decides which).
"""
module AlignedRecords

import ..NoLayout

"""
    STORAGE_ALIGN

The most any storage Julia makes is aligned, and what it gives every heap
object, array and stack slot: 16. A record C aligns above this gets storage
of its own ([`AlignedRef`](@ref)); one aligned to exactly this keeps Julia's.
"""
const STORAGE_ALIGN = 16

"""
    alignment(::Type{T}) -> Int

The alignment C requires of `T`, when a wrapper declared `T` a record whose
alignment Julia's placement does not give; 0 for every other type. Its
`@over_aligned` line defines the method for each such record.
"""
alignment(::Type) = 0

# The storage an `AlignedRef` holds: the bytes, over-allocated by the
# alignment, and where in them the value is.
mutable struct _Buffer
    mem::Memory{UInt8}
    off::Int
end

"""
    AlignedRef{T} <: Ref{T}

Storage for one `T` at `alignment(T)`, which `Ref(x)` gives for a record the
wrapper declared. It is a `Ref`: `r[]` reads the value, `r[] = v` writes it,
and a function taking a `T*` takes it. The bytes are zeroed when it is made.
Julia's collector frees it.

It keeps where in its buffer the value is, never the address: a buffer that
was copied (a `const R = Ref(x)` of a precompiled package, a deserialized
one) is somewhere else, and the value is moved to the aligned place there the
first time it is used.

It is immutable, over a mutable box, so that `pointer_from_objref(Ref(x))`
raises: that idiom reads a `RefValue`'s value, and on this type it would read
the box. Take the address with `Base.unsafe_convert(Ptr{T}, r)`, which every
`Ref` answers.
"""
struct AlignedRef{T} <: Ref{T}
    box::_Buffer
    function AlignedRef{T}() where {T}
        A = alignment(T)
        A > 0 || throw(ArgumentError("`$T` is not a record a wrapper declared over-aligned"))
        isbitstype(T) || throw(ArgumentError("`$T` is not plain data: its value is not its C bytes"))
        mem = Memory{UInt8}(undef, sizeof(T) + A - 1)
        fill!(mem, 0x00)
        return new{T}(_Buffer(mem, _aligned_offset(mem, A)))
    end
end

_aligned_offset(mem::Memory{UInt8}, A::Int) = (b = UInt(pointer(mem)); Int((A - b % A) % A))

# The value's address. Julia's collector does not move an object, so `off` is
# right unless the buffer was copied (see the docstring).
@inline function _address(r::AlignedRef{T}) where {T}
    b = r.box
    off = _aligned_offset(b.mem, alignment(T))
    off == b.off || _move!(b, off, sizeof(T))
    return Ptr{T}(pointer(b.mem) + off)
end

@noinline function _move!(b::_Buffer, off::Int, n::Int)
    copyto!(b.mem, off + 1, b.mem, b.off + 1, n)     # memmove: the ranges may overlap
    b.off = off
    return nothing
end

function AlignedRef{T}(x) where {T}
    r = AlignedRef{T}()
    b = r.box
    GC.@preserve b unsafe_store!(_address(r), convert(T, x))
    return r
end

Base.getindex(r::AlignedRef) = (b = r.box; GC.@preserve b unsafe_load(_address(r)))
function Base.setindex!(r::AlignedRef{T}, x) where {T}
    b = r.box
    GC.@preserve b unsafe_store!(_address(r), convert(T, x))
    return r
end
Base.unsafe_convert(::Type{Ptr{T}}, r::AlignedRef{T}) where {T} = _address(r)
Base.unsafe_convert(::Type{Ptr{Cvoid}}, r::AlignedRef) = Ptr{Cvoid}(_address(r))
Base.show(io::IO, r::AlignedRef{T}) where {T} =
    print(io, "AlignedRef{", T, "}(", repr(r[]; context = io), ")")

"""
    ref(T), ref(T, x), ref(x)

What `Ref{T}()`, `Ref{T}(x)` and `Ref(x)` are for a record a wrapper declared
above 16 bytes: an [`AlignedRef`](@ref) for plain data. A record the wrapper
emits as a `mutable struct` (a union, a bitfield record) keeps Base's
`RefValue`, which refers to the object itself, so a function that fills it
fills the object; its address is still checked at the call. A record aligned
to 16 keeps Base's `RefValue` too, which Julia places at 16 (the macro defines
no `Ref` method for it; `ref` is still what a `Ref{T}` argument given a value
of `T` is copied into).
"""
_own_storage(::Type{T}) where {T} = isbitstype(T) && alignment(T) > STORAGE_ALIGN
ref(::Type{T}) where {T} = _own_storage(T) ? AlignedRef{T}() : Base.RefValue{T}()
ref(::Type{T}, x) where {T} = _own_storage(T) ? AlignedRef{T}(x) : Base.RefValue{T}(convert(T, x))
ref(x) = ref(typeof(x), x)

"""
    Checked{T}

What Base's conversion made of an argument for a pointer to the record `T`,
held so that the address it converts to is checked ([`checked`](@ref)) when
`ccall` asks for it. It holds what Base's value holds, so a `ccall` roots
both, and it is plain bits when that value is (a `Ptr`): no GC frame.
"""
struct Checked{T, X}
    x::X
end
Checked{T}(x::X) where {T, X} = Checked{T, X}(x)

Base.unsafe_convert(::Type{Ptr{T}}, c::Checked{T}) where {T} =
    checked(T, Base.unsafe_convert(Ptr{T}, c.x))
Base.unsafe_convert(::Type{Ref{T}}, c::Checked{T}) where {T} =
    checked(T, Base.unsafe_convert(Ref{T}, c.x))
# A pointer to anything else is not the record's position: Base asked for the
# record's array on its way to another element type (`cconvert(Ptr{UInt8}, a)`
# of a `reinterpret(UInt8, v)` is `cconvert(Ptr{T}, v)`) and reads bytes there,
# which need no alignment. It passes as Base passes it, unchecked.
Base.unsafe_convert(::Type{Ptr{P}}, c::Checked) where {P} = Base.unsafe_convert(Ptr{P}, c.x)

"""
    checked(T, p) -> p

`p`, when it is a multiple of `alignment(T)` (null included); otherwise an
`ArgumentError` that says where the address came from and what to pass
instead. The refusal is out of line, so a call that passes a `Ptr` gets no GC
frame from the check.
"""
@inline function checked(::Type{T}, p::Ptr) where {T}
    A = alignment(T)
    (A == 0 || UInt(p) % A == 0) || misaligned(T, p)
    return p
end

@noinline function misaligned(::Type{T}, p::Ptr) where {T}
    A = alignment(T)
    throw(ArgumentError(
        "`$T` must be at an address that is a multiple of $A bytes, and this one is " *
        "$(UInt(p) % A) bytes past one. Julia places what it stores (a field of a struct, " *
        "an array element, a `Base.RefValue`) at $STORAGE_ALIGN bytes at most, and the " *
        "library may use instructions that fault on such an address. Pass one the library " *
        "allocated, or `Ref(x)`, which is storage at $A bytes."))
end

"""
    @over_aligned T A

Declare the record `T`, which C aligns to `A` bytes (a power of two, at
least [`STORAGE_ALIGN`](@ref)), in the module that defines `T`: one line per
record in a generated wrapper, after `T`'s definition. It defines
[`alignment`](@ref) for `T` and has every address of a `T` that a `ccall`
takes as `Ptr{T}` or `Ref{T}` checked ([`checked`](@ref)): from a `Ptr`, a
`Ref`, an `Array` or a `Memory`, and a value of `T` itself, which is copied
into storage at `A` ([`ref`](@ref)). Above 16 it also makes `Ref(x)`,
`Ref{T}()` and `Ref{T}(x)` storage at `A`; at 16 they stay Base's, which Julia
places at 16 already.

The methods are written per argument family, never for any `x`: Base has
`cconvert(::Type{Ptr{T}}, x::C{T}) where T` for several containers
(`CodeUnits`, reshaped and reinterpreted arrays), and a method for all `x`
would be ambiguous with each. Anything else converts as Base converts it. For
a view or a reshaped array of `T` that is through its parent, so the parent's
address is what is checked.

What is Base's own stays Base's: a conversion to a pointer of another element
type (`reinterpret(UInt8, v)`, `Ptr{Cvoid}`) is not checked, and neither is
`pointer(v)` of an array or a `Memory` of `T`. `pointer` only computes an
address, and Base reads, writes and copies arrays through it (`write`,
`read!`, `unsafe_copyto!`); above 16 bytes most arrays are not at `A`, and
those are right all the same. The `Ptr{T}` it gives is checked like any other
where a call takes it.
"""
macro over_aligned(T, A)
    (A isa Integer && A >= STORAGE_ALIGN && ispow2(A)) ||
        throw(ArgumentError("@over_aligned: the alignment must be a power of two of at least $STORAGE_ALIGN, got $(repr(A))"))
    T = esc(T)
    own = A > STORAGE_ALIGN ? quote
        Base.Ref(x::$T) = $ref(x)
        (::Type{Base.Ref{$T}})() = $ref($T)
        (::Type{Base.Ref{$T}})(x) = $ref($T, x)
    end : nothing
    return quote
        $(@__MODULE__).alignment(::Type{$T}) = $A
        $own
        Base.cconvert(::Type{Base.Ptr{$T}}, x::Base.Ptr) = $Checked{$T}(x)
        Base.cconvert(::Type{Base.Ptr{$T}}, x::Base.Ref) = $Checked{$T}(x)
        Base.cconvert(::Type{Base.Ptr{$T}}, x::Base.Array) =
            $Checked{$T}(Base.cconvert(Base.Ptr{Base.Cvoid}, x))
        Base.cconvert(::Type{Base.Ptr{$T}}, x::Base.GenericMemory) = $Checked{$T}(x)
        Base.pointer(x::Union{Base.Array{$T}, Base.GenericMemory{<:Any, $T}}) =
            Base.unsafe_convert(Base.Ptr{$T}, Base.cconvert(Base.Ptr{Base.Cvoid}, x))
        Base.cconvert(::Type{Base.Ref{$T}}, x::$T) = $Checked{$T}($ref($T, x))
        Base.cconvert(::Type{Base.Ref{$T}}, x::Base.Ptr) = $Checked{$T}(x)
        Base.cconvert(::Type{Base.Ref{$T}}, x::Base.Ref{$T}) = $Checked{$T}(x)
        Base.cconvert(::Type{Base.Ref{$T}}, x::Base.Array) =
            $Checked{$T}(Base.convert(Base.Ref{$T}, x))
        # Storage of a type with no layout is refused here as at every other
        # position; left out, these methods and `NoLayout`'s are ambiguous.
        Base.cconvert(P::Type{Base.Ptr{$T}}, x::$(NoLayout._Storage){<:$(NoLayout._Held)}) = $(NoLayout._refuse_storage)(P, x)
        Base.cconvert(P::Type{Base.Ref{$T}}, x::Base.Array{<:$(NoLayout._Held)}) = $(NoLayout._refuse_storage)(P, x)
        Base.nothing
    end
end

end # module AlignedRecords
