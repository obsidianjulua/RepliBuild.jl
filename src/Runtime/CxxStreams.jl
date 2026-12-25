# CxxStreams.jl — a Julia `IO` where C++ takes a standard stream
#
# A C++ function that prints takes a `std::ostream&`, one that parses a
# `std::istream&`. Nothing in Julia is either, and the layout of one is the
# C++ library's own business. So the build compiles five functions into the
# library (`OwnershipUnit.STREAM_PREAMBLE`): make a string stream, the address
# of its stream part, where the bytes written to it are, forget them, end it.
# What Julia has of a stream is addresses and counts.
#
#   * Output: the wrapper makes an empty stream, the function writes into it,
#     and once the call has RETURNED the bytes are written to the caller's
#     `IO` (`written!`). A call that throws writes nothing.
#   * Input: an `IO` is read to its end before the call, and its bytes (or a
#     string's, or a byte vector's) are copied into a stream the function
#     reads from. A NUL is a byte like any other.
#   * Either is ended when the call is over, whether it returned or threw
#     (`settle!`).
#
# A function that keeps the stream it is given needs one that lasts:
# `OutStream` and `InStream`, which a generated module's `std_ostringstream()`
# and `std_istringstream(x)` make. They pass as themselves and are ended once,
# by the collector or by `RepliBuild.release!`.

module CxxStreams

import Libdl
import ..CxxObjects
import ..CxxClasses
import ..JITManager

"The convention of the build's five functions this runtime was written with (`OwnershipUnit.STREAM_VERSION`)."
const CONVENTION = 1
"The conventions it serves: a wrapper is refused streams of any other, by name, when it is written."
const SERVED = 1:1

"""
    Kind(name, input, version, new, base, data, clear, end, library)

One standard stream type a wrapper takes a Julia `IO` for: its C++ `name`,
whether it is the `input` one, and the names of the five functions the build
compiled for it in `library`, found at first use (`resolve!`), never when the
wrapper is written or precompiled.
"""
mutable struct Kind
    const name::String
    const input::Bool
    const version::Int
    const symbols::NTuple{5,String}
    const library::String
    maker::Ptr{Cvoid}
    base::Ptr{Cvoid}
    data::Ptr{Cvoid}
    clearer::Ptr{Cvoid}
    ender::Ptr{Cvoid}
    process::UInt
    Kind(name, input, version, new_symbol, base_symbol, data_symbol, clear_symbol, end_symbol, library) =
        new(String(name), Bool(input), Int(version),
            (String(new_symbol), String(base_symbol), String(data_symbol), String(clear_symbol), String(end_symbol)),
            String(library), C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, UInt(0))
end

const _LOCK = ReentrantLock()

"""
    resolve!(kind) -> kind

Find `kind`'s five functions in its library, once per process. A library built
before the wrapper asked for them is an error that says to build again.
"""
function resolve!(k::Kind)
    k.process == CxxObjects._PROCESS[] && return k
    lock(_LOCK) do
        k.process == CxxObjects._PROCESS[] && return
        k.version in SERVED ||
            error("RepliBuild: the functions `$(k.library)` has for a C++ `$(k.name)` follow convention $(k.version), " *
                  "and this RepliBuild serves $(first(SERVED)) to $(last(SERVED)). Run RepliBuild.build and " *
                  "RepliBuild.wrap again.")
        handle = Libdl.dlopen(k.library)
        find(sym) = begin
            p = Libdl.dlsym(handle, Symbol(sym); throw_error = false)
            p === nothing && error("RepliBuild: `$(k.library)` has no `$sym`, a function its wrapper makes, reads or " *
                                   "ends a C++ `$(k.name)` with. The wrapper and the library are not from the same " *
                                   "build: run RepliBuild.build and RepliBuild.wrap again.")
            Ptr{Cvoid}(p)
        end
        found = map(find, k.symbols)
        (k.maker, k.base, k.data, k.clearer, k.ender) = found
        k.process = CxxObjects._PROCESS[]
    end
    return k
end

# ── The streams ──────────────────────────────────────────────────────────────

"""
    OutStream

A C++ `std::ostringstream` Julia owns. It passes where C++ takes a
`std::ostream&`, as the object itself, and lasts as long as Julia holds it:
what a function that KEEPS the stream it is given needs. `take!(s)` gives the
bytes written so far and empties it (`String(take!(s))` for text). Ended when
Julia collects it, or at `RepliBuild.release!(s)`.
"""
mutable struct OutStream
    ptr::Ptr{Cvoid}              # the object; C_NULL once ended
    const address::Ptr{Cvoid}    # its std::ostream part
    const kind::Kind
end

"""
    InStream

A C++ `std::istringstream` Julia owns, holding a copy of the bytes it was made
from. It passes where C++ takes a `std::istream&`, as the object itself, keeps
its place between calls, and lasts as long as Julia holds it. Ended when Julia
collects it, or at `RepliBuild.release!(s)`.
"""
mutable struct InStream
    ptr::Ptr{Cvoid}
    const address::Ptr{Cvoid}
    const kind::Kind
end

const Stream = Union{OutStream, InStream}

"Streams made and ended, for tests: the two are equal once every one was ended."
const MADE = Threads.Atomic{Int}(0)
const ENDED = Threads.Atomic{Int}(0)

# The finalizer, `settle!` and `release!`: one check and one C call, never a
# throw or a task switch.
function _end!(s::Stream)
    p = s.ptr
    p == C_NULL && return nothing
    s.ptr = C_NULL
    ccall(s.kind.ender, Cvoid, (Ptr{Cvoid},), p)
    Threads.atomic_add!(ENDED, 1)
    return nothing
end

function _make(::Type{S}, k::Kind, bytes) where {S<:Stream}
    resolve!(k)
    p = GC.@preserve bytes ccall(k.maker, Ptr{Cvoid}, (Ptr{UInt8}, Csize_t), pointer(bytes), length(bytes))
    p == C_NULL && error("RepliBuild: C++ could not make a string stream of $(length(bytes)) byte(s) for a " *
                         "`$(k.name)` (its constructor threw); the function was not called.")
    s = S(p, ccall(k.base, Ptr{Cvoid}, (Ptr{Cvoid},), p), k)
    Threads.atomic_add!(MADE, 1)
    # Owned from here on: one a wrapper never settles (an argument after it
    # was refused before the call) is ended by the collector.
    return finalizer(_end!, s)
end

const _NO_BYTES = UInt8[]

"A new, empty stream a C++ function writes to (a module's `std_ostringstream()`)."
output(k::Kind) = _make(OutStream, k, _NO_BYTES)

"A new stream a C++ function reads `x` from: a string's or a byte vector's bytes, or an `IO`'s up to its end (a module's `std_istringstream(x)`)."
input(k::Kind, x) = _make(InStream, k, _bytes(x))

# The bytes of `x`, where they are or copied into a vector.
_bytes(x::Union{Vector{UInt8}, Base.CodeUnits{UInt8,String}}) = x
_bytes(x::String) = codeunits(x)
_bytes(x::AbstractString) = codeunits(String(x)::String)
_bytes(x::AbstractVector{UInt8}) = collect(UInt8, x)::Vector{UInt8}
_bytes(x::IO) = _bytes(read(x))

@noinline _refuse_ended(s::Stream) = throw(ArgumentError(
    "this $(_shown(s)) was released with RepliBuild.release!, and is no longer an object"))
_shown(::OutStream) = "std::ostringstream"
_shown(::InStream) = "std::istringstream"

"The address of the stream C++ is given. Valid while `s` is reachable; keep it so with `GC.@preserve`."
address(s::Stream) = (s.ptr == C_NULL && _refuse_ended(s); s.address)

isalive(s::Stream) = s.ptr != C_NULL
# ...where C++ takes the stream type of `k`: the part the stream was made for,
# or the string stream itself, whose address the build's compiler gives.
function _address_as(k::Kind, s::Stream)
    k.name == s.kind.name && return address(s)
    address(s)                                     # (an ended one is refused)
    resolve!(k)
    return GC.@preserve s ccall(k.base, Ptr{Cvoid}, (Ptr{Cvoid},), s.ptr)
end

CxxObjects.isalive(s::Stream) = isalive(s)
CxxObjects.release!(s::Stream) = _end!(s)

CxxClasses.object_names(::Type{OutStream}) = (Symbol("basic_ostream<char>"), Symbol("basic_ostringstream<char>"))
CxxClasses.object_names(::Type{InStream}) = (Symbol("basic_istream<char>"), Symbol("basic_istringstream<char>"))

# Where C++ takes a pointer (`std::ostream*`): the stream's address too.
Base.unsafe_convert(::Type{Ptr{Cvoid}}, s::Stream) = address(s)
# ...and at a plain call's typed pointer, checked as a thunk's is.
function Base.unsafe_convert(::Type{Ptr{T}}, s::Stream) where {T}
    JITManager._position(Ptr{T}) === nothing && throw(MethodError(Base.unsafe_convert, (Ptr{T}, s)))
    return Ptr{T}(JITManager.pointer_arg(Ptr{T}, s).ptr)
end

Base.show(io::IO, s::Stream) = print(io, _shown(s), isalive(s) ? "()" : "(<released>)")

# Where the bytes written to `s` are, and how many: C++'s own copy of them,
# good until the next call on the stream.
function _written(s::OutStream)
    address(s)
    p = Ref{Ptr{UInt8}}(C_NULL)
    n = Ref{Csize_t}(0)
    rc = GC.@preserve s ccall(s.kind.data, Cint, (Ptr{Cvoid}, Ptr{Ptr{UInt8}}, Ptr{Csize_t}), s.ptr, p, n)
    rc == 0 || error("RepliBuild: reading what C++ wrote to a `$(s.kind.name)` failed (status $rc).")
    return (p[], Int(n[]))
end

"""
    take!(s::OutStream) -> Vector{UInt8}

The bytes C++ has written to `s` since it was made or last taken from, which
`s` then no longer holds. `String(take!(s))` is their text.
"""
function Base.take!(s::OutStream)
    GC.@preserve s begin
        (p, n) = _written(s)
        out = Vector{UInt8}(undef, n)
        n > 0 && GC.@preserve out unsafe_copyto!(pointer(out), p, n)
        rc = ccall(s.kind.clearer, Cint, (Ptr{Cvoid},), s.ptr)
        rc == 0 || error("RepliBuild: emptying a `$(s.kind.name)` failed (status $rc).")
        return out
    end
end

# ── One argument of a call ───────────────────────────────────────────────────

"""
    StreamArg

One argument where C++ takes a stream: `ptr`, what the call is given; `keep`,
what holds the object behind it; `temp`, the stream made for this call, which
`settle!` ends (`nothing` where the caller passed one); and `given`, what the
caller passed.
"""
struct StreamArg{S,X}
    ptr::Ptr{Cvoid}
    keep::Any
    temp::S
    given::X
end
_temporary(s::Stream, x) = StreamArg(address(s), s, s, x)

@noinline _refuse_direction(s::Stream, k::Kind) = throw(ArgumentError(
    "a $(_shown(s)) was given where C++ takes a `$(k.name)`: make the stream with the module's " *
    "`$(k.input ? "std_istringstream(text)" : "std_ostringstream()")`"))

"""
    stream_arg(kind, P, x) -> StreamArg

What a wrapper passes where C++ takes the stream `kind`, for the Julia value
`x`:

  * an `IO`, at an output stream: an empty stream made for the call, whose
    bytes `written!` writes to `x` once the call has returned; at an input
    stream: a stream holding what `x` has left, read to its end here;
  * a string or a byte vector, at an input stream: a stream holding a copy of
    its bytes;
  * a stream that lasts (`OutStream`, `InStream`): itself;
  * anything else, as the position took it before (`JITManager.pointer_arg(P, x)`:
    a pointer or a reference the library returned).
"""
function stream_arg(k::Kind, ::Type{P}, x) where {P}
    if x isa Stream
        (x isa InStream) == k.input || _refuse_direction(x, k)
        return StreamArg(_address_as(k, x), x, nothing, x)
    end
    if k.input
        x isa Union{IO, AbstractString, AbstractVector{UInt8}} && return _temporary(input(k, x), x)
    else
        x isa IO && return _temporary(output(k), x)
    end
    a = JITManager.pointer_arg(P, x)
    return StreamArg(a.ptr, a.keep, nothing, x)
end

"""
    lasting_arg(kind, P, x) -> StreamArg

`stream_arg` at a position that makes no stream for the call (a `const
std::ostringstream&`, or one beside an overload an `IO` could be meant for): a
stream that lasts, or what the position took before.
"""
function lasting_arg(k::Kind, ::Type{P}, x) where {P}
    x isa Stream && return stream_arg(k, P, x)
    a = JITManager.pointer_arg(P, x)
    return StreamArg(a.ptr, a.keep, nothing, x)
end

"""
    kept_output(x, fname, maker) -> x
    kept_input(x, fname, maker) -> x

What a constructor's wrapper does first with an argument where C++ takes a
standard stream. A constructor that takes a stream by reference nearly always
keeps it (an emitter, a sink, a parser), and the stream made for a Julia `IO`
ends when the call returns, so the object would write to freed memory with no
sign of it. So what `stream_arg` would make a temporary for (an `IO`; at an
input stream a string or bytes too) is an `ArgumentError` naming `maker`, the
module's function that makes a stream that lasts. That stream, a pointer and
anything else pass as they do in any function.

The refusal is out of line, so the argument path of what passes holds nothing
new.
"""
@inline kept_output(x, fname::AbstractString, maker::AbstractString) = x
@inline kept_output(x::IO, fname::AbstractString, maker::AbstractString) = _refuse_temporary(x, fname, maker, "std::ostream")
@inline kept_input(x, fname::AbstractString, maker::AbstractString) = x
@inline kept_input(x::Union{IO, AbstractString, AbstractVector{UInt8}}, fname::AbstractString, maker::AbstractString) =
    _refuse_temporary(x, fname, maker, "std::istream")

@noinline _refuse_temporary(x, fname, maker, stream) = throw(ArgumentError(
    "$fname is a constructor, and an object made with a `$stream` usually keeps it: a stream made for a " *
    "`$(nameof(typeof(x)))` would end when the call returns, and the object would use freed memory. Make one that " *
    "lasts, `s = $maker`, keep `s` for as long as the object, and pass `s`."))

"""
    written!(a::StreamArg, result) -> result

The call has returned: write what C++ wrote to the stream made for it to the
caller's `IO`, and pass the call's `result` on. A wrapper writes
`written!(a, <the call>)`, so a call that throws writes nothing.
"""
written!(a::StreamArg, result) = result
function written!(a::StreamArg{OutStream}, result)
    s = a.temp
    GC.@preserve s begin
        (p, n) = _written(s)
        n > 0 && unsafe_write(a.given, p, UInt(n))
    end
    return result
end

"""
    returned(result, args::StreamArg...)

What a function returning a stream hands back (`operator<<` returns the stream
it was given): where `result` is the address of a stream made for this call,
which is about to be ended, what the caller passed for it (the Julia `IO`);
any other address as it is.
"""
returned(result, args::StreamArg...) = result
function returned(result::Ptr, args::StreamArg...)
    for a in args
        (a.temp !== nothing && Ptr{Cvoid}(result) == a.ptr) && return a.given
    end
    return result
end

"After the call, whether it returned or threw: end the stream made for it. Nothing for one the caller passed."
settle!(a::StreamArg) = (a.temp === nothing || _end!(a.temp); nothing)

end # module CxxStreams
