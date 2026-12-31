# CxxFunctions.jl — a Julia function where C++ takes a `std::function`, and a
# `std::function` called from Julia.
#
# A `std::function<R(A...)>` is a C++ object like any other the wrappers hold
# (`CxxObjects`): built where it will live, copied by its copy constructor,
# ended once. What is its own is that it CALLS something, and that a library
# keeps it: it stores the function it was given and calls it later, from
# another function, or from a thread of its own.
#
# The build compiles two functions per `std::function` type the library's
# surface names (`Builder/OwnershipUnit.jl`, `FN_PREAMBLE`):
#
#     replibuild_own_fnmake_<n>(dst, call, ctx)       a std::function at dst that calls `call`
#     replibuild_own_fncall_<n>(f, ret, args, e, n)   call the std::function at f
#
# and its compiler states what the call takes and returns, as numbers
# (`c_type`). Nothing here reads the type's layout or its spelling.
#
# A function made from a Julia function `f` holds a small C++ callable whose
# copies share one CONTEXT: three words this module allocates. The first is the
# address of a `Holder`, the Julia object that keeps `f`; the callable hands it
# to a plain C function of the wrapper, one per signature, which calls `f`
# (`callback`). No closure is ever made a C function: that works only on some
# platforms.
#
# How long `f` lives. The library may copy the function and keep the copy, so
# `f` must outlive the call that passed it. The holder is rooted here (`_LIVE`)
# from the moment the function is made until C++ has destroyed its last copy.
# C++ says so by counting the context's third word up, and by nothing else: the
# destructor may run on a thread Julia did not start, or while the process is
# shutting down after Julia has, so it runs no Julia code and wakes nothing.
# Julia reads the word when its collector runs (a finalizer that re-arms
# itself, `_on_collect`) and at `sweep()`, and only then lets go of `f`.
#
# What happens to a Julia error. It never unwinds through C++ frames. The C
# function catches it and then either
#
#   * has C++ THROW (`JITManager.keep_julia_error`): the callable throws a C++
#     exception carrying the error's number, C++ unwinds as it does for any
#     callable that throws, and the wrapped call that catches the exception
#     throws the Julia error it stands for; or
#   * KEEPS it in the holder and gives C++ a zero result, where a C++
#     exception could not get out: the wrapped function is one C++ declares
#     `noexcept`, or the call came on a thread Julia did not start. The call
#     that passed the function throws the kept error when it returns
#     (`checked`); with no such call left to throw it, it is printed.
#
# Text. A `std::string` in the call (by value, `const&`, `&&`, or returned) is
# a Julia string on this side: the Julia function gets a `String` and gives
# back any string, and Julia calling the C++ function passes any string and
# gets a `String`. The characters are copied each way by the unit's C++, which
# lends them (`TextView`) and takes them through a function that copies
# (`TextSink`); a text result is handed over while the frame that made it
# still holds it, never returned.
#
# A `const char*` the Julia function gives back is an address, and nothing in
# C++ says for how long it is read: a library may keep it. A Julia string
# returned there is kept by the function that returned it (`Texts`), for as
# long as C++ holds that function.
#
# Threads. A library may call the function from a thread of its own while the
# Julia thread that made the call waits inside C++. A waiting thread that the
# collector cannot stop stalls every collection, and the callback's first
# allocation then never returns. So while any function made here is alive,
# every thunk call is made collection-safe (`JITManager.SAFE_CALLS`).
#
# Generated wrappers name this module. It loads after `CxxObjects`.

module CxxFunctions

import Libdl
import ..JITManager
import ..CxxObjects
import ..CxxObjects: Kind, Owned, Moved

export sweep

"The convention of the two functions and the context (`OwnershipUnit.FN_VERSION`)."
const CONVENTION = 2

"""
The conventions a wrapper may have been written for. 2 is 1 with text (kind 14
of `c_type`): a unit built under 1 states no such position, and its two
functions are called as they were, so a library built before text needs no
rebuild to keep working.
"""
const SERVED = 1:2

# ── Text ─────────────────────────────────────────────────────────────────────

"""
    Text

What a position of a `std::function`'s call is when it carries text: a
`std::string` by value, by `const&` or by `&&`, or one returned by value. A
Julia function C++ calls gets a `String` there and gives back any string;
Julia calling the C++ function passes any string and gets a `String`. The
characters are copied each way, by C++'s own code (`FN_PREAMBLE`): nothing
here reads a `std::string`.
"""
struct Text end

"The wrapper text of `Text`, as `c_type` gives it."
const TEXT = "RepliBuild.CxxFunctions.Text"

"Text lent for the length of one call: where its bytes are, and how many (`fn_str`)."
struct TextView
    p::Ptr{UInt8}
    n::Csize_t
end

"Where text is put: an address, and the C function that copies bytes to it (`fn_sink`)."
struct TextSink
    to::Ptr{Cvoid}
    put::Ptr{Cvoid}
end

"The C type a wrapper's C function declares for a position of type text `t` (from `c_type`)."
entry_type(t::AbstractString) = t == TEXT ? "Ptr{RepliBuild.CxxFunctions.TextView}" : String(t)

"A position's type as a reader is told it: text is a `String`."
shown_type(t::AbstractString) = t == TEXT ? "String" : String(t)
_shown(@nospecialize(T)) = T === Text ? "String" : string(T)

@inline _text(v::Ptr{TextView}) = (t = unsafe_load(v); t.n == 0 ? "" : unsafe_string(t.p, t.n))

@noinline _refuse_text(@nospecialize(x), what::AbstractString) =
    throw(ArgumentError("$what is text (a C++ `std::string`): a Julia string goes there, and a `$(typeof(x))` is none."))

_string(@nospecialize(x), what::AbstractString)::String =
    x isa String ? x : x isa AbstractString ? String(x)::String : _refuse_text(x, what)

# ── What the compiler said a call takes and returns ──────────────────────────

const _SIGNED = Dict(1 => "Int8", 2 => "Int16", 4 => "Int32", 8 => "Int64")
const _UNSIGNED = Dict(1 => "UInt8", 2 => "UInt16", 4 => "UInt32", 8 => "UInt64")

# A scalar's Julia type by its kind and size (`FN_PREAMBLE`), or `nothing`.
function _scalar(kind::Int, size::Int)
    kind == 1 && return size == 1 ? "Bool" : nothing
    (kind == 2 || kind == 8) && return get(_SIGNED, size, nothing)
    (kind == 3 || kind == 9) && return get(_UNSIGNED, size, nothing)
    kind == 13 && return size == 1 ? "Cchar" : nothing
    kind == 4 && return size == 4 ? "Cfloat" : size == 8 ? "Cdouble" : nothing
    return nothing
end

"""
    c_type(code, target) -> Union{String,Nothing}

The Julia type, as wrapper text, that one position of a `std::function`'s call
crosses the C boundary as, from the two numbers the build's compiler stated for
it (`OwnershipUnit.FN_PREAMBLE`): `code` is the position's kind and size,
`target` what a pointer or reference leads to.

  * `void` is `Cvoid`; `bool` `Bool`; an integer or an enum the integer of its
    size and sign; plain `char` `Cchar`; `float` and `double` themselves;
  * a pointer to `const char` is `Cstring`; a pointer or reference to a scalar
    is `Ptr` of it (`float&` is `Ptr{Cfloat}`); a pointer or reference to
    anything else is `Ptr{Cvoid}`, the object's address;
  * text (a `std::string` by value, `const&` or `&&`, with any allocator) is
    `TEXT`, the marker `Text`: a Julia string on this side;
  * `nothing` for what is not carried: any other class or union by value,
    `long double`, a 128-bit integer, a pointer to member.

A reference to a const scalar (`const int&`) arrives here as the scalar: the
unit passes it by value.
"""
function c_type(code::Integer, target::Integer)
    kind, size = Int(code) >> 8, Int(code) & 0xff
    kind == 0 && return "Cvoid"
    kind == 14 && return size == sizeof(Ptr{Cvoid}) ? TEXT : nothing
    s = _scalar(kind, size)
    s === nothing || return s
    if kind in (5, 6, 7, 10, 11)
        size == sizeof(Ptr{Cvoid}) || return nothing
        tk, ts = Int(target) >> 8, Int(target) & 0xff
        (kind == 6 && tk == 13) && return "Cstring"
        t = _scalar(tk, ts)
        return t === nothing ? "Ptr{Cvoid}" : "Ptr{$t}"
    end
    return nothing
end

"""
    refusal(code, target) -> String

Why `c_type` has no type for a position: what the position is, in words a
refusal can name it with.
"""
function refusal(code::Integer, target::Integer)
    kind, size = Int(code) >> 8, Int(code) & 0xff
    kind == 12 && return "a class or union by value"
    kind == 4 && return "a $(size)-byte floating-point value (`long double`)"
    kind in (2, 3, 8, 9) && return "a $(size)-byte integer"
    return "a type no C call carries (a pointer to member, an array)"
end

# ── A std::function type's two functions ─────────────────────────────────────

"""
    Signature(kind, version, R, argtypes, make_symbol, call_symbol, throws, entry, library)

One `std::function` type of a wrapped library: its ownership `kind`
(`CxxObjects.Kind`: size, and the functions that end, copy and move one), the
C types its call returns and takes (`R`, `argtypes`, from `c_type`), the two
functions the build compiled for it, whether a function made from Julia can
throw a C++ exception (`throws`: the unit was compiled with exceptions), and
`entry`, the wrapper's function that answers the address of its C function for
this signature. A wrapper holds one per type.

Addresses are found at first use, per process (`resolve!`): never when the
wrapper is written or precompiled. A wrapper written for a convention this
runtime does not serve (`SERVED`) is refused here, before any call.
"""
mutable struct Signature
    const kind::Kind
    const ret::Type
    const args::Vector{Type}
    const make_symbol::String
    const call_symbol::String
    const throws::Bool
    const entry::Any
    const library::String
    maker::Ptr{Cvoid}
    caller::Ptr{Cvoid}
    entry_ptr::Ptr{Cvoid}
    process::UInt
    function Signature(kind::Kind, version::Integer, ret::Type, args, make_symbol, call_symbol, throws::Bool,
                       entry, library::AbstractString)
        version in SERVED ||
            error("RepliBuild: this wrapper's C++ `$(kind.name)` functions follow convention $version and this " *
                  "RepliBuild follows $CONVENTION. Run RepliBuild.build and RepliBuild.wrap again.")
        sig = new(kind, ret, Type[t for t in args], String(make_symbol), String(call_symbol), throws, entry,
                  String(library), C_NULL, C_NULL, C_NULL, UInt(0))
        # A held object of this kind is callable (`(o::Owned)(args...)`).
        setfield!(kind, :call, sig)
        return sig
    end
end

Base.show(io::IO, sig::Signature) =
    print(io, "C++ ", sig.kind.name, " called as (", join(map(_shown, sig.args), ", "), ") -> ", _shown(sig.ret))

function resolve!(sig::Signature)
    sig.process == CxxObjects._PROCESS[] && return sig
    CxxObjects.resolve!(sig.kind, sig.library)
    lock(CxxObjects._LOCK) do
        sig.process == CxxObjects._PROCESS[] && return
        handle = Libdl.dlopen(sig.library)
        find(sym) = begin
            p = Libdl.dlsym(handle, Symbol(sym); throw_error = false)
            p === nothing && error("RepliBuild: `$(sig.library)` has no `$sym`, the function its wrapper makes or " *
                                   "calls a C++ `$(sig.kind.name)` with. The wrapper and the library are not from " *
                                   "the same build: run RepliBuild.build and RepliBuild.wrap again.")
            Ptr{Cvoid}(p)
        end
        sig.maker = find(sig.make_symbol)
        sig.caller = find(sig.call_symbol)
        sig.entry_ptr = Ptr{Cvoid}(Base.invokelatest(sig.entry))
        sig.process = CxxObjects._PROCESS[]
    end
    return sig
end

# ── Text given back as a `const char*` ───────────────────────────────────────

"""
    Texts()

The strings a Julia function gave C++ as a `const char*`, kept for as long as
C++ holds the function (`Holder`; one virtual function of one object,
`CxxOverrides.Slot`). Each text is kept once, so the same text is the same
address on every call, as a literal's is, and an address given before is never
freed because another call gave another text: C++ may compare two results, keep
one, or call from two threads. The price is that a function giving ever new
texts keeps them all.
"""
mutable struct Texts
    const lock::Threads.SpinLock        # never held across a task switch: C++ calls from any thread
    kept::Union{Nothing,Dict{String,String}}
    Texts() = new(Threads.SpinLock(), nothing)
end

# `s` as C++ is given it: the characters of the kept `String` equal to it, which
# end in the NUL every Julia `String` has.
function _keep_text(t::Texts, x::AbstractString)::Cstring
    s = String(x)::String
    # The refusal every `const char*` makes (an embedded NUL would cut the text).
    JITManager.cstring_arg(s)
    k = lock(t.lock) do
        d = t.kept
        d === nothing && (d = t.kept = Dict{String,String}())
        get!(d, s, s)
    end
    return Cstring(pointer(k))
end

# ── The Julia function C++ holds ─────────────────────────────────────────────

"""
    Holder

What a function made from Julia calls: `f`, and what became of an error in it.
`collecting` is true while the wrapped call that passed `f` is still running:
that call throws a kept `error` when it returns. `keep` is true while that
call is one a C++ exception cannot leave. Read and written from whichever
thread C++ calls on.
"""
mutable struct Holder
    const f::Any
    const name::String
    const throws::Bool
    @atomic error::Any
    @atomic collecting::Bool
    @atomic keep::Bool
    const texts::Texts
    Holder(f, name, throws, error, collecting, keep) = new(f, name, throws, error, collecting, keep, Texts())
end

# The context of each function made here whose last C++ copy may still be
# alive, and the holder it roots. Three words (`FN_PREAMBLE`'s `fn_ctx`): the
# holder's address, the copies alive, and how often the last was destroyed.
const _LIVE = Dict{Ptr{Cvoid},Holder}()
const _LIVE_LOCK = ReentrantLock()
const _ARMED = Ref(false)
const _CTX_BYTES = 3 * sizeof(UInt)

"Functions made from Julia so far, and contexts C++ released and Julia let go of: for tests."
const MADE = Threads.Atomic{Int}(0)
const RELEASED = Threads.Atomic{Int}(0)
"Contexts C++ released more than once. Never anything but 0."
const RELEASED_TWICE = Threads.Atomic{Int}(0)

function __init__()
    # A wrapper precompiled into a package may have made functions while it was
    # compiled: their contexts were that process's.
    empty!(_LIVE)
    _ARMED[] = false
    return nothing
end

mutable struct _Sentinel end

# With `_LIVE_LOCK` held. One sentinel at a time; it is collected at the next
# collection, and its finalizer sweeps.
function _arm()
    _ARMED[] && return nothing
    _ARMED[] = true
    finalizer(_on_collect, _Sentinel())
    return nothing
end

# A finalizer: it must not block and must not switch tasks. Another task
# holding the lock means "try at the next collection".
function _on_collect(_)
    if trylock(_LIVE_LOCK)
        try
            _ARMED[] = false
            _sweep_locked()
            isempty(_LIVE) || _arm()
        finally
            unlock(_LIVE_LOCK)
        end
    else
        finalizer(_on_collect, _Sentinel())
    end
    return nothing
end

_released(ctx::Ptr{Cvoid}) = unsafe_load(Ptr{UInt}(ctx), 3)

# What becomes of a released context: `_make` allocated its own. Another
# module that roots a holder here (`_root!`) keeps its contexts its own way.
_free_context(@nospecialize(f), ctx::Ptr{Cvoid}) = Libc.free(ctx)

# Keep `h`, and what it calls, until C++ has released the context at `ctx`.
# Called before C++ can call it; every thunk call is collection-safe from here
# on (see the head of this file).
function _root!(ctx::Ptr{Cvoid}, h::Holder)
    Threads.atomic_add!(JITManager.SAFE_CALLS, 1)
    lock(_LIVE_LOCK) do
        _LIVE[ctx] = h
        _arm()
    end
    return nothing
end

function _sweep_locked()
    n = 0
    for (ctx, h) in collect(_LIVE)
        r = _released(ctx)
        r == 0 && continue
        r > 1 && Threads.atomic_add!(RELEASED_TWICE, 1)
        delete!(_LIVE, ctx)
        _free_context(h.f, ctx)
        Threads.atomic_add!(RELEASED, 1)
        Threads.atomic_sub!(JITManager.SAFE_CALLS, 1)
        n += 1
    end
    return n
end

"""
    sweep() -> Int

Let go of every Julia function whose last C++ copy has been destroyed, now
instead of when the collector next runs; the number let go of. A Julia function
handed to C++ stays reachable until C++ has destroyed every `std::function`
that holds it and this has run.
"""
sweep() = lock(_sweep_locked, _LIVE_LOCK)

"How many Julia functions C++ still holds (as far as the last sweep saw)."
alive() = lock(() -> length(_LIVE), _LIVE_LOCK)

"""
    counts(f) -> Vector{Tuple{Int,Int}}

For each `std::function` made from the Julia function `f` that Julia has not
let go of: how many C++ copies of it are alive, and how often C++ said the last
was destroyed (0 or 1), as the unit's callable counted them. For tests.
"""
counts(f) = lock(_LIVE_LOCK) do
    Tuple{Int,Int}[(Int(unsafe_load(Ptr{UInt}(ctx), 2)), Int(unsafe_load(Ptr{UInt}(ctx), 3)))
                   for (ctx, h) in _LIVE if h.f === f]
end

@noinline _refuse_callable(sig::Signature, x) =
    throw(ArgumentError("a C++ `$(sig.kind.name)` takes a Julia function called as (" *
                        join(map(_shown, sig.args), ", ") * "), or an existing C++ object of the type; a `$(typeof(x))` is neither."))

_callable(x) = x isa Function || x isa Type || !isempty(methods(x))

# What is passed as the C++ object it is, or names one: never called.
_is_object(x) = x isa Union{Owned,Moved,Ptr,Base.RefValue,Base.CFunction,Cstring} ||
                (x isa Tuple && eltype(x) === UInt8)

"""
    make(T, sig, f) -> Owned{T}

A C++ `std::function` that calls the Julia function `f`, held like any object
C++ built (`CxxObjects.Owned`): pass it wherever the type is taken, call it,
`release!` it. `f` stays alive for as long as this object or any copy C++ made
of it does.
"""
make(::Type{T}, sig::Signature, f) where {T} = _make(T, sig, f, false, false)[1]

function _make(::Type{T}, sig::Signature, f, collecting::Bool, keep::Bool) where {T}
    resolve!(sig)
    _callable(f) || _refuse_callable(sig, f)
    o = CxxObjects.slot(T, sig.kind, sig.library)
    h = Holder(f, sig.kind.name, sig.throws, nothing, collecting, keep)
    ctx = Libc.malloc(_CTX_BYTES)
    ctx == C_NULL && throw(OutOfMemoryError())
    unsafe_store!(Ptr{Ptr{Cvoid}}(ctx), pointer_from_objref(h), 1)
    unsafe_store!(Ptr{UInt}(ctx), UInt(0), 2)
    unsafe_store!(Ptr{UInt}(ctx), UInt(0), 3)
    _root!(ctx, h)
    rc = GC.@preserve o h ccall(sig.maker, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
                                pointer_from_objref(o), sig.entry_ptr, ctx)
    if rc != 0
        # Nothing was built. On 1 the unit made one copy and destroyed it, so
        # the context is released and the next sweep frees it; on anything
        # else it was never touched.
        rc == 1 || unsafe_store!(Ptr{UInt}(ctx), UInt(1), 3)
        error(rc == 1 ? "building a C++ `$(sig.kind.name)` from a Julia function threw a C++ exception" :
                        "RepliBuild: `$(sig.make_symbol)` does not make a C++ `$(sig.kind.name)`. The wrapper and " *
                        "the library are not from the same build: run RepliBuild.build and RepliBuild.wrap again.")
    end
    Threads.atomic_add!(MADE, 1)
    return (CxxObjects.born!(o), h)
end

# ── The C function's body ────────────────────────────────────────────────────

_zero(::Type{Cvoid}) = nothing
_zero(::Type{Cstring}) = Cstring(C_NULL)
_zero(::Type{P}) where {P<:Ptr} = P(C_NULL)
_zero(::Type{R}) where {R} = zero(R)

_result(::Type{Cvoid}, _) = nothing
_result(::Type{R}, r) where {R} = convert(R, r)::R
# ...and with where a string given back as a `const char*` is kept (`Texts`):
# `nothing` is a null pointer, and a pointer is the caller's own to keep alive.
_result(::Type{R}, r, ::Texts) where {R} = _result(R, r)
_result(::Type{Cstring}, r::AbstractString, t::Texts) = _keep_text(t, r)
_result(::Type{Cstring}, ::Nothing, ::Texts) = Cstring(C_NULL)
# A `char*` C++ may write to (or free), and characters that are not plain `char`:
# a Julia string is neither, and its address would be one nothing holds.
_result(::Type{P}, r::AbstractString, ::Texts) where {P<:Union{Ptr{UInt8},Ptr{Int8}}} = _refuse_returned_text(r)

@noinline _refuse_returned_text(r) = throw(ArgumentError(
    "a `$(nameof(typeof(r)))` cannot be given back where C++ declares a `char*` that is not `const`, or a pointer to " *
    "`unsigned char` or `signed char`: C++ may write to what it points at, and nothing would keep the string alive. Make " *
    "a buffer, `buf = Vector{UInt8}(\"text\\0\")`, keep it for as long as C++ may use it, and give back `pointer(buf)`."))

# An argument as the Julia function gets it: text C++ lent is a `String`, a
# copy, since the characters are C++'s only until the call returns.
@inline _julia_arg(x) = x
@inline _julia_arg(v::Ptr{TextView}) = _text(v)

"""
    callback(R, holder, thrown, args...) -> R
    callback(Text, holder, thrown, sink, args...) -> nothing

What a wrapper's C function for one signature does: call the Julia function
`holder` keeps with `args`, and give C++ its result as an `R`. A Julia error is
caught here, always: it either becomes a C++ exception (`thrown` is set to its
number, which the C++ callable throws) or is kept in the holder, and C++ gets a
zero (`_failed`). Once an error is kept and the call that will throw it is
still running, the Julia function is not called again.

Text (`Text`): an argument arrives as a `Ptr{TextView}` and the Julia function
gets a `String`. A text result is not returned: the Julia function's string is
handed to `sink`, whose C++ function copies it while it is still held here. A
zero is then the empty string C++ started with.
"""
@inline function callback(::Type{R}, holder::Ptr{Cvoid}, thrown::Ptr{Culonglong}, args::Vararg{Any,N}) where {R,N}
    h = unsafe_pointer_to_objref(holder)::Holder
    try
        ((@atomic h.collecting) && (@atomic h.error) !== nothing) && return _zero(R)
        return _result(R, h.f(map(_julia_arg, args)...), h.texts)
    catch e
        _failed(h, thrown, e, catch_backtrace())
        return _zero(R)
    end
end

@inline function callback(::Type{Text}, holder::Ptr{Cvoid}, thrown::Ptr{Culonglong}, sink::Ptr{TextSink},
                          args::Vararg{Any,N}) where {N}
    h = unsafe_pointer_to_objref(holder)::Holder
    try
        ((@atomic h.collecting) && (@atomic h.error) !== nothing) && return nothing
        _put_text(sink, h.f(map(_julia_arg, args)...))
    catch e
        _failed(h, thrown, e, catch_backtrace())
    end
    return nothing
end

# The Julia function's string, given to C++ to copy while this frame holds it.
# The sink's function is the unit's (`fn_put`): it catches what the copy
# throws and answers 1.
function _put_text(sink::Ptr{TextSink}, @nospecialize(r))
    s = _string(r, "what C++ takes back from this Julia function")
    k = unsafe_load(sink)
    rc = GC.@preserve s ccall(k.put, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t), k.to, pointer(s), sizeof(s))
    rc == 0 || throw(OutOfMemoryError())
    return nothing
end

# A thread Julia did not start has no Julia frame under the C++ ones for an
# exception to reach.
_foreign_thread() = Threads.threadpool() === :foreign

@noinline function _failed(h::Holder, thrown::Ptr{Culonglong}, @nospecialize(e), bt)
    if h.throws && !(@atomic h.keep) && !_foreign_thread()
        unsafe_store!(thrown, JITManager.keep_julia_error(e))
        return nothing
    end
    if @atomic h.collecting
        # The first error is the one thrown.
        @atomicreplace h.error nothing => (e, bt)
    else
        _report(h, e, bt)
    end
    return nothing
end

# Nobody is left to throw it at. Written without switching tasks: this may be
# a thread Julia did not start, inside a C++ call.
@noinline function _report(h::Holder, @nospecialize(e), bt)
    msg = try
        sprint(showerror, e, bt)
    catch
        string(typeof(e))
    end
    Core.println(Core.stderr, "RepliBuild: a Julia function C++ called as `", h.name, "` threw, and no Julia call ",
                 "is waiting that could throw the error. C++ was given a zero result.\n", msg)
    return nothing
end

# ── A parameter: a Julia function, or an existing object ─────────────────────

"""
    FunctionArg{T}

One argument for a `std::function` parameter: `ptr`, the object's address,
which the call is given; `keep`, what holds the storage behind it; `temp`, the
object made for the call (from a Julia function, or a copy for a by-value
parameter), which `settle!` ends; `spend`, the caller's object when the call
took it; `holder`, the Julia function's, when one was made.
"""
struct FunctionArg{T}
    ptr::Ptr{Cvoid}
    keep::Any
    temp::Union{Nothing,Owned{T}}
    spend::Union{Nothing,Owned{T}}
    holder::Union{Nothing,Holder}
end

"""
    function_arg(T, sig, P, by_value, keep, x) -> FunctionArg{T}

What a C++ `std::function` parameter gets for the Julia argument `x`.

  * A Julia function, or anything callable: a `std::function` made for the
    call (`_make`) and ended after it (`settle!`). The library may have copied
    it by then; `x` lives as long as any copy does. `keep` says the wrapped
    function is one a C++ exception cannot leave, so an error in `x` is kept
    and thrown when the call returns.
  * An existing object (`Owned`, `move(x)`, a pointer the library returned, a
    `Ref`): what the position always took. By value (`by_value`), a copy made
    by the copy constructor, or the object itself when it is moved
    (`CxxObjects.byvalue`); by reference, its address, checked as a pointer to
    `P` (`JITManager.pointer_arg`).

An untyped pointer where a reference is taken is refused, as before: a
`@cfunction` pointer is one, and would be read as the object. So is a held
object of another type.
"""
function function_arg(::Type{T}, sig::Signature, ::Type{P}, by_value::Bool, keep::Bool, x) where {T,P}
    if _is_object(x)
        if by_value
            resolve!(sig)
            p = CxxObjects.byvalue(T, sig.kind, sig.library, x)
            return FunctionArg{T}(p.ptr, p.keep, p.temp, p.spend, nothing)
        end
        (x isa Base.CFunction || (x isa Ptr && !(x isa P) && !(eltype(P) <: JITManager.Opaque))) &&
            JITManager._refuse_pointer_arg(P, x)
        # A held object of another type has another call: its address is not
        # this type's object (two `std::function` types share a size).
        let o = x isa Base.RefValue{<:Owned} ? x[] : x
            (o isa Owned && CxxObjects._kind(o).name != sig.kind.name) && CxxObjects._refuse_kind(sig.kind, o)
        end
        a = JITManager.pointer_arg(P, x)
        return FunctionArg{T}(a.ptr, a, nothing, nothing, nothing)
    end
    _callable(x) || JITManager._refuse_pointer_arg(P, x)
    (o, h) = _make(T, sig, x, true, keep)
    return FunctionArg{T}(pointer_from_objref(o), o, o, nothing, h)
end

"""
    checked(a, result) -> result

After the call returned: throw the error a Julia function kept during it
(`callback`), else give back `result`.
"""
@inline function checked(a::FunctionArg, result)
    h = a.holder
    (h === nothing || (@atomic h.error) === nothing) && return result
    return _throw_kept(h)
end

@noinline function _throw_kept(h::Holder)
    old = @atomicswap h.error = nothing
    old === nothing && return nothing
    throw(old[1])
end

"""
    settle!(a) -> nothing

After the call, whether it returned or threw: end the object made for it. A
copy the library kept lives on, and the Julia function with it; from here on
no call is waiting for an error in it.
"""
function settle!(a::FunctionArg)
    h = a.holder
    if h !== nothing
        @atomic h.collecting = false
        @atomic h.keep = false
        # Kept, and the call did not return to throw it (it threw something
        # else): said, never dropped.
        old = (@atomicswap h.error = nothing)
        old === nothing || _report(h, old[1], old[2])
    end
    a.temp === nothing || CxxObjects._end(a.temp)
    CxxObjects._spend(a.spend)
    return nothing
end

# ── Calling one from Julia ───────────────────────────────────────────────────

@noinline _refuse_arity(sig::Signature, n::Int) =
    throw(ArgumentError("a C++ `$(sig.kind.name)` is called with $(length(sig.args)) argument(s): (" *
                        join(map(_shown, sig.args), ", ") * "); $n were given."))

"""
    call(sig, target, keep, args...) -> result

Call the C++ `std::function` at `target` (which `keep` holds alive) with
`args`, each converted to the C type the compiler stated for its position as
`ccall` converts an argument. The result is the call's, as that C type. Where
a position is text (`Text`) a Julia string goes in, which C++ builds its own
string from, and a `String` comes out, copied by `_take_text` while C++ still
holds the one it returned.

An empty function throws `std::bad_function_call` in C++; here it is a
`JITManager.CxxException` saying so, and so is any C++ exception the function
throws. A Julia function C++ holds, called this way, throws its own error.
"""
function call(sig::Signature, target::Ptr{Cvoid}, keep, args...)
    resolve!(sig)
    n = length(sig.args)
    length(args) == n || _refuse_arity(sig, length(args))
    target == C_NULL && throw(ArgumentError("a null pointer was called as a C++ `$(sig.kind.name)`."))
    converted = Vector{Any}(undef, n)
    boxes = Vector{Any}(undef, n)
    slots = Vector{Ptr{Cvoid}}(undef, n)
    for i in 1:n
        (converted[i], boxes[i]) = _boxed(sig.args[i], args[i])
    end
    R = sig.ret
    taken = R === Text ? Ref{Any}(nothing) : nothing
    ret = R === Cvoid ? nothing :
          R === Text ? Ref(TextSink(pointer_from_objref(taken), _take_text_pointer())) : Ref{R}()
    err = zeros(UInt8, 512)
    status = GC.@preserve keep converted boxes ret taken begin
        for i in 1:n
            slots[i] = Base.unsafe_convert(Ptr{Cvoid}, boxes[i])
        end
        _call(sig.caller, target, ret === nothing ? C_NULL : Base.unsafe_convert(Ptr{Cvoid}, ret), slots, err)
    end
    status == 0 && return ret === nothing ? nothing : R === Text ? _taken(sig, taken) : ret[]
    status == 2 && throw(JITManager.CxxException("bad_function_call: the C++ `$(sig.kind.name)` is empty"))
    status == 1 && JITManager.throw_cxx(unsafe_string(pointer(err)))
    error("RepliBuild: `$(sig.call_symbol)` does not call a C++ `$(sig.kind.name)`. The wrapper and the library " *
          "are not from the same build: run RepliBuild.build and RepliBuild.wrap again.")
end

# One argument as the C type `T`: what `ccall` would make of it, and the
# storage C++ reads it from.
function _boxed(::Type{T}, x) where {T}
    c = Base.cconvert(T, x)
    return (c, Ref{T}(Base.unsafe_convert(T, c)))
end

# Text: the string's bytes and their count are what C++ reads, and builds its
# own string from. The string is held for the call with the other arguments.
function _boxed(::Type{Text}, x)
    s = _string(x, "this argument")
    return (s, Ref(TextView(pointer(s), sizeof(s))))
end

# A text result. C++ calls this with the characters of the string its function
# returned, before that string is gone: one plain C function for every
# signature, which writes a `String` where `to` says (`call`'s `taken`).
# Nothing leaves it but its answer: 1 when the copy could not be made.
function _take_text(to::Ptr{Cvoid}, p::Ptr{UInt8}, n::Csize_t)::Cint
    try
        out = unsafe_pointer_to_objref(to)::Base.RefValue{Any}
        out[] = n == 0 ? "" : unsafe_string(p, n)
        return Cint(0)
    catch
        return Cint(1)
    end
end
_take_text_pointer() = @cfunction(_take_text, Cint, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t))

function _taken(sig::Signature, taken::Base.RefValue{Any})
    r = taken[]
    r isa String || error("RepliBuild: the C++ `$(sig.kind.name)` returned text, and no copy of it could be made.")
    return r
end

# The function may call back into Julia from another thread while this one
# waits in it, so the call is always collection-safe: everything it reads is
# preserved by the caller.
_call(caller::Ptr{Cvoid}, target::Ptr{Cvoid}, ret::Ptr{Cvoid}, slots::Vector{Ptr{Cvoid}}, err::Vector{UInt8}) =
    @ccall gc_safe = true $caller(target::Ptr{Cvoid}, ret::Ptr{Cvoid}, slots::Ptr{Ptr{Cvoid}}, err::Ptr{UInt8},
                                  length(err)::Csize_t)::Cint

@noinline _refuse_call(o::Owned) =
    throw(ArgumentError("a C++ `$(CxxObjects._kind(o).name)` is not a function: it cannot be called."))

"""
    (f::Owned)(args...)

Call a C++ `std::function` Julia holds, as C++ would. An error for any other
held object.
"""
function (o::Owned)(args...)
    sig = getfield(CxxObjects._kind(o), :call)
    sig isa Signature || _refuse_call(o)
    return call(sig, CxxObjects.address(o), o, args...)
end

end # module CxxFunctions
