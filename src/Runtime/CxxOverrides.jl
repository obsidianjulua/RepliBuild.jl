# CxxOverrides.jl — a C++ object whose virtual functions are Julia functions
# (docs/updates/JULIA_VIRTUAL_OVERRIDES.md).
#
# The build compiles a subclass of each class a library calls back through
# (`Builder/OverrideUnit.jl`). An object of it holds one slot per virtual
# function: the C function to call and what that is given first. A wrapper's
# `Managed<X>(args...; name = f, ...)` fills the slots and makes the object; a
# function not named keeps the base class's version.
#
# How a call from C++ reaches Julia is `CxxFunctions`' convention: one plain C
# function per signature in the wrapper, never a closure made a C function; a
# Julia error is caught before any C++ frame, and either becomes a C++
# exception (`JITManager.keep_julia_error`) or, where C++ cannot throw one (a
# `noexcept` function, a thread Julia did not start), is kept while C++ gets a
# zero. A `std::function`'s kept error is thrown by the call that passed it.
# This object is called long after it was passed, so here it is the call that
# is running (`JITManager.keep_for_call`), and with none running it is printed.
#
# How long the Julia functions live: until the C++ object is destroyed, by
# whoever does it. The subclass's destructor counts a word up and runs nothing
# (it may run on any thread, or after Julia has shut down); `CxxFunctions`'
# sweep reads it. The words are Julia memory, held by the `Object` they belong
# to, so the owning type can ask at any time whether the object is gone.
#
# Generated wrappers name this module. It loads after `CxxFunctions`.

module CxxOverrides

import Libdl
import ..JITManager
import ..CxxObjects
import ..CxxFunctions
import ..CxxFunctions: Holder, Texts, Text, TextView, TextSink, _zero, _result, _julia_arg, _put_text, _foreign_thread

export disown!, shared

"The convention of the unit's functions and slots (`OverrideUnit.VERSION`)."
const CONVENTION = 1

"""
    Member(name, shown, pure, throws, ret, args, entry)

One virtual function of a class: the keyword it is given by, its C++
declaration, whether it is pure, whether a C++ exception may leave it, what
its C call returns and takes, and the wrapper's function that answers the
address of its C function.
"""
struct Member
    name::Symbol
    shown::String
    pure::Bool
    throws::Bool
    ret::Type
    args::Vector{Type}
    entry::Any
end
Member(name, shown, pure, throws, ret, args::Tuple, entry) =
    Member(name, shown, pure, throws, ret, Type[a for a in args], entry)

"""
    Class(name, version, end_symbol, library, members)

A C++ class whose virtual functions Julia can implement: its members in slot
order and the function that deletes an object made here. A wrapper holds one
per class. Addresses are found at first use, per process, never when the
wrapper is precompiled. A wrapper of another convention is refused here.
"""
mutable struct Class
    const name::String
    const end_symbol::String
    const library::String
    const members::Vector{Member}
    # The smart pointers an object of the class can be given to (`held_by!`).
    const smart::Vector{Any}
    entries::Vector{Ptr{Cvoid}}
    ender::Ptr{Cvoid}
    process::UInt
    function Class(name, version::Integer, end_symbol, library, members)
        version == CONVENTION ||
            error("RepliBuild: this wrapper's subclass of C++ `$name` follows convention $version and this RepliBuild " *
                  "follows $CONVENTION. Run RepliBuild.build and RepliBuild.wrap again.")
        new(String(name), String(end_symbol), String(library), Member[m for m in members], Any[], Ptr{Cvoid}[], C_NULL, UInt(0))
    end
end

function resolve!(c::Class)
    c.process == CxxObjects._PROCESS[] && return c
    lock(CxxObjects._LOCK) do
        c.process == CxxObjects._PROCESS[] && return
        p = Libdl.dlsym(Libdl.dlopen(c.library), Symbol(c.end_symbol); throw_error = false)
        p === nothing && error("RepliBuild: `$(c.library)` has no `$(c.end_symbol)`, the function that ends a C++ `$(c.name)` " *
                               "implemented in Julia. The wrapper and the library are not from the same build: run " *
                               "RepliBuild.build and RepliBuild.wrap again.")
        c.entries = Ptr{Cvoid}[Ptr{Cvoid}(Base.invokelatest(m.entry)) for m in c.members]
        c.ender = Ptr{Cvoid}(p)
        c.process = CxxObjects._PROCESS[]
    end
    return c
end

# `OwnershipUnit.FN_PREAMBLE`'s `fn_ctx`.
mutable struct Context
    holder::Ptr{Cvoid}
    copies::UInt
    released::UInt
end

"One virtual function of one object: the Julia function, and the member it stands for."
mutable struct Slot
    const f::Any
    const member::Member
    const owner::Any
    const texts::Texts          # what `f` gave C++ as a `const char*`
    Slot(f, member, owner) = new(f, member, owner, Texts())
end

"""
    Object

The Julia side of one C++ object: the functions in its slots, kept alive until
C++ has destroyed it. `kept` is true while an error of one of them waits for
the call that will throw it; until then none of them is called again.
"""
mutable struct Object
    const class::Class
    const context::Context
    const slots::Vector{Union{Nothing,Slot}}
    const table::Vector{NTuple{2,Ptr{Cvoid}}}       # what C++ copies: function, first argument
    @atomic kept::Bool
end

"Objects made here, and objects C++ destroyed whose functions Julia let go of: for tests."
const MADE = Threads.Atomic{Int}(0)
const RELEASED = Threads.Atomic{Int}(0)

# The sweep's, once C++ has destroyed the object: the words are the object's own
# memory, and the functions are let go of, whoever still holds the owning type.
function CxxFunctions._free_context(o::Object, ::Ptr{Cvoid})
    fill!(o.slots, nothing)
    Threads.atomic_add!(RELEASED, 1)
    return nothing
end

"Whether C++ has destroyed the object."
gone(o::Object) = GC.@preserve o unsafe_load(Ptr{UInt}(pointer_from_objref(o.context)), 3) != 0
gone(::Nothing) = false

# ── What each function is given ──────────────────────────────────────────────

_seen(@nospecialize(T)) = T === Text ? String : T
_signature(m::Member) = "(" * join((string(_seen(t)) for t in m.args), ", ") * ")"
_callable(@nospecialize(f)) = f isa Function || f isa Type || !isempty(methods(f))

@noinline function _refuse_name(c::Class, name::Symbol)
    names = unique(m.name for m in c.members)
    throw(ArgumentError("C++ `$(c.name)` has no virtual function `$name` a Julia function can implement; it has " *
                        join(("`$n`" for n in names), ", ") * "."))
end
@noinline _refuse_function(c::Class, name::Symbol, f, ms) = throw(ArgumentError(
    "`$name` of C++ `$(c.name)` is called with " * join(unique(map(_signature, ms)), " or ") *
    (_callable(f) ? ", and the function given for it has no method for that." : ", and a `$(typeof(f))` is not a function.")))

# The Julia function for each member, or `nothing` for the base's own version.
# A name several C++ overloads share is one Julia function, and each overload
# it has a method for is implemented by it.
function _assign(c::Class, given)
    fs = Vector{Any}(nothing, length(c.members))
    for (name, f) in given
        at = findall(m -> m.name === name, c.members)
        isempty(at) && _refuse_name(c, name)
        f === nothing && continue
        fits = _callable(f) ? filter(i -> hasmethod(f, Tuple{map(_seen, c.members[i].args)...}), at) : Int[]
        isempty(fits) && _refuse_function(c, name, f, c.members[at])
        for i in fits
            fs[i] = f
        end
    end
    return fs
end

# What a pure virtual function nobody implemented does when C++ calls it: an
# error like any other a Julia function throws, so it takes the same way out.
struct Unset
    shown::String
    name::Symbol
end
(u::Unset)(args...) = error("C++ called `$(u.shown)`, a pure virtual function, and no Julia function was given for it " *
                            "(`$(u.name) = f`).")

"""
    make(M, class, maker, args, given) -> M

An object of C++ `class` whose virtual functions are the Julia functions
`given` (`name => f`), owned by the wrapper's `M` (`Managed<X>`). `maker` is
the wrapper's function that calls the class's constructor, with `args`.
"""
function make(::Type{M}, c::Class, maker, args::Tuple, given) where {M}
    resolve!(c)
    given = collect(Pair{Symbol,Any}, pairs(given))
    # `Managed<X>(f, args...)`, and with it `Managed<X>(args...) do … end`: the
    # one function the class leaves to a subclass.
    pure = unique(m.name for m in c.members if m.pure)
    if length(pure) == 1 && !isempty(args) && args[1] isa Function && !any(g -> first(g) === pure[1], given)
        push!(given, pure[1] => args[1])
        args = args[2:end]
    end
    fs = _assign(c, given)
    n = length(c.members)
    o = Object(c, Context(C_NULL, 0, 0), Vector{Union{Nothing,Slot}}(nothing, n),
               fill((Ptr{Cvoid}(C_NULL), Ptr{Cvoid}(C_NULL)), n), false)
    for (i, m) in enumerate(c.members)
        f = fs[i] !== nothing ? fs[i] : m.pure ? Unset(m.shown, m.name) : nothing
        f === nothing && continue
        s = Slot(f, m, o)
        o.slots[i] = s
        o.table[i] = (c.entries[i], pointer_from_objref(s))
    end
    ctx = pointer_from_objref(o.context)
    CxxFunctions._root!(ctx, Holder(o, c.name, true, nothing, false, false))
    p = try
        GC.@preserve o maker(Ptr{Cvoid}(pointer(o.table)), ctx, args...)
    catch
        # No object: nothing will ever count the word up.
        o.context.released = 1
        rethrow()
    end
    Threads.atomic_add!(MADE, 1)
    return M(fieldtype(M, :handle)(p), o)
end

# ── The C function's body ────────────────────────────────────────────────────

# What a Julia function gives back, as the C call returns it: `CxxFunctions`'
# conversion (a string for a `const char*` is kept in `t`), an enumerator as its
# integer, and an object at its address.
_given(::Type{R}, r, t::Texts) where {R} = _result(R, r, t)
_given(::Type{R}, r::Base.Enum, ::Texts) where {R<:Integer} = R(Integer(r))
_given(::Type{Cvoid}, _, ::Texts) = nothing
_given(::Type{P}, r::AbstractString, t::Texts) where {P<:Union{Ptr{UInt8},Ptr{Int8}}} = _result(P, r, t)
_given(::Type{P}, r, ::Texts) where {P<:Ptr} = r === nothing ? P(C_NULL) : r isa Ptr ? P(r) : P(JITManager.pointer_arg(P, r).ptr)

"""
    callback(R, slot, thrown, args...) -> R
    callback(Text, slot, thrown, sink, args...) -> nothing

What a wrapper's C function for one signature does: call the Julia function of
`slot`. As `CxxFunctions.callback`, which says what text and an error become.
"""
@inline function callback(::Type{R}, slot::Ptr{Cvoid}, thrown::Ptr{Culonglong}, args::Vararg{Any,N}) where {R,N}
    s = unsafe_pointer_to_objref(slot)::Slot
    try
        (@atomic (s.owner::Object).kept) && return _zero(R)
        return _given(R, s.f(map(_julia_arg, args)...), s.texts)
    catch e
        _failed(s, thrown, e, catch_backtrace())
        return _zero(R)
    end
end

@inline function callback(::Type{Text}, slot::Ptr{Cvoid}, thrown::Ptr{Culonglong}, sink::Ptr{TextSink},
                          args::Vararg{Any,N}) where {N}
    s = unsafe_pointer_to_objref(slot)::Slot
    try
        (@atomic (s.owner::Object).kept) || _put_text(sink, s.f(map(_julia_arg, args)...))
    catch e
        _failed(s, thrown, e, catch_backtrace())
    end
    return nothing
end

"Wrapped calls running now that C++ declares `noexcept`, and that were given an object of such a class."
const NO_THROW = Threads.Atomic{Int}(0)

@noinline function _failed(s::Slot, thrown::Ptr{Culonglong}, @nospecialize(e), bt)
    foreign = _foreign_thread()
    if s.member.throws && !foreign && NO_THROW[] == 0
        unsafe_store!(thrown, JITManager.keep_julia_error(e))
        return nothing
    end
    o = s.owner::Object
    k = JITManager.KeptError(foreign ? nothing : current_task(), s.member.shown, e, bt, () -> (@atomic o.kept = false))
    @atomic o.kept = true
    if !JITManager.keep_for_call(k)
        @atomic o.kept = false
        JITManager.report_julia_error(k)
    end
    return nothing
end

"""
    NoThrow()

Made by a wrapper around a call C++ declares `noexcept` that is given an object
of a class Julia can implement: a C++ exception that left the call would end
the process, so until `settle!` an error in a virtual function is kept.
"""
struct NoThrow
    NoThrow() = (Threads.atomic_add!(NO_THROW, 1); new())
end
settle!(::NoThrow) = (Threads.atomic_sub!(NO_THROW, 1); nothing)

# ── The owning type ──────────────────────────────────────────────────────────

@noinline _refuse_gone(x) = throw(ArgumentError(
    "this C++ object ($(typeof(x))) is no longer Julia's to use: it was deleted (RepliBuild.release!, or by the library), " *
    "or handed over (RepliBuild.disown!)."))

"The object `x` owns, by address; an error when it has been deleted or handed over."
function handle(x)
    h = x.handle
    (h == C_NULL || gone(x.made)) && _refuse_gone(x)
    return h
end

"""
    finish!(o, p)

Delete the C++ object at `p` through its subclass, unless C++ already has: the
owning type's finalizer, and `RepliBuild.release!`. Collection-safe, since a
destructor may wait for a thread that is calling back into Julia.
"""
function finish!(o::Object, p::Ptr)
    gone(o) && return nothing
    ender = o.class.ender
    @ccall gc_safe = true $ender(Ptr{Cvoid}(p)::Ptr{Cvoid})::Cvoid
    return nothing
end

"""
    disown!(x) -> Ptr

Hand the C++ object `x` owns over to the library, for a function that takes
ownership of what it is given: Julia no longer deletes it, and `x` can no
longer be used. The answer is its address, to pass on. Julia functions that
implement its virtual functions stay alive until C++ deletes it.
"""
function disown!(x)
    hasfield(typeof(x), :made) || throw(ArgumentError(
        "a `$(typeof(x))` is not an object whose virtual functions Julia can implement: only such a one is handed over."))
    h = handle(x)
    x.handle = typeof(h)(C_NULL)
    return h
end

# ── Given to a smart pointer ─────────────────────────────────────────────────

# One smart pointer type an object of a class can be given to: its kind, and the
# function the build compiled that makes one owning the object.
struct Smart
    kind::CxxObjects.Kind
    symbol::String
    shared::Bool
end

"""
    held_by!(class, kind, symbol, shared) -> class

An object of `class` can be given to a C++ smart pointer of `kind`, made by the
library's function `symbol`; `shared` says it is a `std::shared_ptr`. A wrapper
writes one line per pair, after both.
"""
function held_by!(c::Class, kind::CxxObjects.Kind, symbol::AbstractString, shared::Bool)
    push!(c.smart, Smart(kind, String(symbol), shared))
    kind.takes = _given_to
    return c
end

# The object goes into the smart pointer, and `x` no longer owns it. From here
# on it is deleted when its last owner goes, whoever that is.
function _give(::Type{T}, c::Class, s::Smart, x) where {T}
    h = handle(x)
    CxxObjects.resolve!(s.kind, c.library)
    maker = Libdl.dlsym(Libdl.dlopen(c.library), Symbol(s.symbol))
    o = CxxObjects.slot(T, s.kind, c.library)
    x.handle = typeof(h)(C_NULL)
    rc = GC.@preserve o ccall(maker, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), pointer_from_objref(o), h)
    rc == 0 || error("making a C++ `$(s.kind.name)` threw a C++ exception, and C++ has deleted the object")
    return CxxObjects.born!(o)
end

@noinline _refuse_unmade(x, what) = throw(ArgumentError(
    "this `$(typeof(x))` is an object the library's own class made, not one with Julia functions: only such a one can be " *
    "given to $what."))

# A by-value parameter's (`CxxObjects.byvalue`): what an owning type passed
# where a smart pointer is taken becomes, or `nothing` for anything else.
function _given_to(::Type{T}, k::CxxObjects.Kind, x) where {T}
    hasfield(typeof(x), :made) || return nothing
    x.made === nothing && _refuse_unmade(x, "a C++ `$(k.name)`")
    c = x.made.class
    i = findfirst(s -> s.kind.name == k.name, c.smart)
    i === nothing && throw(ArgumentError("a C++ `$(c.name)` cannot be given to a `$(k.name)`: the build made no function for it."))
    o = _give(T, c, c.smart[i], x)
    return CxxObjects.Passed{T}(pointer_from_objref(o), o, o, nothing)
end

"""
    shared(x) -> Owned
    shared(x, B) -> Owned

A C++ `std::shared_ptr` owning the object `x`, whose virtual functions are Julia
functions: pass it wherever the library takes one, as often as needed. The object
is deleted, and its Julia functions let go of, when the last owner goes, this one
or any copy the library kept, on whichever thread. `x` is spent, as after
`disown!`; `RepliBuild.pointee(s)` is the object's address.

`B` is the wrapper's struct for the class pointed to, needed only where the
library takes a `std::shared_ptr` to more than one of the object's classes.
"""
function shared(x, B::Union{Nothing,Type} = nothing)
    hasfield(typeof(x), :made) || throw(ArgumentError("a `$(typeof(x))` is not an object whose virtual functions Julia can implement."))
    x.made === nothing && _refuse_unmade(x, "a `std::shared_ptr`")
    c = x.made.class
    all = Smart[s for s in c.smart if s.shared]
    fit = B === nothing ? all : filter(s -> s.kind.pointee === B, all)
    length(fit) == 1 ||
        throw(ArgumentError(isempty(all) ? "the library takes no `std::shared_ptr` a C++ `$(c.name)` can be given to." :
                            "a C++ `$(c.name)` can be given to " * join(("`$(s.kind.name)`" for s in all), ", ") *
                            ": name the class with `RepliBuild.shared(x, Class)`."))
    return _give(NTuple{fit[1].kind.size,UInt8}, c, fit[1], x)
end

end # module CxxOverrides
