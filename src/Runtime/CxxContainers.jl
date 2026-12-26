# CxxContainers.jl — a Julia collection where C++ takes or returns a container.
#
# `std::map<std::string, int>` is a `Dict{String, Int32}` on this side, a
# `std::set` a `Set`, a `std::deque` or a `std::vector` of objects a `Vector`, an
# optional a value or `nothing`, a variant the value it holds, and any of them
# inside another. The value is COPIED each way: C++ owns its container, Julia its
# collection.
#
# What a container is and how one is laid out is never known here. The build
# compiled three functions into the wrapped library for each such type
# (`Builder/OwnershipContainers.jl`, `CONTAINER_PREAMBLE`):
#
#     replibuild_own_ctrwhere_<n>(o, out, cap)       where its elements are
#     replibuild_own_ctrmake_<n>(d, cols, n, which)  one built from elements
#     replibuild_own_ctrassign_<n>(to, from)         one assigned over another
#
# and what the compiler said about the type is a `Shape`: its form, and per part
# of an element (a map's has a key and a value) what that is: plain data, text, an
# object, an array, or another `Shape`. Reading walks the tree down: one C call
# gives every address of a level, and Julia loads what is there. Building walks it
# too: each part of all the elements is laid out as one column, inner containers
# built first, and one C call moves them in.
#
# The Julia type a wrapper names (`J` below) has the tree's form: `Dict{String,
# Vector{Int32}}`, `Set{String}`, `Vector{Owned{Node}}`. An optional is `Opt{J}` and
# a variant `OneOf{Tuple{J1, J2}}` there; `valuetype(J)` is the type of the value a
# caller sees (`Union{Nothing, …}`, `Union{…}`).
#
# This module deals in values: addresses, counts, forms. It loads after
# `CxxArrays`, which it hands a level of plain data to.

module CxxContainers

import Libdl
import ..CxxObjects
import ..CxxObjects: Kind, Owned, Moved, Passed, Lent
import ..CxxArrays
import ..CxxClasses
import ..JITManager

"""
The convention of the functions a `Shape` names
(`OwnershipUnit.CONTAINER_VERSION`, which is this number). 2 is 1 and two more
functions, which read one object in place (`CxxElements`).
"""
const CONVENTION = 2

"The convention of a container whose elements have no address (`OwnershipUnit.VALUES_VERSION`, which is this number; `ContainerValues.jl`)."
const VALUES_CONVENTION = 3

"The conventions this runtime serves. A wrapper is generated only for metadata of one of them (`GeneratorCpp._container_plan`)."
const SERVED = 1:3

"A part that is plain data of `size` bytes: its bytes are the value."
struct Plain
    size::Int
end
"A part that is a string: read as a `String`, built from any Julia string."
struct Text end
"A part that is an object: read as a held copy (`CxxObjects.Owned`), built as a copy."
struct Held
    kind::Kind
end

"""
    Shape(kind, version, form, parts, where_symbol, make_symbol, assign_symbol, library,
          [data_symbol, find_symbol, block, writes])

One container type of a wrapped library, as the build's compiler described it
(the metadata's `ownership`, `containers` and `parts`): its ownership `kind`, its
`form` (`:range`, `:set`, `:map`, `:multiset`, `:multimap`, `:optional`,
`:variant`, `:tuple`, `:pair`), what each part of an element is (a `Plain`, a
`Value` where it has no address, a `Text`, a `Held`, a `CxxArrays.Shape` or a `Shape`; a variant has one per
alternative, a tuple one per member), and the three functions the build compiled
for it; and, from convention 2 on, the one that says how many elements one holds and
where they are when they lie one after another (`block`; `writes`: C++ lets them be
written there), and the one that finds an element by its key (empty where the type has
no `find`). Their addresses are found in `library` at first use (`resolve!`), never
when the wrapper is written or precompiled.
"""
mutable struct Shape
    const kind::Kind
    const version::Int
    const form::Symbol
    const parts::Vector{Any}
    const at::Vector{Int}            # where each part's words are among an element's
    const words::Int                 # how many words an element has
    const where_symbol::String
    const make_symbol::String
    const assign_symbol::String
    const library::String
    const data_symbol::String
    const find_symbol::String
    const block::Bool
    const writes::Bool
    const uncopied::String           # the C++ type inside it that C++ cannot copy, or empty: it is read in place alone
    finder::Ptr{Cvoid}
    maker::Ptr{Cvoid}
    assigner::Ptr{Cvoid}
    counter::Ptr{Cvoid}
    lookup::Ptr{Cvoid}
    process::UInt
    checked::Any                     # the Julia type last found to be this shape's
    function Shape(kind::Kind, version, form::Symbol, parts, where_symbol, make_symbol, assign_symbol, library,
                   data_symbol = "", find_symbol = "", block = false, writes = false)
        ps = Any[parts...]
        width = Int[p isa Text ? 2 : 1 for p in ps]
        at = form === :variant ? zeros(Int, length(ps)) : Int[sum(width[1:i-1]; init = 0) for i in eachindex(ps)]
        words = form === :variant ? maximum(width; init = 1) : sum(width; init = 0)
        new(kind, Int(version), form, ps, at, words, String(where_symbol), String(make_symbol), String(assign_symbol),
            String(library), String(data_symbol), String(find_symbol), Bool(block), Bool(writes), _uncopied(ps),
            C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, UInt(0), nothing)
    end
end

function _uncopied(parts)::String
    for p in parts
        p isa Held && !p.kind.copies && return p.kind.name
        p isa Shape && !isempty(p.uncopied) && return p.uncopied
    end
    return ""
end
@noinline _refuse_uncopied(s::Shape) =
    throw(ArgumentError("a C++ `$(s.kind.name)` is not copied into a Julia value: it holds a `$(s.uncopied)`, which C++ cannot copy. " *
                        "`RepliBuild.elements` reads its elements where they are."))

include("ContainerValues.jl")

const _LOCK = ReentrantLock()

"""
    resolve!(shape) -> shape

Find the functions of `shape`, of its kind and of everything inside it, in its
library, once per process. A library built before the wrapper asked for them is
an error that says to build again.
"""
function resolve!(s::Shape)
    s.process == CxxObjects._PROCESS[] && return s
    lock(_LOCK) do
        s.process == CxxObjects._PROCESS[] && return
        CxxObjects.resolve!(s.kind, s.library)
        for p in s.parts
            p isa Held && CxxObjects.resolve!(p.kind, s.library)
            p isa CxxArrays.Shape && CxxArrays.resolve!(p)
            p isa Shape && resolve!(p)
        end
        handle = Libdl.dlopen(s.library)
        find(sym) = begin
            p = Libdl.dlsym(handle, Symbol(sym); throw_error = false)
            p === nothing && error("RepliBuild: `$(s.library)` has no `$sym`, a function its wrapper reads or builds a C++ " *
                                   "`$(s.kind.name)` with. The wrapper and the library are not from the same build: run " *
                                   "RepliBuild.build and RepliBuild.wrap again.")
            Ptr{Cvoid}(p)
        end
        s.finder = find(s.where_symbol)
        s.maker = find(s.make_symbol)
        s.assigner = find(s.assign_symbol)
        s.counter = isempty(s.data_symbol) ? C_NULL : find(s.data_symbol)
        s.lookup = isempty(s.find_symbol) ? C_NULL : find(s.find_symbol)
        s.process = CxxObjects._PROCESS[]
    end
    return s
end

# ── The Julia type of a container ────────────────────────────────────────────

"An optional of what `J` names, in the type a wrapper names a container by."
struct Opt{J} end
"A variant of the alternatives in the tuple type `T`, in the type a wrapper names a container by."
struct OneOf{T<:Tuple} end

"""
    valuetype(J) -> Type

The type of the Julia value a container named `J` is: `J` itself, with `Opt{X}` as
`Union{Nothing, X}` and `OneOf{Tuple{A, B}}` as `Union{A, B}`, at every depth.
"""
valuetype(::Type{J}) where {J} = J
valuetype(::Type{Vector{J}}) where {J} = Vector{valuetype(J)}
valuetype(::Type{Set{J}}) where {J} = Set{valuetype(J)}
valuetype(::Type{Dict{K,V}}) where {K,V} = Dict{valuetype(K),valuetype(V)}
valuetype(::Type{Pair{K,V}}) where {K,V} = Pair{valuetype(K),valuetype(V)}
valuetype(::Type{Opt{J}}) where {J} = Union{Nothing,valuetype(J)}
valuetype(::Type{OneOf{T}}) where {T} = Union{map(valuetype, fieldtypes(T))...}
valuetype(::Type{T}) where {T<:Tuple} = Tuple{map(valuetype, fieldtypes(T))...}

# The type of each part, in the shape's order.
_part_types(::Type{Vector{Pair{K,V}}}, form) where {K,V} = form === :multimap ? (K, V) : (Pair{K,V},)
_part_types(::Type{Vector{J}}, form) where {J} = (J,)
_part_types(::Type{Set{J}}, form) where {J} = (J,)
_part_types(::Type{Dict{K,V}}, form) where {K,V} = (K, V)
_part_types(::Type{Pair{K,V}}, form) where {K,V} = (K, V)
_part_types(::Type{Opt{J}}, form) where {J} = (J,)
_part_types(::Type{OneOf{T}}, form) where {T} = fieldtypes(T)
_part_types(::Type{T}, form) where {T<:Tuple} = fieldtypes(T)
_part_types(::Type, form) = ()

const _FORMS = Dict{Symbol,Any}(:range => Vector, :multiset => Vector, :multimap => Vector, :set => Set, :map => Dict,
                                :optional => Opt, :variant => OneOf, :tuple => Tuple, :pair => Pair)

@noinline _refuse_shape(@nospecialize(J), s::Shape) =
    error("RepliBuild: the wrapper passes a C++ `$(s.kind.name)` as `$J`, and the library says it is a $(s.form) of " *
          "$(length(s.parts)) part(s) of other types or sizes. The wrapper and the library are not from the same build: " *
          "run RepliBuild.build and RepliBuild.wrap again.")

_fits(::Type{J}, p::Plain) where {J} = J === Nothing || (isbitstype(J) && sizeof(J) == p.size)
_fits(::Type{J}, p::Text) where {J} = J === String
_fits(::Type{J}, p::Held) where {J} = J <: Owned && J isa DataType && isbitstype(J.parameters[1]) && sizeof(J.parameters[1]) == p.kind.size
_fits(::Type{J}, p::CxxArrays.Shape) where {J} = J <: Vector && (CxxArrays._checked(J, p); true)
_fits(::Type{J}, p::Shape) where {J} = (_check(J, p); true)
function _check(::Type{J}, s::Shape) where {J}
    want = get(_FORMS, s.form, Union{})
    ts = _part_types(J, s.form)
    (J <: want && length(ts) == length(s.parts) && all(((t, p),) -> _fits(t, p), zip(ts, s.parts))) || _refuse_shape(J, s)
    return
end
# `J` is what `shape` describes, and its functions are found.
function _ready(::Type{J}, s::Shape) where {J}
    s.checked === J || (_check(J, s); s.checked = J)
    return resolve!(s)
end

# ── Reading one ──────────────────────────────────────────────────────────────

@noinline _where_failed(s::Shape, n) =
    n == -2 ? error("a C++ `$(s.kind.name)` holds no value of any of its alternatives (an earlier assignment to it threw).") :
              error("asking a C++ `$(s.kind.name)` for its elements threw a C++ exception.")
@noinline _changed(s::Shape, a, b) =
    error("a C++ `$(s.kind.name)` said it holds $a element(s) and then $b: something else changed it while it was read.")

# Every word of every element of the object at `obj`, and how many elements (a
# variant: which alternative). One call for a small one, two for a large one.
function _words(s::Shape, obj::Ptr{Cvoid})
    single = s.form in (:optional, :variant, :tuple, :pair)
    buf = Vector{Ptr{Cvoid}}(undef, single ? s.words : 16 * s.words)
    n = ccall(s.finder, Clonglong, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Csize_t), obj, buf, length(buf))
    n < 0 && _where_failed(s, n)
    if !single && n * s.words > length(buf)
        resize!(buf, n * s.words)
        m = ccall(s.finder, Clonglong, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Csize_t), obj, buf, length(buf))
        m < 0 && _where_failed(s, m)
        m == n || _changed(s, n, m)
    end
    return (Int(n), buf)
end

# One part of `n` elements: the words of the first are at `at + 1`, and each next
# element's `step` words on.
_column(::Type{Nothing}, ::Plain, s::Shape, buf, at::Int, step::Int, n::Int) = Nothing[nothing for _ in 1:n]
function _column(::Type{E}, ::Plain, s::Shape, buf, at::Int, step::Int, n::Int) where {E}
    v = Vector{E}(undef, n)
    for i in 1:n
        @inbounds v[i] = unsafe_load(Ptr{E}(buf[at + 1 + (i - 1) * step]))
    end
    return v
end
function _column(::Type{String}, ::Text, s::Shape, buf, at::Int, step::Int, n::Int)
    v = Vector{String}(undef, n)
    for i in 1:n
        k = at + 1 + (i - 1) * step
        len = UInt(@inbounds buf[k + 1])
        @inbounds v[i] = len == 0 ? "" : unsafe_string(Ptr{UInt8}(buf[k]), len)
    end
    return v
end
# An object: a copy made by its own copy constructor, which Julia ends.
function _column(::Type{Owned{T}}, p::Held, s::Shape, buf, at::Int, step::Int, n::Int) where {T}
    v = Vector{Owned{T}}(undef, n)
    i = 0
    try
        while i < n
            o = CxxObjects.slot(T, p.kind, s.library)
            rc = GC.@preserve o ccall(p.kind.copier, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), pointer_from_objref(o), buf[at + 1 + i * step])
            rc == 0 || CxxObjects._copy_failed(p.kind, rc)
            v[i + 1] = CxxObjects.born!(o)
            i += 1
        end
    catch
        for k in i:-1:1
            CxxObjects.release!(v[k])
        end
        rethrow()
    end
    return v
end
_column(::Type{E}, p::CxxArrays.Shape, s::Shape, buf, at::Int, step::Int, n::Int) where {E} =
    E[CxxArrays.read(E, p, buf[at + 1 + (i - 1) * step]) for i in 1:n]
function _column(::Type{E}, p::Shape, s::Shape, buf, at::Int, step::Int, n::Int) where {E}
    v = Vector{valuetype(E)}(undef, n)
    for i in 1:n
        v[i] = _read(E, p, buf[at + 1 + (i - 1) * step])
    end
    return v
end

@noinline _merged(s::Shape, n, m) =
    error("a C++ `$(s.kind.name)` holds $n elements of which only $m are different to Julia. Read the C++ object itself " *
          "(the function's `_held` or `_ptr` form).")

_one(::Type{E}, s::Shape, k::Int, buf) where {E} = _column(E, s.parts[k], s, buf, s.at[k], s.words, 1)[1]

function _read(::Type{Vector{E}}, s::Shape, obj::Ptr{Cvoid}) where {E}
    gives_values(s) && return _values(E, s, obj)
    (n, buf) = _words(s, obj)
    s.form === :multimap || return _column(E, s.parts[1], s, buf, 0, s.words, n)::Vector{valuetype(E)}
    (K, V) = _part_types(Vector{E}, :multimap)
    return _pairs(valuetype(E), _column(K, s.parts[1], s, buf, s.at[1], s.words, n),
                  _column(V, s.parts[2], s, buf, s.at[2], s.words, n))
end
_pairs(::Type{P}, ks, vs) where {P} = P[P(ks[i], vs[i]) for i in eachindex(ks)]
function _read(::Type{Set{E}}, s::Shape, obj::Ptr{Cvoid}) where {E}
    if gives_values(s)
        vs = _values(E, s, obj)
        r = Set{E}(vs)
        length(r) == length(vs) || _merged(s, length(vs), length(r))
        return r
    end
    (n, buf) = _words(s, obj)
    r = Set{valuetype(E)}(_column(E, s.parts[1], s, buf, 0, s.words, n))
    length(r) == n || _merged(s, n, length(r))
    return r
end
function _read(::Type{Dict{K,V}}, s::Shape, obj::Ptr{Cvoid}) where {K,V}
    (n, buf) = _words(s, obj)
    d = _filled(Dict{valuetype(K),valuetype(V)}(), _column(K, s.parts[1], s, buf, s.at[1], s.words, n),
                _column(V, s.parts[2], s, buf, s.at[2], s.words, n))
    length(d) == n || _merged(s, n, length(d))
    return d
end
function _filled(d::Dict, ks, vs)
    sizehint!(d, length(ks))
    for i in eachindex(ks)
        d[ks[i]] = vs[i]
    end
    return d
end
function _read(::Type{Opt{E}}, s::Shape, obj::Ptr{Cvoid}) where {E}
    (n, buf) = _words(s, obj)
    return n == 0 ? nothing : _one(E, s, 1, buf)
end
function _read(::Type{OneOf{T}}, s::Shape, obj::Ptr{Cvoid}) where {T}
    (which, buf) = _words(s, obj)
    return _one(fieldtype(T, which + 1), s, which + 1, buf)
end
function _read(::Type{Pair{K,V}}, s::Shape, obj::Ptr{Cvoid}) where {K,V}
    (_, buf) = _words(s, obj)
    return Pair{valuetype(K),valuetype(V)}(_one(K, s, 1, buf), _one(V, s, 2, buf))
end
function _read(::Type{T}, s::Shape, obj::Ptr{Cvoid}) where {T<:Tuple}
    (_, buf) = _words(s, obj)
    return ntuple(k -> _one(fieldtype(T, k), s, k, buf), Val(fieldcount(T)))::valuetype(T)
end

"""
    read(J, shape, p) -> valuetype(J)

The Julia value of the C++ container at `p`, whose type `shape` describes and `J`
names (`Dict{String, Vector{Int32}}`): a copy, made by asking the object where its
elements are, level by level. The object is left as it is, and no later change to
it reaches the copy. An element that is an object of a class is a held copy of
it (`CxxObjects.Owned`).

This is the one way a container is read, wherever its address comes from: a
return, a reference the library gave, a member of an object.
"""
function read(::Type{J}, s::Shape, p::Ptr) where {J}
    p == C_NULL && throw(ArgumentError("a null pointer was given where a C++ `$(s.kind.name)` is read."))
    isempty(s.uncopied) || _refuse_uncopied(s)
    _ready(J, s)
    return _read(J, s, Ptr{Cvoid}(p))::valuetype(J)
end

"""
    read_value(J, shape, x) -> valuetype(J)

`read` for a container a call returned by its bytes: `x`, the wrapper's struct of
one, which C++ copies by its bytes too.
"""
function read_value(::Type{J}, s::Shape, x) where {J}
    r = Ref(x)
    return GC.@preserve r read(J, s, Base.unsafe_convert(Ptr{Cvoid}, r))
end

"""
    take!(J, shape, slot) -> valuetype(J)

The end of a wrapper call returning a container by value: the C++ object is in
`slot` (`CxxObjects.slot`), where the callee built it. It is read, and its
destructor runs, even when the read throws.
"""
function take!(::Type{J}, s::Shape, o::Owned) where {J}
    CxxObjects.live!(o)
    try
        return GC.@preserve o read(J, s, Ptr{Cvoid}(pointer_from_objref(o)))
    finally
        CxxObjects.release!(o)
    end
end

# ── Building one ─────────────────────────────────────────────────────────────

# One part of every element, laid out for C++: where the first is, how far the
# next, what holds the memory, and how many objects in it are to be ended by what.
struct Column
    p::Ptr{Cvoid}
    stride::Csize_t
end
mutable struct Block
    const column::Column
    const data::Any
    const keep::Any
    const kind::Union{Nothing,Kind}
    built::Int
end
Block(data::Vector, stride::Int, keep, kind) = Block(Column(Ptr{Cvoid}(pointer(data)), stride), data, keep, kind, 0)

# End the objects in a block, last first: C++ moved out of them, or never saw them.
function _end!(b::Block)
    k = b.kind
    while b.built > 0
        b.built -= 1
        (k !== nothing && k.ends) &&
            GC.@preserve b ccall(k.ender, Cvoid, (Ptr{Cvoid},), b.column.p + b.built * b.column.stride)
    end
    return
end

@noinline _refuse_text(s::Shape, @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given inside a C++ `$(s.kind.name)` where it holds a string: a Julia string goes there."))
@noinline _refuse_nothing(s::Shape, @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given inside a C++ `$(s.kind.name)` where it holds an empty value: `nothing` goes there."))
@noinline _refuse_form(s::Shape, @nospecialize(x), what) =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes a `$(s.kind.name)`: $what goes there."))
@noinline _make_failed(s::Shape, rc, n) =
    rc == 3 && s.form in (:set, :map) ?
        throw(ArgumentError("a C++ `$(s.kind.name)` made from $n element(s) holds fewer: two of them are equal to C++. Nothing " *
                            "was passed and the function was not called.")) :
        error(rc == 1 ? "building a C++ `$(s.kind.name)` from $n element(s) threw a C++ exception; the function was not called." :
              rc == 3 ? "a C++ `$(s.kind.name)` built from $n element(s) does not hold them; it was ended and the function was not called." :
                        "a C++ `$(s.kind.name)` cannot be built from its elements (status $rc); the function was not called.")

function _block(::Type{Nothing}, p::Plain, s::Shape, xs, n::Int)
    for x in xs
        x === nothing || _refuse_nothing(s, x)
    end
    return Block(zeros(UInt8, n * p.size), p.size, nothing, nothing)
end
function _block(::Type{E}, p::Plain, s::Shape, xs, n::Int) where {E}
    v = Vector{E}(undef, n)
    i = 0
    for x in xs
        v[i += 1] = CxxArrays._element(E, x)
    end
    return Block(v, sizeof(E), nothing, nothing)
end
function _block(::Type{String}, ::Text, s::Shape, xs, n::Int)
    held = Vector{String}(undef, n)
    cells = Vector{CxxArrays.In}(undef, n)
    i = 0
    for x in xs
        x isa AbstractString || _refuse_text(s, x)
        t = x isa String ? x : String(x)::String
        held[i += 1] = t
        cells[i] = CxxArrays.In(Ptr{Cvoid}(pointer(t)), sizeof(t))
    end
    return Block(cells, sizeof(CxxArrays.In), held, nothing)
end
# Objects, arrays and containers: each built in the block, all ended together.
_kind_of(p::Held) = p.kind
_kind_of(p::Union{Shape,CxxArrays.Shape}) = p.kind
function _block(::Type{E}, p, s::Shape, xs, n::Int) where {E}
    k = _kind_of(p)
    b = Block(Vector{UInt8}(undef, max(n * k.size, 1)), k.size, nothing, k)
    try
        for x in xs
            GC.@preserve b _put!(E, p, b.column.p + b.built * k.size, x)
            b.built += 1
        end
    catch
        _end!(b)
        rethrow()
    end
    return b
end

# An element that is an object: a copy of what a by-value parameter of the type
# takes, or the object itself given with `move`, which is spent.
_put!(::Type{Owned{T}}, p::Held, dst::Ptr{Cvoid}, x) where {T} = _put_object!(T, p.kind, dst, x)
_put_object!(::Type{T}, k::Kind, dst::Ptr{Cvoid}, x) where {T} = (CxxObjects.copy_into!(T, k, dst, x); nothing)
function _put_object!(::Type{T}, k::Kind, dst::Ptr{Cvoid}, m::Moved{T}) where {T}
    o = CxxObjects._alive(m.object)
    CxxObjects._kind(o).name == k.name || CxxObjects._refuse_kind(k, o)
    rc = GC.@preserve o ccall(k.mover, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), dst, pointer_from_objref(o))
    rc == 0 || CxxObjects._copy_failed(k, rc)
    CxxObjects._spend(o)
    return nothing
end
function _put!(::Type{E}, p::CxxArrays.Shape, dst::Ptr{Cvoid}, x) where {E}
    x isa Union{Owned,Moved} && return _put_object!(NTuple{p.kind.size,UInt8}, p.kind, dst, x)
    CxxArrays._elements(x) || CxxArrays._refuse_elements(E, x)
    keep = Any[]
    (q, n) = CxxArrays._lower!(keep, E, x)
    rc = GC.@preserve keep ccall(p.maker, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), dst, q, n)
    rc == 0 || CxxArrays._build_failed(p, rc, n)
    return nothing
end
function _put!(::Type{E}, p::Shape, dst::Ptr{Cvoid}, x) where {E}
    (x isa Union{Owned,Moved} && _same_kind(p, x)) && return _put_object!(_held_type(x), p.kind, dst, x)
    _make!(E, p, dst, x)
    return nothing
end
_held_type(::Union{Owned{T},Moved{T}}) where {T} = T
_same_kind(s::Shape, x::Owned) = CxxObjects._kind(x).name == s.kind.name
_same_kind(s::Shape, x::Moved) = _same_kind(s, x.object)

# Build at `dst` from `n` elements given part by part; `which` is a variant's.
function _construct!(s::Shape, dst::Ptr{Cvoid}, n::Int, which::Int, columns)
    blocks = Block[]
    try
        for (E, p, xs) in columns
            push!(blocks, _block(E, p, s, xs, n))
        end
        cols = Column[b.column for b in blocks]
        rc = GC.@preserve blocks ccall(s.maker, Cint, (Ptr{Cvoid}, Ptr{Column}, Csize_t, Csize_t), dst, cols, n, which)
        rc == 0 || _make_failed(s, rc, n)
    finally
        foreach(_end!, Iterators.reverse(blocks))
    end
    return nothing
end

_iterable(x) = !(x isa Union{AbstractString,Number,AbstractChar,Symbol,Owned,Moved,Ptr,Base.RefValue,Nothing}) &&
               !CxxArrays.is_object(x) && applicable(iterate, x)
_listed(x::Union{AbstractArray,Tuple,AbstractSet}) = x
_listed(x) = collect(x)

# A sequence, or equal ones kept: in the order given.
function _make!(::Type{Vector{E}}, s::Shape, dst::Ptr{Cvoid}, x) where {E}
    _iterable(x) || _refuse_form(s, x, s.form === :multimap ? "a vector of pairs" : "a vector")
    s.form === :multimap && return _make_entries!(_part_types(Vector{E}, :multimap), s, dst, x)
    xs = _listed(x)
    return _construct!(s, dst, length(xs), 0, ((E, s.parts[1], xs),))
end
function _make!(::Type{Set{E}}, s::Shape, dst::Ptr{Cvoid}, x) where {E}
    _iterable(x) || _refuse_form(s, x, "a set")
    xs = x isa AbstractSet ? x : unique(x)
    return _construct!(s, dst, length(xs), 0, ((E, s.parts[1], xs),))
end
# A map: a Julia dictionary's entries. Any other iterable of pairs is what `Dict`
# makes of it (the last of two entries with one key).
function _make!(::Type{Dict{K,V}}, s::Shape, dst::Ptr{Cvoid}, x) where {K,V}
    (x isa AbstractDict || _iterable(x)) || _refuse_form(s, x, "a dictionary")
    return _make_entries!((K, V), s, dst, x isa AbstractDict ? x : _entries_kept(s, x))
end
@noinline _refuse_entry(s::Shape, @nospecialize(e)) =
    throw(ArgumentError("a `$(typeof(e))` was given as an entry of a C++ `$(s.kind.name)`: `key => value` goes there."))
function _entry(s::Shape, e)
    e isa Pair && return e
    (e isa Tuple && length(e) == 2) || _refuse_entry(s, e)
    return e[1] => e[2]
end
function _entries_kept(s::Shape, x)
    d = Dict{Any,Any}()
    for e in x
        (k, v) = _entry(s, e)
        d[k] = v
    end
    return d
end
function _make_entries!((K, V), s::Shape, dst::Ptr{Cvoid}, x)
    es = x isa AbstractDict ? nothing : [_entry(s, e) for e in x]
    ks = es === nothing ? collect(keys(x)) : map(first, es)
    vs = es === nothing ? collect(values(x)) : map(last, es)
    return _construct!(s, dst, length(ks), 0, ((K, s.parts[1], ks), (V, s.parts[2], vs)))
end
# An optional: `nothing`, or a value. `Some(x)` is `x`, where `x` could be taken for
# something else (a pointer, `nothing` itself).
function _make!(::Type{Opt{E}}, s::Shape, dst::Ptr{Cvoid}, x) where {E}
    x === nothing && return _construct!(s, dst, 0, 0, ((E, s.parts[1], ()),))
    return _construct!(s, dst, 1, 0, ((E, s.parts[1], (x isa Some ? something(x) : x,)),))
end
function _make!(::Type{OneOf{T}}, s::Shape, dst::Ptr{Cvoid}, x) where {T}
    v = x isa Some ? something(x) : x
    i = _alternative(T, s, v)
    return _construct!(s, dst, 1, i - 1, ((fieldtype(T, i), s.parts[i], (v,)),))
end
function _make!(::Type{Pair{K,V}}, s::Shape, dst::Ptr{Cvoid}, x) where {K,V}
    (x isa Pair || (x isa Tuple && length(x) == 2)) || _refuse_form(s, x, "a pair")
    return _construct!(s, dst, 1, 0, ((K, s.parts[1], (x[1],)), (V, s.parts[2], (x[2],))))
end
function _make!(::Type{T}, s::Shape, dst::Ptr{Cvoid}, x) where {T<:Tuple}
    n = fieldcount(T)
    ((x isa Tuple && length(x) == n) || (x isa Pair && n == 2)) || _refuse_form(s, x, "a tuple of $n")
    return _construct!(s, dst, 1, 0, ntuple(k -> (fieldtype(T, k), s.parts[k], (x[k],)), n))
end

# How well a Julia value is an alternative: 3 exactly it, 2 a value of its sort,
# 1 one that converts, 0 not at all.
_fit(::Type{E}, ::Plain, x) where {E} =
    E === Nothing ? (x === nothing ? 3 : 0) :
    x isa E ? 3 :
    E === Bool || x isa Bool ? 0 :
    E <: Union{Integer,Base.Enum} ? (x isa Integer ? (E <: Integer ? 2 : 1) : 0) :
    E <: AbstractFloat ? (x isa AbstractFloat ? 2 : x isa Integer ? 1 : 0) :
    E <: Ptr ? (x isa Ptr ? 2 : 0) : 0
_fit(::Type, ::Text, x) = x isa AbstractString ? 3 : 0
_fit(::Type{Owned{T}}, p::Held, x) where {T} =
    x isa Union{Owned,Moved} ? (CxxObjects._kind(x isa Moved ? x.object : x).name == p.kind.name ? 3 : 0) : x isa T ? 2 :
    _owns(x, p.kind) ? 3 : 0
# Whether `x` is an object that owns one of the class (`Managed<X>`, a factory's struct).
_owns(x, k::Kind) = ismutable(x) && hasfield(typeof(x), :handle) &&
    (C = CxxClasses.class_of(JITManager.held_class(typeof(x))); C !== nothing && CxxClasses.same_name(C.name, Symbol(k.name)))
_fit(::Type{E}, p::CxxArrays.Shape, x) where {E} = x isa E ? 3 : CxxArrays._elements(x) ? 2 : 0
function _fit(::Type{E}, p::Shape, x) where {E}
    x isa Union{Owned,Moved} && _same_kind(p, x) && return 3
    p.form in (:range, :multiset, :multimap) && return x isa AbstractVector ? (x isa valuetype(E) ? 3 : 2) : 0
    p.form === :set && return x isa AbstractSet ? 2 : 0
    p.form === :map && return x isa AbstractDict ? 2 : 0
    p.form === :optional && return x === nothing ? 3 : _fit(_part_types(E, p.form)[1], p.parts[1], x)
    p.form === :variant && return maximum(k -> _fit(_part_types(E, p.form)[k], p.parts[k], x), eachindex(p.parts))
    p.form === :pair && return x isa Pair ? 2 : 0
    return x isa Tuple && length(x) == length(p.parts) ? 2 : 0
end
@noinline _refuse_alternative(@nospecialize(T), s::Shape, @nospecialize(x), several) =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes a `$(s.kind.name)`, " *
                        (several ? "and it could be more than one of its alternatives as well as another. Pass a value of exactly " *
                                   "the type meant: " : "and it is none of its alternatives: ") *
                        join(("`$(valuetype(t))`" for t in fieldtypes(T)), ", ") * "."))
function _alternative(::Type{T}, s::Shape, x) where {T}
    best = 0
    at = 0
    tied = false
    for i in 1:fieldcount(T)
        f = _fit(fieldtype(T, i), s.parts[i], x)
        f == 0 && continue
        # (Two alternatives of one Julia type: the first, as C++ has no better.)
        f > best ? ((best, at, tied) = (f, i, false)) : (f == best && f < 3) && (tied = true)
    end
    (at == 0 || tied) && _refuse_alternative(T, s, x, tied)
    return at
end

"""
    build!(J, shape, dst, x) -> nothing

Build at `dst`, storage for one object of `shape`'s type, the C++ container the
Julia value `x` is. What is built is the caller's to end. An error builds nothing.
"""
function build!(::Type{J}, s::Shape, dst::Ptr, x) where {J}
    _ready(J, s)
    _make!(J, s, Ptr{Cvoid}(dst), x)
    return nothing
end

"""
    assign!(J, shape, p, x) -> nothing

Build the C++ container the Julia value `x` is and move-assign it over the one at
`p`: what is there afterwards is the library's object, with the new contents.
"""
function assign!(::Type{J}, s::Shape, p::Ptr, x) where {J}
    p == C_NULL && throw(ArgumentError("a null pointer was given where a C++ `$(s.kind.name)` is assigned."))
    o = _built(J, NTuple{s.kind.size,UInt8}, s, x)
    try
        rc = GC.@preserve o ccall(s.assigner, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), p, pointer_from_objref(o))
        rc == 0 || error(rc == 2 ? "a C++ `$(s.kind.name)` cannot be assigned (C++ gives it no move assignment)." :
                                   "assigning a C++ `$(s.kind.name)` threw a C++ exception.")
    finally
        CxxObjects.release!(o)
    end
    return nothing
end

# The container `x` is, in storage of its own, which Julia ends if nothing else does.
function _built(::Type{J}, ::Type{T}, s::Shape, x) where {J,T}
    _ready(J, s)
    o = CxxObjects.slot(T, s.kind, s.library)
    GC.@preserve o _make!(J, s, Ptr{Cvoid}(pointer_from_objref(o)), x)
    return CxxObjects.born!(o)
end

# ── A parameter ──────────────────────────────────────────────────────────────

# Whether `x` is a Julia value of the container, and not an object the position
# took before there were any: an object Julia holds, its own bytes (`T`), an
# address, an STL wrapper's object.
function _is_value(s::Shape, ::Type{T}, x) where {T}
    x isa T && return false
    if s.form in (:optional, :variant)
        x isa Union{Owned,Moved} && return !_same_kind(s, x)
        return !(x isa Union{Ptr,Base.RefValue})
    end
    return x isa AbstractDict ? !CxxArrays.is_object(x) : _iterable(x)
end

@noinline _refuse_other_form(s::Shape, @nospecialize(x), what) =
    throw(ArgumentError("a `$(typeof(x))` was given to a function of several overloads, where this one takes a C++ `$(s.kind.name)`: " *
                        "$what goes there. (Where a function has one form only, any collection does.)"))

"""
    formed(shape, x) -> x

`x`, where it may be a value of `shape`'s container at a function several C++
functions share the name of: a dictionary for a map, a set for a set, a vector for a
sequence. Another collection is an `ArgumentError`: it would be converted for whichever
overload Julia's dispatch left it to. Anything that is no collection passes through.
"""
function formed(s::Shape, x)
    v = x isa Base.RefValue && isassigned(x) ? x[] : x
    (s.form in (:optional, :variant) || !(_iterable(v) || v isa AbstractDict)) && return x
    s.form === :map ? (v isa AbstractDict || _refuse_other_form(s, v, "a dictionary")) :
    s.form === :set ? (v isa AbstractSet || _refuse_other_form(s, v, "a set")) :
                      (v isa AbstractVector || _refuse_other_form(s, v, "a vector"))
    return x
end

"""
    container_arg(J, T, shape, P, by_value, x) -> CxxObjects.Passed{T}

What a wrapper passes where C++ takes a container by value (through an address), by
`const&` or by `&&`, for the Julia argument `x`:

  * a Julia value of the container (a dictionary, a set, a vector, a value or
    `nothing`; or a `Ref` of a collection): a C++ object of `shape` built from a
    copy of it, which `CxxObjects.settle!` ends after the call;
  * anything else, as the position took it before: by value what
    `CxxObjects.byvalue` takes, by reference what `JITManager.pointer_arg(P, x)`
    takes.

`T` is the Julia type the object's bytes have.
"""
function container_arg(::Type{J}, ::Type{T}, s::Shape, ::Type{P}, by_value::Bool, x) where {J,T,P}
    v = _inside(J, s, T, x)
    if v !== nothing
        o = _built(J, T, s, something(v))
        return Passed{T}(pointer_from_objref(o), o, o, nothing)
    end
    by_value && return CxxObjects.byvalue(T, s.kind, s.library, x)
    a = JITManager.pointer_arg(P, x)
    return Passed{T}(a.ptr, a.keep, nothing, nothing)
end
# The Julia value to build from, as `Some`, or `nothing` where `x` is an object.
# A `Ref` of a value is that value, as it is what a returned object is passed on in;
# a `Ref` of anything else (the object's own bytes) is an address.
function _inside(::Type{J}, s::Shape, ::Type{T}, x) where {J,T}
    _is_value(s, T, x) && return Some(x)
    (x isa Base.RefValue && isassigned(x) && _is_value(s, T, x[])) || return nothing
    return s.form in (:optional, :variant) && _fit(J, s, x[]) == 0 ? nothing : Some(x[])
end

"""
    given(W, J, T, shape, x) -> x

`x`, where a position that took only `W` before it took Julia values may take it: a
`W`, a Julia value of `shape`'s container, or an object of the type. Anything else is
an `ArgumentError`, as it had no method: a pointer or a `Ref` to another type would be
read as the container. (A wrapper writes this where the parameter is `::Any` now.)
"""
function given(::Type{W}, ::Type{J}, ::Type{T}, s::Shape, x) where {W,J,T}
    (x isa W || _inside(J, s, T, x) !== nothing || (x isa Union{Owned,Moved} && _same_kind(s, x))) && return x
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes a `$(s.kind.name)`: a Julia value of it goes there, or a `$W`."))
end

"""
    container_lent(J, S, shape, x) -> CxxObjects.Lent

`container_arg` where the thunk makes the by-value argument itself, by the type's
own copy constructor, from a value of the wrapper's struct `S` or an object held
as one: the object built for the call is lent and ended after it.
"""
function container_lent(::Type{J}, ::Type{S}, s::Shape, x) where {J,S}
    v = _inside(J, s, S, x)
    v === nothing && return CxxObjects.lend(S, s.kind, s.library, x)
    o = _built(J, S, s, something(v))
    return Lent{Owned{S},S}(o, o)
end

"""
    container_value(J, S, shape, x)

`container_arg` where the call takes the container's bytes, as the wrapper's struct
`S` (an optional of plain data: C++ copies it by its bytes and there is nothing to
end). Anything that is no Julia value of the container goes as it came.
"""
function container_value(::Type{J}, ::Type{S}, s::Shape, x) where {J,S}
    v = _inside(J, s, S, x)
    v === nothing && return x
    o = _built(J, S, s, something(v))
    return o[]
end

# ── A container the library writes ───────────────────────────────────────────

"""
    InOut{T,J}

One argument for a container C++ takes by a reference that is not `const`: `ptr`,
what the call is given; `keep`, what holds the storage behind it; `temp`, the C++
object built from the caller's Julia collection, which `settle!` ends; `target`,
that collection, which `written!` overwrites with what the call left in `temp`
(`nothing` where the caller passed a C++ object); and the container's `shape`.
"""
struct InOut{T,J}
    ptr::Ptr{Cvoid}
    keep::Any
    temp::Union{Nothing,Owned{T}}
    target::Any
    shape::Shape
end

@noinline _refuse_out(s::Shape, @nospecialize(x)) =
    throw(ArgumentError("a `$(typeof(x))` was given where C++ takes a `$(s.kind.name)` it writes (a reference that is not " *
                        "`const`). What the function leaves there is written back into the Julia value, which has to be a " *
                        (s.form === :map ? "`Dict`" : s.form === :set ? "`Set`" :
                         s.form in (:optional, :variant) ? "`Ref` that can hold any result (`Ref{Any}(x)`)" : "`Vector`") *
                        ". Pass one, and read the result from it."))

_writable(::Type{J}, s::Shape, x) where {J} = s.form === :map ? x isa Dict : s.form === :set ? x isa Set :
                         s.form in (:optional, :variant) ? false : x isa Vector || (x isa BitVector && J === Vector{Bool})
# (A `Ref` of a plain element is an address, as it was; one that can hold `nothing`
# or several types is no C object's.)
_result_ref(s::Shape, x) = s.form in (:optional, :variant) && x isa Base.RefValue && isassigned(x) && !isconcretetype(eltype(x))

"""
    container_inout(J, T, shape, P, x) -> InOut{T,J}

What a wrapper passes where C++ takes a container by a reference that is not
`const`, for the Julia argument `x`: for a `Dict`, `Set` or `Vector` (or a `Ref` of
one; a `BitVector` where the elements are `Bool`; for an optional or a variant a `Ref` that can hold any result) a C++ object
built from a copy of it, which `written!` reads back into it once the call has
returned. Any other Julia value of the container is an `ArgumentError`, since the
result could not be written into it. An object goes as it always did, and is
written where it is.
"""
function container_inout(::Type{J}, ::Type{T}, s::Shape, ::Type{P}, x) where {J,T,P}
    if _result_ref(s, x)
        o = _built(J, T, s, x[])
        return InOut{T,J}(pointer_from_objref(o), o, o, x, s)
    end
    t = x isa Base.RefValue && isassigned(x) && _writable(J, s, x[]) ? x[] : x
    if _writable(J, s, t)
        o = _built(J, T, s, t)
        return InOut{T,J}(pointer_from_objref(o), o, o, t, s)
    end
    _inside(J, s, T, x) === nothing || _refuse_out(s, x)
    a = JITManager.pointer_arg(P, x)
    return InOut{T,J}(a.ptr, a.keep, nothing, nothing, s)
end

"""
    written!(a::InOut, result) -> result

The call has returned: overwrite the caller's Julia collection with what the
function left in the C++ one, and pass the call's `result` on. A wrapper writes
`written!(a, <the call>)`, so a call that throws leaves the collection as it was.
A result that does not convert to the collection's own types is that conversion's
error, raised with the collection untouched.
"""
function written!(a::InOut{T,J}, result) where {T,J}
    a.target === nothing && return result
    new = GC.@preserve a read(J, a.shape, a.ptr)
    _write_back!(a.target, new)
    return result
end
_write_back!(x::Base.RefValue, new) = (x[] = new; nothing)
_write_back!(x::BitVector, new::Vector{Bool}) = (resize!(x, length(new)); copyto!(x, new); nothing)
function _write_back!(x::Vector{E}, new::Vector) where {E}
    v = new isa Vector{E} ? new : E[_converted(E, e) for e in new]
    resize!(x, length(v))
    copyto!(x, v)
    return
end
function _write_back!(x::Set{E}, new::Set) where {E}
    v = new isa Set{E} ? new : Set{E}(_converted(E, e) for e in new)
    empty!(x)
    union!(x, v)
    return
end
function _write_back!(x::Dict{K,V}, new::Dict) where {K,V}
    d = new isa Dict{K,V} ? new : Dict{K,V}(_converted(K, k) => _converted(V, v) for (k, v) in new)
    empty!(x)
    merge!(x, d)
    return
end
_converted(::Type{E}, e) where {E} = e isa Base.Enum && E <: Integer ? E(e) : convert(E, e)

"After the call, whether it returned or threw: end the C++ object built for it. Nothing for an object the caller passed."
settle!(a::InOut) = (a.temp === nothing || CxxObjects.release!(a.temp); nothing)

"""
    distinct_outputs(xs...) -> nothing

Refuse one Julia collection given at two parameters of one call that the function
writes, before anything is built (`CxxArrays.distinct_outputs`, for collections of
every kind).
"""
function distinct_outputs(xs...)
    target(x) = x isa Base.RefValue && isassigned(x) && x[] isa Union{Vector,BitVector,Dict,Set} ? x[] : x
    for i in 1:length(xs), j in i+1:length(xs)
        (a, b) = (target(xs[i]), target(xs[j]))
        (a isa Union{Vector,BitVector,Dict,Set,Base.RefValue} && a === b) &&
            throw(ArgumentError("one Julia collection was given at two parameters the function writes. C++ would see one " *
                                "object at both and a wrapper passes two copies, so the result would be whichever " *
                                "was written back last. Pass two, or one C++ object (from a `_held` function) " *
                                "where one object is meant."))
    end
    return nothing
end

# ── An element of a list of initial values that is one (a `std::pair`) ──────

CxxArrays._element_kind(s::Shape) = s.kind
CxxArrays._resolve_element!(s::Shape, library) = resolve!(s)
CxxArrays._is_built_from(s::Shape, ::Type{J}) where {J} = (_ready(J, s); true)
CxxArrays._build_element!(::Type{J}, s::Shape, p::Ptr{Cvoid}, x) where {J} = _put!(J, s, p, x)

end # module CxxContainers
