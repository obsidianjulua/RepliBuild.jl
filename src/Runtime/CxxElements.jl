# CxxElements.jl — the elements of a C++ container read where they are, and a container
# that lasts.
#
# `CxxArrays.read` and `CxxContainers.read` copy a container into a Julia collection.
# `elements(x)` copies nothing: it is a view of the C++ object, which asks the object
# where its elements are EVERY time one is read. The library may have resized it since,
# and an address kept from before would be freed memory. So a view holds a `place` and
# never an address: the owner and how far into it the container is (`Root`), an element
# of another view by its index (`Inner`), or an element of a map, a set or a list
# (`Entry`), which is looked for again on every use.
#
# How a container is asked is the build's compiler's: `arrdata` for an array of plain
# data or text (`CxxArrays.Shape`), `ctrdata`, `ctrwhere` and `ctrfind` for any other
# (`CxxContainers.Shape`). No layout is known here.
#
# What an object is, by its kind or by the type of the pointer the library gave, is what
# a generated wrapper says of it (`holds!`, `contents`, `At`). It loads after
# `CxxMembers`, whose forms say what a member is.

module CxxElements

import ..CxxObjects
import ..CxxObjects: Kind, Owned
import ..CxxArrays
import ..CxxContainers
import ..CxxMembers

export elements

"What a type a wrapper describes holds: `J`, the Julia type a copy of one is named by, and its shape."
struct Contents{J,S}
    shape::S
end
Contents{J}(s::S) where {J,S} = Contents{J,S}(s)

"""
    At{W}

What a pointer to a container the wrapper has no struct for points at, in the type of
the pointer a function returns (`Ptr{X}`, `X <: At{W}`): a wrapper defines one such type
per container. `W` is whether C++ lets one write through it (`T&` and not `const T&`).
"""
abstract type At{W} end

"`contents(T)`: what the type `T` of a wrapper is a container of (`Contents`), or `nothing`. A wrapper defines a method per container."
contents(::Type) = nothing

"""
    holds!(shape, J) -> shape

Say that an object of `shape`'s kind that Julia holds is that container. A wrapper writes
one line per container, after its structs, which `J` may name.
"""
holds!(s::Union{CxxArrays.Shape,CxxContainers.Shape}, ::Type{J}) where {J} = (s.kind.contents = Contents{J}(s); s)

const _CONST = "the library gave it as `const`"

# ── Where a container is ─────────────────────────────────────────────────────

struct Root{O}
    owner::O
    offset::Int
end
struct Inner{V}
    parent::V
    index::Int
end
"A part of an element of a container that is no block: found again by its key, else by its address among the container's."
struct Entry{V,K}
    parent::V
    part::Int
    key::K                       # `Some(key)` where the container finds one by it, else `nothing`
    at::Ptr{Cvoid}
end

# The address now. The caller preserves the place (and so all it leads to).
_address(r::Root{<:Owned}) = Ptr{Cvoid}(CxxObjects.address(r.owner)) + r.offset
_address(r::Root{<:Ptr}) = Ptr{Cvoid}(r.owner) + r.offset
_address(r::Root) = CxxObjects._object_of(r.owner)[2] + r.offset
_address(i::Inner) = _element_address(i.parent, i.index)

# ── The views ────────────────────────────────────────────────────────────────

"""
    ArrayView{V} <: AbstractVector{V}

The elements of a C++ array where they are (`elements`). `why` is empty where an element
may be written, else the reason none may be (in every view here).
"""
struct ArrayView{V,J,P,S} <: AbstractVector{V}
    place::P
    shape::S
    level::Int
    why::String
end
"The elements of a C++ sequence that is no array (a list, a deque), or that keeps equal ones: counted and visited in C++'s order."
struct SequenceView{V,J,P}
    place::P
    shape::CxxContainers.Shape
    why::String
end
"""
    ValueView{V} <: AbstractVector{V}

The elements of a C++ sequence that gives values and no addresses (`std::vector<bool>`),
asked of the object by index each time one is read. None is written here.
"""
struct ValueView{V,J,P} <: AbstractVector{V}
    place::P
    shape::CxxContainers.Shape
    why::String
end
"The elements of a C++ set where they are."
struct SetView{V,J,P} <: AbstractSet{V}
    place::P
    shape::CxxContainers.Shape
    why::String
end
"The entries of a C++ map where they are."
struct MapView{K,V,J,P} <: AbstractDict{K,V}
    place::P
    shape::CxxContainers.Shape
    why::String
end
const WalkView = Union{SequenceView,SetView,MapView}
const View = Union{ArrayView,ValueView,WalkView}

_named(::ArrayView{V,J}) where {V,J} = J
_named(::SequenceView{V,J}) where {V,J} = J
_named(::SetView{V,J}) where {V,J} = J
_named(::MapView{K,V,J}) where {K,V,J} = J

const _VALUES = (:optional, :variant, :tuple, :pair)     # read as the value they are, not visited

# Whether a container's elements are one block that is read by index. (Text is reached
# through the function that walks, which gives its characters.)
_is_block(s::CxxContainers.Shape) = s.form === :range && s.block && !(s.parts[1] isa CxxContainers.Text)

# Whether they are values given by index.
_by_value(s::CxxContainers.Shape) = s.form === :range && CxxContainers.gives_values(s)

# The type of what one element reads as.
_etype(::Type{J}, s::CxxArrays.Shape) where {J} = _array_etype(eltype(J))
_array_etype(::Type{E}) where {E} = CxxArrays._is_level(E) && E !== String ? AbstractVector{_array_etype(eltype(E))} : E
_part_etype(::Type{E}, ::Union{CxxContainers.Plain,CxxContainers.Value}) where {E} = E
_part_etype(::Type{E}, ::CxxContainers.Text) where {E} = String
function _part_etype(::Type{Owned{T}}, p::CxxContainers.Held) where {T}
    P = p.kind.pointee
    P isa Type && return Union{Nothing,Ptr{P}}
    return Ptr{_struct_or_void(T)}
end
_struct_or_void(::Type{T}) where {T} = T <: Tuple ? Cvoid : T
_part_etype(::Type{E}, s::CxxArrays.Shape) where {E} = AbstractVector{_etype(E, s)}
function _part_etype(::Type{E}, s::CxxContainers.Shape) where {E}
    s.form in _VALUES && return CxxContainers.valuetype(E)
    ts = CxxContainers._part_types(E, s.form)
    s.form === :map && return AbstractDict{_part_etype(ts[1], s.parts[1]),_part_etype(ts[2], s.parts[2])}
    s.form === :set && return AbstractSet{_part_etype(ts[1], s.parts[1])}
    return _is_block(s) || _by_value(s) ? AbstractVector{_part_etype(ts[1], s.parts[1])} : SequenceView
end

# The view of the container of `J` at `place`.
function _view(::Type{J}, s::CxxArrays.Shape, place::P, why::String) where {J,P}
    CxxArrays._checked(J, s)
    return ArrayView{_etype(J, s),J,P,CxxArrays.Shape}(place, s, 0, why)
end
function _view(::Type{J}, s::CxxContainers.Shape, place::P, why::String) where {J,P}
    CxxContainers._ready(J, s)
    ts = CxxContainers._part_types(J, s.form)
    if _is_block(s)
        w = !isempty(why) || s.writes ? why : "C++ hands its elements out as `const`"
        return ArrayView{_part_etype(ts[1], s.parts[1]),J,P,CxxContainers.Shape}(place, s, 0, w)
    elseif _by_value(s)
        return ValueView{ts[1],J,P}(place, s, why)
    elseif s.form === :map
        return MapView{_part_etype(ts[1], s.parts[1]),_part_etype(ts[2], s.parts[2]),J,P}(place, s, why)
    elseif s.form === :set
        return SetView{_part_etype(ts[1], s.parts[1]),J,P}(place, s, why)
    end
    V = s.form === :multimap ? Pair{_part_etype(ts[1], s.parts[1]),_part_etype(ts[2], s.parts[2])} : _part_etype(ts[1], s.parts[1])
    return SequenceView{V,J,P}(place, s, why)
end

# ── An array ─────────────────────────────────────────────────────────────────

@noinline _not_a_block(s, rc) =
    error(rc == 1 ? "asking a C++ `$(s.kind.name)` where its elements are threw a C++ exception." :
                    "a C++ `$(s.kind.name)` does not keep its elements one after another now, as its type says it does (status $rc).")

# Where the elements are now, and how many.
_where(s::CxxArrays.Shape, p::Ptr{Cvoid}, level::Int) = CxxArrays._at(s, p, level, Ref(CxxArrays.In(C_NULL, 0)))
function _where(s::CxxContainers.Shape, p::Ptr{Cvoid}, ::Int)
    out = Ref(CxxArrays.In(C_NULL, 0))
    rc = ccall(s.counter, Cint, (Ptr{Cvoid}, Ptr{CxxArrays.In}), p, out)
    rc == 0 || _not_a_block(s, rc)
    return out[]
end
_stride(v::ArrayView{V,J,P,CxxArrays.Shape}) where {V,J,P} =
    v.level + 1 < v.shape.depth ? v.shape.strides[v.level + 1] : v.shape.leaf_size
_stride(v::ArrayView{V,J,P,CxxContainers.Shape}) where {V,J,P} = _size(v.shape.parts[1])
_size(p::CxxContainers.Plain) = p.size
_size(p) = p.kind.size

function _element_address(v::ArrayView, i::Int)
    d = _where(v.shape, _address(v.place), v.level)
    1 <= i <= d.n || throw(BoundsError(v, i))
    return d.p + (i - 1) * _stride(v)
end

Base.size(v::ArrayView) = GC.@preserve v (Int(_where(v.shape, _address(v.place), v.level).n),)
Base.IndexStyle(::Type{<:ArrayView}) = IndexLinear()
Base.getindex(v::ArrayView, i::Int) = GC.@preserve v _at_index(v, _element_address(v, i), i)

# One question to the object per step: what is there now decides whether there is a next.
function Base.iterate(v::ArrayView, i::Int = 1)
    GC.@preserve v begin
        d = _where(v.shape, _address(v.place), v.level)
        i <= d.n || return nothing
        return (_at_index(v, d.p + (i - 1) * _stride(v), i), i + 1)
    end
end

# The element at `p`, the `i`th.
function _at_index(v::ArrayView{V,J,P,CxxArrays.Shape}, p::Ptr{Cvoid}, i::Int) where {V,J,P}
    E = eltype(J)
    E === String && return CxxArrays._read(String, v.shape, p, v.level + 1, Ref(CxxArrays.In(C_NULL, 0)))
    if CxxArrays._is_level(E)
        place = Inner(v, i)
        return ArrayView{_array_etype(eltype(E)),E,typeof(place),CxxArrays.Shape}(place, v.shape, v.level + 1, v.why)
    end
    return unsafe_load(Ptr{E}(p))
end
_at_index(v::ArrayView{V,J,P,CxxContainers.Shape}, p::Ptr{Cvoid}, i::Int) where {V,J,P} =
    _element(eltype(J), v.shape.parts[1], p, () -> Inner(v, i), v.why)

# What the part at `p` reads as; `place()` is where it is, for a view of it.
_element(::Type{E}, ::CxxContainers.Plain, p, place, why) where {E} = E === Nothing ? nothing : unsafe_load(Ptr{E}(p))
function _element(::Type{Owned{T}}, h::CxxContainers.Held, p, place, why) where {T}
    P = h.kind.pointee
    P isa Type || return Ptr{_struct_or_void(T)}(p)
    q = ccall(h.kind.getter, Ptr{Cvoid}, (Ptr{Cvoid},), p)
    return q == C_NULL ? nothing : Ptr{P}(q)
end
_element(::Type{E}, s::CxxArrays.Shape, p, place, why) where {E} = _view(E, s, place(), why)
_element(::Type{E}, s::CxxContainers.Shape, p, place, why) where {E} =
    s.form in _VALUES ? CxxContainers._read(E, s, p) : _view(E, s, place(), why)

@noinline _refuse_write(v::ArrayView, why) =
    throw(ArgumentError("an element of a C++ `$(v.shape.kind.name)` cannot be written here: $why."))
_plain_element(v::ArrayView{V,J,P,CxxArrays.Shape}) where {V,J,P} = !CxxArrays._is_level(eltype(J))
_plain_element(v::ArrayView{V,J,P,CxxContainers.Shape}) where {V,J,P} = v.shape.parts[1] isa CxxContainers.Plain
function Base.setindex!(v::ArrayView{V}, x, i::Int) where {V}
    isempty(v.why) || _refuse_write(v, v.why)
    _plain_element(v) || _refuse_write(v, "it is no plain data. Write the members of an object with `RepliBuild.setmember!`, " *
                                          "the elements of an inner array through that array, or pass the library a whole new container")
    y = CxxArrays._element(V, x)
    GC.@preserve v unsafe_store!(Ptr{V}(_element_address(v, i)), y)
    return v
end

# All of them at once, where they are plain data.
function Base.collect(v::ArrayView{V}) where {V}
    _plain_element(v) || return V[x for x in v]
    GC.@preserve v begin
        d = _where(v.shape, _address(v.place), v.level)
        out = Vector{V}(undef, d.n)
        d.n > 0 && GC.@preserve out unsafe_copyto!(pointer(out), Ptr{V}(d.p), d.n)
        return out
    end
end
Base.copy(v::ArrayView) = collect(v)

# ── A sequence of values ─────────────────────────────────────────────────────

Base.size(v::ValueView) = GC.@preserve v (CxxContainers._count_values(v.shape, _address(v.place)),)
Base.IndexStyle(::Type{<:ValueView}) = IndexLinear()
function Base.getindex(v::ValueView{V}, i::Int) where {V}
    i >= 1 || throw(BoundsError(v, i))
    out = Ref{V}()
    n = GC.@preserve v out CxxContainers._copy_values(v.shape, _address(v.place), i - 1, Base.unsafe_convert(Ptr{V}, out), 1)
    i <= n || throw(BoundsError(v, i))
    return out[]
end
Base.setindex!(v::ValueView, x, i::Int) =
    throw(ArgumentError("an element of a C++ `$(v.shape.kind.name)` cannot be written here: the container gives the values of its " *
                        "elements, and none has an address. Change a copy (`collect`), and pass the library that or assign the " *
                        "whole member with `RepliBuild.setmember!`."))
Base.collect(v::ValueView{V}) where {V} = GC.@preserve v CxxContainers._values(V, v.shape, _address(v.place))
Base.copy(v::ValueView) = collect(v)
# (All of them at once, as any container that is no block: `_all`.)
function Base.iterate(v::ValueView)
    xs = collect(v)
    return isempty(xs) ? nothing : (@inbounds(xs[1]), (xs, 2))
end
Base.iterate(::ValueView, (xs, i)) = i > length(xs) ? nothing : (@inbounds(xs[i]), (xs, i + 1))

# ── Any other container ──────────────────────────────────────────────────────

function _count(v::WalkView)
    s = v.shape
    p = _address(v.place)
    CxxContainers.gives_values(s) && return CxxContainers._count_values(s, p)
    if s.counter == C_NULL                       # a library built before there was one: a walk
        n = ccall(s.finder, Clonglong, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Csize_t), p, C_NULL, 0)
        n < 0 && CxxContainers._where_failed(s, n)
        return Int(n)
    end
    out = Ref(CxxArrays.In(C_NULL, 0))
    rc = ccall(s.counter, Cint, (Ptr{Cvoid}, Ptr{CxxArrays.In}), p, out)
    rc in (0, 2) || _not_a_block(s, rc)
    return Int(out[].n)
end
Base.length(v::WalkView) = GC.@preserve v _count(v)
Base.isempty(v::WalkView) = length(v) == 0
Base.eltype(::Type{<:SequenceView{V}}) where {V} = V

# Every element, read in one go: a step of a loop runs the caller's code, which may take
# an element away, and an address kept across it would be freed memory. A number or a
# string is copied out here; an object is its address, and a container inside this one a
# view that looks for its element again when it is used.
function _all(v::WalkView)
    s = v.shape
    ts = CxxContainers._part_types(_named(v), s.form)
    GC.@preserve v begin
        CxxContainers.gives_values(s) && return CxxContainers._values(ts[1], s, _address(v.place))
        (n, buf) = CxxContainers._words(s, _address(v.place))
        firsts = _parts(ts[1], v, 1, buf, n, nothing)
        length(s.parts) == 1 && return firsts
        return _paired(eltype(v), firsts, _parts(ts[2], v, 2, buf, n, _keys_find(v) ? firsts : nothing))
    end
end
_paired(::Type{P}, ks, vs) where {P} = P[P(ks[i], vs[i]) for i in eachindex(ks)]
# Whether an entry of a map can be found again by the key it was read with.
_keys_find(v::WalkView) = v.shape.form === :map && v.shape.lookup != C_NULL &&
                          v.shape.parts[1] isa Union{CxxContainers.Plain,CxxContainers.Text}
function _parts(::Type{E}, v::WalkView, k::Int, buf, n::Int, keys) where {E}
    s = v.shape
    p = s.parts[k]
    p isa Union{CxxContainers.Plain,CxxContainers.Text} && return CxxContainers._column(E, p, s, buf, s.at[k], s.words, n)
    out = Vector{_part_etype(E, p)}(undef, n)
    why = k == 1 && s.form !== :range ? "it is part of a key, which C++ keeps `const`" : v.why
    for i in 1:n
        q = buf[s.at[k] + 1 + (i - 1) * s.words]
        out[i] = _element(E, p, q, () -> Entry(v, k, keys === nothing ? nothing : Some(keys[i]), q), why)
    end
    return out
end
function Base.iterate(v::WalkView)
    xs = _all(v)
    return isempty(xs) ? nothing : (@inbounds(xs[1]), (xs, 2))
end
Base.iterate(::WalkView, (xs, i)) = i > length(xs) ? nothing : (@inbounds(xs[i]), (xs, i + 1))
Base.collect(v::WalkView) = _all(v)

@noinline _gone(e::Entry) =
    throw(ArgumentError("the element this view is of is no longer in its C++ `$(e.parent.shape.kind.name)`: the library took it out."))
function _address(e::Entry)
    (v, s) = (e.parent, e.parent.shape)
    if e.key !== nothing
        buf = _found(v, something(e.key))
        buf === nothing && _gone(e)
        return buf[s.at[e.part] + 1]
    end
    (n, buf) = CxxContainers._words(s, _address(v.place))
    for i in 1:n
        buf[s.at[e.part] + 1 + (i - 1) * s.words] == e.at && return e.at
    end
    _gone(e)
end

# ── By key ───────────────────────────────────────────────────────────────────

@noinline _refuse_lookup(v::WalkView) =
    throw(ArgumentError("nothing finds an element of a C++ `$(v.shape.kind.name)` by its key: " *
                        (v.shape.version < 2 ? "the library was built before RepliBuild compiled a function that does (build it again)" :
                                               "the type has no `find(key)` that answers with an iterator") *
                        ". Visit its elements, or copy them out (`collect`)."))
# The words of the element with `key`, or `nothing`: the type's own `find`.
function _found(v::WalkView, key)
    s = v.shape
    s.lookup == C_NULL && _refuse_lookup(v)
    K = CxxContainers._part_types(_named(v), s.form)[1]
    b = try
        CxxContainers._block(K, s.parts[1], s, (key,), 1)
    catch e
        e isa InexactError || rethrow()          # a number the key's type does not hold is no key of it
        return nothing
    end
    buf = Vector{Ptr{Cvoid}}(undef, s.words)
    try
        n = GC.@preserve v b ccall(s.lookup, Clonglong, (Ptr{Cvoid}, Ptr{CxxContainers.Column}, Ptr{Ptr{Cvoid}}, Csize_t),
                                   _address(v.place), Ref(b.column), buf, length(buf))
        n == -2 && _refuse_lookup(v)
        n < 0 && error("finding an element of a C++ `$(s.kind.name)` threw a C++ exception.")
        return n == 0 ? nothing : buf
    finally
        CxxContainers._end!(b)
    end
end
Base.haskey(v::MapView, key) = _found(v, key) !== nothing
Base.in(x, v::SetView) = _found(v, x) !== nothing
struct _Absent end
const _ABSENT = _Absent()
Base.get(v::MapView, key, default) = get(() -> default, v, key)
function Base.get(default::Base.Callable, v::MapView, key)
    GC.@preserve v begin
        buf = _found(v, key)
        buf === nothing || return _parts(CxxContainers._part_types(_named(v), :map)[2], v, 2, buf, 1, _keys_find(v) ? (key,) : nothing)[1]
    end
    return default()
end
function Base.getindex(v::MapView, key)
    x = get(v, key, _ABSENT)
    x === _ABSENT && throw(KeyError(key))
    return x
end

# ── What a view is of ────────────────────────────────────────────────────────

"""
    elements(x) -> view
    elements(x, path::Symbol...) -> view

The elements of a C++ container, read where they are: nothing is copied. `x` is a
container Julia holds (what a function's `_held` form returns, or one a module's maker
made), or a pointer to one the library returned; with names, the container that is that
member of the object `x`, by the path [`member`](@ref CxxObjects.member) takes.

  * An array (`std::vector`, a class of the library's with `data()` and `size()`) is an
    `AbstractVector`. An element that is plain data is written in place by `v[i] = x`,
    where C++ lets one write it.
  * A map is an `AbstractDict` and a set an `AbstractSet`; `haskey`, `m[key]` and `in` are
    the C++ type's own lookup. Any other container is counted and visited.

An element that is a number, an enum or plain data is its value, a string a `String`; an
object is a pointer to it, which [`member`](@ref CxxObjects.member) and every function
that takes the class accept; a container is a view of its own, and a smart pointer the
address it holds, or `nothing`.

The view keeps `x` alive, and asks the C++ object for its elements each time one is read,
so it follows whatever the library does to the container: an index that is no longer
there is a `BoundsError`. It cannot know when the library ends a container it owns: a view
through a pointer is good for as long as the pointer is. A pointer to an element is good
until the library moves or removes that element (a `std::vector` that grows moves all).
"""
function elements(x, path::Symbol...)
    isempty(path) || return _member_elements(x, path)
    c = _contents_of(x)
    c === nothing && _refuse_elements(x)
    return _view_of(c, Root(x, 0), _constness(x))
end
elements(r::Base.RefValue{<:Owned}, path::Symbol...) = elements(r[], path...)
function elements(p::Ptr{T}, path::Symbol...) where {T}
    p == C_NULL && throw(ArgumentError("a null `Ptr{$T}` has no elements."))
    return invoke(elements, Tuple{Any,Vararg{Symbol}}, p, path...)
end
elements(v::View) = v

function _view_of(c::Contents{J}, place, why) where {J}
    s = c.shape
    s isa CxxContainers.Shape && s.form in _VALUES &&
        throw(ArgumentError("a C++ `$(s.kind.name)` is a value and has no elements to visit" *
                            (s.form in (:optional, :variant) ? ": `RepliBuild.member` reads one that is a member, and the function " *
                                                               "that returned this one gives its value." : ".")))
    return _view(J, s, place, why)
end

_contents_of(o::Owned) = (CxxObjects._alive(o); CxxObjects._kind(o).contents)
_contents_of(::Ptr{T}) where {T} = T isa DataType ? contents(T) : nothing
_contents_of(x) = _held_type(x) === nothing ? nothing : contents(_held_type(x))
function _held_type(x)
    X = typeof(x)
    (isstructtype(X) && ismutabletype(X) && hasfield(X, :handle) && fieldtype(X, :handle) <: Ptr) || return nothing
    return CxxObjects._object_of(x)[1]
end
_constness(::Ptr{T}) where {T} = T <: At{false} ? _CONST : ""
_constness(x) = ""

@noinline _refuse_elements(o::Owned) =
    throw(ArgumentError("a C++ `$(CxxObjects._kind(o).name)` is no container the build described, so it has no elements to read. " *
                        "Name the member that is one: `elements(x, :name)`."))
@noinline _refuse_elements(p::Ptr{T}) where {T} =
    throw(ArgumentError(T === Cvoid ? "a `Ptr{Cvoid}` does not say what it points at, so it has no elements to read. A pointer to a " *
                                      "container the build described is typed where a function of the library returns it." :
                                      "a `Ptr{$T}` points at no container the build described, so it has no elements to read. Name the " *
                                      "member that is one: `elements(p, :name)`."))
@noinline _refuse_elements(x) =
    throw(ArgumentError("a `$(typeof(x))` is no C++ container: `elements` takes one Julia holds (what a function's `_held` form " *
                        "returns, or what a maker such as `std_vector_int` made), a pointer to one the library returned, or an " *
                        "object and the name of its member that is one."))

function _member_elements(x, path)
    T = x isa Owned ? _owned_type(CxxObjects._alive(x)) : x isa Ptr ? eltype(x) : CxxObjects._object_of(x)[1]
    (c, offset, why) = _locate(T, 0, "", path...)
    return _view_of(c, Root(x, offset), why)
end
_owned_type(::Owned{T}) where {T} = T

# The container at a path of members: what it is, how far into the object, and why it
# may not be written (empty: it may).
function _locate(::Type{T}, offset::Int, why::String, name::Symbol, rest::Symbol...) where {T}
    d = CxxObjects._described(T, name)
    if d !== nothing
        (access, at) = (d[2], offset + d[1])
        while access isa CxxMembers.ReadOnly
            why = access.why
            access = access.access
        end
        isempty(rest) || return _locate(CxxObjects._through(T, name, d[2]), at, why, rest...)
        access isa Union{CxxMembers.Elements,CxxMembers.Container} && return (_member_contents(access), at, why)
        CxxObjects._refuse_member(T, name, "it is no container the build described, so it has no elements (`RepliBuild.member` reads it)")
    end
    (F, q) = CxxObjects._field_at(T, Ptr{Cvoid}(0), name)
    isempty(rest) || return _locate(F, offset + Int(UInt(q)), why, rest...)
    CxxObjects._refuse_member(T, name, "it is no container the build described, so it has no elements (`RepliBuild.member` reads it)")
end
_member_contents(a::CxxMembers.Elements{J}) where {J} = Contents{J}(a.shape)
_member_contents(a::CxxMembers.Container{J}) where {J} = Contents{J}(a.shape)

# ── A container that lasts ───────────────────────────────────────────────────

"""
    lasting(J, T, shape, x) -> CxxObjects.Owned{T}

A C++ container of `shape` holding a copy of the Julia value `x`, held by Julia until it is
collected or released: for a function that keeps the address of the container it is given.
It passes as the object it is wherever the type is taken (a copy of it where C++ takes one
by value), and what the library writes is in it. `T` is the type its bytes are held as.
"""
function lasting(::Type{J}, ::Type{T}, s::CxxArrays.Shape, x) where {J,T}
    CxxArrays._elements(x) || CxxContainers._iterable(x) || CxxArrays._refuse_elements(J, x)
    return something(CxxArrays._built(J, T, s, CxxArrays._elements(x) ? x : collect(x)).temp)
end
lasting(::Type{J}, ::Type{T}, s::CxxContainers.Shape, x) where {J,T} = CxxContainers._built(J, T, s, x)

# ── How a view prints ────────────────────────────────────────────────────────

# (The object may be gone by the time an error that names the view is printed.)
_counted(v) = try string(length(v)) catch; "no longer readable:" end
_kind_name(v) = v.shape.kind.name
Base.summary(io::IO, v::View) = print(io, _counted(v), " element(s) of a C++ `", _kind_name(v), "`, read in place")
Base.show(io::IO, v::SequenceView) = summary(io, v)

end # module CxxElements
