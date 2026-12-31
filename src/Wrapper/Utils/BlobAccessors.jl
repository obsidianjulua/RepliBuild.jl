# Wrapper/Utils/BlobAccessors.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# What both generators' records answer for a member beyond one plain value: an
# array, a typed pointer, and the member's other spelling.

# =============================================================================
# ARRAYS IN A BYTE BLOB
# =============================================================================

"""
    _blob_array_branches(root, m_name, offset, n, elem; elem_bytes = 0) -> (getter, setter)

The `getproperty` branch and the `setproperty` branch of a member that is an
array of `n` `elem`, in a record held as bytes: the tuple the member would be in
a struct of fields. `elem` is a type whose Julia bytes are C's (a scalar, an
enum, a struct of fields, a byte blob) and is loaded as it is, in one read.
`elem_bytes` is the size of an `elem` that is a `mutable struct` of its C bytes
(a named union): `unsafe_load(Ptr{NTuple{n, elem}})` would read C's bytes as
object references, so each is built from its bytes, and stored as them. `root`
is the name the generator gives the `Ref` a getter reads through.
"""
function _blob_array_branches(root::AbstractString, m_name::AbstractString, offset::Int, n::Int,
                              elem::AbstractString; elem_bytes::Int = 0)
    T = elem_bytes > 0 ? "NTuple{$n, NTuple{$elem_bytes, UInt8}}" : "NTuple{$n, $elem}"
    load = "GC.@preserve $root unsafe_load(Ptr{$T}(pointer_from_objref($root) + $offset))"
    getter = """
    if s === :$m_name
        $root = Ref(getfield(x, :_data))
        return $(elem_bytes > 0 ? "Base.map($elem, $load)" : load)
    end"""
    setter = elem_bytes > 0 ?
        "s === :$m_name\n            unsafe_store!(Ptr{$T}(p + $offset), " *
        "Base.convert($T, Base.map(_e -> Base.getfield(Base.convert($elem, _e), 1), v)))" :
        _blob_store_expr(m_name, offset, :primitive; julia_type = T)
    return (getter, setter)
end

"""
    _array_type_parts(julia_type) -> Union{Nothing,Tuple{Int,String}}

The length and the element of an `NTuple{n, elem}` spelling.
"""
function _array_type_parts(julia_type::AbstractString)
    m = match(r"^NTuple\{(\d+),\s*(.+)\}$", julia_type)
    return m === nothing ? nothing : (parse(Int, m.captures[1]), String(strip(m.captures[2])))
end

# =============================================================================
# POINTERS IN A BYTE BLOB
# =============================================================================

"""
    _blob_pointer_mark(julia_type) -> String

The type a byte blob's getter reads a pointer member as, to be decided once
every struct is written (`_type_blob_pointers!`): an accessor's body may name a
type defined further down, which a struct's field may not. `Ptr{Cvoid}` where
the metadata has no type for what it points at.
"""
function _blob_pointer_mark(julia_type::AbstractString)::String
    (julia_type == "Cstring" ||
     (julia_type != "Ptr{Cvoid}" && match(r"^(?:Ptr\{)+[A-Za-z_][A-Za-z0-9_]*\}+$", julia_type) !== nothing)) ||
        return "Ptr{Cvoid}"
    return "Ptr{@pointee $julia_type@}"
end

"""
    _type_blob_pointers!(chunks, names)

Write the type of every pointer member `_blob_pointer_mark` marked. `names` are
the types of the module a pointer may be typed with: `_typed_return_names`, so a
pointer to a `mutable struct` (a named union, a record with no layout) stays
`Ptr{Cvoid}` here as it does in a return, since `unsafe_load` through a typed one
reads C's bytes as an object reference (abi_fuzz X5). A C string is
`Ptr{UInt8}`: `unsafe_string` takes it, and unlike `Cstring` it compares with
`C_NULL` and adds, as the `Ptr{Cvoid}` it was did.
"""
function _type_blob_pointers!(chunks::AbstractVector, names)
    for (i, c) in enumerate(chunks)
        c isa AbstractString && occursin("Ptr{@pointee ", c) || continue
        chunks[i] = replace(c, r"Ptr\{@pointee [^@]*@\}" => function (mark)
            t = mark[ncodeunits("Ptr{@pointee ")+1:end-2]
            t == "Cstring" && return "Ptr{UInt8}"
            leaf = match(r"^(?:Ptr\{)+([A-Za-z_][A-Za-z0-9_]*)\}+$", t).captures[1]
            return leaf in names || (leaf in _JULIA_BUILTIN_TYPES && leaf != "Any") ? t : "Ptr{Cvoid}"
        end)
    end
    return chunks
end

# =============================================================================
# A MEMBER'S TWO NAMES
# =============================================================================
#
# C's `int type;` is the field `type_` of a struct of fields (the generators'
# field namers keep `type` and Julia's words out of field names), and was `type`
# alone on a record held as bytes, so `op.type` worked by how Julia happened to
# hold the record, and moved when a record stopped being bytes (the Hub's
# capstone, 2026-12-31). Every member now answers to both, in reads, in
# `setproperty` and in the layout table, whichever way its record is held.

"""
    _member_respellings(own, injected, field_name; fields) -> Vector{Pair{String,String}}

`other => answered` for each member whose C spelling and field name differ:
the name its record did not answer, and the one it does. `own` are the record's
members' DWARF names and `injected` the ones a C11 anonymous member brings into
it. A struct of `fields` answers its own members' field names; a byte blob, and
an injected name in either, the C spelling (`_blob_member_name`). A spelling
that is another member's name is left to that member.
"""
function _member_respellings(own, injected, field_name::Function; fields::Bool)::Vector{Pair{String,String}}
    pairs = Pair{String,String}[]
    answered = Set{String}()
    for (raws, by_field) in ((own, fields), (injected, false)), raw in raws
        isempty(raw) && continue
        c = _blob_member_name(raw, field_name)
        f = String(field_name(replace(String(raw), '$' => '_')))
        push!(answered, by_field ? f : c)
        (c == f || isempty(c) || isempty(f)) && continue
        push!(pairs, by_field ? (c => f) : (f => c))
    end
    out = Pair{String,String}[]
    for p in pairs
        first(p) in answered && continue
        push!(answered, first(p))
        push!(out, p)
    end
    return out
end

# The lines that turn a member's other name into the answered one, at the top
# of a `getproperty` or `setproperty` body.
_respelling_lines(respelled) = String["    s === :$o && (s = :$a)" for (o, a) in respelled]

"""
    _field_getproperty_chunk(name, respelled, injected; bytes = 0) -> String

`getproperty` of a struct of fields whose members have a second name
(`_member_respellings`) or that has a C11 anonymous member, whose names C puts
in this scope: `injected` is `(name, field that holds it)`. A real field always
falls through to `getfield`. `bytes` is the size of a record that wrappers up to
5.1.0 held as bytes: its `_data` still reads them.
"""
function _field_getproperty_chunk(name::AbstractString, respelled, injected; bytes::Int = 0)::String
    isempty(respelled) && isempty(injected) && bytes == 0 && return ""
    L = String[]
    isempty(injected) || push!(L, "# C11 anonymous-member name injection for $name")
    isempty(respelled) || push!(L, "# A member answers to its C name and to its field's name.")
    push!(L, "function Base.getproperty(x::$name, s::Symbol)")
    append!(L, _respelling_lines(respelled))
    for (n, f) in injected
        push!(L, "    s === :$n && return getproperty(getfield(x, :$f), :$n)")
    end
    if bytes > 0
        push!(L, "    if s === :_data      # the record's bytes")
        push!(L, "        r = Ref((x,))")
        push!(L, "        return GC.@preserve r unsafe_load(Ptr{NTuple{$bytes, UInt8}}(pointer_from_objref(r)))")
        push!(L, "    end")
    end
    push!(L, "    return getfield(x, s)", "end", "")
    return join(L, "\n") * "\n"
end
