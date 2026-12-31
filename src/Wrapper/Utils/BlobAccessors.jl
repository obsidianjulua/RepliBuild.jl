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
in this scope: `injected` is `(name, field that holds it)`, or in C++ `(name,
field, read, write)` with the expressions that reach it in that field's value. A
real field always falls through to `getfield`. `bytes` is the size of a record that wrappers up to
5.1.0 held as bytes: its `_data` still reads them.
"""
function _field_getproperty_chunk(name::AbstractString, respelled, injected; bytes::Int = 0)::String
    isempty(respelled) && isempty(injected) && bytes == 0 && return ""
    L = String[]
    isempty(injected) || push!(L, "# C11 anonymous-member name injection for $name")
    isempty(respelled) || push!(L, "# A member answers to its C name and to its field's name.")
    push!(L, "function Base.getproperty(x::$name, s::Symbol)")
    append!(L, _respelling_lines(respelled))
    for (n, f, how...) in injected
        push!(L, "    s === :$n && return $(isempty(how) ? "getproperty(getfield(x, :$f), :$n)" : how[1])")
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

# =============================================================================
# A UNION'S MEMBERS
# =============================================================================
#
# A union is held as its bytes, so its members are read and written as a byte
# blob's are: the same types, and the same writes (`_blob_store_expr`). Its
# accessors used to have rules of their own: an array and an enum had none, a
# setter took the exact type alone, and a union or bitfield record among the
# members was read with `unsafe_load`, which takes C's bytes for an object
# reference (the Hub's tree-sitter and glm, 2026-12-31).

"""
    _union_member_type(julia_type, leaf) -> Union{Nothing,Tuple{String,Int}}

The type a union's member is read as, or `nothing` for one with no accessor.
`leaf(t, in_array)` answers for what is no array: the type as the module spells
it, with the size of one that is a `mutable struct` of its C bytes (0 for any
other), which is built from those bytes.
"""
function _union_member_type(julia_type::AbstractString, leaf; in_array::Bool = false)
    parts = _array_type_parts(julia_type)
    parts === nothing && return leaf(String(julia_type), in_array)
    el = _union_member_type(parts[2], leaf; in_array = true)
    (el === nothing || (el[2] > 0 && _array_type_parts(el[1]) !== nothing)) && return nothing
    return ("NTuple{$(parts[1]), $(el[1])}", el[2])
end

"""
    _new_union_accessor(member) -> Bool

Whether a union's member is of a kind that had no accessor up to 5.1.0 and may
have one: not a bitfield, whose bits are not the whole value, nor a static
member, which is not in the union.
"""
_new_union_accessor(m) = !haskey(m, "bit_size") && get(m, "offset", "0x0") !== nothing

"""
    _union_accessors(name, suffix, member_name, T; elem_bytes, held_by_value) -> (getter, setter)

`get_<suffix>` and `set_<suffix>!` for a union's member read as `T`
(`_union_member_type`). A union that is a `mutable struct` is changed by its
setter; one `held_by_value` (an anonymous union) is immutable, and its setter
returns the changed one.
"""
function _union_accessors(name::AbstractString, suffix::AbstractString, member_name::AbstractString,
                          T::AbstractString; elem_bytes::Int = 0, held_by_value::Bool = false)
    parts = _array_type_parts(T)
    raw = elem_bytes == 0 ? T : parts === nothing ? "NTuple{$elem_bytes, UInt8}" :
          "NTuple{$(parts[1]), NTuple{$elem_bytes, UInt8}}"
    root = held_by_value ? "r" : "u"
    load = "GC.@preserve $root unsafe_load(Ptr{$raw}(pointer_from_objref($root)))"
    elem_bytes == 0 || (load = parts === nothing ? "$T($load)" : "Base.map($(parts[2]), $load)")
    branch = parts !== nothing ? last(_blob_array_branches("r", "m", 0, parts[1], parts[2]; elem_bytes)) :
             elem_bytes > 0 ? _blob_store_expr("m", 0, :mutable_record; struct_name = String(T), nested_size = elem_bytes) :
             startswith(T, "Ptr{") ? _blob_store_expr("m", 0, :pointer) :
             _blob_store_expr("m", 0, :primitive; julia_type = String(T))
    store = strip(split(branch, '\n'; limit = 2)[2])      # without the `s === :m` line
    bytes = held_by_value ? "    r = Ref(getfield(u, :data))\n" : ""
    doc = _doc_member_name(member_name)
    getter = """
    \"\"\"Get union member `$doc` as `$T` from `$name`.\"\"\"
    function get_$suffix(u::$name)::$T
    $(bytes)    return $load
    end

    """
    setter = """
    \"\"\"Set union member `$doc` as `$T` in `$name`$(held_by_value ? " (returns new instance)" : "").\"\"\"
    function set_$(suffix)!(u::$name, v)
    $(bytes)    GC.@preserve $root begin
            p = Ptr{UInt8}(pointer_from_objref($root))
            $store
        end$(held_by_value ? "\n    return $name(r[])" : "")
    end

    """
    return (getter, setter)
end

"""
    _drop_shadowed_union_accessors!(chunks, added, func_chunks)

A union's accessor gives way to a library function of its signature, as a
bitfield record's does (`_drop_shadowed_member_accessors!`). One of `added`
(the accessors a union did not have up to 5.1.0) also gives way to any library
function of its name and number of arguments: the accessor's `u::T` is the more
specific method, and would take the calls that function was given.
"""
function _drop_shadowed_union_accessors!(chunks, added, func_chunks)
    isempty(chunks) && return nothing
    _drop_shadowed_member_accessors!(chunks, Set{String}(chunks), func_chunks)
    shape(k) = let (f, args) = split(chop(k), '('; limit = 2)
        (f, isempty(args) ? 0 : length(_split_toplevel_commas(args)))
    end
    taken = Set(shape(k) for c in func_chunks for k in _method_sig_keys(c))
    for (i, c) in enumerate(chunks)
        c in added && any(k -> shape(k) in taken, _method_sig_keys(c)) && (chunks[i] = "")
    end
    return nothing
end

# =============================================================================
# THE NAMES OF AN ANONYMOUS MEMBER
# =============================================================================
#
# C and C++ put the members of an anonymous union or struct in the scope of the
# record around it: `op.imm`, `offsetof(op, imm)`. Every way a record answers a
# member's name (reads, `setproperty`, `with`, `member_offset`, `propertynames`)
# takes these names from `_exposed_members`.

"""
    _exposed_members(info, lookup) -> Vector{Tuple{String,Int}}

The names a record or union gives the one around it when it is an anonymous
member there, each with its offset in `info` (-1 for a member that has none):
its own members, and in place of each anonymous one, what that one exposes.
`_anonN` is a name the build made up; C never shows it. A bitfield is left out:
it is reached through the `get_<name>` of the record that has it. `lookup(member)`
is the definition of a member's type, or `nothing`.
"""
function _exposed_members(info, lookup, at::Int = 0, seen::Vector{Any} = Any[])
    out = Tuple{String,Int}[]
    (info === nothing || any(s -> s === info, seen)) && return out
    push!(seen, info)
    for m in get(info, "members", [])
        nm = get(m, "name", nothing)
        (nm === nothing || haskey(m, "bit_size")) && continue
        o = get(m, "offset", "0x0")
        off = o === nothing || at < 0 ? -1 : at + _parse_int_or_hex(o)
        if get(m, "anonymous_member", false) == true
            append!(out, _exposed_members(lookup(m), lookup, off, seen))
        else
            push!(out, (String(nm), off))
        end
    end
    pop!(seen)
    return out
end

"""
    _branch_names(branches) -> Vector{String}

The names a byte blob's `getproperty` branches answer, in order.
"""
_branch_names(branches) = unique!(String[m.captures[1] for b in branches for m in eachmatch(r"s === :(\S+)", b)])

"""
    _listed_names(respelled, injected, readable = injected) -> Vector{String}

What a struct of fields lists beside its fields: the C spelling of a member
whose field is named otherwise (`type`, the field `type_`), and the names of an
anonymous member. `respelled` is `_member_respellings`' answer, whose pairs for
an injected name lead to that name; `readable` are the injected names a read
answers.
"""
_listed_names(respelled, injected, readable = injected) =
    vcat(String[c for (c, f) in respelled if !(f in injected)], collect(String, readable))

"""
    _propertynames_chunk(name, extra) -> String

`propertynames` of a record that answers more names than it has fields: its
fields, then `extra`. Nothing for a record that answers its fields alone. A
struct of fields passes `_listed_names`; a byte blob's branches are the C
spellings already.
"""
function _propertynames_chunk(name::AbstractString, extra)::String
    isempty(extra) && return ""
    return "Base.propertynames(::$name) = (Base.fieldnames($name)..., $(join((":$n" for n in extra), ", ")))\n\n"
end
