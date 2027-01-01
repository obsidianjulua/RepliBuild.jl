# Wrapper/Utils/BlobSetters.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# `setproperty` for byte-blob records and for C++ field structs.

# =============================================================================
# BYTE-BLOB STRUCT SETTERS
# =============================================================================
#
# A struct whose layout could not be modelled field-by-field is emitted as an
# immutable `_data::NTuple{N,UInt8}` blob with `Base.getproperty` accessors
# reading each member at its DWARF offset. Nothing was emitted in the other
# direction, so a param struct built BY the library
# (`llama_context_default_params()`) was read-only from Julia — and for
# llama.cpp that is the only path in: an embedding model returns NULL unless
# `ctx_params.embeddings` is set. Callers were left patching bytes through
# hand-rolled offset tables read out of `compilation_metadata.json`.
#
# The offsets and types are exactly what `getproperty` already emits, so the
# setter is that same information in the other direction. Immutability is not
# an obstacle — it only means the setter RETURNS a new value instead of
# mutating. `Base.setproperty!` is defined too, purely to replace Julia's
# "immutable struct cannot be modified" with a message naming the alternative,
# because `x.field = v` is what someone will type first.

"""
    _blob_member_name(raw, field_name) -> String

The name a byte blob's accessors (`getproperty`, `setproperty`, a C11
anonymous member's forwarding) answer for the member DWARF calls `raw`, and
the `:name` literal they are written with. A name that is already a plain
symbol (`flag`, `end`, `__x`) is the C spelling, as it always was, and is
what `STRUCT_OFFSETS` keys a blob's member by (`_layout_chunk`). Any other
goes through the generator's field namer (`field_name`: `make_cpp_identifier`
or `make_c_identifier`) after `\$` is cut, as a struct of fields names it:
clang names a polymorphic class's vtable pointer `_vptr\$Base`, and
`s === :_vptr\$Base` is a call of `\$`, evaluated by the first comparison
every read and write makes, so every member of such a blob was
`UndefVarError: \$` (concurrencpp's `manual_executor`, 2026-12-12). It is
`_vptr_Base` here, as in the struct of fields and the layout table.
"""
function _blob_member_name(raw::AbstractString, field_name::Function)::String
    r = String(raw)
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", r) && !(r in ("true", "false")) && return r
    return String(field_name(replace(r, '$' => '_')))
end

"""
    _blob_member_names(members, field_name) -> Vector{Union{Nothing,String}}

`_blob_member_name` of each member of a byte blob, in order; `nothing` for a
member with no name, and for one whose derived name is another member's
(`a\$b` beside a member `a_b`): its accessor would read the other member.
"""
function _blob_member_names(members, field_name::Function)::Vector{Union{Nothing,String}}
    raws = [let n = get(m, "name", nothing); n === nothing ? nothing : String(n) end for m in members]
    taken = Set{String}(r for r in raws if r !== nothing)
    out = Union{Nothing,String}[]
    for r in raws
        if r === nothing || isempty(r)
            push!(out, nothing)
            continue
        end
        k = _blob_member_name(r, field_name)
        push!(out, isempty(k) || (k != r && k in taken) ? nothing : k)
    end
    return out
end

"""
    _doc_member_name(raw) -> String

A member's C name as it is written inside a generated docstring: `\$` escaped,
or `_vptr\$Base` interpolates `Base` into the text (or fails the load where the
name after `\$` is bound to nothing).
"""
_doc_member_name(raw) = replace(String(raw), '$' => "\\\$")

"""
    _blob_store_expr(m_name, offset, kind; ...) -> String

The write matching one `getproperty` branch: an `s === :field` condition plus a
body writing through `p`. Emitted as a bare condition so the caller can chain
the branches with `elseif` — one exit, so nothing returns out of the enclosing
`GC.@preserve` region.

`kind` mirrors the getter's own type dispatch exactly. A member the getter
skips gets no setter, and vice versa: a field settable but unreadable (or the
reverse) would be worse than neither.
"""
function _blob_store_expr(m_name::AbstractString, offset::Int, kind::Symbol;
                          julia_type::String="", struct_name::String="",
                          nested_size::Int=0, actual_size::Int=0)
    store = if kind === :pointer
        "unsafe_store!(Ptr{Ptr{Cvoid}}(p + $offset), convert(Ptr{Cvoid}, v))"
    elseif kind === :primitive
        "unsafe_store!(Ptr{$julia_type}(p + $offset), convert($julia_type, v))"
    elseif kind === :typed_struct
        "unsafe_store!(Ptr{$struct_name}(p + $offset), convert($struct_name, v))"
    elseif kind === :blob_struct_full
        "unsafe_store!(Ptr{NTuple{$nested_size,UInt8}}(p + $offset), " *
        "getfield(convert($struct_name, v), :_data))"
    elseif kind === :mutable_record
        # A named union or a bitfield record: a `mutable struct` whose single
        # field is its C bytes (`data` or `_data`), so take field 1.
        "unsafe_store!(Ptr{NTuple{$nested_size,UInt8}}(p + $offset), " *
        "getfield(convert($struct_name, v), 1))"
    elseif kind === :blob_struct_partial
        # The getter zero-pads a member the struct has no room for; the setter
        # must write only the bytes that FIT or it scribbles over the next one.
        join(["let _b = getfield(convert($struct_name, v), :_data)",
              "                for _i in 1:$actual_size",
              "                    unsafe_store!(Ptr{UInt8}(p + $offset + _i - 1), _b[_i])",
              "                end",
              "            end"], "\n")
    else
        return ""
    end
    return "s === :$m_name\n            $store"
end

"""
    _blob_setter_chunk(name, store_branches, delegate_branches; respelled) -> String

Emit `setproperty(::name, ::Symbol, v)` plus the `setproperty!` signpost.

`delegate_branches` are complete `if ... end` blocks placed BEFORE the write
chain, for C11 anonymous-member names that must round-trip through the member
declaring them rather than write bytes directly. `respelled` are the members'
other names (`_member_respellings`).
"""
function _blob_setter_chunk(name::String, store_branches::Vector{String},
                            delegate_branches::Vector{String}=String[];
                            respelled=Pair{String,String}[])
    (isempty(store_branches) && isempty(delegate_branches)) && return ""

    L = String[]
    push!(L, "\"\"\"")
    push!(L, "    setproperty(x::$name, s::Symbol, v) -> $name")
    push!(L, "")
    push!(L, "Return a copy of `x` with field `s` set to `v`. `$name` is an immutable byte")
    push!(L, "blob because it crosses the ABI by value, so this returns a new value rather")
    push!(L, "than mutating it. See also `setproperties`.")
    push!(L, "\"\"\"")
    push!(L, "function setproperty(x::$name, s::Symbol, v)")
    append!(L, _respelling_lines(respelled))
    append!(L, delegate_branches)
    if isempty(store_branches)
        push!(L, "    Base.error(\"type $name has no settable field \$s\")")
    else
        push!(L, "    buf = Ref(getfield(x, :_data))")
        push!(L, "    GC.@preserve buf begin")
        push!(L, "        p = Ptr{UInt8}(pointer_from_objref(buf))")
        for (i, b) in enumerate(store_branches)
            push!(L, "        " * (i == 1 ? "if " : "elseif ") * b)
        end
        push!(L, "        else")
        push!(L, "            Base.error(\"type $name has no settable field \$s\")")
        push!(L, "        end")
        push!(L, "    end")
        push!(L, "    return $name(buf[])")
    end
    push!(L, "end")
    push!(L, "")
    push!(L, "function Base.setproperty!(x::$name, s::Symbol, v)")
    push!(L, "    Base.error(\"`$name` is an immutable byte blob (it crosses the ABI by value), \" *")
    push!(L, "          \"so `x.\$s = ...` cannot work. Use `x = setproperty(x, :\$s, v)` \" *")
    push!(L, "          \"or `x = setproperties(x; \$s = v)`.\")")
    push!(L, "end")
    push!(L, "")
    return join(L, "\n") * "\n"
end

"""
    _bits_member_accessors(name, members, names, have, getters, setters) -> (chunks, exports)

`get_<member>` and `set_<member>` for the members of a C bitfield record that
are not bitfields, so every member of such a record is reached the one way its
bitfields are. `getters` and `setters` are the branches the record's
`getproperty` and `setproperty` were written with, and these functions call
those: a member without a branch gets no function, and what a member reads as
or takes is decided once. `names` is the name each member's branch tests, and
`have` holds the members that already have a `get_` function.
"""
function _bits_member_accessors(name::String, members, names, have, getters, setters)
    tested(branches) = Set{String}(m.captures[1] for b in branches for m in eachmatch(r"s === :(\S+)", b))
    readable, writable = tested(getters), tested(setters)
    chunks, exported = String[], String[]
    for (m, k) in zip(members, names)
        (k === nothing || haskey(m, "bit_size")) && continue
        raw = String(m["name"])
        safe = replace(raw, r"[^A-Za-z0-9_]" => "_")
        if k in readable && !(safe in have)
            push!(chunks, """
            \"\"\"Get non-bitfield member `$(_doc_member_name(raw))` from `$name`.\"\"\"
            function get_$safe(s::$name)
                return Base.getproperty(s, :$k)
            end

            """)
            push!(exported, "get_$safe")
        end
        if k in writable
            push!(chunks, """
            \"\"\"Set non-bitfield member `$(_doc_member_name(raw))` in `$name` (returns new instance).\"\"\"
            function set_$safe(s::$name, v)::$name
                return setproperty(s, :$k, v)
            end

            """)
            push!(exported, "set_$safe")
        end
    end
    return chunks, exported
end

"""
    _byte_array_member_type(julia_type) -> Union{Nothing,String}

What an array member (`char tag[16]`, `T *slots[4]`) is read as from a
record's bytes, as a C byte blob reads one: the tuple of its scalars, or of
`Ptr{Cvoid}`; `nothing` for any other type.
"""
function _byte_array_member_type(julia_type::String)::Union{Nothing,String}
    m = match(r"^NTuple\{(\d+),\s*(.+)\}$", julia_type)
    m === nothing && return nothing
    el = String(strip(m.captures[2]))
    haskey(_C_PRIM_FIELD_LAYOUT, el) && return julia_type
    startswith(el, "Ptr{") && return "NTuple{$(m.captures[1]), Ptr{Cvoid}}"
    return nothing
end

"""
    _bits_member_store_chunk(name, member_name, store) -> String

`set_<member>!` for a member of a C++ bitfield record that is not a bitfield.
The record is a `mutable struct` of its bytes, so the setter changes it, as
its bitfields' setters do. `store` is the member's `_blob_store_expr`.
"""
function _bits_member_store_chunk(name::String, member_name::AbstractString, store::String)
    safe = replace(String(member_name), r"[^A-Za-z0-9_]" => "_")
    write = strip(split(store, '\n'; limit = 2)[2])      # without the `s === :name` line
    return """
    \"\"\"Set non-bitfield member `$(_doc_member_name(member_name))` in `$name`.\"\"\"
    function set_$(safe)!(s::$name, v)
        buf = Ref(getfield(s, :_data))
        GC.@preserve buf begin
            p = Ptr{UInt8}(pointer_from_objref(buf))
            $write
        end
        s._data = buf[]
    end

    """
end

"""
    _drop_shadowed_member_accessors!(struct_chunks, accessors, func_chunks)

Empty each chunk of `struct_chunks` that is one of `accessors` (a bitfield
record's plain members' functions) and defines a method the library's own
functions define: the library's `get_ids(struct rec)` keeps its name, where
two definitions of one method would refuse the whole wrapper. The member stays
reachable as a property in a C wrapper.
"""
function _drop_shadowed_member_accessors!(struct_chunks, accessors, func_chunks)
    isempty(accessors) && return nothing
    taken = Set{String}(k for c in func_chunks for k in _method_sig_keys(c))
    for (i, c) in enumerate(struct_chunks)
        c isa String && c in accessors && any(in(taken), _method_sig_keys(c)) && (struct_chunks[i] = "")
    end
    return nothing
end

"""
    _blob_setproperties_chunk() -> String

The module-level bulk form, emitted once when any struct got a setter. Folding
`setproperty` over keywords is what collapses the repeated rebinding into one
readable call.
"""
_blob_setproperties_chunk() = """
\"\"\"
    setproperties(x; field = value, ...) -> typeof(x)

Return a copy of `x` with each named field set. Byte-blob structs are immutable
(they cross the ABI by value), so this returns a new value rather than mutating:

    cp = setproperties(llama_context_default_params(); n_ctx = 512, embeddings = true)
\"\"\"
setproperties(x; kwargs...) =
    Base.foldl((acc, kv) -> setproperty(acc, Base.first(kv), Base.last(kv)), Base.pairs(kwargs); init = x)

"""

"""
    _field_setter_chunk(name; respelled, injected) -> String

`setproperty` and the `x.f = v` diagnostic for a struct emitted with real
fields (every C++ one; in C, one that holds an array of an enum, which was a
byte blob up to 5.1.0): the API a byte blob gets from `_blob_setter_chunk`, so a record keeps it
when the struct emitter can lay it out instead. llama.cpp's
`llama_context_params` was a blob while its enum members had no size in the
metadata, and the Hub's consumers set its fields with `setproperties`. Both
methods call helpers from `_field_setter_helpers_chunk`. `respelled` are the
members' other names (`_member_respellings`), and `injected` the names of a C11
anonymous member with the field that holds it: one is set in that field's value,
which is then set.
"""
function _field_setter_chunk(name::String; respelled=Pair{String,String}[], injected=Tuple{String,String}[])
    isempty(respelled) && isempty(injected) && return _field_setter_text(name,
        "setproperty(x::$name, s::Symbol, v) = _rb_setfield_copy(x, s, v)")
    L = String["function setproperty(x::$name, s::Symbol, v)"]
    append!(L, _respelling_lines(respelled))
    for (n, f, how...) in injected
        push!(L, "    s === :$n &&")
        push!(L, "        return _rb_setfield_copy(x, :$f, $(isempty(how) ? "setproperty(getfield(x, :$f), :$n, v)" : how[2]))")
    end
    push!(L, "    return _rb_setfield_copy(x, s, v)", "end")
    return _field_setter_text(name, join(L, "\n"))
end

_field_setter_text(name::String, setter::String) = """
$setter
Base.setproperty!(x::$name, s::Symbol, v) = _rb_immutable_setfield_error($name, s)

"""

"""
    _member_setter_chunk(name; respelled, signpost = true) -> String

`setproperty` of a record a C wrapper changes with `with` alone, written only in
a module that has `setproperties` for its other records: the module's function
has to work on every record `with` works on (the Hub's capstone, 2026-12-31).
It takes the names `with` takes, and refuses any other with `with`'s error, so
`with` answers as it did. `signpost` is false for a `mutable struct` (a named
union), whose `x.f = v` works. Calls `_member_setter_helper_chunk`'s function.
"""
function _member_setter_chunk(name::String; respelled=Pair{String,String}[], signpost::Bool=true)
    set = isempty(respelled) ? "setproperty(x::$name, s::Symbol, v) = _rb_set_member(x, s, v)" :
        join(["function setproperty(x::$name, s::Symbol, v)"; _respelling_lines(respelled);
              "    return _rb_set_member(x, s, v)"; "end"], "\n")
    return signpost ? _field_setter_text(name, set) : set * "\n\n"
end

_member_setter_helper_chunk() = """
function _rb_set_member(x::T, s::Symbol, v) where {T}
    Base.fieldindex(T, s, false) == 0 &&
        Base.throw(Base.ArgumentError(Base.string(T) * " has no field " * Base.string(s)))
    return _rb_setfield_copy(x, s, v)
end

"""

"""
    _field_setter_helpers_chunk() -> String

What the `_field_setter_chunk` methods call, emitted once. Every name is
qualified: the module's namespace belongs to the library.
"""
_field_setter_helpers_chunk() = """
\"\"\"
    setproperty(x, s::Symbol, v) -> typeof(x)

Return a copy of the struct `x` with field `s` set to `v`, converted to the
field's type. Structs cross the ABI by value, so they are immutable: this
returns a new value rather than mutating `x`. See also `setproperties`.
\"\"\"
function setproperty end

function _rb_setfield_copy(x::T, s::Symbol, v) where {T}
    i = Base.fieldindex(T, s, false)
    i == 0 && Base.error("type ", T, " has no settable field ", s)
    ft = Base.fieldtype(T, i)
    nv = Core.isa(v, ft) ? v : Base.convert(ft, v)
    return T(Base.ntuple(j -> j == i ? nv : Base.getfield(x, j), Base.fieldcount(T))...)
end

_rb_immutable_setfield_error(T, s) =
    Base.error("`", T, "` is immutable (it crosses the ABI by value), so `x.", s, " = ...` ",
               "cannot work. Use `x = setproperty(x, :", s, ", v)` or `x = setproperties(x; ",
               s, " = v)`.")

"""
