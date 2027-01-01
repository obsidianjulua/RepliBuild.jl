# Wrapper/Utils/MemberConstructors.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# A constructor of a padded struct that takes the library's members alone, and one
# of a record whose members are behind an anonymous union.

"""
    _member_constructor_chunk(struct_text, members_of, defined_text) -> String

One method `T(a, b)` for each struct of fields in `struct_text` that holds
padding (`struct rename { unsigned id; const char *name; }` is `id`, four
bytes, `name`): the members in order, the padding filled with zeros. Julia's
own constructor takes the padding as an argument and is not touched; this one
is beside it, with fewer arguments. `members_of` names, per struct, the fields
that are the library's members: every other field is padding, whatever either
is called (a C member may be called `_pad_0`).

A struct is left as it is where its name already has a method taking as many
arguments in `defined_text` (the wrapper's structs and functions): a library
function `stat(path, buf)` beside `struct stat`, or the constructor from
bytes. So is a struct of padding alone, whose `T()` exists. The names left out
for a method in the way are printed.
"""
function _member_constructor_chunk(struct_text::AbstractString, members_of::AbstractDict,
                                   defined_text::AbstractString)::String
    (isempty(members_of) || !occursin("::NTuple{", struct_text)) && return ""
    padded = Tuple{String,Vector{Tuple{String,Int}}}[]       # field => its padding bytes, or 0 for a member
    fields_of = _emitted_field_lists(struct_text)
    for name in sort!(String[String(k) for k in keys(members_of)])
        fields = get(fields_of, name, nothing)
        fields === nothing && continue
        plan = Tuple{String,Int}[]
        for (f, t) in fields
            pad = f in members_of[name] ? nothing : match(r"^NTuple\{(\d+), UInt8\}$", t)
            push!(plan, (f, pad === nothing ? 0 : parse(Int, pad.captures[1])))
        end
        given = count(p -> p[2] == 0, plan)
        0 < given < length(plan) && push!(padded, (name, plan))
    end
    isempty(padded) && return ""

    taken = _arities_defined(Set{String}(first.(padded)), defined_text)

    io = IOBuffer()
    left = String[]
    for (name, plan) in padded
        given = count(p -> p[2] == 0, plan)
        if _takes_as_many(taken, name, given)
            push!(left, name)
            continue
        end
        args, values = String[], String[]
        for (f, pad) in plan
            if pad > 0
                push!(values, "_rb_padding(Base.Val($pad))")
                continue
            end
            a = _argument_name(f, length(args) + 1; taken = args, avoid = (name, "_rb_padding"))
            while a in args
                a *= "_"
            end
            push!(args, a)
            push!(values, a)
        end
        println(io, name, "(", join(args, ", "), ") = ", name, "(", join(values, ", "), ")")
    end
    isempty(left) ||
        println("  wrap: $(length(left)) struct(s) have padding their constructor asks for, since a function of their ",
                "name takes as many arguments as they have members (use the constructor with every field): ",
                join(first(left, 8), ", "), length(left) > 8 ? ", …" : "")
    text = String(take!(io))
    return isempty(text) ? "" : """
    # =============================================================================
    # Structs with padding, from their members alone (the padding is zero). The
    # constructor that takes every field, padding included, is Julia's own.
    # =============================================================================

    _rb_padding(::Base.Val{N}) where {N} = Base.ntuple(_ -> 0x00, Base.Val(N))
    """ * text * "\n"
end

# The arities the methods of each of `names` take in `defined_text`, `(fixed,
# vararg)`, read only where the text defines more under one of the names than a
# zero-initializer.
function _arities_defined(names::Set{String}, defined_text::AbstractString)::Dict{String,Vector{Tuple{Int,Bool}}}
    taken = Dict{String,Vector{Tuple{Int,Bool}}}()
    any(m -> m.captures[1] in names,
        eachmatch(r"^[ \t]*(?:function[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)\((?!\)[ \t]*$)"m, defined_text)) || return taken
    for (sig, _) in _method_definitions(defined_text)
        n = String(first(split(sig, '('; limit = 2)))
        n in names && push!(get!(taken, n, Tuple{Int,Bool}[]), _signature_arity(sig))
    end
    return taken
end
_takes_as_many(taken, name, n) = any(a -> a[1] == n || (a[2] && a[1] <= n), get(taken, name, ()))

# =============================================================================
# THE MEMBERS BEHIND AN ANONYMOUS UNION
# =============================================================================

# Whether a member is one plain number, enumerator or address in the record. The
# table of virtual functions is an address no caller gives.
function _is_scalar_member(m, dwarf_structs)::Bool
    (haskey(m, "bit_size") || haskey(m, "vector_size") || get(m, "anonymous_member", false) == true ||
     startswith(String(something(get(m, "name", nothing), "")), "_vptr")) && return false
    t = String(get(m, "julia_type", ""))
    haskey(dwarf_structs, t) && return false             # a record named like a number
    return haskey(_C_PRIM_FIELD_LAYOUT, t) || startswith(t, "Ptr{") || t == "Cstring" ||
           haskey(dwarf_structs, "__enum__" * t)
end

"""
    _scalar_members(info, dwarf_structs, definition, at = 0) -> (members, readings)

The scalar members a record is made of, when it is made of nothing else: in
order, an anonymous struct's in its place and an anonymous union's first
member's for the union, each `(name, offset, size)`; `nothing` where a member is
no scalar. `readings` are the types of every list of scalars the unions allow,
the first one's among them; `nothing` where there are too many to list.
"""
function _scalar_members(info, dwarf_structs, definition, at::Int = 0, depth::Int = 0)
    members = [m for m in get(info, "members", []) if get(m, "offset", "0x0") !== nothing]
    (isempty(members) || depth > 8) && return (nothing, Set{Vector{String}}())
    parts = map(members) do m
        off = at + _parse_int_or_hex(get(m, "offset", "0x0"))
        if get(m, "anonymous_member", false) == true
            inner = definition(m)
            return inner === nothing ? (nothing, Set{Vector{String}}()) :
                   _scalar_members(inner, dwarf_structs, definition, off, depth + 1)
        end
        name = get(m, "name", nothing)
        (name === nothing || !_is_scalar_member(m, dwarf_structs)) && return (nothing, Set{Vector{String}}())
        return (Tuple{String,Int,Int}[(String(name), off, _metadata_int(get(m, "size", 0), 0))],
                Set([String[String(m["julia_type"])]]))
    end
    any(p -> p[2] === nothing, parts) && return (first(first(parts)), nothing)
    if get(info, "kind", "struct") == "union"
        readings = reduce(union, last.(parts))
        return (first(first(parts)), length(readings) > 64 ? nothing : readings)
    end
    readings = Set([String[]])
    for p in parts
        readings = Set(vcat(a, b) for a in readings for b in p[2])
        length(readings) > 64 && return (nothing, nothing)
    end
    any(p -> p[1] === nothing, parts) && return (nothing, readings)
    return (reduce(vcat, first.(parts)), readings)
end

# The names a record answers in `struct_text`: its fields and its `getproperty`'s.
function _answered_names(name::AbstractString, fields, struct_text::AbstractString)::Set{String}
    out = Set{String}(first.(fields))
    m = match(Regex("^function Base\\.getproperty\\(x::\\Q$name\\E, s::Symbol\\)\\n(.*?)^end\$", "ms"), struct_text)
    m === nothing || union!(out, (String(b.captures[1]) for b in eachmatch(r"\bs === :([^\s()]+)", m.captures[1])))
    union!(out, (String(b.captures[1]) for b in
                 eachmatch(Regex("^function _rb_member\\(x::\\Q$name\\E, ::Base\\.Val\\{:(\\S+)\\}\\)\$", "m"), struct_text)))
    return out
end

"""
    _scalar_constructor_chunk(struct_text, dwarf_structs, jname, definition, field_name, defined_text) -> String

`V3(x, y, z)` for a record whose bytes are exactly its scalar members, where the
struct Julia holds it as does not have them as fields: GLM's `vec3`, three
anonymous unions `union { T x, r; }`, or one of whole structs; and a packed
struct held as bytes. The members are the ones the debug information lists
first, which is what C++'s `V3{1, 2, 3}` sets, and each is converted to the type
it reads as, as `setproperty` converts it.

`jname(key)` is the struct a record is emitted as, or `nothing`. Nothing is added,
and the names are printed, where a union allows another list of as many scalars
of other types (`union { int i; float f; }`), and where a function or
constructor of the struct's name takes as many arguments. The arguments are
numbers, enumerators, characters and addresses, so Julia's own constructor, from
the values of the fields, keeps every call it had.
"""
function _scalar_constructor_chunk(struct_text::AbstractString, dwarf_structs, jname::Function, definition::Function,
                                   field_name::Function, defined_text::AbstractString)::String
    found = Tuple{String,Vector{Tuple{String,Int,Int}},Bool}[]
    for key in sort!(String[String(k) for k in keys(dwarf_structs)])
        info = dwarf_structs[key]
        (info isa AbstractDict && !startswith(key, "__enum__") && get(info, "kind", "struct") != "union" &&
         get(info, "anonymous", false) != true && get(info, "conflict", false) != true &&
         isempty(something(get(info, "base_classes", nothing), ()))) || continue
        name = jname(key)
        name === nothing && continue
        size = something(_metadata_int(get(info, "byte_size", nothing), nothing), 0)
        size > 0 || continue
        (members, readings) = _scalar_members(info, dwarf_structs, definition)
        members === nothing && continue
        ends = 0
        exact = all(members) do (_, off, n)
            fits = n > 0 && off == ends
            ends = off + n
            return fits
        end
        (exact && ends == size) || continue
        same = readings !== nothing && count(r -> length(r) == length(members), readings) == 1
        push!(found, (name, members, same))
    end
    isempty(found) && return ""

    # Held as immutable structs without those members as their fields.
    fields_of = _emitted_field_lists(struct_text)
    immutable = Set{String}(m.captures[1] for m in eachmatch(r"^struct ([A-Za-z_][A-Za-z0-9_]*)\s*$"m, struct_text))
    filter!(found) do (name, members, _)
        name in immutable && haskey(fields_of, name) || return false
        fields = fields_of[name]
        return length(fields) != length(members) ||
               any(((f, m),) -> first(f) != String(field_name(first(m))), zip(fields, members))
    end
    isempty(found) && return ""

    taken = _arities_defined(Set{String}(first.(found)), defined_text)
    io = IOBuffer()
    unclear, left = String[], String[]
    for (name, members, same) in found
        same || (push!(unclear, name); continue)
        _takes_as_many(taken, name, length(members)) && (push!(left, name); continue)
        answered = _answered_names(name, fields_of[name], struct_text)
        reads = String[_blob_member_name(raw, field_name) for (raw, _, _) in members]
        # A struct of fields answers its own members' field names.
        reads = String[r in answered ? r : String(field_name(raw)) for (r, (raw, _, _)) in zip(reads, members)]
        all(in(answered), reads) || continue
        args = String[]
        for (raw, _, _) in members
            a = _argument_name(String(field_name(raw)), length(args) + 1; taken = args, avoid = (name, "_rb_put", "_RB_SCALAR"))
            while a in args
                a *= "_"
            end
            push!(args, a)
        end
        println(io, "function ", name, "(", join((a * "::_RB_SCALAR" for a in args), ", "), ")")
        println(io, "    _rb_o = ", name, "()")
        println(io, "    _rb_r = Ref{", name, "}(_rb_o)")
        println(io, "    GC.@preserve _rb_r begin")
        println(io, "        _rb_p = Base.unsafe_convert(Ptr{Cvoid}, _rb_r)")
        for (a, r, (_, off, _)) in zip(args, reads, members)
            println(io, "        _rb_put(_rb_p + ", off, ", _rb_o.", r, ", ", a, ")")
        end
        println(io, "    end\n    return _rb_r[]\nend")
    end
    report(names, why) = isempty(names) ||
        println("  wrap: $(length(names)) struct(s) have no constructor from their members' values, since ", why, ": ",
                join(first(names, 8), ", "), length(names) > 8 ? ", …" : "")
    report(unclear, "a union in each could take the same number of values of other types (use `setproperties(T(); member = value)`)")
    report(left, "a function of their name takes as many arguments (use `setproperties(T(); member = value)`)")
    text = String(take!(io))
    return isempty(text) ? "" : """
    # =============================================================================
    # Structs whose members are behind an anonymous union, or in a packed record,
    # from the members C lists first: `V3(1, 2, 3)` is C++'s `V3{1, 2, 3}`.
    # =============================================================================

    const _RB_SCALAR = Base.Union{Base.Number, Base.Enum, Base.AbstractChar, Base.Ptr, Base.Cstring}
    _rb_put(p, ::T, v) where {T} = unsafe_store!(Ptr{T}(p), Base.convert(T, v))
    """ * text * "\n"
end
