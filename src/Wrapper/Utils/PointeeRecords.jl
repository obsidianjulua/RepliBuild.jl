# Utils/PointeeRecords.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# The types a wrapper only names: the system records a caller has to allocate
# (`_adopt_pointee_records!`), and what stands for the ones with no layout
# (`_placeholder_sizes`, `_placeholder_chunk`). One answer for both generators.

"""
    _adopt_pointee_records!(metadata, sanitize, language) -> Vector{String}

Add the system records an exported function takes by pointer (`struct
sockaddr_in *out`; the metadata's `pointee_records`, `Compiler._pointee_records`)
to the wrap's `struct_definitions`, so they are emitted, screened, exported and
listed like any record, and return their names. Each is marked `"pointee"`.

  * One whose Julia name is another type's is left out: the name is the library's.
  * So is a part of one (`struct in_addr` in a `sockaddr_in`) whose name the wrapper
    did not have: a function, a global or an enumerator of the library, or a name of
    Julia's, keeps it. The part is then a field of bytes, and a pointer to such a
    type an untyped one (`_member_without`). A name a signature spells
    was a type already, and the screen leaves whatever stands beside it as it was
    (`_screen_records`): C's `struct stat` is `stat`, and a function `stat` is `stat_`.
  * In a C++ wrapper so is one with a bitfield: it would be a `mutable struct`,
    whose array holds references where C has the records.

**No record of the library changes by it.** One that holds such a record by value
(`struct conn { int fd; struct sockaddr_in peer; }`) was laid out without knowing
it and keeps that shape: the generators measure a library record's members with
[`_library_records`](@ref) and give a `"pointee"` its own layout table.
"""
function _adopt_pointee_records!(metadata::AbstractDict, sanitize, language::Symbol)::Vector{String}
    records = get(metadata, "pointee_records", nothing)
    defs = get(metadata, "struct_definitions", nothing)
    adopted = String[]
    (records isa AbstractDict && defs isa AbstractDict) || return adopted
    jl(k) = String(sanitize(replace(String(k), r"^__enum__" => "")))
    taken = Set{String}(jl(k) for k in Iterators.flatten((keys(defs), keys(get(metadata, "header_enums", Dict{String,Any}())))))
    spelled, bound = _spelled_type_names(metadata), _library_value_names(metadata)
    # A name the module did not have as a type, and has as something else.
    in_the_way(n) = !(n in spelled) && !(jl(n) in taken) && (jl(n) in bound || _fresh_binding(jl(n)) !== nothing)
    for name in sort!(collect(String.(keys(records))))
        r = records[name]
        def = r isa AbstractDict ? get(r, "definition", nothing) : nothing
        (def isa AbstractDict && !(jl(name) in taken) && !in_the_way(name)) || continue
        language !== :c && any(m -> haskey(m, "bit_size"), get(def, "members", ())) && continue
        push!(adopted, name)
    end
    for name in adopted
        d = Dict{String,Any}(records[name]["definition"])
        d["members"] = Any[_member_without(m, in_the_way) for m in get(d, "members", ())]
        d["pointee"] = true
        defs[name] = d
    end
    return adopted
end

# `m`, naming no type that is `in_the_way`: a pointer to one is untyped, and one
# held by value is its bytes.
function _member_without(m::AbstractDict, in_the_way)
    t, c = String(get(m, "julia_type", "")), String(get(m, "c_type", ""))
    # (A Julia spelling's own words, `Ptr` and `Cint`, are not in the C one.)
    names = (x.match for x in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", t))
    any(n -> occursin(Regex("\\b" * n * "\\b"), c) && in_the_way(String(n)), names) || return m
    size = Int(get(m, "size", 0))
    out = Dict{String,Any}(m)
    if endswith(c, '*') || startswith(t, "Ptr{")
        out["julia_type"], out["c_type"] = "Ptr{Cvoid}", "void*"
    else
        out["julia_type"], out["c_type"] = "NTuple{$size, UInt8}", "unsigned char[$size]"
    end
    return out
end

# The names the library binds beside its types: functions, globals, enumerators
# and the constants of unnamed enums. Each would give way to a new type.
function _library_value_names(metadata::AbstractDict)::Set{String}
    out = Set{String}(String(get(f, "name", "")) for f in get(metadata, "functions", ()))
    globals = get(metadata, "globals", nothing)
    globals isa AbstractDict && union!(out, String.(keys(globals)))
    for (k, d) in get(metadata, "struct_definitions", Dict{String,Any}())
        startswith(String(k), "__enum__") && d isa AbstractDict || continue
        union!(out, (String(get(e, "name", "")) for e in get(d, "enumerators", ()) if e isa AbstractDict))
    end
    for members in values(get(metadata, "header_enums", Dict{String,Any}()))
        union!(out, (String(first(m)) for m in members))
    end
    return union!(out, (String(first(c)) for c in get(metadata, "header_anon_enum_constants", ())))
end

# The type names the library's signatures and records spell: each is a type of
# the module already, if only one to point at.
function _spelled_type_names(metadata::AbstractDict)::Set{String}
    out = Set{String}()
    spelled!(d) = d isa AbstractDict && for m in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", string(get(d, "julia_type", "")))
        push!(out, m.match)
    end
    for f in get(metadata, "functions", ())
        foreach(spelled!, get(f, "parameters", ()))
        spelled!(get(f, "return_type", nothing))
    end
    for d in values(get(metadata, "struct_definitions", Dict{String,Any}()))
        d isa AbstractDict && foreach(spelled!, get(d, "members", ()))
    end
    return out
end

_is_pointee(info) = info isa AbstractDict && get(info, "pointee", false) == true

"""
    _library_records(dwarf_structs) -> AbstractDict

`dwarf_structs` without the records [`_adopt_pointee_records!`](@ref) added: what
a record of the library is measured with. The same object when there is none.
"""
_library_records(dwarf_structs::AbstractDict) =
    any(_is_pointee, values(dwarf_structs)) ? filter(p -> !_is_pointee(p.second), dwarf_structs) : dwarf_structs

"""
    _placeholder_sizes(metadata, sanitize) -> Dict{String,Int}

By Julia name, the bytes of the records the metadata knows without a layout
(`pointee_records`, and `record_abi` for those crossed by value): their size, or
0 for one with no bytes anybody reads (a C++ tag such as `std::nothrow_t`, GNU
C's empty struct). A name two records of different sizes share is left out.
"""
function _placeholder_sizes(metadata::AbstractDict, sanitize)::Dict{String,Int}
    out = Dict{String,Int}()
    clash = Set{String}()
    for table in ("record_abi", "pointee_records")
        records = get(metadata, table, nothing)
        records isa AbstractDict || continue
        for (name, r) in records
            r isa AbstractDict || continue
            jl = String(sanitize(String(name)))
            n = get(r, "empty", false) == true ? 0 : something(_metadata_int(get(r, "byte_size", nothing), nothing), -1)
            if get(r, "conflict", false) == true || get(out, jl, n) != n
                push!(clash, jl)
            elseif n >= 0
                out[jl] = n
            end
        end
    end
    foreach(n -> delete!(out, n), clash)
    return out
end

"""
    _placeholder_chunk(name, sizes) -> String

The definition of a type the module only points at. It is a
`RepliBuild.NoLayout.Record`: `Ptr{T}` is what it is for, and asking Julia for a
`T` (`T()`, `Ref{T}()`, `zeros(T, 1)`, an array of them at a call) is an error
that gives its size, where `sizes` has it. As `struct T end`, `Ref(T())` was the
address of no bytes for C to write to.

One with no bytes in C either keeps the plain empty struct: `T()` is how a caller
passes a tag.
"""
function _placeholder_chunk(name::AbstractString, sizes::AbstractDict)::String
    n = get(sizes, name, nothing)
    n == 0 && return "struct $name end\n"
    return "struct $name <: RepliBuild.NoLayout.Record; $name(::RepliBuild.NoLayout.Never) = new(); end\n" *
           (n === nothing ? "" : "RepliBuild.NoLayout.byte_size(::Type{$name}) = $n\n")
end

# The placeholders a wrapper's text defines, with the size of each that has one
# (`_layout_chunk`'s `sized`).
_sized_placeholders(text::AbstractString, sizes::AbstractDict) =
    Dict{String,Int}(n => sizes[n] for (n, k) in _emitted_type_kinds(text)
                     if k == "placeholder" && get(sizes, n, 0) > 0)
