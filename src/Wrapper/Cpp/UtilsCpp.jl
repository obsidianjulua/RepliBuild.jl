# =============================================================================
# C++ UTILITY FUNCTIONS
# =============================================================================

# Helper: sanitize a C++ type name to a valid Julia struct/type identifier. Two
# types of one library whose names this would make one keep their own underscores
# (`_type_name_plan`, Wrapper/Utils/TypeNames.jl).
_sanitize_cpp_type_name(name::AbstractString)::String =
    _planned_name(_TYPE_NAMES[], :type, name, _curated_cpp_type_name)

function _cpp_type_punctuation(name::AbstractString)::String
    s = replace(string(name), "::" => "_")
    s = replace(s, "<"  => "_")
    s = replace(s, ">"  => "")
    s = replace(s, ","  => "_")
    s = replace(s, " "  => "_")
    s = replace(s, "-"  => "minus_")
    s = replace(s, "+"  => "plus_")
    s = replace(s, "*"  => "star_")
    # Catch-all: anything still not identifier-legal becomes '_'. The named
    # replacements above are a curated list, and DWARF emits C++ spellings that
    # are not on it — a lambda's type is literally
    #   (lambda at ./src/llama-model-loader.cpp:1538:79)
    # carrying '(', ')', '/', '.' and single ':'. Those reached a struct FIELD
    # unaltered and the emitted module was a **syntax error**, so all 98k lines
    # of the llama.cpp wrapper were dead — not one function callable. The struct
    # NAME survived only because its emitter happened to apply a stricter pass,
    # which is exactly the kind of disagreement a total function removes.
    # Same idiom already used for member names (GeneratorCpp.jl ~979). Runs
    # before the '_+' collapse so a run of substituted characters folds to one.
    return replace(s, r"[^A-Za-z0-9_]" => "_")
end

# `own`: every underscore of `name` itself stays (`_own_underscores`).
function _curated_cpp_type_name(name::AbstractString; own::Bool = false)::String
    own && return _finished_cpp_type_name(_own_underscores(_cpp_type_punctuation, name))
    s = _cpp_type_punctuation(name)
    # Collapse consecutive underscores and trim trailing ones so that every
    # call-site (struct definitions, field types, function parameters, …)
    # produces identical identifiers for the same C++ type.
    s = replace(s, r"_+" => "_")
    # A C++ name that is ALL underscores survives every replacement above as a
    # single "_", which the rstrip below then empties. oneDNN spells the zero
    # enumerator of both `enum class inner_blk_t { _, _4a, … }` and
    # `block_dim_t { _, _A, … }` literally `_` (src/common/tag_traits.hpp), and
    # `_` is a perfectly legal C++ identifier, so DWARF records it faithfully.
    # The empty string then reached an identifier position and the emitted
    # module was a syntax error — `@enum inner_blk_t::Cint begin` followed by
    # ` = 0` — which `_assert_wrapper_parses` refuses, killing a 271k-line
    # wrapper over two enumerators.
    #
    # `_` is NOT a usable repair. Julia parses `@enum T _ = 0` and evaluates it,
    # but all-underscore identifiers are WRITE-ONLY — "their values cannot be
    # used in expressions" — so the enumerator could never be referenced. Here
    # that is value 0, the C++ default (`inner_blk_t{}`), and a member nobody
    # can name is barely better than the dropped member this must not become.
    # Escape it with the same `c_` prefix the keyword and Base-collision
    # branches below use; `c__` reads back, round-trips through `T(0)` and
    # shows up in `instances()`.
    #
    # `_sanitize_c_type_name` (Wrapper/C/UtilsC.jl) guards the empty case and
    # this one did not — the same two-generators-one-guard split as the
    # namespace phantom-`this` bug. Both are fixed; keep them in step.
    #
    # Note the asymmetry that REMAINS on purpose: C returns "_UnknownType" for a
    # genuinely empty name, C++ still returns "". Do not "fix" that to match —
    # callers here use empty as a SENTINEL. GeneratorCpp.jl:2390 reads
    # `isempty(inner_safe) ? "Ptr{Cvoid}" : "$wrapper_kw{$inner_safe}"`, so a
    # non-empty placeholder would emit `Ptr{_UnknownType}` where `Ptr{Cvoid}`
    # is meant; GeneratorCpp.jl:1553 gates on it too. All-underscore is a
    # distinct case from empty, which is why it is repaired here and empty is
    # left alone.
    was_all_underscore = !isempty(s) && all(==('_'), s)
    s = String(rstrip(s, '_'))
    was_all_underscore && (s = "c__")
    return _finished_cpp_type_name(s)
end

function _finished_cpp_type_name(s::String)::String
    if !isempty(s) && isdigit(s[1])
        s = "_" * s
    end
    if s in ("for", "if", "else", "while", "function", "struct", "end", "module", "using", "import", "export", "return", "continue", "break", "try", "catch", "finally", "macro", "quote", "let", "local", "global", "const", "do", "baremodule", "begin", "elseif", "true", "false", "abstract", "type", "mutable", "primitive")
        s = "c_" * s
    end
    # Capitalized Base/Core bindings are not keywords, so they survive the check
    # above, but a C++ type emitted under one of these bare names (e.g. a nested
    # `enum Type`, a `Ref`/`Ptr`/`Vector` class) shadows the builtin and breaks
    # every `::Type{…}`/`Ptr{…}` annotation in the generated module. Rename them
    # the same way so the emitted identifier never collides with Base.
    if s in ("Type", "Ref", "Ptr", "Vector", "Array", "Any", "Val", "Module",
             "Function", "Tuple", "Union", "NTuple", "Nothing", "Some", "Pair",
             "Dict", "Set", "Enum", "String", "Symbol", "Expr", "Base", "Core", "Main")
        s = "c_" * s
    end
    return s
end

"""
    _is_julia_type_spelling(t) -> Bool

True when `t` is already written as a Julia type and must be passed through
untouched (`Int32`, `Ptr{Cvoid}`, `NTuple{4, UInt8}`), false when it is still a
raw C++ spelling that needs sanitizing (`initializer_list<range_nfd>`,
`std::vector<int>`).

The distinction matters because the two cases need opposite treatment: running
`_sanitize_cpp_type_name` over `Ptr{Cvoid}` would corrupt it into `Ptr_Cvoid`,
while NOT running it over a C++ template spelling emits `<`/`>` into an
identifier position and produces a syntax error. Testing the character set is
enough — Julia type expressions use only word characters, braces, commas and
spaces, and every C++ construct that breaks the parser (`<`, `>`, `(`, `:`,
`*`, `/`) is outside that set.
"""
function _is_julia_type_spelling(t::AbstractString)::Bool
    isempty(t) && return false
    # `Name` or `Name{...}` — spaces are legal only INSIDE the braces. Allowing
    # them anywhere let `unsigned int` through, which is two juxtaposed
    # identifiers and just as much a syntax error in a `::` position as `<` is.
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*(\{[A-Za-z0-9_{}, ]*\})?$", t) || return false
    return count(==('{'), t) == count(==('}'), t)
end

"""Normalize an inferred Julia type string to a ccall-compatible type alias."""
function _normalize_stl_elem_type(jtype::String)::String
    if jtype in ("Cint", "Int32")
        return "Cint"
    elseif jtype in ("Cdouble", "Float64")
        return "Cdouble"
    elseif jtype in ("Cfloat", "Float32")
        return "Cfloat"
    elseif jtype == "Int64"
        return "Int64"
    elseif jtype == "UInt64"
        return "UInt64"
    end
    return jtype
end

"""
    _fuzzy_dwarf_lookup(c_type, dwarf_structs) -> Union{String, Nothing}

The `struct_definitions` key a C type name means: `TypeUtils._fuzzy_struct_lookup`,
the one lookup both sides of a call use.
"""
_fuzzy_dwarf_lookup(c_type::AbstractString, dwarf_structs) =
    JLCSIRGenerator.TypeUtils._fuzzy_struct_lookup(String(c_type), dwarf_structs)

# =============================================================================
# THE NAMES OF AN ANONYMOUS MEMBER, IN C++
# =============================================================================
#
# GeneratorC's `_inject`, for GeneratorCpp's records. Here an anonymous union
# has `get_<m>`/`set_<m>!` functions and a struct has properties, so what the
# record around one writes is an expression of the member's value: a `reach`,
# `(raw, name, read, write)` per name, with `read(h)` and `write(h, v)` the text
# that reads the member of the value `h` and that gives `h` with it set.

# The definition of a member's type (`_exposed_members`).
function _member_definition_cpp(m, dwarf_structs, best_dwarf_key)
    t = String(get(m, "julia_type", ""))
    haskey(dwarf_structs, t) && return dwarf_structs[t]
    return get(dwarf_structs, get(best_dwarf_key, _sanitize_cpp_type_name(t), ""), nothing)
end

# A record whose `getproperty` and `setproperty` answer `names`.
_record_reach(names) = Any[(raw = n, name = n, read = h -> "getproperty($h, :$n)",
                            write = (h, v) -> "setproperty($h, :$n, $v)") for n in names]

# What an anonymous member `m` of a type in `member_reach` exposes and can be read.
function _exposed_reach(m, member_reach, definition, field_name)
    inner = get(member_reach, _sanitize_cpp_type_name(String(get(m, "julia_type", ""))), nothing)
    out = Any[]
    inner === nothing && return out
    for (raw, off) in _exposed_members(definition(m), definition)
        off < 0 && continue
        name = _blob_member_name(raw, field_name)
        i = findfirst(e -> e.name == name, inner)
        i === nothing || push!(out, (raw = raw, name = name, read = inner[i].read, write = inner[i].write))
    end
    return out
end

"""
    _union_reach(reached, member_reach, definition, field_name) -> Vector

The reach of an anonymous union: `reached` is `(member, type, settable)` for
each member that has accessors. An anonymous struct in it gives its names.
"""
function _union_reach(reached, member_reach, definition, field_name)
    out = Any[]
    for (m, _, settable) in reached
        haskey(m, "bit_size") && continue
        raw = String(m["name"])
        suffix = replace(raw, r"[^A-Za-z0-9_]" => "_")
        if get(m, "anonymous_member", false) == true
            for e in _exposed_reach(m, member_reach, definition, field_name)
                push!(out, (raw = e.raw, name = e.name, read = h -> e.read("get_$suffix($h)"),
                            write = settable && e.write !== nothing ?
                                (h, v) -> "set_$(suffix)!($h, $(e.write("get_$suffix($h)", v)))" : nothing))
            end
        else
            push!(out, (raw = raw, name = _blob_member_name(raw, field_name), read = h -> "get_$suffix($h)",
                        write = settable ? (h, v) -> "set_$(suffix)!($h, $v)" : nothing))
        end
    end
    return unique!(e -> e.name, out)
end

"""
    _union_property_chunks(name, reach, field_name) -> Vector{String}

`getproperty`, `propertynames` and `setproperty` of an anonymous union, over its
accessors. Its field `data` is its bytes, so a member called `data` is reached
by `get_data` alone here; the record around the union answers it.
"""
function _union_property_chunks(name::AbstractString, reach, field_name)::Vector{String}
    own = filter(e -> e.name != "data", reach)
    isempty(own) && return String[]
    respelled = _member_respellings(String[], String[e.raw for e in own], field_name; fields = false)
    L = String["function Base.getproperty(x::$name, s::Symbol)"]
    append!(L, _respelling_lines(respelled))
    append!(L, "    s === :$(e.name) && return $(e.read("x"))" for e in own)
    push!(L, "    return getfield(x, s)", "end", "")
    setters = String["    if s === :$(e.name)\n        return $(e.write("x", "v"))\n    end" for e in own if e.write !== nothing]
    return String[join(L, "\n") * "\n", _propertynames_chunk(name, String[e.name for e in own]),
                  _blob_setter_chunk(String(name), String[], setters; respelled)]
end

"""
    _injected_members(members, info, member_reach, definition, field_name) -> Vector

The names the anonymous members among `members` put in the scope of the record
`info`, each `(raw, name, at, read, write)` with the place of the member that
holds it. A member the record has itself keeps its name. Of two anonymous
members that give one name, the class's own hides a base's, and two bases' is
ambiguous in C++ and given to neither.
"""
function _injected_members(members, info, member_reach, definition, field_name)
    any(m -> get(m, "anonymous_member", false) == true, members) || return Any[]
    own = Set{String}(String(get(m, "julia_type", "")) for m in get(info, "members", [])
                      if get(m, "anonymous_member", false) == true)
    real = Set{String}()
    for m in members
        n = get(m, "name", nothing)
        n === nothing || union!(real, (String(n), String(field_name(replace(String(n), '$' => '_')))))
    end
    found = Any[]
    for (i, m) in enumerate(members)
        get(m, "anonymous_member", false) == true || continue
        for e in _exposed_reach(m, member_reach, definition, field_name)
            (e.raw in real || e.name in real) && continue
            push!(found, (raw = e.raw, name = e.name, at = i, read = e.read, write = e.write,
                          own = String(get(m, "julia_type", "")) in own))
        end
    end
    return filter(found) do e
        rivals = filter(o -> o.name == e.name, found)
        length(rivals) == 1 || (e.own && e === first(filter(o -> o.own, rivals)))
    end
end
