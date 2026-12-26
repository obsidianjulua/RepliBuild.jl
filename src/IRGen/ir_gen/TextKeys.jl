# TextKeys.jl — which C++ types may be text that is no `std::basic_string<char>` and no
# view of `char`s: a wide or UTF string and its view, `std::filesystem::path`, a class of
# the library's that owns its characters.
#
# Included by FunctionGen.jl, whose helpers it uses. These functions only NOMINATE: whether
# a type is text, of which character size, and whether one can be built from characters is
# the build's compiler's answer (`OwnershipUnit.TEXT_PREAMBLE`), filed in the metadata's
# `ownership.texts`. The build asks them which types to put to the compiler, and GeneratorCpp
# which positions take a Julia string (`_text_type_plan`), so the two agree.

const _WIDE_TEXT = r"^basic_string(?:_view)?<(?:wchar_t|char8_t|char16_t|char32_t)[,>]"

# Whether the scope a type's definition was read in is the standard library's.
_std_scope(facts, re) = facts isa AbstractDict && get(facts, "scope_ambiguous", false) != true &&
                        (sc = get(facts, "scope", nothing); sc isa AbstractString && occursin(re, sc))

"""
    std_text_key(c_type, structs, record_abi) -> Union{Nothing,String}

The name a type of the standard library is filed under in the metadata's `ownership`
(its `texts`) where it MAY be text a wrapper reads and builds by the build's functions:
`c_type` names, by value or by one reference (`array_position` says which), a
`std::basic_string` or `std::basic_string_view` of `wchar_t`, `char8_t`, `char16_t` or
`char32_t`, or a `std::filesystem::path`. `nothing` for anything else, a type of one of
those names in another scope included.
"""
function std_text_key(c_type::AbstractString, structs, record_abi)
    t = _unreferenced(c_type)
    t === nothing && return nothing
    for c in _scope_suffixes(t)
        facts = get(record_abi, c, get(structs, c, nothing))
        if occursin(_WIDE_TEXT, c)
            (facts === nothing || _std_scope(facts, r"^std(?:::|$)")) && return String(c)
        elseif c == "path"
            _std_scope(facts, r"^std::(?:\w+::)*filesystem(?:::|$)") && return "path"
        end
    end
    return nothing
end

"""
    text_key(c_type, structs, record_abi) -> Union{Nothing,String}

`std_text_key`, and a class of the library's that owns its characters: one whose
declarations look like a view of characters (`text_view_key`) and which the debug
information does not say C++ passes as its bytes. Where it says nothing (a class no function
crosses by value), the type may be either, and the compiler's answer is in one of the two
tables (`owns_text`).
"""
function text_key(c_type::AbstractString, structs, record_abi)
    k = std_text_key(c_type, structs, record_abi)
    k === nothing || return k
    t = _unreferenced(c_type)
    t === nothing && return nothing
    for c in _scope_suffixes(t)
        entry = get(record_abi, c, nothing)
        entry isa AbstractDict || continue
        return (get(entry, "pass", nothing) != "value" && get(entry, "conflict", false) != true &&
                !startswith(c, "basic_string") && _declares_text_view(entry)) ? String(c) : nothing
    end
    return nothing
end

"Whether the debug information settles that the type filed under `key` (`text_key`) owns its characters: the standard library's are told apart by name, and a class of the library's by C++ passing it by reference."
owns_text(key::AbstractString, structs, record_abi)::Bool =
    std_text_key(key, structs, record_abi) !== nothing ||
    (e = get(record_abi, key, nothing); e isa AbstractDict && get(e, "pass", nothing) == "reference")

# `c_type` with one reference and the cv-qualifiers cut; `nothing` for a pointer, an array
# or a function.
function _unreferenced(c_type::AbstractString)
    t = _strip_top_cv(String(c_type))
    t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : t
    t = _strip_top_cv(String(t))
    return (isempty(t) || occursin(r"[*&(\[]", _outside_template_args(t))) ? nothing : String(t)
end

"""
    text_view_element(key, structs, record_abi) -> Bool

Whether the elements of the array, view or list of initial values filed under `key`, at
its last level, may be views of characters (`text_view_key`, or a view of wide ones): the
row then also asks for the functions that make and read them (`OwnershipUnit`'s `texts` row).
"""
function text_view_element(key::AbstractString, structs, record_abi)::Bool
    t = _unreferenced(key)
    for _ in 1:8
        t === nothing && return false
        m = match(r"^(?:[\w:]*::)?(?:vector|span|initializer_list|\w*[sS]pan)<(.*)>$"s, t)
        m === nothing && break
        args = _template_arguments(String(m.captures[1]))
        t = isempty(args) ? nothing : _unreferenced(args[1])
        t !== nothing && any(c -> startswith(c, "vector<"), _scope_suffixes(t)) && continue
        break
    end
    (t === nothing || t == key) && return false
    k = std_text_key(t, structs, record_abi)
    k === nothing || return startswith(k, "basic_string_view<")
    own = text_key(t, structs, record_abi)
    return text_view_key(t, structs, record_abi) !== nothing && (own === nothing || !owns_text(own, structs, record_abi))
end

# The arguments of a template list, split at its own commas.
function _template_arguments(s::AbstractString)::Vector{String}
    out = String[]
    depth = 0
    from = firstindex(s)
    for i in eachindex(s)
        c = s[i]
        c in ('<', '(') ? (depth += 1) : c in ('>', ')') ? (depth -= 1) : nothing
        (c == ',' && depth == 0) || continue
        push!(out, strip(s[from:prevind(s, i)]))
        from = nextind(s, i)
    end
    push!(out, strip(s[from:end]))
    return out
end
