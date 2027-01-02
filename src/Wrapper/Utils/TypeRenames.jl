# Wrapper/Utils/TypeRenames.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# `[wrap.rename_types]`: the Julia name a recipe chooses for a type.
#
# One table per wrap, inside the plan both type sanitizers read
# (`_TypeNamePlan.renames`, Wrapper/Utils/TypeNames.jl), so every emitter that
# names a type has the chosen name without asking. A class's member functions
# take it as their prefix in `_julia_function_name`, through the function name
# plan. The name the type would have had is bound nowhere.

"""
    _TypeRenames

The `[wrap.rename_types]` table resolved against one library. `types` is each
renamed type by the metadata's spelling of it (`_type_key`) and `derived` by
the Julia name it would have had, where no other type has that name too: what
the sanitizers ask. `spelled` also has each with its scope: what a function's
`class` and a type argument are looked up in (`_renamed_type`). `screened`
are the types named as the metadata spells C's own (`struct Bool`), which the name
screen gives the chosen name in the metadata (`_screen_records`), since a
sanitizer cannot tell one from C's `bool`. `chosen` is each chosen name with
its key and the type, and `memo` what the sanitizers have answered.
"""
struct _TypeRenames
    types::Dict{String,String}
    derived::Dict{String,String}
    spelled::Dict{String,String}
    screened::Dict{String,String}
    chosen::Dict{String,Tuple{String,String}}
    memo::Dict{String,String}
    language::Symbol
end
_TypeRenames(language::Symbol = :cpp) = _TypeRenames(Dict{String,String}(), Dict{String,String}(), Dict{String,String}(),
                              Dict{String,String}(), Dict{String,Tuple{String,String}}(), Dict{String,String}(), language)

# A C++ type's spelling for comparing: DWARF and the demangler differ in spaces
# and in the case of an integer's suffix.
_type_key(t::AbstractString)::String = _same_type_spelling(t)

_type_renames()::Union{Nothing,_TypeRenames} =
    (p = _TYPE_NAMES[]; (p === nothing || isempty(p.renames.chosen)) ? nothing : p.renames)

"Whether a recipe chose `name` for a type of this library: such a type answers to no older name."
_is_chosen_type(name::AbstractString)::Bool = (r = _type_renames(); r !== nothing && haskey(r.chosen, name))

# What the sanitizers answer for `name`, `own` being their answer without the table.
function _chosen_type_name(r::_TypeRenames, name::AbstractString, own)::String
    return get!(r.memo, String(name)) do
        haskey(r.chosen, name) && return String(name)
        chosen = get(r.types, _type_key(name), nothing)
        chosen === nothing || return chosen
        mine = own()
        return get(r.derived, mine, mine)
    end
end

# The name the type `t` would have without `[wrap.rename_types]`: bound nowhere.
_name_before_rename(t::AbstractString, sanitize = _type_sanitizer(_type_renames().language))::String =
    (p = _TYPE_NAMES[]; p === nothing ? String(sanitize(t)) :
        with_type_names(() -> String(sanitize(t)), _TypeNamePlan(p.split, p.files)))

"The chosen name of the C++ type or class `t`, spelled with its scope or as the metadata keys it; else `nothing`."
_renamed_type(t::AbstractString)::Union{Nothing,String} =
    (r = _type_renames(); r === nothing ? nothing : get(r.spelled, _type_key(t), nothing))

"""
    _chosen_spelling(julia_type; every = false) -> String

A Julia spelling of the metadata's (`Ptr{loop_s}`, `NTuple{4, loop_s}`) with a
renamed type in it under its chosen name, for the places that read such a
spelling as Julia's, without the sanitizer. That is right there only where the
type's name was its Julia name already, so no other is touched; with `every`, for
a docstring, every one is.
"""
function _chosen_spelling(julia_type::AbstractString; every::Bool = false)::String
    r = _type_renames()
    r === nothing && return String(julia_type)
    inner = _innermost_type_spelling(julia_type)
    chosen = get(r.types, _type_key(inner), nothing)
    (chosen === nothing || !(every || _name_before_rename(inner) == inner)) && return String(julia_type)
    return replace(String(julia_type), inner => chosen)
end

"""
    _with_renamed_types(t) -> String

The C++ type `t` with each renamed type in it, at any depth of its template
arguments, under its chosen name: `std::vector<ns::Item>` is `std::vector<Thing>`,
for the names made of a type's arguments (`std_vector_Thing`).
"""
function _with_renamed_types(t::AbstractString)::String
    _type_renames() === nothing && return String(t)
    m = match(r"^(\s*(?:const\s+)?)(.*?)((?:\s*(?:\*|&|\bconst\b))*\s*)$"s, t)
    (lead, core, tail) = (String(c) for c in m.captures)
    chosen = _renamed_type(core)
    chosen === nothing || return lead * chosen * tail
    a = match(r"^([^<>]*[\w>]\s*)<(.*)>$"s, core)
    a === nothing && return String(t)
    args = (_with_renamed_types(strip(x)) for x in Compiler._split_depth0_commas(String(a.captures[2])))
    return lead * a.captures[1] * "<" * join(args, ", ") * ">" * tail
end

"""
    _renamed_member(class, name) -> Union{Nothing,Tuple{String,String}}

The class and name a member of a renamed class is named from: the chosen name,
and the member's own, a constructor and destructor being named after the class
(`Thing_Thing`, `Thing_destroy_Thing`). `nothing` for any other class.
"""
function _renamed_member(class::AbstractString, name::AbstractString)::Union{Nothing,Tuple{String,String}}
    chosen = _renamed_type(class)
    if chosen === nothing
        # A conversion to a type with a scope is read with half of it in its
        # class: `ns::Item::operator other` and `Type`.
        m = match(r"^(.*)::(operator [^<>]*)$"s, class)
        (m === nothing || (chosen = _renamed_type(m.captures[1])) === nothing) && return nothing
        return (chosen * "::" * m.captures[2], String(name))
    end
    bare = _bare_type_name_cpp(class)
    # (One that is a template has its arguments after the name.)
    (name == bare || startswith(name, bare * "<")) && return (chosen, chosen * chopprefix(String(name), bare))
    name == "~" * bare && return (chosen, "~" * chosen)
    return (chosen, String(name))
end

# The scopes a definition is known to be declared in, `""` the global one; `nothing` if unknown.
function _known_scopes(info)
    info isa AbstractDict || return nothing
    s = get(info, "scopes", nothing)
    s isa AbstractVector && !isempty(s) && return String[String(x) for x in s]
    s = get(info, "scope", nothing)
    return s isa AbstractString ? String[String(s)] : nothing
end

"""
    _resolve_type_renames(table, types, enumerators, metadata, language, named) -> _TypeRenames

`[wrap.rename_types]` (`table`, key => Julia name) against the library's
`types` (every name its metadata spells one by). A key is an anchored pattern
(`*` and `?`), tried on the name the metadata keys a type by, that name with
its scope, and the Julia name it would have (`named`, the sanitizer without
this table). Every mistake is collected into one error: a key that matches no
type or several, two names for one type, one name for two, and a name Julia or
another type or enumerator of the library has.
"""
function _resolve_type_renames(table::AbstractDict, types, enumerators, metadata::AbstractDict,
                               language::Symbol, named)::_TypeRenames
    r = _TypeRenames(language)
    isempty(table) && return r
    defs = something(get(metadata, "struct_definitions", nothing), Dict{String,Any}())
    info_of(t) = get(defs, t, get(defs, "__enum__" * t, nothing))
    # One type may be spelled with and without a space: by `_type_key`, the
    # metadata's own key first.
    spellings = Dict{String,Vector{String}}()
    for t in sort!(String[t for t in types if !isempty(t) && !(t in _BUILTIN_JULIA_SPELLINGS && info_of(t) === nothing)])
        push!(get!(() -> String[], spellings, _type_key(t)), t)
    end
    rep = Dict(k => first(sort(ts; by = t -> (info_of(t) === nothing, t))) for (k, ts) in spellings)
    scoped(t) = (ss = _known_scopes(info_of(t)); ss === nothing ? String[] : String[s * "::" * t for s in ss if !isempty(s)])
    # One named like something Julia has may be bound as `c_<name>` without the
    # table (`_screen_records`). Where the metadata spells C's own types by the
    # name too (`struct Bool` and `bool`), the screen has to rename it.
    may_move(t) = _plain_identifier(t) && named(t) == t && _fresh_binding(t) !== nothing
    screened(t) = may_move(t) && (_record_name_refusal(t) !== nothing || t in _BUILTIN_JULIA_SPELLINGS)
    names_of = Dict(k => unique!(String[t; scoped(t); named(t); named.(scoped(t)); may_move(t) ? ["c_" * t] : String[]])
                    for (k, t) in rep)
    claims = Dict{String,Set{String}}()                 # Julia name without the table => types
    foreach(((k, t),) -> push!(get!(() -> Set{String}(), claims, named(t)), k), rep)

    problems = String[]
    chosen_for = Dict{String,Tuple{String,String}}()    # type => (key, chosen)
    for key in sort!(collect(String.(keys(table))))
        value = String(table[key])
        shown = "$(repr(key)) = $(repr(value))"
        re = _glob_to_regex(_type_key(key))
        hits = sort!(String[k for k in keys(rep) if any(n -> occursin(re, _type_key(n)), names_of[k])])
        if isempty(hits)
            push!(problems, "$shown: matched no type" * _typedef_hint(metadata, key))
            continue
        elseif length(hits) > 1
            listed = join(("`$(rep[k])`" for k in first(hits, 6)), ", ") * (length(hits) > 6 ? ", …" : "")
            push!(problems, "$shown: matches $(length(hits)) types, $listed; one key names one type")
            continue
        end
        k = only(hits)
        if haskey(chosen_for, k)
            (chosen_for[k][2] == value) ||
                push!(problems, "$shown: $(repr(chosen_for[k][1])) gives `$(rep[k])` another name, `$(chosen_for[k][2])`")
            continue
        end
        why = if _reserved_word(value) || !_bindable_name(value)
            "Julia lets no module bind it"
        elseif _fresh_binding(value) !== nothing
            "Julia has something of that name already"
        elseif haskey(r.chosen, value)
            "$(repr(r.chosen[value][1])) gives it to `$(r.chosen[value][2])` already"
        elseif any(o -> o != k, get(claims, value, ())) || any(o -> o != k && value in spellings[o], keys(spellings))
            "another type of the library is `$value`"
        elseif any(e -> _sanitize_enumerator(language, e) == value, enumerators)
            "an enumerator of the library is `$value`"
        else
            nothing
        end
        why === nothing || (push!(problems, "$shown: the name cannot be used: $why"); continue)
        chosen_for[k] = (key, value)
        r.chosen[value] = (key, rep[k])
    end
    isempty(problems) || error("""
        [wrap.rename_types]: $(length(problems)) entr$(length(problems) == 1 ? "y" : "ies") cannot be applied:
          $(join(problems, "\n  "))

        A key is the type's C or C++ name (with its namespace or without), or the
        Julia name the wrapper gives it without the entry; `*` and `?` are
        wildcards, every other character is itself, and it matches the whole name.
        Two C++ types the wrapper gives one Julia name are told apart by their C++
        names. The value must be a name nothing else in the module has.""")

    for (k, (_, value)) in chosen_for
        t = rep[k]
        if screened(t)
            r.screened[t] = value
            foreach(s -> r.spelled[_type_key(s)] = value, [value; scoped(t); replace.(scoped(t), Regex("::\\Q$t\\E\$") => "::" * value)])
            _known_scopes(info_of(t)) === nothing && (r.spelled[k] = value)
            continue
        end
        r.types[k] = value
        length(claims[named(t)]) == 1 && (r.derived[named(t)] = value)
        # A bare name whose scope is known is another class's too, as far as a
        # function's `class` goes (`other::Item`).
        ss = _known_scopes(info_of(t))
        foreach(s -> r.spelled[_type_key(s)] = value, scoped(t))
        (ss === nothing || "" in ss || haskey(something(info_of(t), Dict{String,Any}()), "bare_name")) && (r.spelled[k] = value)
    end
    return r
end

# A `typedef` of a type is no key: say what it names.
function _typedef_hint(metadata::AbstractDict, key::AbstractString)::String
    table = get(metadata, "type_typedefs", nothing)
    ts = table isa AbstractDict ? get(table, key, nothing) : nothing
    (ts isa AbstractVector && length(ts) == 1 && ts[1] isa AbstractString && !isempty(ts[1])) || return ""
    return " (it is a typedef of `$(ts[1])`: name that)"
end

"""
    _check_type_renames(text, module_name, renames)

After the generator ran: the module defines a type under every chosen name. A
type the metadata spells and the wrapper has none for (one `surface_types_only`
left out, a class it passes as an untyped pointer) cannot be renamed, and the
entry would otherwise do nothing without a word.
"""
function _check_type_renames(text::AbstractString, module_name::AbstractString, renames::_TypeRenames)
    chosen = renames.chosen
    isempty(chosen) && return nothing
    bound = _toplevel_names(text)
    missing_ = String["$(repr(key)) = $(repr(name)): the wrapper has no type for `$type`"
                      for (name, (key, type)) in sort!(collect(chosen)) if get(bound, name, :function) === :function]
    isempty(missing_) && return nothing
    error("""
    [wrap.rename_types]: $(length(missing_)) entr$(length(missing_) == 1 ? "y names a type" : "ies name types") '$module_name' does not define:
      $(join(missing_, "\n  "))""")
end

# The name screen found the wrapper's own text using a chosen name for something
# else: no other name is picked for the recipe.
function _refuse_chosen_type(name::AbstractString, why::Symbol)
    (key, type) = _type_renames().chosen[name]
    error("""
    [wrap.rename_types]: $(repr(key)) = $(repr(String(name))): the name cannot be used for `$type`:
    $(_screen_why(why, name)). Choose another name.""")
end

# A library function, or a global's accessor, named as a type the recipe named.
function _refuse_function_named_as_type(name::AbstractString, source::AbstractString)
    _is_chosen_type(name) || return nothing
    (key, type) = _type_renames().chosen[name]
    error("""
    [wrap.rename_types]: $(repr(key)) = $(repr(String(name))): the name cannot be used for `$type`:
    the wrapper's function for `$source` is `$name`. Choose another name, or give the
    function one with [wrap.rename].""")
end
