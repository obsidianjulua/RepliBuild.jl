# Wrapper/Utils/TypeNames.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Types and enumerators whose names differ only in underscores: which of them
# keep their own (`_type_name_plan`), read by both type sanitizers.

"""
    _TypeNamePlan

The names of one library that the type sanitizers would make one Julia name
and that their own underscores tell apart. `split` holds those shared Julia
names, per kind (`:type`, records, unions and enums; `:enumerator`), each with
the Julia names its members have instead, sorted. A name whose sanitized
spelling is not in it is named as if there were no plan. `files` is what the
files of unnamed types are called where two have one name (`_place_files`).
`renames` is the recipe's own names for types (`_TypeRenames`), which win.
"""
struct _TypeNamePlan
    split::Dict{Symbol,Dict{String,Vector{String}}}
    files::Dict{String,String}
    renames::_TypeRenames
end
_TypeNamePlan(split, files = Dict{String,String}()) = _TypeNamePlan(split, files, _TypeRenames())

# No name keeps its own underscores: how the sanitizers read without a plan.
const _NO_TYPE_NAMES = _TypeNamePlan(Dict(:type => Dict{String,Vector{String}}(),
                                          :enumerator => Dict{String,Vector{String}}()))

# The plan of the wrap in progress (`with_type_names`).
const _TYPE_NAMES = Ref{Union{Nothing,_TypeNamePlan}}(nothing)

# `name` with its own underscores kept and only `punctuation`'s collapsed, as
# `_kept_spelling` keeps a function's. Nothing but underscores cannot be read in
# Julia, so it goes behind the `c_` that `_` alone gets: `c__`, `c___`.
_own_underscores(punctuation, name::AbstractString)::String =
    (!isempty(name) && all(==('_'), name)) ? "c_" * String(name) :
                                             _joined_own_underscores(punctuation, name)

# `name` with no build directory in it, for any name made of a C++ spelling:
# what `_without_directories` answers under the plan of the wrap in progress.
_without_build_directory(name::AbstractString,
                         plan::Union{Nothing,_TypeNamePlan} = _TYPE_NAMES[])::String =
    plan === nothing ? _without_directories(name) : _without_directories(name, plan.files)

_planned_name(plan::Union{Nothing,_TypeNamePlan}, kind::Symbol, name::AbstractString, curated)::String =
    (plan === nothing || kind !== :type || isempty(plan.renames.chosen)) ? _own_planned_name(plan, kind, name, curated) :
        _chosen_type_name(plan.renames, name, () -> _own_planned_name(plan, kind, name, curated))

# The name without `[wrap.rename_types]`.
function _own_planned_name(plan::Union{Nothing,_TypeNamePlan}, kind::Symbol, name::AbstractString,
                           curated)::String
    # No Julia name holds the directory the library was built in.
    name = _without_build_directory(name, plan)
    cur = curated(name)
    plan === nothing && return cur
    groups = plan.split[kind]
    isempty(groups) && return cur
    kept = get(groups, cur, nothing)
    kept === nothing || return curated(name; own = true)
    # A name this gave comes back through the sanitizers as it is; `c___` is
    # the one that does not sanitize to its group's name.
    return startswith(name, "c__") && any(ns -> name in ns, values(groups)) ? String(name) : cur
end

_curated_type_name(language::Symbol) = language === :c ? _curated_c_type_name : _curated_cpp_type_name

"""
    _sanitize_enumerator(language, raw) -> String

An enumerator's Julia name before the collision rule and the keyword escape
(`_render_enum_chunks`): the type sanitizer's reading, apart from the types,
since a plan (`_type_name_plan`) splits the two kinds of name separately.
"""
_sanitize_enumerator(language::Symbol, raw)::String =
    _planned_name(_TYPE_NAMES[], :enumerator, string(raw), _curated_type_name(language))

# The library's type name inside a Julia spelling: `op__q` of `Ptr{Ptr{op__q}}`.
function _innermost_type_spelling(t)::String
    t isa AbstractString || return ""
    s = String(strip(t))
    while true
        inner = peel_container_arg(s)
        inner === nothing && return s
        s = String(strip(inner))
    end
end

"""
    _type_name_plan(metadata, language; renames = Dict()) -> _TypeNamePlan

Which types and enumerators keep the underscores of their own spelling. The
sanitizers collapse a run of underscores and strip trailing ones, so `pt_s` and
`pt__s` (C's habit for the internal twin of a public name) were one Julia name:
the generators kept the larger definition for both, and a `struct pt_s` was
read with `pt__s`'s fields, with no error. Two enumerators of one enum became
the first of them, and of two enums neither had the name (libuv's public
`UV_FS_EVENT` beside its internal `UV__FS_EVENT`).

The rule is `_function_name_plan`'s. Names are grouped by sanitized spelling;
where keeping their underscores tells a group apart, the one whose spelling IS
the shared name has it (`pt_s`) and every other is its own spelling (`pt__s`).
With `a__b` and `a_b_` and no `a_b`, nothing is `a_b`. A group the underscores
do not tell apart (one C++ template spelled with two nesting depths) is named
as before, and a name with no such sibling is what it always was.

Types are the metadata's records and enums, the header walk's enums, and every
name a signature, a member or a global spells: a type that is only declared
(`struct op__q;`) is a type too, and `Ptr{op_q}` was read as the other one's.
The build resolves a typedef to the tag it names, so `typedef struct node_ {…}
node;` is one name here. Enumerators are grouped apart from types.
`renames` is `[wrap.rename_types]`, resolved against the same types.
"""
function _type_name_plan(metadata::AbstractDict, language::Symbol;
                         renames::AbstractDict = Dict{String,String}())::_TypeNamePlan
    types = Set{String}()
    enumerators = Set{String}()
    type!(n) = (isempty(n) || push!(types, n); nothing)
    function spelled!(x)
        x isa AbstractDict || return
        n = _innermost_type_spelling(get(x, "julia_type", nothing))
        n in _FOREIGN_BUILTIN_TYPES || type!(n)
    end
    each(x) = x isa AbstractVector ? x : ()
    for (key, info) in something(get(metadata, "struct_definitions", nothing), Dict{String,Any}())
        type!(replace(String(key), r"^__enum__" => ""))
        info isa AbstractDict || continue
        startswith(String(key), "__enum__") || foreach(spelled!, each(get(info, "members", nothing)))
        for e in each(get(info, "enumerators", nothing))
            e isa AbstractDict && push!(enumerators, string(get(e, "name", "")))
        end
        for c in each(get(info, "anon_enum_constants", nothing))
            c isa AbstractVector && !isempty(c) && push!(enumerators, string(first(c)))
        end
    end
    for (name, members) in something(get(metadata, "header_enums", nothing), Dict{String,Any}())
        type!(String(name))
        for m in members
            push!(enumerators, string(first(m)))
        end
    end
    for c in something(get(metadata, "header_anon_enum_constants", nothing), ())
        push!(enumerators, string(first(c)))
    end
    for f in each(get(metadata, "functions", nothing))
        f isa AbstractDict || continue
        foreach(spelled!, each(get(f, "parameters", nothing)))
        spelled!(get(f, "return_type", nothing))
    end
    foreach(spelled!, values(something(get(metadata, "globals", nothing), Dict{String,Any}())))

    curated = _curated_type_name(language)
    # A global's accessor is named by its scope, which is no key above.
    scopes = (string(get(g, k, "")) for g in values(something(get(metadata, "globals", nothing), Dict{String,Any}()))
              if g isa AbstractDict for k in ("scope", "name"))
    files = _place_files(union(types, scopes))
    split_names(names) = begin
        groups = Dict{String,Set{String}}()
        for n in names
            isempty(n) && continue
            n = _without_directories(n, files)
            push!(get!(() -> Set{String}(), groups, curated(n)), curated(n; own = true))
        end
        Dict{String,Vector{String}}(cur => sort!(collect(kept)) for (cur, kept) in groups if length(kept) > 1)
    end
    plan = _TypeNamePlan(Dict(:type => split_names(types), :enumerator => split_names(enumerators)), files)
    isempty(renames) && return plan
    resolved = with_type_names(plan) do
        _resolve_type_renames(renames, types, enumerators, metadata, language,
                              t -> String(_type_julia_spelling(t, _type_sanitizer(language))))
    end
    return _TypeNamePlan(plan.split, plan.files, resolved)
end

"""
    with_type_names(f, plan)
    with_type_names(f, metadata, language)

Run `f` with the plan every type and enumerator name it derives reads. The wrap
runs the name screen, the generations and the type manifest under the plan of
the library's own metadata; a generator called on its own (the second form)
makes one of what it is given, and under a wrap keeps the wrap's.
"""
function with_type_names(f, plan::_TypeNamePlan)
    prev = _TYPE_NAMES[]
    _TYPE_NAMES[] = plan
    try
        return f()
    finally
        _TYPE_NAMES[] = prev
    end
end

with_type_names(f, metadata::AbstractDict, language::Symbol) =
    _TYPE_NAMES[] === nothing ? with_type_names(f, _type_name_plan(metadata, language)) : f()

"""
    _underscore_type_aliases(metadata, emitted, taken, language) -> Vector{Pair{String,String}}

`old name => name as bound` for the types of a set that shared one Julia name
(`_type_name_plan`) with an enum among them. Two records of one name were one
struct, but a record or an enum beside another enum was one name bound twice,
which the name screen saw: it moved every one of them (`_screen_records`), in
sorted order, to `c_<name>`, `c_c_<name>`, … Those wrappers called right, so
the names stay bound. `emitted` are the types this module defines, `taken` what
else it binds. Sorted by alias.
"""
function _underscore_type_aliases(metadata, emitted, taken, language::Symbol)::Vector{Pair{String,String}}
    out = Pair{String,String}[]
    plan = _TYPE_NAMES[]
    (plan === nothing || isempty(plan.split[:type])) && return out
    curated = _curated_type_name(language)
    raws = Dict{String,Bool}()                       # name => whether it is an enum's
    for k in keys(something(get(metadata, "struct_definitions", nothing), Dict{String,Any}()))
        n = replace(String(k), r"^__enum__" => "")
        raws[n] = get(raws, n, false) || n != k
    end
    for k in keys(something(get(metadata, "header_enums", nothing), Dict{String,Any}()))
        raws[String(k)] = true
    end
    names = sort!([n for n in keys(raws) if _plain_identifier(n)])
    used = union(Set{String}(names), Set{String}(curated.(names)))
    bound = union(Set{String}(String.(taken)), Set{String}(String.(emitted)))
    for cur in sort!(collect(keys(plan.split[:type])))
        mine = filter(n -> curated(n) == cur, names)
        (length(mine) > 1 && any(n -> raws[n], mine)) || continue
        for n in mine
            old = curated("c_" * cur)
            while old in used
                old = curated("c_" * old)
            end
            push!(used, old)
            name = curated(n; own = true)
            (name in emitted && _free_alias_name(old, bound)) || continue
            push!(bound, old)
            push!(out, old => name)
        end
    end
    return sort!(out)
end

"The section of `_underscore_type_aliases`, or `\"\"` with nothing to alias."
function _underscore_type_alias_chunk(aliases::AbstractVector{<:Pair})::String
    isempty(aliases) && return ""
    return """
    # ── Types under the names they had while they shared one ─────────────────
    # A type and an enum that differ only in underscores were one name, and
    # both were moved off it. Each has its own spelling now; the names below
    # are the earlier ones, bound to the same types.
    $(join(("const $(a) = $(n)" for (a, n) in aliases), "\n"))

    """
end

"""
    _underscore_enumerator_aliases(chunks, finals, taken, language) -> Vector{Pair{String,String}}

`old name => name as bound` for each enumerator that had a prefixed name only
because dropped underscores made it collide: `uv_handle_type_UV_FS_EVENT`, of
the `UV_FS_EVENT` that is bound bare now, and `uv_io_cb_t_UV_FS_EVENT`, of
`UV__FS_EVENT`. Consumers call those, so they stay bound. Where one enum has
two members of one old name, it is the member the library spells so, or none.
Only names that are free (`taken`, the enum types, the enumerators as bound).
Sorted by alias.
"""
function _underscore_enumerator_aliases(chunks, finals::AbstractDict, taken, language::Symbol)
    out = Pair{String,String}[]
    plan = _TYPE_NAMES[]
    (plan === nothing || isempty(plan.split[:enumerator])) && return out
    curated = _curated_type_name(language)
    enum_types = _pending_enum_type_names(chunks)
    bound = union(Set{String}(String.(taken)), enum_types, Set{String}(Iterators.flatten(values(finals))))
    owners = Dict{String,Set{String}}()
    for c in chunks, (base, _) in (c isa _PendingEnum ? c.members : ())
        push!(get!(() -> Set{String}(), owners, curated(base)), c.name)
    end
    for c in chunks
        (c isa _PendingEnum && !_is_chosen_type(c.name)) || continue
        names = get(finals, c.name, String[])
        length(names) == length(c.members) || continue
        for old in sort!(unique!(String[curated(first(m)) for m in c.members]))
            haskey(plan.split[:enumerator], old) || continue
            (length(owners[old]) > 1 || old in taken || old in enum_types) || continue
            mine = findall(m -> curated(first(m)) == old, c.members)
            i = length(mine) == 1 ? mine[1] : findfirst(m -> first(m) == old, c.members)
            i === nothing && continue
            prefixed = "$(c.name)_$(old)"
            _free_alias_name(prefixed, bound) || continue
            push!(bound, prefixed)
            push!(out, prefixed => names[i])
        end
    end
    return sort!(out)
end

"The section of `_underscore_enumerator_aliases`, or `\"\"` with nothing to alias."
function _underscore_enumerator_alias_chunk(aliases::AbstractVector{<:Pair})::String
    isempty(aliases) && return ""
    return """
    # ── Enumerators under the names they had while two shared one ────────────
    # Enumerators that differ only in underscores were one name, so each was
    # bound behind its enum's. Each has its own spelling now; the names below
    # are the earlier ones, bound to the same values.
    $(join(("const $(a) = $(_escape_keyword(n))" for (a, n) in aliases), "\n"))

    """
end

"""
    _report_type_names(plan)

Say which types and enumerators kept their own underscores, and which shared
name is bound to nothing because no name of the library is spelled so.
"""
function _report_type_names(plan::Union{Nothing,_TypeNamePlan} = _TYPE_NAMES[])
    plan === nothing && return nothing
    for (kind, what) in ((:type, "type"), (:enumerator, "enumerator"))
        groups = plan.split[kind]
        isempty(groups) && continue
        lines = String[]
        for cur in sort!(collect(keys(groups)))
            kept = groups[cur]
            push!(lines, join(("`$n`" for n in kept), ", ") *
                         (cur in kept ? "" : " (nothing is `$cur`: no name of the library is spelled so)"))
        end
        @info "wrap: $(length(lines)) set(s) of $what names differ only in underscores; each keeps its own " *
              "spelling: " * join(lines, "; ")
    end
    return nothing
end
