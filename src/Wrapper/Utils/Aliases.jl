# Wrapper/Utils/Aliases.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Names kept working: nested-type aliases, a bare name split by scope, legacy
# enumerator and enum-type aliases.

"The innermost component of a `::`-joined scope, template arguments kept: `ns::Outer<a::b>` → `Outer<a::b>`."
function _innermost_scope_component(scope::AbstractString)::String
    s = String(scope)
    depth = 0
    cut = 0
    i = firstindex(s)
    while i <= lastindex(s)
        c = s[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth = max(0, depth - 1)
        elseif depth == 0 && c == ':' && i < lastindex(s) && s[nextind(s, i)] == ':'
            cut = nextind(s, i)
        end
        i = nextind(s, i)
    end
    return cut == 0 ? s : String(s[nextind(s, cut):end])
end

"""
    _nested_type_aliases(dwarf_structs, emitted_names, sanitize, taken) -> Vector{Pair{String,String}}

`alias => emitted name` for every emitted record declared INSIDE a class, the
alias being the name its functions already carry: DWARF keys a record by its
bare name, so `btCollisionWorld::ClosestRayResultCallback` is the struct
`ClosestRayResultCallback` (and that key in `STRUCT_SIZES`), while its
functions are `btCollisionWorld_ClosestRayResultCallback_…`. The alias is
`sanitize(scope::name)`, which is that prefix. Additive: the bare name stays
what it was, since consumers use it.

A record qualifies when its definition has exactly one known scope, no
`conflict`, and the scope's innermost component is itself a record of this
metadata (a namespace is not: `ns::T` stays `T` alone). An alias already
bound in the module (`taken`: a function `Outer_Inner`, another type, a
constant) or produced twice is not emitted. Sorted by alias.
"""
function _nested_type_aliases(dwarf_structs, emitted_names, sanitize, taken)::Vector{Pair{String,String}}
    out = Dict{String,String}()
    dropped = Set{String}()
    for key in sort(collect(String, keys(dwarf_structs)))
        startswith(key, "__enum__") && continue
        info = dwarf_structs[key]
        info isa AbstractDict || continue
        get(info, "conflict", false) == true && continue
        scopes = get(info, "scopes", nothing)
        scope = scopes isa AbstractVector ? (length(scopes) == 1 ? scopes[1] : nothing) : get(info, "scope", nothing)
        (scope isa AbstractString && !isempty(scope)) || continue
        # The enclosing record by its whole scope first: one the build split by
        # scope is keyed so (`llama_model::impl` for `layer_dev`).
        outer = get(dwarf_structs, scope, get(dwarf_structs, _innermost_scope_component(scope), nothing))
        (outer isa AbstractDict && get(outer, "kind", "struct") in ("struct", "class", "union")) || continue
        name = String(sanitize(key))
        (name in emitted_names && !_is_chosen_type(name)) || continue
        alias = String(sanitize(scope * "::" * key))
        (alias == name || alias in emitted_names || alias in taken || alias in dropped) && continue
        if haskey(out, alias)
            delete!(out, alias)
            push!(dropped, alias)
            continue
        end
        out[alias] = name
    end
    return [a => out[a] for a in sort!(collect(keys(out)))]
end

"The alias section's text, or `\"\"` with nothing to alias."
function _nested_type_alias_chunk(aliases::AbstractVector{<:Pair})::String
    isempty(aliases) && return ""
    return """
    # ── Class-nested types under their qualified names ───────────────────────
    # A type declared inside a class is emitted under its own name; its
    # functions carry the class (`Outer_Inner_method`). Each alias below is
    # that same type under the name its functions use. `STRUCT_SIZES` and
    # `STRUCT_OFFSETS` are keyed by both.
    $(join(("const $(a) = $(n)" for (a, n) in aliases), "\n"))

    """
end

"""
    _shared_name_aliases(dwarf_structs, emitted_names, sanitize, taken) -> Vector{Pair{String,String}}

`old name => emitted name` for each type whose bare name it shared with a type
of another scope (`Compiler._scope_shared_names!`). Such types are emitted
under their scoped names (`sn_Directory_Context`, `sn_Pad_Context`); up to
4.6.x all of them were one type under the bare name (`Context`), with the
layout of the definition the build kept. That definition's entry carries
`legacy_name`, and the bare name stays bound to it here, so code that named
the type keeps the type it named (`docs/src/support.md`, "The names in your
wrapper"). Records and enums alike (an enum's key is `__enum__<name>`).

Only for a target the module emits (`emitted_names`), and an alias name a
module can bind that nothing else here binds (`_free_alias_name`). Sorted by
alias; an alias two entries would claim is bound to neither.
"""
function _shared_name_aliases(dwarf_structs, emitted_names, sanitize, taken)::Vector{Pair{String,String}}
    out = Dict{String,String}()
    dropped = Set{String}()
    for key in sort(collect(String, keys(dwarf_structs)))
        info = dwarf_structs[key]
        info isa AbstractDict || continue
        bare = get(info, "legacy_name", nothing)
        bare isa AbstractString || continue
        # `legacy_name` marks the old pick; it is set where the bare name stays
        # an entry of its own too (a global definition), and that name is that
        # entry's, never an alias.
        haskey(dwarf_structs, (startswith(key, "__enum__") ? "__enum__" : "") * bare) && continue
        target = String(sanitize(replace(key, r"^__enum__" => "")))
        (target in emitted_names && !_is_chosen_type(target)) || continue
        alias = String(sanitize(String(bare)))
        alias == target && continue
        (_free_alias_name(alias, taken) && !(alias in emitted_names) && !(alias in dropped)) || continue
        if haskey(out, alias)
            delete!(out, alias)
            push!(dropped, alias)
            continue
        end
        out[alias] = target
    end
    return [a => out[a] for a in sort!(collect(keys(out)))]
end

"""
    _legacy_derived_aliases(dwarf_structs, sanitize, upcasts, bound) -> Vector{Pair{String,String}}

`old name => name as bound` for what the generator names after a type, where
the type is split by scope and so has a scoped Julia name now: the `Managed`
type of the old pick (`ManagedWalker` is `Managedsn_Pad_Walker`), and each
upcast helper whose class or base was spelled by the bare name
(`ConeConstraint_as_Constraint` is `ConeConstraint_as_JPH_Constraint`; Jolt).
An upcast's base was always spelled bare by the old rule, whichever definition
it kept, and its offset is the inheritance edge's own, so the old helper did
what the new one does. `upcasts` is `(name, class key, base spelling)` per
helper emitted. Only names that are free (`bound`); a name two would claim is
bound to neither.
"""
function _legacy_derived_aliases(dwarf_structs, sanitize, upcasts, bound)::Vector{Pair{String,String}}
    jl(k) = replace(String(sanitize(String(k))), r"[^a-zA-Z0-9_]" => "_")
    # The old name of a key: itself unless split; a split one's bare name if
    # it was the old pick and the bare name is not an entry of its own.
    function old_key(k; as_base::Bool = false)
        info = get(dwarf_structs, k, nothing)
        info isa AbstractDict || return String(k)
        b = get(info, "bare_name", nothing)
        b isa AbstractString || return String(k)
        as_base && return String(b)
        (haskey(info, "legacy_name") && !haskey(dwarf_structs, b)) ? String(b) : nothing
    end
    out = Dict{String,String}()
    dropped = Set{String}()
    taken = Set{String}(String.(bound))
    function claim!(old, new)
        (old == new || old in dropped || !_free_alias_name(old, taken)) && return
        if haskey(out, old)
            out[old] == new && return
            delete!(out, old)
            push!(dropped, old)
            return
        end
        out[old] = new
    end
    for k in sort!(collect(String, keys(dwarf_structs)))
        startswith(k, "__enum__") && continue
        o = old_key(k)
        (o === nothing || o == k || _is_chosen_type(jl(k))) && continue
        new = "Managed" * jl(k)
        new in taken && claim!("Managed" * jl(o), new)
    end
    for (fn, d, b) in upcasts
        od = old_key(d)
        (od === nothing || _is_chosen_type(jl(d)) || _is_chosen_type(jl(b))) && continue
        claim!(jl(od) * "_as_" * jl(old_key(b; as_base = true)), String(fn))
    end
    return [a => out[a] for a in sort!(collect(keys(out)))]
end

"""
    _split_new_enum_names(dwarf_structs, sanitize) -> Set{String}

The Julia names of the enums this wrapper emits only because the build split a
bare name by scope (`Compiler._scope_shared_names!`): the old rule kept ONE
definition per name (`legacy_name` marks it) and emitted nothing else. Fresh
are a split entry without `legacy_name`, and an entry that kept the bare name
(a global one) where another entry is the one the old rule kept. The enum
section gives these way: an enumerator they share with one enum that is not
fresh stays that enum's, bare (`_render_enum_chunks`'s `fresh`), so a split
takes no bare name away from an enum that had it (ROOT's `kCanDelete`, of
`ROOT::EObjBits`, beside the newly emitted `TObject::EStatusBits`).
"""
function _split_new_enum_names(dwarf_structs, sanitize)::Set{String}
    out = Set{String}()
    kept_elsewhere = Set{String}()     # bare names whose old pick is another entry
    for (k, v) in dwarf_structs
        (startswith(String(k), "__enum__") && v isa AbstractDict) || continue
        l = _legacy_name_here(v)
        l isa AbstractString && l != replace(String(k), r"^__enum__" => "") && push!(kept_elsewhere, String(l))
    end
    for (k, v) in dwarf_structs
        key = String(k)
        (startswith(key, "__enum__") && v isa AbstractDict) || continue
        name = key[length("__enum__")+1:end]
        fresh = haskey(v, "bare_name") ? _legacy_name_here(v) === nothing : name in kept_elsewhere
        fresh && push!(out, String(sanitize(name)))
    end
    return out
end

# The name the old rule gave the type `info` is this library's entry for: its
# `legacy_name`, or, for an entry imported from an earlier library, what this
# library's own entry said (`_apply_type_imports!`).
function _legacy_name_here(info)
    info isa AbstractDict || return nothing
    l = get(info, "legacy_name", nothing)
    l isa AbstractString && return l
    imp = get(info, "imported", nothing)
    return imp isa AbstractDict ? get(imp, "legacy_name", nothing) : nothing
end

"""
    _legacy_enumerator_aliases(enums, bound) -> Vector{Pair{String,String}}

`old name => name as bound` for each member of an enum the old rule kept for a
split name that the collision rule binds under a prefix. The old wrapper
prefixed it with the enum's old name (`ELogLevel_kUnset`, of `ROOT::ELogLevel`,
whose bare name is now the global enum's), and the enum has another name now
(`ROOT_ELogLevel_kUnset`). `enums` is `(Julia name, old name, bases, finals)`
per enum, own or imported; an alias is made where the old prefixed name is one
a module can bind and nothing here binds (`bound`).
"""
function _legacy_enumerator_aliases(enums, bound)::Vector{Pair{String,String}}
    out = Pair{String,String}[]
    taken = Set{String}(String.(bound))
    for (name, old, bases, finals) in enums
        (old == name || isempty(old) || _is_chosen_type(name)) && continue
        for (base, final) in zip(bases, finals)
            final == base && continue
            prev = "$(old)_$(base)"
            (prev == final || !_free_alias_name(prev, taken)) && continue
            push!(taken, prev)
            push!(out, prev => final)
        end
    end
    return out
end

"The section of `_shared_name_aliases`, or `\"\"` with nothing to alias."
function _shared_name_alias_chunk(aliases::AbstractVector{<:Pair})::String
    isempty(aliases) && return ""
    return """
    # ── Names that types and their values had before a split by scope ────────
    # Up to 4.6.x the types that shared one name in different scopes were one
    # type under that name. Each is now its own, under its scoped name; each
    # name below is the old one, bound to what it named then.
    $(join(("const $(a) = $(n)" for (a, n) in aliases), "\n"))

    """
end

# A name an alias may take: a plain identifier, not all underscores, that
# Julia parses and lets a module bind (`_reserved_word`, `_bindable_name`),
# that a module which has bound nothing does not know (`_fresh_binding`), and
# that is not in `taken`.
function _free_alias_name(raw::AbstractString, taken)::Bool
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", raw) || return false
    all(==('_'), raw) && return false
    (_reserved_word(raw) || !_bindable_name(raw)) && return false
    _fresh_binding(raw) === nothing || return false
    return !(raw in taken)
end

"""
    _legacy_enum_type_aliases(raw_to_declared, taken) -> Vector{Pair{String,String}}

`old name => declared name` for each C enum the wrapper declares under another
name than the library's own spelling. Up to 4.6.0 GeneratorC declared an enum
under the library's spelling (`SUNErrCode_`, `__socket_type`) while every
signature and field spelled the sanitizer's (`SUNErrCode`, `_socket_type`);
since 4.6.1 the declaration follows the sanitizer. A wrapper name that changes
keeps its old name working (`docs/src/support.md`, "The names in your
wrapper"), so the old spelling stays bound to the same type, as a `const`.

Only where the old name was one a module could bind, and this one binds it
nowhere else: a plain identifier that is not all underscores, that Julia
parses and lets a module bind (`_reserved_word`, `_bindable_name`), that a
module which has bound nothing does not know (`_fresh_binding`: an alias named
`Ref` would take Base's name from every body of the wrapper), and that is not
in `taken` (every other top-level name of the wrapper, enum types and
enumerators included). An enum the name screen moved reaches the generator
under its new key, so it has no old spelling here and gets no alias: such a
name never loaded. `raw_to_declared` is one pair per enum the module
declares; sorted by alias, and an old name two declared names would claim is
bound to neither.
"""
function _legacy_enum_type_aliases(raw_to_declared, taken)::Vector{Pair{String,String}}
    out = Dict{String,String}()
    dropped = Set{String}()
    for (r, d) in raw_to_declared
        raw = String(r)
        declared = String(d)
        (raw == declared || _is_chosen_type(declared)) && continue
        occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", raw) || continue
        all(==('_'), raw) && continue
        (_reserved_word(raw) || !_bindable_name(raw)) && continue
        _fresh_binding(raw) === nothing || continue
        (raw in taken || raw in dropped) && continue
        if haskey(out, raw)
            out[raw] == declared && continue
            delete!(out, raw)
            push!(dropped, raw)
            continue
        end
        out[raw] = declared
    end
    return [a => out[a] for a in sort!(collect(keys(out)))]
end

"The legacy enum alias section's text, or `\"\"` with nothing to alias."
function _legacy_enum_alias_chunk(aliases::AbstractVector{<:Pair})::String
    isempty(aliases) && return ""
    return """
    # ── Enum types under the names RepliBuild 4.6.0 and earlier gave them ────
    # An enum is declared under the name its functions and fields spell it
    # with. Up to 4.6.0 it was declared under the library's own spelling;
    # each alias below is that spelling, bound to the same type.
    $(join(("const $(a) = $(n)" for (a, n) in aliases), "\n"))

    """
end

# What a typedef of a number or a pointer may be bound to. Not here: `void` and
# an array (no value of either crosses a call), and a type Julia has none for.
const _TYPEDEF_NUMBERS = setdiff(_JULIA_BUILTIN_TYPES, ("Cvoid", "Nothing", "Any", "Cstring"))

"""
    _typedef_value_type(target, param_type, emitted) -> Union{String,Nothing}

The Julia type of a typedef's target that is no record or enum (an entry
`Dict("c_type", "julia_type")` of `type_typedefs`): the type the generator
declares a parameter of it with (`param_type(julia_type, c_type)`), a number or
a `Ptr`, so `uv_file` is `Cint` as in every `ccall` that passes one. A pointer
to a type this module does not emit is `Ptr{Cvoid}`. `nothing` for any other
type, and for a pointer to a function: `Ptr{Cvoid}` under the callback's name
would say neither what it is called with nor how to make one.
"""
function _typedef_value_type(target::AbstractDict, param_type, emitted)
    c = String(get(target, "c_type", ""))
    # `complex long double` is mapped to a type of another size.
    (startswith(replace(c, r"^const\s+" => ""), "function_ptr(") || endswith(c, "long double")) && return nothing
    t = String(param_type(String(get(target, "julia_type", "Any")), c))
    t in _TYPEDEF_NUMBERS && return t
    return startswith(t, "Ptr{") ? _resolve_forward_ptr(t, emitted) : nothing
end

"""
    _typedef_aliases(metadata, emitted, taken, known, sanitize, param_type = (jt, ct) -> jt) -> (aliases, refused)

`typedef name => type as bound` for the names a library gives types. DWARF
names a record or enum by its tag, and so does the wrapper (`uv_loop_s`); the
header, its documentation and every C program say `uv_loop_t`. A number or a
pointer has no other name at all: `uv_thread_t` is `Culong`
(`_typedef_value_type`, with the generator's own `param_type`). The build's
`type_typedefs` says which names those are (`Compiler._type_typedefs`); older
metadata has none, or those of records and enums alone, since `typedef_table`
keeps one target of several, and binds nothing here.

Additive: the alias gives way to everything. `emitted` are the types this
module binds, `taken` every top-level name of its final text, enumerators and
older names kept working included, `known` the aliases already among them. A
name that is free (`_free_alias_name`) and names exactly one type, emitted or a
number or pointer, is bound. One that names several, or a type of which the
build kept one definition of several (`conflict`), is bound to none; those, and
a name something else has, are `refused`, each with its reason
(`_report_typedef_aliases`). Two spellings of one Julia type (`long` and `long
long` on this host) are one type. A name of a type this module does not have is
neither, and so is one Julia has for the same type (`Float64`). Both are sorted.
"""
function _typedef_aliases(metadata, emitted, taken, known, sanitize, param_type = (jt, ct) -> jt)
    aliases = Pair{String,String}[]
    refused = Pair{String,String}[]
    table = get(metadata, "type_typedefs", nothing)
    table isa AbstractDict || return (aliases, refused)
    defs = something(get(metadata, "struct_definitions", nothing), Dict{String,Any}())
    emitted = Set{String}(emitted)
    conflicted(t) = t isa AbstractString &&
        any(k -> (d = get(defs, k, nothing); d isa AbstractDict && get(d, "conflict", false) == true), (t, "__enum__" * t))
    spelled(t) = t isa AbstractDict ? "`$(get(t, "c_type", ""))`" :
                 isempty(t) ? "one that is no struct, union or enum" : "`$t`"
    for name in sort!(collect(String, keys(table)))
        _plain_identifier(name) || continue
        targets = table[name]
        # Per target the Julia type, and whether this module can bind it.
        bound = Tuple{String,Bool}[]
        for t in targets
            if t isa AbstractDict
                j = _typedef_value_type(t, param_type, emitted)
                push!(bound, (something(j, ""), j !== nothing))
            elseif !isempty(t)
                j = String(sanitize(t))
                push!(bound, (j, j in emitted))
            end
        end
        any(last, bound) || continue
        target = first(bound[findfirst(last, bound)])
        # The metadata's own type of a pointer, so that pointers to two types
        # this module has neither of are still two.
        one_type = all(t -> t isa AbstractDict, targets) && all(last, bound) &&
            allequal(_concrete_ctype(b) for (b, _) in bound) &&
            allequal(startswith(b, "Ptr{") ? String(get(t, "julia_type", "")) : "" for (t, (b, _)) in zip(targets, bound))
        if length(targets) > 1 && !one_type
            any(b -> b == (name, true), bound) ||
                push!(refused, name => "it names different types in different places: " * join(map(spelled, targets), ", "))
        elseif name == target || (name => target) in known || _is_julias_name_of(name, target) ||
               (_is_chosen_type(target) && any(t -> t isa AbstractString && _name_before_rename(t, sanitize) == name, targets))
            continue
        elseif conflicted(first(targets))
            push!(refused, name => "the library has several different types named `$(first(targets))`")
        elseif !_free_alias_name(name, taken)
            push!(refused, name => (name in taken ? "the module has something else of that name" :
                                                    "the name is Julia's own") * "; the type is `$target`")
        else
            push!(aliases, name => target)
        end
    end
    return (aliases, refused)
end

# Whether `name` is, in any module, the number type `target` spells: a library's
# `typedef double Float64;` already answers to it.
function _is_julias_name_of(name::AbstractString, target::AbstractString)::Bool
    target in _TYPEDEF_NUMBERS || return false
    b = _fresh_binding(name)
    return b !== nothing && something(b) === getglobal(Base, Symbol(target))
end

"""
    _typedef_alias_chunk(aliases, introspection) -> String

The section of `_typedef_aliases`, or `""` with nothing to alias. It stands
after the layout tables (`introspection`'s text says which there are), which
answer to each alias of a record or enum as they do to the type's own name.
"""
function _typedef_alias_chunk(aliases::AbstractVector{<:Pair}, introspection::AbstractString)::String
    isempty(aliases) && return ""
    is_value((_, t)) = t in _TYPEDEF_NUMBERS || startswith(t, "Ptr{")
    values_ = filter(is_value, aliases)
    aliases = filter(!is_value, aliases)
    numbers = isempty(values_) ? "" : """
    # ── Numbers and pointers under the names the library's typedefs give them ─
    # The type a parameter declared with the name has in the calls below.
    $(join(("const $(a) = $(n)" for (a, n) in values_), "\n"))

    """
    isempty(aliases) && return numbers
    tables = [t for t in ("STRUCT_SIZES", "STRUCT_OFFSETS", "STRUCT_MEMBER_C_NAMES")
              if occursin("\nconst $t = ", introspection)]
    keyed = isempty(tables) ? "" : """
    for (alias, name) in (
    $(join(("    (:$(a), :$(n))," for (a, n) in aliases), "\n"))
    )
    $(join(("    Base.haskey($t, name) && ($t[alias] = $t[name])" for t in tables), "\n"))
    end
    """
    return numbers * """
    # ── Types under the names the library's typedefs give them ───────────────
    # A type is defined under its tag (`struct tag`); each name below is the
    # library's `typedef` of one, bound to the same type.
    $(join(("const $(a) = $(n)" for (a, n) in aliases), "\n"))
    $(keyed)
    """
end

"Say which typedef names of types it does not bind, and why (`_typedef_aliases`)."
function _report_typedef_aliases(refused::AbstractVector{<:Pair})
    isempty(refused) && return nothing
    @info "wrap: $(length(refused)) typedef name(s) of a type are not bound: " *
          join(("`$n` ($why)" for (n, why) in first(refused, 12)), "; ") *
          (length(refused) > 12 ? "; … (+$(length(refused) - 12) more)" : "")
    return nothing
end
