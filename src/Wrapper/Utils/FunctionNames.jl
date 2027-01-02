# Wrapper/Utils/FunctionNames.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# A function's Julia name: `_julia_function_name`, operators, `[wrap.rename]`,
# and the plan that keeps two C++ names from sharing one.

# Words the parser refuses in a function-name position (`function end(x)` is a
# syntax error). Measured on 1.13 by parsing `function <w>(x) 1 end` per word.
# Deliberately NOT `_JULIA_KEYWORDS`: that set also holds contextual words
# (`type`, `in`, `where`, `abstract`, `and`, …) that ARE legal function names,
# so escaping them would rename functions that wrap correctly today. And not
# `Base.isidentifier`, which answers `true` for "end" on 1.13.
const _JULIA_RESERVED_WORDS = Set([
    "baremodule", "begin", "break", "catch", "const", "continue", "do",
    "else", "elseif", "end", "export", "false", "finally", "for",
    "function", "global", "if", "import", "let", "local", "macro",
    "module", "quote", "return", "struct", "true", "try", "using", "while",
])

"""
    _julia_function_name(raw, mangled = "") -> String

The Julia function name for a C/C++ function spelled `raw` (`Class_method` for
a C++ method). This is the ONE derivation. Both generators, both of their
varargs paths, and GeneratorCpp's proxy/deleter references call it. Before, it
was four inline copies and a fifth local helper, each with a slightly different
list. A reference spelled differently from its definition is an
`UndefVarError` on first call.

The curated replacements are the old list, verbatim and in the same order, so
a name that was already a valid identifier comes out byte-identical. Hub
consumers call these names. What is new is that the function is total:

- **Catch-all.** After the curated pass, any character the parser does not
  accept inside an identifier becomes `_`. The test is `Base.is_id_char`, the
  parser's own predicate. That is why `!` and Unicode letters survive, as they
  did before. The curated list is only a list, and the demangler emits
  spellings nobody put on it. fmt 12.1 instantiates `write_padded` on a
  lambda's closure type, which GNU demangles as
  `…::{lambda(fmt::v12::basic_appender<char>)#1}&>`. `{`, `}` and `#` reached 58
  definitions, and `_assert_wrapper_parses` refused the whole module. This is
  the function-name spelling of the class `_sanitize_cpp_type_name` already
  closed for DWARF's type spelling `(lambda at file.cpp:L:C)`. The lambda
  number survives (`…_lambda_…_1_ref` vs `…_2_ref`), so distinct lambdas keep
  distinct names.
- **`%` `^` `|` get words** (`mod`, `xor`, `or`), following `+ → plus`. As `_`,
  `operator%`, `operator^` and `operator|` would all collapse onto
  `operator()`'s `Class_operator`. Same name plus same dispatch signature is
  deduplicated to one method (`_dedup_method_chunks`), so the others would be
  unreachable.
- **Never empty.** The name falls back to the mangled symbol, which is unique,
  and is already the spelling a function gets when demangling fails. 8 fmt
  functions returning `decltype ({parm#1}(0))` arrived from the build with name
  `""` until `_param_list_paren` (Builder/Compiler/Demangle.jl) fixed that at the source.
  They were emitted as `function (this::Any, vis::Any)`, an anonymous
  function. That is valid syntax, so no guard fired, and it binds nothing.
  All-underscore names become `c__`, the escape both type sanitizers use.
- A leading character that cannot start an identifier gets a `_` prefix. A
  reserved word gets a `_` suffix (`_JULIA_RESERVED_WORDS`).
- **A deleting destructor is `delete_`, not `destroy_`** (2026-11-14): `~` is
  spelled by the symbol's variant (`_is_deleting_destructor`), since D0 frees
  the object and D1/D2 do not. The curated list is otherwise frozen.
- **Every operator's name is a function of the operator alone** (2026-11-18):
  one whose curated spelling was shared or made from its parameter list
  (`<`, `>`, `<=`, `>=`, shifts, `->`, `->*`, `()`, `[]`, `,`, `new[]`,
  `delete[]`) is spelled with its word (`_OPERATOR_WORDS`, decided by the
  symbol: `_operator_spelling`); every other keeps its curated name.
  `operator()`, `operator[]` and `operator,` also keep their old shared
  `Class_operator` (`_operator_legacy_aliases`).

- **A C++ spelling's own underscores are kept where dropping them would give
  two C++ names one Julia name** (2026-12-12, `_function_name_plan`): the
  curated pass collapses `__` and strips a trailing `_`, so `logger::flush()`
  and `logger::flush_()`, or `os::thread_id()` and `os::_thread_id()`, came
  out alike and the dedup kept one of them. Where the generator's function
  list has such a pair, the function whose C++ spelling the shared name
  spells exactly keeps it (`spdlog_logger_flush`), and every other takes its
  spelling with its underscores kept (`spdlog_logger_flush_`,
  `spdlog_details_os__thread_id`; `_curated_function_name`'s
  `keep_underscores`). A function with no such sibling is named as before.

Not injective in general, on purpose. C++ overloads share one name, and Julia
dispatches on argument types. The `_+` collapse, the trailing-`_` rstrip and
`<`/`>` → `_` already merge distinct spellings in shipped wrappers, and changing
them would rename working APIs. A collision on name and dispatch signature is
reported by `_dedup_method_chunks`; when the two are different C++ names
(`_NamePlan`) the one whose own spelling the name is keeps it, and a tie is
refused (`_refuse_shared_names!`). Anything keyed per symbol uses `mangled`
(`_slice_const_name!`, `_aot_fptr_const_name!`).

`keep_underscores` overrides the plan's answer for `mangled` (the proxy's
short name, which has no symbol of its own to look up).
"""
function _julia_function_name(raw::AbstractString, mangled::AbstractString = "";
                              rename::Bool = true,
                              keep_underscores::Union{Nothing,Bool} = nothing)::String
    raw = _without_build_directory(raw)
    # A member of a class `[wrap.rename_types]` names has the chosen name in
    # front. What it would be called without that still matches a
    # `[wrap.rename]` key (`before`).
    (raw, unrenamed) = _renamed_raw(raw, mangled)
    # A function that stands for a member under the member's name (the
    # build's virtual-call function, `virtual_dispatch`) is named as the
    # member is: by the member's symbol (`_NAME_SYMBOL_OF`), which is also
    # the symbol the name plan answers for.
    mangled = get(_NAME_SYMBOL_OF, String(mangled), mangled)
    keep = something(keep_underscores, _keeps_own_underscores(mangled))
    # An operator whose curated spelling is not a function of the operator
    # alone gets its word (`_OPERATOR_WORDS`); every other name, operators
    # included, goes through the curated pass unchanged.
    op = _operator_spelling(String(raw), mangled)
    legacy = nothing
    base = if op === nothing
        String(raw)
    else
        (respelled, token) = op
        token in _OPERATOR_LEGACY_ALIASED && (legacy = _curated_function_name(String(raw), mangled))
        respelled
    end
    # An operator is named by its word, never kept: no operator has underscores.
    keep = keep && op === nothing
    n = _curated_function_name(base, mangled; keep_underscores = keep,
                               parts = keep ? _member_parts(raw, mangled) : nothing)
    # The name this function shares with a sibling that differs from it only
    # in underscores: what a `[wrap.rename]` key matched before the split.
    shared = keep ? _curated_function_name(base, mangled) : nothing
    shared == n && (shared = nothing)
    # `[wrap.rename]`, the one hand-chosen name, applied here so the function
    # loop, the overload prediction, both varargs paths and the proxy and
    # deleter references all see it. Off (`rename = false`) only for a name
    # that is not a binding of the symbol: the proxy's short method name. A
    # key written against an operator's old shared name (`Vec3_operator`), or
    # against the name a function shared with a sibling before its own
    # underscores were kept, still matches it.
    rt = _RENAMES[]
    if rename && rt !== nothing
        before = unrenamed === nothing ? nothing : _curated_function_name(
            (o = _operator_spelling(unrenamed, mangled); o === nothing ? unrenamed : o[1]), mangled)
        chosen = _apply_rename!(rt, n, mangled; legacy = legacy, shared = shared, before = before)
        chosen === nothing || return chosen
    end
    # The name screen (NameScreen.jl), last: a name Julia or the wrapper's own
    # text already uses gets its alternative. A chosen name above wins, and is
    # keyed by the name as it is here, before the screen (`String`).
    src = isempty(mangled) ? raw : mangled
    n = _screened_function_name(n, src)
    rename && _note_derived_name!(mangled, n)
    # The name it shared before its own underscores were kept stays bound
    # wherever nothing else has that signature (`_underscore_legacy_aliases`).
    rename && shared !== nothing && _note_legacy_name!(mangled, n, _screened_function_name(shared, src))
    rename && rt !== nothing &&
        push!(get!(() -> Set{String}(), rt.derived, n), isempty(mangled) ? n : String(mangled))
    if rename && legacy !== nothing
        legacy = _screened_function_name(legacy, src)
        legacy == n || (_OPERATOR_LEGACY[n] = legacy)
        rt === nothing ||
            push!(get!(() -> Set{String}(), rt.derived, legacy), isempty(mangled) ? legacy : String(mangled))
    end
    return n
end

# The curated pass: the replace-list, the catch-all and the fallbacks
# `_julia_function_name` documents, before `[wrap.rename]` and the screen.
#
# `keep_underscores`: the spelling `_function_name_plan` gives a function whose
# underscores tell it from a sibling (`_kept_spelling`). `parts` is its class
# and member when `raw` is the generator's `"<class>_<member>"`: each is
# spelled on its own and joined with one `_`, since the join is no underscore
# of the C++ name.
function _curated_function_name(raw::String, mangled::AbstractString;
                                keep_underscores::Bool = false,
                                parts::Union{Nothing,Tuple{String,String}} = nothing)::String
    # A name that is still the symbol (no demangler read it) is the whole
    # symbol, not the curated pass's reading of it: that collapsed `__` and
    # dropped the trailing `_` most Itanium names end in (`…S2_S2_` became
    # `…S2_S2`), a name that was neither the symbol nor anything else.
    (raw == mangled && _is_symbol_name(raw)) && return _symbol_as_name(raw)
    keep_underscores && return _curated_keeping_underscores(raw, mangled, parts)
    n = _respelled_punctuation(raw, mangled)
    n = replace(n, r"_+" => "_")         # collapse consecutive underscores
    n = replace(n, r"^replibuild_shim_" => "")   # macro shim prefix
    was_all_underscore = !isempty(n) && all(==('_'), n)
    n = String(rstrip(n, '_'))
    return _finished_function_name(n, raw, mangled, was_all_underscore)
end

function _curated_keeping_underscores(raw::String, mangled::AbstractString,
                                      parts::Union{Nothing,Tuple{String,String}})::String
    n = parts === nothing ? _kept_spelling(raw, mangled) :
        _kept_spelling(parts[1], mangled) * "_" * _kept_spelling(parts[2], mangled)
    n = replace(n, r"^replibuild_shim_" => "")
    # Nothing but underscores cannot name a Julia function: the curated name,
    # `c__`, which the sibling gets too, and the dedup refuses the pair.
    (isempty(n) || all(==('_'), n)) && return _curated_function_name(raw, mangled)
    return _finished_function_name(n, raw, mangled, false)
end

"""
    _kept_spelling(s, mangled) -> String

`s` spelled as the curated pass spells it, except that every underscore of `s`
itself stays where it is (`flush_`, `_thread_id`, `a__b`). The underscores the
punctuation becomes (`::`, `<`, `>`, `,`, a space) collapse to one among
themselves and are dropped at the end, as the curated pass does with all of
them: `ns::_Tag` is `ns__Tag`, `log_<int>` is `log__int`, `base_sink<std::mutex>`
is `base_sink_std_mutex`.
"""
_kept_spelling(s::AbstractString, mangled::AbstractString)::String =
    _joined_own_underscores(p -> _respelled_punctuation(p, mangled), s)

# `s` with `punctuation` applied between its own underscores, which all stay.
# The type names' twin of the rule asks it too (`_own_underscores`).
function _joined_own_underscores(punctuation, s::AbstractString)::String
    pieces = split(String(s), '_')
    out = String[]
    for (i, p) in enumerate(pieces)
        q = replace(punctuation(String(p)), r"_+" => "_")
        i == length(pieces) && (q = rstrip(q, '_'))
        push!(out, String(q))
    end
    return join(out, "_")
end

# The curated replace-list and the catch-all, in their frozen order.
function _respelled_punctuation(raw::String, mangled::AbstractString)::String
    n = raw
    # A destructor. The deleting variant (Itanium D0) is `delete_`: it runs
    # `~X()` AND the class's `operator delete`, so a caller who frees the
    # storage after it double-frees. Named `destroy_` like D1 and D2, a class
    # whose only destructor in the library is D0 (an implicit virtual
    # destructor at -O2: 93 of Bullet's 259 destructor wrappers, box2d 20,
    # msdfgen 3, tinyxml2 2, fmt 1, 2026-11-14) bound it under the non-freeing
    # name with the same docstring, and the Hub's Bullet run freed the box
    # twice. The symbol alone decides (`_is_deleting_destructor`), so every
    # caller that passes `mangled` spells it alike; `destroy_` stays for D1
    # and D2, and a consumer calling the old name on a D0 fails to load
    # instead of corrupting the heap.
    n = replace(n, "~" => _is_deleting_destructor(mangled) ? "delete_" : "destroy_")
    n = replace(n, "::" => "_")
    n = replace(n, "<"  => "_")
    n = replace(n, ">"  => "_")
    n = replace(n, ","  => "_")
    n = replace(n, " "  => "_")
    n = replace(n, "+"  => "plus")
    n = replace(n, "="  => "assign")
    n = replace(n, "-"  => "minus")
    n = replace(n, "*"  => "mul")
    n = replace(n, "/"  => "div")
    n = replace(n, "("  => "_")
    n = replace(n, ")"  => "")
    n = replace(n, "&"  => "ref")
    n = replace(n, "["  => "_")
    n = replace(n, "]"  => "")
    n = replace(n, ":"  => "_")
    n = replace(n, "@"  => "_")          # ELF symbol versioning
    n = replace(n, "%"  => "mod")
    n = replace(n, "^"  => "xor")
    n = replace(n, "|"  => "or")
    return map(c -> Base.is_id_char(c) ? c : '_', n)
end

"Whether `s` is an Itanium symbol (`_Z…`), which the name derivation keeps whole when it stands for the name."
_is_symbol_name(s::AbstractString)::Bool = startswith(s, "_Z")

"""
    _symbol_as_name(sym) -> String

The Julia name of a function named by its symbol: the whole symbol, every
character kept that can be in an identifier and any other (`.` of a clone
suffix, `@` of a version) made `_`. An Itanium symbol starts `_Z`, so it is
never a reserved word and always starts an identifier.
"""
_symbol_as_name(sym::AbstractString)::String = map(c -> Base.is_id_char(c) ? c : '_', String(sym))

# The fallbacks: never empty, a valid first character, no reserved word.
function _finished_function_name(n::String, raw::String, mangled::AbstractString,
                                 was_all_underscore::Bool)::String
    if isempty(n)
        fallback = (isempty(mangled) || mangled == raw) ? "" :
                   _is_symbol_name(mangled) ? _symbol_as_name(mangled) :
                   _julia_function_name(mangled; rename = false)
        n = (was_all_underscore || isempty(fallback)) ? "c__" : fallback
    end
    Base.is_id_start_char(first(n)) || (n = "_" * n)
    n in _JULIA_RESERVED_WORDS && (n *= "_")
    return n
end

# ── Operators (2026-11-18) ──────────────────────────────────────────────────

"""
    _OPERATOR_WORDS

The word an operator's Julia name takes after `operator`, for each operator
whose curated spelling was not a function of the operator alone. The curated
list gives `<` and `>` as `_`, and drops `(`, `)`, `[`, `]` and `,`, so before
2026-11-18 `operator()`, `operator[]` and `operator,` were all `Class_operator`,
`<=`/`>=` and `<<=`/`>>=` came out alike, `->` was `operatorminus` like unary
`-`, `new[]` was `operator_new` like `new`, and every operator with an open
`<` or a `>` was named from its parameter list (the build read the `<` as a
template bracket; `_param_list_paren`). Words follow the curated ones, one per
character (`+` plus, `=` assign, so `<=` is `lessassign`). Every operator not
listed keeps its curated name exactly (`operatorplus`, `operatorassignassign`,
`operator!assign`, `operatordestroy` for `~`, `operator_assign` for `<=>`,
`operator_new`, `operator_co_await`, a literal's `operator_km`, a conversion's
`operator_bool`): each was already the operator's alone, and unique.
"""
const _OPERATOR_WORDS = Dict{String,String}(
    "<" => "less", ">" => "greater", "<=" => "lessassign", ">=" => "greaterassign",
    "<<" => "lessless", ">>" => "greatergreater",
    "<<=" => "lesslessassign", ">>=" => "greatergreaterassign",
    "->" => "minusgreater", "->*" => "minusgreatermul",
    "()" => "call", "[]" => "index", "," => "comma",
    "new[]" => "_new_array", "delete[]" => "_delete_array",
)

# The operators whose old shared name (`Class_operator`) stays bound, beside the
# new one, to exactly the methods it had (`_operator_legacy_aliases`).
const _OPERATOR_LEGACY_ALIASED = ("()", "[]", ",")

# New name => old shared name, for each such operator the derivation named in
# the generator run in progress; read and emptied by `_operator_legacy_aliases`.
const _OPERATOR_LEGACY = Dict{String,String}()

"""
    _operator_spelling(raw, mangled) -> Union{Nothing,Tuple{String,String}}

When the function is an operator listed in `_OPERATOR_WORDS`, `raw` with the
operator spelled as its word, and the operator; otherwise `nothing`, and the
curated pass names it as it always has.

Which operator it is comes from the symbol, never from `raw`: `raw` is
`Class_name` joined with `_`, so `Cls_operator` could be `Cls::operator()` or a
method `Cls::foo_operator` of a class `Cls_foo`, and old metadata spells
`operator<` with its parameter list. The symbol is demangled
(`Compiler._demangle`) and its own name read by `_qualified_name_parts` and
`_operator_token_at`, so template arguments, ABI tags and a return type
elsewhere in the name cannot confuse it. Without a symbol (the method proxy's
short name) `raw` is the member's own name and is read directly. A symbol that
is not Itanium (a C function, which may be named `operator`) is never an
operator.

The operator is then found in `raw` as its last `operator` followed by that
token, and anything after the token up to a parameter list (old metadata) is
dropped; template arguments are kept (`operator< <int>` → `operatorless_int`).
"""
function _operator_spelling(raw::String, mangled::AbstractString)::Union{Nothing,Tuple{String,String}}
    occursin("operator", raw) || return nothing
    own = if isempty(mangled)
        raw
    elseif startswith(mangled, "_Z")
        dem = _demangle(mangled)
        dem === nothing && return nothing
        String(strip(_qualified_name_parts(dem)[end]))
    else
        return nothing
    end
    t = _operator_token_at(own, firstindex(own))
    t === nothing && return nothing
    token = isempty(t[1]) ? (t[2] == lastindex(own) ? "()" : "") : t[1]
    haskey(_OPERATOR_WORDS, token) || return nothing
    for r in reverse(findall("operator", raw))
        after = last(r) + 1
        tail = after > ncodeunits(raw) ? "" : SubString(raw, after)
        rest = if token == "()"
            isempty(tail) ? "" : startswith(tail, "()") ? SubString(tail, 3) : nothing
        elseif token in _OPERATOR_WORD_TOKENS_JL
            lt = lstrip(tail, ' ')
            startswith(lt, token) ? SubString(lt, ncodeunits(token) + 1) : nothing
        else
            startswith(tail, token) ? SubString(tail, ncodeunits(token) + 1) : nothing
        end
        rest === nothing && continue
        return (raw[1:prevind(raw, first(r))] * "operator" * _OPERATOR_WORDS[token] *
                _before_parameter_list(rest), token)
    end
    return nothing
end

const _OPERATOR_WORD_TOKENS_JL = ("new[]", "delete[]")

# `s` up to its first `(` outside `<>`: the template arguments after an
# operator's token, without the parameter list old metadata carries there.
function _before_parameter_list(s::AbstractString)::String
    depth = 0
    for i in eachindex(s)
        c = s[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth = max(0, depth - 1)
        elseif c == '(' && depth == 0
            return String(SubString(s, 1, prevind(s, i)))
        end
    end
    return String(s)
end

"""
    _operator_legacy_aliases(chunks) -> (chunks, names)

`chunks` with, after each chunk that binds an operator `_OPERATOR_LEGACY`
renamed from its old shared name, a copy binding the old name instead
(`Vec3_operatorcall` → `Vec3_operator`, a `_ptr` or `_safe` sibling likewise),
and the names the copies bind, to export. GeneratorCpp runs it just before
`_dedup_method_chunks`. Since `Class_operator` gets the same chunks in the
same order as before, the dedup keeps for it exactly the methods it kept
before 2026-11-18: callers of the old name see no change, and the operators
are reachable apart under their own names.

A chunk that binds anything else besides is not copied (a copy would define
that twice). The table is emptied: it belongs to one generator run.
"""
function _operator_legacy_aliases(chunks::Vector{String})
    isempty(_OPERATOR_LEGACY) && return (chunks, String[])
    table = copy(_OPERATOR_LEGACY)
    empty!(_OPERATOR_LEGACY)
    news = sort!(collect(keys(table)); by = k -> (-ncodeunits(k), k))
    renamer(nm) = Regex("(?<![A-Za-z0-9_!])\\Q" * nm * "\\E(?=_|[^A-Za-z0-9_!]|\$)")
    out = String[]
    names = String[]
    for c in chunks
        push!(out, c)
        hits = filter(nm -> occursin(nm, c), news)
        isempty(hits) && continue
        defs = _defined_bindings(c)
        isempty(defs) && continue
        owner(d) = findfirst(nm -> d == nm || startswith(d, nm * "_"), hits)
        all(((d, kind, _),) -> kind === :function && owner(d) !== nothing, defs) || continue
        alias = c
        for nm in hits
            alias = replace(alias, renamer(nm) => table[nm])
        end
        push!(out, alias)
        for (d, _, _) in _defined_bindings(alias)
            d in names || push!(names, d)
        end
    end
    return (out, names)
end

# ── [wrap.rename] ───────────────────────────────────────────────────────────

"""
    _RenameTable

The `[wrap.rename]` table compiled for one wrap, with what the derivation
recorded while it ran. `entries` are `(key, anchored glob, Julia name)` in the
TOML's sorted key order; `hit` counts the symbols each key renamed, so a key
that matched nothing is reported (`_check_renames`); `derived` maps every
name the derivation gave a symbol that was NOT renamed to those symbols, and
`renamed` maps each chosen name to the `(key, symbol)` pairs that chose it,
so a rename onto a name another function already binds is an error naming
both, never a silent prefix.

A key matches the function's mangled symbol or the Julia name the derivation
would bind (what the wrapper reads today). Several keys, or one glob, may map
several symbols to one name: that is an overload set, and `_integer_width_overloads`
types the positions it disagrees on, since it asks the same derivation. Two
keys giving one symbol two different names is an error at the symbol.
"""
mutable struct _RenameTable
    entries::Vector{Tuple{String,Regex,String}}
    hit::Dict{String,Int}
    derived::Dict{String,Set{String}}
    renamed::Dict{String,Vector{Tuple{String,String}}}
end

function _RenameTable(table::AbstractDict)
    entries = Tuple{String,Regex,String}[]
    for k in sort!(collect(String.(keys(table))))
        push!(entries, (k, _glob_to_regex(k), String(table[k])))
    end
    return _RenameTable(entries, Dict{String,Int}(e[1] => 0 for e in entries),
                        Dict{String,Set{String}}(),
                        Dict{String,Vector{Tuple{String,String}}}())
end

# The table of the wrap in progress. Both generators run inside
# `with_renames`; nothing else may set it. Julia 1.10 has no ScopedValue.
const _RENAMES = Ref{Union{Nothing,_RenameTable}}(nothing)

# The symbols a function is named by when it is not its own: a function the
# build compiled to make a virtual member's call through the vtable
# (`virtual_dispatch`) stands for the member, so `_julia_function_name` derives
# its name, its operator word and its `[wrap.rename]` match from the member's
# symbol. GeneratorCpp fills it at the start of a run; one generator run's.
const _NAME_SYMBOL_OF = Dict{String,String}()

"""
    with_renames(f, table) -> (f(), rt)

Run `f` (a generator) with `table` (`config.wrap.rename`) as the active rename
table, and return its result with the table for `_check_renames`. An empty
table installs nothing and returns `nothing` for it.
"""
function with_renames(f, table::AbstractDict)
    empty!(_OPERATOR_LEGACY)      # one generator run's (`_operator_legacy_aliases`)
    empty!(_NAME_SYMBOL_OF)       # and this (GeneratorCpp fills it)
    isempty(table) && return (f(), nothing)
    rt = _RenameTable(table)
    _RENAMES[] !== nothing && error("RepliBuild: with_renames nested; a wrap runs one generator at a time")
    _RENAMES[] = rt
    try
        return (f(), rt)
    finally
        _RENAMES[] = nothing
    end
end

# ── Names two C++ names would share (2026-12-12) ────────────────────────────

"""
    _NamePlan

What one generator run knows about its functions' names before it names any:
`keep`, the symbols whose Julia name keeps the underscores of their C++
spelling (`_function_name_plan`); `identity`, each symbol's C++ name
(`Class::member`, or the free function's name), which overloads, `const`
twins, destructor variants and default-argument entry points share and two
different functions do not; and `bound`, filled while the run names them, the
names the derivation gave each symbol that no `[wrap.rename]` chose.
`_dedup_method_chunks` reads the last two. `renamed` has the members of a class
`[wrap.rename_types]` names, as the generator spells each and as it is named.
"""
struct _NamePlan
    keep::Set{String}
    identity::Dict{String,String}
    parts::Dict{String,Tuple{String,String}}
    bound::Dict{String,Set{String}}
    legacy::Dict{String,Tuple{String,String}}
    renamed::Dict{String,Tuple{String,String}}
end

# The plan of the generator run in progress (`with_function_names`).
const _NAME_PLAN = Ref{Union{Nothing,_NamePlan}}(nothing)

_keeps_own_underscores(mangled::AbstractString) =
    (p = _NAME_PLAN[]; p !== nothing && !isempty(mangled) && String(mangled) in p.keep)

# Symbol => (its name, the name it shared before its own underscores were
# kept), filled by the derivation. Not for the build's internal `_rb_` names,
# which no consumer calls.
function _note_legacy_name!(mangled::AbstractString, name::String, old::String)
    p = _NAME_PLAN[]
    (p === nothing || isempty(mangled) || old == name || startswith(old, "_rb_")) && return nothing
    p.legacy[String(mangled)] = (name, old)
    return nothing
end

# A member's class and own name, when `raw` is the generator's
# `"<class>_<member>"` spelling of the symbol's function.
function _member_parts(raw::AbstractString, mangled::AbstractString)::Union{Nothing,Tuple{String,String}}
    p = _NAME_PLAN[]
    p === nothing && return nothing
    cn = get(p.parts, String(mangled), nothing)
    (cn === nothing || raw != "$(cn[1])_$(cn[2])") && return nothing
    return cn
end

function _note_derived_name!(mangled::AbstractString, name::String)
    p = _NAME_PLAN[]
    (p === nothing || isempty(mangled)) && return nothing
    push!(get!(() -> Set{String}(), p.bound, String(mangled)), name)
    return nothing
end

# The spelling a generator hands the derivation for `f`, its C++ name (a
# macro's shim is the macro's), and its class and member when it has a class.
function _function_raw_spelling(f)
    n = String(get(f, "name", ""))
    c = String(get(f, "class", ""))
    member = get(f, "is_method", false) == true && !isempty(c)
    id = member ? "$(c)::$(n)" : replace(n, r"^replibuild_shim_" => "")
    (c, n) = member ? something(_renamed_member(c, n), (c, n)) : (c, n)
    return (member ? "$(c)_$(n)" : n, id, member ? (c, n) : nothing)
end

# `raw` as the derivation reads it, and as it was given where the two differ: a
# member of a renamed class (`_renamed_member`, which the plan's `parts` are
# made of) is spelled by the generator with its C++ class.
function _renamed_raw(raw::AbstractString, mangled::AbstractString)::Tuple{String,Union{Nothing,String}}
    p = _NAME_PLAN[]
    (p === nothing || isempty(p.renamed)) && return (String(raw), nothing)
    for m in (String(mangled), get(_NAME_SYMBOL_OF, String(mangled), ""))
        r = get(p.renamed, m, nothing)
        r !== nothing && raw == r[1] && return (r[2], String(raw))
    end
    return (String(raw), nothing)
end

"""
    _function_name_plan(functions) -> _NamePlan

Which of `functions` keep their own underscores in their Julia name. The
curated pass collapses a run of underscores and strips trailing ones, so C++
names that differ only there have one curated name: spdlog's `logger::flush()`
and its protected helper `logger::flush_()`, or `os::thread_id()` and
`os::_thread_id()`. The dedup then kept whichever came last in nm's collation,
which for a trailing `_` is always the helper, and the public name called it.

Functions are grouped by curated name. In a group where keeping the
underscores (`_curated_function_name`'s `keep_underscores`) tells them apart,
a function whose spelling with underscores kept IS the curated name keeps it
(`flush`, `thread_id`), and every other takes its spelling with underscores
kept (`flush_`, `_thread_id`): one name per C++ spelling, the same on every
wrap, and the curated one where the C++ spelling is it. With `f_` and `f__`
and no `f`, neither is `f`. A group the underscores do not tell apart (one
C++ name and its overloads, or two names that differ in punctuation) is
named as before, and a function with no such sibling keeps its name byte for
byte.
"""
function _function_name_plan(functions)::_NamePlan
    groups = Dict{String,Vector{Tuple{String,String}}}()   # curated => (symbol, kept)
    identity = Dict{String,String}()
    parts = Dict{String,Tuple{String,String}}()
    renamed = Dict{String,Tuple{String,String}}()
    for f in functions
        f isa AbstractDict || continue
        mangled = String(get(f, "mangled", get(f, "name", "")))
        isempty(mangled) && continue
        (raw, id, cn) = _function_raw_spelling(f)
        identity[mangled] = id
        cn === nothing || (parts[mangled] = cn)
        given = cn === nothing ? raw : "$(f["class"])_$(f["name"])"
        given == raw || (renamed[mangled] = (_without_build_directory(given), raw))
        op = _operator_spelling(raw, mangled)
        base = op === nothing ? raw : op[1]
        cur = _curated_function_name(base, mangled)
        kept = op === nothing ? _curated_function_name(raw, mangled; keep_underscores = true, parts = cn) : cur
        push!(get!(() -> Tuple{String,String}[], groups, cur), (mangled, kept))
    end
    keep = Set{String}()
    for (cur, members) in groups
        length(unique(last.(members))) > 1 || continue
        for (m, kept) in members
            kept == cur || push!(keep, m)
        end
    end
    return _NamePlan(keep, identity, parts, Dict{String,Set{String}}(),
                     Dict{String,Tuple{String,String}}(), renamed)
end

"""
    with_function_names(f, functions)

Run `f` (a generator) with `_function_name_plan(functions)` as the plan every
name it derives reads. Both generators' entry points run their body inside it.
"""
function with_function_names(f, functions)
    prev = _NAME_PLAN[]
    _NAME_PLAN[] = _function_name_plan(functions === nothing ? Any[] : functions)
    try
        return f()
    finally
        _NAME_PLAN[] = prev
    end
end

"""
    with_generator_scope(f, metadata)

Run a generator's body `f` inside what lasts for one generation: the plan of
its functions' names (`with_function_names`) and the index of its records
(`TypeUtils.with_record_index`), which every lookup of a type by name asks.
"""
with_generator_scope(f, metadata) =
    JLCSIRGenerator.TypeUtils.with_record_index(get(metadata, "struct_definitions", nothing)) do
        with_function_names(f, get(metadata, "functions", Any[]))
    end

# The chosen name, or `nothing` when no key names this symbol: the caller then
# records the name it binds (`rt.derived`), which the name screen may still move.
function _apply_rename!(rt::_RenameTable, derived::String, mangled::AbstractString;
                        legacy::Union{Nothing,String} = nothing,
                        shared::Union{Nothing,String} = nothing,
                        before::Union{Nothing,String} = nothing)::Union{Nothing,String}
    symbol = isempty(mangled) ? derived : String(mangled)
    chosen = Dict{String,Vector{String}}()      # Julia name => keys that chose it
    for (key, re, value) in rt.entries
        (occursin(re, derived) || (!isempty(mangled) && occursin(re, mangled)) ||
         (legacy !== nothing && occursin(re, legacy)) ||
         (shared !== nothing && occursin(re, shared)) ||
         (before !== nothing && occursin(re, before))) || continue
        rt.hit[key] += 1
        push!(get!(() -> String[], chosen, value), key)
    end
    isempty(chosen) && return nothing
    if length(chosen) > 1
        error("""
        RepliBuild: [wrap.rename] gives `$symbol` (derived name `$derived`) more than one name:
          $(join(("$(repr(k)) => $(repr(v))" for (v, ks) in sort!(collect(chosen)) for k in ks), "\n  "))

        Each symbol takes exactly one Julia name. Narrow the keys so one matches it,
        or make them agree.""")
    end
    (value, keys_) = first(chosen)
    pairs = get!(() -> Tuple{String,String}[], rt.renamed, value)
    for k in keys_
        (k, symbol) in pairs || push!(pairs, (k, symbol))
    end
    return value
end

"""
    _check_renames(rt, wrapper_content, module_name)

After the generator ran: every `[wrap.rename]` key renamed at least one
symbol, and no chosen name is also bound by something else. A key that
matches nothing is stale or mistyped (the `exclude_symbols` contract: the
author believes a function is reachable under a name it is not). A chosen
name that the derivation also gives an un-renamed function, or that the
wrapper binds as a type, constant, global or enumerator, is an error naming
both sides: a silent prefix would hide the API the author chose.
"""
function _check_renames(rt::Union{Nothing,_RenameTable}, wrapper_content::AbstractString,
                        module_name::AbstractString)
    rt === nothing && return nothing
    unmatched = [k for (k, _, _) in rt.entries if rt.hit[k] == 0]
    if !isempty(unmatched)
        error("""
        [wrap.rename]: $(length(unmatched)) key(s) matched no function in '$module_name':
          $(join(unmatched, "\n  "))

        A key is the function's mangled symbol (`nm -D --defined-only <lib>`) or the
        Julia name the wrapper binds for it without the rename (read it off the
        wrapper, or `nm | c++filt` for the C++ spelling the name is derived from).
        Keys are anchored globs (`*` and `?`; every other character literal), so a
        prefix needs a trailing `*`. A symbol `[wrap] exclude_symbols` drops, or a
        varargs function's typed overloads, cannot be renamed. A function the wrap
        reports as bound under another name (`String` as `String_`) is keyed by the
        name it had before (`String`), or by its symbol.""")
    end
    taken = _toplevel_names(wrapper_content)
    offenders = String[]
    for value in sort!(collect(keys(rt.renamed)))
        sources = rt.renamed[value]
        who = join(("$(repr(k)) (`$sym`)" for (k, sym) in sources), ", ")
        # A chosen name is not screened, so the one thing no text can make
        # right is said here (`_function_name_refusal`).
        refusal = _function_name_refusal(value)
        refusal === nothing ||
            push!(offenders, "  `$value`, chosen by $who, cannot name a function: $(_screen_why(refusal, value))")
        if haskey(rt.derived, value)
            others = join(("`$s`" for s in sort!(collect(rt.derived[value]))), ", ")
            push!(offenders, "  `$value`, chosen by $who, is also the derived name of $others")
        end
        kind = get(taken, value, :function)
        if kind !== :function
            push!(offenders, "  `$value`, chosen by $who, is also bound as $(_describe_binding(kind))")
        end
    end
    isempty(offenders) && return nothing
    error("""
    [wrap.rename]: $(length(offenders)) chosen name(s) collide with another binding in '$module_name':
    $(join(offenders, "\n"))

    A renamed function joins no overload set by accident and shadows no type: pick
    another name, or rename the other function too (two keys may share one name
    on purpose; Julia then dispatches on the parameter types the set differs in).""")
end
