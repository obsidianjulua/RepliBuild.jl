
# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Complete set of Julia reserved keywords and soft keywords for enum member escaping
const _JULIA_KEYWORDS = Set([
    "baremodule", "begin", "break", "catch", "const", "continue", "do",
    "else", "elseif", "end", "export", "false", "finally", "for",
    "function", "global", "if", "import", "in", "let", "local",
    "macro", "module", "mutable", "nothing", "quote", "return",
    "struct", "true", "try", "type", "using", "while", "abstract",
    "primitive", "where", "isa",
    # Not technically reserved but conflict as identifiers in enum context
    "and", "or", "not",
])

# Internal/compiler types that leak through DWARF but shouldn't be exported.
# The set now lives at package level (RepliBuild.INTERNAL_TYPE_BLOCKLIST) so the
# IR generator — which loads before this module — screens the same types. Kept
# under the old name because it is referenced from six files in Wrapper.
import ..INTERNAL_TYPE_BLOCKLIST
import .._glob_to_regex, .._glob_matcher   # package level: the Builder asks them too
import .._outside_template_args            # a declarator inside template arguments is not the type's
# `nm -D` reads ELF's dynamic symbol table and is a hard error on PE ("File
# format has no dynamic symbol table"). The export directory is the same
# question there — see Builder/Compiler.jl's _pe_exported_names.
import ..Compiler: _pe_exported_names, _nm_dynamic_names, _runtime_defined_names,
                   _pe_crt_dll, _link_dir_dlls, _canon_path
# The operator-aware reading of a demangled name (`_operator_spelling`).
import ..Compiler: _operator_token_at, _qualified_name_parts, _demangle
const _INTERNAL_TYPE_BLOCKLIST = INTERNAL_TYPE_BLOCKLIST

# Julia types a foreign signature may name without the generator declaring them.
# `Int128` / `UInt128` / `ComplexF32` / `ComplexF64` are in Base. Emitting
# `struct Int128 end` for `__int128` shadows Base and every call with a real
# `Int128` misses the method. Both generators consult this one set.
const _FOREIGN_BUILTIN_TYPES = Set{String}([
    "Cvoid", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Clong", "Culong",
    "Cshort", "Cushort", "Cchar", "Cuchar", "Cfloat", "Cdouble", "Bool",
    "UInt8", "Int8", "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64",
    "UInt128", "Int128", "Csize_t", "Clonglong", "Culonglong", "Cptrdiff_t",
    "Cssize_t", "Cwchar_t", "Cstring", "Float32", "Float64",
    "ComplexF32", "ComplexF64", "Any", "Nothing",
])

# Index of the `}` that closes the `{` at `open_at`, or 0 if the braces do not
# balance. Byte-oriented: these spellings are ASCII.
function _brace_close(s::AbstractString, open_at::Int)::Int
    depth = 0
    i = open_at
    n = lastindex(s)
    while i <= n
        c = s[i]
        if c == '{'
            depth += 1
        elseif c == '}'
            depth -= 1
            depth == 0 && return i
        end
        i = nextind(s, i)
    end
    return 0
end

"""
    peel_container_arg(spelling) -> Union{String,Nothing}

The type argument of a `Ptr{T}`, `Ref{T}`, or `NTuple{N, T}` that is the whole
string, matched on braces. `NTuple{4, Ptr{Later}}` yields `Ptr{Later}`. A
`[^}]` scan of the same spelling stops at the inner `}` and invents a type
named `Ptr{Later`.
"""
function peel_container_arg(spelling::AbstractString)::Union{String,Nothing}
    s = String(strip(spelling))
    prefix = if startswith(s, "NTuple{")
        "NTuple{"
    elseif startswith(s, "Ptr{")
        "Ptr{"
    elseif startswith(s, "Ref{")
        "Ref{"
    else
        return nothing
    end
    open_at = ncodeunits(prefix)          # '{' — these prefixes are ASCII
    close_at = _brace_close(s, open_at)
    (close_at == 0 || close_at != lastindex(s)) && return nothing
    payload = s[nextind(s, open_at):prevind(s, close_at)]
    if prefix == "NTuple{"
        m = match(r"^\d+\s*,\s*(.*)$"s, payload)
        return m === nothing ? nothing : String(strip(m.captures[1]))
    end
    return String(strip(payload))
end

"""
    unwrap_foreign_type(spelling) -> String

Peel `Ptr` / `Ref` / `NTuple` until a bare name remains.
`NTuple{4, Ptr{Later}}` → `Later`.
"""
function unwrap_foreign_type(spelling::AbstractString)::String
    s = String(strip(spelling))
    while true
        inner = peel_container_arg(s)
        inner === nothing && return s
        s = inner
    end
end

"""Escape a name if it's a Julia keyword, using var\"...\" syntax."""
function _escape_keyword(name::String)::String
    if name in _JULIA_KEYWORDS
        return "var\"$name\""
    end
    return name
end

const _RESERVED_WORD = Dict{String,Bool}()
const _RESERVED_WORD_LOCK = ReentrantLock()

"""
    _reserved_word(name) -> Bool

Whether Julia's parser refuses `name` as a plain identifier: `baremodule = 1`
does not parse, `where = 1` and `ccall = 1` do. Asked of the running Julia.
The two identifier functions (`make_c_identifier`, `make_cpp_identifier`) keep
a list from before this existed, which lacked `baremodule`: a struct member of
that name was a field that does not parse, and the whole wrap was refused.
"""
function _reserved_word(name::AbstractString)::Bool
    n = String(name)
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", n) || return false
    return lock(_RESERVED_WORD_LOCK) do
        get!(_RESERVED_WORD, n) do
            ex = try
                Meta.parse("$n = 1"; raise = false)
            catch
                return true
            end
            return !(ex isa Expr && ex.head === :(=) && ex.args[1] === Symbol(n))
        end
    end
end

"""
    _own_field_name(base, member_fields) -> String

The name of a field the generator adds to a struct by itself (`_pad_0`,
`_pad_tail`): `base`, with a `_` more for as long as a member of the library's
has that name. C lets a member be called `_pad_tail`; two fields of one name
are a struct Julia refuses.
"""
function _own_field_name(base::AbstractString, member_fields)::String
    n = String(base)
    while n in member_fields
        n *= "_"
    end
    return n
end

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
  `""` until `_param_list_paren` (Builder/Compiler.jl) fixed that at the source.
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
        chosen = _apply_rename!(rt, n, mangled; legacy = legacy, shared = shared)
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
function _kept_spelling(s::AbstractString, mangled::AbstractString)::String
    pieces = split(String(s), '_')
    out = String[]
    for (i, p) in enumerate(pieces)
        q = replace(_respelled_punctuation(String(p), mangled), r"_+" => "_")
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
`_dedup_method_chunks` reads the last two.
"""
struct _NamePlan
    keep::Set{String}
    identity::Dict{String,String}
    parts::Dict{String,Tuple{String,String}}
    bound::Dict{String,Set{String}}
    legacy::Dict{String,Tuple{String,String}}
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
    return (member ? "$(c)_$(n)" : n,
            member ? "$(c)::$(n)" : replace(n, r"^replibuild_shim_" => ""),
            member ? (c, n) : nothing)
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
    for f in functions
        f isa AbstractDict || continue
        mangled = String(get(f, "mangled", get(f, "name", "")))
        isempty(mangled) && continue
        (raw, id, cn) = _function_raw_spelling(f)
        identity[mangled] = id
        cn === nothing || (parts[mangled] = cn)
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
                     Dict{String,Tuple{String,String}}())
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

# The chosen name, or `nothing` when no key names this symbol: the caller then
# records the name it binds (`rt.derived`), which the name screen may still move.
function _apply_rename!(rt::_RenameTable, derived::String, mangled::AbstractString;
                        legacy::Union{Nothing,String} = nothing,
                        shared::Union{Nothing,String} = nothing)::Union{Nothing,String}
    symbol = isempty(mangled) ? derived : String(mangled)
    chosen = Dict{String,Vector{String}}()      # Julia name => keys that chose it
    for (key, re, value) in rt.entries
        (occursin(re, derived) || (!isempty(mangled) && occursin(re, mangled)) ||
         (legacy !== nothing && occursin(re, legacy)) ||
         (shared !== nothing && occursin(re, shared))) || continue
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

"""
    _base_shadowing(names) -> Vector{String}

Which of `names` would shadow a Base/Core export if the module were `using`-ed.

A generated module's namespace belongs to the LIBRARY, and the export list is
harvested from every symbol that reached the debug info — libstdc++ included.
Exporting one of these does not break the wrapper itself (that is
`_assert_base_calls_qualified`'s job); it breaks the CONSUMER, silently and at
a distance. Measured on the Hub: llamacpp exports `all`, `error`, `stat` and
`symlink`; sqlite exports `Expr`, `Module` and `stat`; cjson exports `error`.

`using .Llamacpp` therefore made a bare `error("...")` in the caller an
ambiguous binding, so every failure path in that file raised
`UndefVarError: error not defined` instead of its message — invisible until
something actually went wrong, because the happy path never calls it. That cost
a real debugging session in `examples/LlamaChat`, whose fix was to give up on
`using` entirely and go through `L.` for everything.
"""
function _base_shadowing(names_to_export)::Vector{String}
    shadow = Set{String}()
    for m in (Base, Core), n in names(m)
        push!(shadow, String(n))
    end
    return sort!(unique!(filter(n -> n in shadow, collect(String.(names_to_export)))))
end

"""
    _defined_names(module_body) -> Set{String}

Every name the emitted module body actually BINDS, read off the parsed source.

This is the counterpart to `emitted_type_names` in the C generator: the export
list must be filtered against what was emitted, never against the generator's
intent bookkeeping, because those two disagreeing IS the bug (see
`_export_statement`).

Collected: `function f(…)`, `f(…) = …`, `const x = …`, `x = …`, `struct`/
`mutable struct`, `abstract type`, `primitive type`, `macro`, and `@enum` —
both the enum type and every member, since `@enum T::U begin A = 1 end` binds
`A` as surely as a `const` does.

Deliberately does NOT descend into function bodies or struct bodies: a local
variable and a field name are not module bindings. Recursion is limited to
`:toplevel`, `:module` and `:block` so a `let` at module scope is the only
over-collection route, and generated wrappers only use `let` on the RHS of a
`const` (never descended into).

An unparseable body returns an empty set rather than throwing —
`_assert_wrapper_parses` owns that diagnosis and reports it far better.
"""
function _defined_names(module_body::AbstractString)::Set{String}
    out = Set{String}()
    for (n, _, _) in _defined_bindings(module_body)
        push!(out, n)
    end
    return out
end

"""
    _defined_bindings(module_body) -> Vector{Tuple{String,Symbol,Int}}

Every top-level binding the emitted module body makes, as `(name, kind, line)`,
in source order. The same walk as `_defined_names`, keeping what that one
throws away: WHAT each name is bound as, which is the question a redefinition
check has to ask. Two `function f` are overloads, `struct T` plus `function T`
is a type with a constructor, and anything else bound twice is one binding
silently replacing another.

`kind` is one of `:function` (`function`, `macro`, `f(x) = …`), `:struct`
(`struct`, `mutable struct`), `:type` (`abstract type`, `primitive type`),
`:enum` (the `@enum` type), `:enumerator` (an `@enum` member), `:const`
(`const x = …`) or `:global` (a bare `x = …`). `line` is the last
`LineNumberNode` seen before the definition, 0 when the parse gives none, so a
refusal can name where to look.

Unparseable input gives an empty vector, like `_defined_names`.
"""
function _defined_bindings(module_body::AbstractString)::Vector{Tuple{String,Symbol,Int}}
    out = Tuple{String,Symbol,Int}[]
    ex = try
        Meta.parseall(module_body)
    catch
        return out
    end
    _collect_defined!(out, ex, 0, false)
    return out
end

# Peel a definition target down to the bound name: `f`, `f(x)`, `f(x) where T`,
# `T{P}`, `T <: S`, `name::Type` all bind `f`/`T`/`name`.
function _bound_name(x)
    x isa Symbol && return String(x)
    x isa Expr || return nothing
    x.head in (:call, :where, :curly, :(<:), :(::)) && !isempty(x.args) &&
        return _bound_name(x.args[1])
    return nothing
end

# Whether an assignment target is a method definition (`f(x) = …`, with any
# `where` clauses) rather than a name (`x = …`, `x::T = …`).
function _is_method_target(x)
    x isa Expr || return false
    x.head === :call && return true
    x.head === :where && !isempty(x.args) && return _is_method_target(x.args[1])
    return false
end

function _collect_defined!(out::Vector{Tuple{String,Symbol,Int}}, ex, line::Int, in_const::Bool)
    ex isa Expr || return out
    h = ex.head
    found(n, kind) = (n === nothing || push!(out, (n, kind, line)); nothing)

    if h === :function || h === :macro
        found(_bound_name(get(ex.args, 1, nothing)), :function)
    elseif h === :(=)
        # Covers both `f(x) = …` (short-form method) and `x = …` (global).
        found(_bound_name(ex.args[1]),
              _is_method_target(ex.args[1]) ? :function : (in_const ? :const : :global))
    elseif h === :const || h === :global || h === :local
        for a in ex.args; _collect_defined!(out, a, line, h === :const); end
    elseif h === :struct
        found(_bound_name(get(ex.args, 2, nothing)), :struct)
    elseif h === :abstract || h === :primitive
        found(_bound_name(get(ex.args, 1, nothing)), :type)
    elseif h === :macrocall && !isempty(ex.args) && ex.args[1] === Symbol("@enum")
        # `@enum Name::T begin A = 1 … end` and `@enum Name A B C` both bind the
        # type AND every member. Members carry the emitter's FINAL spelling,
        # which is the whole reason this is read back rather than re-derived.
        rest = filter(a -> !(a isa LineNumberNode), ex.args[2:end])
        if !isempty(rest)
            found(_bound_name(rest[1]), :enum)
            mline = line
            for m in rest[2:end], s in (m isa Expr && m.head === :block ? m.args : (m,))
                s isa LineNumberNode && (mline = s.line; continue)
                nm = s isa Expr && s.head === :(=) ? _bound_name(s.args[1]) : _bound_name(s)
                nm === nothing || push!(out, (nm, :enumerator, mline))
            end
        end
    elseif h === :macrocall
        # A macro WRAPPING a definition still defines it, so descend. The
        # generators lean on this constantly and it is entirely invisible in the
        # source text: a docstring written directly above a definition, with no
        # blank line between, parses as `@doc "…" <definition>` — so
        # `function get_hdr(…)` becomes a macrocall argument, not a toplevel
        # `:function`. Skipping these dropped every DOCUMENTED name while
        # keeping the undocumented ones, which is how the first draft of this
        # filter deleted `setproperty`, `g_count` and the bitfield accessors
        # from a wrapper's export line. Also covers `@generated function
        # _TIER1_x(…)` and `@inline f() = …`, both real emission shapes.
        for a in ex.args
            a isa LineNumberNode && (line = a.line; continue)
            _collect_defined!(out, a, line, in_const)
        end
    end

    if h === :toplevel || h === :module || h === :block
        for a in ex.args
            a isa LineNumberNode && (line = a.line; continue)
            _collect_defined!(out, a, line, in_const)
        end
    end
    return out
end

"""
    _apply_symbol_filter!(metadata, patterns) -> NamedTuple

Drop every function and global whose name matches an `exclude_symbols` glob,
MUTATING `metadata` in place so that both module generators see the same
reduced surface and no thunk site is emitted for a symbol the wrapper will not
contain.

A function matches on any of its three spellings (`name`, `demangled`,
`mangled`), because which one a user can actually see depends on the symbol:
a C function is all three at once, while a C++ method is legible only demangled
and addressable only mangled.

A pattern also matches what the build left out for it: a constructor or
member function defined in a class body is compiled only by the build's
forced unit, which skips one a pattern names, so it is in neither the library
nor `functions` (tomlplusplus's `path::begin*`). Those rows of
`inline_constructors` and `inline_methods` carry the spellings the build
matched (`excluded`, `Compiler._excluded_spellings`), and each is matched here
against every pattern, for the count alone.

Returns `(functions_dropped, globals_dropped, unmatched)`. `unmatched` is the
caller's problem to report — a pattern matching nothing is the stale-filter
failure and is treated as an error there, not silently tolerated here.
"""
function _apply_symbol_filter!(metadata::Dict{String,Any}, patterns::Vector{String})
    isempty(patterns) && return (functions_dropped=0, globals_dropped=0, unmatched=String[])

    (_matches, hit) = _glob_matcher(patterns)

    functions = get(metadata, "functions", nothing)
    fdropped = 0
    if functions isa Vector
        kept = similar(functions, 0)
        for f in functions
            drop = f isa Dict && (_matches(get(f, "name", nothing)) ||
                                  _matches(get(f, "demangled", nothing)) ||
                                  _matches(get(f, "mangled", nothing)))
            drop ? (fdropped += 1) : push!(kept, f)
        end
        metadata["functions"] = kept
        metadata["function_count"] = length(kept)
    end

    globals = get(metadata, "globals", nothing)
    gdropped = 0
    if globals isa Dict
        for k in collect(keys(globals))
            # The key is the symbol; a C++ global also answers to its
            # qualified name (`cfg::depth`).
            g = globals[k]
            q = g isa AbstractDict && !isempty(String(something(get(g, "scope", ""), ""))) &&
                get(g, "name", nothing) isa AbstractString ? string(g["scope"], "::", g["name"]) : nothing
            if _matches(k) || _matches(q)
                delete!(globals, k)
                gdropped += 1
            end
        end
    end

    # What the build's forced unit left out for a pattern: every spelling, so
    # no pattern's hit hides behind another's.
    for key in ("inline_constructors", "inline_methods")
        plan = get(metadata, key, nothing)
        plan isa AbstractDict || continue
        for s in get(plan, "skipped", Any[])
            s isa AbstractDict || continue
            foreach(_matches, get(s, "excluded", Any[]))
        end
    end

    unmatched = [p for p in patterns if hit[p] == 0]
    return (functions_dropped=fdropped, globals_dropped=gdropped, unmatched=unmatched)
end

"""
    _surface_type_keys(metadata) -> Set{String}

Every `struct_definitions` key REACHABLE from the wrap surface: each function's
return type, parameter types and receiver `class`, plus the type of every
global, then their members transitively.

Resolution is deliberately over-inclusive. A spelling is matched whole (`Ptr{X}`
is itself a key for some template spellings), in each of its undressed forms
(`_surface_core_spellings`: `const T&` and `T*` from a C++ signature,
`Ref{T}`/`Ptr{T}`/`NTuple{N, T}` from its Julia type, and `ns::T` as a method's
`class`, peeled down to the bare key `T`), AND every identifier token inside it
is tried, all of them bare and under the `__enum__` prefix the enum records use.
Over-inclusion costs a few unused structs in the module; under-inclusion drops
API silently, and only one of those is recoverable by the person reading the
generated source.

The undressing is what reaches a template-spelled record. A key keeps its
template arguments (`normal_distribution<double, policies::policy<…> >`), so no
identifier token equals it, and the one spelling that would, the signature's
`const normal_distribution<…>&` / `Ref{normal_distribution<…>}`, is never the
key whole. boostmath's five distributions, every `pdf`/`cdf` of which takes one
by `const&`, were dropped and emitted as empty structs (2026-10-25).

Seeding from `class` is not decorative: a C++ method records its receiver there
rather than as a parameter, so without it `std::vector<int>` is unreachable from
its own methods. Measured on the Hub — box2d3 41.8% -> 80.4% reachable, glfw
49.3% -> 90.4% — purely from adding that one seed.
"""
function _surface_type_keys(metadata::Dict{String,Any};
                            runtime_defined::Union{Set{String},Nothing}=nothing)::Set{String}
    return _surface_type_keys_impl(metadata, runtime_defined)
end


"""
    _surface_core_spellings(spelling) -> Vector{String}

The spelling and every form of it with one dress removed, repeated to a fixed
point: a Julia `Ptr{…}`/`Ref{…}`/`NTuple{N, …}` unwrapped, a C `const`/
`volatile`/`struct`/`class`/`union`/`enum` prefix cut, a trailing `*`, `&`,
`&&`, `const`, `volatile` or `[N]` cut, and a leading scope cut at depth 0 of
the template arguments (`_cpp_innermost_scope`, which keeps the `<…>`). The
input comes first. `const ns::T<ns::A>&` gives `ns::T<ns::A>&`, `ns::T<ns::A>`
and `T<ns::A>`, among others; the template argument's `ns::` is untouched,
because the key carries it.
"""
function _surface_core_spellings(spelling::AbstractString)::Vector{String}
    out = String[]
    seen = Set{String}()
    work = [String(strip(spelling))]
    while !isempty(work)
        t = pop!(work)
        (isempty(t) || t in seen) && continue
        push!(seen, t)
        push!(out, t)
        m = match(r"^(?:Ptr|Ref)\{(.*)\}$"s, t)
        m === nothing || push!(work, String(strip(m.captures[1])))
        m = match(r"^NTuple\{\s*\d+\s*,(.*)\}$"s, t)
        m === nothing || push!(work, String(strip(m.captures[1])))
        u = replace(t, r"^(?:const|volatile|struct|class|union|enum)\s+" => "")
        u = replace(u, r"(?:\s*(?:\*|&|\bconst|\bvolatile|\[\d*\]))+$" => "")
        u = String(strip(u))
        u == t || push!(work, u)
        inner = _cpp_innermost_scope(t)
        inner == t || push!(work, inner)
    end
    return out
end

function _surface_type_keys_impl(metadata::Dict{String,Any},
                                 runtime_defined::Union{Set{String},Nothing})::Set{String}
    structs = get(metadata, "struct_definitions", nothing)
    structs isa Dict || return Set{String}()
    keyset = Set{String}(string(k) for k in keys(structs))

    resolve = function (spelling)
        out = String[]
        spelling === nothing && return out
        s = string(spelling)
        isempty(s) && return out
        for c in _surface_core_spellings(s)
            c in keyset && push!(out, c)
            ("__enum__" * c) in keyset && push!(out, "__enum__" * c)
        end
        for m in eachmatch(r"[A-Za-z_][A-Za-z0-9_:]*", s)
            t = m.match
            t in keyset && push!(out, t)
            ("__enum__" * t) in keyset && push!(out, "__enum__" * t)
        end
        return out
    end

    seed = Set{String}()
    functions = get(metadata, "functions", nothing)
    if functions isa Vector
        for f in functions
            f isa Dict || continue
            rt = get(f, "return_type", nothing)
            if rt isa Dict
                for k in ("julia_type", "c_type"), r in resolve(get(rt, k, nothing))
                    push!(seed, r)
                end
            end
            params = get(f, "parameters", nothing)
            if params isa Vector
                for p in params
                    p isa Dict || continue
                    for k in ("julia_type", "c_type"), r in resolve(get(p, k, nothing))
                        push!(seed, r)
                    end
                end
            end
            for r in resolve(get(f, "class", nothing))
                push!(seed, r)
            end
        end
    end

    # Globals are a real part of the surface — box2d binds all 16 of its
    # `b2_defaultFilter`-style globals, and dropping `b2Filter` would break
    # them — but only when the loader can actually resolve the symbol.
    #
    # onednn records 332 globals and ZERO of them are in the .so's dynamic
    # symbol table: they are nGEN/gemmstone internals hidden by
    # -fvisibility=hidden. Seeding from those pulled 58 extra types into the
    # module, including the `Pipe` enum whose `const Integer = Pipe(3)` alias
    # is the `Base.Integer` shadowing failure. So this gate is not a tidiness
    # measure; it is what makes the filter fix that bug.
    #
    # `runtime_defined === nothing` means we could not look (no library on
    # disk, nm unavailable, PE without an export directory). Fail SAFE there by
    # seeding from every global — over-inclusion costs unused types, while
    # guessing "not bindable" would drop a type the wrapper still emits.
    globals = get(metadata, "globals", nothing)
    if globals isa Dict
        for (gname, g) in globals
            g isa Dict || continue
            if runtime_defined !== nothing && !(_global_runtime_symbol(gname, g) in runtime_defined)
                continue
            end
            for k in ("julia_type", "c_type", "type"), r in resolve(get(g, k, nothing))
                push!(seed, r)
            end
        end
    end

    reach = copy(seed)
    work = collect(seed)
    while !isempty(work)
        k = pop!(work)
        info = get(structs, k, nothing)
        info isa Dict || continue
        members = get(info, "members", nothing)
        members isa Vector || continue
        for mem in members
            mem isa Dict || continue
            for mk in ("julia_type", "c_type"), r in resolve(get(mem, mk, nothing))
                if !(r in reach)
                    push!(reach, r)
                    push!(work, r)
                end
            end
        end
    end
    return reach
end

"""
    _drop_unresolvable_globals!(metadata, runtime_defined) -> Int

Remove every global the loader cannot resolve, MUTATING `metadata` so neither
generator emits an accessor for it. Returns how many were dropped.

Unconditional, and not behind `surface_types_only`, because this is not a policy
choice about how much surface to expose: an accessor for a symbol absent from
the library's dynamic symbol table is a guaranteed failure at the call site.
onednn emitted 656 such functions — two thirds of its wrapper — failing two
different ways depending on whether the type survived alongside the name:

    PHILOX_M4x32_0()  ->  could not load symbol "PHILOX_M4x32_0"
    CatalogLMR()      ->  UndefVarError: array_gemmstone_kcatalog_Entry_2UL

Measured across the Hub, the packages this touches are the ones where it is
obviously right — llamacpp's 4099 ggml-vulkan shader byte arrays and onednn's
332 nGEN internals, none of which are in their `.so` at all — while box2d
(16/16), curl (95/95) and pcre2 (31/31) lose nothing.

Filtering happens in the METADATA rather than at the two emission sites
(GeneratorC.jl:1930, GeneratorCpp.jl:1790) on purpose: one guard both
generators sit behind cannot develop the disagreement that a duplicated gate
can, which is the phantom-`this` failure shape.

`runtime_defined === nothing` means the symbol table could not be read (PE
without an export directory, no library on disk, nm unavailable). That FAILS
SAFE by dropping nothing — a global wrongly kept is one broken accessor, a
global wrongly dropped is missing API.
"""
function _drop_unresolvable_globals!(metadata::Dict{String,Any},
                                     runtime_defined::Union{Set{String},Nothing})::Int
    runtime_defined === nothing && return 0
    globals = get(metadata, "globals", nothing)
    globals isa Dict || return 0
    dropped = 0
    for k in collect(keys(globals))
        if !(_global_runtime_symbol(k, globals[k]) in runtime_defined)
            delete!(globals, k)
            dropped += 1
        end
    end
    return dropped
end

"""
    _global_symbol(key, entry) -> String

The symbol the loader binds for a `globals` entry: its `symbol`
(`cfg::depth` is `_ZN3cfg5depthE`), else the key, which is the symbol in
metadata older than the field and the DWARF name of a C global.
"""
_global_symbol(key, entry) =
    (s = entry isa AbstractDict ? get(entry, "symbol", nothing) : nothing; s isa AbstractString ? String(s) : string(key))

"""
    _global_runtime_symbol(key, entry) -> String

The symbol a wrapper's accessors for a `globals` entry bind: a thread-local
global's accessor function (`tls_accessor`), else the variable's own symbol
(`_global_symbol`).
"""
_global_runtime_symbol(key, entry) =
    (a = entry isa AbstractDict ? get(entry, "tls_accessor", nothing) : nothing;
     a isa AbstractString ? String(a) : _global_symbol(key, entry))

"""
    _is_thread_local_global(entry) -> Bool

The build marked the global thread-local (`Compiler._thread_local_definitions`).
Metadata without the mark predates the question, and its globals keep the
`cglobal` accessors they always had.
"""
_is_thread_local_global(entry) = entry isa AbstractDict && get(entry, "thread_local", false) == true

"""
    _thread_local_global_chunk(value_name, ptr_name, label, julia_type, entry) -> String

The accessors of a thread-local global, for both generators. A thread-local
variable has one instance per thread, and `cglobal` resolves once, in the
thread that calls first, so every other thread read and wrote that thread's
instance. These call the function the build compiled into the library
(`tls_accessor`), which returns the calling thread's instance, on every use.
`value_name === nothing` emits the pointer accessor alone (a type the module
cannot hold by value), typed `Ptr{Cvoid}`.

A global with no accessor (`tls_refused` says why: a static data member, a
build that compiled none) gets both names as refusals that say so, never a
`cglobal` that answers for another thread.
"""
function _thread_local_global_chunk(value_name::Union{Nothing,AbstractString}, ptr_name::AbstractString,
                                    label::AbstractString, julia_type::AbstractString,
                                    entry::AbstractDict)::String
    acc = get(entry, "tls_accessor", nothing)
    if !(acc isa AbstractString)
        reason = String(something(get(entry, "tls_refused", nothing), "no accessor was compiled for it"))
        msg = "RepliBuild: `$label` is a thread-local global, one instance per thread, and the wrapper " *
              "has no way to reach the calling thread's: $reason."
        out = ""
        for n in (value_name === nothing ? (ptr_name,) : (value_name, ptr_name))
            out *= """
            \"""
                $(n)()

            Not callable: `$label` is thread-local and has no accessor ($reason).
            \"""
            function $(n)()
                Base.error($(repr(msg)))
            end

            """
        end
        return out
    end
    acc_expr = Base.isidentifier(acc) ? ":$acc" : "Symbol($(repr(acc)))"
    ptr_t = value_name === nothing ? "Ptr{Cvoid}" : "Ptr{$julia_type}"
    out = ""
    if value_name !== nothing
        out *= """
        \"""
            $(value_name)()

        Value of thread-local global `$label` in the calling thread: each thread
        has its own instance.
        \"""
        function $(value_name)()::$julia_type
            return unsafe_load(ccall(($acc_expr, LIBRARY_PATH), $ptr_t, ()))
        end

        """
    end
    out *= """
    \"""
        $(ptr_name)()

    Pointer to the calling thread's instance of thread-local global `$label`.
    Valid only on the thread that called: every other thread has an instance
    of its own, and a task can move to another thread wherever it yields, so
    use the pointer before the task yields.
    \"""
    function $(ptr_name)()::$ptr_t
        return ccall(($acc_expr, LIBRARY_PATH), $ptr_t, ())
    end

    """
    return out
end

"""
    _drop_coroutine_frames!(metadata) -> Vector{String}

Remove from `struct_definitions` every C++20 coroutine frame and every record
declared inside one, and return their keys, sorted. The build leaves them out
since 2026-12-12 (`Compiler._compiler_made_record`, from the DWARF: the name
LLVM writes and every member artificial); metadata built before has them, and
each was an exported Julia struct nothing can construct or pass. Here only the
name is left to read, and only the compiler's own spelling is taken: a key
ending in `.coro_frame_ty` (a `.` is in no C or C++ identifier), a key scoped
under one (`<frame>::struct_…`, the scope split), or one whose every recorded
scope is a frame (`struct_mini__lazy_int__promise_type`, a copy of the promise:
the same name at namespace scope stays).
"""
function _drop_coroutine_frames!(metadata::Dict{String,Any})::Vector{String}
    sd = get(metadata, "struct_definitions", nothing)
    sd isa AbstractDict || return String[]
    frame(s) = occursin(r"\.coro_frame_ty(::|$)", String(s))
    dropped = String[]
    for k in collect(keys(sd))
        d = sd[k]
        scopes = d isa AbstractDict ? get(d, "scopes", nothing) : nothing
        if frame(k) || (scopes isa AbstractVector && !isempty(scopes) && all(frame, scopes))
            delete!(sd, k)
            push!(dropped, String(k))
        end
    end
    return sort!(dropped)
end

"""
    _drop_nonpublic_globals!(metadata) -> Int

Remove every private or protected static data member from `globals` and
return how many: the class keeps it to itself, and an accessor would hand it
out. The parser records the access as written or, undeclared, as the
record's default (`Compiler._library_variables`); an entry without
`accessibility` is public, as every global of older metadata is.
"""
function _drop_nonpublic_globals!(metadata::Dict{String,Any})::Int
    globals = get(metadata, "globals", nothing)
    globals isa Dict || return 0
    dropped = 0
    for k in collect(keys(globals))
        g = globals[k]
        if g isa AbstractDict && get(g, "accessibility", "public") in ("private", "protected")
            delete!(globals, k)
            dropped += 1
        end
    end
    return dropped
end

"""
    _apply_surface_type_filter!(metadata, extra_patterns) -> NamedTuple

Reduce `struct_definitions` to the wrap surface, MUTATING `metadata` in place so
every downstream consumer sees the same type set.

`extra_patterns` are globs for types to keep regardless. They exist for the class
reachability structurally cannot see: a struct a callback receives only as
`void *` is named by no signature (a callback's own parameter types are reached
through its `function_ptr(R; P1, P2)*`), and a function returning plain `int`
never names its error enum. md4c is both at once: every SAX callback gets its
`MD_*_DETAIL` struct as `void *`.

Returns `(kept, dropped, unmatched)`. `unmatched` is the caller's problem to
report, same contract as `_apply_symbol_filter!`.
"""
function _apply_surface_type_filter!(metadata::Dict{String,Any}, extra_patterns::Vector{String};
                                     runtime_defined::Union{Set{String},Nothing}=nothing)
    structs = get(metadata, "struct_definitions", nothing)
    structs isa Dict || return (kept=0, dropped=0, unmatched=String[])

    reach = _surface_type_keys(metadata; runtime_defined=runtime_defined)
    (matches, hit) = _glob_matcher(extra_patterns)

    dropped = 0
    for k in collect(keys(structs))
        ks = string(k)
        # An extra pattern is matched against the key as written AND against the
        # bare name, so `MD_*_DETAIL` catches an enum recorded as
        # `__enum__MD_..._DETAIL` without the author needing to know the prefix.
        bare = startswith(ks, "__enum__") ? ks[9:end] : ks
        # Every key is matched, reachable or not: `matches` is also the hit
        # counter, and a pattern naming a type the walk already reaches used to
        # be skipped by the `&&` below, read as "matched nothing", and fail the
        # wrap (Boost.Filesystem's `copy_options`, reached once the keep file
        # compiled `copy(path, path, copy_options)`, 2026-10-31).
        m_key = matches(ks)
        m_bare = matches(bare)
        if !(ks in reach) && !m_key && !m_bare
            delete!(structs, k)
            dropped += 1
        end
    end

    unmatched = [p for p in extra_patterns if hit[p] == 0]
    return (kept=length(structs), dropped=dropped, unmatched=unmatched)
end

"""
    _exported_names(module_body) -> Vector{String}

Every name the emitted module body EXPORTS, read off the parsed source.

The other half of `_defined_names`: together they let a guard compare the two
lists the generator is supposed to keep in agreement, without consulting either
of the bookkeeping structures that produced them.
"""
function _exported_names(module_body::AbstractString)::Vector{String}
    out = String[]
    ex = try
        Meta.parseall(module_body)
    catch
        return out
    end
    _collect_exports!(out, ex)
    return unique!(out)
end

function _collect_exports!(out::Vector{String}, ex)
    ex isa Expr || return out
    if ex.head === :export
        for a in ex.args
            n = _bound_name(a); n === nothing || push!(out, n)
        end
    elseif ex.head === :toplevel || ex.head === :module || ex.head === :block
        for a in ex.args; _collect_exports!(out, a); end
    end
    return out
end

"""
    _export_statement(all_exports, module_body="") -> String

The module's `export` line: names the body does not define are dropped, and
Base/Core-shadowing names are withheld.

Withheld names are still DEFINED and reachable as `Mod.name` — that drops them
from `export` only, so the library keeps its full API while `using` stops being
a hazard. That is the right trade because the collision is silent for the
consumer and the workaround (`Mod.name`) is both obvious and already what
careful callers do.

Dropped names are different: exporting a name the module never binds is a
promise it cannot keep. `using` still succeeds (Julia does not check export
targets at load), so it stays invisible until someone reaches the name — or
until a doc generator, an introspection pass, or plain REPL tab-completion
walks `names(Mod)` and hits `UndefVarError` on a name Julia itself suggested.

Measured across the Hub before this filter existed: **102 undefined exports in
5 of 18 packages** (sqlite 64, llamacpp 22, lua 12, miniaudio 2, zlib 2), from
two derivations that had drifted apart:
  - union accessors screened out of the DEFINITIONS but left in the export list
  - enum members exported under their raw C spelling while `@enum` binds the
    sanitized one (`__RLIMIT_NICE` vs `_RLIMIT_NICE`, `COPY_` vs `COPY`,
    `ma_dr_wav__…` vs `ma_dr_wav_…` — leading, trailing and interior
    underscore transforms, all the same class)

Emitted as one derivation because all three generators (C, C++, basic) built
this line themselves, which is exactly how the struct-filler bug shipped in
triplicate.
"""
function _export_statement(all_exports, module_body::AbstractString = "")::String
    names_vec = unique(String.(collect(all_exports)))
    isempty(names_vec) && return ""

    if !isempty(module_body)
        defined = _defined_names(module_body)
        if !isempty(defined)      # empty ⇒ unparseable; leave the list alone
            dropped = sort!(filter(n -> !(n in defined), names_vec))
            if !isempty(dropped)
                @info "wrap: $(length(dropped)) name(s) dropped from `export` — the " *
                      "module never binds them, so `using` would offer a name that " *
                      "raises UndefVarError: " * join(first(dropped, 12), ", ") *
                      (length(dropped) > 12 ? " … (+$(length(dropped) - 12) more)" : "")
                names_vec = filter(n -> n in defined, names_vec)
                isempty(names_vec) && return ""
            end
        end
    end

    withheld = _base_shadowing(names_vec)
    isempty(withheld) && return "export " * join(names_vec, ", ") * "\n\n"

    keep = filter(n -> !(n in Set(withheld)), names_vec)
    @info "wrap: $(length(withheld)) name(s) withheld from `export` — they would " *
          "shadow a Base/Core binding in any module that `using`s this wrapper. " *
          "Still reachable as <Module>.<name>: " * join(withheld, ", ")

    banner = """
    # ── Withheld from `export` ───────────────────────────────────────────────
    # These $(length(withheld)) name(s) are DEFINED by this module but not exported: each
    # collides with a Base/Core export, and `using` this module would shadow it
    # in the caller's namespace — silently, since the happy path never touches
    # the shadowed binding. Reach them explicitly:  <Module>.$(first(withheld))
    #   $(join(withheld, ", "))
    """
    return banner * "export " * join(keep, ", ") * "\n\n"
end

# Built-in Julia types that never need forward declaration
const _JULIA_BUILTIN_TYPES = Set([
    "Cvoid", "Cint", "Cuint", "Clong", "Culong", "Cshort", "Cushort",
    "Cchar", "Cuchar", "Cfloat", "Cdouble", "Bool", "UInt8", "Int8",
    "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64", "Csize_t",
    "Clonglong", "Culonglong", "Cptrdiff_t", "Cssize_t", "Cwchar_t",
    "Cstring", "Float32", "Float64", "Any", "Nothing", "Cintptr_t", "Cuintptr_t",
    "Int128", "UInt128", "ComplexF32", "ComplexF64",
])

# Type constructors that legitimately appear in a ccall type position but are
# never *defined* by a generated wrapper.
const _JULIA_TYPE_CTORS = Set([
    "Ptr", "Ref", "NTuple", "Tuple", "Union", "Vararg", "String", "Symbol",
])

"""
    _assert_no_bound_name_rejected(rejected, what)

Refuse to drop generated code because of a name that is already BOUND.

Every "is this type declared?" screen in the generators works by regex-scraping
names out of emitted source and testing them against the set of names the
module binds. That test answers the right question only for names that
*identify a type*; a scrape that also picks up a type CONSTRUCTOR asks it of
`Ptr`, which no wrapper defines and every module has — so the screen rejects on
a name that was never in doubt.

That is not hypothetical: the union-accessor filter's `::([A-Za-z_]\\w*)` regex
captures `Ptr` from `::Ptr{Cvoid}`, and screening it dropped **every**
pointer-typed union accessor in the Hub regardless of its pointee — 76 of them,
all fully resolvable (sqlite's `p4union` kept 1 member of 16, lua's `Value` 3 of
6). The drop is silent by construction: the accessor is simply absent, so the
only symptom is a union you cannot read a pointer out of, and nothing
distinguishes that from a member the generator was right to skip.

So the rejects themselves get screened. A name bound in `Base`/`Core` resolves
inside the generated module (which does `using Base`) and therefore CANNOT be
the undeclared-type case these filters exist to catch. Two ways to get here,
both needing a human: a constructor missing from `_JULIA_TYPE_CTORS`, or a
wrapper type genuinely colliding with a `Base` name — where silently keeping the
accessor would bind `Base`'s type and misread the member's bytes. Hard error,
because both are wrong answers, not risky ones.
"""
function _assert_no_bound_name_rejected(rejected, what::AbstractString)
    bound = sort!(collect(Set(String(n) for n in rejected
                              if isdefined(Base, Symbol(n)) || isdefined(Core, Symbol(n)))))
    isempty(bound) && return nothing
    Base.error("""
        $what rejected on $(length(bound)) name(s) that are already bound: $(join(bound, ", "))

        These screens drop code that names a type the module never binds. A name
        bound in Base/Core always resolves inside the generated module, so it can
        never be that case — the screen is answering the wrong question about it.

        Either it is a type constructor (add it to `_JULIA_TYPE_CTORS` in
        Wrapper/Utils.jl), or a wrapper type collides with a Base name and needs a
        deliberate decision — keeping it would silently bind Base's type.
        """)
end

"""
    _enumerator_value(value, underlying) -> value

An enumerator's value as its enum's underlying type holds it, from the value
the metadata read gave. `underlying` is the enum's `julia_type` (`"UInt64"`,
`"Culong"`, `"Cint"`), the type the wrapper gives the enum. Both generators
read every DWARF enumerator through this.

The build writes `0xffff000000000000` as `18446462598732840960`, and the read
is lossy on one of the two JSON majors `Project.toml` allows: JSON 1.x returns
a `BigInt`, JSON 0.21 an `Int64` that wrapped to `-281474976710656`. The
wrapper then bound `Status(-281474976710656)` on an `OpenEnum{UInt64}`, an
`InexactError` at load, and a flag set whose top bit is 63 stopped being a
flag set, since a negative member refuses the bitflag test (2026-11-17, Jolt's
`EIterationStatus : uint64`).

The wrap is exact to undo here, where the underlying type is known: an
unsigned 64-bit enum has no negative value, and an `Int64` that wrapped is the
original value modulo 2^64. So a negative value of an 8-byte unsigned enum is
that value plus 2^64. Nothing else is touched: a signed enum's negative
enumerator is a real value, and only a 64-bit unsigned enum has values the
read can lose (a narrower enum's negative value under an unsigned type is some
other producer's error and still fails at load, loudly).

A value beyond `Int64` comes back as `Int128` under both majors, so the
generators see one type whichever JSON read the file.
"""
function _enumerator_value(value, underlying::AbstractString)
    value isa Integer || return value
    value isa Bool && return value
    T = try getfield(Base, Symbol(underlying)) catch; nothing end
    v = value
    if v < 0 && T isa DataType && T <: Unsigned && isprimitivetype(T) && sizeof(T) == 8 &&
       v >= typemin(Int64)
        v = Int128(v) + (Int128(1) << 64)
    end
    typemin(Int64) <= v <= typemax(Int64) && return Int64(v)
    typemin(Int128) <= v <= typemax(Int128) && return Int128(v)
    return v
end

"""
    _is_bitflag_enum(values) -> Bool

Whether a C enum's enumerators are a BITMASK rather than an enumeration.

C spells two different things with one keyword. `enum { RED, GREEN, BLUE }` is
a closed set of alternatives and is exactly a Julia `@enum`. `enum { NULLTERM =
1<<0, STABLE = 1<<1, COMPOSE = 1<<3 }` is an ALGEBRA: callers OR members
together and pass a value that is not itself a member. A Julia `@enum` rejects
such a value — `utf8proc_option_t(NULLTERM|STABLE|COMPOSE) == 11` throws — so
the library's own documented calling convention cannot be expressed at all.
See `packages/utf8proc/GENERATOR-enum-bitflags.md` in the Hub.

Deliberately conservative. A false positive costs a real enumeration its named
printing and its distinct type, silently; a false negative just leaves today's
behaviour. So all of these must hold:

  * **at least three distinct single-bit members.** Two is not enough: `{0,1,2}`
    is the most common ordinary enum shape there is, and it satisfies every
    other rule here.
  * **no contiguous runs.** `{0,1,2,3}` passes the bit tests (`3 == 1|2`) and is
    plainly a sequence. `{1,2,4,8}` is not contiguous, and no real mask is.
  * **no more values that are several bits than values that are one.** A run
    with one reserved value past a gap is not contiguous (abseil's
    `StatusCode`: `0..16` and `20`) and passes every other test; twelve of its
    values are neither zero nor a single bit, against five single bits. No
    mask of the Hub names more combinations than flags (measured 2026-12-12
    over every DWARF enum of its metadata and every bitmask its wrappers emit:
    this flips none of them).
  * **every value must be spelled in declared bits.** A member using a bit that
    no single-bit member declares means the enum is carrying a number, not a
    mask, so leave it alone.
  * **no negatives.** A negative enumerator means the underlying type is signed
    and being used arithmetically.
  * **the declared bits must be dense.** A mask allocates consecutive bit
    positions; an enumeration that merely happens to land on powers of two does
    not. Measured over the Hub, this is the rule that matters: it is the only
    one that rejects libstdc++'s `_Ios_Seekdir` (`{0,1,2,65536}` — `beg`, `cur`,
    `end` and a sentinel), which passes every other test with bits 0, 1 and 16.

`{1,2,4,7}` is accepted — 7 is an all-bits-set member, which real flag enums
carry. `{1,2,4,100}` is refused, because bit 6 belongs to nothing. Flags that
start high are fine (`ImGuiTabBarFlagsPrivate` occupies bits 20–22); it is the
GAPS that disqualify, not the offset.
"""
function _is_bitflag_enum(values)::Bool
    # Int128: an enumerator of a 64-bit unsigned enum can exceed typemax(Int64)
    # (Jolt's `EIterationStatus : uint64` has `0xffff000000000000`), and the
    # test must answer for it, never throw: `Int64(v)` ended the whole wrap.
    vals = Int128[]
    for v in values
        v isa Integer || return false
        (typemin(Int128) <= v <= typemax(Int128)) || return false
        push!(vals, Int128(v))
    end
    uniq = sort!(unique(vals))
    length(uniq) >= 3 || return false
    any(<(0), uniq) && return false

    # A contiguous run is an enumeration whatever its values look like.
    uniq[end] - uniq[1] + 1 == length(uniq) && return false

    singles = filter(v -> v > 0 && count_ones(v) == 1, uniq)
    length(singles) >= 3 || return false

    # A mask names its bits and some of their unions; an enumeration that
    # counts past a gap names mostly values that are neither (abseil's
    # `StatusCode`, 0..16 and a reserved 20: five single bits, twelve others).
    composites = count(v -> v > 0 && count_ones(v) > 1, uniq)
    composites > length(singles) && return false

    mask = reduce(|, singles; init=Int128(0))
    all(v -> v & ~mask == 0, uniq) || return false

    # Declared bits must be dense: at least half the positions between the
    # lowest and highest single-bit member are themselves members.
    bitpos = sort!([trailing_zeros(v) for v in singles])
    2 * length(bitpos) >= (bitpos[end] - bitpos[1] + 1) || return false

    return true
end

"""
    _bitflag_enum_chunk(enum_name, underlying, members) -> String

Emit a bitflag enum as an integer alias plus named constants.

`members` are `name => value` pairs ALREADY sanitized and keyword-escaped by
the caller, because the two generators sanitize differently and the emitted
spelling has to be theirs.

The alias is the whole point: the members are ordinary integers, so `|`, `&`
and `~` are Julia's own and any value the C API accepts can be constructed.
Nothing else in the pipeline needs to know — `Ptr{<name>}` in a blob-struct
accessor resolves through the alias, a `ccall` argument typed `<name>` resolves
to the integer, `_defined_type_names` already matches `const X =`, and
`_collect_defined!` descends `:const`. That is why this shape was chosen over
keeping `@enum` and widening the call sites.

Duplicate VALUES need no special handling here (unlike `@enum`, which rejects
them) — only duplicate names, which would be a repeated `const` binding.

The cost, accepted: members print as integers rather than by name, and two
bitflag enums over the same underlying type are the same Julia type.
"""
function _bitflag_enum_chunk(enum_name::AbstractString, underlying::AbstractString,
                             members)::String
    io = IOBuffer()
    println(io, "# Bitflag enum: $enum_name — members OR together, so this is an")
    println(io, "# integer alias rather than an `@enum` (which would reject the result).")
    println(io, "const $enum_name = $underlying")
    seen = Set{String}()
    for (name, value) in members
        n = String(name)
        n in seen && continue
        push!(seen, n)
        println(io, "const $n = $enum_name($value)")
    end
    println(io)
    return String(take!(io))
end

"""
    _open_enum_chunk(enum_name, underlying, bound, members) -> String

Emit a C enum that is not a bitmask as a `RepliBuild.OpenEnums.OpenEnum`: a
`primitive type` the width of `underlying`, its `enumerators` table, and one
`const` per enumerator.

It replaced `@enum`, which accepts declared values only. A C enum is an integer
type with named constants, and APIs pass values between or beyond the declared
ones: libvterm's `VTERM_KEY_FUNCTION(n)` is `VTERM_KEY_FUNCTION_0 + n`, so
`VTermKey(257)` (F1) was an `ArgumentError` and a terminal on the wrapper could
not send function keys (2026-11-08). The type subtypes `Base.Enum`, so integer
conversion, `ccall` passing and printing a declared value are what `@enum`
gave; the constructor takes any value of `underlying`.

`bound` are the members' names as bound (unescaped), for the table;
`members` are `escaped name => value`, for the `const`s. Duplicate values are
two constants of one value, and the table's first name is the one printed.
"""
function _open_enum_chunk(enum_name::AbstractString, underlying::AbstractString,
                          bound::AbstractVector, members)::String
    T = try getfield(Base, Symbol(underlying)) catch; nothing end
    bits = T isa DataType && isprimitivetype(T) ? string(8 * sizeof(T)) : "8 * sizeof($underlying)"
    io = IOBuffer()
    println(io, "primitive type $enum_name <: RepliBuild.OpenEnums.OpenEnum{$underlying} $bits end")
    println(io, "RepliBuild.OpenEnums.enumerators(::Type{$enum_name}) = (")
    for (b, (_, value)) in zip(bound, members)
        println(io, "    ", repr(Symbol(b)), " => ", value, ",")
    end
    println(io, ")")
    for (name, value) in members
        println(io, "const $name = $enum_name($value)")
    end
    println(io)
    return String(take!(io))
end

# =============================================================================
# Enumerators: one name derivation, one collision rule, one renderer
# =============================================================================

"""
    _enumerator_julia_name(raw, enum_name, sanitize; collides=false) -> String

The Julia name an enumerator spelled `raw` (its DWARF or header name) is bound
under, in the `@enum`, in a bitflag enum's `const`, and on the `export` line.
This is the ONE derivation; `sanitize` is the generator's type-name sanitizer
(`_sanitize_c_type_name` or `_sanitize_cpp_type_name`), because the two
generators spell identifiers differently and the enumerator must match the
field and parameter spellings of its own wrapper.

Before this existed the `@enum` emitters sanitized and the export list did
not. Boost.JSON spells `kind::bool_` and `kind::double_` with a trailing
underscore (C++ keywords), the sanitizer strips it, and the wrap reported
"4 name(s) dropped from `export` — the module never binds them: bool_, double_,
false_, true_" (2026-11-01).

`collides` is the collision rule's verdict (`_render_enum_chunks`): the
enumerator's sanitized name is also a top-level name the same wrapper emits
(a record, a function, a global, an enum type, or an enumerator of ANOTHER
enum), so it is bound as `<enum>_<name>`, the way C++ spells `kind::object`.
Nothing moves when nothing collides: consumers call these names. The keyword
escape (`var"…"`) comes last, so a prefixed name is never escaped.
"""
function _enumerator_julia_name(raw::AbstractString, enum_name::AbstractString, sanitize;
                                collides::Bool = false)::String
    base = String(sanitize(String(raw)))
    return _escape_keyword(collides ? "$(enum_name)_$(base)" : base)
end

"""
    _PendingEnum

One enum a generator has decided to emit, held back until every other
top-level name of the wrapper is known, so the collision rule can run over the
whole module (`_render_enum_chunks`). `members` are `base => value` pairs where
`base` is the sanitized enumerator name BEFORE keyword escaping and before any
collision prefix, deduplicated, in declaration order. `comment` is the line
above the `@enum` (`C++ enum: kind (underlying type: unsigned char)`).
"""
struct _PendingEnum
    name::String                        # the Julia type name as emitted
    comment::String
    julia_underlying::String
    members::Vector{Pair{String,Any}}
end

"""
    _PendingEnumAlias

An enum whose member set another enum already emitted, bound as `const name =
canonical` (see the across-enum dedup in either generator). `text` is the
chunk, verbatim; it binds only the type name, so it needs no collision pass,
and its members are the canonical's.
"""
struct _PendingEnumAlias
    name::String
    canonical::String
    text::String
end

# Shared by the enum-section chunk list: a `String` is emitted as written (the
# section banners, an alias), the two records above go through the renderer.
const _EnumChunk = Union{String,_PendingEnum,_PendingEnumAlias}

_pending_enum_type_names(chunks)::Set{String} =
    Set{String}(c.name for c in chunks if !(c isa String))

"""
    _toplevel_names(module_text) -> Dict{String,Symbol}

Every name `module_text` binds at top level, with the kind it is bound as,
read off the parsed text (`_defined_bindings`). A name bound as a type and as
its constructor is reported as the type: that is what an enumerator of the
same name collides with. The input is the wrapper WITHOUT its enum section,
header to footer, so the set is what the enumerators must not rebind.
"""
function _toplevel_names(module_text::AbstractString)::Dict{String,Symbol}
    taken = Dict{String,Symbol}()
    for (n, kind, _) in _defined_bindings(module_text)
        prev = get(taken, n, nothing)
        if prev === nothing || (prev === :function && kind !== :function)
            taken[n] = kind
        end
    end
    return taken
end

_describe_binding(kind::Symbol) =
    kind === :struct ? "a struct" :
    kind === :function ? "a function" :
    kind === :const ? "a constant" :
    kind === :global ? "a global" :
    kind === :enum ? "an enum type" :
    kind === :enumerator ? "an enumerator" :
    "a type"

"""
    _render_enum_chunks(chunks, taken) -> (Vector{String}, Dict{String,Vector{String}})

Render the enum section from its pending list, applying the collision rule.

A C++ scoped enum's enumerators are emitted at module scope by `@enum`, where
Julia 1.12+ lets a later `struct` of the same bare name replace them silently.
Boost.JSON's `enum class kind { null, bool_, …, string, array, object }` is
followed by the records `string`, `array` and `object`, so `BoostJson.object`
was the struct and `kind::object` was reachable only as `kind(7)`; a consumer
comparing `value_kind(v) == BoostJson.object` compared an enum against a type
(2026-11-01). Two enums sharing an enumerator (`kind::null`, `literals::null`)
are the same defect from the other side: the later `@enum` rebinds the name.

The rule, deterministic and total: an enumerator whose sanitized name is also
in `taken` (every other top-level name of the wrapper), is an enum type's
name, or is an enumerator of another emitted enum is bound as
`<enum>_<name>` (`kind_object`), as C++ spells it; both enums move when two
share a member, since the bare name belongs to neither. Should the prefixed
name itself be taken, underscores are appended until it is free. A comment
above the `@enum` names each collision. An enumerator that collides with
nothing keeps its name, byte for byte: consumers call those.

`taken` is `_toplevel_names` of the wrapper without its enum section. Returns
the rendered chunks and, per emitted enum (aliases included, as their
canonical's), the final member names as BOUND, unescaped, which is what the
export list carries. `_assert_no_duplicate_toplevel_names` checks the result
on the written text, so a collision this rule misses is refused, never
redefined.

`fresh` names the enums this wrapper emits only because the build split a bare
name by scope (`_split_new_enum_names`: ROOT's `TObject::EStatusBits`, which
the old rule never emitted). An enumerator such an enum shares with exactly
one enum that is not fresh stays that enum's, bare, as it was before the split
(`ROOT::EObjBits`' `kCanDelete`); only the fresh ones are prefixed. Owners all
fresh, or several not fresh, follow the rule above.
"""
function _render_enum_chunks(chunks::AbstractVector, taken::Dict{String,Symbol};
                             fresh::AbstractSet = Set{String}())
    enum_types = _pending_enum_type_names(chunks)
    owners = Dict{String,Vector{String}}()
    for c in chunks
        c isa _PendingEnum || continue
        for (base, _) in c.members
            push!(get!(owners, base, String[]), c.name)
        end
    end
    # The name screen's answer for an enumerator no binding of this wrapper
    # collides with (NameScreen.jl): a name Julia or the wrapper's own text
    # already uses is prefixed like a collision. Asked once per name.
    screened = Dict{String,Union{Nothing,Symbol}}()
    # Owners of one enumerator: it is bare for none of them, except where one
    # owner is not `fresh` and every other is: that one keeps it.
    function shared_with_others(base, ename)
        own = owners[base]
        length(own) > 1 || return false
        old = filter(o -> !(o in fresh), own)
        return !(length(old) == 1 && old[1] == ename)
    end
    bound_elsewhere(base, ename) = haskey(taken, base) || base in enum_types || shared_with_others(base, ename)
    collides(base, ename) = bound_elsewhere(base, ename) ||
                            get!(() -> _screen_enumerator(base), screened, base) !== nothing

    # Names the module ends up holding besides the renamed enumerators, so a
    # prefixed name can be checked against them before it is assigned.
    used = Set{String}(keys(taken))
    union!(used, enum_types)
    for c in chunks
        c isa _PendingEnum || continue
        for (base, _) in c.members
            collides(base, c.name) || push!(used, base)
        end
    end

    function note(base, enum_name)
        why = get(screened, base, nothing)
        why === nothing || return "# $(_screen_why(why, base)); "
        parts = String[]
        haskey(taken, base) && push!(parts, _describe_binding(taken[base]) * " this module defines")
        base in enum_types && push!(parts, "the enum type `$base`")
        others = filter(!=(enum_name), owners[base])
        isempty(others) || push!(parts, "an enumerator of " * join(("`$o`" for o in others), ", "))
        return "# `$base` also names " * join(parts, " and ") * "; "
    end

    out = String[]
    finals = Dict{String,Vector{String}}()
    for c in chunks
        if c isa String
            push!(out, c)
            continue
        elseif c isa _PendingEnumAlias
            push!(out, c.text)
            finals[c.name] = get(finals, c.canonical, String[])
            continue
        end

        bound = String[]
        members = Pair{String,Any}[]
        notes = String[]
        for (base, value) in c.members
            if collides(base, c.name)
                final = "$(c.name)_$(base)"
                while final in used
                    final *= "_"
                end
                push!(used, final)
                push!(notes, note(base, c.name) * "the enumerator is `$final`.")
                why = get(screened, base, nothing)
                why === nothing || _screen_note_enumerator!(base, final, why, c.name)
            else
                final = base
            end
            push!(bound, final)
            push!(members, _escape_keyword(final) => value)
        end
        finals[c.name] = bound

        io = IOBuffer()
        if _is_bitflag_enum(last.(members))
            foreach(n -> println(io, n), notes)
            print(io, _bitflag_enum_chunk(c.name, c.julia_underlying, members))
        else
            println(io, "# ", c.comment)
            foreach(n -> println(io, n), notes)
            print(io, _open_enum_chunk(c.name, c.julia_underlying, bound, members))
        end
        push!(out, String(take!(io)))
    end
    return (out, finals)
end

"""
    _anon_enum_constants_chunk(constants, taken, chunks, finals, sanitize; also) -> String

Bind the constants of a library's anonymous enums (`enum { A, B = 4 };`,
`ClangJLBridge`'s `anon_enum_constants`, in declaration order) as
`const A = Cint(0)`: a `Cint`, the type C gives an enumeration constant,
unless a value of the enum does not fit one, which keeps the integer type the
compiler gives the enum (2026-12-06; the type is the walk's answer). Clang spells such an enum `(unnamed enum at …)`, the walk
skipped it, and libvterm's 17 `VTERM_PROP_*`, `VTERM_UNDERLINE_*` and
`VTERM_BASELINE_*` constants, which give its fields and properties their
meaning, were bound nowhere.

Rendered after the enum section, against everything the module binds by
then: `taken` (the rest of its text), the enum types, every enumerator as
bound (`finals`, from `_render_enum_chunks`), and `also`. A constant whose
name is taken is left out, never moved and never rebinding anything, so a
named enum's member keeps its name; one an emitted enum already binds with
the same value is that constant, and is said so. A name the screen refuses
(`_screen_enumerator`) is left out too, since an anonymous constant has no
enum name to be prefixed with. Each one left out is named in the wrap
report. Returns `""` when there is nothing to bind.

A constant of an unnamed enum declared inside a class (a 4-tuple whose last
element is the class's key, `_class_anon_enum_constants`) is bound as
`<Class>_<name>`, as C++ spells it `Class::name`, always, under the same rule
for a taken name; and as `<name>` too only where every class constant of that
name in the library has one value. Two classes that give one name different
values give it to neither (no silent pick between two C++ constants): each is
reached through its class (`TObject_kIsOnHeap`).
"""
function _anon_enum_constants_chunk(constants, taken::AbstractDict, chunks, finals::AbstractDict,
                                    sanitize; also = ())::String
    isempty(constants) && return ""
    # Each enumerator as bound, with its enum and value.
    enumerator_of = Dict{String,Tuple{String,Any}}()
    for c in chunks
        c isa _PendingEnum || continue
        names = get(finals, c.name, String[])
        for (i, (_, v)) in enumerate(c.members)
            i <= length(names) && (enumerator_of[names[i]] = (c.name, v))
        end
    end
    bound = Set{String}(String.(keys(taken)))
    union!(bound, _pending_enum_type_names(chunks))
    union!(bound, String.(also))
    lines = String[]
    notes = String[]
    mine = Dict{String,Any}()          # the constants bound here, by name
    # The values each class constant's name has across the library's classes.
    class_values = Dict{String,Set{Any}}()
    for c in constants
        length(c) >= 4 && push!(get!(() -> Set{Any}(), class_values, String(sanitize(String(c[1])))), c[3])
    end
    for c in constants
        (name, jt, value) = (c[1], c[2], c[3])
        raw = String(name)
        n = String(sanitize(raw))
        if length(c) >= 4
            # `Class::name`: under the class's name, always.
            q = String(sanitize(String(c[4]))) * "_" * n
            if q in bound
                what = haskey(taken, q) ? _describe_binding(taken[q]) * " this module defines" : "an enum type"
                push!(notes, "`$(c[4])::$raw` is left out as `$q`: $what has the name")
            else
                push!(bound, q)
                push!(lines, "const $q = $jt($value)")
            end
            if length(class_values[n]) > 1
                push!(notes, "`$raw` names constants of several classes with different values; " *
                             "each is bound only under its class (`$q`)")
                continue
            end
        end
        if haskey(enumerator_of, n)
            (enum, v) = enumerator_of[n]
            push!(notes, v == value ? "`$raw` is bound already, as an enumerator of `$enum`" :
                                      "`$raw` (= $value) is left out: an enumerator of `$enum` (= $v) has the name")
            continue
        end
        # Two anonymous enums with a constant of one name (two classes'): the
        # first binds it; the same value again is that constant, another is
        # left out like any taken name.
        if haskey(mine, n)
            mine[n] == value || push!(notes, "`$raw` (= $value) is left out: another anonymous enum's " *
                                             "constant (= $(mine[n])) has the name")
            continue
        end
        if n in bound
            what = haskey(taken, n) ? _describe_binding(taken[n]) * " this module defines" : "an enum type"
            push!(notes, "`$raw` is left out: $what has the name")
            continue
        end
        why = _screen_enumerator(n)
        if why !== nothing
            push!(notes, "`$raw` is left out: $(_screen_why(why, n))")
            continue
        end
        push!(bound, n)
        mine[n] = value
        push!(lines, "const $n = $jt($value)")
    end
    isempty(notes) ||
        @info "wrap: $(length(lines)) constant(s) of anonymous enums bound, $(length(notes)) not: " *
              join(notes, "; ")
    isempty(lines) && return ""
    return """
    # =============================================================================
    # Constants of anonymous enums$(any(c -> length(c) >= 4, constants) ? "" : " (from headers)")
    # =============================================================================
    # `enum { A, B = 4 };` declares constants and no type. Each is a `Cint`,
    # as C gives them, unless a value of its enum does not fit one.

    $(join(lines, "\n"))

    """
end

"""
    _class_anon_enum_constants(dwarf_structs) -> Vector{Tuple{String,String,Int128,String}}

The constants of unnamed enums declared inside the library's records
(`Compiler._collect_class_anon_enum!`: `TObject`'s `kIsOnHeap`, `kZombie`, …),
as `(name, Julia type, value, record)`, records in sorted order and each
record's in declaration order. The header walk binds an unnamed enum's
constants only at namespace scope, so these were bound nowhere. GeneratorCpp
binds them after the header's (`_anon_enum_constants_chunk`): each as
`<Class>_<name>`, and as `<name>` where every class constant of that name has
one value; a taken name is left out and reported. An imported record's are its
owner's to bind.
"""
function _class_anon_enum_constants(dwarf_structs)::Vector{Tuple{String,String,Int128,String}}
    out = Tuple{String,String,Int128,String}[]
    for key in sort!(collect(String, keys(dwarf_structs)))
        info = dwarf_structs[key]
        (info isa AbstractDict && _emits_type(key, info)) || continue
        for r in get(info, "anon_enum_constants", ())
            (r isa AbstractVector && length(r) >= 3) || continue
            v = tryparse(Int128, string(r[3]))
            v === nothing && continue
            push!(out, (String(r[1]), String(r[2]), v, key))
        end
    end
    return out
end

"""
    _library_sha256(path) -> String

SHA-256 of a library file as lowercase hex, or `""` if it cannot be read.

Identifies the library's bytes, not a version. That is exactly the question a
generated wrapper needs answered, because its struct layouts, enum values and
blob sizes are a snapshot of one compilation — point it at a different build
and nothing complains, it just reads the wrong offsets. Links are reproducible
(`Compiler._reproducible_link_flags`): relinking the same IR gives the same
bytes, so a rebuild that changed nothing keeps the hash, and a wrapper diff
shows a new one only when the library is different.

This used to read the GNU build ID out of PT_NOTE. On ELF a build ID is only
present if the linker was asked to emit one, and RepliBuild never asks: the C
bucket links through `Clang_unified_jll` (see `_clang_for_c_bucket`), which
unlike the system driver emits no note by default, so every C library built
after that routing landed carried no build ID and the check silently did nothing. Hashing
the file depends on no linker flag, behaves identically for the C and C++
buckets, and is stronger — it also catches post-link modification.

The one thing it gives up: a build ID survives `strip`, a file hash does not.
Nothing in the pipeline strips (`[binary] strip_symbols` is parsed, not
consulted), so the hash is of the library as linked; stripping a library
*after* generating its wrapper will warn.
"""
function _library_sha256(path::AbstractString)::String
    isfile(path) || return ""
    try
        return bytes2hex(open(SHA.sha256, path))
    catch
        return ""    # unreadable file is not worth failing a build over
    end
end

"""
    _slice_declared_symbols(ir) -> Vector{String}

Symbols a slice module binds by `declare` — the exact set the JIT must resolve.

Re-derived from the slice IR that will SHIP rather than carried over from the
Slicer's bookkeeping, so the runtime check can never disagree with the file it
guards. Intrinsics are excluded: LLVM supplies those, they are never dlsym'd.
"""
function _slice_declared_symbols(ir::AbstractString)::Vector{String}
    syms = String[]
    for m in eachmatch(r"^declare[^@\n]*@\"?([A-Za-z0-9_.$]+)\"?\("m, ir)
        push!(syms, m.captures[1])
    end
    for m in eachmatch(r"^@\"?([A-Za-z0-9_.$]+)\"?\s*=\s*external\b"m, ir)
        push!(syms, m.captures[1])
    end
    return sort!(unique!(filter(s -> !startswith(s, "llvm."), syms)))
end

"""
    _defined_type_names(source) -> Set{String}

Every type name a generated module BINDS: struct/mutable struct, `@enum`,
`abstract`/`primitive type`, and `const` aliases.

Derived from the emitted text rather than from generator bookkeeping, so the
forward-reference resolver and the pre-write guard cannot drift apart — they
call this on the same source and agree by construction.
"""
function _defined_type_names(source::AbstractString)::Set{String}
    names = Set{String}()
    for re in (r"^\s*(?:mutable\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)"m,
               r"^\s*@enum\s+([A-Za-z_][A-Za-z0-9_]*)"m,
               r"^\s*abstract\s+type\s+([A-Za-z_][A-Za-z0-9_]*)"m,
               r"^\s*primitive\s+type\s+([A-Za-z_][A-Za-z0-9_]*)"m,
               r"^\s*const\s+([A-Za-z_][A-Za-z0-9_]*)\s*="m)
        for m in eachmatch(re, source)
            push!(names, m.captures[1])
        end
    end
    return names
end

"""
    _emitted_struct_fields(source) -> Dict{String,Set{String}}

The field names of every `struct` and `mutable struct` the emitted text
defines, by type name: what `fieldnames` will answer once the module loads.
Read off the parsed text like `_defined_type_names`, so the layout table
(`_layout_chunk`) keys a member by the field the struct really has, never by
a second derivation of it. Text that does not parse gives no fields.
"""
function _emitted_struct_fields(source::AbstractString)::Dict{String,Set{String}}
    out = Dict{String,Set{String}}()
    ex = try
        Meta.parseall(source)
    catch
        return out
    end
    function walk(x)
        x isa Expr || return
        if x.head in (:toplevel, :module, :block)
            foreach(walk, x.args)
        elseif x.head === :struct
            head = x.args[2]
            head isa Expr && head.head === :(<:) && (head = head.args[1])
            head isa Symbol || return
            names = Set{String}()
            for f in x.args[3].args
                f isa Expr && f.head === :const && (f = f.args[1])
                if f isa Symbol
                    push!(names, string(f))
                elseif f isa Expr && f.head === :(::) && length(f.args) == 2 && f.args[1] isa Symbol
                    push!(names, string(f.args[1]))
                end
            end
            out[string(head)] = names
        end
    end
    walk(ex)
    return out
end

"""
    _typed_return_names(source) -> Set{String}

The type names a pointer or reference return may be spelled with
(`_typed_pointer_return`): every `struct`, `@enum` and `primitive type` the
emitted text binds, less every `mutable struct`. A mutable record (a named
union, a bitfield or member-less record carried as its bytes) is left
`Ptr{Cvoid}`: `unsafe_load(Ptr{T})` on a mutable `T` reads C's bytes as an
object reference (abi_fuzz X5), and a typed return invites exactly that load.
Value constants (`const X = …`) are not type names here.
"""
function _typed_return_names(source::AbstractString)::Set{String}
    names = Set{String}()
    for re in (r"^\s*(?:mutable\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)"m,
               r"^\s*@enum\s+([A-Za-z_][A-Za-z0-9_]*)"m,
               r"^\s*primitive\s+type\s+([A-Za-z_][A-Za-z0-9_]*)"m)
        for m in eachmatch(re, source)
            push!(names, m.captures[1])
        end
    end
    for m in eachmatch(r"^\s*mutable\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)"m, source)
        delete!(names, m.captures[1])
    end
    return names
end

"""
    _typed_pointer_return(c_type, names, sanitize) -> Union{String,Nothing}

The type a pointer or reference return is declared with, as `Ptr{…}`: `T*`,
`const T*`, `T&`, `const T&` and `T* const` give `Ptr{T}`, `T**` and `T*&` give
`Ptr{Ptr{T}}`, when `sanitize(T)` is in `names` (`_typed_return_names`).
`nothing` otherwise: a function pointer, `void*`, a type the module does not
emit or emits mutable, an internal type, a by-value return.

Both generators returned `Ptr{Cvoid}` for every record pointer the metadata did
not already type, and every reference: `glfwCreateWindow` (`GLFWwindow*`, an
opaque handle the parameters already typed `Ptr{GLFWwindow}`), `ImGui::GetIO`
(`ImGuiIO&`), libvterm's 12 handle returns. The declaration says what the
pointer points at, so a caller cast it back by hand at every call site
(LlamaChat's GUI, 2026-11-08). Only the Julia type changes; how the value
crosses (a pointer, `!llvm.ptr` for a thunk) does not.
"""
function _typed_pointer_return(c_type::AbstractString, names, sanitize)::Union{String,Nothing}
    t = strip(String(c_type))
    # A function pointer. Only the type's own `(` says so: one inside the
    # template arguments is part of a record's name, and read over the whole
    # spelling a `const std::function<int (int)>*` return stayed `Ptr{Cvoid}`.
    occursin('(', _outside_template_args(t)) && return nothing
    levels = 0
    while true
        if endswith(t, "&&")
            levels += 1; t = rstrip(t[1:end-2])
        elseif endswith(t, "*") || endswith(t, "&")
            levels += 1; t = rstrip(t[1:end-1])
        elseif (m = match(r"^(.*?)\s*\b(?:const|volatile)$", t)) !== nothing &&
               (levels > 0 || endswith(rstrip(m.captures[1]), r"[*&]"))
            t = rstrip(String(m.captures[1]))                # `T* const`, `T const*`: qualifiers
        else
            break
        end
    end
    levels == 0 && return nothing
    base = replace(t, r"^((const|volatile|struct|class|union|enum)\s+)+" => "")
    base = strip(replace(base, r"\s+\b(const|volatile)$" => ""))   # `T const *`
    (isempty(base) || base == "void" || base in _INTERNAL_TYPE_BLOCKLIST) && return nothing
    name = sanitize(String(base))
    name in names || return nothing
    return "Ptr{"^levels * name * "}"^levels
end

# Docstrings quote the same types they document, so an undefined name shows up
# there too — harmlessly, since it is inside a string. Strip them before
# scanning for real uses.
_strip_docstrings(source::AbstractString) = replace(source, r"\"\"\".*?\"\"\""s => "")

"""
    _undefined_ccall_types(source) -> Vector{Tuple{String,String}}

Type names used in a foreign-call type position that the module never binds,
as `(type, enclosing function)` pairs.

This is the load-blocking class: `ccall(..., (Ptr{Ptr{_IO_FILE}}, ...), ...)`
where `_IO_FILE` is never declared raises `UndefVarError` at module include —
so nothing in the wrapper works, not merely the one function. Checking the
artifact (rather than trusting the generator's own name bookkeeping) is the
point: it catches any path that emits a type, including ones added later.
"""
function _undefined_ccall_types(source::AbstractString)::Vector{Tuple{String,String}}
    code = _strip_docstrings(source)
    known = union(_defined_type_names(code), _JULIA_BUILTIN_TYPES, _JULIA_TYPE_CTORS)

    # Offsets of `function <name>(` so a hit can name where it lives.
    fn_at = [(m.offset, m.captures[1])
             for m in eachmatch(r"^\s*function\s+([A-Za-z_][A-Za-z0-9_!]*)"m, code)]
    enclosing(off) = begin
        i = searchsortedlast([f[1] for f in fn_at], off)
        i == 0 ? "<module scope>" : fn_at[i][2]
    end

    bad = Tuple{String,String}[]
    seen = Set{Tuple{String,String}}()

    # ONLY ccall type positions. `ccall` resolves its return type and argument
    # type tuple eagerly, when the method is defined — that is why an undefined
    # name there kills the module at include. Everywhere else a type name is
    # lazy: a `::T` return annotation, a `cglobal(…, T)` argument, and a
    # function body all resolve on first CALL, so an undeclared type there
    # costs one function and loads fine. stl_test proves the distinction — its
    # wrapper references an undeclared `piecewise_construct_t` in exactly those
    # lazy positions and has always loaded (verified by including it).
    # Scanning more broadly turns working wrappers into refused ones.
    function record!(entries, pos)
        for entry in entries
            t = strip(String(entry))
            isempty(t) && continue
            # Unwrap Ptr{…}/Ref{…} down to the leaf name.
            while (inner = match(r"^(?:Ptr|Ref)\{(.+)\}$", t)) !== nothing
                t = strip(String(inner.captures[1]))
            end
            # A C array spelling (`float[4]`, a SIMD vector's DWARF name) is no
            # Julia type, and fails the module's load like an undefined one; it
            # used to pass this screen for not being an identifier (2026-11-01).
            if occursin(r"[\[\]]", t)
                key = (t, enclosing(pos))
                key in seen || (push!(seen, key); push!(bad, key))
                continue
            end
            occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", t) || continue
            t in known && continue
            key = (t, enclosing(pos))
            key in seen || (push!(seen, key); push!(bad, key))
        end
    end

    for m in eachmatch(r"ccall\(\([^)]*\)\s*,\s*([^,]+),\s*\(([^)]*)\)", code)
        record!(vcat(String(m.captures[1]), split(m.captures[2], ',')), m.offset)
    end

    # The `@ccall` form is EQUALLY EAGER and was not scanned. It is the shape
    # `generate_vararg_wrappers` emits — `@ccall LIB.var"sym"(a::T, b::U; va_1::V)::R`
    # — so every variadic function was invisible to this guard. libcurl proved
    # it: `curl_mfprintf`'s `fd::Ptr{_IO_FILE}` was written out, refused by
    # Julia at include, and took all 1004 functions with it while this function
    # reported nothing wrong. Argument annotations here are types, not values,
    # and lower to a foreigncall with the same eager resolution as above.
    for m in eachmatch(r"@ccall\s+[A-Za-z_][\w.]*\.var\"[^\"]*\"\(([^)]*)\)::([A-Za-z_][\w{}, ]*)", code)
        anns = String[]
        for part in _split_toplevel_commas(replace(String(m.captures[1]), ';' => ','))
            occursin("::", part) && push!(anns, last(split(part, "::"; limit = 2)))
        end
        record!(vcat(anns, String(m.captures[2])), m.offset)
    end
    return bad
end

"""
    _resolve_forward_ptr(julia_type, defined_names) -> String

Replace `Ptr{X}` (including nested `Ptr{Ptr{X}}`) with `Ptr{Cvoid}` when `X`
is a custom struct type that has not been defined yet. This avoids
`UndefVarError` from forward references while preserving ABI layout
(all pointers are the same size).
"""
function _resolve_forward_ptr(julia_type::AbstractString, defined_names::Set{String})::String
    # `NTuple{10, Ptr{XMLNode}}` names XMLNode the same way `Ptr{XMLNode}` does.
    # Julia resolves that name when the struct is defined, so an array of
    # pointers emitted before its pointee is an UndefVarError, not a soft edge.
    if startswith(julia_type, "NTuple{")
        inner = peel_container_arg(julia_type)
        inner === nothing && return julia_type
        n = match(r"^NTuple\{(\d+)", julia_type)
        n === nothing && return julia_type
        resolved = _resolve_forward_ptr(inner, defined_names)
        return "NTuple{$(n.captures[1]), $(resolved)}"
    end
    m = match(r"^Ptr\{(.+)\}$", julia_type)
    isnothing(m) && return julia_type
    inner = m.captures[1]
    # Recurse to resolve the inner type (handles nested Ptr{Ptr{...}})
    resolved_inner = _resolve_forward_ptr(inner, defined_names)
    # If recursion already produced a Ptr (nested case), it's been validated — keep it.
    # Otherwise check if the bare type name is known (builtin or already defined).
    if startswith(resolved_inner, "Ptr{") || resolved_inner in _JULIA_BUILTIN_TYPES || resolved_inner in defined_names
        return "Ptr{$resolved_inner}"
    end
    # Inner type is an unknown bare name — replace with Cvoid to avoid UndefVarError
    return "Ptr{Cvoid}"
end

# =============================================================================
# PARAMETER NAMES
# =============================================================================

# A wrapper's function is written with the library's own parameter names, and
# inside that function the name means the argument. So a parameter must not
# take a name its own function body is written with, or one Julia will not
# read back as an argument:
#
#   int f(int ccall);        "ccall" is not a valid function argument name
#   int f(int _, int __);    all-underscore identifiers are write-only
#   int f(int Base);         `Base.unsafe_convert(...)` reads the argument
#   int f(int Ptr);          `Ptr{Cvoid}` in the body's own `ccall`
#   int f(int LIBRARY_PATH); the library every `ccall` names
#
# All are legal C. The first two gave a wrapper that did not load, the rest a
# function that threw when called (abi_fuzz's identifier mode, 2026-11-28).
#
# A name that works is left alone, whatever it looks like: `in`, `where` and
# `isa` are words Julia reads between two values, and they are arguments like
# any other (curl's and libwebp's `in`, pcre2's `where`). No body written for
# a library's function uses one of them that way.

# The wrapper's own names every foreign-call body is written with.
const _BODY_OWN_NAMES = ("LIBRARY_PATH",)

const _ARGUMENT_NAME_VERDICTS = Dict{String,Bool}()
const _ARGUMENT_NAME_LOCK = ReentrantLock()

"""
    _argument_reads_as_itself(name) -> Bool

Whether a wrapper function can take an argument named `name` and still mean
what its body says. Asked of Julia, with no list of words kept here:

  * Julia must parse and lower `function f(name) … name … end` (`ccall`,
    `cglobal`, an all-underscore name and every reserved word fail there);
  * it must not be bound in `Core` or `Base` to anything but a function: a
    body names types (`Ptr`, `Cint`), modules (`Base`, `GC`) and constants
    (`C_NULL`, `nothing`) bare. A function of `Base` is always called as
    `Base.f` by generated text, so `count`, `size` and `read` stay as they are;
  * it must not be `RepliBuild`, or one of the wrapper's own names a body is
    written with (`_BODY_OWN_NAMES`).
"""
function _argument_reads_as_itself(name::AbstractString)::Bool
    n = String(name)
    return lock(_ARGUMENT_NAME_LOCK) do
        get!(() -> _argument_name_verdict(n), _ARGUMENT_NAME_VERDICTS, n)
    end
end

function _argument_name_verdict(n::String)::Bool
    (isempty(n) || !Base.isidentifier(n)) && return false
    ex = Meta.parse("function f($n::Any)\n    return $n\nend"; raise = false)
    (ex isa Expr && ex.head === :function) || return false
    lowered = try
        Meta.lower(Main, ex)
    catch
        return false
    end
    (lowered isa Expr && lowered.head === :error) && return false
    s = Symbol(n)
    (n == "RepliBuild" || n in _BODY_OWN_NAMES) && return false
    for m in (Core, Base)
        (isdefined(m, s) && !Base.isdeprecated(m, s)) || continue
        return getfield(m, s) isa Function
    end
    return true
end

"""
    _argument_name(name, i; taken, avoid) -> String

The name parameter `i` of a wrapper function is written with. `name` is the
library's, already an identifier (`make_c_identifier`, `make_cpp_identifier`).
It is kept wherever it can be: positional arguments are called by position,
but the name is what the function's documentation and its error messages say.

  * An empty or all-underscore name is `arg<i>`.
  * A name that would not read as the argument (`_argument_reads_as_itself`)
    gets a `_`: `ccall_`, `Ptr_`, `Base_`.
  * A name already `taken` by an earlier parameter, or in `avoid`, gets
    `_<i>`, as it always did. `avoid` is what only the caller knows its body
    is written with: the types the function's own call names, a method
    proxy's receiver `obj`, the function a constructor calls.

Every emitter that writes a signature from the library's parameter names asks
this: both generators' function loops, the `[wrap.varargs]` path, and the C++
factory constructors and method proxies.
"""
function _argument_name(name::AbstractString, i::Integer; taken = (), avoid = ())::String
    n = String(name)
    if isempty(n) || all(==('_'), n)
        n = "arg$(i)"
    elseif !_argument_reads_as_itself(n)
        n = _argument_reads_as_itself(n * "_") ? n * "_" : "arg$(i)"
    end
    (n in taken || n in avoid) && (n = "$(n)_$(i)")
    return n
end

# =============================================================================
# DISPATCH LOGIC HELPERS
# =============================================================================

"""
    _record_natural_layout(info, dwarf_structs; best_dwarf_key) -> Bool | nothing

Whether a record's DWARF layout is the one natural alignment gives, which is
the layout a Julia `struct` of the same member types has. In offset order each
member sits at the first offset after the previous member that is a multiple of
its type's alignment, and the record's size is the members' end rounded up to
the largest of those alignments. `__attribute__((packed))`, `#pragma pack` and
an explicit `aligned` break that, and so does a member record that is not
natural itself, at any depth.

Alignment is the member type's, never its size (`_c_scalar_layout`,
`_c_member_record`): an array's element type, a nested record's own members, an
enum's underlying integer. Taking a member's size as its alignment, capped at 8,
called `{ char; short[3]; }` and `{ float; Vec2; float; }` packed, and it never
looked inside a record two levels down.

A union, a record with a bitfield, or a record that holds either is not
natural: a Julia struct of fields has no overlapping fields and no bitfields,
so none reproduces them. Members without an offset (C++ static data members,
the `__clang_vtable` placeholder) take no storage here and are skipped. An
empty record is natural. `nothing` when some member type cannot be measured.

C's `is_c_lto_safe` and C++'s `_is_struct_unsafe` both ask this, so the two
generators get one answer.
"""
function _record_natural_layout(info, dwarf_structs;
                                best_dwarf_key::Dict{String,String} = Dict{String,String}())
    a = _natural_record_align(info, dwarf_structs, best_dwarf_key, Set{String}())
    return a === nothing ? nothing : a !== false
end

# The alignment of a record whose layout is natural; `false` when it is not,
# `nothing` when some member cannot be measured.
function _natural_record_align(info, dwarf_structs, best_dwarf_key::Dict{String,String},
                               seen::Set{String})
    get(info, "kind", "struct") == "union" && return false
    placed = Tuple{Int,Any}[]
    for m in get(info, "members", [])
        haskey(m, "bit_size") && return false
        raw = get(m, "offset", nothing)
        raw === nothing && continue
        push!(placed, (_parse_int_or_hex(raw), m))
    end
    isempty(placed) && return 1
    sort!(placed; by = first)
    cur = 0
    maxal = 1
    for (off, m) in placed
        lay = _natural_member_layout(m, dwarf_structs, best_dwarf_key, seen)
        lay isa Tuple || return lay
        (sz, al) = lay
        cur = _align_up(cur, al)
        off == cur || return false
        cur += sz
        maxal = max(maxal, al)
    end
    return _align_up(cur, maxal) == _parse_dwarf_size(info) ? maxal : false
end

# (size, alignment) of one member as natural layout places it, `false` when it
# is a union or a record that is not natural, `nothing` when it cannot be
# measured.
function _natural_member_layout(m, dwarf_structs, best_dwarf_key::Dict{String,String},
                                seen::Set{String})
    jt, ct, sz = get(m, "julia_type", "Any"), get(m, "c_type", ""), get(m, "size", 0)
    jt isa AbstractString || (jt = "Any")
    ct isa AbstractString || (ct = "")
    ct = String(strip(replace(ct, r"\b(?:const|volatile)\b" => "")))
    return _natural_type_layout(String(jt), ct, sz isa Integer ? Int(sz) : 0,
                                dwarf_structs, best_dwarf_key, seen)
end

function _natural_type_layout(jt::String, ct::String, size::Int, dwarf_structs,
                              best_dwarf_key::Dict{String,String}, seen::Set{String})
    # A pointer is never an aggregate; `long double` is spelled as an NTuple.
    if endswith(ct, "*") || endswith(ct, "&") || startswith(jt, "Ptr{") || jt == "Cstring" ||
       ct == "long double"
        return _c_scalar_layout(jt, ct, size, dwarf_structs)
    end
    nt = match(r"^NTuple\{(\d+),\s*(.+)\}$", jt)
    if nt !== nothing
        n = parse(Int, nt.captures[1])
        ejt = String(strip(nt.captures[2]))
        # `short[2][3]` is two `short[3]`: the element drops the first extent.
        ect = String(strip(replace(ct, r"\[\d*\]" => ""; count = 1)))
        el = _natural_type_layout(ejt, ect, (n > 0 && size > 0) ? size ÷ n : 0,
                                  dwarf_structs, best_dwarf_key, seen)
        el isa Tuple || return el
        return (n * el[1], el[2])
    end
    rec = _c_member_record(jt, ct, dwarf_structs, best_dwarf_key)
    if rec !== nothing
        key, rinfo = rec
        key in seen && return nothing          # a record cannot contain itself by value
        push!(seen, key)
        a = _natural_record_align(rinfo, dwarf_structs, best_dwarf_key, seen)
        delete!(seen, key)
        a isa Int || return a
        return (_parse_dwarf_size(rinfo), a)
    end
    return _c_scalar_layout(jt, ct, size, dwarf_structs)
end

"""
    _parse_int_or_hex(raw) -> Int

Parse a value that may be decimal, hex (0x…), or a non-string number.
Returns 0 on failure.
"""
function _parse_int_or_hex(raw)::Int
    s = raw isa String ? raw : string(raw)
    try
        (startswith(s, "0x") || startswith(s, "0X")) ? parse(Int, s[3:end], base=16) : parse(Int, s)
    catch
        0
    end
end

"""
    _parse_dwarf_size(s_info) -> Int

Parse byte_size from a DWARF struct info dict, handling both decimal and hex.
"""
function _parse_dwarf_size(s_info)::Int
    _parse_int_or_hex(get(s_info, "byte_size", "0"))
end

# Memoization cache for _is_struct_unsafe. Within a single wrap_introspective
# call the same `s_info` Dict is queried many times (once per function param
# and once per return). Keyed by object identity so we don't pay the cost of
# hashing nested Dicts. Bounded by the number of structs in DWARF, dropped
# when those Dicts go out of scope.
const _STRUCT_UNSAFE_CACHE = IdDict{Any,Bool}()

"""
    _record_storage_align(info, dwarf_structs; best_dwarf_key) -> Int

The alignment C requires of a record when it is 16 bytes or more
(`AlignedRecords.STORAGE_ALIGN`), else 0. Such a record is the wrapper's to
place: above 16 no storage Julia makes is aligned to it, and at 16 Julia's
own storage is (a `Ref`, an array, a heap object), but a field of another
struct is placed at the struct's Julia alignment, which may be 8 or 1. The
wrapper declares it to `RepliBuild.AlignedRecords` ([`_over_aligned_chunk`](@ref)
decides which): an address of one that is not aligned is refused before the
library is called, and above 16 its `Ref` is storage at that alignment. One
answer for both generators.

What counts is what DWARF states and what a member's type measures:
`DW_AT_alignment` on the record (`alignas`, `__attribute__((aligned))`), on a
member (an `alignas` member, an over-aligned typedef, a SIMD vector), the
alignment of a scalar member (`long double` and `__int128` are 16), and the
same of every record it holds by value at any depth (in an array too) and of
every base class, which C++ aligns the derived class to and DWARF does not
repeat on it. A member whose type cannot be measured adds nothing.
`_c_record_align` stands in for one with the largest power of two that
divides the record's size, which is safe for a return buffer and wrong here:
it would call a 576-byte record 64-aligned, and the wrapper would then refuse
the library's own pointers to it, which are aligned to what C really asks.
Below 16 nothing is declared: no instruction a compiler emits for an ordinary
access faults on an address misaligned for one (atomics aside).
"""
function _record_storage_align(info, dwarf_structs;
                               best_dwarf_key::Dict{String,String} = Dict{String,String}())
    info isa AbstractDict || return 0
    a = _stated_record_align(info, dwarf_structs, best_dwarf_key, Set{String}())
    return a >= AlignedRecords.STORAGE_ALIGN ? a : 0
end

function _stated_record_align(info, dwarf_structs, best_dwarf_key, seen::Set{String})
    al = _c_explicit_align(get(info, "alignment", nothing))
    for m in get(info, "members", [])
        m isa AbstractDict || continue
        # A C++ static data member or the `__clang_vtable` placeholder takes no
        # storage (`_c_record_align` skips them the same way).
        (get(m, "offset", nothing) === nothing && !haskey(m, "bit_size") &&
         !haskey(m, "data_bit_offset")) && continue
        al = max(al, _c_explicit_align(get(m, "alignment", nothing)))
        jt, ct = get(m, "julia_type", "Any"), get(m, "c_type", "")
        jt isa AbstractString || (jt = "Any")
        ct isa AbstractString || (ct = "")
        jt, ct = String(jt), String(strip(replace(ct, r"\b(?:const|volatile)\b" => "")))
        sz = get(m, "size", 0)
        sz = sz isa Integer ? Int(sz) : 0
        # An array's element: `NTuple{N, X}` and `X[N]`, at any rank.
        while (nt = match(r"^NTuple\{(\d+),\s*(.+)\}$", jt)) !== nothing
            n = parse(Int, nt.captures[1])
            jt = String(strip(nt.captures[2]))
            ct = String(strip(replace(ct, r"\[\d*\]" => ""; count = 1)))
            sz = (n > 0 && sz > 0) ? sz ÷ n : 0
        end
        rec = _member_record(jt, ct, dwarf_structs, best_dwarf_key)
        al = max(al, if rec !== nothing
            _held_record_align(rec, dwarf_structs, best_dwarf_key, seen)
        else
            something(_c_scalar_align(jt, ct, sz, dwarf_structs), 1)
        end)
    end
    for b in get(info, "base_classes", [])
        b isa AbstractDict || continue
        t = String(replace(String(get(b, "type", "")), r"^(?:class|struct)\s+" => ""))
        isempty(t) && continue
        rec = _c_member_record(t, t, dwarf_structs, best_dwarf_key)
        rec === nothing || (al = max(al, _held_record_align(rec, dwarf_structs, best_dwarf_key, seen)))
    end
    return al
end

# The record a member holds by value. A C spelling that is a record of the
# library is that record before any scalar table is asked: Bullet has its own
# `struct Int128` (two `uint64_t`, aligned 8), and a member of it is spelled
# `Int128`, which `_c_member_record` reads as Julia's 16-aligned integer. (A
# wrap's name screen moves such a record to `c_Int128` first; this does not
# rely on that.)
function _member_record(jt::String, ct::String, dwarf_structs, best_dwarf_key)
    info = get(dwarf_structs, ct, nothing)
    (info isa AbstractDict && haskey(info, "members")) && return (ct, info)
    return _c_member_record(jt, ct, dwarf_structs, best_dwarf_key)
end

function _held_record_align((key, rinfo), dwarf_structs, best_dwarf_key, seen::Set{String})
    key in seen && return 1                 # a record cannot hold itself by value
    push!(seen, key)
    a = _stated_record_align(rinfo, dwarf_structs, best_dwarf_key, seen)
    delete!(seen, key)
    return a
end

"""
    _julia_aligned_16(struct_text) -> Set{String}

The structs `struct_text` defines that Julia itself aligns to 16: one with a
field of a type Julia aligns so (`Int128`, `UInt128`, an `NTuple` of them),
or of a struct of the text that is one. Read off the field lines as the
generators write them. A struct not shown to be one counts as aligned less,
which can only declare it when it did not need to be.
"""
function _julia_aligned_16(struct_text::AbstractString)
    fields = Dict{String,Vector{String}}()
    for m in eachmatch(r"^struct ([A-Za-z_][A-Za-z0-9_]*)\n((?:    [^\n]*\n)*?)end$"m, struct_text)
        ts = String[]
        for line in eachsplit(String(m.captures[2]), '\n'; keepempty = false)
            fm = match(r"^    [A-Za-z_][A-Za-z0-9_!]*::(\S.*)$", line)
            fm === nothing || push!(ts, String(strip(fm.captures[1])))
        end
        fields[String(m.captures[1])] = ts
    end
    aligned = Set{String}()
    function sixteen(t)
        nt = match(r"^NTuple\{\d+,\s*(.+)\}$", t)
        nt === nothing || (t = String(strip(nt.captures[1])))
        return t in ("Int128", "UInt128") || t in aligned
    end
    changed = true
    while changed
        changed = false
        for (n, ts) in fields
            (n in aligned || !any(sixteen, ts)) && continue
            push!(aligned, n)
            changed = true
        end
    end
    return aligned
end

"""
    _over_aligned_chunk(over_aligned, struct_text) -> String

The wrapper's declarations of the records whose alignment Julia's placement
does not give, one `RepliBuild.AlignedRecords.@over_aligned <name>
<alignment>` line each, sorted by name, after every struct definition; ""
when there is none, so a wrapper with no such record is byte for byte what
it was. `over_aligned` is what the struct loop found
([`_record_storage_align`](@ref), keyed by the Julia name of the DWARF key
the loop emitted).

  * Above 16: every record `struct_text` defines with fields (`struct`, a
    byte blob, a `mutable struct` of its bytes). No storage Julia makes is
    aligned so.
  * At 16: a `struct` or a byte blob whose Julia struct is aligned less
    ([`_julia_aligned_16`](@ref)). Julia's own storage of it is at 16 (a
    `Ref`, an array element, a heap object), but a field of a struct of the
    caller's is placed at the Julia struct's alignment, 8 bytes past a
    multiple of 16 or worse. A `mutable struct` is a heap object of its own,
    and Julia places it at 16.

Never a placeholder, an owning type or a type another library owns: that
library's wrapper declared it, and a second declaration would define its
methods twice.
"""
function _over_aligned_chunk(over_aligned::AbstractDict, struct_text::AbstractString)
    isempty(over_aligned) && return ""
    kinds = _emitted_type_kinds(struct_text)
    sixteen = any(==(AlignedRecords.STORAGE_ALIGN), values(over_aligned)) ?
              _julia_aligned_16(struct_text) : Set{String}()
    declared(n) = (a = over_aligned[n]; k = get(kinds, n, "");
                   a > AlignedRecords.STORAGE_ALIGN ? k in ("struct", "blob", "mutable") :
                   (k == "blob" || (k == "struct" && !(n in sixteen))))
    names = sort!([n for n in keys(over_aligned) if declared(n)])
    isempty(names) && return ""
    io = IOBuffer()
    println(io, "# Records whose alignment Julia does not give where it places them: an address")
    println(io, "# of one that is not aligned is refused before the library is called, and a")
    println(io, "# `Ref(x)` of one aligned above 16 bytes is storage at its alignment")
    println(io, "# (`RepliBuild.AlignedRecords`).")
    for n in names
        println(io, "RepliBuild.AlignedRecords.@over_aligned ", n, " ", over_aligned[n])
    end
    println(io)
    return String(take!(io))
end

"""
    _is_struct_unsafe(s_info, dwarf_structs) -> Bool

Check if a struct type is unsafe for ccall (should route to MLIR).
Uses all available DWARF metadata: size, alignment, packing, polymorphism,
inheritance, and member types.
"""
function _is_struct_unsafe(s_info, dwarf_structs)::Bool
    # Only cache top-level queries (those that pass a non-empty dwarf_structs).
    # The recursive nested check at the bottom of this function passes an empty
    # dict to avoid cycles; caching those would produce wrong results when the
    # same struct is queried at the top level later.
    is_top_level = !isempty(dwarf_structs)
    if is_top_level
        cached = get(_STRUCT_UNSAFE_CACHE, s_info, nothing)
        cached !== nothing && return cached
    end
    result = _is_struct_unsafe_impl(s_info, dwarf_structs)
    is_top_level && (_STRUCT_UNSAFE_CACHE[s_info] = result)
    return result
end

function _is_struct_unsafe_impl(s_info, dwarf_structs)::Bool
    members = get(s_info, "members", [])

    # Not a natural layout (packed, `#pragma pack`, an explicit alignment, a
    # bitfield or union anywhere inside, or a member it cannot measure): no
    # Julia struct of these fields reproduces it. `_record_natural_layout`
    # walks every nested record itself, so it is asked at the top level only;
    # the nested calls below get no table to look types up in.
    if !isempty(dwarf_structs) && _record_natural_layout(s_info, dwarf_structs) !== true
        return true
    end

    # Over-aligned: C aligns the record above 8, so its hidden return buffer
    # and its by-value stack slot are aligned past what ccall gives the Julia
    # type standing in for it. The alignment is the record's own, any member's
    # `alignas`, and any nested record's, at any depth (`_c_record_align`, the
    # one derivation GeneratorC's sret buffer uses): `alignas` on a member puts
    # DW_AT_alignment on that member only, so a record over-aligned that way,
    # or one holding such a record, names no alignment of its own and has a
    # natural layout. Read only its own, such a record went to ccall and was
    # read from the wrong stack slot (2026-11-10). The nested calls below get
    # no table, so they keep the record's own alignment.
    alignment = if !isempty(dwarf_structs)
        _c_record_align(s_info, dwarf_structs)
    else
        _c_explicit_align(get(s_info, "alignment", nothing))
    end
    if alignment > 8
        return true
    end

    # Union: layout is overlapping, ccall can't handle by-value unions
    if get(s_info, "kind", "struct") == "union"
        return true
    end

    # Polymorphic: has vtable pointer, non-trivial copy/move semantics
    if get(s_info, "is_polymorphic", false) == true
        return true
    end

    # Inherits from another class: likely non-trivial layout (vptr, padding)
    base_classes = get(s_info, "base_classes", [])
    if !isempty(base_classes)
        return true
    end

    # Class keyword: C++ class defaults to private members, often non-POD.
    # Only flag if it also has members (empty tag classes are safe).
    if get(s_info, "kind", "struct") == "class" && !isempty(members)
        return true
    end

    # Member contains a nested struct that is itself unsafe
    for m in members
        m_type = strip(replace(get(m, "c_type", ""), r"\bconst\b" => ""))
        # Skip pointers and references — those are just addresses
        if endswith(m_type, "*") || endswith(m_type, "&") || contains(m_type, "*")
            continue
        end
        if haskey(dwarf_structs, m_type)
            nested = dwarf_structs[m_type]
            # Recursive check (one level deep to avoid cycles)
            if _is_struct_unsafe(nested, Dict{String,Any}())
                return true
            end
        end
    end

    return false
end

"""
Canonical set of C/C++ primitive type names that are safe for ccall.
Used by `is_ccall_safe()` to distinguish primitives from struct types
without fragile substring matching (e.g. `contains(ret_type, "int")`
would match "Point").
"""
const _CCALL_SAFE_PRIMITIVES = Set([
    "void", "int", "unsigned int", "signed int",
    "char", "unsigned char", "signed char",
    "short", "unsigned short", "short int",
    "long", "unsigned long", "long int", "long long", "unsigned long long",
    "float", "double",
    "bool", "_Bool",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t", "wchar_t",
])

"""
    _is_primitive_type(c_type::AbstractString) -> Bool

Check if a C type string (after stripping const/volatile/whitespace) is a
known primitive. Uses `_CCALL_SAFE_PRIMITIVES` set for O(1) lookup.
"""
function _is_primitive_type(c_type::AbstractString)::Bool
    cleaned = strip(replace(c_type, r"\b(const|volatile|restrict)\b" => ""))
    cleaned = strip(replace(cleaned, r"\s+" => " "))
    return cleaned in _CCALL_SAFE_PRIMITIVES
end

# is_ccall_safe() is defined in Wrapper/DispatchLogic.jl (included after TypesCpp.jl
# to have access to is_stl_container_type)

# =============================================================================
# CSTRING RETURN POLICY
# =============================================================================

"""
    _libc_free_block(lib_path; crt_dll=_pe_crt_dll(lib_path)) -> String

Module-level source for `libc_free(ptr)`, spliced into every generated wrapper by
both generators: release memory the library allocated, through the library's own
C runtime. On Windows Julia's `Libc.free` is msvcrt's while a RepliBuild-built DLL
allocates from the UCRT, so `Libc.free` on its buffers corrupts the heap (mpack's
growable writer died with STATUS_HEAP_CORRUPTION). Elsewhere, and when the
runtime cannot be identified, it is `Libc.free`.
"""
function _libc_free_block(lib_path::AbstractString;
                          crt_dll::Union{Nothing,String}=_pe_crt_dll(String(lib_path)))::String
    body = crt_dll === nothing ?
        "libc_free(ptr::Ptr) = Libc.free(ptr)" :
        "libc_free(ptr::Ptr) = ccall((:free, $(repr(crt_dll))), Cvoid, (Ptr{Cvoid},), ptr)"
    # The cstring policy hands over a Cstring, which ccall will not convert to Ptr.
    body *= "\nlibc_free(ptr::Cstring) = libc_free(Base.reinterpret(Ptr{Cvoid}, ptr))"
    return """
    # ── Freeing what the library allocated ─────────────────────────────────────
    \"\"\"
        libc_free(ptr)

    Release a buffer the library allocated with malloc/calloc/realloc. Use this,
    not `Libc.free`: on Windows Julia's `Libc.free` belongs to msvcrt.dll and this
    library allocates from $(crt_dll === nothing ? "the same C runtime as Julia" : crt_dll),
    and freeing into the wrong heap corrupts it.
    \"\"\"
    $body
    """
end

"""
    _cstring_policy_lines(free_sym; indent="    ") -> String

Shared body for every `Cstring`-returning wrapper, applied after the call
result is bound to `ptr`:

- `NULL` → `nothing` (a NULL `char*` is a value in C APIs, not an error)
- otherwise copy to a Julia `String`
- when `free_sym` is nonempty the C buffer is released through that library
  symbol after the copy — declared per function in `[wrap.cstring_owned]`
  (`funcname = "free_symbol"`), because ownership of a returned `char*` is
  not recoverable from DWARF.

Every emission site (base wrapper, array convenience, vararg base and typed
overloads, C and C++ generators) splices these same lines so the policy
cannot drift between sites again.
"""
function _cstring_policy_lines(free_sym::String; indent::String="    ")::String
    # Plain `free` is the C runtime's, not the library's: a DLL does not export
    # what it imports, so looking it up through LIBRARY_PATH fails on Windows.
    free_line = isempty(free_sym) ? "" :
        free_sym == "free" ? "$(indent)libc_free(ptr)\n" :
        "$(indent)ccall((:$(free_sym), LIBRARY_PATH), Cvoid, (Cstring,), ptr)\n"
    return "$(indent)ptr == C_NULL && return nothing\n" *
           "$(indent)s = unsafe_string(ptr)\n" *
           free_line *
           "$(indent)return s"
end

"""
    _points_to_plain_char(c_type) -> Bool

Whether the C spelling `c_type` is a pointer to plain `char`, cv-qualifiers
off on both levels: the one type C writes text with. Only such a pointer is a
C string, in a parameter (every `ccall` path converts an `AbstractString`
there with `JITManager.cstring_arg`, Tier 2 tells `pointer_arg` `Cstring`) and
in a return (`_signed_char_returns!`). `signed char*`, `unsigned char*`,
`int8_t*`, `char**` and a `char&` are data. A spelling this cannot read (a
typedef of `char*`) answers `false`, so it keeps what it had before.
"""
function _points_to_plain_char(c_type::AbstractString)::Bool
    FG = JLCSIRGenerator.FunctionGen
    t = FG._strip_top_cv(c_type)
    endswith(t, "*") || return false
    return FG._strip_top_cv(chop(t)) == "char"
end

"""
    _points_to_writable_char(c_type) -> Bool

A pointer to plain `char` (`_points_to_plain_char`) whose pointee is not
`const`: `char *`, `volatile char *`, never `const char *` or `char const *`.
The function may write through it, so a Julia string is refused there
(`JITManager.char_buffer_arg`, Tier 2's `CharBuffer`). Read off the spelling
before the last `*`, since `FunctionGen._strip_top_cv` drops a leading `const`.
"""
function _points_to_writable_char(c_type::AbstractString)::Bool
    _points_to_plain_char(c_type) || return false
    t = strip(c_type)
    i = findlast('*', t)
    i === nothing && return false
    return !occursin(r"\bconst\b", t[1:prevind(t, i)])
end

"""
    _cstring_param_arg(name, c_type, ccall_type) -> Union{String,Nothing}

The expression a `ccall` path binds a parameter's argument to before the call,
or `nothing` for the name itself: `RepliBuild.JITManager.cstring_arg(name)`
for a pointer to plain `char` (`_points_to_plain_char`) whose ccall type is a
byte pointer, so a string there has Julia's `Cstring` semantics (a `SubString`
copied and NUL-terminated, an embedded NUL refused) while a `Ptr`, a `Ref`, a
byte vector pass as before. The ccall type stays the byte pointer: as `Cstring`
it would refuse those. A pointer whose `char` is not `const`
(`_points_to_writable_char`) is a buffer the function may write into, and binds
`RepliBuild.JITManager.char_buffer_arg(name)` instead, which refuses a Julia
string and passes the rest as `cstring_arg` does. GeneratorC, GeneratorCpp's
`ccall` path and the `[wrap.varargs]` fixed parameters all ask this.
"""
function _cstring_param_arg(name::AbstractString, c_type::AbstractString,
                            ccall_type::AbstractString)::Union{String,Nothing}
    ccall_type in ("Ptr{UInt8}", "Ptr{Int8}", "Ptr{Cchar}", "Cstring") || return nothing
    _points_to_plain_char(c_type) || return nothing
    _points_to_writable_char(c_type) && return "RepliBuild.JITManager.char_buffer_arg($name)"
    return "RepliBuild.JITManager.cstring_arg($name)"
end

"""
    _signed_char_returns!(metadata) -> Int

Give a function that returns a pointer to `signed char` the return type
`Ptr{Int8}`: bytes, not text. The build has mapped it so since 2026-11-18
(`Compiler.dwarf_type_to_julia`); metadata written before says `Cstring`, and
then the wrapper copied `{-1, -2, 0}` into the `String` `"\\xff\\xfe"`. The
return's `c_type` is what tells the two apart (`const signed char*` against
`const char*`), and only a spelling that names `signed char` is rewritten, so
a `char*` return, or one spelled through a typedef, keeps the Cstring policy.
Run before either generator, so every tier sees one answer. Returns the count.
"""
function _signed_char_returns!(metadata::AbstractDict)::Int
    FG = JLCSIRGenerator.FunctionGen
    n = 0
    for f in get(metadata, "functions", Any[])
        f isa AbstractDict || continue
        rt = get(f, "return_type", nothing)
        rt isa AbstractDict && get(rt, "julia_type", "") == "Cstring" || continue
        t = FG._strip_top_cv(String(get(rt, "c_type", "")))
        (endswith(t, "*") && FG._strip_top_cv(chop(t)) == "signed char") || continue
        rt["julia_type"] = "Ptr{Int8}"
        n += 1
    end
    return n
end

"""
    _cstring_wrapper_pair(julia_name, param_sig, raw_bind, raw_return, free_sym;
                          doc_comment="") -> String

The COMPLETE emission for a `char*`-returning function: the policy wrapper
(`Union{String,Nothing}`) and its raw `<name>_ptr` sibling, as one chunk.

The dispatch tier supplies only the two call bodies — `raw_bind` leaves the raw
pointer in a local named `ptr`, `raw_return` returns it directly — and decides
nothing else. The NULL policy, the copy, the `[wrap.cstring_owned]` free, the
`_ptr` sibling and its docstring are derived here, once, for every tier and both
generators.

**Why this is one function and not a branch in each caller.** It used to be
inline in the ccall path of both generators, so the C++ MLIR-dispatch path —
which `continue`s past that code — emitted a bare `Cstring` instead: 77
functions across five Hub packages returned an unwrapped pointer with no `_ptr`
sibling, and any `[wrap.cstring_owned]` declaration on one of them was silently
ignored (found 2026-08-12). A tier decides HOW to call, never how the result is
presented. [`_assert_cstring_policy`](@ref) enforces that on the way out.
"""
function _cstring_wrapper_pair(julia_name::AbstractString, param_sig::AbstractString,
                               raw_bind::AbstractString, raw_return::AbstractString,
                               free_sym::AbstractString; doc_comment::AbstractString="")::String
    owned_note = isempty(free_sym) ? "" : ", NOT freed — caller owns the buffer"
    return """
    $doc_comment
    function $julia_name($param_sig)::Union{String,Nothing}
    $raw_bind
    $(_cstring_policy_lines(String(free_sym)))
    end

    \"\"\"
        $(julia_name)_ptr($param_sig) -> Cstring

    Raw-pointer variant of `$julia_name`: returns the C `char*` unchanged
    (no copy, no NULL check$(owned_note)).
    \"\"\"
    function $(julia_name)_ptr($param_sig)::Cstring
    $raw_return
    end

    """
end


# =============================================================================
# DISPATCH INTROSPECTION + LAYOUT FACTS
# -----------------------------------------------------------------------------
# Both of these exist because twelve Hub consumers wrote them by hand first.
#
# `kernel_emits_llvmcall` — reach into the private `_TIER1_*` kernel, call
# `code_typed`, string-match "llvmcall" — appears in 12 consumer files, 11 of
# them byte-identical. They do that because `TIER1_FUNCTIONS` records what the
# generator INTENDED and the `@generated` kernel can demote at generation time,
# so nobody trusts the exported set. And `struct_size`/`meta_offset` — re-parsing
# `compilation_metadata.json` for facts the generator held while emitting —
# appears in four more. A helper written once is ergonomics; a helper written
# twelve times independently is a missing feature.
# =============================================================================

"""
    _extra_link_libs_snippet(config) -> String

`__init__` prologue that pre-loads `[ingest] extra_link_libs`, or `""` when the
config declares none.

**Must run BEFORE the main library is opened.** An ingested `.so` is someone
else's build: if it was linked without recording a dependency in `DT_NEEDED`, or
that dependency lives somewhere the loader will not search, opening the main
library fails with an undefined-symbol error naming a symbol this wrapper never
mentions — the least actionable error the pipeline can produce. Opening these
`RTLD_GLOBAL` first puts their symbols in the global namespace so resolution
succeeds.

Names follow the `-l` convention the TOML key is named for, so `"m"` means
`libm`. A value that is already a path or a full soname is passed through: the
candidates are tried in order and the first that opens wins.

`-l` is a LINK-time name and does not always survive into a runtime one. On
glibc ≥ 2.34 `m`, `pthread`, `dl` and `rt` are all merged into libc and
`/usr/lib/libm.so` is a linker script rather than an object, so `-lm` links and
`dlopen("libm.so")` fails — correctly, since there is nothing left to preload.
Prefer a full soname or a path (`"libfoo.so.1"`, `"/opt/foo/lib/libfoo.so"`) for
anything that genuinely needs loading.

This was declared, documented and serialized for its whole life without ever
being read — the only code that touched it was the TOML writer and a test
asserting it round-tripped through the parser. See `test_config_surface.jl`,
which now refuses that class.
"""
function _extra_link_libs_snippet(config)
    # Plain field access, not `getfield`: the config-surface guard finds consumers
    # by reading the source, and `getfield(config, :ingest)` is invisible to it —
    # it reported this very function's field as unconsulted.
    ing = config.ingest
    ing === nothing && return ""
    libs = ing.extra_link_libs
    isempty(libs) && return ""
    lit = "[" * join(("\"" * escape_string(l) * "\"" for l in libs), ", ") * "]"
    return """
        # [ingest] extra_link_libs — opened RTLD_GLOBAL before the main library so
        # its undefined symbols can resolve against them. `-l` naming: "m" => libm.
        for _lib in $lit
            _h = nothing
            for _cand in (_lib, "lib" * _lib, "lib" * _lib * ".so")
                _h = Libdl.dlopen(_cand, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL; throw_error = false)
                _h === nothing || break
            end
            _h === nothing && @warn "extra_link_libs: no candidate soname opened. Harmless if this names a library merged into libc (m, pthread, dl, rt on glibc >= 2.34) — there is nothing left to preload. Otherwise the main library may fail to resolve; use a full soname or path." lib=_lib
        end
"""
end

"""
    _link_dir_preload_snippet(config) -> String

`__init__` source opening `Compiler._link_dir_dlls(config)` before the main library:
Windows' stand-in for the rpath `[link] link_dirs` emits on ELF. Each DLL is
looked for next to the wrapper first (a build directory travels as a unit), then at
its build-time path: the same order as rpath's `\$ORIGIN` then the absolute dir.
Empty off Windows and when no link-dir DLL exists. Shared by both generators.

A library of a graph (`config.graph`, graph mode) links the graph's own
libraries, and the graph travels as one unit: the registry vendors its whole
output tree. Each of those DLLs is looked for where it sits in that unit,
relative to this wrapper, which is the copy the graph's wrapper for it has
already opened, then at its build-time path. A sibling lookup would miss it
(each library has its own directory), and the build-time path of a vendored
graph is the project's copy: a second module of that name, or a load error once
the project is gone. A DLL outside the graph's output keeps the sibling lookup.
Wrappers of single libraries are unchanged.
"""
function _link_dir_preload_snippet(config)
    dlls = _link_dir_dlls(config)
    isempty(dlls) && return ""
    graph = config.graph
    if graph !== nothing
        here = get_output_path(config)
        root = _canon_path(graph.out_dir) * "/"
        rel(d) = startswith(_canon_path(d), root) ? replace(relpath(d, here), '\\' => '/') : basename(d)
        entries = "[" * join(["(" * repr(rel(d)) * ", " * repr(d) * ")" for d in dlls], ", ") * "]"
        return """
        # [link] link_dirs DLLs, opened before the main library: PE has no RUNPATH,
        # and Windows binds an import to a module already loaded under that name.
        # They are libraries of this graph, opened where they sit in it, relative
        # to this file, before their build-time paths.
        for (_rel, _dll) in $entries
            _here = normpath(joinpath(@__DIR__, _rel))
            Libdl.dlopen(isfile(_here) ? _here : _dll, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
        end
"""
    end
    lit = "[" * join(repr.(dlls), ", ") * "]"
    return """
        # [link] link_dirs DLLs, opened before the main library: PE has no RUNPATH,
        # and Windows binds an import to a module already loaded under that name.
        for _dll in $lit
            _sib = joinpath(@__DIR__, basename(_dll))
            Libdl.dlopen(isfile(_sib) ? _sib : _dll, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
        end
"""
end

"""
    _arguments_doc(arg_docs) -> String

A wrapper docstring's `# Arguments` section, ending in a blank line, or
nothing for a function with no parameters (2026-12-06): the heading was
written over nothing, followed by two blank lines (the lua audit counted 51
such functions, its `LUA_*` constants). Both generators' docstrings.
"""
_arguments_doc(arg_docs) =
    isempty(arg_docs) ? "" : "# Arguments\n" * join(arg_docs, "\n") * "\n\n"

"""
    _note_members_left_out!(chunks, at, members, branches)

A byte blob's header comment counts its members, and its `getproperty` reads
only the ones it has a branch for: a member of a type no accessor can load
(a `long double`) has none, and nothing said so. lua's `luaL_Buffer_init`
said "4 members" and had accessors for three (the audit, 2026-12-05). This
writes the names that have no accessor on a comment line of their own above
`struct` in `chunks[at]`. A comment: nothing the module does changes.
`names` is the name each member's branch tests (`_blob_member_names`), in the
order of `members`; without it, the member's own.
"""
function _note_members_left_out!(chunks, at::Integer, members, branches; names = nothing)
    read = Set{String}(m.captures[1] for b in branches for m in eachmatch(r"s === :(\S+)", b))
    left = String[]
    for (i, m) in enumerate(members)
        n = get(m, "name", nothing)
        (n === nothing || isempty(String(n))) && continue
        k = names === nothing ? String(n) : names[i]
        k !== nothing && k in read || push!(left, String(n))
    end
    isempty(left) && return nothing
    chunk = chunks[at]
    i = findfirst("\nstruct ", chunk)
    i === nothing && return nothing
    chunks[at] = chunk[1:first(i)] * "# Left out, no accessor: " * join(left, ", ") * "\n" *
                 chunk[(first(i) + 1):end]
    return nothing
end

"""
    _column0(s) -> String

`s` with the indentation its non-blank lines share taken off, its blank lines
emptied and no trailing newline: a snippet ready to be indented where it goes.
"""
function _column0(s::AbstractString)::String
    lines = split(chomp(String(s)), '\n')
    ind = typemax(Int)
    for l in lines
        isempty(strip(l)) && continue
        ind = min(ind, length(l) - length(lstrip(l, ' ')))
    end
    ind == typemax(Int) && return ""
    return join((isempty(strip(l)) ? "" : String(l[(ind + 1):end]) for l in lines), "\n")
end

"""
    _init_function(steps) -> String

The text of a wrapper's `__init__` from its steps, in order: each step is
brought to column 0 (`_column0`) and indented four spaces under
`function __init__()`, and an empty step is left out. Both generators write
`__init__` this way. The steps used to be interpolated into one triple-quoted
template at three different columns, so one function had four indentation
levels and its last line left trailing spaces that the next section's banner
was written after (the lua and cjson audits, 2026-12-05). Whitespace only:
the parsed code is the same.
"""
function _init_function(steps)::String
    body = String[]
    for step in steps
        t = _column0(step)
        isempty(t) || push!(body, replace(t, r"^(?=.)"m => "    "))
    end
    return "function __init__()\n" * join(body, "\n") * "\nend\n"
end

"""
    _aot_fptr_const_name!(taken, mangled) -> String

Name the wrapper constant holding `mangled`'s resolved AOT thunk address.

Keyed on the MANGLED symbol, never on the Julia name, for the reason
`_slice_const_name!` records: `julia_name` is not injective over `mangled` (the
`replibuild_shim_` strip, the `_+` collapse and the trailing-`_` rstrip each
merge distinct symbols), so a Julia-keyed slot would let two functions share one
address and each call whichever thunk `__init__` happened to resolve last — a
wrong-function call with no error anywhere.

`taken` maps each issued constant to the thunk it resolves, `<mangled>_thunk`
or, for a return built in the caller's buffer, `<mangled>_thunk_inplace`
(`FunctionGen.thunk_symbol`, passed as `thunk`), so sanitizing a character that
is not legal in an identifier cannot reintroduce the collision. The constant's
name comes from the mangled symbol either way.
"""
function _aot_fptr_const_name!(taken::Dict{String,String}, mangled::AbstractString;
                               thunk::AbstractString = "$(mangled)_thunk")
    base = "_FPTR_" * replace(mangled, r"[^A-Za-z0-9_]" => "_")
    name = base
    n = 1
    while get(taken, name, thunk) != thunk
        n += 1
        name = "$(base)_$n"
    end
    taken[name] = thunk
    return name
end

"""
    _aot_thunk_slot_chunk(func_text, taken) -> String

Emit the thunk-address slots plus the `_THUNK_SLOTS` table `__init__` fills.

Derived from the FINAL wrapper text, never from `taken` alone — same discipline
as `_tier1_emit_slices!` and `_dispatch_facts`. `taken` records what the
generator INTENDED to emit, and dedup runs after it: a chunk dropped for
colliding on its dispatch signature would otherwise leave a slot that nothing
reads, and (worse) the reverse drift would be invisible. Scanning the text that
actually ships means the set of slots defined and the set referenced are one
derivation.

A `_FPTR_*` name in the text with no entry in `taken` is generator drift and
raises here, at wrap time, rather than becoming an `UndefVarError` on whichever
call the user makes first.

Always emits the table — empty if there are no thunks — because `__init__`
iterates it unconditionally, and a table that exists only sometimes is a second
thing to keep in sync.
"""
# _aot_thunk_slot_names(func_text, taken) -> Vector{String}
#
# The `_FPTR_*` slots the FINAL wrapper text actually reads, sorted and validated
# against `taken`. Split out so the emitted table and the wrap-time presence check
# (`_assert_aot_thunks_present`) share one derivation — two scans of the same text
# is exactly the drift this whole area exists to prevent.
function _aot_thunk_slot_names(func_text::AbstractString, taken::Dict{String,String})
    referenced = String[]
    seen = Set{String}()
    for m in eachmatch(r"\b(_FPTR_\w+)\b", func_text)
        nm = m.captures[1]
        nm in seen && continue
        push!(seen, nm)
        haskey(taken, nm) || error(
            "Wrapper text references AOT thunk slot `$nm`, which no emission " *
            "site registered. The slot namer and the emission site have drifted " *
            "— see `_aot_fptr_const_name!`.")
        push!(referenced, nm)
    end
    return sort!(referenced)
end

# _aot_thunk_symbol(taken, slot) -> String
#
# The dynamic symbol a slot resolves. One spelling, used by the emitted
# `_THUNK_SLOTS` table AND by the presence check — a second copy of this format
# string is a way for the wrapper to look for a name the check never verified.
_aot_thunk_symbol(taken::Dict{String,String}, slot::AbstractString) =
    "_mlir_ciface_$(taken[slot])"

function _aot_thunk_slot_chunk(func_text::AbstractString, taken::Dict{String,String})
    referenced = _aot_thunk_slot_names(func_text, taken)

    io = IOBuffer()
    print(io, """

    # =============================================================================
    # AOT thunk addresses
    #
    # One slot per thunk, resolved once in `__init__` and read directly at each
    # call site. These are `Ref`s rather than plain `const Ptr`s because a raw
    # pointer cannot be serialized into a precompile image — the address has to be
    # found in the process that is actually going to call it.
    # =============================================================================
    """)
    for nm in referenced
        println(io, "const $nm = Ref{Ptr{Cvoid}}(C_NULL)")
    end
    println(io, "\nconst _THUNK_SLOTS = Tuple{Base.RefValue{Ptr{Cvoid}},String}[")
    for nm in referenced
        println(io, "    ($nm, \"$(_aot_thunk_symbol(taken, nm))\"),")
    end
    println(io, "]")
    return String(take!(io))
end

"""
    _write_thunk_manifest(output_dir, needed)

Record the thunk set wrap decided on, in JIT mode as well as AOT.

`JITManager` reads `thunk_manifest.json` when the wrapper loads, to compile only
the thunks it lists; without one it compiles a thunk for every function in the
metadata. AOT is handed the same set directly by wrap's last stage
(`wrap_library`), so it never waits on this file.
"""
function _write_thunk_manifest(output_dir::AbstractString, needed)
    needed === nothing && return nothing
    mkpath(output_dir)
    open(joinpath(output_dir, "thunk_manifest.json"), "w") do io
        JSON.print(io, Dict{String,Any}("function_thunks" => sort!(collect(needed)),
                                        "version" => 1), 2)
    end
    return nothing
end

"""
    AOTStageFailed(thunks_lib)

Thrown by the C++ generator when the AOT stage it was handed wrote no thunks
library. `wrap_library` catches it and generates the wrapper again with JIT
dispatch.
"""
struct AOTStageFailed <: Exception
    thunks_lib::String
end

Base.showerror(io::IO, e::AOTStageFailed) =
    print(io, "AOTStageFailed: the AOT stage did not write ", e.thunks_lib)

"""
    _assert_aot_thunks_present(func_text, taken, thunks_lib_path)

Refuse to ship a wrapper that binds AOT thunks the thunks library does not
define.

A slot that resolves to `C_NULL` raises on whichever call the user makes first,
so the library is asked what it defines before the call sites ship. The slots
come from the final text, and the library is the one wrap's AOT stage has just
compiled from this wrapper's own thunk set.

While AOT ran at build, the set was derived twice: by AOT, from a guess or the
manifest an earlier wrap left, and by wrap. A header-inline method that only
became a symbol because some later TU emitted it could be in wrap's set and not
in AOT's. Reported by Clipper2 2.0.1 — 7 of 12 thunk sites missing, the set
growing 1 → 7 when an export TU instantiated more header-inline methods
(`packages/clipper2/GENERATOR-aot-thunk-gap.md`). Now a missing symbol means
the MLIR generator was given it and emitted no thunk.
"""
function _assert_aot_thunks_present(func_text::AbstractString,
                                    taken::Dict{String,String},
                                    thunks_lib_path::AbstractString)
    slots = _aot_thunk_slot_names(func_text, taken)
    isempty(slots) && return nothing

    if isempty(thunks_lib_path) || !isfile(thunks_lib_path)
        error("""
        Wrapper binds $(length(slots)) AOT thunk(s) but the thunks library is missing:
          $(isempty(thunks_lib_path) ? "<no path>" : thunks_lib_path)
        Every `invoke_aot_ptr` call site would raise. wrap() compiles that
        library when `[compile] aot_thunks = true`; turn it off and the generator
        emits the JIT dispatch path instead.""")
    end

    # What the thunks library actually offers. `nm -D` asks ELF's dynamic
    # symbol table; on PE that is an error rather than an empty answer, so this
    # refused to emit ANY wrapper carrying AOT thunks on Windows — the check
    # that exists to catch an unresolved slot could not run at all.
    #
    # The export directory is the same question on PE, and a sharper one than
    # nm: it is exactly what the loader resolves against at the call site.
    defined = _pe_exported_names(thunks_lib_path)
    if defined === nothing
        (out, code) = BuildBridge.execute("nm", ["-D", "--defined-only", thunks_lib_path])
        code == 0 || error("""
        Cannot verify AOT thunks: `nm -D --defined-only $thunks_lib_path` exited $code.
        Refusing to emit a wrapper whose thunk bindings are unverified — an unresolved
        slot is a hard error at the call site, not a fallback.
        $out""")

        defined = _nm_dynamic_names(out)
    end

    missing_syms = [(nm, _aot_thunk_symbol(taken, nm))
                    for nm in slots if !(_aot_thunk_symbol(taken, nm) in defined)]
    isempty(missing_syms) && return nothing

    listed = join(("  $sym" for (_, sym) in missing_syms), "\n")
    error("""
    AOT thunks library is missing $(length(missing_syms)) of $(length(slots)) symbol(s)
    the wrapper binds:
    $listed

    Library: $thunks_lib_path

    These would resolve to C_NULL and raise on first call. The library was
    compiled from this wrapper's own thunk set, so the MLIR generator was asked
    for these thunks and did not emit them. Check that the symbols exist in the
    main library, or set `[compile] aot_thunks = false` to take the JIT dispatch
    path.""")
end

"""
    _dispatch_facts(func_chunks) -> (Dict{String,Symbol}, Dict{String,String})

Classify every emitted function by the tier it actually dispatches through, and
record the Tier-1 kernel each Tier-1 wrapper delegates to.

Read off the FINAL chunks (post-dedup, post-slice-emission), never off the
generator's own bookkeeping — the same discipline as `_tier1_emit_slices!` and
`_assert_cstring_policy`, and for the same reason: a table built from intent
agrees with the bug when intent and emission disagree.
"""
function _dispatch_facts(func_chunks; forwards = Pair{String,String}[])
    # An earlier name `_underscore_legacy_aliases` bound forwards to the new
    # name, whose chunk comes just before: it takes that tier and kernel, at
    # the place the method it replaced had.
    forwards_to = Dict{String,String}(forwards)
    tier = Dict{String,Symbol}()
    kernels = Dict{String,String}()
    unclassified = String[]
    current = ""
    body = IOBuffer()

    finish! = function ()
        isempty(current) && return
        b = String(take!(body))
        # A Tier-1 wrapper delegates to its kernel; the kernel itself carries
        # the llvmcall. Either shape means Tier 1 for the function in hand.
        km = match(r"\b(_TIER1_\w+)\(", b)
        k = km === nothing ? nothing : String(km.captures[1])
        fwd = get(forwards_to, current, nothing)
        if fwd !== nothing && occursin("return $(fwd)(", b) && haskey(tier, fwd)
            k = get(kernels, fwd, nothing)
        end
        t = if fwd !== nothing && occursin("return $(fwd)(", b) && haskey(tier, fwd)
            tier[fwd]
        elseif k !== nothing || occursin("Base.llvmcall(", b)
            :tier1
        # THREE Tier-2 spellings, because AOT has TWO emission shapes and they
        # are not variants of each other:
        #   1. `JITManager.invoke(...)`                    — JIT, any function
        #   2. `JITManager.invoke_aot_ptr(_FPTR_x[], …)`   — AOT, ordinary fn
        #   3. `ccall((:thunk_<mangled>, THUNKS_LIBRARY_PATH), …)`
        #                                                  — AOT, VIRTUAL method
        #
        # Shape 2 was `invoke_aot(THUNKS_HANDLE[], "…")` until eager thunk
        # resolution moved the lookup into `__init__`. Both spellings are matched:
        # `invoke_aot` still exists and is still correct for a caller that has a
        # handle and a name, and a wrapper generated before the change is a file
        # on someone's disk, not a thing that gets migrated.
        # Shape 3 is `GeneratorCpp.jl`'s AOT virtual-dispatch branch and has
        # always been here; `THUNKS_LIBRARY_PATH` is its tell. Shape 2 arrived
        # with `invoke_aot` and this classifier was never taught it, so every
        # AOT-dispatched ORDINARY function matched nothing, fell past the ccall
        # test as well, and was omitted from the table ENTIRELY rather than
        # landing in it wrongly. On a library with no virtual methods what
        # survived was whatever genuinely ccalls — which then read as a UNIFORM
        # Tier-3 wrapper, and `_dispatch_tier_chunk` replaced the whole
        # introspection API with a sentence claiming Tier 3 for a module that
        # was 4/5 thunks. llamacpp shipped that sentence over 2280 call sites.
        #
        # ORDER IS LOAD-BEARING: shape 3 contains `ccall((:`, so this branch
        # must precede the Tier-3 test or every AOT virtual method is filed as
        # a plain ccall. Deleting the `THUNKS_LIBRARY_PATH` term while "fixing"
        # shape 2 does exactly that, silently — test_introspection's AOT
        # fixture is the thing that refuses it.
        elseif occursin("JITManager.invoke(", b) ||
               occursin("JITManager.invoke_aot(", b) ||
               occursin("JITManager.invoke_aot_ptr(", b) ||
               occursin("THUNKS_LIBRARY_PATH", b)
            :tier2
        elseif occursin("ccall((:", b) || occursin("@ccall ", b)
            :tier3
        else
            # A chunk that NAMES the dispatch machinery and matched no branch
            # above means this classifier has fallen behind emission. Recorded
            # and raised after the walk. Keyed on `JITManager.`/`llvmcall`
            # rather than on `ccall`, because an ordinary helper may ccall libc
            # (`memcpy`, `free`) without dispatching to the wrapped library —
            # those, and pure-Julia helpers, correctly classify as nothing and
            # must not be flagged.
            (occursin("JITManager.", b) || occursin("llvmcall", b)) &&
                push!(unclassified, current)
            nothing
        end
        if t !== nothing
            # One Julia name can carry methods on DIFFERENT tiers — a Tier-1
            # primary plus a Tier-3 convenience overload is the common shape (48
            # names across 5 Hub packages: cglm 35, miniaudio 5, llamacpp 3, lz4
            # 3, imgui 2). A last-write-wins Dict answers confidently and
            # WRONGLY for those, which is the failure this whole surface exists
            # to remove. Record the disagreement instead.
            prior = get(tier, current, nothing)
            if prior === nothing
                tier[current] = t
                t === :tier1 && k !== nothing && (kernels[current] = k)
            elseif prior !== t
                tier[current] = :mixed
                delete!(kernels, current)   # no single kernel can answer for it
            elseif t === :tier1 && k !== nothing && !haskey(kernels, current)
                kernels[current] = k
            end
        end
        current = ""
    end

    for chunk in func_chunks, line in eachsplit(String(chunk), '\n')
        m = match(r"^(?:@generated\s+)?function\s+([A-Za-z_][A-Za-z0-9_!]*)\s*\(", line)
        if m !== nothing
            finish!()
            nm = String(m.captures[1])
            # The kernels are an implementation detail the consumer should never
            # have to name — that reach-in is exactly what this replaces.
            current = startswith(nm, "_TIER1_") ? "" : nm
            continue
        end
        isempty(current) || print(body, line, '\n')
        line == "end" && finish!()
    end
    finish!()

    # REFUSE rather than ship a table that is silently short. An omitted
    # function does not merely lose its own row — it can make the remainder
    # look uniform, and a uniform table is emitted as a SENTENCE asserting the
    # tier. That is how a wrong answer here becomes a wrapper that describes
    # itself falsely, so the incomplete case has to be louder than the wrong
    # one.
    if !isempty(unclassified)
        names = join(sort(unique(unclassified)), ", ")
        error("""
              _dispatch_facts could not classify $(length(unique(unclassified))) emitted function(s) \
              that call the dispatch machinery: $names

              A dispatch shape exists that this classifier does not recognise. Add it to
              the tier test — do NOT let these fall out of `DISPATCH_TIER`, because an
              incomplete table reads as uniform and makes the wrapper state a tier it
              does not use.
              """)
    end

    return (tier, kernels)
end

"""
Prepended to the dispatch section of any wrapper that has Tier-2 call sites.

Answers "what is `invoke_aot`?" at the one place the reader is guaranteed to be
standing when they ask it — their own generated wrapper — rather than in a docs
page they reach only after deciding to trust the tool.
"""
const _THUNK_NOTE = """
# ── What a thunk is ───────────────────────────────────────────────────────
# A Tier-2 call goes through a *thunk*: the `extern "C"` shim you would
# hand-write to call this C++ function from C, except RepliBuild generated it
# and compiled it for you. `ccall` cannot express a virtual dispatch, a
# by-value struct return, or a call that may throw — the thunk puts the
# arguments where the C++ ABI wants them, and makes the call.
#
# Thunks are written in RepliBuild's MLIR dialect and compiled from there:
# ahead of time into a companion `_thunks.so` (`[compile] aot_thunks = true`),
# or JIT-compiled when this module loads. Either way the marshalling was
# compiled in rather than decided per call — the cost is one extra call frame
# and an argument array. gdb steps into the generated thunk by file and line.

"""

"""
    _dispatch_tier_chunk(tier, kernels) -> String

Emit `DISPATCH_TIER` (what was emitted) and `dispatch_tier(f)` (what actually
runs). Generated inline, because a wrapper cannot depend on RepliBuild at
runtime.
"""
function _dispatch_tier_chunk(tier::Dict{String,Symbol}, kernels::Dict{String,String})::String
    isempty(tier) && return ""
    entries = join(("    :$(k) => :$(tier[k])," for k in sort(collect(keys(tier)))), "\n")

    # A UNIFORM TABLE IS A CONSTANT — emit a sentence, not 100 rows.
    #
    # `dispatch_tier` exists to answer "which tier does this go through?". When
    # every wrapped function has the same answer the question is already
    # answered, and the table is one fact repeated once per function: cjson with
    # slicing off emitted 100 rows of `=> :tier3` plus a lookup that could
    # return only `:tier3` or `:unknown`.
    #
    # Keyed on UNIFORMITY rather than on language, though for C the two coincide:
    # the C generator has no Tier-2 dispatch path at all (0 `JITManager.invoke`
    # across all 14 C packages), so C with `[wrap.tier1] enable = false` is
    # necessarily all-Tier-3. Gating on `language == :c` would also strip C++
    # wrappers, where a tier2/tier3 mix is real information. Uniformity asks the
    # question directly and stays correct if either generator gains a tier.
    #
    # Consequence, deliberate: a wrapper in this state has no `DISPATCH_TIER` and
    # no `dispatch_tier`. Consumers asserting `dispatch_tier(:f) === :tier1` get
    # an UndefVarError rather than a confident `:tier3` — louder, and those
    # assertions are stale by construction once a package is unbolted.
    # `isempty(kernels)` is load-bearing and NOT redundant with uniformity: a
    # wrapper whose table is uniformly `:tier1` still needs the probe, because
    # Tier 1 is the one tier whose emitted intent can disagree with what runs —
    # a missing slice file, an unresolvable declare or output-mode generation all
    # demote it to ccall. Gating on uniformity alone deleted `dispatch_tier` from
    # exactly the wrapper that most needs it; caught by test_introspection's
    # single-function all-tier1 fixture.
    tiers = unique(values(tier))

    # The first thing a C++ user meets in their own wrapper is `invoke_aot` at
    # every call site — `is_ccall_safe` routes anything not marked `noexcept` to
    # Tier 2, so a C++ module is mostly thunk calls. This is where that question
    # gets asked, so this is where it is answered. Emitted only when the wrapper
    # HAS Tier-2 call sites; a pure-ccall wrapper never mentions thunks.
    note = (:tier2 in tiers || :mixed in tiers) ? _THUNK_NOTE : ""

    if isempty(kernels) && length(tiers) == 1
        only_tier = first(tiers)
        return """
        $note# ── Dispatch ──────────────────────────────────────────────────────────────
        # Every function in this module dispatches through $(only_tier === :tier3 ?
            "Tier 3 (`ccall` straight into the library)" :
            (only_tier === :tier2 ? "Tier 2 (MLIR thunk)" : "Tier 1 (sliced `llvmcall`)")).
        # No `DISPATCH_TIER` table and no `dispatch_tier` probe are emitted: with a
        # single possible answer there is nothing to look up. A mixed-tier wrapper
        # emits both.

        """
    end

    # NO TIER-1 KERNELS ⇒ NO TIER-1 MACHINERY. Everything below the table exists
    # to answer "did this kernel's @generated body actually splice llvmcall, or
    # did it demote?" — a question with no referent when no kernel was emitted.
    # Without this branch a `[wrap.tier1] enable = false` wrapper still shipped an
    # empty `_TIER1_KERNEL`, a `code_typed` probe that could never fire, and a
    # docstring about bitcode slices.
    #
    # The emitted table is the whole truth here, so `dispatch_tier` is a lookup.
    # It also drops the output-mode `:deferred` guard, deliberately: that guard
    # exists because probing a Tier-1 kernel FORCES generation and would freeze a
    # worker's answer into the pkgimage. With nothing to probe the answer is
    # static, so `const T = dispatch_tier(:f)` at module scope is now safe and
    # correct — a behavioural difference between tier1-on and tier1-off wrappers,
    # and the tier1-off one is the stronger guarantee.
    if isempty(kernels)
        return """
        $note# ── Dispatch introspection ────────────────────────────────────────────────
        # What the generator emitted for each function. Tier 2 is an MLIR thunk,
        # Tier 3 a plain ccall. This wrapper has no Tier-1 (sliced) call sites, so
        # the table is exhaustive and needs no runtime probe.
        const DISPATCH_TIER = Dict{Symbol,Symbol}(
        $entries
        )

        \"\"\"
            dispatch_tier(f) -> Symbol

        Which tier `f` dispatches through: `:tier2` (MLIR thunk), `:tier3`
        (`ccall`), or `:unknown` for a name this module did not wrap. Accepts the
        function or its `Symbol`.

        This wrapper was generated with per-function bitcode slicing disabled, so
        no call site can demote at runtime and this is a plain lookup — unlike a
        Tier-1-enabled wrapper, where the answer must be probed and is refused
        during precompilation.
        \"\"\"
        function dispatch_tier(f)
            # Every Base name qualified: this module's namespace belongs to the
            # LIBRARY, which is free to export `get`, `nameof`, `string`…
            name = f isa Symbol ? f : Base.nameof(f)
            return Base.get(DISPATCH_TIER, name, :unknown)
        end

        """
    end

    kentries = join(("    :$(k) => :$(kernels[k])," for k in sort(collect(keys(kernels)))), "\n")

    return """
    # ── Dispatch introspection ────────────────────────────────────────────────
    # What the generator EMITTED for each function. Tier 1 is `Base.llvmcall` on
    # a per-function bitcode slice, Tier 2 an MLIR thunk, Tier 3 a plain ccall.
    const DISPATCH_TIER = Dict{Symbol,Symbol}(
    $entries
    )

    # Tier-1 wrappers delegate to these `@generated` kernels. Private: ask
    # `dispatch_tier` instead of naming one.
    const _TIER1_KERNEL = Dict{Symbol,Symbol}(
    $kentries
    )

    \"\"\"
        dispatch_tier(f) -> Symbol

    Which tier `f` **actually** dispatches through right now: `:tier1`
    (`Base.llvmcall` on a bitcode slice), `:tier2` (MLIR thunk), `:tier3`
    (`ccall`), `:unknown` for a name this module did not wrap, or `:mixed` when
    this name carries methods on more than one tier — typically a Tier-1 primary
    plus a Tier-3 convenience overload, where no single answer is true. Ask
    about a name that resolves to one method, or read the emitted source.

    Differs from `DISPATCH_TIER[nameof(f)]`, which is what the generator emitted.
    The two disagree exactly when a Tier-1 kernel demotes — a missing `slices/`
    directory, an unresolvable declare, or generation inside a precompile worker
    — and the demoted answer is the honest one, because that is the code that
    will run. Accepts the function or its `Symbol`.

    Answering for a Tier-1 function forces its kernel to generate — that is what
    makes the answer real rather than declared, and it is also why this is **not
    a read-only call**.

    Returns `:deferred` during precompilation and refuses to probe. A Tier-1
    kernel generating inside a precompile worker deliberately splices its `ccall`
    body, so an answer taken there would describe the worker and not the session
    that runs: `const T = dispatch_tier(:f)` at module scope would freeze
    `:tier3` into the pkgimage for a function that re-generates to `llvmcall` on
    load. **Ask at runtime**, in the session whose behaviour you care about.
    \"\"\"
    function dispatch_tier(f)
        # OUTPUT MODE: refuse, do not probe. Two reasons, both measured.
        # (1) The answer would be frozen and WRONG — a Tier-1 kernel generating
        #     inside a precompile worker deliberately splices its ccall body, so
        #     `const T = dispatch_tier(:f)` at module scope bakes :tier3 into the
        #     pkgimage while the same function re-generates to llvmcall in the
        #     next session. Verified with an observer/control package pair.
        # (2) Probing FORCES that generation. This function looks read-only and
        #     is not; making it inert here keeps an introspection call from
        #     having any effect on the code that ships.
        # `ccall` is syntax, not a binding — it cannot be shadowed and must not
        # be qualified. Same spelling the Tier-1 kernels already use.
        ccall(:jl_generating_output, Cint, ()) == 1 && return :deferred
        # Every Base name here is qualified: this module's namespace belongs to
        # the LIBRARY, which is free to export `get`, `string`, `methods`… (see
        # _assert_base_calls_qualified — llama.cpp already takes `error`, `all`,
        # `stat` and `symlink`).
        name = f isa Symbol ? f : Base.nameof(f)
        t = Base.get(DISPATCH_TIER, name, :unknown)
        t === :tier1 || return t
        kern = Base.get(_TIER1_KERNEL, name, nothing)
        kern === nothing && return :tier1
        fn = Base.getfield(@__MODULE__, kern)
        ms = Base.collect(Base.methods(fn))
        Base.isempty(ms) && return :tier1
        ct = try
            Base.code_typed(fn, Base.tuple_type_tail(ms[1].sig))
        catch
            return :tier1
        end
        return (!Base.isempty(ct) && Base.occursin("llvmcall", Base.string(ct))) ? :tier1 : :tier3
    end

    """
end

"""
    _layout_chunk(dwarf_structs, emitted_names, sanitize) -> String

Emit the byte sizes and member offsets the generator read from DWARF, for the
types this module actually declares.

Scoped to `emitted_names` on purpose: a struct the wrapper never declared is not
something a caller can name, and llama.cpp's metadata carries 2864 of them
(mostly libstdc++ internals).

**`sanitize` must be the caller's OWN type-name sanitizer** — the one that
produced the emitted struct names — not a re-implementation. The first version
of this re-derived the spelling with a generic `[^A-Za-z0-9_] => "_"`, which
differs from both generators on any templated or scoped name: they collapse
`_+` and trim, so `ImChunkStream<ImGuiTableSettings>` emits as
`ImChunkStream_ImGuiTableSettings` while the generic rule yields a trailing
underscore. The mismatch failed the `emitted_names` gate and dropped the type
SILENTLY — 100 of imgui's 262 declared structs, 29 of tinyxml2's 42, i.e.
precisely the templated types whose size a caller cannot compute any other way.
"""
function _layout_chunk(dwarf_structs, emitted_names, sanitize;
                       aliases::AbstractVector{<:Pair} = Pair{String,String}[],
                       field_name::Union{Nothing,Function} = nothing,
                       fields::AbstractDict = Dict{String,Set{String}}(),
                       member_keys::AbstractDict = Dict{String,Dict{String,String}}())::String
    _num(v) = v isa Integer ? Int(v) :
        (let s = string(v); startswith(s, "0x") ? parse(Int, s[3:end], base=16) : parse(Int, s) end)

    sizes = String[]
    offsets = String[]
    # Per struct, the C spelling of each member whose field Julia names
    # differently, and that field (`type` => `type_`): see `member_key` below.
    c_names = String[]
    alias_c_names = String[]
    # A class-nested type's qualified name (`_nested_type_aliases`) keys the
    # same facts, after the names the tables always had.
    alias_of = Dict{String,Vector{String}}()
    for (alias, name) in aliases
        push!(get!(() -> String[], alias_of, String(name)), String(alias))
    end
    alias_sizes = String[]
    alias_offsets = String[]
    for key in sort(collect(keys(dwarf_structs)))
        info = dwarf_structs[key]
        info isa AbstractDict || continue
        name = String(sanitize(String(key)))
        name in emitted_names || continue
        bs = try _num(get(info, "byte_size", 0)) catch; 0 end
        bs > 0 || continue
        push!(sizes, "    :$(name) => $(bs),")
        for a in get(alias_of, name, String[])
            push!(alias_sizes, "    :$(a) => $(bs),")
        end

        members = String[]
        own_keys = Set{String}()
        spelled = Tuple{String,String,Int}[]     # (C spelling, field, offset)
        struct_fields = get(fields, name, nothing)
        for m in get(info, "members", [])
            m isa AbstractDict || continue
            raw = String(get(m, "name", ""))
            isempty(raw) && continue
            # Member names come from DWARF and are NOT all Julia identifiers:
            # a polymorphic class carries a synthesized `_vptr$Class`, and `$`
            # in a `const` Dict literal is interpolation — `UndefVarError: $`
            # at module load, taking the whole wrapper with it. (The existing
            # `getproperty` branches emit the same raw name, but inside a
            # function body, so it only bites the caller who asks for that
            # field. This table is evaluated eagerly, so it must be clean.)
            mn = _sanitize_type_name_for_layout(raw)
            # The key is the name the struct gives the member (2026-12-06).
            # A struct of fields names it through the generator's own
            # identifier function (`field_name`: C's `type` is the field
            # `type_`), and this table used to key the C spelling, so
            # `member_offset(:cJSON, :type_)` was refused for the field
            # `fieldnames` shows. The C spelling stays a key of the same
            # offset: it worked up to 4.6.1. A byte blob reads its members
            # at the C spelling, and keeps it: the field name counts only
            # where the emitted struct has that field.
            key = mn
            if field_name !== nothing && struct_fields !== nothing
                f = String(field_name(replace(raw, '$' => '_')))
                f in struct_fields && !(f in own_keys) && (key = f)
            end
            # A byte blob has one field, `_data`: its members are keyed by the
            # names its accessors answer (`_blob_member_name`), which is the C
            # spelling wherever that is a symbol, so only a member like
            # `_vptr$_Base` (`_vptr_Base`; the C spelling `_vptr__Base` stays a
            # key below) moves.
            let k = get(get(member_keys, name, Dict{String,String}()), raw, nothing)
                k === nothing || k in own_keys || (key = k)
            end
            (isempty(key) || !(isletter(key[1]) || key[1] == '_')) && continue
            off = try _num(get(m, "offset", -1)) catch; -1 end
            off < 0 && continue
            key in own_keys && continue
            push!(own_keys, key)
            push!(members, ":$(key) => $(off)")
            key == mn || push!(spelled, (mn, key, off))
        end
        # The C spellings, after the struct's own names; never one that is
        # also a field's name, nor one `:` would read as a Bool.
        renamed = String[]
        for (c, f, off) in spelled
            (isempty(c) || !(isletter(c[1]) || c[1] == '_')) && continue
            (c in own_keys || c in ("true", "false")) && continue
            push!(own_keys, c)
            push!(members, ":$(c) => $(off)")
            push!(renamed, ":$(c) => :$(f)")
        end
        isempty(members) || push!(offsets, "    :$(name) => Dict{Symbol,Int}($(join(members, ", "))),")
        isempty(renamed) || push!(c_names, "    :$(name) => Dict{Symbol,Symbol}($(join(renamed, ", "))),")
        if !isempty(members)
            for a in get(alias_of, name, String[])
                push!(alias_offsets, "    :$(a) => Dict{Symbol,Int}($(join(members, ", "))),")
                isempty(renamed) ||
                    push!(alias_c_names, "    :$(a) => Dict{Symbol,Symbol}($(join(renamed, ", "))),")
            end
        end
    end
    isempty(sizes) && return ""
    append!(sizes, sort!(alias_sizes))
    append!(offsets, sort!(alias_offsets))
    append!(c_names, sort!(alias_c_names))

    # Where a member's field has another name than its C spelling, the table
    # of those spellings, and an error that lists the names the struct has.
    # Without one, the text is what it always was.
    c_names_table = isempty(c_names) ? "" : """

    # Members whose Julia field is not their C name (C's `type` is the field
    # `type_`). STRUCT_OFFSETS has both names, and `member_offset` takes both.
    const STRUCT_MEMBER_C_NAMES = Dict{Symbol,Dict{Symbol,Symbol}}(
    $(join(c_names, "\n"))
    )
    """
    members_listed = isempty(c_names) ?
        "Base.join(Base.sort(Base.string.(Base.keys(ms))), \", \")" :
        "Base.join(Base.sort(Base.string.(Base.setdiff(Base.keys(ms), Base.keys(Base.get(STRUCT_MEMBER_C_NAMES, s, Base.Dict{Symbol,Symbol}()))))), \", \")"
    member_doc = isempty(c_names) ? "" : """

    `member` is the field's name; a member's C name works too where Julia
    names the field differently (`STRUCT_MEMBER_C_NAMES`).
    """

    return """
    # ── Layout facts (from DWARF, as emitted) ────────────────────────────────
    # The sizes and offsets this module was generated from. Exposed because
    # callers need them for the cases the type system cannot cover — stack
    # space for an in-place constructor, and reading a member through an opaque
    # pointer the API hands back as `Ptr{Cvoid}`. Previously every consumer
    # re-parsed `compilation_metadata.json` to recover them.
    const STRUCT_SIZES = Dict{Symbol,Int}(
    $(join(sizes, "\n"))
    )

    const STRUCT_OFFSETS = Dict{Symbol,Dict{Symbol,Int}}(
    $(join(offsets, "\n"))
    )
    $(c_names_table)
    \"\"\"
        struct_size(name) -> Int

    Byte size of a wrapped struct, as DWARF reported it. Throws for an unknown
    name rather than returning 0, which would silently under-allocate.
    \"\"\"
    function struct_size(name)
        s = Base.Symbol(name)
        Base.haskey(STRUCT_SIZES, s) || Base.error(Base.string(
            "struct_size: no layout for ", s, ". ",
            Base.length(STRUCT_SIZES), " struct(s) known; see STRUCT_SIZES."))
        return STRUCT_SIZES[s]
    end

    \"\"\"
        member_offset(name, member) -> Int

    Byte offset of `member` within a wrapped struct. For structs with named
    Julia fields prefer `getproperty`; this is for reading through a raw pointer.
    $(member_doc)\"\"\"
    function member_offset(name, member)
        s = Base.Symbol(name); m = Base.Symbol(member)
        Base.haskey(STRUCT_OFFSETS, s) || Base.error(Base.string(
            "member_offset: no layout for ", s, "."))
        ms = STRUCT_OFFSETS[s]
        Base.haskey(ms, m) || Base.error(Base.string(
            "member_offset: ", s, " has no member ", m, ". Members: ",
            $(members_listed)))
        return ms[m]
    end

    """
end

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
        name in emitted_names || continue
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
        target in emitted_names || continue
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
        (o === nothing || o == k) && continue
        new = "Managed" * jl(k)
        new in taken && claim!("Managed" * jl(o), new)
    end
    for (fn, d, b) in upcasts
        od = old_key(d)
        od === nothing && continue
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
        (old == name || isempty(old)) && continue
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
        raw == declared && continue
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

# Layout keys come from DWARF and carry C++ spellings; the emitted Julia type
# name is what a caller can actually name, so the table is keyed on that.
_sanitize_type_name_for_layout(s::AbstractString) =
    replace(String(s), r"[^A-Za-z0-9_]" => "_")

# =============================================================================
# DUPLICATE-METHOD DEDUPLICATION (package-precompilation safety)
# -----------------------------------------------------------------------------
# Distinct C++ symbols can collapse to the SAME Julia function name and
# argument signature: destructor D1/D2 pairs both become `X_destroy_X(this)`
# (D0 is `X_delete_X`, its own name since 2026-11-14),
# and overloads whose parameter types all map to `::Any` (e.g. a const char*
# and a std::string_view overload) become textually identical methods. At
# script include() that is a benign last-definition-wins warning — but under
# PACKAGE PRECOMPILATION method overwriting is a hard ERROR, so a generated
# wrapper vendored into a package would refuse to precompile (found live
# vendoring the box2d wrapper, 2026-07-19).
#
# The fix preserves include()'s observable semantics exactly: keep the LAST
# definition of each colliding signature and drop the earlier ones (with
# their docstrings, since a chunk is docstring + definition).
# =============================================================================

const _FUNC_SIG_RE = r"^function\s+([A-Za-z_][A-Za-z0-9_!.]*)\((.*?)\)(?:::\S.*)?\s*$"m

"""
    _split_toplevel_commas(s) -> Vector{SubString}

Split on commas at bracket depth 0. A parameter's TYPE may contain commas —
`Union{AbstractString,Cstring}`, `NTuple{8,UInt8}`, `Dict{Symbol,Int}` — and a
flat `split(s, ',')` turns one argument into two, silently changing the
dispatch key this module keys dedup on. Depth is tracked over `{}`, `()` and
`[]` and clamped at 0 so an unbalanced closer can't drive it negative.
"""
function _split_toplevel_commas(s::AbstractString)
    parts = SubString{String}[]
    str = String(s)
    depth = 0
    start = 1
    for (i, c) in pairs(str)
        if c in ('{', '(', '[')
            depth += 1
        elseif c in ('}', ')', ']')
            depth = max(0, depth - 1)
        elseif c == ',' && depth == 0
            push!(parts, SubString(str, start, prevind(str, i)))
            start = nextind(str, i)
        end
    end
    push!(parts, SubString(str, start))
    return parts
end

# The Julia type each C alias names on this host, by name: `Cint` → `Int32`.
# The aliases are not injective per host: `Cint === Clong` on LLP64 (Windows),
# `Clong === Clonglong` and `Culong === Csize_t` on LP64 (Linux). Two spellings
# of one width are one dispatch signature, and a module that defines it twice
# is "Method overwriting is not permitted during Module precompilation" in
# every consumer (2026-10-31). Anything that predicts or compares a signature
# compares these, never the spellings: `_integer_width_overloads` decides
# strictness by them, and `_method_sig_keys` keys by them.
const _C_ALIAS_CONCRETE = Dict{String,String}(
    n => string(getfield(Base, Symbol(n))) for n in
    ("Cchar", "Cuchar", "Cshort", "Cushort", "Cint", "Cuint", "Clong", "Culong",
     "Clonglong", "Culonglong", "Csize_t", "Cssize_t", "Cintmax_t", "Cuintmax_t",
     "Cptrdiff_t", "Cwchar_t", "Cfloat", "Cdouble"))

"The concrete type name a C alias stands for on this host; any other name as is."
_concrete_ctype(t::AbstractString) = get(_C_ALIAS_CONCRETE, String(t), String(t))

"A signature type with every C alias in it spelled concretely (`Ptr{Csize_t}` → `Ptr{UInt64}`)."
_concrete_sig_type(t::AbstractString) =
    replace(String(t), r"\b[A-Z][A-Za-z0-9_]*\b" => s -> get(_C_ALIAS_CONCRETE, s, s))

"""
    _C_INTEGER_PARAM

The Julia type a C wrapper's integer parameter takes: any `Integer`, and any
enum. C converts an enumerator to an integer silently and APIs are written
for that: raylib declares `enum KeyboardKey` and `bool IsKeyDown(int key)`,
and every raylib program says `IsKeyDown(KEY_SPACE)`. An open enum is not an
`Integer` (so `KEY_SPACE + 1` stays an error), and `::Integer` refused the
call before the body's `Cint(key)`, which Base defines for every `Enum`, ran.
GeneratorC and the C arm of the shared varargs path spell the position
through this. C++ keeps `Integer`: an overload set can hold `f(int)` beside
`f(E)`, whose `::Any` method this union would take the enum from.
"""
const _C_INTEGER_PARAM = "Union{Integer, Base.Enum}"

"""
The ccall types a C wrapper relaxes to `_C_INTEGER_PARAM` and converts in the
body: the C aliases, and the fixed-width types the metadata spells for
`int32_t`, `uint8_t` and the rest. Without the second group `add_i32(10, 32)`
was a MethodError (an `Int` literal is not an `Int32`), and so was an
enumerator. GeneratorC and the C arm of the varargs path read this one list.
"""
const _C_INTEGER_PARAM_CTYPES = ("Cint", "Cuint", "Clong", "Culong", "Cshort", "Cushort",
                                 "Clonglong", "Culonglong", "Csize_t", "Cssize_t",
                                 "Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32", "Int64", "UInt64",
                                 "Cchar")

"""
    _char_param_ctype(julia_type, c_type) -> String

The ccall type of a parameter taken BY VALUE as a character type, from its C
spelling: plain `char` is `Cchar`, the host's `char` (`Int8` on x86-64,
`UInt8` on AArch64), and `signed char` is `Int8` on every host. The metadata
spells a plain `char` parameter `UInt8` (the parameter map's answer, which
`char*` positions rely on) and `signed char` `Cchar`, and `ccall` extends an
`i8` by the Julia type's sign: a `UInt8` is passed `zeroext` where clang's
callee reads a `char` `signext` on x86-64. Any other parameter keeps
`julia_type`, a pointer to `char` included. Both generators' parameter step
(`_ccall_param_type`) asks this, so a re-wrap fixes old metadata.
"""
function _char_param_ctype(julia_type::AbstractString, c_type::AbstractString)::String
    ct = strip(replace(String(c_type), r"\b(?:const|volatile)\b" => ""))
    ct == "char" && julia_type in ("UInt8", "Int8", "Cchar") && return "Cchar"
    ct == "signed char" && julia_type in ("Int8", "Cchar") && return "Int8"
    return String(julia_type)
end

"""
    _integer_arg_conversion(ctype, name) -> String

The expression a wrapper body converts an integer argument `name` to its C
type `ctype` with. `Cint(x)` for every integer but plain `char`: C converts
any integer to a `char` implicitly, and `char` is signed on one host and
unsigned on another, so `0x41`, `65` and `Cchar(65)` are one argument, and so
are `250` and `Cchar(-6)` on a signed-`char` host. Any value that is a valid
`char` or a valid byte (-128..255) is taken as its byte; anything else is an
`InexactError`. An enum passes through `Integer`, as `Cint(e)` does. The C
generator, the C arm of the varargs path, and both C++ bodies (`ccall` and
Tier 2) convert through this.
"""
_integer_arg_conversion(ctype::AbstractString, name::AbstractString) =
    ctype == "Cchar" ?
        "(let v = Base.Integer($name); -128 <= v <= 255 || Base.throw(Base.InexactError(:Cchar, Cchar, $name)); v % Cchar end)" :
        "$ctype($name)"

"""
    _open_enum_type_names(chunks) -> Set{String}

The enum types of an enum section (`_EnumChunk`s) that are open enums
(`_open_enum_chunk`), an alias of one included: every pending enum but a
bitmask, which is an integer alias (`_is_bitflag_enum`, decided on the same
values the renderer decides on).
"""
function _open_enum_type_names(chunks)::Set{String}
    open = Set{String}(c.name for c in chunks
                       if c isa _PendingEnum && !_is_bitflag_enum(last.(c.members)))
    for c in chunks
        c isa _PendingEnumAlias && c.canonical in open && push!(open, c.name)
    end
    return open
end

"""
    _bitflag_enum_type_bases(chunks) -> Dict{String,String}

The enum types of an enum section that are bitmasks, emitted as an integer
alias (`_bitflag_enum_chunk`, decided on the same values the renderer decides
on), each with the integer type it is an alias of; an alias of one included.

A C wrapper's parameter of such a type takes any integer, as one of the C
integer types does (`_C_INTEGER_PARAM`), converted to that type by
`_integer_arg_conversion`, which range-checks (2026-12-06). It was the alias
itself, which is exactly the integer type: libvterm's `vterm_keyboard_key(vt,
KEY_ENTER, 0)` was a `MethodError`, since `mod::VTermModifier` is
`mod::UInt32` and `0` is an `Int`, while every plain integer and open-enum
parameter beside it took the `0`.
"""
function _bitflag_enum_type_bases(chunks)::Dict{String,String}
    out = Dict{String,String}()
    for c in chunks
        c isa _PendingEnum && !isempty(c.members) && _is_bitflag_enum(last.(c.members)) &&
            (out[c.name] = c.julia_underlying)
    end
    for c in chunks
        c isa _PendingEnumAlias && haskey(out, c.canonical) && (out[c.name] = out[c.canonical])
    end
    return out
end

"""
    _bitfield_signed_type(member, dwarf_structs) -> Union{Nothing,String}

The Julia type a SIGNED bitfield is read as, or `nothing` for one read as
unsigned. A bitfield's value is its declared type's: `int c:7` holds
-64..63, `unsigned d:17` 0..131071. The type is the member's declared one
(`Cint`, `Int64`), plain `char` the host's (`Cchar`), and an enum's its
underlying integer's (`__enum__<name>`'s `julia_type`), which is how the
compiler reads an enum bitfield. A width the type cannot hold (C++ allows
`int x:40`) is `nothing`, as are `bool` and every unsigned type.
"""
function _bitfield_signed_type(member, dwarf_structs)::Union{Nothing,String}
    bits = get(member, "bit_size", 0)
    bits isa Integer || return nothing
    ct = String(strip(replace(String(get(member, "c_type", "")), r"\b(?:const|volatile)\b" => "")))
    t = if ct == "char"
        "Cchar"
    elseif ct == "signed char"
        "Int8"
    else
        name = replace(ct, r"^enum\s+" => "")
        key = "__enum__" * name
        haskey(dwarf_structs, key) || (key = "__enum__" * last(split(name, "::")))
        haskey(dwarf_structs, key) ? String(get(dwarf_structs[key], "julia_type", "")) :
                                     String(get(member, "julia_type", ""))
    end
    width = get(Dict("Int8" => 8, "Int16" => 16, "Int32" => 32, "Int64" => 64), _concrete_ctype(t), 0)
    return 1 <= bits <= width ? t : nothing
end

"""
    _bitfield_sign_extend(raw, bits, T) -> String

The expression reading a signed bitfield from `raw`, the field's `bits` bits
as an unsigned integer: shifted to the top of 64 bits and back as `Int64`,
an arithmetic shift, then narrowed to `T` (which holds it:
`_bitfield_signed_type`).
"""
_bitfield_sign_extend(raw::AbstractString, bits::Integer, T::AbstractString) =
    "(Base.reinterpret(Int64, Base.UInt64($raw) << $(64 - bits)) >> $(64 - bits)) % $T"

"""
    _bitfield_signed_store(setter, bits, T) -> String

The first lines of a signed bitfield's setter: a value outside the field's
range (-2^(bits-1) .. 2^(bits-1)-1) is an `InexactError`, as a conversion
to a type that narrow would be, and one inside is rebound to its two's
complement bits, which the setter's unsigned store takes as it takes an
unsigned field's value.
"""
function _bitfield_signed_store(setter::AbstractString, bits::Integer, T::AbstractString)
    lo = -(Int128(1) << (bits - 1))
    hi = (Int128(1) << (bits - 1)) - 1
    mask = (UInt128(1) << bits) - 1
    return "    ($lo <= v <= $hi) || Base.throw(Base.InexactError(:$setter, $T, v))\n" *
           "    v = (v % UInt64) & Base.UInt64($mask)\n"
end

"""
    _method_sig_keys(chunk) -> Vector{String}

Dispatch-significant signature keys (`name(argtype,argtype,…)`) for every
top-level `function` definition in an emitted code chunk. Keyword arguments
and default values are ignored — they don't participate in dispatch. A C
alias is keyed by the type it names on this host (`_concrete_sig_type`), so
`x::Clong` and `x::Clonglong` are one key where they are one type.
"""
function _method_sig_keys(chunk::AbstractString)
    keys = String[]
    for m in eachmatch(_FUNC_SIG_RE, chunk)
        name = m.captures[1]
        args = first(split(m.captures[2], ';'; limit=2))   # drop kwargs
        argtypes = String[]
        if !isempty(strip(args))
            for a in _split_toplevel_commas(args)
                a = strip(first(split(a, '='; limit=2)))   # drop default value
                isempty(a) && continue
                push!(argtypes, occursin("::", a) ?
                      _concrete_sig_type(strip(last(split(a, "::"; limit=2)))) : "Any")
            end
        end
        push!(keys, string(name, "(", join(argtypes, ","), ")"))
    end
    return keys
end

"""
    _dtor_variant_group(mangled) -> Union{String,Nothing}

The class prefix of an Itanium destructor symbol (`_ZN4ggml3cpu17extra_buffer_typeD2Ev`
→ `_ZN4ggml3cpu17extra_buffer_type`), or `nothing` if this is not one.

D0/D1/D2 are the deleting / complete-object / base-object variants of ONE
destructor. They are distinct symbols with distinct addresses, so the dedup
sees them as distinct C++ entry points. D1 and D2 collapse to one Julia method
(`<X>_destroy_<X>`) by construction, and dropping the extra is exactly right;
D0 has its own name since 2026-11-14 (`<X>_delete_<X>`, `_is_deleting_destructor`)
and never collides. Grouping them out is what lets the drop report name the
cases that are NOT expected.
"""
function _dtor_variant_group(mangled::AbstractString)
    m = match(r"^(.*?)D[0-2]Ev$", mangled)
    m === nothing ? nothing : m.captures[1]
end

"""
    _is_deleting_destructor(mangled) -> Bool

Whether `mangled` is an Itanium deleting destructor (`…D0Ev`): the variant the
vtable holds for `delete p`, which runs `~X()` and then the class's
`operator delete`. MinGW mangles the same way, so the rule holds on Windows by
the symbol; MSVC's scalar deleting destructors never reach this code.
"""
_is_deleting_destructor(mangled::AbstractString) = occursin(r"D0Ev$", mangled)

"""
    _dedup_method_chunks(chunks) -> Vector{String}

Drop emitted chunks any of whose `function` signatures is redefined by a LATER
chunk, so the generated module contains exactly one definition per dispatch
signature. Required for the wrapper to precompile inside a package.

A chunk is one C++ function's wrapper and may define several Julia functions
(`f` and `f_ptr` for a C string return, `f` and `f_held` for an array). It is
dropped whole when ANY of them is taken, not only when all are: kept for the
ones that are free, it defines the taken one a second time, and the final
guard (`_assert_no_duplicate_methods`) then refuses the whole wrapper. ROOT's
Core was refused for exactly one such pair (`TDataType::GetTypeName()`, which
returns a `TString`, beside the static `GetTypeName(EDataType)`, which returns
a C string and so brings `_ptr`). The siblings of a dropped function go with
it: `f_ptr` beside an `f` that calls another C++ function would be worse than
neither.

**Two different C++ names are never a pick** (2026-12-12). Where the chunks
defining one signature come from functions the derivation itself named alike
(no `[wrap.rename]` chose the name) and their C++ names differ (`_NamePlan`'s
`identity`: `ns::f` against a global `ns_f`, `C::get<bool>` against
`C::get_bool`, `end` against `end_`), the name is the function's whose own
C++ spelling it is, the one with the fewest runs of punctuation in its
qualified name (`_punctuation_runs`: the global `ns_f`, the member
`get_bool`); the others are dropped and a `wrap:` line names them. Where the
fewest is shared, every one is dropped: a Julia caller of that name could
mean either. Overloads of one C++ name, its `const`
twin, its destructor variants and its default-argument entry points share an
identity and are deduplicated as before.

**Two functions that read their arguments as different C++ types are never
one method** (`distinct(lost, kept)`, by mangled symbol; the default answers
`false`, which is the dedup as it was). A position spelled `::Any` takes
anything, so the function kept would be given what a caller meant for the
other and read it as its own type: tinygltf's `Value(const Array&)` was kept
for `Value(const Object&)`, and a `std::map` was read as a `std::vector`
(2026-12-11). There neither is bound under the shared signature: the chunk
that claimed it goes too, with every chunk it took a signature from, and one
`wrap:` line names them (`describe` gives each symbol's spelling there). A
trap stub is not asked: it calls nothing.

**Members of different classes are refused by symbol, before the rest**
(`refuse`: symbol => the C++ functions to name, 2026-12-12). The overload
prediction makes such members' receivers strict, each its own class's
object (`_receiver_collision_groups`), so they are no longer one signature
and reach no rule here. Those whose objects that cannot tell apart (a class
with no Julia type, two classes spelled alike) are in `refuse`: each
signature their chunks define is bound by none of them and gets one stub
naming every member of the set, unless a function still bound defines it.
This runs before the name rule because the name rule picks a keeper by
spelling, and between members of two classes either keeper runs on the
other class's objects; and before `distinct`, which compares only the
chunks that collide, where a lone untyped receiver collides with nothing.

**Which rule runs first** (2026-12-12). After `refuse`,
`_refuse_shared_names!` decides between DIFFERENT C++ names before
anything else, and the chunks it leaves
out claim nothing and collide with nothing (`keep[i] || continue` in the
walk below). Only then is `distinct` asked, and only of the chunks left: a
function the name rule left out cannot turn the function that kept the
name into a refusal stub, and a signature the name rule refused whole has
no claim left, so it gets no second stub. A forwarder of an earlier name
(`_underscore_legacy_aliases`, "The earlier name of …") carries no
`Mangled symbol` line, so `_chunk_mangled_symbol` reads it as no function
and `distinct` is never true for it: it forwards to one function, and is
written only where its signature is free.
"""
function _dedup_method_chunks(chunks::Vector{String}; distinct = (_, _) -> false, describe = identity,
                              refuse = Dict{String,Vector{String}}())
    seen = Set{String}()
    keep = trues(length(chunks))
    # Refused before anything else (`refuse`, by symbol): each signature such
    # a chunk defines is bound to none of the symbols it names.
    refused_first = Dict{String,Set{String}}()
    if !isempty(refuse)
        for i in eachindex(chunks)
            group = get(refuse, _chunk_mangled_symbol(chunks[i]), nothing)
            group === nothing && continue
            keep[i] = false
            for k in unique(_method_sig_keys(chunks[i]))
                union!(get!(() -> Set{String}(), refused_first, k), String.(group))
            end
        end
    end
    _refuse_shared_names!(keep, chunks)
    # Which chunk claimed each signature, so a drop can name what shadowed it.
    claimed_by = Dict{String,String}()
    claimed_at = Dict{String,Int}()
    dropped = Tuple{String,String,String}[]   # (signature, dropped symbol, kept symbol)
    dropped_at = Tuple{Int,Int}[]             # (dropped chunk, claiming chunk), beside `dropped`
    # A trap stub (a function the generator refuses to call, see
    # `_is_trap_chunk`) never claims a signature ahead of a callable definition,
    # wherever the two sit. pugixml's `child(const char*)` and
    # `child(std::string_view)` both become `(this::Any, arg::Any)`; the
    # string_view one is last and is a trap, and last-definition-wins would make
    # the working overload unreachable for a function that cannot be called
    # anyway. Callables are claimed first, traps only fill what is left; among
    # callables, and among traps, the last definition still wins.
    order = vcat([i for i in length(chunks):-1:1 if !_is_trap_chunk(chunks[i])],
                 [i for i in length(chunks):-1:1 if _is_trap_chunk(chunks[i])])
    for i in order
        keep[i] || continue
        ks = _method_sig_keys(chunks[i])
        isempty(ks) && continue
        taken = [k for k in ks if k in seen]
        if !isempty(taken)
            keep[i] = false
            sym = _chunk_mangled_symbol(chunks[i])
            for k in taken
                push!(dropped, (k, sym, get(claimed_by, k, "?")))
                push!(dropped_at, (i, get(claimed_at, k, 0)))
            end
        else
            union!(seen, ks)
            sym = _chunk_mangled_symbol(chunks[i])
            for k in ks
                get!(claimed_by, k, sym)
                get!(claimed_at, k, i)
            end
        end
    end
    # A claim that stood for a function reading its arguments as another type
    # is refused, and so is everything it took a signature from.
    refused_claims = Set{Int}()
    for (j, (_, lost, kept)) in enumerate(dropped)
        (i, c) = dropped_at[j]
        (c == 0 || lost == kept || _is_trap_chunk(chunks[i]) || _is_trap_chunk(chunks[c])) && continue
        distinct(lost, kept) && push!(refused_claims, c)
    end
    refused = Dict{String,Set{String}}()      # signature => every symbol none of which is bound
    if !isempty(refused_claims)
        still = Int[]
        for (j, (sig, lost, kept)) in enumerate(dropped)
            if dropped_at[j][2] in refused_claims
                union!(get!(() -> Set{String}(), refused, sig), (lost, kept))
            else
                push!(still, j)
            end
        end
        dropped = dropped[still]
        for c in refused_claims
            keep[c] = false
        end
    end
    # A signature refused first is named with the rest, and gets its stub
    # unless a function still bound defines it (a callable is never shadowed
    # by a stub, as below).
    reported = copy(refused)
    for k in sort!(collect(keys(refused_first)))
        union!(get!(() -> Set{String}(), reported, k), refused_first[k])
        (k in seen && !haskey(refused, k) &&
         any(i -> keep[i] && k in _method_sig_keys(chunks[i]), eachindex(chunks))) && continue
        union!(get!(() -> Set{String}(), refused, k), refused_first[k])
    end
    if !isempty(reported)
        n = length(union(values(reported)...))
        io = IOBuffer()
        print(io, "  wrap: $n C++ function(s) read their arguments as different C++ types where Julia ",
                  "cannot tell the arguments apart, so none of them is bound under the shared signature ",
                  "(a call there raises an error naming them; [wrap.rename] on a symbol gives it a name of its own):")
        for sig in sort!(collect(keys(reported)))
            print(io, "\n    ", sig, ": ", join(sort!([String(describe(s)) for s in reported[sig]]), "; "))
        end
        println(String(take!(io)))
    end
    stubs = String[_overload_refusal_stub(sig, sort!([String(describe(s)) for s in refused[sig]]),
                                          sort!(collect(refused[sig])))
                   for sig in sort!(collect(keys(refused)))]
    if !isempty(dropped)
        # Naming the losers is the point. The count alone cannot distinguish a
        # destructor-variant drop — where dropping the extras is exactly right —
        # from an ::Any-collapsed overload pair, where a DISTINCT C++ entry point
        # became unreachable and only the symbol names show it (imgui's
        # `TreeNode(const char*, const char*, ...)` losing to the `void const*`
        # form: same `(Any, Any)` signature, different function).
        #
        # But naming all of them in one line does not survive contact with a real
        # C++ library: llamacpp drops 234, and 12 mangled-symbol pairs joined with
        # ", " is a multi-kilobyte single line that the terminal wraps into an
        # unreadable block — the four `build_attn` collapses that actually matter
        # are buried among destructor variants. So: partition first, name only the
        # class that carries signal, one entry per line.
        #
        # Two benign shapes. Same symbol on both sides means one C++ entry point
        # emitted two chunks. Different D0/D1/D2 variants of one class are the
        # Itanium destructor set — distinct symbols, one Julia method by
        # construction (see `_dtor_variant_group`).
        benign(lost, kept) = lost == kept ||
            (let g = _dtor_variant_group(lost)
                 g !== nothing && g == _dtor_variant_group(kept)
             end)
        collapsed = [d for d in dropped if !benign(d[2], d[3])]
        n_benign = length(dropped) - length(collapsed)

        io = IOBuffer()
        print(io, "wrap: dropped $(length(dropped)) duplicate method definition(s) — ",
                  "identical Julia name+signature from distinct C++ symbols; ",
                  "last definition kept (precompilation-safe).")
        n_benign > 0 && print(io, "\n  $n_benign destructor/alias variant(s) — expected, one Julia method by construction.")
        if !isempty(collapsed)
            print(io, "\n  $(length(collapsed)) distinct C++ entry point(s) collapsed to one Julia signature — ",
                      "these are now UNREACHABLE:")
            for (sig, lost, kept) in first(collapsed, 6)
                print(io, "\n    ", sig, "\n      lost ", lost, "\n      kept ", kept)
            end
            length(collapsed) > 6 && print(io, "\n    … +$(length(collapsed) - 6) more")
        end
        @info String(take!(io))
    end
    return vcat(chunks[keep], stubs)
end

"""
    _overload_refusal_stub(sig, spellings, symbols) -> String

The method a signature `_dedup_method_chunks` binds to no function gets
instead: it raises, naming the C++ functions that share it (`spellings`) and
how to call each (`[wrap.rename]` on its symbol). Written from the signature
key (`name(type,…)`), with arguments `arg1`, `arg2`, …. A trap stub
(`_is_trap_chunk`): it calls nothing.
"""
function _overload_refusal_stub(sig::AbstractString, spellings, symbols)
    m = match(r"^([^(]+)\((.*)\)$", sig)
    name = String(m.captures[1])
    types = isempty(m.captures[2]) ? String[] : String[strip(t) for t in _split_toplevel_commas(m.captures[2])]
    args = join(("arg$(i)::$(t)" for (i, t) in enumerate(types)), ", ")
    msg = "FFI Safety Trap: cannot call '$name' with these arguments. They are taken by " *
          "$(length(spellings)) C++ functions that read them as different types, and Julia cannot tell " *
          "which one an argument is for: " * join(spellings, "; ") * ". None of them is called. " *
          "To call one, give it a name of its own with [wrap.rename] on its symbol (" * join(symbols, ", ") * ")."
    return "# The C++ functions of this signature read their arguments as different types: none is bound\n" *
           "# (`_dedup_method_chunks`).\n" *
           "function $name($args)\n    Base.error($(repr(msg)))\nend\n\n"
end

"""
    _aggregate_return_spelling(c_type) -> Bool

Whether a return's C spelling, once the type map has left its Julia type
`Any`, is a value of a record rather than a pointer or `void`: the declarator
test of the plain-call paths (`is_struct_return` in both generators, the
varargs path's trap), read outside the template arguments
(`_outside_template_args`). A `*` or `void` inside them is not the type's:
`std::vector<T>::iterator` is libstdc++'s `__normal_iterator<T *, …>`, an
8-byte record, and read over the whole spelling it was taken for a pointer, so
neither the struct return nor the trap fired and the call declared `Any` as
its return, which refused the whole wrapper (toml++'s `path::begin()`,
2026-12-11). Empty and `unknown` are the caller's business.
"""
function _aggregate_return_spelling(c_type::AbstractString)::Bool
    outer = _outside_template_args(c_type)
    return !occursin('*', outer) && !occursin("void", outer)
end

# How much punctuation a qualified C++ name (no parameter list) took to become
# a Julia name: its maximal runs of characters that are not an identifier's
# (`::`, `<`, `>`, `,`, a space, `*`, `&`). `ns_f` 0, `ns::f` 1, `C::get_bool`
# 1, `C::get<bool>` 3. Depends on the name alone, so on no order.
_punctuation_runs(id::AbstractString) = count(_ -> true, eachmatch(r"[^A-Za-z0-9_]+", id))

# `_dedup_method_chunks`' first step, for a signature two different C++ names
# were derived to: the function whose own C++ spelling the Julia name is keeps
# it, and the others are marked out of `keep`; when no one function is that,
# all are. The principle of `_function_name_plan`'s underscore rule (the
# function the shared name spells keeps it), measured on the whole qualified
# name: `ns_f` beside `ns::f`, `C::get_bool` beside `C::get<bool>`.
function _refuse_shared_names!(keep::BitVector, chunks::Vector{String})
    plan = _NAME_PLAN[]
    plan === nothing && return keep
    by_key = Dict{String,Vector{Int}}()
    for i in eachindex(chunks)
        for k in unique(_method_sig_keys(chunks[i]))
            push!(get!(() -> Int[], by_key, k), i)
        end
    end
    refused = Tuple{String,Vector{Tuple{String,String}}}[]   # (signature, [(symbol, C++ name)])
    kept_by = Tuple{String,String,Vector{Tuple{String,String}}}[]   # (signature, owner, [left out])
    for k in sort!(collect(keys(by_key)))
        idx = by_key[k]
        length(idx) >= 2 || continue
        name = String(first(split(k, '('; limit = 2)))
        members = Tuple{Int,String,String}[]
        for i in idx
            sym = _chunk_mangled_symbol(chunks[i])
            id = get(plan.identity, sym, nothing)
            (id === nothing || !(name in get(plan.bound, sym, ()))) && continue
            push!(members, (i, sym, id))
        end
        ids = unique(m[3] for m in members)
        length(ids) >= 2 || continue
        # The name is the function's whose own C++ spelling it is: the one whose
        # name took the least punctuation to become it (`_punctuation_runs`),
        # where exactly one has the least. A tie is refused whole.
        runs = Dict(id => _punctuation_runs(id) for id in ids)
        least = minimum(values(runs))
        owners = [id for id in ids if runs[id] == least]
        if length(owners) == 1
            owner = only(owners)
            for (i, _, id) in members
                id == owner || (keep[i] = false)
            end
            push!(kept_by, (k, owner, sort!(unique([(m[2], m[3]) for m in members if m[3] != owner]))))
            continue
        end
        for (i, _, _) in members
            keep[i] = false
        end
        push!(refused, (k, sort!(unique([(m[2], m[3]) for m in members]))))
    end
    if !isempty(kept_by)
        io = IOBuffer()
        print(io, "wrap: $(length(kept_by)) Julia signature(s) kept by the C++ function whose own spelling ",
                  "the name is; the other functions named to them are left out ([wrap.rename] on a ",
                  "mangled symbol gives one a name of its own):")
        for (sig, owner, ms) in kept_by
            print(io, "\n    ", sig, " is `", owner, "`")
            for (sym, id) in ms
                print(io, "\n      left out: ", id, "  ", sym)
            end
        end
        @info String(take!(io))
    end
    if !isempty(refused)
        io = IOBuffer()
        print(io, "wrap: $(length(refused)) Julia signature(s) bound by none of the C++ functions ",
                  "named to them — different C++ names came out as one Julia name, and a caller ",
                  "could mean either; give one a name with [wrap.rename]:")
        for (sig, ms) in refused
            print(io, "\n    ", sig)
            for (sym, id) in ms
                print(io, "\n      ", id, "  ", sym)
            end
        end
        @info String(take!(io))
    end
    return keep
end

"""
    _underscore_legacy_aliases(chunks) -> (chunks, names, pairs)

`chunks` with, after each chunk of a function `_function_name_plan` gave its
own underscores (`flush_`), one forwarding method per Julia function the chunk
defines under the name the function had before (`flush(this) = flush_(this)`,
and `f_ptr` for `f__ptr`), so code written against the old name keeps working
where it was not ambiguous. A forwarder calls the function by its new name, so
it needs no thunk, kernel or slice of its own. It is left out where:

- anything in `chunks` already defines its dispatch signature: a function whose
  own spelling is the old name (spdlog's `flush()`: the old name is its), or
  any other binding;
- a forwarder of a different C++ function defines that signature too: both are
  left out and a `wrap:` line names them, never a pick between the two.

A chunk is forwarded whole or not at all, as the dedup keeps or drops a chunk
whole. `names` are the old names bound, to export; `pairs` are `old => new`,
for the dispatch table (`_dispatch_facts`' `forwards`). Not for an internal `_rb_`
name or one `[wrap.rename]` chose: `_note_legacy_name!` records neither.
"""
function _underscore_legacy_aliases(chunks::Vector{String})
    plan = _NAME_PLAN[]
    (plan === nothing || isempty(plan.legacy)) && return (chunks, String[], Pair{String,String}[])
    taken = Set{String}(k for c in chunks for k in _method_sig_keys(c))
    # chunk index => (forwarder text, its keys, C++ name, old => new)
    cands = Dict{Int,Tuple{String,Vector{String},String,Pair{String,String}}}()
    for (i, c) in enumerate(chunks)
        sym = _chunk_mangled_symbol(c)
        haskey(plan.legacy, sym) || continue
        (new, old) = plan.legacy[sym]
        fw = _legacy_forwarders(c, new, old)
        fw === nothing && continue
        ks = _method_sig_keys(fw)
        (isempty(ks) || any(k -> k in taken, ks)) && continue
        cands[i] = (fw, ks, get(plan.identity, sym, sym), old => new)
    end
    isempty(cands) && return (chunks, String[], Pair{String,String}[])
    # A signature two different C++ functions' forwarders define is neither's.
    ids = Dict{String,Set{String}}()
    for (_, (_, ks, id, _)) in cands, k in ks
        push!(get!(() -> Set{String}(), ids, k), id)
    end
    shared = sort!([k for (k, s) in ids if length(s) > 1])
    if !isempty(shared)
        io = IOBuffer()
        print(io, "wrap: $(length(shared)) earlier name(s) bound by none of the functions that had them — ",
                  "two C++ functions would take the same old name and signature; call them by their own names:")
        for k in shared
            print(io, "\n    ", k, " — ", join(sort!(collect(ids[k])), ", "))
        end
        @info String(take!(io))
        filter!(((_, v),) -> !any(k -> k in shared, v[2]), cands)
    end
    out = String[]
    names = String[]
    pairs = Pair{String,String}[]
    seen = Set{String}()
    for (i, c) in enumerate(chunks)
        push!(out, c)
        haskey(cands, i) || continue
        (fw, ks, _, pair) = cands[i]
        # Overloads of one C++ function the dedup merges: one forwarder does
        # for them all, since it calls the new name, which dispatches.
        any(k -> k in seen, ks) && continue
        union!(seen, ks)
        push!(out, fw)
        for (d, _, _) in _defined_bindings(fw)
            d in names || push!(names, d)
        end
        pair in pairs || push!(pairs, pair)
    end
    return (out, names, pairs)
end

# The forwarding methods for one chunk, or `nothing` when a definition of it
# cannot be read well enough to forward (then none is written).
function _legacy_forwarders(chunk::AbstractString, new::String, old::String)::Union{Nothing,String}
    io = IOBuffer()
    documented = occursin("\"\"\"", chunk)
    done = Set{String}()
    for line in eachsplit(String(chunk), '\n')
        m = match(r"^function\s+([A-Za-z_][A-Za-z0-9_!]*)\(", line)
        m === nothing && continue
        d = String(m.captures[1])
        o = d == new ? old :
            startswith(d, new * "_") ? old * d[ncodeunits(new)+1:end] : nothing
        o === nothing && continue
        args = _paren_contents(line, ncodeunits(m.match))
        args === nothing && return nothing
        (pos, kw) = let parts = split(args, ';'; limit = 2)
            (strip(parts[1]), length(parts) == 2 ? strip(parts[2]) : "")
        end
        call = String[]
        if !isempty(pos)
            for a in _split_toplevel_commas(pos)
                nm = strip(first(split(first(split(a, '='; limit = 2)), "::"; limit = 2)))
                splat = endswith(nm, "...")
                nm = splat ? nm[1:end-3] : nm
                Base.isidentifier(nm) || return nothing
                push!(call, splat ? "$(nm)..." : nm)
            end
        end
        kwcall = String[]
        if !isempty(kw)
            for a in _split_toplevel_commas(kw)
                nm = strip(first(split(first(split(a, '='; limit = 2)), "::"; limit = 2)))
                Base.isidentifier(nm) || return nothing
                push!(kwcall, "$(nm) = $(nm)")
            end
        end
        sig = "$o($args)"
        sig in done && continue
        push!(done, sig)
        if documented
            print(io, "\"\"\"\n    ", sig, "\n\nThe earlier name of `", d,
                  "`, kept so that code written against it still runs.\n\"\"\"\n")
        end
        print(io, "function ", sig, "\n    return ", d, "(", join(call, ", "),
              isempty(kwcall) ? "" : "; " * join(kwcall, ", "), ")\nend\n\n")
    end
    s = String(take!(io))
    return isempty(s) ? nothing : s
end

# The text between the `(` that ends at byte `start` of `line` and its
# matching `)`, or `nothing`.
function _paren_contents(line::AbstractString, start::Int)::Union{Nothing,String}
    depth = 1
    i = nextind(line, start)
    first_i = i
    while i <= ncodeunits(line)
        c = line[i]
        if c in ('(', '{', '[')
            depth += 1
        elseif c in (')', '}', ']')
            depth -= 1
            depth == 0 && return String(SubString(line, first_i, prevind(line, i)))
        end
        i = nextind(line, i)
    end
    return nothing
end


"""
    _x87_crossings(func) -> Vector{String}

What `func` passes or returns BY VALUE as `long double` (x86-64: the 80-bit x87
type, in a 16-byte slot), one phrase each; empty when nothing does.

There is no Julia type for it and no `ccall` shape. A return comes back in the
x87 register `ST0`, where `ccall` never looks: the return mapper's
`NTuple{2, UInt64}` read RAX:RDX and handed back garbage that looked like data
(F5b). A parameter is X87 class, passed in memory; the parameter mapper's `Any`
was refused only by making the whole wrapper refuse to write. Both generators
turn such a function into a trap, so it is loud and the rest of the module
loads. A `long double*` is an ordinary pointer and is not reported.
"""
function _x87_crossings(func)
    norm(t) = strip(replace(String(t), r"^(?:(?:const|volatile)\s+)+" => "",
                                       r"(?:\s+(?:const|volatile))+$" => ""))
    out = String[]
    for p in get(func, "parameters", [])
        norm(get(p, "c_type", "")) == "long double" &&
            push!(out, "takes `long double` $(get(p, "name", "")) by value")
    end
    norm(get(get(func, "return_type", Dict()), "c_type", "")) == "long double" &&
        push!(out, "returns `long double`")
    return out
end

"""
    _x87_trap_body(julia_name, crossings) -> String

The body of the trap `_x87_crossings` calls for, shared by both generators.
"""
_x87_trap_body(julia_name::AbstractString, crossings::Vector{String}) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name'. It $(join(crossings, " and ")). " *
        "`long double` is the 80-bit x87 type: Julia has no equivalent, and ccall " *
        "cannot return it (x87 register ST0) or pass it (x87 memory class). Keep it " *
        "out with [wrap] exclude_symbols, or wrap a `double`-typed shim.") * ")\n"

# Why a by-value crossing of a name several types share is refused: the text
# after the `FunctionGen.conflict_crossings` phrases in every generator's stub.
# Types of one name in different scopes are told apart by their scopes
# (`Compiler._scope_shared_names!`); what is left shares the scope too, or its
# scope is not known (C gives each file its own `struct state`; a class local
# to a function).
const _CONFLICT_TRAP_NOTE =
    "Those types share their name and their scope, or their scope is not known " *
    "(C gives each file its own `struct state`), so RepliBuild keeps one definition " *
    "for the name, which need not be the one this function means, and no call could " *
    "pass it correctly. Keep the function out with [wrap] exclude_symbols."

"""
    _conflict_trap_body(julia_name, crossings) -> String

The body of the trap `FunctionGen.conflict_crossings` calls for on the ccall
paths: GeneratorC's, and the varargs path of both generators. GeneratorCpp's
thunk path raises the same text from `thunk_crossings`.
"""
_conflict_trap_body(julia_name::AbstractString, crossings::Vector{String}) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name'. It $(join(crossings, "; ")). " *
        _CONFLICT_TRAP_NOTE) * ")\n"

"""
    _pointee_safe_type(julia_type) -> String

The Julia spelling of a parameter whose metadata type is `Ref{Any}` or
`Ptr{Any}`: a reference or pointer to a type Julia has no scalar for (`long
double&`, `unsigned __int128&`). The only value a caller can pass to `Ref{Any}`
is `Ref{Any}(x)`, a pointer to a box slot the callee then overwrites with 10 or
16 bytes (Boost.Charconv's `long double` from_chars, 2026-11-01). `Ptr{Cvoid}`,
the address of a buffer the caller owns, is the honest type, and it needs no
Julia name for the pointee. Both generators' parameter spellings and
`_param_docs!` read this, so the signature and its docstring agree.
"""
_pointee_safe_type(julia_type::AbstractString)::String =
    julia_type in ("Ref{Any}", "Ptr{Any}") ? "Ptr{Cvoid}" : String(julia_type)

"""
    _unresolved_return_trap_msg(julia_name, demangled, c_ret) -> String

The refusal GeneratorCpp's Tier 2 path raises for a function whose return the
Julia side could not type: `thunk_crossings` accepted the crossing, but the
metadata's `julia_type` is the `Any` sentinel and no struct, enum or STL
lookup resolved the C spelling. `JITManager.invoke` refuses `Any` at the call
("unresolved `Any` sentinel"), so such a function was uncallable; the stub says
so where it is defined, like every other ABI trap, and no thunk is compiled
for it. Boost.JSON's `key_value_pair::key()` reached `invoke` this way until
the lookup read the cv-stripped spelling (2026-11-01).
"""
function _unresolved_return_trap_msg(julia_name::AbstractString, demangled::AbstractString,
                                     c_ret::AbstractString)::String
    return "ABI Safety Trap: cannot call '$julia_name' ($demangled). It returns `$c_ret`, and no " *
           "Julia type was resolved for that return: the metadata maps it to nothing this wrapper " *
           "emits, so the thunk's result could not be read. A type only declared here (header-only, " *
           "constructor homing) is recovered by building with `-Xclang -fno-use-ctor-homing` or " *
           "`-fstandalone-debug` in [compile] flags; otherwise keep the function out with " *
           "[wrap] exclude_symbols."
end

"""
    _thunk_trap_msg(julia_name, demangled, crossings) -> String

The refusal GeneratorCpp's Tier 2 path raises for a function
`FunctionGen.thunk_crossings` refuses, each cause explained as itself, in this
order: a `long double` or binary128 scalar by value (`scalar_trap`: Julia has
no type for it and no call path carries it, so the way around is a shim through
`double` or a pointer), a record whose layout is missing from DWARF
(`layout_trap`, which a build flag can recover), the convention's own refusal
of a record it has the layout of (`abi_trap`), and a name several types share
(`conflict_trap`). The scalar used to be explained as a record whose layout is
missing, with the advice to build with `-fstandalone-debug`, which cannot
change a scalar (imath's `Math<long double>::sqrt`, 2026-12-12).
"""
function _thunk_trap_msg(julia_name::AbstractString, demangled::AbstractString, crossings)::String
    msg = "ABI Safety Trap: cannot call '$julia_name' ($demangled)."
    if crossings.scalar_trap !== nothing
        msg *= " It $(crossings.scalar_trap). " *
               uppercasefirst(JLCSIRGenerator.FunctionGen.unheld_float_note(crossings.scalar_types)) *
               ", so no call could pass it. " * _UNHELD_FLOAT_ADVICE
    end
    if crossings.layout_trap !== nothing
        msg *= " It $(crossings.layout_trap), and that record's layout is not in this " *
               "library's DWARF, so no call could pass it correctly. A type " *
               "only declared here (header-only, constructor homing) is " *
               "recovered by building with `-Xclang -fno-use-ctor-homing` or " *
               "`-fstandalone-debug` in [compile] flags; otherwise keep the " *
               "function out with [wrap] exclude_symbols."
    end
    # The convention's own refusal: the record's layout is known, and SysV
    # still has no register the thunk could read it from, or its class cannot
    # be told from DWARF.
    if crossings.abi_trap !== nothing
        msg *= " It $(crossings.abi_trap), so no thunk could call it. Keep the " *
               "function out with [wrap] exclude_symbols, or wrap a shim that takes " *
               "the record by pointer or returns a `double`."
    end
    if crossings.conflict_trap !== nothing
        msg *= " It $(crossings.conflict_trap). " * _CONFLICT_TRAP_NOTE
    end
    return msg
end

# What a caller of a function refused for a `long double` by value can do:
# docs/src/calling.md, "long double".
const _UNHELD_FLOAT_ADVICE =
    "Keep the function out with [wrap] exclude_symbols, or wrap a shim that takes and returns " *
    "`double` (a [wrap.macros] entry of the same name) or passes the value by pointer."

# The reason a `long double` or binary128 refusal gives, as a clause after
# "it": the positions, then why (`_refused_doc`'s `why`).
_unheld_float_reason(crossings) =
    "$(crossings.scalar_trap). " * uppercasefirst(JLCSIRGenerator.FunctionGen.unheld_float_note(crossings.scalar_types))
_x87_reason(x87::Vector{String}) =
    join(x87, " and ") * ". " * uppercasefirst(JLCSIRGenerator.FunctionGen.unheld_float_note(["long double"]))

"""
    _refused_doc(doc, why) -> String

The docstring `doc` of a function the wrapper defines only to refuse, made to
say so: its signature line loses the `-> T` it would return, and its
`# Returns` section becomes `# Refused`, saying the call raises an
`ABI Safety Trap` because it `why`. Before, a `long double` stub's docstring
advertised the `NTuple{2, UInt64}` the type map spells the return as, while
the function raised. `doc` empty (no docs generated) stays empty.
"""
function _refused_doc(doc::AbstractString, why::AbstractString)::String
    isempty(doc) && return String(doc)
    # The text lands inside a docstring literal: no interpolation, no escapes.
    why = replace(String(why), "\\" => "\\\\", "\$" => "\\\$")
    d = replace(String(doc), r"^(    [^\n]*?) -> [^\n]*$"m => s"\1"; count = 1)
    return replace(d, r"# Returns\n- `[^\n]*`" =>
                       "# Refused\nCalling it raises an `ABI Safety Trap`: it $why."; count = 1)
end

"""
    _report_unheld_floats(refused, final_text)

The `wrap:` line for the functions refused because they cross a `long double`
or binary128 scalar by value (`refused`: Julia name => the types), counted over
the functions `final_text` still defines. Nothing when there are none.
"""
function _report_unheld_floats(refused::AbstractDict, final_text::AbstractString)
    names = sort!([String(n) for n in keys(refused) if occursin("\nfunction $(n)(", final_text)])
    isempty(names) && return nothing
    types = sort!(unique(vcat((refused[n] for n in names)...)))
    println("  wrap: $(length(names)) function(s) take or return ", join(("`$t`" for t in types), " or "),
            " by value and are refusals (", JLCSIRGenerator.FunctionGen.unheld_float_note(types),
            "; a shim taking `double` or a pointer can be wrapped instead): ",
            join(first(names, 8), ", "), length(names) > 8 ? ", …" : "")
    return nothing
end

# A chunk whose function body only raises one of the generators' refusal
# errors: GeneratorC's "ABI Safety Trap" / "FFI Safety Trap" stubs and
# GeneratorCpp's untypable by-value record trap.
_is_trap_chunk(chunk::AbstractString) =
    occursin(r"Base\.error\(\"(?:\"\"\s*)?(?:ABI|FFI) Safety Trap", chunk)

# The mangled symbol a chunk was generated from, as recorded in its own
# docstring ("- Mangled symbol: `_ZN…`"). Read back off the emitted text rather
# than threaded through, for the same reason the export lists and layout tables
# are: the text is what ships, so it cannot disagree with itself.
function _chunk_mangled_symbol(chunk::AbstractString)
    m = match(r"Mangled symbol: `([^`]+)`", chunk)
    m !== nothing && return String(m.captures[1])
    # Varargs chunks document the demangled prototype instead, so fall back to
    # the symbol their own @ccall names — which is the thing that would go
    # unreachable, and the whole reason to print a symbol at all.
    m = match(r"LIBRARY_PATH\.var\"([^\"]+)\"", chunk)
    m !== nothing && return String(m.captures[1])
    m = match(r"ccall\(\(:([A-Za-z_][A-Za-z0-9_]*),\s*LIBRARY_PATH\)", chunk)
    m !== nothing && return String(m.captures[1])
    return "<unknown symbol>"
end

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
    _blob_setter_chunk(name, store_branches, delegate_branches) -> String

Emit `setproperty(::name, ::Symbol, v)` plus the `setproperty!` signpost.

`delegate_branches` are complete `if ... end` blocks placed BEFORE the write
chain, for C11 anonymous-member names that must round-trip through the member
declaring them rather than write bytes directly.
"""
function _blob_setter_chunk(name::String, store_branches::Vector{String},
                            delegate_branches::Vector{String}=String[])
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
    _field_setter_chunk(name) -> String

`setproperty` and the `x.f = v` diagnostic for a C++ struct emitted with real
fields: the API a byte blob gets from `_blob_setter_chunk`, so a record keeps it
when the struct emitter can lay it out instead. llama.cpp's
`llama_context_params` was a blob while its enum members had no size in the
metadata, and the Hub's consumers set its fields with `setproperties`. Both
methods call helpers from `_field_setter_helpers_chunk`.
"""
_field_setter_chunk(name::String) = """
setproperty(x::$name, s::Symbol, v) = _rb_setfield_copy(x, s, v)
Base.setproperty!(x::$name, s::Symbol, v) = _rb_immutable_setfield_error($name, s)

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
