# Wrapper/Utils/DefinedNames.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# What a wrapper's text defines, binds and exports, read off the text.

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
        Wrapper/Utils/DefinedNames.jl), or a wrapper type collides with a Base name and needs a
        deliberate decision — keeping it would silently bind Base's type.
        """)
end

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
