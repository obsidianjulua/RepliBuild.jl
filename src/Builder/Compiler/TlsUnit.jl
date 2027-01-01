# Compiler/TlsUnit.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Thread-local accessors (step 4c): the plan, the unit's text, its checks,
# `_mark_thread_locals!`.

# =============================================================================
# THREAD-LOCAL ACCESSORS
# =============================================================================
#
# A thread-local variable has one instance per thread, and its address is a
# question about the thread that asks. `cglobal` asks the loader once and
# keeps the answer, so every other thread read and wrote the first caller's
# instance (2026-11-17 audit). How to compute a thread-local address is the
# compiler's business (a `__tls_get_addr` call, the TEB, a C++ variable's
# wrapper function that also runs its initializer in each new thread), so the
# build compiles one function per such variable into the library, which
# returns the address, and the wrapper calls it on every use.

"The generated unit holding the thread-local accessors of this build, if it writes one."
_tls_unit_path(config::RepliBuildConfig) =
    joinpath(get_cache_path(config), "replibuild_tls.$(config.wrap.language == :c ? "c" : "cpp")")

"""
    _tls_accessor_name(symbol) -> String

The exported function that returns the calling thread's instance of the
thread-local variable `symbol`. `extract_symbols_from_binary` keeps the
prefix out of the function list: it is a global's accessor, not API.
"""
_tls_accessor_name(symbol::AbstractString) = "replibuild_tls_" * symbol

const _C_IDENTIFIER = r"^[A-Za-z_][A-Za-z0-9_]*$"

"""
    _tls_accessor_plan(globals, language) -> Vector{Dict{String,Any}}

One row per thread-local global (`thread_local` in the metadata, set from
`_thread_local_definitions`): `symbol` and either `accessor` with the
declaration the unit writes for it (`scope`, `name`), or `reason` when no
unit can name it. Sorted by symbol.

A unit declares the variable itself with a type of its own
(`struct replibuild_tls_opaque`, incomplete) rather than including the
header that declares it: DWARF names where a variable is DEFINED, which is
a source file, and the address of an object does not depend on its type.
The declaration has the variable's name in its scope, so it names the same
symbol (a C variable's symbol is its name; a C++ variable's mangling does
not include its type), and a C++ use goes through the variable's
thread-local wrapper, which runs a dynamic initializer in a thread that has
not used the variable yet. The unit's IR is checked for each symbol
afterwards (`_tls_unit_names`).

Refused: a variable the library does not export (`exported`, its runtime
symbol names; `nothing` is "could not look" and refuses none), which gets
no accessor as no other such global does; a static data member
(`record_member`: it can be declared only inside its class, and the unit
has no class definition); a scope that is no namespace a unit can open
(template arguments, an anonymous namespace); an instance of a variable
template (declared by its bare name it is another variable, defined nowhere,
and the library would not link with the unit); a name or symbol that is not
an identifier; and a C variable whose symbol is not its name. A private or
protected member has no row (no accessor either way).
"""
function _tls_accessor_plan(globals::AbstractDict, language::Symbol;
                            exported::Union{Nothing,Set{String}} = nothing)::Vector{Dict{String,Any}}
    rows = Dict{String,Any}[]
    for key in sort!(collect(keys(globals)); by = string)
        g = globals[key]
        (g isa AbstractDict && get(g, "thread_local", false) == true) || continue
        get(g, "constant", false) == true && continue
        get(g, "accessibility", "public") in ("private", "protected") && continue
        symbol = String(something(get(g, "symbol", nothing), string(key)))
        name = String(get(g, "name", symbol))
        scope = String(something(get(g, "scope", ""), ""))
        row = Dict{String,Any}("symbol" => symbol)
        reason = if exported !== nothing && !(symbol in exported)
            "the library does not export it"
        elseif !occursin(_C_IDENTIFIER, symbol) || !occursin(_C_IDENTIFIER, name)
            "its name or symbol is not an identifier a unit can declare"
        elseif get(g, "record_member", false) == true
            "it is a static data member, which can be declared only inside its class"
        elseif _variable_template_args(symbol, name) !== nothing
            "it is an instance of a variable template, which the accessors' unit does not declare"
        elseif language == :c && (symbol != name || !isempty(scope))
            "its symbol is not its name"
        elseif !all(c -> occursin(_C_IDENTIFIER, c), filter(!isempty, split(scope, "::")))
            "its scope is not a namespace a unit can open: $scope"
        else
            nothing
        end
        if reason === nothing
            row["accessor"] = _tls_accessor_name(symbol)
            row["name"] = name
            row["scope"] = scope
        else
            row["reason"] = reason
        end
        push!(rows, row)
    end
    return rows
end

"""
    _tls_unit_text(rows, language) -> String

The unit for the rows of `_tls_accessor_plan` that have an `accessor`: one
declaration and one exported function per variable, each on a line of its
own. `RB_SHIM_EXPORT`'s reasoning holds for the export macro: on ELF
`visibility("default")` survives `-fvisibility=hidden`, on PE `dllexport`
puts the function in the export directory (`create_library` then asks for
`--export-all-symbols` where the library relied on auto-export, as for the
macro shims; `_pe_export_intent`).
"""
function _tls_unit_text(rows::AbstractVector, language::Symbol)::String
    io = IOBuffer()
    println(io, "// Auto-generated by RepliBuild: one function per thread-local variable,")
    println(io, "// returning the calling thread's instance (_tls_accessor_plan).")
    println(io, "#if defined(_WIN32)")
    println(io, "#  define RB_TLS_EXPORT __attribute__((used)) __declspec(dllexport)")
    println(io, "#else")
    println(io, "#  define RB_TLS_EXPORT __attribute__((used, visibility(\"default\")))")
    println(io, "#endif")
    println(io, "struct replibuild_tls_opaque;")
    for r in rows
        haskey(r, "accessor") || continue
        name = r["name"]
        acc = r["accessor"]
        if language == :c
            println(io, "extern _Thread_local struct replibuild_tls_opaque $name;")
            println(io, "RB_TLS_EXPORT void *$acc(void) { return (void *)&$name; }")
        else
            parts = filter(!isempty, split(r["scope"], "::"))
            decl = "extern thread_local ::replibuild_tls_opaque $name;"
            for p in reverse(parts)
                decl = "namespace $p { $decl }"
            end
            println(io, decl)
            println(io, "extern \"C\" RB_TLS_EXPORT void *$acc(void) { return (void *)__builtin_addressof(",
                    isempty(parts) ? "::" : "::" * join(parts, "::") * "::", name, "); }")
        end
    end
    return String(take!(io))
end

"""
    _tls_unit_names(ir_path) -> (accessors, thread_locals)

What the compiled unit defines (its functions) and the thread-local
variables it names (`external thread_local global` declarations): a row
whose declaration did not come out as the variable's own symbol is refused
rather than bound to some other variable.
"""
function _tls_unit_names(ir_path::AbstractString)
    (defined, _) = _ir_defined_declared(ir_path)
    unquote(n) = startswith(n, "\"") ? String(n[2:end-1]) : String(n)
    tls = Set{String}()
    for line in eachline(ir_path)
        m = match(r"^@(\"[^\"]*\"|[-a-zA-Z$._][-a-zA-Z$._0-9]*) = (?:[a-z_]+ )*?external (?:[a-z_]+ )*?thread_local(?:\([a-z]+\))? (?:[a-z_]+ )*?global ", line)
        m === nothing || push!(tls, unquote(m.captures[1]))
    end
    return (defined, tls)
end

"""
    generate_tls_accessors(config, cpp_files, rows) -> (cpp_files, rows)

Writes `_tls_unit_text` for the rows with an `accessor` and returns the
source list with the unit added. With none, the unit is removed and the
list returned as it was.
"""
function generate_tls_accessors(config::RepliBuildConfig, cpp_files::Vector{String}, rows::AbstractVector)
    path = _tls_unit_path(config)
    if !any(r -> haskey(r, "accessor"), rows)
        rm(path; force = true)
        return (cpp_files, rows)
    end
    mkpath(dirname(path))
    write(path, _tls_unit_text(rows, config.wrap.language))
    return (vcat(cpp_files, [path]), rows)
end

"""
    _tls_rows_checked(rows, ir_path) -> rows

Each row with an `accessor` that the compiled unit at `ir_path` does not
define, or whose declaration does not name the row's symbol as a
thread-local variable, moves to `reason`.
"""
function _tls_rows_checked(rows::AbstractVector, ir_path::AbstractString)
    (defined, tls) = isfile(ir_path) ? _tls_unit_names(ir_path) : (Set{String}(), Set{String}())
    for r in rows
        haskey(r, "accessor") || continue
        if !(r["accessor"] in defined) || !(r["symbol"] in tls)
            delete!(r, "accessor")
            r["reason"] = "the unit's declaration of it did not name the symbol $(r["symbol"])"
        end
    end
    return rows
end

"Every row with an `accessor` refused with `why`: the library was built without the unit."
function _tls_unit_refused(rows::AbstractVector, why::AbstractString)
    for r in rows
        haskey(r, "accessor") || continue
        delete!(r, "accessor")
        r["reason"] = "the library did not build with its thread-local accessors: $why"
    end
    return rows
end

"""
    _mark_thread_locals!(globals, thread_locals, rows, runtime; language) -> globals

Marks every global whose symbol is in `thread_locals` with `thread_local`,
and gives it `tls_accessor` or `tls_refused`. `rows` are step 4c's, with the
accessors it compiled into the library: a row's accessor binds when the
library's runtime symbols (`runtime`; `nothing` is "could not look") have
it. `rows === nothing` is an extraction no unit was compiled for (the one
before step 4c, or graph mode): the plan is made here
(`_tls_accessor_plan`), a refused row gets its reason, and one a unit could
serve gets "no accessor was compiled for it". So a build whose thread-local
globals are all refused has their reasons without a second extraction.
"""
function _mark_thread_locals!(globals::AbstractDict, thread_locals::Set{String},
                              rows::Union{Nothing,AbstractVector}, runtime; language::Symbol = :c)
    for (k, g) in globals
        g isa AbstractDict || continue
        String(something(get(g, "symbol", nothing), string(k))) in thread_locals && (g["thread_local"] = true)
    end
    compiled = rows !== nothing
    compiled || (rows = _tls_accessor_plan(globals, language; exported = runtime))
    by_symbol = Dict{String,Any}()
    for r in rows
        r isa AbstractDict && (by_symbol[String(r["symbol"])] = r)
    end
    for (k, g) in globals
        (g isa AbstractDict && get(g, "thread_local", false) == true) || continue
        r = get(by_symbol, String(something(get(g, "symbol", nothing), string(k))), nothing)
        acc = r === nothing ? nothing : get(r, "accessor", nothing)
        if compiled && acc !== nothing && (runtime === nothing || acc in runtime)
            g["tls_accessor"] = String(acc)
        else
            g["tls_refused"] = r === nothing || (acc !== nothing && !compiled) ? "no accessor was compiled for it" :
                               acc === nothing ? String(r["reason"]) :
                               "its accessor $acc is not in the library's dynamic symbol table"
        end
    end
    return globals
end
