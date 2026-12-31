# Wrapper/TypeImports.jl — cross-library type identity in graph mode
# (docs/updates/CROSS_LIBRARY_TYPES.md, Option 1).
#
# Several libraries built from one project graph each get a wrapper, and
# library B's API uses types library A defines. Each wrapper used to emit its
# own copy of every type its DWARF held, so B had a second Julia type for each
# of A's, often an empty one, and passing A's object into B's function was a
# MethodError. Now B's wrapper IMPORTS the types an earlier library of the
# graph emitted and does not emit them: `const X = Base.parentmodule(@__MODULE__).A.X`,
# a reference into the graph module, whose submodules are included in
# topological order (`..A.X` is import syntax, not an expression).
#
# Who owns a type is decided from the graph plus what each wrapper EMITTED
# (`type_manifest.json`, written by every wrap from the final text), never from
# header paths or symbol names alone: the first library in topological order
# whose wrapper emitted the type as its own owns it, when the identity check
# passes (the scopes meet; equal layouts where both have one; no member of the
# type defined strongly in both libraries). A single-library wrap has no
# earlier manifests, so every type is its own and the wrapper is byte-identical
# to one wrapped before this existed.
#
# Three pieces, all shared by GeneratorC and GeneratorCpp ("two generators, one
# answer"):
#   * `_resolve_type_imports` / `_apply_type_imports!`: the pre-pass
#     `wrap_introspective` runs after its other metadata filters. It marks each
#     imported entry `"imported" => Dict("module", "name", …)` and replaces its
#     body with the owner's, so every layout reader sees the owner's definition.
#   * `_emits_type`: the one predicate every per-type emission loop asks.
#   * `_type_manifest` and `_type_imports_file`: what a wrap leaves beside the
#     library for the libraries after it and for the thunk side
#     (`JLCSIRGenerator.apply_type_imports!`).
# And one write-time guard, `_assert_no_imported_redefinition`: a loop that
# forgets the predicate is a refused wrap, not a load-time redefinition.

import ..Compiler: _layout_signature, _canonical_text, _is_template_instantiation_tu

"The manifest of the types a wrapper emitted as its own, beside the library."
const TYPE_MANIFEST = "type_manifest.json"
"The owners' definitions a wrapper imported, beside the library, for the thunk side."
const TYPE_IMPORTS = "type_imports.json"

# ─────────────────────────────────────────────────────────────────────────────
# Predicates and spellings
# ─────────────────────────────────────────────────────────────────────────────

"""
    _emits_type(key, info) -> Bool

Whether this wrapper defines the type `key` itself. `false` for an entry the
pre-pass marked imported: the type is one `const` naming the owner's
(`_type_imports_chunk`) and nothing else in the wrapper may define it. Every loop that emits something per
type (a forward declaration, a struct, an enum, a `Managed` type, a factory
struct, setters, the layout table, an upcast) asks this.
"""
_emits_type(key, info) = !(info isa AbstractDict && haskey(info, "imported"))

"The pre-pass's record on an imported entry, or `nothing`."
_import_of(info) = info isa AbstractDict ? get(info, "imported", nothing) : nothing

"The sanitizer each generator spells a type name with."
_type_sanitizer(language::Symbol) = language === :c ? _sanitize_c_type_name : _sanitize_cpp_type_name

"""
    _type_julia_spelling(key, sanitize) -> String

The Julia name a generator binds a metadata key to: the sanitizer's answer
with the three replacements both struct emitters apply (`*` to `Ptr`, `&` to
`Ref`, anything else to `_`). An enum key loses its `__enum__` prefix first.
"""
function _type_julia_spelling(key::AbstractString, sanitize)::String
    k = replace(String(key), r"^__enum__" => "")
    s = String(sanitize(k))
    s = replace(s, "*" => "Ptr")
    s = replace(s, "&" => "Ref")
    return replace(s, r"[^a-zA-Z0-9_]" => "_")
end

"""
    _imported_type_names(dwarf_structs, sanitize) -> Vector{String}

The Julia names this wrapper imports rather than defines, sorted: each
imported entry under this wrapper's own spelling of its key.
"""
function _imported_type_names(dwarf_structs, sanitize)::Vector{String}
    names = String[_type_julia_spelling(k, sanitize) for (k, v) in dwarf_structs if !_emits_type(k, v)]
    return sort!(unique!(names))
end

"""
    _imported_value_type_names(dwarf_structs, sanitize) -> Vector{String}

The imported names a pointer or reference return may be typed with: every
imported type the owner emitted as something other than a `mutable struct`
(`_typed_return_names` has the same rule for the wrapper's own types).
"""
function _imported_value_type_names(dwarf_structs, sanitize)::Vector{String}
    names = String[]
    for (k, v) in dwarf_structs
        imp = _import_of(v)
        imp === nothing && continue
        get(imp, "kind", "") in ("mutable", "idiomatic", "placeholder") && continue
        push!(names, _type_julia_spelling(k, sanitize))
    end
    return sort!(unique!(names))
end

# Julia spellings that are never a record of the library (the generators' own
# list, in one place for the reach walk).
const _BUILTIN_JULIA_SPELLINGS = Set{String}([
    "Cvoid", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Clong", "Culong", "Cshort", "Cushort",
    "Cchar", "Cuchar", "Cfloat", "Cdouble", "Bool", "UInt8", "Int8", "UInt16", "Int16", "UInt32",
    "Int32", "UInt64", "Int64", "Csize_t", "Clonglong", "Culonglong", "Cptrdiff_t", "Cssize_t",
    "Cwchar_t", "Cstring", "Float32", "Float64", "ComplexF32", "ComplexF64", "Int128", "UInt128",
    "Any", "Nothing", "Cvoid", "Ptr", "Ref"])

"The record name a `julia_type` spelling reaches through `Ptr{}`, `Ref{}` and `NTuple{}`, or `nothing`."
function _reached_type_name(julia_type::AbstractString)
    t = String(julia_type)
    while true
        if startswith(t, "Ptr{") && endswith(t, "}")
            t = t[5:end-1]
        elseif startswith(t, "Ref{") && endswith(t, "}")
            t = t[5:end-1]
        elseif startswith(t, "NTuple{")
            inner = peel_container_arg(t)
            inner === nothing && return nothing
            t = inner
        else
            break
        end
    end
    t = String(strip(t))
    (isempty(t) || t in _BUILTIN_JULIA_SPELLINGS) && return nothing
    occursin(r"[^A-Za-z0-9_:<>, ]", t) && return nothing
    return t
end

"The bare record name a C spelling points at or names (`const Leaf *`, `Shape &`, `ns::T*`), or `nothing`."
function _reached_c_type_name(c_type::AbstractString)
    t = String(strip(c_type))
    t = replace(t, r"^(?:(?:const|volatile|struct|class|enum|union)\s+)+" => "")
    t = replace(t, r"(?:\s*(?:\*|&|const|volatile))+$" => "")
    t = String(strip(t))
    (isempty(t) || t in ("void", "unknown")) && return nothing
    occursin(r"[*&(\[]", t) && return nothing
    occursin(r"^[A-Za-z_][A-Za-z0-9_:<>, ]*$", t) || return nothing
    return _bare_class_key(t)
end

"""
    _referenced_record_names(metadata) -> Vector{String}

The record names the members and signatures of `metadata` reach without a
definition in `struct_definitions`, sorted: the names GeneratorC and
GeneratorCpp turn into forward declarations, read off each `julia_type` and,
for a pointer whose Julia type degraded to `Ptr{Cvoid}` because the record was
unknown to this library's parser, off the C spelling. These are candidates for
an import too (a class another library of the graph homes).
"""
function _referenced_record_names(metadata)::Vector{String}
    defs = get(metadata, "struct_definitions", Dict{String,Any}())
    found = Set{String}()
    note(n) = begin
        n === nothing && return
        (haskey(defs, n) || haskey(defs, "__enum__" * n)) && return
        n in _INTERNAL_TYPE_BLOCKLIST && return
        isempty(n) && return
        push!(found, String(n))
    end
    both(x) = begin
        note(_reached_type_name(String(get(x, "julia_type", "Any"))))
        ct = get(x, "c_type", nothing)
        ct isa AbstractString && occursin(r"[*&]", ct) && note(_reached_c_type_name(ct))
    end
    for (k, info) in defs
        info isa AbstractDict || continue
        for m in get(info, "members", Any[])
            m isa AbstractDict && both(m)
        end
    end
    for f in get(metadata, "functions", Any[])
        for p in get(f, "parameters", Any[])
            p isa AbstractDict && both(p)
        end
        ret = get(f, "return_type", nothing)
        ret isa AbstractDict && both(ret)
    end
    return sort!(collect(found))
end

# ─────────────────────────────────────────────────────────────────────────────
# Sorted JSON
# ─────────────────────────────────────────────────────────────────────────────

"""
    _print_json_sorted(io, x)

`x` as JSON with every object's keys sorted, so a manifest is a function of its
contents on every Julia release and under either JSON major.
"""
function _print_json_sorted(io::IO, x)
    if x isa AbstractDict
        print(io, "{")
        first = true
        for k in sort!(collect(keys(x)); by = string)
            first || print(io, ",")
            first = false
            JSON.print(io, string(k))
            print(io, ":")
            _print_json_sorted(io, x[k])
        end
        print(io, "}")
    elseif x isa AbstractSet
        _print_json_sorted(io, sort!(collect(x); by = string))
    elseif x isa AbstractVector || x isa Tuple
        print(io, "[")
        first = true
        for v in x
            first || print(io, ",")
            first = false
            _print_json_sorted(io, v)
        end
        print(io, "]")
    elseif x isa Symbol
        JSON.print(io, string(x))
    else
        JSON.print(io, x)
    end
    return nothing
end

_sha256_hex(s::AbstractString) = bytes2hex(SHA.sha256(Vector{UInt8}(String(s))))

# ─────────────────────────────────────────────────────────────────────────────
# The manifest a wrap leaves behind
# ─────────────────────────────────────────────────────────────────────────────

"""
    _emitted_type_kinds(text) -> Dict{String,String}

What the wrapper's text defines per type name: `"struct"`, `"blob"` (a struct
whose one field is `_data`), `"mutable"`, `"idiomatic"` (a factory struct, one
`handle::Ptr{Cvoid}` field), `"managed"` (a `Managed<X>`), `"enum"` (a
`primitive type`, an `@enum`, or a `const` alias of one) or `"placeholder"`
(`struct X end`, or a `RepliBuild.NoLayout.Record`: `_placeholder_chunk`). Read off the final text, like `DISPATCH_TIER`: a manifest
says what was emitted, never what was intended.
"""
function _emitted_type_kinds(text::AbstractString)::Dict{String,String}
    kinds = Dict{String,String}()
    for m in eachmatch(r"^struct\s+([A-Za-z_][A-Za-z0-9_]*)\s+end\s*$"m, text)
        kinds[m.captures[1]] = "placeholder"
    end
    for m in eachmatch(r"^struct\s+([A-Za-z_][A-Za-z0-9_]*)\s+<:\s+RepliBuild\.NoLayout\.Record;"m, text)
        kinds[m.captures[1]] = "placeholder"
    end
    for m in eachmatch(r"^struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\n(\s*)(\S+)"m, text)
        name = m.captures[1]
        haskey(kinds, name) && continue
        kinds[name] = startswith(m.captures[3], "_data::NTuple{") ? "blob" : "struct"
    end
    for m in eachmatch(r"^mutable\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\n\s*(\S+)"m, text)
        name = m.captures[1]
        kinds[name] = startswith(name, "Managed") ? "managed" :
                      m.captures[2] == "handle::Ptr{Cvoid}" ? "idiomatic" : "mutable"
    end
    for re in (r"^primitive\s+type\s+([A-Za-z_][A-Za-z0-9_]*)"m, r"^@enum\s+([A-Za-z_][A-Za-z0-9_]*)"m)
        for m in eachmatch(re, text)
            kinds[m.captures[1]] = "enum"
        end
    end
    for m in eachmatch(r"^const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*$"m, text)
        get(kinds, m.captures[2], "") == "enum" && (kinds[m.captures[1]] = "enum")
    end
    return kinds
end

"""
    _strong_member_index(metadata) -> Dict{String,Vector{String}}

The mangled symbols of `metadata` defined strongly (`nm` type `T`), filed under
every key their demangled class answers to: the class as spelled and its bare
key (`_bare_class_key`). One pass over the symbols and the functions, for a
caller that asks about many types: per type, the scan made a wrap's manifest
quadratic (Jolt: 12 of 43 seconds). Each list is in function order and may
repeat a symbol; `_strong_members` sorts and dedups.
"""
function _strong_member_index(metadata)::Dict{String,Vector{String}}
    strong = Set{String}(String(s["mangled"]) for s in get(metadata, "symbols", Any[])
                         if s isa AbstractDict && get(s, "type", "") == "T" && haskey(s, "mangled"))
    index = Dict{String,Vector{String}}()
    for f in get(metadata, "functions", Any[])
        f isa AbstractDict || continue
        cls = String(get(f, "class", ""))
        isempty(cls) && continue
        m = String(get(f, "mangled", ""))
        m in strong || continue
        push!(get!(() -> String[], index, cls), m)
        bare = _bare_class_key(cls)
        bare == cls || push!(get!(() -> String[], index, bare), m)
    end
    return index
end

"""
The mangled symbols of `metadata` defined strongly (`nm` type `T`) whose demangled
class is `key`. A caller asking about many types passes one `_strong_member_index`.
"""
function _strong_members(metadata, key::AbstractString;
                         index::AbstractDict = _strong_member_index(metadata))::Vector{String}
    return sort!(unique!(copy(get(index, String(key), String[]))))
end

"A class spelling's bare key: the last `::` component, template arguments kept."
function _bare_class_key(cls::AbstractString)::String
    depth = 0
    cut = 0
    s = String(cls)
    i = firstindex(s)
    while i <= lastindex(s)
        c = s[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth -= 1
        elseif c == ':' && depth == 0 && i < lastindex(s) && s[nextind(s, i)] == ':'
            cut = nextind(s, i)
            i = nextind(s, i)
        end
        i = nextind(s, i)
    end
    return cut == 0 ? s : s[nextind(s, cut):end]
end

"""
    _type_manifest(metadata, text, facts; module_name, language, library) -> Dict

What this wrapper emitted as its own, for the libraries wrapped after it. Per
type key of `struct_definitions` this wrapper defines (imported entries are
left out): the Julia name as this generator spelled it, the kind
(`_emitted_type_kinds`), size, `scopes`, `decl_files`, the layout signature
the identity check compares, the layout facts a dependent's layout proof needs
to embed it (`facts["layouts"]`: the generator's `jl_layouts` or
`resolved_layouts` entry, size and alignment as a field), whether the type
carries a register-class risk (`facts["class_risk"]`: a byte blob standing in
for a float-bearing record), the `Managed` type if one was emitted, an enum's
enumerators as bound (`facts["enumerators"]`), the strongly defined members
(the ownership guard), and a digest of the metadata entry. Forward declarations the text emitted (`struct X end`) are listed as
`placeholder`s under their name, so a later owner can add their conversions.
`bound_symbols` lists every mangled symbol the wrapper binds, so a later
wrapper drops the functions it would bind again.
"""
function _type_manifest(metadata, text::AbstractString, facts::AbstractDict;
                        module_name::AbstractString, language::Symbol, library::AbstractString)
    sanitize = _type_sanitizer(language)
    defs = get(metadata, "struct_definitions", Dict{String,Any}())
    kinds = _emitted_type_kinds(text)
    layouts = get(facts, "layouts", Dict{String,Any}())
    class_risk = get(facts, "class_risk", Set{String}())
    enumerators = get(facts, "enumerators", Dict{String,Any}())
    types = Dict{String,Any}()
    covered = Set{String}()
    strong_index = _strong_member_index(metadata)
    for key in sort!(collect(keys(defs)); by = string)
        info = defs[key]
        info isa AbstractDict || continue
        _emits_type(key, info) || continue
        jn = _type_julia_spelling(key, sanitize)
        kind = get(kinds, jn, nothing)
        kind === nothing && continue           # not emitted: STL-internal, blocklisted, a dedup loser
        kind == "placeholder" && continue      # a definition that fell to a forward declaration is not owned
        push!(covered, jn)
        layout = get(layouts, jn, nothing)
        managed = get(kinds, "Managed" * jn, "") == "managed" ? "Managed" * jn : nothing
        types[String(key)] = Dict{String,Any}(
            "julia_name" => jn,
            "kind" => kind,
            "byte_size" => get(info, "byte_size", nothing),
            "scopes" => get(info, "scopes", nothing),
            "decl_files" => get(info, "decl_files", nothing),
            "layout_signature" => _layout_signature(info),
            "layout" => layout === nothing ? nothing : Any[layout[1], layout[2]],
            "class_risk" => jn in class_risk,
            "managed" => managed,
            # For an enum: `[base, bound, value]` per enumerator, in declaration
            # order, where `bound` is the name the owner's text binds it under
            # (`_render_enum_chunks`'s collision rule applied), so an importer
            # aliases what exists.
            "enumerators" => kind == "enum" ? get(enumerators, jn, nothing) : nothing,
            "strong_members" => _strong_members(metadata, String(key); index = strong_index),
            "entry_sha" => _sha256_hex(_canonical_text(info)))
        # A system struct here because a function points at one (`_emitted_by`).
        _is_pointee(info) && (types[String(key)]["pointee"] = true)
        # Whether the class's owning type (its `Managed` type or factory
        # struct) converts to `Ref{T}`, read off the text: a plain call that
        # takes a reference passes it only then.
        (managed !== nothing || kind == "idiomatic") &&
            (types[String(key)]["managed_ref"] =
                occursin("\nBase.cconvert(::Type{Ref{$jn}}, obj::$(something(managed, jn)))", text))
    end
    for (name, kind) in kinds
        kind == "placeholder" || continue
        name in covered && continue
        haskey(types, name) && continue
        types[name] = Dict{String,Any}("julia_name" => name, "kind" => "placeholder")
    end
    bound = sort!(unique!(String[String(get(f, "mangled", "")) for f in get(metadata, "functions", Any[])
                                  if f isa AbstractDict && !isempty(get(f, "mangled", ""))]))
    return Dict{String,Any}("version" => 1, "module" => String(module_name),
                            "language" => string(language), "library" => basename(String(library)),
                            "types" => types, "bound_symbols" => bound)
end

"Write `manifest` as `TYPE_MANIFEST` under `dir`, sorted; returns its path."
function _write_type_manifest(dir::AbstractString, manifest::AbstractDict)::String
    mkpath(dir)
    path = joinpath(dir, TYPE_MANIFEST)
    open(path, "w") do io
        _print_json_sorted(io, manifest)
    end
    return path
end

"The manifest under `dir`, or `nothing` when there is none."
function _read_type_manifest(dir::AbstractString)
    path = joinpath(dir, TYPE_MANIFEST)
    return isfile(path) ? _read_json(path) : nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# The ownership rule
# ─────────────────────────────────────────────────────────────────────────────

"""
    _earlier_library(mod, manifest, metadata, library) -> NamedTuple

One library wrapped before the one being wrapped: its module name (`mod`), the
manifest its wrap wrote (`_read_type_manifest`), its metadata as built
(`compilation_metadata.json`, never the pre-pass's copy) and the path of its
library file. `GraphMode.wrap_graph_project` builds the list in topological
order.
"""
_earlier_library(mod::AbstractString, manifest::AbstractDict, metadata::AbstractDict,
                 library::AbstractString) =
    (mod = String(mod), manifest = manifest, metadata = metadata, library = String(library),
     manifest_path = joinpath(dirname(String(library)), TYPE_MANIFEST))

"The `functions` rows of `metadata` that are constructors or destructors of class `key`."
function _raii_rows(metadata, key::AbstractString)::Vector{Any}
    rows = Any[]
    for f in get(metadata, "functions", Any[])
        f isa AbstractDict || continue
        get(f, "is_method", false) || continue
        haskey(f, "virtual_dispatch") && continue        # under the destructor's name, not one
        cls = String(get(f, "class", ""))
        (cls == key || _bare_class_key(cls) == key) || continue
        demangled = String(get(f, "demangled", ""))
        (occursin("~", demangled) || String(get(f, "name", "")) == _bare_class_key(cls)) || continue
        push!(rows, f)
    end
    sort!(rows; by = f -> String(get(f, "mangled", "")))
    return rows
end

"Extensions of a translation unit's main file: a type declared only in one is local to it."
const _TU_SOURCE_EXTS = (".c", ".cc", ".cpp", ".cxx", ".c++", ".cp", ".m", ".mm", ".cu")

"""
    _tu_local(entry) -> Bool

Whether a type entry (metadata definition or manifest row) was declared only
in translation units' own source files, never in a header. Such a type is
private to the file that defines it: C has one tag scope, so two libraries'
`typedef struct {…} MemBuffer;` in two `.c` files meet on name and scope and
are still two types (libwebp's decoder and demuxer). Decided by extension
alone, so it does not depend on how either library spelled the path. Unknown
`decl_files` (metadata from before provenance) is not local. Neither is an
instance of a class template the build's templates unit instantiated
(`[graph.types.<target>] templates`): the DWARF declares it where the explicit
instantiation stands, in that unit, and the template is in a header.
"""
function _tu_local(entry)::Bool
    files = get(entry, "decl_files", nothing)
    files isa AbstractVector || return false
    files = [f for f in files if !_is_template_instantiation_tu(String(f))]
    isempty(files) && return false
    return all(f -> lowercase(last(splitext(String(f)))) in _TU_SOURCE_EXTS, files)
end

# The earlier libraries whose manifests emitted `key` as their own type (never
# a placeholder), in load order, each with its manifest row. A system struct an
# earlier library laid out only because a function points at one (`pointee`) owns
# the type for a library that has no definition of its own either (`pointees`),
# and only where no library has a real one.
function _emitted_by(earlier::AbstractVector, key::AbstractString; pointees::Bool = false)
    owners = Any[]
    for e in earlier
        t = get(get(e.manifest, "types", Dict{String,Any}()), key, nothing)
        t isa AbstractDict || continue
        get(t, "kind", "") == "placeholder" && continue
        push!(owners, (e, t))
    end
    real = filter(o -> get(o[2], "pointee", false) != true, owners)
    return (isempty(real) && pointees) ? owners : real
end

# The owner's definition of the type its manifest lists under `key`: its
# metadata's, or for a `pointee` what the build read of it.
function _owner_entry(metadata::AbstractDict, key::AbstractString, row::AbstractDict)
    get(row, "pointee", false) == true ||
        return get(get(metadata, "struct_definitions", Dict{String,Any}()), key, nothing)
    r = get(get(metadata, "pointee_records", Dict{String,Any}()), key, nothing)
    def = r isa AbstractDict ? get(r, "definition", nothing) : nothing
    return def isa AbstractDict ? merge(Dict{String,Any}(def), Dict{String,Any}("pointee" => true)) : nothing
end

"""
    _scope_alternates(key, here) -> Vector{Tuple{String,String,String}}

The other spelling another library may have for the type `key` names here, as
`(key there, scope, bare name)`. A library that has two types of one bare name
in different scopes gives each its scoped name (`Compiler._scope_shared_names!`:
`TDirectory::TContext`, with `bare_name`); one that knows only one of them
keeps the bare name (`TContext`, scope `TDirectory`). They are one C++ type.
So a split entry here may be a bare one there, of its scope; and a bare entry
here with exactly one known scope may be a split one there. A name with no
entry here (reached by declaration only) has no scope to go by and has none.
"""
function _scope_alternates(key::AbstractString, here)::Vector{Tuple{String,String,String}}
    out = Tuple{String,String,String}[]
    here isa AbstractDict || return out
    pre = startswith(key, "__enum__") ? "__enum__" : ""
    name = String(key[length(pre)+1:end])
    b = get(here, "bare_name", nothing)
    if b isa AbstractString
        endswith(name, "::" * b) && push!(out, (pre * b, String(chop(name; tail = length(b) + 2)), String(b)))
    else
        hs = get(here, "scopes", nothing)
        if hs isa AbstractVector && length(hs) == 1 && !isempty(String(hs[1]))
            push!(out, (pre * String(hs[1]) * "::" * name, String(hs[1]), name))
        end
    end
    return out
end

# Whether the owner's `alt` entry is the type `_scope_alternates` looks for: a
# split entry of that bare name, or a bare entry declared in that scope.
function _is_scoped_twin(owner, alt::AbstractString, scope::AbstractString, bare::AbstractString)::Bool
    (e, t) = owner
    oe = get(get(e.metadata, "struct_definitions", Dict{String,Any}()), alt, nothing)
    oe isa AbstractDict || return false
    pre = startswith(alt, "__enum__") ? "__enum__" : ""
    if alt == pre * bare
        haskey(oe, "bare_name") && return false
        os = get(t, "scopes", get(oe, "scopes", nothing))
        return os isa AbstractVector && scope in String.(os)
    end
    return get(oe, "bare_name", nothing) == bare
end

# The scopes a type was declared in: what its entry lists, except that a split
# entry (`bare_name`) lists "" (its name carries the scope) and is in the scope
# its key spells.
function _effective_scopes(key::AbstractString, entry, listed)
    entry isa AbstractDict || return listed
    b = get(entry, "bare_name", nothing)
    b isa AbstractString || return listed
    name = replace(String(key), r"^__enum__" => "")
    endswith(name, "::" * b) || return listed
    return Any[String(chop(name; tail = length(b) + 2))]
end

"""
    _layouts_agree(a, b) -> Bool

Whether two libraries' definitions of one record describe one layout: the
same kind, record size, alignment and bases, the same placed members at the
same offsets (a bitfield at the same bits), and each member's size equal where
both libraries know it. A placed member that is no bitfield and has size 0 is
of a type that library only declares, so its size is unknown there, never
different: under constructor homing a class's definition is in the debug
information of the library that constructs it, and a library that only holds
one has a declaration (ROOT's Hist holds MathCore's `ROOT::Fit::FitConfig` in
`ROOT::Fit::Fitter`, 168 bytes in MathCore and size 0 in Hist). Two layouts
that differ in anything else, a known size included, are two layouts.
"""
function _layouts_agree(a::AbstractDict, b::AbstractDict)::Bool
    (haskey(a, "members") && haskey(b, "members")) || return _layout_signature(a) == _layout_signature(b)
    head(d) = (get(d, "kind", ""), get(d, "byte_size", nothing), get(d, "alignment", nothing),
               [(get(x, "offset", 0), get(x, "virtual", false)) for x in get(d, "base_classes", [])])
    head(a) == head(b) || return false
    placed(d) = [m for m in d["members"] if get(m, "offset", nothing) !== nothing || haskey(m, "data_bit_offset")]
    pa, pb = placed(a), placed(b)
    length(pa) == length(pb) || return false
    for (x, y) in zip(pa, pb)
        all(k -> get(x, k, nothing) == get(y, k, nothing), ("offset", "bit_size", "data_bit_offset")) || return false
        (_size_unknown(x) || _size_unknown(y)) && continue
        get(x, "size", nothing) == get(y, "size", nothing) || return false
    end
    return true
end

_size_unknown(m::AbstractDict) = get(m, "bit_size", nothing) === nothing && get(m, "size", nothing) == 0

"""
    _resolve_type_imports(metadata, earlier; pe = Sys.iswindows()) -> (imports, reports)

Who owns each type this wrapper's metadata defines or reaches, against the
libraries wrapped before it (`_earlier_library`, topological order):

1. The candidates are every key of `struct_definitions`, every record name
   reached without a definition (`_referenced_record_names`), and every header
   enum (`header_enums`) with no DWARF entry here, in sorted order.
2. The owner is the first earlier library whose manifest emitted the key as its
   own (never a placeholder). Two earlier libraries that both emitted it are
   siblings: the first is taken and the rest reported. With none, the other
   spelling of a name one library split by scope (`_scope_alternates`): this
   library's `TContext` of scope `TDirectory` is an earlier one's
   `TDirectory::TContext`, and the other way round; the import binds both
   names here (`_type_imports_chunk`). The checks below compare scopes as the
   keys spell them (`_effective_scopes`).
3. With a definition here, the owner's must be the same type: the name is
   one type on both sides (an entry marked `conflict` is one of several types
   that share the name in that library, so this one stays this library's own,
   reported); neither is
   local to a translation unit (`_tu_local`: declared only in source files,
   never a header; two such are two types that share a name, so this one
   stays this library's own, reported); the `scopes`
   meet (unknown on either side: own, reported); equal `layout_signature`s
   where this definition has one (unequal: an error naming both libraries,
   since two views of one type is an ODR violation between them); and no
   member of the type defined strongly in both (an error: two libraries claim
   it). The guard does not run on PE, where the export directory does not tell
   a COMDAT copy from a definition. A name reached without a definition has
   nothing to check.
4. No owner: the type is this wrapper's own when it has a definition, else it
   stays a forward declaration.

`imports` maps each imported key to its owner's module and Julia name, the
owner's kind and layout facts, the owner's metadata entry and `record_abi`
facts, its constructor and destructor rows (the thunk side's RAII), and the
owner's manifest digest. `reports` are the lines the wrap prints. Every step
iterates sorted keys or the given order.
"""
function _resolve_type_imports(metadata, earlier::AbstractVector; pe::Bool = Sys.iswindows())
    imports = Dict{String,Any}()
    reports = String[]
    isempty(earlier) && return (imports, reports)
    defs = get(metadata, "struct_definitions", Dict{String,Any}())
    # A header enum (the Clang.jl walk's, `header_enums`) this library's DWARF
    # lacks is a candidate on its key: an owner that emitted it from DWARF or
    # from the same header defines the one type.
    header_enum_keys = String["__enum__" * String(n) for n in keys(get(metadata, "header_enums", Dict{String,Any}()))
                              if !haskey(defs, "__enum__" * String(n))]
    candidates = sort!(unique!(vcat(String[String(k) for k in keys(defs)], _referenced_record_names(metadata),
                                    header_enum_keys)))
    strong_index = nothing      # built at the first type an earlier library also emitted
    for key in candidates
        here = get(defs, key, nothing)
        owners = _emitted_by(earlier, key; pointees = here === nothing || _is_pointee(here))
        # The key the owner has it under: this one, or the other spelling of a
        # name one library split by scope and the other did not
        # (`_scope_alternates`).
        there = key
        if isempty(owners)
            for (alt, scope, bare) in _scope_alternates(key, here)
                found = filter(o -> _is_scoped_twin(o, alt, scope, bare), _emitted_by(earlier, alt))
                isempty(found) && continue
                owners = found
                there = alt
                push!(reports, "$key: $(found[1][1].mod) emits it as `$alt`, " *
                               (alt == bare ? "the only one of that name there" :
                                              "having another type of that name in another scope") *
                               "; imported under both names")
                break
            end
        end
        isempty(owners) && continue
        (owner, otype) = owners[1]
        if length(owners) > 1
            push!(reports, "$key: emitted by $(join([o[1].mod for o in owners], " and ")); " *
                           "$(owner.mod), first in load order, is taken as its owner")
        end
        oentry = _owner_entry(owner.metadata, there, otype)
        if here isa AbstractDict
            hs = _effective_scopes(key, here, get(here, "scopes", nothing))
            os = _effective_scopes(there, oentry, get(otype, "scopes", nothing))
            if !(hs isa AbstractVector) || !(os isa AbstractVector)
                push!(reports, "$key: scope unknown on $(hs isa AbstractVector ? owner.mod : "this library")" *
                               " (metadata from before `scopes`; rebuild), so it stays this library's own")
                continue
            end
            if isempty(intersect(Set(String.(hs)), Set(String.(os))))
                push!(reports, "$key: a different type from $(owner.mod)'s " *
                               "(scopes $(join(hs, ", ")) here, $(join(os, ", ")) there); stays this library's own")
                continue
            end
            # A name several types share in ONE library is no single type
            # there: `_canonical_definition` kept one of them for the name and
            # marked it `conflict`, and nothing says the one it kept is this
            # library's. ROOT's Core has `TDirectory::TContext` and
            # `TVirtualPad::TContext`, kept the pad's, and RIO's `TContext`
            # is the directory's: one scope in common, two layouts, which is
            # the next check's ODR error and no ODR violation at all.
            oconflict = oentry isa AbstractDict && get(oentry, "conflict", false) == true
            if oconflict || get(here, "conflict", false) == true
                push!(reports, "$key: several types share this name in $(oconflict ? owner.mod : "this library") " *
                               "(one definition is kept for the name there, and it may not be this one); " *
                               "stays this library's own")
                continue
            end
            if _tu_local(here) || _tu_local(otype)
                which = _tu_local(here) ? get(here, "decl_files", String[]) : get(otype, "decl_files", String[])
                push!(reports, "$key: a different type from $(owner.mod)'s (declared in a source file, " *
                               "not a header: $(join(basename.(String.(which)), ", "))); stays this library's own")
                continue
            end
            hsig = _layout_signature(here)
            osig = String(something(get(otype, "layout_signature", nothing), ""))
            # Signatures differ also where one library only declares a
            # member's type (`_layouts_agree`): then the owner's definition,
            # the one its signature was made from, decides. That is `oentry`:
            # the owner's entry under the owner's key, which a split name spells
            # otherwise (`_scope_alternates`).
            agree = hsig == osig ||
                    (oentry isa AbstractDict && _layout_signature(oentry) == osig && _layouts_agree(here, oentry))
            if !isempty(hsig) && !isempty(osig) && !agree
                error("graph types: `$key` has one scope ($(join(hs, ", "))) and two layouts: " *
                      "$(owner.mod) built it as $osig, this library as $hsig. The two libraries " *
                      "were compiled with different views of one type (defines, packing or flags); " *
                      "fix the build rather than wrapping both.")
            end
            if !pe
                strong_index === nothing && (strong_index = _strong_member_index(metadata))
                mine = Set(_strong_members(metadata, key; index = strong_index))
                theirs = Set(String.(get(otype, "strong_members", String[])))
                both = sort!(collect(intersect(mine, theirs)))
                isempty(both) || error("graph types: `$key` has members defined strongly in both " *
                                       "$(owner.mod) and this library: $(join(first(both, 4), ", ")). " *
                                       "Two libraries claim to define it; neither can own it.")
            end
        end
        oentry isa AbstractDict || continue        # the owner's metadata moved from under its manifest
        entry = deepcopy(oentry)
        # The owner's old pick is the owner's: this library's own is what
        # `_apply_type_imports!` records (`_legacy_name_here`).
        delete!(entry, "legacy_name")
        imports[key] = Dict{String,Any}(
            "module" => owner.mod,
            "julia_name" => String(otype["julia_name"]),
            "kind" => String(get(otype, "kind", "struct")),
            "layout" => get(otype, "layout", nothing),
            "class_risk" => get(otype, "class_risk", false) == true,
            "managed" => get(otype, "managed", nothing),
            "managed_ref" => get(otype, "managed_ref", nothing),
            "enumerators" => get(otype, "enumerators", nothing),
            "owner_entry" => entry,
            "owner_key" => there,
            "record_abi" => deepcopy(get(get(owner.metadata, "record_abi", Dict{String,Any}()), there, nothing)),
            "raii" => deepcopy(_raii_rows(owner.metadata, there)),
            "owner_library" => owner.library,
            "manifest_path" => owner.manifest_path,
            "manifest_sha" => isfile(owner.manifest_path) ?
                              bytes2hex(open(SHA.sha256, owner.manifest_path)) : "")
    end
    return (imports, reports)
end

"""
    _apply_type_imports!(metadata, imports) -> metadata

The pre-pass: each imported key's entry in `struct_definitions` becomes the
owner's definition marked `"imported"` (module, name, kind, layout facts), and
is added where this metadata had none, so every reader of layouts
(`flatten_struct_members`, the layout proofs, `is_ccall_safe`,
`by_value_crossing`) sees the owner's definition without a second lookup path.
The owner's `record_abi` facts are added where this metadata lacks them.
`metadata["type_imports"]` keeps the per-owner summary the import chunk
emits (`_type_imports_chunk`).
"""
function _apply_type_imports!(metadata, imports::AbstractDict)
    isempty(imports) && return metadata
    defs = get!(metadata, "struct_definitions", Dict{String,Any}())
    abi = get!(metadata, "record_abi", Dict{String,Any}())
    for key in sort!(collect(keys(imports)); by = string)
        imp = imports[key]
        entry = deepcopy(imp["owner_entry"])
        entry["imported"] = Dict{String,Any}("module" => imp["module"], "name" => imp["julia_name"],
                                             "kind" => imp["kind"], "layout" => imp["layout"],
                                             "class_risk" => imp["class_risk"],
                                             "enumerators" => get(imp, "enumerators", nothing))
        # The owner's owning type for it, where the owner's manifest says how
        # it converts (`_imported_owners`).
        if get(imp, "managed_ref", nothing) isa Bool
            entry["imported"]["managed"] = get(imp, "managed", nothing)
            entry["imported"]["managed_ref"] = imp["managed_ref"]
        end
        # Matched through the other spelling (`_scope_alternates`): the owner's
        # name is bound here too.
        get(imp, "owner_key", key) == key || (entry["imported"]["owner_key"] = imp["owner_key"])
        # What this library's own entry said about a split (`_scope_shared_names!`):
        # an import that is a split entry here was this library's own before the
        # split (`_type_imports_chunk`'s fresh imports), and the name the old rule
        # gave it is this library's (`_legacy_enumerator_aliases`).
        let mine = get(defs, key, nothing)
            if mine isa AbstractDict
                haskey(mine, "bare_name") && (entry["imported"]["split_here"] = true)
                l = get(mine, "legacy_name", nothing)
                l isa AbstractString && (entry["imported"]["legacy_name"] = l)
            end
        end
        defs[key] = entry
        if imp["record_abi"] !== nothing && !haskey(abi, key)
            abi[key] = deepcopy(imp["record_abi"])
        end
        # An imported enum is not emitted from the header too.
        if startswith(key, "__enum__") && haskey(metadata, "header_enums")
            delete!(metadata["header_enums"], key[9:end])
        end
    end
    owners = Dict{String,Any}()
    for imp in values(imports)
        owners[String(imp["module"])] = Dict{String,Any}("manifest_path" => imp["manifest_path"],
                                                          "manifest_sha" => imp["manifest_sha"],
                                                          "library" => imp["owner_library"])
    end
    metadata["type_imports"] = owners
    return metadata
end

"""
    _drop_functions_bound_earlier!(metadata, earlier) -> Int

Remove from `metadata["functions"]` every function an earlier library's wrapper
binds (its manifest's `bound_symbols`): an inline member or free function of
an owner's headers, emitted weak in this library too. One Julia function per
C++ function, and no two thunks of one name behind the thunk cache's
first-engine-wins. Returns how many were dropped.
"""
function _drop_functions_bound_earlier!(metadata, earlier::AbstractVector)::Int
    bound = Set{String}()
    for e in earlier
        union!(bound, String.(get(e.manifest, "bound_symbols", String[])))
    end
    (isempty(bound) || !haskey(metadata, "functions")) && return 0
    before = length(metadata["functions"])
    filter!(f -> !(String(get(f, "mangled", "")) in bound), metadata["functions"])
    return before - length(metadata["functions"])
end

"""
    _earlier_placeholders(metadata, earlier) -> Dict{String,Vector{Vector{String}}}

For each type this library defines as its own, the earlier libraries whose
wrapper holds only a forward declaration of it (`struct K end`, a `placeholder`
in their manifest): `key => [[module, julia_name], …]`, in load order. That
happens when a library reaches a class by declaration and the class's owner is
wrapped after it (no link dependency, and the sorted-id tie-break put the owner
later). The owner then emits the pointer conversions that let its owning types
pass into the earlier library's functions (`_placeholder_conversions_chunk`).
"""
function _earlier_placeholders(metadata, earlier::AbstractVector)
    defs = get(metadata, "struct_definitions", Dict{String,Any}())
    out = Dict{String,Vector{Vector{String}}}()
    for e in earlier
        for (name, t) in get(e.manifest, "types", Dict{String,Any}())
            t isa AbstractDict && get(t, "kind", "") == "placeholder" || continue
            info = get(defs, name, nothing)
            (info isa AbstractDict && _emits_type(name, info)) || continue
            push!(get!(() -> Vector{String}[], out, String(name)), String[e.mod, String(get(t, "julia_name", name))])
        end
    end
    return out
end

"""
    _placeholder_conversions_chunk(placeholders, handle_types) -> String

The owner's side of `_earlier_placeholders`: for each of its classes an earlier
library holds as `struct K end`, and for each owning type this wrapper emits
for the class (`handle_types`: the class's Julia name to its `Managed<K>` or
factory struct, both with a `handle` field), a `Base.unsafe_convert` to
`Ptr{<Earlier>.K}`, so an owned object passes into the earlier library's
functions, whose ccall types name its placeholder. Sorted by class, then
module. Raw pointers convert already; a by-value use is impossible through a
placeholder, and user code dispatching on `Ptr{<Earlier>.K}` does not match
`Ptr{<Owner>.K}`, which is documented, not fixed.
"""
function _placeholder_conversions_chunk(placeholders::AbstractDict, handle_types::AbstractDict)::String
    lines = String[]
    for key in sort!(collect(keys(placeholders)); by = string)
        hts = get(handle_types, key, String[])
        isempty(hts) && continue
        for (mod, jn) in sort(placeholders[key])
            for ht in sort(collect(hts))
                target = "Ptr{Base.parentmodule(@__MODULE__).$(mod).$(jn)}"
                push!(lines, "Base.unsafe_convert(::Type{$target}, o::$ht) = $target(o.handle)")
            end
        end
    end
    isempty(lines) && return ""
    return """
    # ── Earlier libraries' placeholders of this library's classes ────────────
    # A library wrapped before this one reached these classes by declaration
    # alone, so it holds `struct K end` and its functions take a pointer to
    # that. This library owns the classes: its owning types convert to those
    # pointers, so an object made here passes into that library's functions.
    $(join(lines, "\n"))

    """
end

"""
    _graph_subclassed(metadatas) -> Vector{String}

The base class names every record of `metadatas` derives from, sorted: what
the D0 factory-struct rule must also know about (`has_subclass` is otherwise
this library's view alone, and a dependent library deriving from a class
breaks the direct deleting-destructor call the same way).
"""
function _graph_subclassed(metadatas)::Vector{String}
    out = Set{String}()
    for md in metadatas
        for (_, info) in get(md, "struct_definitions", Dict{String,Any}())
            info isa AbstractDict || continue
            for b in get(info, "base_classes", Any[])
                b isa AbstractDict || continue
                t = replace(String(get(b, "type", "")), r"^(class|struct)\s+" => "")
                isempty(t) || push!(out, t)
            end
        end
    end
    return sort!(collect(out))
end

# ─────────────────────────────────────────────────────────────────────────────
# What the generators emit for imports
# ─────────────────────────────────────────────────────────────────────────────

"""
    _imported_owners(dwarf_structs, sanitize) -> Dict{String,NamedTuple}

The owning Julia type of each imported class that has one, by the class's name
here: what the owner's wrapper deletes its objects through. `name` is that
type there (`ManagedTank`, or the class's own factory struct), `mod` the
owner's module, `by_ref` whether it converts where C++ takes a reference on
a plain call (the owner's text says: a class made with `new`), and `spelled`
what a signature here writes: a mark that `_name_imported_owners` replaces
once the names this module binds are known, or, for a factory struct, the
class's name here, which is that struct. A class whose owner's manifest does
not say `managed_ref` (wrapped before it was recorded) has no entry.
A class can have both types (`factory` with a `Managed` name: a factory's
struct, and the type of an object whose virtual functions are Julia's).
"""
function _imported_owners(dwarf_structs, sanitize)
    out = Dict{String,NamedTuple{(:mod, :name, :by_ref, :spelled, :factory),Tuple{String,String,Bool,String,Bool}}}()
    for (k, v) in dwarf_structs
        imp = _import_of(v)
        imp === nothing && continue
        by_ref = get(imp, "managed_ref", nothing)
        by_ref isa Bool || continue
        here = _type_julia_spelling(k, sanitize)
        mod = String(imp["module"])
        managed = get(imp, "managed", nothing)
        factory = get(imp, "kind", "") == "idiomatic"
        if managed isa AbstractString
            out[here] = (mod = mod, name = String(managed), by_ref = by_ref, spelled = "_rb_owner_$(mod)_$(managed)_", factory = factory)
        elseif factory
            out[here] = (mod = mod, name = String(imp["name"]), by_ref = by_ref, spelled = here, factory = true)
        end
    end
    return out
end

"""
    _managed_aliases(owners, claimed) -> (aliases, refused)

Of the owners' `Managed` types (`_imported_owners`), the ones this module can
name as the owner does: `aliases` maps `(module, name)` to that name, and
`refused` lists the rest, whose name something here binds already (`claimed`)
or an earlier owner's type of that name took.
"""
function _managed_aliases(owners::AbstractDict, claimed)
    aliases = Dict{Tuple{String,String},String}()
    refused = Tuple{String,String}[]
    used = Set{String}()
    for at in sort!(unique!(Tuple{String,String}[(o.mod, o.name) for (here, o) in owners if o.spelled != here]))
        if at[2] in used || at[2] in claimed
            push!(refused, at)
        else
            push!(used, at[2])
            aliases[at] = at[2]
        end
    end
    return (aliases, refused)
end

"""
    _name_imported_owners(text, owners, aliases) -> String

`text` with each mark a signature carries for an owner's `Managed` type
(`_imported_owners`) written as the alias the import section binds
(`aliases`, from `_type_imports_chunk`), or, where it binds none, as the owner's own name through the graph module.
"""
function _name_imported_owners(text::AbstractString, owners::AbstractDict, aliases::AbstractDict)::String
    marks = Pair{String,String}[o.spelled => get(aliases, (o.mod, o.name), "Base.parentmodule(@__MODULE__).$(o.mod).$(o.name)")
                                for (here, o) in owners if o.spelled != here]
    return isempty(marks) ? String(text) : replace(String(text), sort!(unique!(marks); by = first)...)
end

"""
    _fresh_imports(dwarf_structs, sanitize) -> Set{String}

The imports, by their name here, that exist only because a bare name was split
by scope (`Compiler._scope_shared_names!`): a split entry of this library
(`split_here`, which was this library's own enum before the split, a conflicted
name never being imported), or one matched through the other spelling
(`owner_key`). In the import section they give way to the imports and own enums
that are not (`_type_imports_chunk`), so an older wrapper's bare enumerator
names stay where they were (RIO's `kSTLstring`, EReadWrite's). Returning an
empty set takes the rule out.
"""
function _fresh_imports(dwarf_structs, sanitize)::Set{String}
    out = Set{String}()
    for (k, v) in dwarf_structs
        imp = _import_of(v)
        imp === nothing && continue
        (get(imp, "split_here", false) == true || haskey(imp, "owner_key")) &&
            push!(out, _type_julia_spelling(k, sanitize))
    end
    return out
end

"""
    _type_imports_chunk(dwarf_structs, sanitize, metadata, output_dir, taken)
        -> (text, enumerator_names, managed_aliases)

The import section of a wrapper: one
`const <name> = Base.parentmodule(@__MODULE__).<Owner>.<name>` per imported
type, sorted by owner then name; for an imported enum, one more per enumerator,
aliasing the name the owner's text binds it under, so a value reads the same
from either module (`World.Happy === Hello.Happy`; the Hub's hello_world report,
2026-11-11). An enumerator whose name the importer binds itself (`taken`:
`_toplevel_names` of the wrapper without this section), names as an imported
type, or shares with another imported enum is bound as `<enum>_<name>`, the
rule the owner's `_render_enum_chunks` applies, with a comment saying so, and
the same exception for a split by scope: an import that exists only because of
one (a split entry here, `split_here`, or one matched through the other
spelling) gives way to an import that does not, and to this library's own enums
that are not fresh (`reserved`), so it takes no bare name an older wrapper
bound (RIO's `kSTLstring`, EReadWrite's, beside the newly imported
`ROOT::ESTLType`). Then
`IMPORTED_FROM` (each owner's manifest, relative to this wrapper, and its digest
as imported) and `_check_type_imports`, which `__init__` calls to warn when an
owner was re-wrapped since. `enumerator_names` maps each imported enum's name
here to the enumerator names bound here, for the export list. After the types,
the owning type of each class that has one (`const ManagedX = ….ManagedX`),
left out where the module binds that name itself (`pending`: its enums' names,
which `taken` does not have); `managed_aliases` says which. Empty when
nothing is imported, so a single-library wrapper is unchanged.
"""
function _type_imports_chunk(dwarf_structs, sanitize, metadata, output_dir::AbstractString,
                             taken::AbstractDict = Dict{String,Symbol}(); reserved = Set{String}(),
                             pending = Set{String}())
    lines = Tuple{String,String,String}[]
    enums = Tuple{String,String,String,Vector{Any}}[]   # (module, name here, owner's name, enumerators)
    fresh_imports = _fresh_imports(dwarf_structs, sanitize)
    also = Tuple{String,String,String}[]
    for (k, v) in dwarf_structs
        imp = _import_of(v)
        imp === nothing && continue
        name = _type_julia_spelling(k, sanitize)
        push!(lines, (String(imp["module"]), name, String(imp["name"])))
        # A type this library names `TContext` and its owner `TDirectory_TContext`
        # answers to both here, as it would were it this library's own.
        haskey(imp, "owner_key") && String(imp["name"]) != name &&
            push!(also, (String(imp["module"]), String(imp["name"]), String(imp["name"])))
        en = get(imp, "enumerators", nothing)
        en isa AbstractVector && !isempty(en) && push!(enums, (String(imp["module"]), name, String(imp["name"]), en))
    end
    enumerator_names = Dict{String,Vector{String}}()
    isempty(lines) && return ("", enumerator_names, Dict{Tuple{String,String},String}())
    for l in also
        (haskey(taken, l[2]) || any(x -> x[2] == l[2], lines)) || push!(lines, l)
    end
    sort!(unique!(lines))
    # What an owner's `Managed` type may not take: every name this module binds
    # itself, its own enums' (`pending`) and the other imports' included.
    claimed = union(Set{String}(keys(taken)), pending, (l[2] for l in lines),
                    (String(e[1]) for x in enums for e in x[4] if e isa AbstractVector && length(e) >= 2))
    sort!(enums; by = e -> (e[1], e[2]))
    io = IOBuffer()
    print(io, """
        # ── Types owned by other libraries of this graph ─────────────────────────
        # Each is defined once, by the wrapper of the library that homes it, and
        # imported here so one C++ type is one Julia type across the graph: a
        # pointer, a `Managed` object or a value from that module passes straight
        # into this one's functions. An enum's values come with it, under the names
        # the owner binds them to. This file loads only through the graph module,
        # which includes the owners first.
        """)
    for (mod, name, owner_name) in lines
        # `..Owner.X` is import syntax, not an expression: the parent module is
        # the graph module, which included the owner before this file.
        println(io, "const ", name, " = Base.parentmodule(@__MODULE__).", mod, ".", owner_name)
    end
    # The owners' `Managed` types, under the names they have there.
    (managed_aliases, managed_refused) = _managed_aliases(_imported_owners(dwarf_structs, sanitize), claimed)
    for (mod, name) in sort!(collect(keys(managed_aliases)))
        println(io, "const ", name, " = Base.parentmodule(@__MODULE__).", mod, ".", name)
    end
    isempty(managed_refused) ||
        println("  wrap: $(length(managed_refused)) owning type(s) of other libraries of the graph keep their owner's name ",
                "only, since this module binds it itself: ", join(("$m.$n" for (m, n) in managed_refused), ", "))
    # The enumerators, with the owner's collision rule: a base name this wrapper
    # binds itself, names as an imported type, or shares with another imported
    # enum is bound as `<enum>_<name>`.
    used = Set{String}(keys(taken))
    union!(used, (l[2] for l in lines))
    owners_of = Dict{String,Vector{String}}()
    for (_, name, _, en) in enums, e in en
        e isa AbstractVector && length(e) >= 2 && push!(get!(owners_of, String(e[1]), String[]), name)
    end
    for (mod, name, owner_name, en) in enums
        bound_here = String[]
        for e in en
            (e isa AbstractVector && length(e) >= 2) || continue
            base = String(e[1])
            owner_bound = String(e[2])
            # As in `_render_enum_chunks`: a fresh import takes no bare name from
            # an import that is not fresh, nor from this library's own enums
            # that are not (`reserved`).
            shared = let own = owners_of[base], old = filter(o -> !(o in fresh_imports), own)
                length(own) > 1 && !(length(old) == 1 && old[1] == name)
            end
            collides = haskey(taken, base) || any(l -> l[2] == base, lines) || shared ||
                       (name in fresh_imports && base in reserved)
            final = collides ? "$(name)_$(base)" : base
            while collides && final in used
                final *= "_"
            end
            push!(used, final)
            push!(bound_here, final)
            collides && println(io, "# `", base, "` also names something this module binds; the enumerator is `", final, "`.")
            println(io, "const ", _escape_keyword(final), " = Base.parentmodule(@__MODULE__).", mod, ".",
                    _escape_keyword(owner_bound))
        end
        enumerator_names[name] = bound_here
    end
    owners = get(metadata, "type_imports", Dict{String,Any}())
    print(io, "\nconst IMPORTED_FROM = Dict{Symbol,Tuple{String,String}}(\n")
    for mod in sort!(collect(keys(owners)); by = string)
        o = owners[mod]
        rel = replace(relpath(String(o["manifest_path"]), String(output_dir)), '\\' => '/')
        println(io, "    :", mod, " => (", repr(rel), ", ", repr(String(o["manifest_sha"])), "),")
    end
    print(io, """
        )

        # An owner re-wrapped since this wrapper was generated may spell or lay out
        # a type differently. Only a warning: the graph module re-wraps every
        # library together, so this fires only when files were moved by hand.
        function _check_type_imports()
            for (mod, (rel, sha)) in IMPORTED_FROM
                path = joinpath(@__DIR__, rel)
                isfile(path) || continue
                actual = try
                    bytes2hex(open(RepliBuild.SHA.sha256, path))
                catch
                    ""
                end
                if !isempty(actual) && actual != sha
                    @warn "\$(nameof(@__MODULE__)): the types imported from \$mod were generated against another wrap of it; re-run wrap on the graph." *
                          "\\n  manifest: \$path"
                end
            end
            return nothing
        end

        """)
    return (String(take!(io)), enumerator_names, managed_aliases)
end

"""
    _enumerator_facts(enum_chunks, enum_member_names) -> Dict{String,Any}

What `_type_manifest` records per emitted enum, from the generator's pending
enum list and what `_render_enum_chunks` bound: `enum name => [[base, bound,
value], …]` in declaration order, `base` the sanitized enumerator name and
`bound` the name the text binds it under (the collision prefix applied). An
alias carries its canonical's enumerators; a bitflag alias has no enum type and
is left out.
"""
function _enumerator_facts(enum_chunks, enum_member_names::AbstractDict)
    out = Dict{String,Any}()
    for c in enum_chunks
        c isa _PendingEnum || continue
        bound = get(enum_member_names, c.name, nothing)
        bound isa AbstractVector && length(bound) == length(c.members) || continue
        _is_bitflag_enum(last.(c.members)) && continue
        out[c.name] = Any[Any[String(b), String(bd), v] for ((b, v), bd) in zip(c.members, bound)]
    end
    for c in enum_chunks
        c isa _PendingEnumAlias && haskey(out, c.canonical) && (out[c.name] = out[c.canonical])
    end
    return out
end

"""
    _type_imports_file(imports) -> Dict

The sidecar the thunk side reads (`JLCSIRGenerator.apply_type_imports!`): per
imported key, the owner's module and Julia name, its metadata entry with its
`conflict` marks, its `record_abi` facts, its constructor and destructor rows,
and its library's path.
"""
function _type_imports_file(imports::AbstractDict)
    out = Dict{String,Any}()
    for (key, imp) in imports
        _is_pointee(imp["owner_entry"]) && continue        # it crosses no thunk by value
        out[String(key)] = Dict{String,Any}(
            "module" => imp["module"], "julia_name" => imp["julia_name"],
            "owner_entry" => imp["owner_entry"], "record_abi" => imp["record_abi"],
            "raii" => imp["raii"], "owner_library" => imp["owner_library"])
        # The owner's key, where it spells the type otherwise (`_scope_alternates`).
        k = get(imp, "owner_key", key)
        k == key || (out[String(key)]["owner_key"] = k)
    end
    return Dict{String,Any}("version" => 1, "imports" => out)
end

"""
    _write_type_imports(dir, imports)

Write `TYPE_IMPORTS` under `dir` for a wrap that imported something, and remove
a stale one otherwise.
"""
function _write_type_imports(dir::AbstractString, imports::AbstractDict)
    path = joinpath(dir, TYPE_IMPORTS)
    if isempty(imports)
        rm(path; force = true)
        return nothing
    end
    mkpath(dir)
    open(path, "w") do io
        _print_json_sorted(io, _type_imports_file(imports))
    end
    return path
end

# ─────────────────────────────────────────────────────────────────────────────
# The write-time guard
# ─────────────────────────────────────────────────────────────────────────────

"""
    _assert_no_imported_redefinition(wrapper_content, module_name, imported)

Refuse a wrapper whose text defines a type it imports: a `struct`, `mutable
struct`, `@enum`, `primitive type` or `Managed<X>` for any name in `imported`.
Checked on the text, like the other write-time guards: an emission loop that
forgot `_emits_type` is a refused wrap here, not Julia's "invalid redefinition
of constant" when a consumer loads the graph.
"""
function _assert_no_imported_redefinition(wrapper_content::AbstractString, module_name::AbstractString,
                                          imported::AbstractVector)
    isempty(imported) && return nothing
    offenders = String[]
    for name in imported
        n = Regex("^\\s*(?:mutable\\s+)?struct\\s+$(name)\\b", "m")
        e = Regex("^\\s*(?:@enum|primitive\\s+type)\\s+$(name)\\b", "m")
        g = Regex("^\\s*mutable\\s+struct\\s+Managed$(name)\\b", "m")
        occursin(n, wrapper_content) && push!(offenders, "$name (a struct)")
        occursin(e, wrapper_content) && push!(offenders, "$name (an enum)")
        occursin(g, wrapper_content) && push!(offenders, "Managed$name")
    end
    isempty(offenders) && return nothing
    error("""
    Refusing to write wrapper '$module_name': $(length(offenders)) imported type(s) are \
    also defined by the module, which would redefine a constant when the graph module loads.

      $(join(offenders, "\n  "))

    An imported type is one `const` naming the owner's and nothing else; every loop that \
    emits something per type asks `_emits_type`. One of them did not.
    """)
end

"""
    _graph_type_names(metadata, language) -> Set{String}

The type names a graph library's wrapper may bind at top level, read off its
metadata before anything is generated: each record's and enum's Julia name
(and its bare `legacy_name`), each enumerator, and the name of every type a
member, parameter, return or global spells (forward declarations, imported
types), through the generator's own sanitizer (`_sanitize_cpp_type_name`,
`_sanitize_c_type_name`). A superset of what the text binds, never less:
`GraphMode.library_module_names` keeps a library's module name out of it, so
in a graph the module gives way and a type keeps its name.
"""
function _graph_type_names(metadata::AbstractDict, language::Symbol)::Set{String}
    sanitize = language == :c ? _sanitize_c_type_name : _sanitize_cpp_type_name
    norm(n) = replace(replace(replace(sanitize(String(n)), "*" => "Ptr"), "&" => "Ref"),
                      r"[^a-zA-Z0-9_]" => "_")
    out = Set{String}()
    add!(n) = (isempty(n) || (push!(out, String(n)); push!(out, norm(n))); nothing)
    function spelled!(jt)
        jt isa AbstractString || return
        t = strip(String(jt))
        while true
            if (startswith(t, "Ptr{") || startswith(t, "Ref{")) && endswith(t, "}")
                t = strip(t[5:end-1])
            elseif startswith(t, "NTuple{")
                inner = peel_container_arg(t)
                inner === nothing && break
                t = strip(inner)
            else
                break
            end
        end
        isempty(t) || push!(out, norm(t))
        return
    end
    for (k, v) in get(metadata, "struct_definitions", Dict{String,Any}())
        if startswith(k, "__enum__")
            add!(k[9:end])
            v isa AbstractDict || continue
            for e in get(v, "enumerators", Any[])
                e isa AbstractDict && add!(String(get(e, "name", "")))
            end
        else
            add!(k)
            v isa AbstractDict || continue
            ln = get(v, "legacy_name", nothing)
            ln isa AbstractString && add!(ln)
            for m in get(v, "members", Any[])
                m isa AbstractDict && spelled!(get(m, "julia_type", nothing))
            end
        end
    end
    # The system structs laid out for a pointer parameter, and what they hold
    # (`_adopt_pointee_records!`).
    for (k, r) in get(metadata, "pointee_records", Dict{String,Any}())
        r isa AbstractDict && haskey(r, "definition") && add!(String(k))
    end
    for f in get(metadata, "functions", Any[])
        f isa AbstractDict || continue
        for p in get(f, "parameters", Any[])
            p isa AbstractDict && spelled!(get(p, "julia_type", nothing))
        end
        r = get(f, "return_type", nothing)
        r isa AbstractDict && spelled!(get(r, "julia_type", nothing))
    end
    for (_, g) in get(metadata, "globals", Dict{String,Any}())
        g isa AbstractDict && spelled!(get(g, "julia_type", nothing))
    end
    return out
end
