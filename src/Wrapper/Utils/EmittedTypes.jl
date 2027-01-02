# Wrapper/Utils/EmittedTypes.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Types the emitted text defines, and what a signature may name: typed pointer
# returns, forward pointers, undefined `ccall` types.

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
_emitted_struct_fields(source::AbstractString)::Dict{String,Set{String}} =
    Dict{String,Set{String}}(k => Set{String}(first.(v)) for (k, v) in _emitted_field_lists(source))

"""
    _emitted_field_lists(source) -> Dict{String,Vector{Tuple{String,String}}}

`_emitted_struct_fields` in the order the struct has them, each with its type as
written (`""` where it has none).
"""
function _emitted_field_lists(source::AbstractString)::Dict{String,Vector{Tuple{String,String}}}
    out = Dict{String,Vector{Tuple{String,String}}}()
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
            fields = Tuple{String,String}[]
            for f in x.args[3].args
                f isa Expr && f.head === :const && (f = f.args[1])
                if f isa Symbol
                    push!(fields, (string(f), ""))
                elseif f isa Expr && f.head === :(::) && length(f.args) == 2 && f.args[1] isa Symbol
                    push!(fields, (string(f.args[1]), string(f.args[2])))
                end
            end
            out[string(head)] = fields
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
    for m in eachmatch(r"@ccall\s+(?:gc_safe = true\s+)?[A-Za-z_][\w.]*\.var\"[^\"]*\"\(([^)]*)\)::([A-Za-z_][\w{}, ]*)", code)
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
