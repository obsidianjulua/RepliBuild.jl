# =============================================================================
# FUNCTION POINTER SIGNATURE PARSING
# =============================================================================

"""
    parse_function_pointer_signature(fp_sig::String)::Union{String, Nothing}

Parse DWARF function pointer signature into Julia cfunction format.

# Format
DWARF format: `"function_ptr(return_type; param1, param2, ...)"`
Julia format: `"my_callback, return_type, (param1, param2, ...)"`

# Example
```julia
parse_function_pointer_signature("function_ptr(void; Ray*, AABB*, RayHit*)")
# => "my_callback, Cvoid, (Ptr{Ray}, Ptr{AABB}, Ptr{RayHit})"
```
"""
function parse_function_pointer_signature(fp_sig::String, registry::TypeRegistry)::Union{String, Nothing}
    # Match: function_ptr(return_type) or function_ptr(return_type; params...)
    m = match(r"^function_ptr\(([^;)]+)(?:;\s*(.+))?\)$", fp_sig)

    if isnothing(m)
        return nothing
    end

    return_type = String(strip(m.captures[1]))
    params_str = isnothing(m.captures[2]) ? nothing : String(strip(m.captures[2]))
    params_str == "void" && (params_str = nothing)       # `R (*)(void)` takes nothing
    # A variadic callback is none `@cfunction` can make.
    params_str !== nothing && occursin("...", params_str) && return nothing

    # Map return type
    julia_return = infer_julia_type(registry, return_type, context="callback return type")

    # Map parameter types
    if isnothing(params_str) || isempty(strip(params_str))
        # No parameters - () in Julia
        return "my_callback, $julia_return, ()"
    else
        # Parse and map each parameter
        param_types = split(params_str, ",")
        julia_params = String[]

        for p in param_types
            p_stripped = String(strip(p))
            if !isempty(p_stripped)
                # Extract just the type by removing the parameter name
                # For "const double* x" or "size_t n", we need just the type part
                # Split by whitespace and take all but the last token (which is the param name)
                tokens = split(p_stripped)
                if length(tokens) > 1
                    # Check if last token looks like a parameter name (alphanumeric, not a type modifier)
                    last_token = tokens[end]
                    # If it doesn't end with *, &, or [], it's likely a parameter name
                    if !endswith(last_token, '*') && !endswith(last_token, '&') && !occursin('[', last_token)
                        # Remove the parameter name, keep the type
                        p_type = join(tokens[1:end-1], " ")
                    else
                        p_type = p_stripped
                    end
                else
                    p_type = p_stripped
                end

                julia_p = infer_julia_type(registry, p_type, context="callback parameter")
                push!(julia_params, julia_p)
            end
        end

        if isempty(julia_params)
            return "my_callback, $julia_return, ()"
        else
            param_tuple = "(" * join(julia_params, ", ") * ",)"  # Trailing comma for proper tuple
            return "my_callback, $julia_return, $param_tuple"
        end
    end
end

import ..Compiler: cpp_to_julia_type

"""
    _callback_typedef_signature(param, metadata) -> Union{String,Nothing}

The header signature (`function_pointer_typedefs`) of the typedef a callback
parameter is declared with (`function_pointer_typedef`, recorded from DWARF), in
`parse_function_pointer_signature`'s input form. `nothing` when the parameter
has no typedef, or the headers do not spell that typedef.

Asked only for metadata from before DWARF signatures listed their parameters
(`_callback_signature`). It is the header's text cut by regular expressions, so
it does not know what a name in it is: `void (*)(void)` was documented as taking
a `Cvoid`, which `@cfunction` refuses, and `unsigned char` as `Cuint`.

The example used to come from whichever header typedef's name best matched the
parameter's or the function's name. The score tied often and fell back to the
first typedef in the table, both in `Dict` order, so the example changed with
the Julia release, and it was often another callback's: llama.cpp's
`ggml_backend_compare_graph_backend` documented a signature unrelated to its
`ggml_backend_eval_callback`. A wrong example is worse than none, since a
callback built from it is called with the wrong arguments.
"""
function _callback_typedef_signature(param, metadata)::Union{String,Nothing}
    td = get(param, "function_pointer_typedef", nothing)
    td isa AbstractString || return nothing
    table = get(metadata, "function_pointer_typedefs", nothing)
    table isa AbstractDict || return nothing
    info = get(table, td, nothing)
    info isa AbstractDict || return nothing
    ret = info["return_type"]
    params = info["parameters"]
    return isempty(params) ? "function_ptr($ret)" : "function_ptr($ret; $(join(params, ", ")))"
end

"""
    _split_c_type_list(s, sep) -> Vector{String}

Split a list of C type spellings on `sep` at depth 0 of `()`, `<>` and `[]`. A
type holds separators of its own: `std::map<int, int>*` has a comma, and a
function pointer has a `;` and commas inside its parentheses.
"""
function _split_c_type_list(s::AbstractString, sep::Char)::Vector{String}
    parts = String[]
    depth = 0
    start = firstindex(s)
    for i in eachindex(s)
        c = s[i]
        if c in ('(', '<', '[')
            depth += 1
        elseif c in (')', '>', ']')
            depth = max(0, depth - 1)
        elseif c == sep && depth == 0
            push!(parts, String(strip(s[start:prevind(s, i)])))
            start = nextind(s, i)
        end
    end
    push!(parts, String(strip(s[start:end])))
    return parts
end

# The C return type and parameter types of a DWARF signature that is one pointer
# to a function (`function_ptr(R; P1, P2)*`), else `nothing`.
function _dwarf_callback_parts(sig::AbstractString)::Union{Tuple{String,Vector{String}},Nothing}
    m = match(r"^function_ptr\((.*)\)\*$", strip(sig))
    m === nothing && return nothing
    parts = _split_c_type_list(m.captures[1], ';')
    length(parts) <= 2 || return nothing
    return (parts[1], length(parts) == 2 ? _split_c_type_list(parts[2], ',') : String[])
end

"""
    _dwarf_callback_signature(sig, param_type) -> Union{String,Nothing}

The `@cfunction` arguments for a callback whose headers spell no typedef, built
from DWARF's signature `sig` (`function_ptr(R; P1, P2)*`), in
`parse_function_pointer_signature`'s output form: `"my_callback, R, (P1, P2,)"`.
`param_type(c_type)` spells a type the way the wrapper spells a parameter of that
type in its own `ccall` (`_callback_param_type`), or answers `nothing`, and then
there is no example: none is better than a wrong one.

Exactly one pointer level is stripped, so a pointer to a callback
(`function_ptr(…)**`, an out-parameter) and a reference to a function have no
example, and nor has a variadic callback (`…, ...`), which `@cfunction` cannot
make. The list is split at depth 0, since a parameter can be a template with
commas or another function pointer, and so can the return type
(`function_ptr(function_ptr(double; float)*; int)*`). Nothing is removed from a
DWARF type: it has no parameter name, which `parse_function_pointer_signature`
drops from header text as a last word, so `unsigned int` would be `unsigned`.
"""
function _dwarf_callback_signature(sig::AbstractString, param_type)::Union{String,Nothing}
    parts = _dwarf_callback_parts(sig)
    parts === nothing && return nothing
    (c_ret, params) = parts
    "..." in params && return nothing
    ret = c_ret == "void" ? "Cvoid" : param_type(c_ret)
    ret === nothing && return nothing
    jps = String[]
    for p in params
        jp = param_type(p)
        jp === nothing && return nothing
        push!(jps, jp)
    end
    return isempty(jps) ? "my_callback, $ret, ()" : "my_callback, $ret, ($(join(jps, ", ")),)"
end

"""
    _callback_param_type(ccall_param_type, dwarf_structs) -> Function

`c_type -> Union{String,Nothing}` for a type in a callback's DWARF signature,
spelled as the wrapper spells a parameter's `ccall` type. `cpp_to_julia_type`
names it, against the records and enums in `dwarf_structs`, the way it named
every parameter's metadata `julia_type` at build time. Then
`ccall_param_type(julia_type, c_type)` applies the generator's own parameter
steps (sanitizing, `Ptr{Cvoid}` for an undeclared pointee). A type that comes
out `Any` gets `nothing`.
"""
function _callback_param_type(ccall_param_type, dwarf_structs)
    structs = Set{String}()
    enums = Set{String}()
    for k in keys(dwarf_structs)
        s = String(k)
        startswith(s, "__enum__") ? push!(enums, s[length("__enum__")+1:end]) : push!(structs, s)
    end
    return function (c_type::AbstractString)
        t = ccall_param_type(cpp_to_julia_type(c_type, structs, enums), String(c_type))
        return t in ("Any", "unknown", "") ? nothing : t
    end
end

"""
    _CallbackTypes(param_type, names, misplaced)

What a generator tells `_callback_signature` about the module it is writing.

  * `param_type(c_type)`: `_callback_param_type`'s function.
  * `names()`: every type name the module binds, enums and imports included.
  * `misplaced(ret, params)`: the values the signature passes by value that a
    `@cfunction` pointer would look for in another place than C puts them, one
    phrase each ("takes `Big` by value"). `ret` and `params` are entries as a
    function's metadata has them (`c_type`, `julia_type`), so each generator
    answers with the verdict its own plain calls get: `@cfunction` lays a value
    out by the rules `ccall` does.
"""
struct _CallbackTypes
    param_type::Function
    names::Function
    misplaced::Function
end

_names_julia_type(n) = isdefined(Base, Symbol(n)) && getglobal(Base, Symbol(n)) isa Type

"""
    _callback_type_spelling(t, names) -> Union{String,Nothing}

A type of a callback's signature as its `@cfunction` example names it. A
reference is the address C++ passes (`Ref{T}` would hand the callback a copy, and
is no return type), a pointer to a type the module does not have is `Ptr{Cvoid}`,
and `nothing` is a type by value that neither the module nor Julia has.
"""
function _callback_type_spelling(t::AbstractString, names)::Union{String,Nothing}
    t = _resolve_forward_ptr(replace(String(t), r"^Ref\{" => "Ptr{"), names)
    for m in eachmatch(r"[A-Za-z_][A-Za-z0-9_!]*", t)
        n = m.match
        (n in names || _names_julia_type(n)) || return nothing
    end
    return t in ("Any", "Ptr{Any}") ? nothing : t
end

"""
    _callback_signature(entry, metadata, registry, types) -> (; args, text, why)

What a docstring says about a function pointer, for a function's parameter and a
record's member alike (`entry`, its metadata). `args` are the arguments of its
`@cfunction` example (`"my_callback, Cint, (Cint, Ptr{Cvoid},)"`), or `nothing`,
and then `text` is the C signature where one is known and `why` the reason there
is no example, for the user. A wrong example is worse than none: C calls the
callback with other arguments than it reads.

DWARF's signature is the compiler's own answer and is what is read, whichever
way the callback was declared. Metadata from before it listed parameters
(`function_pointer_parameters`) spells every one `function_ptr(R)*`, and has
only the header text of a typedef (`_callback_typedef_signature`).
"""
function _callback_signature(entry, metadata, registry::TypeRegistry, types::_CallbackTypes)
    none(text, why) = (; args = nothing, text, why = String(why))
    c_type = String(get(entry, "c_type", ""))
    sig = get(entry, "function_pointer_signature", startswith(c_type, "function_ptr(") ? c_type : nothing)
    names = types.names()

    if !(sig isa AbstractString && get(metadata, "function_pointer_parameters", false) === true)
        td = _callback_typedef_signature(entry, metadata)
        args = td === nothing ? nothing : parse_function_pointer_signature(td, registry)
        if args !== nothing
            # What `infer_julia_type` answers for a name it does not know, a system struct's too.
            args = replace(args, r"\bPtr\{(_UnsafeUnknown|Any)\}" => "Ptr{Cvoid}")
            known(n) = n in names || n == "my_callback" || _names_julia_type(n)
            all(m -> known(m.match), eachmatch(r"[A-Za-z_][A-Za-z0-9_!]*", args)) && !occursin(r"\bAny\b", args) &&
                return (; args, text = td, why = "")
        end
        text = something(td, sig, Some(nothing))
        return none(text, text === nothing ? "" :
                          "this package was built before the build recorded what a callback takes; rebuild it to get one")
    end

    # An array of callbacks: every element has the one signature.
    parts = _dwarf_callback_parts(replace(String(sig), r"(\[\d*\])+$" => ""))
    parts === nothing && return none(sig, "it is not a plain pointer to a function")
    (c_ret, c_params) = parts
    "..." in c_params && return none(sig, "it is variadic, and `@cfunction` makes no variadic function")

    spelled(c) = (t = types.param_type(c); t === nothing ? nothing : _callback_type_spelling(t, names))
    ret = c_ret == "void" ? "Cvoid" : spelled(c_ret)
    params = Union{String,Nothing}[spelled(c) for c in c_params]
    unnamed = unique(String[c for (c, t) in zip(vcat(c_ret, c_params), vcat(ret, params)) if t === nothing])
    isempty(unnamed) ||
        return none(sig, "this module has no type for `$(join(unnamed, "`, `"))` by value")
    row(name, c, t) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => t)
    bad = unique(types.misplaced(row("", c_ret, ret), Any[row("arg$i", c, t) for (i, (c, t)) in enumerate(zip(c_params, params))]))
    isempty(bad) ||
        return none(sig, "it $(join(bad, " and ")), which a `@cfunction` pointer may not place where C does; " *
                         "write the callback in C and pass the value by its address")
    return (; args = "my_callback, $ret, " * (isempty(params) ? "()" : "($(join(params, ", ")),)"), text = sig, why = "")
end

"""
    _callback_docs!(callback_docs, name, sig) -> String

What a docstring says of one callback `name` whose `_callback_signature` is `sig`:
the `@cfunction` example goes to `callback_docs`, or the reason there is none, and
the answer is the rest of its line in the list of arguments or fields. The
signature shown as text is escaped for the docstring it is written into, where `\\`
escapes and `\$` interpolates.
"""
function _callback_docs!(callback_docs::Vector{String}, name::AbstractString, sig)::String
    name = escape_string(name, '$')
    if sig.args !== nothing
        push!(callback_docs, """
            **Callback `$name`**: Create using `@cfunction`
            ```julia
            callback = @cfunction($(sig.args))
            ```""")
        return " - Callback function"
    end
    isempty(sig.why) ||
        push!(callback_docs, "`$name` has no `@cfunction` example: $(escape_string(sig.why, '$')).")
    return " - Callback function " *
           (sig.text === nothing ? "(signature unknown)" : "(signature: $(escape_string(sig.text, '$')))")
end

"The docstring section `callback_docs` make, from the blank line before it; empty without any."
_callback_section(callback_docs)::String =
    isempty(callback_docs) ? "" : "\n\n# Callback Signatures\n\n" * join(callback_docs, "\n\n")

"""
    _param_docs!(arg_docs, callback_docs, param, metadata, registry, callback_types)

A parameter's line in a wrapper docstring's `# Arguments`, and for a callback
its `@cfunction` example (`_callback_signature`). Both generators write their
docstrings through this.
"""
function _param_docs!(arg_docs::Vector{String}, callback_docs::Vector{String}, param, metadata,
                      registry::TypeRegistry, callback_types::_CallbackTypes)
    name = param["name"]
    c_type_name = get(param, "c_type", "")
    julia_type = _chosen_spelling(_pointee_safe_type(param["julia_type"]); every = true)     # what the signature takes, not the metadata's `Ref{Any}`

    # Check if this is a callback parameter (Ptr{Cvoid} from function pointer)
    line = "- `$(name)::$(julia_type)`"
    if julia_type == "Ptr{Cvoid}" && (startswith(c_type_name, "function_ptr") || contains(c_type_name, "(*"))
        line *= _callback_docs!(callback_docs, name, _callback_signature(param, metadata, registry, callback_types))
    end
    push!(arg_docs, line)
    return nothing
end

# A member that is a function pointer, or an array of them. Never the vtable
# pointer clang writes as one (`_vptr$X`).
_is_callback_member(m)::Bool = m isa AbstractDict && !startswith(String(get(m, "name", "")), "_vptr") &&
    occursin(r"^function_ptr\(.*\)\*(\[\d*\])*$", String(get(m, "c_type", "")))

"""
    _callback_member_docs_chunk(records, struct_text, metadata, registry, callback_types; kind) -> String

A docstring for each record that has a function pointer among its members: its
fields, and for each callback the `@cfunction` example a parameter of that type
has (`_callback_signature`). A record's field is a bare `Ptr{Cvoid}` and the
functions take the record, so nothing else in the wrapper says what such a
callback is called with.

`records` are `(julia_name, c_name, members)`, `members` pairs of the name Julia
reads a member under and its metadata; `struct_text` is the wrapper's struct
section, whose fields are listed as they were emitted, padding included, because
that is what the constructor takes. A record held as bytes has no such fields and
lists its callbacks alone. The docstring is written after the types, on the name
alone: a signature may name a type that comes later.
"""
function _callback_member_docs_chunk(records, struct_text::AbstractString, metadata, registry::TypeRegistry,
                                     callback_types::_CallbackTypes; kind::AbstractString)::String
    isempty(records) && return ""
    fields_of = _emitted_field_lists(struct_text)
    io = IOBuffer()
    for (jname, cname, members) in sort(records; by = first)
        fields = get(fields_of, jname, nothing)
        fields === nothing && continue
        lines, callback_docs = String[], String[]
        about = Dict{String,String}()
        for (name, m) in members
            _is_callback_member(m) || continue
            about[name] = _callback_docs!(callback_docs, name, _callback_signature(m, metadata, registry, callback_types))
        end
        isempty(about) && continue
        own = Set{String}(first.(members))
        if any(f -> haskey(about, first(f)), fields)
            for (f, t) in fields
                pad = !(f in own) && occursin(r"^_pad_(\d+|tail)_*$", f)
                push!(lines, "- `$f::$t`" * (pad ? " - padding" : get(about, f, "")))
            end
        else
            for (name, _) in members
                haskey(about, name) && push!(lines, "- `$(escape_string(name, '$'))`" * about[name])
            end
        end
        print(io, "\"\"\"\n    ", jname, "\n\n", kind, " `", escape_string(replace(cname, r"[`\r\n]" => " "), '$'),
              "`.\n\n# Fields\n", join(lines, "\n"), _callback_section(callback_docs), "\n\"\"\"\n", jname, "\n\n")
    end
    text = String(take!(io))
    return isempty(text) ? "" : """
    # =============================================================================
    # Records that hold callbacks: what each is called with
    # =============================================================================

    """ * text
end
