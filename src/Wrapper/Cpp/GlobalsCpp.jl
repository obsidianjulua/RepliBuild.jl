# GlobalsCpp.jl — which Julia name a C++ global's accessor takes.

"""
    _template_instance_label(scope, bare, symbol) -> Union{Nothing,String}

The C++ name of the instance of a variable template a global is
(`ty::slot<ty::A>`), or `nothing` for any other global. The debug information
names every instance by the template's bare name; the template arguments are
in the symbol alone (`Compiler._variable_template_args`).
"""
function _template_instance_label(scope::AbstractString, bare::AbstractString, symbol::AbstractString)
    args = _variable_template_args(symbol, bare)
    args === nothing && return nothing
    return (isempty(scope) ? "" : scope * "::") * bare * args
end

"""
    _global_accessor_name(scope, bare, symbol) -> String

The name a C++ global's accessor is derived to, before the name screen: its
qualified name, scope first (`cfg_depth`). An instance of a variable template
has its template arguments after it, spelled as a class template's instance of
those arguments is (`ty_slot_ty_A`, `ty_slot_std_pair_int_int`,
`ty_numbered_minus_3`).
"""
function _global_accessor_name(scope::AbstractString, bare::AbstractString, symbol::AbstractString)::String
    scope = something(_renamed_type(scope), scope)        # a static member of a renamed class
    base = make_cpp_identifier(isempty(scope) ? String(bare) : replace(scope * "::" * bare, "::" => "_"))
    args = _variable_template_args(symbol, bare)
    args === nothing && return base
    # The demangler writes `A*` where the debug information, which names a
    # type, writes `A *`.
    args = replace(args, r"(?<=[\w>])(?=[*&])" => " ")
    return base * chopprefix(_curated_cpp_type_name("x" * args), "x")
end

"""
    _unbound_template_instances(globals, holds) -> Dict{String,Vector{String}}

The instances of variable templates that get no accessor: key => the symbols
they share a Julia name with. Two C++ variables whose accessors come out as
one name would leave one method, reading whichever was written last, so
neither is bound (no silent pick between two C++ things). Against a global that
is no instance, which keeps the name it always had, only the instance is left
out. `holds(entry)` is whether the global gets a value accessor beside its
pointer accessor. A mangled symbol no demangler reads counts as an instance:
its template arguments, if it has any, are unknown.
"""
function _unbound_template_instances(globals::AbstractDict, holds)::Dict{String,Vector{String}}
    # One process for every name the in-process demangler refuses, not one each.
    _demangle_many(sort!(String[_global_symbol(k, g) for (k, g) in globals]))
    claims = Dict{String,Vector{String}}()
    instances = String[]
    for key in sort!(collect(String, keys(globals)))
        g = globals[key]
        symbol = _global_symbol(key, g)
        scope = String(something(get(g, "scope", ""), ""))
        bare = String(get(g, "name", key))
        (_variable_template_args(symbol, bare) !== nothing ||
         (startswith(symbol, "_Z") && _demangle(symbol) === nothing)) && push!(instances, key)
        name = _global_accessor_name(scope, bare, symbol)
        for n in (holds(g) ? (name, name * "_ptr") : (name * "_ptr",))
            push!(get!(() -> String[], claims, n), key)
        end
    end
    out = Dict{String,Vector{String}}()
    for keys_ in values(claims)
        length(keys_) > 1 || continue
        for k in keys_
            k in instances && append!(get!(() -> String[], out, k), filter(!=(k), keys_))
        end
    end
    foreach(v -> unique!(sort!(v)), values(out))
    return out
end

"The wrap's lines for the instances `_unbound_template_instances` leaves out."
function _report_unbound_template_instances(globals::AbstractDict, unbound::AbstractDict)
    isempty(unbound) && return nothing
    function label(k)
        g = globals[k]
        scope = String(something(get(g, "scope", ""), ""))
        bare = String(get(g, "name", k))
        s = _global_symbol(k, g)
        return something(_template_instance_label(scope, bare, s), isempty(scope) ? bare : scope * "::" * bare) * " ($s)"
    end
    println("  wrap: $(length(unbound)) instance(s) of C++ variable templates get no accessor, because another ",
            "global comes out as the same Julia name ([wrap] exclude_symbols on one symbol gives the name to the other):")
    for k in sort!(collect(keys(unbound)))
        println("    ", label(k), " shares it with ", join(label.(unbound[k]), ", "))
    end
    return nothing
end
