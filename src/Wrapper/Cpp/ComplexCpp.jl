# ComplexCpp.jl — Julia's complex numbers where C++ takes a `std::complex`.
#
# The C++ standard makes a `std::complex<double>` two `double`s, the real part first
# ([complex.numbers]), which is what a `ComplexF64` is. So which C++ type is one is the
# whole question, and `_complex_julia_type` is its one answer: every place that
# has an element or a record to ask about asks it (a list's, an array's, a view's and a
# container's element, whose name and size the build's compiler stated; a record of the
# debug information, by the scope and the size of its definition).
#
# A wrapper keeps its struct for the type, which is what a function returns and a member
# reads as. `_complex_convert_chunk` makes the two values of each other, which is
# how a Julia number becomes an element (`CxxArrays._element`); a parameter that is one
# goes through what a fixed array's does (`_fixed_param_spelling`, `CxxArrays.fixed_arg`).

"""
    _complex_julia_type(type, size) -> Union{Nothing,String}

Julia's type for the C++ type of the full name `type` and of `size` bytes, where that is
the standard library's `std::complex<double>` or `std::complex<float>` (in an inline
namespace of the runtime's or not); `nothing` for anything else: a library's own
`lib::complex<double>`, one of `long double`, which no Julia type is, and a name whose
size is not two of its reals.
"""
function _complex_julia_type(type, size::Integer)::Union{Nothing,String}
    m = type isa AbstractString ? match(r"^std::(?:\w+::)*complex<(double|float)>$", type) : nothing
    m === nothing && return nothing
    (jt, bytes) = m.captures[1] == "double" ? ("Base.ComplexF64", 16) : ("Base.ComplexF32", 8)
    return size == bytes ? jt : nothing
end

# The same of the record filed under `key`: its definition's scope says whose it is.
function _complex_struct_type(key::AbstractString, def)::Union{Nothing,String}
    (def isa AbstractDict && get(def, "conflict", false) != true) || return nothing
    scope = get(def, "scope", nothing)
    name = startswith(key, "std::") ? String(key) : scope isa AbstractString ? "$scope::$key" : return nothing
    return _complex_julia_type(name, something(JLCSIRGenerator.FunctionGen._parse_num(get(def, "byte_size", nothing)), 0))
end

"""
    _complex_param_plan(c_type, structs, value_struct) -> nothing | NamedTuple

A parameter of C type `c_type` that is a `std::complex` by value or by one reference, which
takes a Julia complex number: its record's `key`, `byref`, and `jtype`, the number's
type. Only where the wrapper has its plain struct for the type (`value_struct`), which
the position takes as it did.
"""
function _complex_param_plan(c_type::AbstractString, structs, value_struct)
    occursin("complex<", c_type) || return nothing
    FG = JLCSIRGenerator.FunctionGen
    t = FG._strip_top_cv(String(c_type))
    byref = endswith(t, "&")
    t = FG._strip_top_cv(endswith(t, "&&") ? chop(t; tail = 2) : byref ? chop(t) : t)
    (isempty(t) || occursin(r"[*&(\[]", FG._outside_template_args(t))) && return nothing
    for cand in FG._scope_suffixes(t)
        haskey(structs, cand) || continue
        jt = _complex_struct_type(cand, structs[cand])
        (jt !== nothing && value_struct(String(_sanitize_cpp_type_name(cand)))) || return nothing
        return (complex = true, key = String(cand), jtype = jt, byref = byref)
    end
    return nothing
end

"""
The Julia type a `std::complex` parameter takes (`_fixed_param_spelling` for its plan):
what it took, or a complex number; by reference a `Ref` of exactly its type too, which
the function may write. The two reference forms are spelled alike, so that two
overloads that differ only there stay one Julia signature. `strict`: beside an overload
that takes another `std::complex`, the number is of exactly the type.
"""
function _complex_param_spelling(spelled::AbstractString, plan, strict::Bool)
    spelled == "Any" && return "Any"
    return "Union{$(strict ? plan.jtype : "Base.Complex"), $(plan.byref ? "Base.RefValue{$(plan.jtype)}, " : "")$(spelled)}"
end

"The element type an `AbstractVector{T}` names."
_vector_element(t::AbstractString) = String(chop(t; head = ncodeunits("AbstractVector{"), tail = 1))

# The functions of one Julia name and as many arguments, a receiver counted: per set, `(symbol,
# 1 where a receiver is put in front, its parameters)`.
function _overload_sets(functions, struct_types)
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Any}}}}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        (jname, _, injected) = _overload_receiver(func, struct_types)
        ps = Any[p for p in get(func, "parameters", Any[])]
        injected && pushfirst!(ps, something(_injected_receiver(func, struct_types), Dict{String,Any}()))
        push!(get!(() -> Tuple{String,Int,Vector{Any}}[], groups, (jname, length(ps))),
              (String(get(func, "mangled", get(func, "name", ""))), injected ? 1 : 0, ps))
    end
    return [(k[2], groups[k]) for k in sort!(collect(keys(groups))) if length(unique(first.(groups[k]))) >= 2]
end

"""
    _number_overload_positions(functions, struct_types, plan_at, vector_at) -> Dict{String,Set{Int}}

For each mangled symbol, the positions that are an array of `std::complex` (`plan_at(p)`, an
array's plan with `numbers`) where another overload already takes a vector of Julia's
complex numbers as something else: a `void*`, whose memory it is, a `double _Complex*`,
or a `std::list` of them. (The same for an array of views of characters, whose `numbers`
are strings, beside a `std::vector<std::string>`.) Where another array takes the same
values, neither does. `vector_at(p, symbol, position)` answers which vectors a position
takes, as `_pointer_vector_types` does. Such a vector goes on going there.
"""
function _number_overload_positions(functions, struct_types, plan_at, vector_at)
    out = Dict{String,Set{Int}}()
    for (n, members) in _overload_sets(functions, struct_types), j in 1:n, (mangled, skip, ps) in members
        plan = plan_at(ps[j])
        plan === nothing && continue
        number = _concrete_sig_type(plan.numbers)
        bare(t) = replace(t, "<:" => "")
        any(members) do m
            m[1] == mangled && return false
            q = plan_at(m[3][j])
            q === nothing || return q.key != plan.key && q.numbers == plan.numbers
            v = vector_at(m[3][j], m[1], j - m[2])
            v === :any || (v !== nothing && any(t -> bare(number) == bare("AbstractVector{$t}"), v))
        end &&
            push!(get!(() -> Set{Int}(), out, mangled), j - skip)
    end
    return out
end

"""
    _complex_overload_positions(functions, struct_types, plan_at, scalar_at) -> Dict{String,Dict{Int,Symbol}}

For each mangled symbol, how a position of `func["parameters"]` that is a `std::complex`
(`plan_at(p)`) takes a Julia complex number, where another C++ function of the same
Julia name and as many arguments (a receiver counted) decides it: `:exact`, one of
exactly its type; `:none`, not at all. A position with no entry takes any.

No call that reached a function before may be taken from it, and none may have two
methods to choose from. So it takes any beside the same type taken the same way (the
position tells nothing apart, as before) and beside a real number, a boolean or an
integer (`scalar_at(p)`), none of which is a complex number to Julia; exactly its own
beside a `std::complex` of another width; and none beside anything else, a position
that is `::Any` among them.
"""
function _complex_overload_positions(functions, struct_types, plan_at, scalar_at)
    out = Dict{String,Dict{Int,Symbol}}()
    for (n, members) in _overload_sets(functions, struct_types)
        for j in 1:n
            plans = Any[plan_at(m[3][j]) for m in members]
            for (a, (mangled, skip, _)) in enumerate(members)
                plan = plans[a]
                plan === nothing && continue
                how = :any
                for (b, (other, _, ps)) in enumerate(members)
                    (other == mangled || how === :none) && continue
                    q = plans[b]
                    if q === nothing
                        scalar_at(ps[j]) || (how = :none)
                    elseif q.key == plan.key
                        q.byref == plan.byref || (how = :none)
                    else
                        how = :exact
                    end
                end
                how === :any || (get!(() -> Dict{Int,Symbol}(), out, mangled)[j - skip] = how)
            end
        end
    end
    return out
end

const _REAL_CTYPES = ("Cfloat", "Cdouble", "Float32", "Float64", "Bool")

"""
    _complex_convert_chunk(text, structs, value_struct) -> String

Three lines per struct this module emits for a `std::complex` (`_complex_struct_type`):
that a Julia number converts to it and it to its Julia type, and which type that is
(`CxxArrays.twin`), whose memory is then passed where it is. Empty where there is none,
which leaves every other wrapper's text as it was.
"""
function _complex_convert_chunk(text::AbstractString, structs, value_struct)
    lines = String[]
    for key in sort!(collect(String, keys(structs)))
        jt = occursin("complex<", key) ? _complex_struct_type(key, structs[key]) : nothing
        jt === nothing && continue
        jn = String(_sanitize_cpp_type_name(key))
        (value_struct(jn) && occursin(Regex("\\nstruct $(jn)\\n"), "\n" * text)) || continue
        append!(lines, ["Base.convert(::Core.Type{$jn}, x::Base.Number) = Base.reinterpret($jn, Base.convert($jt, x))",
                        "Base.convert(::Core.Type{T}, x::$jn) where {T<:Base.Complex} = Base.convert(T, Base.reinterpret($jt, x))",
                        "RepliBuild.CxxArrays.twin(::Core.Type{$jn}) = $jt"])
    end
    isempty(lines) && return ""
    return "\n# A `std::complex` is two reals, the real part first, as Julia's `Complex` is: a Julia number\n" *
           "# goes where the struct is taken, and the struct converts to the Julia number.\n" * join(unique(lines), "\n") * "\n"
end
