# RealsCpp.jl — Julia's real numbers where C++ takes a `double` or a `float`.
#
# C++ converts any arithmetic value to a floating-point parameter, so such a
# position takes any `Real`, converted to the C type in the body
# (`_integer_arg_conversion`, which is `Cdouble(x)`: Julia's own conversion, so a
# value too large for a `float` is `Inf32` and one between two is rounded).
#
# Where other functions have the Julia name and as many arguments, a call that
# reached one of them has to go on reaching it, and none may have two methods to
# choose from. `_real_levels` is the one answer to how much the position takes
# then, from what each function takes there of Julia's real numbers. The function
# loop, the method proxies and the constructors of a factory class each ask it
# and spell the position through `_real_param_spelling`.
#
# The overload prediction (`_integer_width_overloads`) goes on comparing the C
# types. It gives the answer the wrapper's text would: every function of a set
# with one C type at an argument has one level there, and two C types keep two
# spellings.

"""
How a `double` or `float` position is spelled at each level (`_real_levels`): `:any`,
any real number; `:noninteger`, any but an integer (a `Bool` is one) and a real type of
a package, which says nothing of whether it is one. A position with no level keeps its
C type. (Qualified: a library may have a type `Real`.)
"""
const _REAL_PARAMS = Dict(:any => "Base.Real",
                          :noninteger => "Union{Base.AbstractFloat, Base.Rational, Base.AbstractIrrational}")

_real_param_spelling(ctype::AbstractString, level) = level === nothing ? String(ctype) : _REAL_PARAMS[level]

"""
    _real_kind(spelled, ctype = spelled; is_enum = _ -> false, anything = :number) -> Symbol

What a position takes of Julia's real numbers, spelled `spelled` where C takes a
`ctype`: `:Float32` or `:Float64`, a `float` or `double` by value; `:integer`, integers
alone (an enum's type counts: a bitmask is an integer type, and an integer beside an
enum is as likely meant for it); `:none`; and `:number`, others too, or nothing says.
`anything` answers for a position spelled `Any`.
"""
function _real_kind(spelled::AbstractString, ctype::AbstractString = spelled; is_enum = _ -> false,
                    anything::Symbol = :number)::Symbol
    c = _concrete_ctype(ctype)
    c in ("Float32", "Float64") && return Symbol(c)
    spelled == "Any" && return anything
    is_enum(spelled) && return :integer
    kind = :none
    for t in _spelled_members(spelled)
        name = replace(t, r"^(?:Base|Core)\." => "")
        (Base.isidentifier(name) && isdefined(Base, Symbol(name))) || continue
        T = getfield(Base, Symbol(name))
        (T isa Type && typeintersect(T, Real) !== Union{}) || continue
        T <: Integer || return :number
        kind = :integer
    end
    return kind
end

"""
    _real_levels(kinds) -> Vector{Union{Nothing,Symbol}}

`kinds` lists every function of one Julia name and number of arguments, each by what it
takes at every argument (`_real_kind`). Per argument, the level (`_REAL_PARAMS`) of the
functions that take a `double` or a `float` there, or `nothing`: they keep the C type.

  * another takes the other floating type: C++ has no better one for an integer, and a
    `Float32` and a `Float64` each have their own;
  * another takes numbers as something else (`:number`: a `std::optional<double>`, an
    enum at a position that is `::Any`): what reaches it now would come here;
  * another takes integers (or a `bool`, or an enum): integers are not for this one. It
    then shares no value with that function's argument, so whatever the two take at the
    others, no call can have both (`f(int, const char*)` beside
    `f(double, const std::string&)`);
  * the others take no number there (a pointer, a class, text): any real number.
"""
function _real_levels(kinds)::Vector{Union{Nothing,Symbol}}
    n = isempty(kinds) ? 0 : length(first(kinds))
    level(j) = begin
        at = Set{Symbol}(k[j] for k in kinds)
        floats = count(in(at), (:Float32, :Float64))
        (floats != 1 || :number in at) ? nothing : :integer in at ? :noninteger : :any
    end
    return Union{Nothing,Symbol}[level(j) for j in 1:n]
end

"""
    _real_param_levels(functions, struct_types, kind_at, others) -> Dict{String,Dict{Int,Symbol}}

For each mangled symbol, the level of every position of `func["parameters"]` that is a
`double` or `float` by value and takes more than its C type. `kind_at(func, i)` is
`_real_kind` of parameter `i`. `others` are the wrapper's own methods beside the
functions (`_by_name_and_count`): the factory classes' method proxies.
"""
function _real_param_levels(functions, struct_types, kind_at, others = Dict{Tuple{String,Int},Vector{Vector{Symbol}}}())
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Symbol}}}}()
    for func in functions
        (jname, listed, injected) = _overload_receiver(func, struct_types)
        ps = get(func, "parameters", Any[])
        kinds = Symbol[(i == 1 && listed) ? :none : kind_at(func, i)
                       for i in eachindex(ps) if get(ps[i], "name", "") != "varargs..."]
        injected && pushfirst!(kinds, :none)
        push!(get!(() -> Tuple{String,Int,Vector{Symbol}}[], groups, (jname, length(kinds))),
              (String(get(func, "mangled", get(func, "name", ""))), injected ? 1 : 0, kinds))
    end
    out = Dict{String,Dict{Int,Symbol}}()
    for ((jname, n), members) in groups
        any(m -> any(in((:Float32, :Float64)), m[3]), members) || continue
        levels = _real_levels(vcat([m[3] for m in members], get(others, (jname, n), Vector{Symbol}[])))
        for (mangled, skip, kinds) in members, j in 1:n
            (levels[j] === nothing || !(kinds[j] in (:Float32, :Float64))) && continue
            get!(() -> Dict{Int,Symbol}(), out, mangled)[j - skip] = levels[j]
        end
    end
    return out
end

# Methods, each `(name, what every argument takes)`, by name and number of arguments.
function _by_name_and_count(methods, into = Dict{Tuple{String,Int},Vector{Vector{Symbol}}}())
    for (name, kinds) in methods
        push!(get!(() -> Vector{Symbol}[], into, (name, length(kinds))), kinds)
    end
    return into
end

"""
    _proxy_real_kinds(methods, name_of, is_enum) -> Vector{Tuple{String,Vector{Symbol}}}

A factory class's method proxies as `_real_levels` asks of them: each one's name
(`name_of(method)`) and what every argument takes, the object first. A proxy spells its
parameters by their C types, an enum included, and a pointer as `Any`.
"""
_proxy_real_kinds(methods, name_of, is_enum) =
    [(String(name_of(m)), vcat(:none, Symbol[_real_kind(String(get(p, "julia_type", "Any")); is_enum)
                                             for p in get(m, "parameters", Any[])
                                             if lowercase(String(get(p, "name", ""))) != "this"])) for m in methods]

"""
    _free_real_kinds(functions, struct_types, is_enum) -> Vector{Tuple{String,Vector{Symbol}}}

The same of the library's functions under their own names, which a proxy is a method
beside (a free `scale(Rect*, int)` beside the proxy of `Rect::scale(double)`), before the
overload prediction has run: an enum's position may be `::Any`, which takes numbers.
"""
_free_real_kinds(functions, struct_types, is_enum) = map(functions) do f
    (name, listed, injected) = _overload_receiver(f, struct_types)
    kinds = Symbol[(i == 1 && listed) ? :none :
                   (t = String(get(p, "julia_type", "Any")); _real_kind(is_enum(t) ? "Any" : t, t))
                   for (i, p) in enumerate(get(f, "parameters", Any[]))]
    (name, injected ? vcat(:none, kinds) : kinds)
end

# ── Integers the metadata spells by their width ──────────────────────────────
#
# `unsigned char`, `signed char` and `uint8_t` to `int64_t` are `UInt8` to `Int64` in
# the metadata, where `int` is `Cint` (`_INTEGER_CTYPES`, always `::Integer`).
const _FIXED_INTEGER_CTYPES = ("Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32", "Int64", "UInt64")

"""
    _fixed_integer_positions(functions, struct_types, what_at, others) -> Dict{String,Set{Int}}

For each mangled symbol, the positions of `func["parameters"]` that are an integer of
`_FIXED_INTEGER_CTYPES` by value and take any `Integer`, converted in the body with a
range check as an `int` is. `what_at(func, i)` is `(_real_kind, ccall type)` of parameter
`i`; `others` as `_real_param_levels` takes them.

One keeps its own type, as every one did until 2026-12-31, where another function of the
name and number of arguments takes an integer there as anything else: another width, a
`bool`, an enum, an optional. `f(5)` beside `f(unsigned char)` and `f(int)` is the
`int` one's and `f(0x05)` the other's: both relaxed they would be one signature, and both
told apart by width `f(5)` would reach neither. A pointer, text or a floating type there
takes no integer, and changes nothing.
"""
function _fixed_integer_positions(functions, struct_types, what_at, others = Dict{Tuple{String,Int},Vector{Vector{Symbol}}}())
    no_integer = in((:none, :Float32, :Float64))
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Tuple{Symbol,String}}}}}()
    for func in functions
        (jname, listed, injected) = _overload_receiver(func, struct_types)
        ps = get(func, "parameters", Any[])
        whats = Tuple{Symbol,String}[(i == 1 && listed) ? (:none, "") : what_at(func, i)
                                     for i in eachindex(ps) if get(ps[i], "name", "") != "varargs..."]
        injected && pushfirst!(whats, (:none, ""))
        push!(get!(() -> Tuple{String,Int,Vector{Tuple{Symbol,String}}}[], groups, (jname, length(whats))),
              (String(get(func, "mangled", get(func, "name", ""))), injected ? 1 : 0, whats))
    end
    out = Dict{String,Set{Int}}()
    for ((jname, n), members) in groups, j in 1:n
        taken = unique(String[m[3][j][2] for m in members if !no_integer(m[3][j][1])])
        (length(taken) == 1 && taken[1] in _FIXED_INTEGER_CTYPES) || continue
        all(k -> no_integer(k[j]), get(others, (jname, n), Vector{Symbol}[])) || continue
        for (mangled, skip, whats) in members
            no_integer(whats[j][1]) || push!(get!(() -> Set{Int}(), out, mangled), j - skip)
        end
    end
    return out
end
