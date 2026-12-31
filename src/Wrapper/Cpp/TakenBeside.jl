# TakenBeside.jl — what a reference position may newly take, asked of every
# overload beside it
#
# A position spelled `Ref{T}` is a method of its own among the overloads of a
# name. To let it take one more kind of argument (a held smart pointer for the
# object it points at; a stream that lasts, or a Julia `IO`, at the string
# stream's own class) its spelling gets more members, and that must move no call
# that worked and make none ambiguous. This file answers where it does neither,
# from how every function of the name is spelled without them
# (`_integer_width_overloads`' `spellings`): relaxed where the loop spells it
# relaxed, strict where an overload set disagrees. The prediction and the
# function loop then spell the position with the members through one function
# each (`_by_address_ctype`, `_stream_param_spelling`).

"""
One position that may take more: `id`, the C++ type it refers to (two functions
taking the same one at a position stay spelled alike), and `forms`, the Julia
types it would take beside the ones it has.
"""
const _Wanted = NamedTuple{(:id, :forms),Tuple{String,Vector{String}}}

# The members of a spelled type, a `Ptr{T}` and a `Base.RefValue{T}` as the
# `Ref{T}` that takes both. `Any` is a member like any other.
function _spelled_members(spelled::AbstractString)::Set{String}
    out = Set{String}()
    walk(t) = begin
        s = String(strip(t))
        if startswith(s, "Union{") && endswith(s, "}")
            foreach(walk, _split_toplevel_commas(s[ncodeunits("Union{")+1:prevind(s, lastindex(s))]))
        else
            push!(out, replace(_concrete_sig_type(s), r"\s+" => "", r"^(?:Base\.RefValue|Ptr)\{" => "Ref{"))
        end
    end
    walk(spelled)
    return out
end

"""
    _positions_taking_more(spellings, wants) -> Set{Tuple{String,Int}}

The positions of `wants` (`(symbol, place in func["parameters"]) => _Wanted`)
that may take their `forms` as well. `spellings[symbol]` is `(name, shift,
receiver, types)`: the Julia name, how many arguments the loop puts in front of
the metadata's parameters, whether the first argument is the object, and every
argument's type as it is spelled without the new forms.

Asked per argument of every function of the name with as many arguments. A
position takes nothing more where another function's argument there

  * is `::Any` or the object of a member function: it takes the new value
    today, or may;
  * takes one of the forms, or would (two classes whose smart pointers are held
    as the same bytes): the two would be ambiguous;
  * takes some of what the position takes already without being a narrower
    method there: widened, the position would stop being the more specific of
    the two, and a call that went to it would be ambiguous. (`T&&` beside
    `const T&`, a strictly spelled `T*`.)

Functions that take the same C++ type at the argument (`f(const T&, int)` beside
`f(const T&, double)`) decide together: all take the forms, or none.
"""
function _positions_taking_more(spellings::AbstractDict, wants::AbstractDict)::Set{Tuple{String,Int}}
    out = Set{Tuple{String,Int}}()
    isempty(wants) && return out
    # (name, number of arguments) => symbols
    groups = Dict{Tuple{String,Int},Vector{String}}()
    for (symbol, s) in spellings
        push!(get!(() -> String[], groups, (s.name, length(s.types))), symbol)
    end
    for ((_, n), symbols) in groups, j in 1:n
        want_at(m) = get(wants, (m, j - spellings[m].shift), nothing)
        types = Dict{String,Set{String}}(m => _spelled_members(spellings[m].types[j]) for m in symbols)
        forms = Dict{String,Set{String}}(m => (w = want_at(m); w === nothing ? Set{String}() : _spelled_members("Union{" * join(w.forms, ", ") * "}"))
                                         for m in symbols)
        refused = Set{String}()
        for m in symbols
            w = want_at(m)
            w === nothing && continue
            clear = all(symbols) do o
                o == m && return true
                v = want_at(o)
                v !== nothing && v.id == w.id && types[o] == types[m] && forms[o] == forms[m] && return true
                (j == 1 && spellings[o].receiver) && return false
                "Any" in types[o] && return false
                isdisjoint(union(types[o], forms[o]), forms[m]) || return false
                return isdisjoint(types[o], types[m]) || (issubset(types[o], types[m]) && length(types[o]) < length(types[m]))
            end
            clear || push!(refused, w.id)
        end
        for m in symbols
            w = want_at(m)
            (w === nothing || w.id in refused) || push!(out, (m, j - spellings[m].shift))
        end
    end
    return out
end

"""
    _smart_ref_forms(pointers, class, derived) -> Vector{String}

How a wrapper holds the smart pointers whose object goes where C++ takes a
reference to `class`: `pointers` lists `(held type, class pointed at, the bases
it begins with)`, and `derived` the classes with a `class` part at a static
offset. Each held type with its `Ref`, which passes as the object does.
"""
function _smart_ref_forms(pointers, class::AbstractString, derived)::Vector{String}
    out = String[]
    for (held, to, bases) in pointers
        (to == class || class in bases || to in derived) || continue
        append!(out, ["$(_OWNED){$held}", "Base.RefValue{$(_OWNED){$held}}"])
    end
    return unique!(out)
end

"""
    _smart_ref_wants(functions, spellings, pointers, ccall_param_type, derived) -> Dict{Tuple{String,Int},_Wanted}

The parameters that refer to a class (`T&`, `const T&`, never `T&&`:
`_class_ref_name`), are spelled as such a reference (not `::Any`, which takes a
smart pointer already), and have a smart pointer to give them an object
(`_smart_ref_forms`). `derived(T)` is what `_smart_ref_forms` takes.
"""
function _smart_ref_wants(functions, spellings::AbstractDict, pointers, ccall_param_type, derived)
    wants = Dict{Tuple{String,Int},_Wanted}()
    isempty(pointers) && return wants
    for f in functions
        m = String(get(f, "mangled", get(f, "name", "")))
        s = get(spellings, m, nothing)
        s === nothing && continue
        for (i, p) in enumerate(get(f, "parameters", Any[]))
            c = String(get(p, "c_type", ""))
            class = _class_ref_name(c, ccall_param_type(String(get(p, "julia_type", "Any")), c))
            class === nothing && continue
            t = s.types[i+s.shift]
            (t == "Ref{$class}" || startswith(t, "Union{Ref{$class},")) || continue
            forms = _smart_ref_forms(pointers, class, derived(class))
            isempty(forms) || (wants[(m, i)] = (id = class, forms = forms))
        end
    end
    return wants
end

# Whether no Julia value is of both types, as far as their spellings say: numbers
# of two types (a `double` position takes no integer beside one that does,
# `_real_levels`), or two of a number, text, characters by address, a vector, a
# reference and one of `structs`. A name nothing here knows may be anything.
function _spelled_apart(a::Set{String}, b::Set{String}, structs)::Bool
    kind(t) = begin
        t in ("AbstractString", "Cstring") && return t
        t in structs && return "struct " * t
        m = match(r"^(Ref|AbstractVector)\{", t)
        m === nothing || return String(m.captures[1])
        t == "Integer" && return "Integer"
        T = Base.isidentifier(t) && isdefined(Base, Symbol(t)) ? getfield(Base, Symbol(t)) : nothing
        return T isa DataType && T <: Union{Integer, AbstractFloat} && isconcretetype(T) ? T : nothing
    end
    whole(k) = k == "Integer" || (k isa DataType && k <: Integer)
    return all(Iterators.product(kind.(collect(a)), kind.(collect(b)))) do (x, y)
        (x === nothing || y === nothing || x == y) && return false
        return !(whole(x) && whole(y) && (x == "Integer" || y == "Integer"))
    end
end

"""
    _views_taking_strings(spellings, contested, views, may_take) -> Set{Tuple{String,Int}}

Of the positions where a view of characters takes no Julia string because another
overload takes text there (`contested`, `_text_overload_positions`), the ones that
take it after all: where no call could then reach two functions, and none that
reaches one today reaches another. `views` says which positions are a view's, `(symbol,
place in func["parameters"]) => (key, byref)`; `spellings` is what
`_integer_width_overloads` fills, as the wrapper is spelled while they take none; and
`may_take(symbol, place)` whether a position spelled `::Any` takes a string.

Functions that take the same view at the argument (`parse(std::string_view,
std::string_view)` beside `parse(std::string_view, std::string&&)`, toml++) decide
together: a string there tells them apart as the view itself does, by the other
arguments. Beside any other function that takes a string there (a `const char*`, a
`std::string`, another view), they take one only if another argument keeps every call
from both (`f(std::string_view, int)` beside `f(const char*, double)`), read with every
view of the set as if it took strings already. Else the string goes where it went.
"""
function _views_taking_strings(spellings::AbstractDict, contested::AbstractDict, views::AbstractDict, may_take)::Set{Tuple{String,Int}}
    out = Set{Tuple{String,Int}}()
    waiting(m, i) = i in get(contested, m, _NO_POSITIONS) && haskey(views, (m, i))
    groups = Dict{Tuple{String,Int},Vector{String}}()
    for (symbol, s) in spellings
        push!(get!(() -> String[], groups, (s.name, length(s.types))), symbol)
    end
    for ((_, n), symbols) in groups
        any(waiting(m, j - spellings[m].shift) for m in symbols, j in 1:n) || continue
        now = Dict(m => Set{String}[_spelled_members(t) for t in spellings[m].types] for m in symbols)
        structs = Set{String}(t for m in symbols for j in 1:n if haskey(views, (m, j - spellings[m].shift))
                              for t in now[m][j] if Base.isidentifier(t) && !(t in ("Any", "AbstractString")))
        # ...with a string at every view that waits for one.
        then = Dict(m => Set{String}[waiting(m, j - spellings[m].shift) && !("Any" in now[m][j]) ?
                                     union(now[m][j], ("AbstractString",)) : now[m][j] for j in 1:n] for m in symbols)
        apart(m, o, j) = any(k -> k != j && _spelled_apart(then[m][k], then[o][k], structs), 1:n)
        for j in 1:n
            at(m) = j - spellings[m].shift
            same(m, o) = waiting(o, at(o)) && views[(o, at(o))] == views[(m, at(m))] && now[o][j] == now[m][j]
            beside(m, o) = begin
                (o == m || same(m, o) || apart(m, o, j)) && return true
                # (The object of a member function is no string.)
                "Any" in now[o][j] && return (j == 1 && spellings[o].receiver) || !may_take(o, at(o))
                return !any(in(then[o][j]), ("AbstractString", "Cstring")) && isdisjoint(now[o][j], now[m][j])
            end
            for m in symbols
                waiting(m, at(m)) || continue
                # `::Any` stays `::Any`: no call goes elsewhere for it.
                ("Any" in now[m][j] || all(beside(x, o) for x in symbols if x == m || same(m, x) for o in symbols)) &&
                    push!(out, (m, at(m)))
            end
        end
    end
    return out
end
