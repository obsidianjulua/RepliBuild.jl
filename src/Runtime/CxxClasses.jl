# CxxClasses.jl — which C++ class a Julia object is, and whether it may go
# where C++ takes another
#
# A wrapper's pointer and reference positions are `::Any`, and an owning
# object converts to an untyped pointer, so any object of any class passed at
# any position: simdjson's `iterate(std::string&)` was given a `padded_string`,
# called `reserve()` on it and answered a wrong error code (2026-12-24). C++
# refuses that call when it is compiled. Here it is refused when it is made:
#
#   * a wrapper lists its classes (`class!`, one line each): the C++ name, the
#     bases and where they are in an object, and the bases it has no struct for;
#   * a position says what it takes: a struct of the wrapper, or, where the
#     wrapper has none (a `std::string`, a stream), the C++ name;
#   * `relation` answers from those two whether an object is one, derives from
#     one, is neither, or cannot be told.
#
# Only a certain "neither" is refused, and only of what carries its class with
# certainty: an owning object, and a `Ref` of another struct. A raw pointer is the
# caller's word whatever its element type. A class no wrapper listed (a wrapper
# written before this, a type of the user's own) and a class with a base
# nothing describes are "cannot be told", and pass as they did.
#
# `JITManager.pointer_arg` and `CxxObjects._position_address` ask; nothing
# else decides.

module CxxClasses

"""
    Class

What a wrapper says of one of its classes: the C++ `name`; `bases`, every base
class the module has a struct for, at any depth, as `(struct, where, helper)`
with `where` a byte offset, `:virtual` or `:ambiguous` and `helper` the upcast
function's name; `unnamed`, the bases it has no struct for, as `(C++ name,
where)`; and `known`, whether the class's definition was read at all.
"""
struct Class
    name::Symbol
    bases::Vector{Tuple{Type,Union{Int,Symbol},Symbol}}
    unnamed::Vector{Tuple{Symbol,Union{Int,Symbol}}}
    known::Bool
end

"The classes of one wrapper, by the name of their struct (a wrapper's `_RB_CLASSES`)."
const Classes = Dict{Symbol,Class}

"""
    class!(classes, T, name; bases = (), unnamed = (), known = true)

One class of a wrapper: its struct `T` is the C++ class `name` ([`Class`](@ref)).
"""
function class!(classes::Classes, @nospecialize(T::Type), name::String;
                bases = (), unnamed = (), known::Bool = true)
    classes[nameof(T)] = Class(Symbol(name),
        Tuple{Type,Union{Int,Symbol},Symbol}[(b[1], b[2], length(b) > 2 ? Symbol(b[3]) : Symbol("")) for b in bases],
        Tuple{Symbol,Union{Int,Symbol}}[(Symbol(b[1]), b[2]) for b in unnamed], known)
    return nothing
end

"What the wrapper defining the struct `X` says of it, or `nothing`."
function class_of(@nospecialize(X::Type))::Union{Nothing,Class}
    X isa DataType || return nothing
    M = parentmodule(X)
    isdefined(M, :_RB_CLASSES) || return nothing
    t = getglobal(M, :_RB_CLASSES)
    return t isa Classes ? get(t, nameof(X), nothing) : nothing
end

"""
    object_names(X) -> Tuple of Symbols

The C++ types an object of RepliBuild's own type `X` is (a lasting string, a
stream, an STL wrapper), and `()` for every other type. A name without
template arguments stands for all of them.
"""
object_names(::Type) = ()

# ── Names ────────────────────────────────────────────────────────────────────

const _TYPEDEFS = Dict("string" => "basic_string<char>", "wstring" => "basic_string<wchar_t>",
                       "string_view" => "basic_string_view<char>", "ostream" => "basic_ostream<char>",
                       "istream" => "basic_istream<char>", "iostream" => "basic_iostream<char>",
                       "ostringstream" => "basic_ostringstream<char>", "istringstream" => "basic_istringstream<char>",
                       "stringstream" => "basic_stringstream<char>", "ofstream" => "basic_ofstream<char>",
                       "ifstream" => "basic_ifstream<char>", "fstream" => "basic_fstream<char>")

# Types of the standard library no class of a library is by deriving from a
# base nobody described, and that are no base of one another.
const _VALUE_TEMPLATES = Set(["basic_string", "basic_string_view", "vector", "deque", "list", "forward_list", "map",
                              "multimap", "unordered_map", "unordered_multimap", "set", "multiset", "unordered_set",
                              "unordered_multiset", "shared_ptr", "weak_ptr", "unique_ptr", "function", "optional",
                              "variant", "array", "initializer_list", "queue", "stack", "priority_queue", "bitset"])

# The standard streams a held stream begins with: its own address is theirs.
const _BEGINS_WITH = Dict("basic_ostringstream" => ("basic_ostream",), "basic_ofstream" => ("basic_ostream",),
                          "basic_istringstream" => ("basic_istream",), "basic_ifstream" => ("basic_istream",),
                          "basic_iostream" => ("basic_istream",),
                          "basic_stringstream" => ("basic_iostream", "basic_istream"),
                          "basic_fstream" => ("basic_iostream", "basic_istream"))

# `ns::vector<int, std::allocator<int> >` as `("vector", ["int", "std::allocator<int>"])`:
# the last component of the name, and the arguments at the top level.
function _split_name(s::AbstractString)
    s = strip(s)
    i = findfirst('<', s)
    head = i === nothing ? s : s[1:prevind(s, i)]
    args = String[]
    tail = ""
    if i !== nothing
        depth = 0
        start = nextind(s, i)
        stop = lastindex(s)
        k = i
        while k <= lastindex(s)
            c = s[k]
            if c in ('<', '(', '[')
                depth += 1
            elseif c in ('>', ')', ']')
                depth -= 1
                if depth == 0
                    push!(args, String(strip(s[start:prevind(s, k)])))
                    stop = k
                    break
                end
            elseif c == ',' && depth == 1
                push!(args, String(strip(s[start:prevind(s, k)])))
                start = nextind(s, k)
            end
            k = nextind(s, k)
        end
        tail = strip(s[nextind(s, stop):end])
        # A class nested in a specialization is named by what follows.
        startswith(tail, "::") && return _split_name(tail[3:end])
        args == [""] && empty!(args)
    end
    j = findlast("::", head)
    head = j === nothing ? head : head[nextind(head, last(j)):end]
    return (String(strip(head)), args, String(tail))
end

# A type argument with nothing in it that two spellings of one type differ
# by: `const`, the suffix of an integer, spaces.
_plain(s::AbstractString) =
    String(strip(replace(s, r"\b(?:const|volatile|class|struct|enum)\b" => " ", r"\b(\d+)[uUlL]+\b" => s"\1", r"\s+" => " ")))

function _same(a::AbstractString, b::AbstractString)::Bool
    (a, b) = (_plain(a), _plain(b))
    a == b && return true
    (ha, aa, ta) = _split_name(get(_TYPEDEFS, last(split(a, "::")), a))
    (hb, ab, tb) = _split_name(get(_TYPEDEFS, last(split(b, "::")), b))
    # Without arguments the last component of the scope can differ in spaces
    # alone (`int *`, `int*`).
    replace(ha, " " => "") == replace(hb, " " => "") && replace(ta, " " => "") == replace(tb, " " => "") || return false
    # Defaults one spelling leaves out are not a difference.
    return all(_same(x, y) for (x, y) in zip(aa, ab))
end

# Asked with the same few pairs for as long as a process runs: answers are kept
# in a table that is replaced, never changed, so reading it takes no lock.
mutable struct _Answers
    @atomic table::Dict{Tuple{Symbol,Symbol},Bool}
end
const _SAME = _Answers(Dict{Tuple{Symbol,Symbol},Bool}())
const _LOCK = ReentrantLock()

"""
    same_name(a, b) -> Bool

Whether two spellings name one C++ type, as far as spellings say: scopes,
`const`, spaces and left-out default arguments are no difference, so `true` is
"may be the same" and `false` is certain.
"""
function same_name(a::Symbol, b::Symbol)::Bool
    a === b && return true
    hit = get((@atomic _SAME.table), (a, b), nothing)
    hit === nothing || return hit
    v = _same(String(a), String(b))
    lock(_LOCK) do
        t = copy(@atomic _SAME.table)
        t[(a, b)] = v
        @atomic _SAME.table = t
    end
    return v
end

_head(n::Symbol) = (s = String(n); first(_split_name(get(_TYPEDEFS, last(split(s, "::")), s))))

"Whether `n` names a string, a container, a smart pointer or another value type of the standard library."
is_value_template(n::Symbol) = _head(n) in _VALUE_TEMPLATES

"Whether a held object of the C++ type `object` is, at its own address, one of the standard library's `position`."
begins_with(object::Symbol, position::Symbol) =
    same_name(object, position) || _head(position) in get(_BEGINS_WITH, _head(object), ())

# ── The relation ─────────────────────────────────────────────────────────────

"""
What a position takes: a `Type`, the wrapper's struct for the class it points
at, or a `Symbol`, the C++ name of one it has no struct for (`Symbol("")` for a
type with no name to give).
"""
const Position = Union{Type,Symbol}

"The C++ name of what a position takes, or `Symbol(\"\")`."
function position_name(@nospecialize(t::Position))::Symbol
    t isa Symbol && return t
    c = class_of(t)
    return c === nothing ? Symbol("") : c.name
end

"""
    relation(position, X) -> (how, where, helper)

What an object of the class `X` (a wrapper's struct) is at a position:
`:is` (`where` 0), `:derives` with `where` its part is (an offset, `:virtual`
or `:ambiguous`), `:unrelated`, or `:unknown` where nothing said enough.
"""
@noinline function relation(@nospecialize(t::Position), @nospecialize(X::Type))::Tuple{Symbol,Union{Int,Symbol},Symbol}
    none = Symbol("")
    t === X && return (:is, 0, none)
    c = class_of(X)
    c === nothing && return (:unknown, 0, none)
    name = position_name(t)
    # A type with no name to give: nothing to compare.
    t === none && return (:unknown, 0, none)
    if t isa Type
        for (b, at, helper) in c.bases
            b === t && return (:derives, at, helper)
        end
        # A struct no wrapper listed is another class only when it is data (a
        # number, a pointer): `int*` and `T**` point at no object of a class.
        name === none && return (_is_data(t) ? :unrelated : :unknown, 0, none)
    end
    # Two wrappers' structs of one C++ class, or a class known here by name.
    if name !== none
        same_name(name, c.name) && return (:is, 0, none)
        for (b, at, helper) in c.bases
            bc = class_of(b)
            bc !== nothing && same_name(name, bc.name) && return (:derives, at, helper)
        end
        for (b, at) in c.unnamed
            begins_with(b, name) && return (:derives, at, none)
        end
    end
    # A value type of the standard library is itself and nothing else. Any
    # other class only declared here can have any base.
    is_value_template(c.name) && return (:unrelated, 0, none)
    c.known || return (:unknown, 0, none)
    # So can a base nothing describes, but a class of the standard library's
    # (`std::exception`) has no string and no container for a base.
    open = is_value_template(name) ? any(b -> !startswith(String(first(b)), "std::"), c.unnamed) : !isempty(c.unnamed)
    return (open ? :unknown : :unrelated, 0, none)
end

_is_data(@nospecialize(t::Type)) = isprimitivetype(t)

"""
    unrelated_value(position, X) -> Bool

Whether a struct value `X` in a `Ref` is certainly no object of what `position`
takes. A struct given where C++ reads numbers is the numbers in it.
"""
@noinline unrelated_value(@nospecialize(t::Position), @nospecialize(X::Type))::Bool =
    !(t isa Type && _is_data(t)) && first(relation(t, X)) === :unrelated

"""
    no_number(position) -> Bool

Whether what a position takes is certainly more than a number or an address (a
`Ref{Int64}`, a `Ref` of a pointer): a class whose definition the wrapper read,
or a value type of the standard library. An empty class is one byte nobody
reads (an allocator, a comparison), and anything stands for one.
"""
@noinline function no_number(@nospecialize(t::Position))::Bool
    t isa Symbol && return is_value_template(t)
    c = class_of(t)
    c === nothing && return false
    return is_value_template(c.name) || (c.known && isconcretetype(t) && sizeof(t) > 1)
end

"""
    named_relation(position, name) -> (:is | :unrelated | :unknown)

The same for a held object known by its C++ type's `name` alone.
"""
@noinline function named_relation(@nospecialize(t::Position), name::Symbol)::Symbol
    t isa Type && _is_data(t) && return :unrelated
    want = position_name(t)
    want === Symbol("") && return :unknown
    begins_with(name, want) && return :is
    return is_value_template(name) ? :unrelated : :unknown
end

# ── Refusals ─────────────────────────────────────────────────────────────────

_shown(@nospecialize(X)) = X isa DataType ? String(nameof(X)) : string(X)

function _position_shown(@nospecialize(t::Position))
    n = position_name(t)
    n === Symbol("") || return "C++ takes a `$n`"
    return t isa Type ? "C++ takes a pointer to `$(_shown(t))`" : "C++ takes an object of another type"
end

"The refusal of an object (`what`, a description of it) at a position."
@noinline refuse(@nospecialize(t::Position), what::AbstractString) = throw(ArgumentError(
    "$what was passed where $(_position_shown(t)) (a pointer or a reference to one, or the object of a method). " *
    "It is not one and its class does not derive from one, so its own bytes would be read as one. " *
    "Where C++ would convert it, make the converted object and pass that. An object held inside " *
    "another is reached by `RepliBuild.memberptr(x, :name)`; a raw pointer passes as your word."))

"`refuse`'s description of an object `x` of the class `X`."
describe(@nospecialize(x), @nospecialize(X::Type)) = (c = class_of(X);
    "a `$(_shown(typeof(x)))`" * (c === nothing ? "" : " (a C++ `$(c.name)`)"))

@noinline refuse_place(@nospecialize(t::Position), @nospecialize(X::Type), how::Symbol, helper::Symbol) = throw(ArgumentError(
    "a `$(_shown(X))` was passed where $(_position_shown(t)), " *
    (how === :virtual ? "a virtual base of its class: its place in the object is read from the object, not a constant. " :
                        "a base its class has more than once, and C++ does not choose between them. ") *
    (helper === Symbol("") ? "Convert the pointer with the class's own upcast." :
                             "Pass `$helper(x)`, which finds that part.")))

end # module CxxClasses
