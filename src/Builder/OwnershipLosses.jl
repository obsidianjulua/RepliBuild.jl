# OwnershipLosses.jl — a row of the ownership unit whose copy or move does not compile.
#
# Included by OwnershipUnit.jl; it is `module OwnershipUnit`. A row compiles several
# functions for its type, and one that C++ cannot compile took the others with it.
# `std::is_copy_constructible` says yes for a `std::vector<std::unique_ptr<T>>`, and for
# every class that holds one, since the vector's copy constructor asks nothing of its
# element until it is compiled. The compiler's error in the copy is then the answer the
# trait did not give: the type cannot be copied. The row loses that function, and is
# compiled again with the rest (`lose_parts!`).
#
# Nothing here knows a type by name, and nothing reads a message's words: which function
# an error is in is the line of the unit the diagnostics lead through (`blamed_parts`).

"The functions a row can lose and still be one: what ends the object is not among them, since a held object has to be ended."
const LOSABLE = ("copy", "move")

"What a row lost, in `LOSABLE`'s order."
row_lost(r) = String[p for p in LOSABLE if p in get(r, "lost", String[])]

"""
The C++ a unit with a row that lost a function adds after the other rows, and only such
a unit. The rows written after it are compiled by the same macros, whose common part
(`RB_OWN_ROW`) is from here on this one: the same three functions and the same facts, the
lost one answering 2 (it cannot be done) and its fact 0, with nothing about it asked of
the compiler. `own_lost<n>` says what row `n` lost.
"""
const LOST_PREAMBLE = raw"""
// ── Types whose copy or move C++ cannot compile (see OwnershipLosses.jl) ────
// The type's trait said it could be done, and compiling it was an error.
namespace replibuild_force {

template <unsigned long long N> struct own_lost;
template <class V, bool Lost> struct own_copies : std::is_copy_constructible<V> {};
template <class V> struct own_copies<V, true> : std::false_type {};
template <class V, bool Lost> struct own_moves : std::is_move_constructible<V> {};
template <class V> struct own_moves<V, true> : std::false_type {};

template <unsigned long long N, class T> struct own_less {
    typedef typename std::remove_cv<T>::type V;
    enum : bool { copies = own_copies<V, own_lost<N>::copy>::value, moves = own_moves<V, own_lost<N>::move>::value };
    static void end(void* p) { static_cast<V*>(p)->~V(); }
    static int copy_(std::true_type, void* d, const void* s) { ::new (d) V(*static_cast<const V*>(s)); return 0; }
    static int copy_(std::false_type, void*, const void*) { return 2; }
    static int copy(void* d, const void* s) { RB_OWN_TRY { return copy_(std::integral_constant<bool, copies>(), d, s); } RB_OWN_CATCH }
    static int move_(std::true_type, void* d, void* s) { ::new (d) V(static_cast<V&&>(*static_cast<V*>(s))); return 0; }
    static int move_(std::false_type, void*, void*) { return 2; }
    static int move(void* d, void* s) { RB_OWN_TRY { return move_(std::integral_constant<bool, moves>(), d, s); } RB_OWN_CATCH }
    enum : unsigned long long {
        flags = (std::is_trivially_destructible<V>::value ? 0ull : 1ull) | (copies ? 2ull : 0ull) | (moves ? 4ull : 0ull) |
                (std::is_trivially_copyable<V>::value ? 8ull : 0ull) | (std::is_reference<T>::value ? 16ull : 0ull)
    };
};

}  // namespace replibuild_force

#undef RB_OWN_ROW
#define RB_OWN_ROW(n, ...) \
    template void replibuild_force::own_facts<n, sizeof(replibuild_force::own_less<n, __VA_ARGS__>::V), \
                                              alignof(replibuild_force::own_less<n, __VA_ARGS__>::V), \
                                              replibuild_force::own_less<n, __VA_ARGS__>::flags>(); \
    extern "C" { \
    RB_OWN_EXPORT void replibuild_own_end_##n(void* p) { replibuild_force::own_less<n, __VA_ARGS__>::end(p); } \
    RB_OWN_EXPORT int replibuild_own_copy_##n(void* d, const void* s) { return replibuild_force::own_less<n, __VA_ARGS__>::copy(d, s); } \
    RB_OWN_EXPORT int replibuild_own_move_##n(void* d, void* s) { return replibuild_force::own_less<n, __VA_ARGS__>::move(d, s); } }
"""

"The line that says what row `r` lost, for `own_less`."
_lost_line(r) = (l = row_lost(r); "template <> struct replibuild_force::own_lost<$(Int(r["id"]))> { enum : bool { copy = $("copy" in l), move = $("move" in l) }; };")

# The lines of `PREAMBLE` and `LOST_PREAMBLE` that copy or move an object, or ask whether
# one can be.
const _PART_LINES = ("copy" => ("static int copy_(std::true_type", "static int copy(void* d", "is_copy_constructible<V>::value"),
                     "move" => ("static int move_(std::true_type", "static int move(void* d", "is_move_constructible<V>::value"))

"The function (`LOSABLE`) each line of the unit's text belongs to, for the ones that do."
function part_of_line(text::AbstractString)::Dict{Int,String}
    out = Dict{Int,String}()
    for (i, line) in enumerate(split(text, '\n')), (part, marks) in _PART_LINES
        any(m -> occursin(m, line), marks) && (out[i] = part)
    end
    return out
end

"""
    blamed_parts(output, path, text) -> Dict{Int,Set{String}}

Per row id, the functions (`LOSABLE`) the compiler's errors are in, for the unit `text`
at `path`: an error whose notes lead through a line that copies (or moves) an object and
through the row's line is an error in that row's copy (or move). A row whose errors are
all elsewhere has no entry.
"""
function blamed_parts(output::AbstractString, path::AbstractString, text::AbstractString)::Dict{Int,Set{String}}
    (rows, parts, unit) = (row_of_line(text), part_of_line(text), basename(path))
    out = Dict{Int,Set{String}}()
    (ids, found) = (Set{Int}(), Set{String}())
    settle() = (isempty(found) || foreach(id -> union!(get!(() -> Set{String}(), out, id), found), ids); empty!(ids); empty!(found))
    for line in split(output, '\n')
        m = match(r"^(.*?):(\d+):\d+: (fatal error|error|warning|note): ", line)
        m === nothing && continue
        m.captures[3] == "note" || settle()
        basename(String(m.captures[1])) == unit || continue
        at = parse(Int, m.captures[2])
        haskey(rows, at) && push!(ids, rows[at])
        haskey(parts, at) && push!(found, parts[at])
    end
    settle()
    return out
end

"""
    lose_parts!(rows, blamed) -> Bool

Whether a row the compiler blames (`blamed_parts`) lost a function it still had, and is
to be compiled again without it.
"""
function lose_parts!(rows::AbstractVector, blamed::AbstractDict)::Bool
    changed = false
    for r in rows, p in get(blamed, Int(r["id"]), ())
        p in row_lost(r) && continue
        r["lost"] = push!(row_lost(r), String(p))
        changed = true
    end
    return changed
end

"""
    blamed_alone(probe, rows) -> Dict{Int,Set{String}}

`blamed_parts` for every row by itself. The compiler reports an error inside a template's
instance once in a file, at the first row that needed it, so of twenty classes that each
hold the same uncopyable vector one compile names one. `probe(rows, round, k)` compiles
some rows and answers `nothing`, or what is blamed.
"""
function blamed_alone(probe, rows::AbstractVector)::Dict{Int,Set{String}}
    seen = Vector{Any}(nothing, length(rows))
    Compiler._alone_verdicts(length(rows)) do g, round, k
        b = probe(rows[g], round, k)
        b === nothing && return nothing
        length(g) == 1 && (seen[g[1]] = b)
        return "blamed"
    end
    out = Dict{Int,Set{String}}()
    foreach(b -> b === nothing || merge!(union, out, b), seen)
    return out
end
