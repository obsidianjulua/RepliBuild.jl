# OwnershipValues.jl — the ownership unit's rows for containers whose elements have
# no address: going through one gives values (or a stand-in for one, a proxy), not
# references.
#
# Included by OwnershipUnit.jl; it is `module OwnershipUnit`. `std::vector<bool>` is
# the known case: it keeps bits, `*it` is a `bool` or a class standing in for one, and
# it has no `data()`. So neither an `array` row nor a `container` row, whose functions
# both say WHERE the elements are, describes it. Such a row is a `container` row
# marked `values`: its functions copy the elements out and build one from a block
# of them (`VALUES_PREAMBLE`), and its answers are filed as a container's, with a
# convention number of its own (`VALUES_VERSION`). The Julia side is
# `Runtime/ContainerValues.jl`.
#
# Which types: any the build asked about as an array or a container and the compiler
# said is none, and any class inside a container. The question is put in a unit of its own
# (`ask_values!`), so that a library with no such type has the unit it had.

"""
The convention of a container row whose elements are values (`VALUES_PREAMBLE`): what
`valread`, `valmake` and `valassign` take and answer, and what the facts' numbers mean.
It is a number of the containers' own series (`CONTAINER_VERSION` is what every other
container row states), so that a RepliBuild that knows no such row refuses it by its
number; `CxxContainers.SERVED` has both. Change any of those and this number changes
with it, to one the series has not used.
"""
const VALUES_VERSION = 3

"The class a part has in the metadata where the container gives it as a value (`PART_PLAIN` is one that has an address)."
const PART_VALUE = 6

"""
The C++ a unit with a `values` row adds after the other blocks, and only such a unit: the
question whether going through a type gives values, and the three functions its row
compiles beside the usual three.

    long long replibuild_own_valread_<n>(o, from, out, cap)

copies the elements of the object at `o` from the `from`th on (counted from 0), at most
`cap` of them, to `out`, and answers how many it holds. -1: asking threw; -2: what it
says it holds and what going through it gives are not as many.

    int replibuild_own_valmake_<n>(d, cols, n, which)

builds one at `d` from `n` elements (`cols`: one column, where the first is and how far
the next; `which` is not read), as `ctrmake` does and with its answers. The object is
then asked: one that does not say it holds `n`, or, where it keeps an order, does not give
back the numbers it was given, is ended and refused (3).

    int replibuild_own_valassign_<n>(to, from)

move-assigns, as `ctrassign` does.

A type is one by what it has, never by its name (`val_form`): `begin()` and `end()` of a
const one, `size()`, and `*it` is no reference: it is a value of the element's type or
converts to one. That type is what the iterator says (`value_type`), else what the
container says, else what `*it` is where that is no class (a class nothing names an
element type for is a stand-in, and may point into the container). It is plain data. The
type owns what it holds (one that is trivially copyable is a view, or its own bytes), and
one can be built from values: a range that only computes what it gives (a sequence of
numbers from here to there) is none. `iterator_category` is not asked: C++ forbids an
iterator that gives no reference to call itself a forward one, and some say so.

`val_facts<n, version, val_codes<form, flags, size, align, kind>>` states the form (1 a
range, 2 a set, 4 one that keeps equal elements: `CONTAINER_FORMS`; 0 none), the flags
(`CTR_BUILDS`, `CTR_ASSIGNS`) and what an element is; `val_types<n, T, V>` names the type
and its element.
"""
const VALUES_PREAMBLE = raw"""
// ── A container whose elements are values, not objects with an address ─────
// (see OwnershipUnit.VALUES_PREAMBLE and RepliBuild.CxxContainers; convention 3)
//
// A type is one by what it has, never by its name: `*it` of a const one is no
// reference and converts to plain data (`std::vector<bool>`). Its elements are copied
// out, and one is built from a block of them.
#include <cstddef>

namespace replibuild_force {

template <class...> struct val_void { typedef void type; };
template <class T> T&& val_of();
template <class T> struct val_bare { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };
struct val_col { const void* p; std::size_t stride; };

// The element's type: the iterator's `value_type`, the container's, or what `*it` is.
template <class I, class = void> struct val_named { typedef void type; };
template <class I> struct val_named<I, typename val_void<typename I::value_type>::type> { typedef typename val_bare<typename I::value_type>::type type; };
template <class T, class I, class R> struct val_elem {
    typedef typename val_named<I>::type by_iterator;
    typedef typename val_named<T>::type by_type;
    typedef typename std::conditional<!std::is_void<by_iterator>::value, by_iterator,
            typename std::conditional<!std::is_void<by_type>::value, by_type,
            typename std::conditional<std::is_class<R>::value || std::is_union<R>::value, void, typename val_bare<R>::type>::type>::type>::type type;
};
template <class V, bool = std::is_object<V>::value && !std::is_array<V>::value> struct val_plain { enum : bool { value = false }; };
template <class V> struct val_plain<V, true> {
    enum : bool { value = std::is_trivially_copyable<V>::value && std::is_trivially_destructible<V>::value && std::is_copy_constructible<V>::value };
};
template <class T, class = void> struct val_range { enum : bool { value = false }; typedef void I; typedef void V; };
template <class T> struct val_range<T, typename val_void<
        decltype(val_of<const T&>().begin()), decltype(static_cast<bool>(val_of<const T&>().begin() != val_of<const T&>().end())),
        decltype(++val_of<typename std::decay<decltype(val_of<const T&>().begin())>::type&>()),
        decltype(*val_of<typename std::decay<decltype(val_of<const T&>().begin())>::type&>()),
        decltype(static_cast<std::size_t>(val_of<const T&>().size()))>::type> {
    typedef typename std::decay<decltype(val_of<const T&>().begin())>::type I;
    typedef decltype(*val_of<I&>()) R;
    typedef typename val_elem<T, I, R>::type V;
    enum : bool { value = !std::is_reference<R>::value && val_plain<V>::value && std::is_convertible<R, V>::value &&
                          !std::is_same<V, T>::value && std::is_copy_constructible<I>::value &&
                          !(std::is_trivially_copyable<T>::value && std::is_trivially_destructible<T>::value) };
};

// The ways one element goes in, best first.
#define RB_VAL_WAY(name, e) \
    template <class T, class V, class = void> struct name { enum : bool { value = false }; }; \
    template <class T, class V> struct name<T, V, typename val_void<decltype(e)>::type> { enum : bool { value = true }; };
RB_VAL_WAY(val_pushes, val_of<T&>().push_back(val_of<const V&>()))
RB_VAL_WAY(val_hints, val_of<T&>().insert(val_of<T&>().end(), val_of<const V&>()))
RB_VAL_WAY(val_inserts, val_of<T&>().insert(val_of<const V&>()))
RB_VAL_WAY(val_equal, *val_of<T&>().insert(val_of<const V&>()))
#undef RB_VAL_WAY
template <int W> struct val_way : std::integral_constant<int, W> {};
template <class T, class V, bool Default = std::is_default_constructible<T>::value> struct val_how {
    typedef val_way<Default && val_pushes<T, V>::value ? 1 : Default && val_hints<T, V>::value ? 2 :
                    Default && val_inserts<T, V>::value ? 3 : std::is_constructible<T, const V*, const V*>::value ? 4 : 0> type;
};
template <class T> struct val_guard { T* p; ~val_guard() { if (p) p->~T(); } };

// 1 a range, 2 a set (its `key_type` is the element), 4 one that keeps equal ones
// (its `insert` answers with an iterator); 0: none.
template <class T, class = void> struct val_key { typedef void type; };
template <class T> struct val_key<T, typename val_void<typename T::key_type>::type> { typedef typename val_bare<typename T::key_type>::type type; };
template <class T, bool = std::is_class<T>::value && val_range<T>::value> struct val_form { enum : unsigned long long { value = 0 }; };
template <class T> struct val_form<T, true> {
    typedef typename val_range<T>::V V;
    enum : unsigned long long { value = val_how<T, V>::type::value == 0 ? 0ull : !std::is_same<typename val_key<T>::type, V>::value ? 1ull :
                                        val_equal<T, V>::value ? 4ull : 2ull };
};

// The element's kind, numbered as a container's part's is.
template <class V, bool = std::is_enum<V>::value> struct val_signed { enum : bool { value = false }; };
template <class V> struct val_signed<V, true> { enum : bool { value = std::is_signed<typename std::underlying_type<V>::type>::value }; };
template <class V> struct val_kind {
    enum : unsigned long long { value =
        std::is_same<V, bool>::value ? 1ull : std::is_same<V, char>::value ? 13ull :
        std::is_integral<V>::value ? (std::is_signed<V>::value ? 2ull : 3ull) :
        std::is_floating_point<V>::value ? 4ull : std::is_enum<V>::value ? (val_signed<V>::value ? 8ull : 9ull) :
        std::is_pointer<V>::value ? 5ull : std::is_empty<V>::value ? 11ull :
        (std::is_class<V>::value || std::is_union<V>::value) ? 12ull : 15ull };
};

// `i` moved `n` on: by the number where the iterator takes one, else a step at a time.
template <class I, class = void> struct val_moves { static void by(I& i, std::size_t n) { while (n--) ++i; } };
template <class I> struct val_moves<I, typename val_void<decltype(val_of<I&>() += std::ptrdiff_t(1))>::type> {
    static void by(I& i, std::size_t n) { i += static_cast<std::ptrdiff_t>(n); }
};
// Whether two elements are one value (a number that is not one equals itself here); a
// class is not asked.
template <class V, bool = std::is_scalar<V>::value> struct val_same { static bool at(const V&, const V&) { return true; } };
template <class V> struct val_same<V, true> { static bool at(const V& a, const V& b) { return a == b || (a != a && b != b); } };

template <unsigned long long...> struct val_codes {};
template <class T, unsigned long long Form = val_form<T>::value> struct val {
    typedef typename val_range<T>::I I;
    typedef typename val_range<T>::V V;
    typedef typename val_how<T, V>::type how;
    typedef val_codes<Form, 1ull | (std::is_move_assignable<T>::value ? 2ull : 0ull), sizeof(V), alignof(V), val_kind<V>::value> codes;
    static const V& in(const val_col& c, std::size_t i) { return *reinterpret_cast<const V*>(static_cast<const char*>(c.p) + i * c.stride); }
    static long long read(const void* o, std::size_t from, void* out, std::size_t cap) {
        const T& t = *static_cast<const T*>(o);
        const std::size_t n = static_cast<std::size_t>(t.size());
        if (from >= n || !cap) return static_cast<long long>(n);
        I i = t.begin();
        val_moves<I>::by(i, from);
        const std::size_t m = cap < n - from ? cap : n - from;
        for (std::size_t k = 0; k < m; ++k, ++i) {
            if (!(i != t.end())) return -2;
            ::new (static_cast<void*>(static_cast<V*>(out) + k)) V(static_cast<V>(*i));
        }
        if (m == n - from && i != t.end()) return -2;
        return static_cast<long long>(n);
    }
    static bool holds(const T& t, const val_col& c, std::size_t n) {
        if (static_cast<std::size_t>(t.size()) != n) return false;
        std::size_t k = 0;
        for (I i = t.begin(); i != t.end(); ++i, ++k)
            if (k == n || (Form == 1 && !val_same<V>::at(static_cast<V>(*i), in(c, k)))) return false;
        return k == n;
    }
    static void one(val_way<1>, T& t, const V& v) { t.push_back(v); }
    static void one(val_way<2>, T& t, const V& v) { t.insert(t.end(), v); }
    static void one(val_way<3>, T& t, const V& v) { t.insert(v); }
    template <int W> static T* build(val_way<W> w, void* d, const val_col& c, std::size_t n) {
        T* t = ::new (d) T();
        val_guard<T> whole = { t };
        for (std::size_t i = 0; i < n; ++i) one(w, *t, in(c, i));
        whole.p = 0;
        return t;
    }
    static T* build(val_way<4>, void* d, const val_col& c, std::size_t n) { const V* p = static_cast<const V*>(c.p); return ::new (d) T(p, p + n); }
    static int make(void* d, const val_col* c, std::size_t n) {
        if (how::value == 4 && n && c->stride != sizeof(V)) return 2;
        val_guard<T> whole = { build(how(), d, *c, n) };
        if (!holds(*whole.p, *c, n)) return 3;
        whole.p = 0;
        return 0;
    }
    static int assign_(std::true_type, T& to, T& from) { to = static_cast<T&&>(from); return 0; }
    static int assign_(std::false_type, T&, T&) { return 2; }
    static int assign(void* to, void* from) { return assign_(std::is_move_assignable<T>(), *static_cast<T*>(to), *static_cast<T*>(from)); }
};
template <class T> struct val<T, 0> {
    typedef void V;
    typedef val_codes<0> codes;
    static long long read(const void*, std::size_t, void*, std::size_t) { return -1; }
    static int make(void*, const val_col*, std::size_t) { return 2; }
    static int assign(void*, void*) { return 2; }
};
template <unsigned long long N, unsigned long long Version, class Codes> void val_facts() {}
template <unsigned long long N, class T, class V> void val_types() {}

}  // namespace replibuild_force

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#  define RB_VAL_CATCH catch (...) { return -1; }
#else
#  define RB_VAL_CATCH
#endif
#define RB_OWN_VAL(...) replibuild_force::val<replibuild_force::val_bare<__VA_ARGS__>::type>
#define RB_ASK_VAL_ROW(n, ...) template void replibuild_force::val_facts<n, 3, RB_OWN_VAL(__VA_ARGS__)::codes>();
#define RB_OWN_VAL_ROW(n, ...) \
    RB_OWN_ROW(n, replibuild_force::val_bare<__VA_ARGS__>::type) \
    RB_ASK_VAL_ROW(n, __VA_ARGS__) \
    template void replibuild_force::val_types<n, replibuild_force::val_bare<__VA_ARGS__>::type, RB_OWN_VAL(__VA_ARGS__)::V>(); \
    extern "C" { \
    RB_OWN_EXPORT long long replibuild_own_valread_##n(const void* o, std::size_t from, void* out, std::size_t cap) { \
        RB_OWN_TRY { return RB_OWN_VAL(__VA_ARGS__)::read(o, from, out, cap); } RB_VAL_CATCH } \
    RB_OWN_EXPORT int replibuild_own_valmake_##n(void* d, const replibuild_force::val_col* c, std::size_t len, std::size_t) { \
        RB_OWN_TRY { return RB_OWN_VAL(__VA_ARGS__)::make(d, c, len); } RB_OWN_CATCH } \
    RB_OWN_EXPORT int replibuild_own_valassign_##n(void* to, void* from) { \
        RB_OWN_TRY { return RB_OWN_VAL(__VA_ARGS__)::assign(to, from); } RB_OWN_CATCH } }
"""

"""
    val_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `values` row id: `(version, codes)`, read off the
mangled names of its `replibuild_force::val_facts<n, version, val_codes<…>>`
instantiations; `codes` is `[0]` for a type that is none.
"""
function val_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :codes),Tuple{Int,Vector{Int}}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force9val_factsIL[a-z](\d+)EL[a-z](\d+)ENS_9val_codesIJ((?:L[a-z]\d+E)*)EEEEEvv\"?\(", line)
        m === nothing && continue
        out[parse(Int, m.captures[1])] = (version = parse(Int, m.captures[2]),
                                         codes = Int[parse(Int, c.captures[1]) for c in eachmatch(r"L[a-z](\d+)E", m.captures[3])])
    end
    return out
end

"The C++ names of the type each `values` row id has and of its element, from the demangled name of its `val_types<n, T, V>` (`ctr_types`)."
function val_types(ir_path::AbstractString; demangle = Compiler._demangle)
    out = Dict{Int,Vector{String}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force9val_typesIL[a-z](\d+)E[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        dm = demangle(String(s.captures[1]))
        m = dm === nothing ? nothing : match(r"val_types<(.*)>\(\)\s*$"s, String(dm))
        m === nothing && continue
        parts = Compiler._split_depth0_commas(String(m.captures[1]))
        length(parts) == 3 && (out[parse(Int, s.captures[2])] = String[String(strip(p)) for p in parts[2:3]])
    end
    return out
end

# Whether a fact says the type is one whose elements are values.
_gives_values(f) = f !== nothing && f.version == VALUES_VERSION && length(f.codes) == 5 && f.codes[1] in (1, 2, 4)

# The rows the question is for: a type asked about as an array or a container that the
# compiler said is none, and a class inside a container. Each is asked once.
function _values_nominees(rows::AbstractVector, ir_path::AbstractString)
    asked(r) = get(r, "values_asked", false) == true
    any(r -> !asked(r) && (row_kind(r) in (:array, :container) || haskey(r, "part_name")), rows) || return Dict{String,Any}[]
    (arrays, containers) = (arr_facts(ir_path), ctr_facts(ir_path))
    return Dict{String,Any}[r for r in rows if !asked(r) && get(r, "elem_view", false) != true &&
        (row_kind(r) === :array ? (a = get(arrays, Int(r["id"]), nothing); a !== nothing && (a.flags & ARR_IS) == 0) :
         row_kind(r) === :container ? (c = get(containers, Int(r["id"]), nothing); c !== nothing && c.kind == 0) :
         row_kind(r) === :plain && haskey(r, "part_name"))]
end

"The text of the question whether going through the type of each of `rows` gives values: the headers, the blocks a row's line may name, and one line per row."
function values_question(headers::AbstractVector, rows::AbstractVector)::String
    io = IOBuffer()
    print(io, unit_text(headers, Any[]))
    any(r -> occursin("ctr_part<", String(r["expr"])), rows) && println(io, CONTAINER_PREAMBLE)
    println(io, VALUES_PREAMBLE)
    foreach(r -> println(io, "RB_ASK_VAL_ROW($(Int(r["id"])), $(r["expr"]))"), rows)
    return String(take!(io))
end

"""
    ask_values!(probe, rows, ir_path) -> Bool

Whether the unit has to be compiled again, since some of its `rows` are now `values` rows.
`ir_path` is the IR of the unit as it compiled, which says which rows there is a question
about (`_values_nominees`); `probe(rows)` compiles the question
(`values_question`) and answers with what it states (`val_facts`). A row the answer is no
for is left as it was, and so is the unit: only a library with such a type pays for more
than the asking.
"""
function ask_values!(probe, rows::Vector{Dict{String,Any}}, ir_path::AbstractString)::Bool
    some = _values_nominees(rows, ir_path)
    isempty(some) && return false
    foreach(r -> (r["values_asked"] = true), some)
    stated = probe(some)
    changed = false
    for r in some
        _gives_values(get(stated, Int(r["id"]), nothing)) || continue
        # (From here on it is a container's row, whatever it was asked about as.)
        if row_kind(r) === :array
            r["container_key"] = pop!(r, "array_key", r["key"])
            pop!(r, "array_only", false) == true && (r["container_only"] = true)
            delete!(r, "array")
            delete!(r, "leaf_fixed")
        elseif haskey(r, "part_name")
            r["container_only"] = true
            r["container_key"] = String(r["part_name"])
        end
        r["container"] = r["values"] = true
        changed = true
    end
    return changed
end

"What `checked!` keeps of a `values` row (`container_described`): a container of one part, which has no address; `nothing` where the compiled unit does not say so."
function values_described(f, types)
    _gives_values(f) || return nothing
    named(i) = types === nothing ? nothing : types[i]
    (form, flags, size, align, kind) = f.codes
    return Dict{String,Any}(
        "version" => f.version, "form" => CONTAINER_FORMS[form], "builds" => (flags & CTR_BUILDS) != 0,
        "assigns" => (flags & CTR_ASSIGNS) != 0, "block" => false, "writes" => false, "finds" => false, "type" => named(1),
        "parts" => Any[Dict{String,Any}("class" => PART_VALUE, "size" => size, "align" => align, "kind" => kind, "type" => named(2))])
end

"The functions of a `values` row, by the names a container's entry in the metadata has them under."
values_symbols(id::Int) = Dict{String,Any}("where_symbol" => helper("valread", id), "make_symbol" => helper("valmake", id),
                                           "assign_symbol" => helper("valassign", id))
