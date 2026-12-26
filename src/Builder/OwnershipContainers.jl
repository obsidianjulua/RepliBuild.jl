# OwnershipContainers.jl — the ownership unit's rows for C++ containers that are
# no contiguous array of plain data: a sequence, a set, a map, their `multi`
# forms, an optional, a variant, and a pair or tuple inside one of those.
#
# Included by OwnershipUnit.jl; it is `module OwnershipUnit`. What the metadata
# files (`ownership.containers`, `ownership.parts`), the unit's text for such a
# row, and how the parts of one get rows of their own. The Julia side is
# `Runtime/CxxContainers.jl`, the generator's `Wrapper/Cpp/ContainersCpp.jl`.

"""
The convention a `container` row's functions and facts follow
(`CONTAINER_PREAMBLE`): what `ctrwhere`, `ctrmake`, `ctrassign`, `ctrdata` and
`ctrfind` take and answer, what a column of elements is (`ctr_col`), and what the
facts' numbers mean. 2 is 1 with the last two functions and flags. The unit states it in each row's facts and `RepliBuild.CxxContainers`
serves the numbers it knows (`CxxContainers.SERVED`). Change any of those and
this number changes with it.
"""
const CONTAINER_VERSION = 2

"The kinds a `container` row states, by number (`ctr<T>::kind` in `CONTAINER_PREAMBLE`)."
const CONTAINER_FORMS = ("range", "set", "map", "multiset", "multimap", "optional", "variant", "tuple", "pair")

# What a `container` row's flags say.
const CTR_BUILDS  = 0x01   # one can be built from its elements
const CTR_ASSIGNS = 0x02   # one can be move-assigned over another
const CTR_BLOCK   = 0x04   # its elements lie one after another, and `ctrdata` says where
const CTR_WRITES  = 0x08   # ...and one that is not `const` hands them out to be written
const CTR_FINDS   = 0x10   # one is found by its key, by the type's own `find`

# What a part of a container is (`ctr_class<E>::value`).
const PART_PLAIN     = 1   # trivially copyable: its bytes are the value
const PART_TEXT      = 2   # a string that owns its characters
const PART_ARRAY     = 3   # it may be a contiguous array (an `array` row says)
const PART_CONTAINER = 4   # it may be a container itself (a `container` row says)
const PART_OBJECT    = 5   # any other class: copied and ended by its own functions

"Why a type the build asked about is no container a Julia value is made of (`checked!`)."
const NOT_A_CONTAINER = "the build's compiler says it is none: it has no `begin()` and `end()` whose elements can be " *
                        "visited more than once and are objects with an address, and it is no optional and no variant"

"""
The C++ a unit with a `container` row (`FunctionGen.container_key`, or a part of
one) adds after the other blocks, and only such a unit, so that every other
unit's text is what it was: the question what kind of container a type is and
of what, and the three functions its row compiles beside the usual three.

    long long replibuild_own_ctrwhere_<n>(o, out, cap)

says where the elements of the object at `o` are: for each, in the container's
order, the address of each of its parts (a map's element has two, the key and
the value) is written to `out`, which holds `cap` words, and the number of
elements is answered. A part that is text writes two words, where its characters
are and how many. With too small a buffer (`out` may be null) nothing past it is
written, and the count is still right. An optional has none or one element; a
variant answers which alternative it holds, counted from 0, and writes that one's
address; a tuple has one element whose parts are its members. -1: asking threw;
-2: a variant that holds nothing.

    int replibuild_own_ctrmake_<n>(d, cols, n, which)

builds one at `d` from `n` elements. `cols` has one column per part: where the
first element's part is and how far the next one is. A part that is text is
handed over as an `arr_in`-like pair, a pointer and a count, and built in place;
one that is plain data is copied; any other is moved from, and stays the
caller's to end. For a variant `which` is the alternative and `cols` its one
column. 0: built; 1: a constructor threw; 2: it cannot be built so; 3: it was
built and does not hold `n` elements (two were equal to a set or a map), and is
gone. Unless 0, nothing is left at `d`.

    int replibuild_own_ctrassign_<n>(to, from)

move-assigns the object at `from` over the one at `to`; `from` is still the
caller's to end. 0, 1 as above, 2 where the type has no such assignment.

    int replibuild_own_ctrdata_<n>(o, out)

says how many elements the range at `o` holds and, where they lie one after
another, the address of the first (`out`, an address and a count, the address null
where they do not). 0: they do; 1: asking threw; 2: they do not; 3: no range. They
do where a const one has `data()` and `size()` and an iterator that can be moved by a
number, and the first and the last element are where `data()` puts them, asked of the
object each time.

    long long replibuild_own_ctrfind_<n>(o, key, out, cap)

finds the element of the set or map at `o` equal to the key `key` (a column of one)
names, by the type's own `find`. 1: found, its parts written to `out` as `ctrwhere`
writes them; 0: there is none; -1: asking threw; -2: the type has no `find`.

A type is a container by what it has, never by its name (`ctr_kind_of`):

  * a tuple: `std::tuple_size` counts it and `get<I>` gives each member's
    address, none a reference (a `std::pair` is told apart);
  * an optional: `has_value()` and `x.operator->()`, `*x` or `value()` giving an
    object's address, and no `error()`: a type that is a value or an error is none;
  * a variant: `index()`, and `get<I>` gives the address of an object of each of
    its template arguments;
  * a range: `begin()` and `end()` of a const one, a forward iterator (its
    `iterator_category` says so: one that can be walked twice, whose elements
    stay where they are), and `*it` is an object's address, of another type than
    the container's own (a path is made of paths);
  * of ranges, a map: it has a `key_type` and a `mapped_type` and an element's
    `first` and `second` are those; a set: a `key_type` which is the element. One
    whose `insert` answers with an iterator, not with a pair, keeps equal ones
    (`multi`).

A string, a view (trivially copyable, nothing to end: it owns no elements) and
anything trivially copyable that is no optional, variant or tuple is not one.

`ctr_facts<n, version, ctr_codes<kind, flags, (class, size, alignment, kind)…>>`
states the kind, the flags, and per part what it is; `ctr_types<n, ctr_list<T,
E…>>` names the row's own type and then each part's.
"""
const CONTAINER_PREAMBLE = raw"""
// ── A container: where its elements are, one built from elements ───────────
// (see OwnershipUnit.CONTAINER_PREAMBLE and RepliBuild.CxxContainers; convention 2)
//
// A type is one by what it has, never by its name. `ctr_facts<n, version, codes>`
// and `ctr_types<n, types>` are instantiated so that their NAMES state what the
// compiler found; the functions say where the elements are, build one, assign
// one and find an element by its key. No layout of any container is known here or anywhere else.
#include <cstddef>
#include <iterator>

namespace replibuild_force {

namespace ctr_get {                                               // `get<I>`: std's, or the type's own namespace's
using std::get;
template <std::size_t I, class T> auto at(T& t) -> decltype(get<I>(t)) { return get<I>(t); }
}  // namespace ctr_get

template <class...> struct ctr_void { typedef void type; };
template <class T> T&& ctr_val();
template <class R> struct ctr_lref {                              // an object's address: `E&`, and which E
    typedef typename std::remove_reference<R>::type cve;
    typedef typename std::remove_cv<cve>::type E;
    enum : bool { value = std::is_lvalue_reference<R>::value && std::is_object<cve>::value };
};
// Where an object is, whatever its class does with `&`.
template <class E> const void* ctr_addr(const E& e) { return const_cast<const char*>(&reinterpret_cast<const volatile char&>(e)); }
struct ctr_col { const void* p; std::size_t stride; };            // one part of every element
struct ctr_chars { const void* p; std::size_t n; };               // a part that is text

// ── What a type is ──────────────────────────────────────────────────────────

template <class T, class = void> struct ctr_text { enum : bool { value = false, builds = false }; };
template <class T> struct ctr_text<T, typename ctr_void<typename T::traits_type, typename T::allocator_type,
        decltype(ctr_val<const T&>().data()), decltype(ctr_val<const T&>().size())>::type> {
    enum : bool { value = std::is_same<decltype(ctr_val<const T&>().data()), const char*>::value,
                  builds = value && std::is_default_constructible<typename T::allocator_type>::value };
};
template <class T> struct ctr_view {
    enum : bool { value = std::is_trivially_copyable<T>::value && std::is_trivially_destructible<T>::value };
};

// A contiguous array, by `data()` and `size()`.
template <class T, class = void> struct ctr_contiguous { enum : bool { value = false }; };
template <class T> struct ctr_contiguous<T, typename ctr_void<decltype(ctr_val<const T&>().data()),
        decltype(static_cast<std::size_t>(ctr_val<const T&>().size()))>::type> {
    typedef typename std::remove_cv<decltype(ctr_val<const T&>().data())>::type P;
    enum : bool { value = std::is_pointer<P>::value && std::is_object<typename std::remove_pointer<P>::type>::value };
};

// A tuple: how many members (0: none), each with an address.
template <class...> struct ctr_list {};
template <class T, class L> struct ctr_named;                     // the row's own type, then its parts'
template <class T, class... E> struct ctr_named<T, ctr_list<E...> > { typedef ctr_list<T, E...> types; };
template <class T, class = void> struct ctr_count { enum : std::size_t { value = 0 }; };
template <class T> struct ctr_count<T, typename ctr_void<char[std::tuple_size<T>::value + 1]>::type> {
    enum : std::size_t { value = std::tuple_size<T>::value };
};
template <std::size_t I, class T, class = void> struct ctr_member { enum : bool { value = false }; typedef void E; };
template <std::size_t I, class T> struct ctr_member<I, T, typename ctr_void<
        decltype(ctr_get::at<I>(ctr_val<const T&>()))>::type> {
    typedef ctr_lref<decltype(ctr_get::at<I>(ctr_val<const T&>()))> ref;
    typedef typename ref::E E;
    enum : bool { value = ref::value };
};
template <std::size_t I, class T, class = void> struct ctr_refers { enum : bool { value = false }; };
template <std::size_t I, class T> struct ctr_refers<I, T, typename ctr_void<typename std::tuple_element<I, T>::type>::type> {
    enum : bool { value = std::is_reference<typename std::tuple_element<I, T>::type>::value };
};
template <class T, std::size_t N, class... E> struct ctr_members
    : std::conditional<ctr_member<N - 1, T>::value && !ctr_refers<N - 1, T>::value,
                       ctr_members<T, N - 1, typename ctr_member<N - 1, T>::E, E...>, ctr_members<T, 0> >::type {};
template <class T, class... E> struct ctr_members<T, 0, E...> {
    typedef ctr_list<E...> parts;
    enum : bool { value = sizeof...(E) != 0 };
};
template <class T> struct ctr_is_pair { enum : bool { value = false }; };
template <class A, class B> struct ctr_is_pair<std::pair<A, B> > { enum : bool { value = true }; };

// An optional: how its value is reached (`operator->`, else `*x`, else `value()`).
// (Asked of `operator->` first: `std::optional`'s other two are ref-qualified, and
// one this unit instantiated would be a function of the library to the wrapper.)
template <class T, class = void> struct ctr_errs { enum : bool { value = false }; };
template <class T> struct ctr_errs<T, typename ctr_void<decltype(ctr_val<const T&>().error())>::type> { enum : bool { value = true }; };
template <class T, class = void> struct ctr_asks { enum : bool { value = false }; };
template <class T> struct ctr_asks<T, typename ctr_void<decltype(static_cast<bool>(ctr_val<const T&>().has_value()))>::type> {
    enum : bool { value = !ctr_errs<T>::value };
};
template <class T, class = void> struct ctr_arrow { typedef void E; enum : bool { value = false }; };
template <class T> struct ctr_arrow<T, typename ctr_void<decltype(*ctr_val<const T&>().operator->())>::type>
    : ctr_lref<decltype(*ctr_val<const T&>().operator->())> {
    static const void* at(const T& t) { return ctr_addr(*t.operator->()); }
};
template <class T, class = void> struct ctr_star { typedef void E; enum : bool { value = false }; };
template <class T> struct ctr_star<T, typename ctr_void<decltype(*ctr_val<const T&>())>::type> : ctr_lref<decltype(*ctr_val<const T&>())> {
    static const void* at(const T& t) { return ctr_addr(*t); }
};
template <class T, class = void> struct ctr_value { typedef void E; enum : bool { value = false }; };
template <class T> struct ctr_value<T, typename ctr_void<decltype(ctr_val<const T&>().value())>::type> : ctr_lref<decltype(ctr_val<const T&>().value())> {
    static const void* at(const T& t) { return ctr_addr(t.value()); }
};
template <class T, bool = ctr_asks<T>::value> struct ctr_optional { enum : bool { value = false }; typedef void E; };
template <class T> struct ctr_optional<T, true> {
    typedef typename std::conditional<ctr_arrow<T>::value, ctr_arrow<T>,
            typename std::conditional<ctr_star<T>::value, ctr_star<T>, ctr_value<T> >::type>::type how;
    typedef typename how::E E;
    enum : bool { value = how::value };
};

// A variant: `index()`, and an address for each of its template arguments.
template <class T, class = void> struct ctr_indexed { enum : bool { value = false }; };
template <class T> struct ctr_indexed<T, typename ctr_void<decltype(static_cast<std::size_t>(ctr_val<const T&>().index()))>::type> {
    enum : bool { value = true };
};
template <class T, std::size_t I, class... A> struct ctr_alternatives { enum : bool { value = true }; };
template <class T, std::size_t I, class A, class... B> struct ctr_alternatives<T, I, A, B...> {
    enum : bool { value = ctr_member<I, T>::value && std::is_same<typename ctr_member<I, T>::E, A>::value &&
                          ctr_alternatives<T, I + 1, B...>::value };
};
template <class T, bool = ctr_indexed<T>::value> struct ctr_variant { enum : bool { value = false }; typedef ctr_list<> parts; };
template <template <class...> class V, class A, class... B> struct ctr_variant<V<A, B...>, true> {
    enum : bool { value = ctr_alternatives<V<A, B...>, 0, A, B...>::value };
    typedef ctr_list<A, B...> parts;
};

// A range: a forward iterator from a const one, over objects with an address.
template <class I, class = void> struct ctr_forward { enum : bool { value = std::is_pointer<I>::value }; };
template <class I> struct ctr_forward<I, typename ctr_void<typename I::iterator_category>::type> {
    enum : bool { value = std::is_convertible<typename I::iterator_category, std::forward_iterator_tag>::value };
};
template <class T, class = void> struct ctr_range { enum : bool { value = false }; typedef void E; };
template <class T> struct ctr_range<T, typename ctr_void<
        decltype(ctr_val<const T&>().begin()), decltype(static_cast<bool>(ctr_val<const T&>().begin() != ctr_val<const T&>().end())),
        decltype(++ctr_val<typename std::decay<decltype(ctr_val<const T&>().begin())>::type&>()),
        decltype(*ctr_val<typename std::decay<decltype(ctr_val<const T&>().begin())>::type&>())>::type> {
    typedef typename std::decay<decltype(ctr_val<const T&>().begin())>::type I;
    typedef ctr_lref<decltype(*ctr_val<I&>())> ref;
    typedef typename ref::E E;
    enum : bool { value = ref::value && ctr_forward<I>::value && !std::is_same<E, T>::value &&
                          !ctr_text<T>::value && !ctr_view<T>::value };
};
template <class T, class = void> struct ctr_key { typedef void K; };
template <class T> struct ctr_key<T, typename ctr_void<typename T::key_type>::type> { typedef typename std::remove_cv<typename T::key_type>::type K; };
template <class T, class = void> struct ctr_mapped { typedef void V; };
template <class T> struct ctr_mapped<T, typename ctr_void<typename T::mapped_type>::type> { typedef typename std::remove_cv<typename T::mapped_type>::type V; };
template <class E, class K, class V, class = void> struct ctr_entry { enum : bool { value = false }; };
template <class E, class K, class V> struct ctr_entry<E, K, V, typename ctr_void<decltype(ctr_val<const E&>().first),
        decltype(ctr_val<const E&>().second)>::type> {
    enum : bool { value = std::is_same<typename std::remove_cv<decltype(ctr_val<const E&>().first)>::type, K>::value &&
                          std::is_same<typename std::remove_cv<decltype(ctr_val<const E&>().second)>::type, V>::value };
};
// Whether equal elements are kept: `insert(e)` answers with an iterator.
template <class T, class E, class = void> struct ctr_keeps_equal { enum : bool { value = false }; };
template <class T, class E> struct ctr_keeps_equal<T, E, typename ctr_void<decltype(*ctr_val<T&>().insert(ctr_val<const E&>()))>::type> {
    enum : bool { value = true };
};
template <class T, bool = ctr_range<T>::value> struct ctr_range_kind { enum : unsigned long long { value = 0 }; typedef ctr_list<> parts; };
template <class T> struct ctr_range_kind<T, true> {
    typedef typename ctr_range<T>::E E;
    typedef typename ctr_key<T>::K K;
    typedef typename ctr_mapped<T>::V V;
    enum : bool { map = ctr_entry<E, K, V>::value, set = !map && std::is_same<E, K>::value && std::is_void<V>::value,
                  multi = ctr_keeps_equal<T, E>::value };
    enum : unsigned long long { value = map ? (multi ? 5ull : 3ull) : set ? (multi ? 4ull : 2ull) : 1ull };
    typedef typename std::conditional<map, ctr_list<K, V>, ctr_list<E> >::type parts;
};

// 1 range, 2 set, 3 map, 4 multiset, 5 multimap, 6 optional, 7 variant,
// 8 tuple, 9 std::pair; 0: no container.
template <class T, bool Class = std::is_class<T>::value && !ctr_text<T>::value> struct ctr_kind_of {
    enum : unsigned long long { value = 0 };
    typedef ctr_list<> parts;
};
template <class T> struct ctr_kind_of<T, true> {
    typedef ctr_members<T, ctr_count<T>::value> tuple;
    enum : unsigned long long { value = tuple::value ? (ctr_is_pair<T>::value ? 9ull : 8ull) : ctr_optional<T>::value ? 6ull :
                                        ctr_variant<T>::value ? 7ull : (unsigned long long)ctr_range_kind<T>::value };
    typedef typename std::conditional<value == 8 || value == 9, typename tuple::parts,
            typename std::conditional<value == 6, ctr_list<typename ctr_optional<T>::E>,
            typename std::conditional<value == 7, typename ctr_variant<T>::parts,
                                      typename ctr_range_kind<T>::parts>::type>::type>::type parts;
};

// A part: 1 plain data, 2 text, 3 maybe a contiguous array, 4 maybe a container,
// 5 any other class; 0 nothing a value can be made of.
template <class E, bool = std::is_object<E>::value && !std::is_abstract<E>::value && !std::is_array<E>::value> struct ctr_class {
    enum : unsigned long long { value = 0, size = 0, align = 0 };
};
template <class E> struct ctr_class<E, true> {
    enum : unsigned long long {
        k = ctr_kind_of<E>::value,
        value = ctr_text<E>::value ? 2ull : k >= 6 ? 4ull : std::is_trivially_copyable<E>::value ? 1ull :
                ctr_contiguous<E>::value ? 3ull : k ? 4ull : std::is_class<E>::value || std::is_union<E>::value ? 5ull : 0ull,
        size = sizeof(E), align = alignof(E)
    };
};
// ...and its kind: 1 bool, 2 signed integer, 3 unsigned integer, 4 floating
// point, 5 pointer, 8 enum (signed), 9 enum (unsigned), 11 an empty class,
// 12 class or union, 13 plain char, 15 anything else.
template <class E, bool = std::is_enum<E>::value> struct ctr_enum_signed { enum : bool { value = false }; };
template <class E> struct ctr_enum_signed<E, true> { enum : bool { value = std::is_signed<typename std::underlying_type<E>::type>::value }; };
template <class E> struct ctr_scalar {
    enum : unsigned long long { value =
        std::is_same<E, bool>::value ? 1ull : std::is_same<E, char>::value ? 13ull :
        std::is_integral<E>::value ? (std::is_signed<E>::value ? 2ull : 3ull) :
        std::is_floating_point<E>::value ? 4ull : std::is_enum<E>::value ? (ctr_enum_signed<E>::value ? 8ull : 9ull) :
        std::is_pointer<E>::value ? 5ull : std::is_empty<E>::value ? 11ull :
        (std::is_class<E>::value || std::is_union<E>::value) ? 12ull : 15ull };
};
template <unsigned long long...> struct ctr_codes {};
template <unsigned long long K, unsigned long long F, class Parts, unsigned long long... C> struct ctr_describe;
template <unsigned long long K, unsigned long long F, unsigned long long... C> struct ctr_describe<K, F, ctr_list<>, C...> {
    typedef ctr_codes<K, F, C...> codes;
};
template <unsigned long long K, unsigned long long F, class E, class... R, unsigned long long... C>
struct ctr_describe<K, F, ctr_list<E, R...>, C...>
    : ctr_describe<K, F, ctr_list<R...>, C..., ctr_class<E>::value, ctr_class<E>::size, ctr_class<E>::align, ctr_scalar<E>::value> {};

// ── Where the elements are ──────────────────────────────────────────────────

struct ctr_out {
    const void** out;
    std::size_t cap, at;
    void word(const void* w) { if (out && at < cap) out[at] = w; ++at; }
    template <class E> void part_(std::true_type, const E& e) {
        word(static_cast<const void*>(e.data()));
        word(reinterpret_cast<const void*>(static_cast<std::size_t>(e.size())));
    }
    template <class E> void part_(std::false_type, const E& e) {
        word(ctr_addr(e));
    }
    template <class E> void part(const E& e) { part_(std::integral_constant<bool, ctr_text<E>::value>(), e); }
};
template <class T, unsigned long long K> struct ctr_walk;
template <class T> struct ctr_walk_elements {
    static long long at(const T& t, ctr_out& o) {
        long long n = 0;
        for (typename ctr_range<T>::I i = t.begin(); i != t.end(); ++i, ++n) o.part(*i);
        return n;
    }
};
template <class T> struct ctr_walk_entries {
    static long long at(const T& t, ctr_out& o) {
        long long n = 0;
        for (typename ctr_range<T>::I i = t.begin(); i != t.end(); ++i, ++n) { o.part((*i).first); o.part((*i).second); }
        return n;
    }
};
template <class T> struct ctr_walk<T, 1> : ctr_walk_elements<T> {};
template <class T> struct ctr_walk<T, 2> : ctr_walk_elements<T> {};
template <class T> struct ctr_walk<T, 4> : ctr_walk_elements<T> {};
template <class T> struct ctr_walk<T, 3> : ctr_walk_entries<T> {};
template <class T> struct ctr_walk<T, 5> : ctr_walk_entries<T> {};
template <class T> struct ctr_walk<T, 6> {
    static long long at(const T& t, ctr_out& o) {
        if (!static_cast<bool>(t.has_value())) return 0;
        o.part(*static_cast<const typename ctr_optional<T>::E*>(ctr_optional<T>::how::at(t)));
        return 1;
    }
};
template <class T, std::size_t I, std::size_t N> struct ctr_walk_which {
    static long long at(const T& t, ctr_out& o, std::size_t i) {
        if (i == I) { o.part(ctr_get::at<I>(t)); return static_cast<long long>(I); }
        return ctr_walk_which<T, I + 1, N>::at(t, o, i);
    }
};
template <class T, std::size_t N> struct ctr_walk_which<T, N, N> { static long long at(const T&, ctr_out&, std::size_t) { return -2; } };
template <class L> struct ctr_length;
template <class... E> struct ctr_length<ctr_list<E...> > { enum : std::size_t { value = sizeof...(E) }; };
template <class T> struct ctr_walk<T, 7> {
    static long long at(const T& t, ctr_out& o) {
        return ctr_walk_which<T, 0, ctr_length<typename ctr_variant<T>::parts>::value>::at(t, o, static_cast<std::size_t>(t.index()));
    }
};
template <class T, std::size_t I, std::size_t N> struct ctr_walk_members {
    static void at(const T& t, ctr_out& o) { o.part(ctr_get::at<I>(t)); ctr_walk_members<T, I + 1, N>::at(t, o); }
};
template <class T, std::size_t N> struct ctr_walk_members<T, N, N> { static void at(const T&, ctr_out&) {} };
template <class T> struct ctr_walk<T, 8> {
    static long long at(const T& t, ctr_out& o) { ctr_walk_members<T, 0, ctr_count<T>::value>::at(t, o); return 1; }
};
template <class T> struct ctr_walk<T, 9> : ctr_walk<T, 8> {};

// ── Building one ────────────────────────────────────────────────────────────

// One part of element `i`, as a value to build or insert from.
template <class E, bool = ctr_text<E>::value, bool = std::is_trivially_copyable<E>::value> struct ctr_take {
    typedef E&& type;                                             // an object: moved from
    enum : bool { can = std::is_move_constructible<E>::value };
    static E&& at(const ctr_col& c, std::size_t i) {
        return static_cast<E&&>(*reinterpret_cast<E*>(static_cast<char*>(const_cast<void*>(c.p)) + i * c.stride));
    }
};
template <class E> struct ctr_take<E, false, true> {              // plain data: read
    typedef const E& type;
    enum : bool { can = std::is_copy_constructible<E>::value };
    static const E& at(const ctr_col& c, std::size_t i) { return *reinterpret_cast<const E*>(static_cast<const char*>(c.p) + i * c.stride); }
};
template <class E> struct ctr_take<E, true, false> {              // text: built from its characters
    typedef E type;
    enum : bool { can = ctr_text<E>::builds };
    static E at_(std::true_type, const ctr_chars& s) { return E(static_cast<const char*>(s.p), s.n); }
    static E at(const ctr_col& c, std::size_t i) {
        return at_(std::integral_constant<bool, ctr_text<E>::builds>(),
                   *reinterpret_cast<const ctr_chars*>(static_cast<const char*>(c.p) + i * c.stride));
    }
};
template <class L> struct ctr_takes;
template <> struct ctr_takes<ctr_list<> > { enum : bool { value = true }; };
template <class E, class... R> struct ctr_takes<ctr_list<E, R...> > {
    enum : bool { value = ctr_class<E>::value != 0 && ctr_take<E>::can && ctr_takes<ctr_list<R...> >::value };
};

template <class T, class = void> struct ctr_reserves { static void at(T&, std::size_t) {} };
template <class T> struct ctr_reserves<T, typename ctr_void<decltype(ctr_val<T&>().reserve(ctr_val<std::size_t>()))>::type> {
    static void at(T& t, std::size_t n) { t.reserve(n); }
};
// The ways one element X goes in, best first.
#define RB_CTR_WAY(name, e) \
    template <class T, class X, class = void> struct name { enum : bool { value = false }; }; \
    template <class T, class X> struct name<T, X, typename ctr_void<decltype(e)>::type> { enum : bool { value = true }; };
RB_CTR_WAY(ctr_pushes, ctr_val<T&>().push_back(ctr_val<X>()))
RB_CTR_WAY(ctr_hints, ctr_val<T&>().insert(ctr_val<T&>().end(), ctr_val<X>()))
RB_CTR_WAY(ctr_inserts, ctr_val<T&>().insert(ctr_val<X>()))
RB_CTR_WAY(ctr_fronts, ctr_val<T&>().push_front(ctr_val<X>()))
#undef RB_CTR_WAY
template <class T, class K, class V, class = void> struct ctr_emplaces { enum : bool { value = false }; };
template <class T, class K, class V> struct ctr_emplaces<T, K, V, typename ctr_void<decltype(ctr_val<T&>().emplace(ctr_val<K>(), ctr_val<V>()))>::type> { enum : bool { value = true }; };
template <class T, class K, class V, class = void> struct ctr_inserts2 { enum : bool { value = false }; };
template <class T, class K, class V> struct ctr_inserts2<T, K, V, typename ctr_void<decltype(ctr_val<T&>().insert(ctr_val<K>(), ctr_val<V>()))>::type> { enum : bool { value = true }; };
template <class T, class K, class V, class = void> struct ctr_indexes { enum : bool { value = false }; };
template <class T, class K, class V> struct ctr_indexes<T, K, V, typename ctr_void<decltype(ctr_val<T&>()[ctr_val<K>()] = ctr_val<V>())>::type> { enum : bool { value = true }; };

template <int W> struct ctr_way : std::integral_constant<int, W> {};
template <class T> struct ctr_guard { T* p; ~ctr_guard() { if (p) p->~T(); } };
template <class T> long long ctr_holds(const T& t) {
    long long n = 0;
    for (typename ctr_range<T>::I i = t.begin(); i != t.end(); ++i) ++n;
    return n;
}

// A sequence or a set: `push_back`, `insert(end, e)`, `insert(e)`, `push_front`
// from the last, or, where the elements lie one after another, a constructor
// from two pointers.
template <class T, class E, bool Default = std::is_default_constructible<T>::value> struct ctr_fill {
    typedef typename ctr_take<E>::type X;
    typedef ctr_way<!ctr_takes<ctr_list<E> >::value ? 0 :
        Default && ctr_pushes<T, X>::value ? 1 : Default && ctr_hints<T, X>::value ? 2 : Default && ctr_inserts<T, X>::value ? 3 :
        Default && ctr_fronts<T, X>::value ? 4 :
        !ctr_text<E>::value && std::is_copy_constructible<E>::value && std::is_constructible<T, const E*, const E*>::value ? 5 : 0> how;
    static void one(ctr_way<1>, T& t, const ctr_col& c, std::size_t i, std::size_t) { t.push_back(ctr_take<E>::at(c, i)); }
    static void one(ctr_way<2>, T& t, const ctr_col& c, std::size_t i, std::size_t) { t.insert(t.end(), ctr_take<E>::at(c, i)); }
    static void one(ctr_way<3>, T& t, const ctr_col& c, std::size_t i, std::size_t) { t.insert(ctr_take<E>::at(c, i)); }
    static void one(ctr_way<4>, T& t, const ctr_col& c, std::size_t i, std::size_t n) { t.push_front(ctr_take<E>::at(c, n - 1 - i)); }
    template <int W> static int at(ctr_way<W> w, void* d, const ctr_col* c, std::size_t n) {
        T* t = ::new (d) T();
        ctr_guard<T> whole = { t };
        ctr_reserves<T>::at(*t, n);
        for (std::size_t i = 0; i < n; ++i) one(w, *t, c[0], i, n);
        if (ctr_holds<T>(*t) != static_cast<long long>(n)) return 3;
        whole.p = 0;
        return 0;
    }
    static int at(ctr_way<5>, void* d, const ctr_col* c, std::size_t n) {
        if (n && c[0].stride != sizeof(E)) return 2;
        const E* p = static_cast<const E*>(c[0].p);
        T* t = ::new (d) T(p, p + n);
        ctr_guard<T> whole = { t };
        if (ctr_holds<T>(*t) != static_cast<long long>(n)) return 3;
        whole.p = 0;
        return 0;
    }
    static int at(ctr_way<0>, void*, const ctr_col*, std::size_t) { return 2; }
};
// A map: `insert(end, entry)`, `insert(entry)`, `emplace(k, v)`, `insert(k, v)`,
// or `m[k] = v`.
template <class T, class K, class V> struct ctr_fill_map {
    typedef typename ctr_range<T>::E E;
    typedef typename ctr_take<K>::type XK;
    typedef typename ctr_take<V>::type XV;
    enum : bool { entry = std::is_constructible<E, XK, XV>::value };
    typedef ctr_way<!(ctr_takes<ctr_list<K, V> >::value && std::is_default_constructible<T>::value) ? 0 :
        entry && ctr_hints<T, E>::value ? 1 : entry && ctr_inserts<T, E>::value ? 2 : ctr_emplaces<T, XK, XV>::value ? 3 :
        ctr_inserts2<T, XK, XV>::value ? 4 : ctr_indexes<T, XK, XV>::value ? 5 : 0> how;
    static void one(ctr_way<1>, T& t, const ctr_col* c, std::size_t i) { t.insert(t.end(), E(ctr_take<K>::at(c[0], i), ctr_take<V>::at(c[1], i))); }
    static void one(ctr_way<2>, T& t, const ctr_col* c, std::size_t i) { t.insert(E(ctr_take<K>::at(c[0], i), ctr_take<V>::at(c[1], i))); }
    static void one(ctr_way<3>, T& t, const ctr_col* c, std::size_t i) { t.emplace(ctr_take<K>::at(c[0], i), ctr_take<V>::at(c[1], i)); }
    static void one(ctr_way<4>, T& t, const ctr_col* c, std::size_t i) { t.insert(ctr_take<K>::at(c[0], i), ctr_take<V>::at(c[1], i)); }
    static void one(ctr_way<5>, T& t, const ctr_col* c, std::size_t i) { t[ctr_take<K>::at(c[0], i)] = ctr_take<V>::at(c[1], i); }
    template <int W> static int at(ctr_way<W> w, void* d, const ctr_col* c, std::size_t n) {
        T* t = ::new (d) T();
        ctr_guard<T> whole = { t };
        ctr_reserves<T>::at(*t, n);
        for (std::size_t i = 0; i < n; ++i) one(w, *t, c, i);
        if (ctr_holds<T>(*t) != static_cast<long long>(n)) return 3;
        whole.p = 0;
        return 0;
    }
    static int at(ctr_way<0>, void*, const ctr_col*, std::size_t) { return 2; }
};
// An optional: from nothing, or from a value; the object is asked which it is.
template <class T, class E> struct ctr_fill_optional {
    typedef typename ctr_take<E>::type X;
    typedef ctr_way<ctr_takes<ctr_list<E> >::value && std::is_default_constructible<T>::value && std::is_constructible<T, X>::value ? 1 : 0> how;
    static int at(ctr_way<1>, void* d, const ctr_col* c, std::size_t n) {
        if (n > 1) return 2;
        T* t = n ? ::new (d) T(ctr_take<E>::at(c[0], 0)) : ::new (d) T();
        ctr_guard<T> whole = { t };
        if (static_cast<bool>(static_cast<const T*>(t)->has_value()) != (n == 1)) return 3;
        whole.p = 0;
        return 0;
    }
    static int at(ctr_way<0>, void*, const ctr_col*, std::size_t) { return 2; }
};
// A variant: a default one given the alternative by `emplace<I>`, or one built
// from the value; the object is asked which alternative it holds.
template <class T, std::size_t I, class X, class = void> struct ctr_emplaces_at { enum : bool { value = false }; };
template <class T, std::size_t I, class X> struct ctr_emplaces_at<T, I, X, typename ctr_void<decltype(ctr_val<T&>().template emplace<I>(ctr_val<X>()))>::type> {
    enum : bool { value = true };
};
template <class T, std::size_t I, class L> struct ctr_fill_variant;
template <class T, std::size_t I> struct ctr_fill_variant<T, I, ctr_list<> > {
    enum : bool { can = true };
    static int at(void*, const ctr_col*, std::size_t) { return 2; }
};
template <class T, std::size_t I, class A, class... R> struct ctr_fill_variant<T, I, ctr_list<A, R...> > {
    typedef typename ctr_take<A>::type X;
    typedef ctr_fill_variant<T, I + 1, ctr_list<R...> > next;
    typedef ctr_way<!ctr_takes<ctr_list<A> >::value ? 0 :
        std::is_default_constructible<T>::value && ctr_emplaces_at<T, I, X>::value ? 1 : std::is_constructible<T, X>::value ? 2 : 0> how;
    enum : bool { can = how::value != 0 && next::can };
    static T* make(ctr_way<1>, void* d, const ctr_col* c) {
        T* t = ::new (d) T();
        ctr_guard<T> whole = { t };
        t->template emplace<I>(ctr_take<A>::at(c[0], 0));
        whole.p = 0;
        return t;
    }
    static T* make(ctr_way<2>, void* d, const ctr_col* c) { return ::new (d) T(ctr_take<A>::at(c[0], 0)); }
    static T* make(ctr_way<0>, void*, const ctr_col*) { return 0; }
    static int at(void* d, const ctr_col* c, std::size_t which) {
        if (which != I) return next::at(d, c, which);
        T* t = make(how(), d, c);
        if (!t) return 2;
        if (static_cast<std::size_t>(static_cast<const T*>(t)->index()) != I) { t->~T(); return 3; }
        return 0;
    }
};
// A tuple: its constructor from a value per member.
template <std::size_t... I> struct ctr_seq {};
template <std::size_t N, std::size_t... I> struct ctr_seq_to : ctr_seq_to<N - 1, N - 1, I...> {};
template <std::size_t... I> struct ctr_seq_to<0, I...> { typedef ctr_seq<I...> type; };
template <class T, class L> struct ctr_fill_tuple;
template <class T, class... E> struct ctr_fill_tuple<T, ctr_list<E...> > {
    typedef ctr_way<ctr_takes<ctr_list<E...> >::value && std::is_constructible<T, typename ctr_take<E>::type...>::value ? 1 : 0> how;
    template <std::size_t... I> static int put(ctr_seq<I...>, void* d, const ctr_col* c) { ::new (d) T(ctr_take<E>::at(c[I], 0)...); return 0; }
    static int at(ctr_way<1>, void* d, const ctr_col* c) { return put(typename ctr_seq_to<sizeof...(E)>::type(), d, c); }
    static int at(ctr_way<0>, void*, const ctr_col*) { return 2; }
};

template <class T, unsigned long long K, class L> struct ctr_make {              // no container
    enum : bool { can = false };
    static int at(void*, const ctr_col*, std::size_t, std::size_t) { return 2; }
};
template <class T, class E> struct ctr_make_elements {
    typedef ctr_fill<T, E> F;
    enum : bool { can = F::how::value != 0 };
    static int at(void* d, const ctr_col* c, std::size_t n, std::size_t) { return F::at(typename F::how(), d, c, n); }
};
template <class T, class E> struct ctr_make<T, 1, ctr_list<E> > : ctr_make_elements<T, E> {};
template <class T, class E> struct ctr_make<T, 2, ctr_list<E> > : ctr_make_elements<T, E> {};
template <class T, class E> struct ctr_make<T, 4, ctr_list<E> > : ctr_make_elements<T, E> {};
template <class T, class Kt, class V> struct ctr_make_entries {
    typedef ctr_fill_map<T, Kt, V> F;
    enum : bool { can = F::how::value != 0 };
    static int at(void* d, const ctr_col* c, std::size_t n, std::size_t) { return F::at(typename F::how(), d, c, n); }
};
template <class T, class Kt, class V> struct ctr_make<T, 3, ctr_list<Kt, V> > : ctr_make_entries<T, Kt, V> {};
template <class T, class Kt, class V> struct ctr_make<T, 5, ctr_list<Kt, V> > : ctr_make_entries<T, Kt, V> {};
template <class T, class E> struct ctr_make<T, 6, ctr_list<E> > {
    typedef ctr_fill_optional<T, E> F;
    enum : bool { can = F::how::value != 0 };
    static int at(void* d, const ctr_col* c, std::size_t n, std::size_t) { return F::at(typename F::how(), d, c, n); }
};
template <class T, class L> struct ctr_make<T, 7, L> {
    typedef ctr_fill_variant<T, 0, L> F;
    enum : bool { can = F::can };
    static int at(void* d, const ctr_col* c, std::size_t, std::size_t which) { return F::at(d, c, which); }
};
template <class T, class L> struct ctr_make<T, 8, L> {
    typedef ctr_fill_tuple<T, L> F;
    enum : bool { can = F::how::value != 0 };
    static int at(void* d, const ctr_col* c, std::size_t, std::size_t) { return F::at(typename F::how(), d, c); }
};
template <class T, class L> struct ctr_make<T, 9, L> : ctr_make<T, 8, L> {};

template <class T, bool = std::is_move_assignable<T>::value> struct ctr_assign { static int at(void*, void*) { return 2; } };
template <class T> struct ctr_assign<T, true> {
    static int at(void* to, void* from) { *static_cast<T*>(to) = static_cast<T&&>(*static_cast<T*>(from)); return 0; }
};

// ── One object read in place ────────────────────────────────────────────────

// How many elements a range holds: its `size()`, else a walk.
template <class T, class = void> struct ctr_size {
    static std::size_t at(const T& t) {
        std::size_t n = 0;
        for (typename ctr_range<T>::I i = t.begin(); i != t.end(); ++i) ++n;
        return n;
    }
};
template <class T> struct ctr_size<T, typename ctr_void<decltype(static_cast<std::size_t>(ctr_val<const T&>().size()))>::type> {
    static std::size_t at(const T& t) { return static_cast<std::size_t>(t.size()); }
};
// Elements one after another: `data()` points at them, and so does an iterator moved
// by a number. The object is asked, each time, whether its first and last are there.
template <class P, class E> struct ctr_points {
    typedef typename std::remove_cv<typename std::remove_reference<P>::type>::type ptr;
    typedef typename std::remove_pointer<ptr>::type to;
    enum : bool { value = std::is_pointer<ptr>::value && std::is_same<typename std::remove_cv<to>::type, E>::value,
                  writes = value && !std::is_const<to>::value };
};
template <class T, class E, class = void> struct ctr_block {
    enum : bool { value = false, writes = false };
    static int at(const T& t, ctr_chars* out) { out->p = 0; out->n = ctr_size<T>::at(t); return 2; }
};
template <class T, class E> struct ctr_block<T, E, typename ctr_void<typename std::enable_if<
        ctr_points<decltype(ctr_val<const T&>().data()), E>::value &&
        ctr_lref<decltype(*(ctr_val<const T&>().begin() + std::ptrdiff_t(1)))>::value>::type,
        decltype(static_cast<std::size_t>(ctr_val<const T&>().size()))>::type> {
    enum : bool { value = true, writes = ctr_points<decltype(ctr_val<T&>().data()), E>::writes };
    static int at(const T& t, ctr_chars* out) {
        std::size_t n = static_cast<std::size_t>(t.size());
        const E* p = t.data();
        out->p = 0;
        out->n = n;
        if (n && (ctr_addr(*t.begin()) != static_cast<const void*>(p) ||
                  ctr_addr(*(t.begin() + static_cast<std::ptrdiff_t>(n - 1))) != static_cast<const void*>(p + (n - 1)))) return 2;
        out->p = static_cast<const void*>(p);
        return 0;
    }
};
// An element by its key: the type's own `find`, answering with an iterator.
template <class K, bool = ctr_text<K>::value> struct ctr_asked {
    enum : bool { can = ctr_class<K>::value != 0 };
    static const K& at(const ctr_col& c) { return *static_cast<const K*>(c.p); }
};
template <class K> struct ctr_asked<K, true> {
    enum : bool { can = ctr_text<K>::builds };
    static K at(const ctr_col& c) { return ctr_take<K>::at(c, 0); }
};
template <class T, class K, class = void> struct ctr_finds { enum : bool { value = false }; };
template <class T, class K> struct ctr_finds<T, K, typename ctr_void<decltype(ctr_val<const T&>().find(ctr_val<const K&>()))>::type> {
    enum : bool { value = ctr_asked<K>::can && ctr_takes<ctr_list<K> >::value &&
                          std::is_convertible<decltype(ctr_val<const T&>().find(ctr_val<const K&>())), typename ctr_range<T>::I>::value };
};
template <class T, class L, bool = false> struct ctr_find {
    static long long at(const T&, const ctr_col*, ctr_out&) { return -2; }
};
template <class T, class K, class... V> struct ctr_find<T, ctr_list<K, V...>, true> {
    static void put(std::true_type, const typename ctr_range<T>::I& i, ctr_out& o) { o.part((*i).first); o.part((*i).second); }
    static void put(std::false_type, const typename ctr_range<T>::I& i, ctr_out& o) { o.part(*i); }
    static long long at(const T& t, const ctr_col* k, ctr_out& o) {
        typename ctr_range<T>::I i = t.find(ctr_asked<K>::at(*k));
        if (!(i != t.end())) return 0;
        put(std::integral_constant<bool, sizeof...(V) != 0>(), i, o);
        return 1;
    }
};
template <class T, unsigned long long K, class L> struct ctr_place {             // no range
    enum : bool { block = false, writes = false, finds = false };
    static int data(const T&, ctr_chars*) { return 3; }
    static long long find(const T&, const ctr_col*, ctr_out&) { return -2; }
};
template <class T, class E> struct ctr_place<T, 1, ctr_list<E> > {
    typedef ctr_block<T, E> B;
    enum : bool { block = B::value, writes = B::writes, finds = false };
    static int data(const T& t, ctr_chars* out) { return B::at(t, out); }
    static long long find(const T&, const ctr_col*, ctr_out&) { return -2; }
};
template <class T, class Key, class L> struct ctr_place_keyed {
    typedef ctr_find<T, L, ctr_finds<T, Key>::value> F;
    enum : bool { block = false, writes = false, finds = ctr_finds<T, Key>::value };
    static int data(const T& t, ctr_chars* out) { out->p = 0; out->n = ctr_size<T>::at(t); return 2; }
    static long long find(const T& t, const ctr_col* k, ctr_out& o) { return F::at(t, k, o); }
};
template <class T, class E> struct ctr_place<T, 2, ctr_list<E> > : ctr_place_keyed<T, E, ctr_list<E> > {};
template <class T, class E> struct ctr_place<T, 4, ctr_list<E> > : ctr_place_keyed<T, E, ctr_list<E> > {};
template <class T, class Kt, class V> struct ctr_place<T, 3, ctr_list<Kt, V> > : ctr_place_keyed<T, Kt, ctr_list<Kt, V> > {};
template <class T, class Kt, class V> struct ctr_place<T, 5, ctr_list<Kt, V> > : ctr_place_keyed<T, Kt, ctr_list<Kt, V> > {};

// The type a row's line named, with a reference and cv cut.
template <class T> struct ctr_of { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };
template <class T, unsigned long long K = ctr_kind_of<T>::value> struct ctr {
    typedef typename ctr_kind_of<T>::parts parts;
    typedef typename ctr_named<T, parts>::types types;
    typedef ctr_make<T, K, parts> builder;
    typedef ctr_place<T, K, parts> place;
    typedef typename ctr_describe<K, (builder::can ? 1ull : 0ull) | (std::is_move_assignable<T>::value ? 2ull : 0ull) |
        (place::block ? 4ull : 0ull) | (place::writes ? 8ull : 0ull) | (place::finds ? 16ull : 0ull), parts>::codes codes;
    static long long where(const void* o, const void** out, std::size_t cap) {
        ctr_out w = { out, cap, 0 };
        return ctr_walk<T, K>::at(*static_cast<const T*>(o), w);
    }
    static int make(void* d, const ctr_col* c, std::size_t n, std::size_t which) { return builder::at(d, c, n, which); }
    static int assign(void* to, void* from) { return ctr_assign<T>::at(to, from); }
    static int data(const void* o, ctr_chars* out) { return place::data(*static_cast<const T*>(o), out); }
    static long long find(const void* o, const ctr_col* k, const void** out, std::size_t cap) {
        ctr_out w = { out, cap, 0 };
        return place::find(*static_cast<const T*>(o), k, w);
    }
};
template <class T> struct ctr<T, 0> {
    typedef ctr_codes<0, 0> codes;
    typedef ctr_list<> types;
    static long long where(const void*, const void**, std::size_t) { return -1; }
    static int make(void*, const ctr_col*, std::size_t, std::size_t) { return 2; }
    static int assign(void*, void*) { return 2; }
    static int data(const void*, ctr_chars*) { return 3; }
    static long long find(const void*, const ctr_col*, const void**, std::size_t) { return -2; }
};
// Part `k` (from 1) of the type a line named: how a part's own row names it.
template <std::size_t K, class L> struct ctr_nth { typedef void type; };
template <class E, class... R> struct ctr_nth<1, ctr_list<E, R...> > { typedef E type; };
template <std::size_t K, class E, class... R> struct ctr_nth<K, ctr_list<E, R...> > : ctr_nth<K - 1, ctr_list<R...> > {};
template <std::size_t K, class T> struct ctr_part : ctr_nth<K, typename ctr_kind_of<typename ctr_of<T>::type>::parts> {};

template <unsigned long long N, unsigned long long Version, class Codes> void ctr_facts() {}
template <unsigned long long N, class Types> void ctr_types() {}

}  // namespace replibuild_force

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#  define RB_CTR_CATCH catch (...) { return -1; }
#else
#  define RB_CTR_CATCH
#endif
#define RB_OWN_CTR(...) replibuild_force::ctr<replibuild_force::ctr_of<__VA_ARGS__>::type>
#define RB_OWN_CTR_ROW(n, ...) \
    RB_OWN_ROW(n, replibuild_force::ctr_of<__VA_ARGS__>::type) \
    template void replibuild_force::ctr_facts<n, 2, RB_OWN_CTR(__VA_ARGS__)::codes>(); \
    template void replibuild_force::ctr_types<n, RB_OWN_CTR(__VA_ARGS__)::types>(); \
    extern "C" { \
    RB_OWN_EXPORT long long replibuild_own_ctrwhere_##n(const void* o, const void** out, std::size_t cap) { \
        RB_OWN_TRY { return RB_OWN_CTR(__VA_ARGS__)::where(o, out, cap); } RB_CTR_CATCH } \
    RB_OWN_EXPORT int replibuild_own_ctrmake_##n(void* d, const replibuild_force::ctr_col* c, std::size_t len, std::size_t which) { \
        RB_OWN_TRY { return RB_OWN_CTR(__VA_ARGS__)::make(d, c, len, which); } RB_OWN_CATCH } \
    RB_OWN_EXPORT int replibuild_own_ctrassign_##n(void* to, void* from) { \
        RB_OWN_TRY { return RB_OWN_CTR(__VA_ARGS__)::assign(to, from); } RB_OWN_CATCH } \
    RB_OWN_EXPORT int replibuild_own_ctrdata_##n(const void* o, replibuild_force::ctr_chars* out) { \
        RB_OWN_TRY { return RB_OWN_CTR(__VA_ARGS__)::data(o, out); } RB_OWN_CATCH } \
    RB_OWN_EXPORT long long replibuild_own_ctrfind_##n(const void* o, const replibuild_force::ctr_col* k, const void** out, std::size_t cap) { \
        RB_OWN_TRY { return RB_OWN_CTR(__VA_ARGS__)::find(o, k, out, cap); } RB_CTR_CATCH } }
"""

"""
    ctr_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `container` row id: `(version, kind, flags,
parts)`, read off the mangled names of the `replibuild_force::ctr_facts<n,
version, ctr_codes<…>>` instantiations it defines. `kind` is a place in
`CONTAINER_FORMS`, 0 for no container; `parts` has `(class, size, align, kind)`
per part.
"""
function ctr_facts(ir_path::AbstractString)
    Part = NamedTuple{(:class, :size, :align, :kind),NTuple{4,Int}}
    out = Dict{Int,NamedTuple{(:version, :kind, :flags, :parts),Tuple{Int,Int,Int,Vector{Part}}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force9ctr_factsIL[a-z](\d+)EL[a-z](\d+)ENS_9ctr_codesIJ((?:L[a-z]\d+E)*)EEEEEvv\"?\(", line)
        m === nothing && continue
        c = Int[parse(Int, x.captures[1]) for x in eachmatch(r"L[a-z](\d+)E", m.captures[3])]
        (length(c) >= 2 && (length(c) - 2) % 4 == 0) || continue
        out[parse(Int, m.captures[1])] =
            (version = parse(Int, m.captures[2]), kind = c[1], flags = c[2],
             parts = Part[Part((c[i], c[i+1], c[i+2], c[i+3])) for i in 3:4:length(c)])
    end
    return out
end

"""
    ctr_types(ir_path; demangle) -> Dict{Int,Vector{String}}

The types each `container` row id states, as C++ writes them: the row's own,
then each part's (`std::map<int, ns::Tag>`, `int`, `ns::Tag`), read from the
demangled name of the `replibuild_force::ctr_types<n, ctr_list<…>>` instantiation
the compiled unit defines. A row whose symbol the demangler cannot read has no
entry, and neither has a type that is no container.
"""
function ctr_types(ir_path::AbstractString; demangle = Compiler._demangle)
    out = Dict{Int,Vector{String}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force9ctr_typesIL[a-z](\d+)E[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        dm = demangle(String(s.captures[1]))
        dm === nothing && continue
        m = match(r"ctr_types<[^,]*, replibuild_force::ctr_list<(.*)>\s*>\(\)\s*$"s, String(dm))
        (m === nothing || isempty(strip(m.captures[1]))) && continue
        out[parse(Int, s.captures[2])] = String[String(strip(t)) for t in Compiler._split_depth0_commas(String(m.captures[1]))]
    end
    return out
end

"The key a part's row has in the plan: no signature spells it, so nothing is asked by it."
_part_key(name::AbstractString) = "part of a container: " * String(name)

"""
    add_parts!(rows, ir_path; demangle) -> Bool

Whether the unit has to be compiled again, after its `rows` were changed by what
the compiler said of them (`ir_path`, the IR the compile that succeeded wrote):

  * an `array` row whose elements are neither plain data nor text (a
    `std::vector` of a class) is asked again as a container: its elements are
    objects, each to be copied by its own constructor;
  * each part of a container that is a class of its own gets a row, named by the
    container's (`ctr_part<k, …>`, never by its spelling), once per type: an
    array, a container, or a class to be copied and ended. A part that is a type
    some container row already names needs none.

So a container of containers is described to any depth: each round describes what
the one before it named.
"""
function add_parts!(rows::Vector{Dict{String,Any}}, ir_path::AbstractString; demangle = Compiler._demangle)::Bool
    any(r -> row_kind(r) in (:array, :container), rows) || return false
    changed = false
    arrays = arr_facts(ir_path)
    for r in rows
        # (A view of objects is no container of them: `checked!` keeps it as it is.)
        (row_kind(r) === :array && get(r, "elem_view", false) != true) || continue
        a = get(arrays, Int(r["id"]), nothing)
        (a !== nothing && (a.flags & ARR_IS) != 0 && (a.flags & (ARR_PLAIN | ARR_TEXT)) == 0) || continue
        delete!(r, "array")
        delete!(r, "leaf_fixed")
        r["container"] = true
        r["container_key"] = pop!(r, "array_key", r["key"])
        pop!(r, "array_only", false) == true && (r["container_only"] = true)
        changed = true
    end
    stated = ctr_facts(ir_path)
    names = isempty(stated) ? Dict{Int,Vector{String}}() : ctr_types(ir_path; demangle)
    have = Set{String}(String(r["part_name"]) for r in rows if haskey(r, "part_name"))
    for r in rows
        t = get(names, Int(r["id"]), nothing)
        t === nothing || push!(have, first(t))
    end
    next = maximum(r -> Int(r["id"]), rows) + 1
    for r in copy(rows)
        row_kind(r) === :container || continue
        f = get(stated, Int(r["id"]), nothing)
        t = get(names, Int(r["id"]), nothing)
        (f === nothing || t === nothing || length(t) != length(f.parts) + 1) && continue
        for (k, part) in enumerate(f.parts)
            part.class in (PART_ARRAY, PART_CONTAINER, PART_OBJECT) || continue
            name = t[k + 1]
            name in have && continue
            push!(have, name)
            row = Dict{String,Any}("id" => next, "key" => _part_key(name), "rank" => OWN_NAME_RANK, "part_name" => name,
                                   "expr" => "typename replibuild_force::ctr_part<$k, $(r["expr"])>::type",
                                   "headers" => String[], "from" => "part $k of $(r["from"])", "c_type" => name,
                                   "ret" => false, "bytes" => nothing)
            if part.class == PART_ARRAY
                row["array"] = row["array_only"] = true
                row["array_key"] = name
                occursin(r"\barray<", name) && (row["leaf_fixed"] = true)
            elseif part.class == PART_CONTAINER
                row["container"] = row["container_only"] = true
                row["container_key"] = name
            elseif occursin(SMART_POINTER_NAME, name)
                row["pointer"] = true
            end
            push!(rows, row)
            next += 1
            changed = true
        end
    end
    return changed
end

# The mark of a row written for its kind's functions alone, by kind.
const _KIND_ONLY = Dict(:container => "container_only", :values => "container_only", :array => "array_only", :view => "view_only",
                        :function => "function_only", :list => "list_only", :fixed => "fixed_only")

"""
    demote_containers!(rows, named) -> Bool

Whether a row a diagnostic names (`named`, id => message) is tried again as less than
its kind (a container, an array, a view, …: `_KIND_ONLY`): one that some function crosses
by value, or that is inside another, is still an object to be copied and ended, which it
was before the build asked what it holds (`demoted`: why). A row written for its kind's
functions alone is dropped like any other.
"""
function demote_containers!(rows::Vector{Dict{String,Any}}, named::AbstractDict)::Bool
    any_demoted = false
    for r in rows
        # What a member adds goes first: the row is then what the calls asked for.
        if haskey(named, Int(r["id"])) && row_sets(r) !== nothing && get(r, "member_only", false) != true
            delete!(r, "member")
            any_demoted = true
            continue
        end
        kind = row_kind(r)
        (haskey(named, Int(r["id"])) && haskey(_KIND_ONLY, kind)) || continue
        (get(r, _KIND_ONLY[kind], false) == true && !haskey(r, "part_name")) && continue
        delete!(r, String(kind))
        r["demoted"] = String(named[Int(r["id"])])
        any_demoted = true
    end
    return any_demoted
end

"What `checked!` keeps of a `container` row: the compiler's answer, or `nothing` where it is no container."
function container_described(f, types)
    (f !== nothing && f.version == CONTAINER_VERSION && 1 <= f.kind <= length(CONTAINER_FORMS)) || return nothing
    named(i) = types !== nothing && length(types) == length(f.parts) + 1 ? types[i] : nothing
    return Dict{String,Any}(
        "version" => f.version, "form" => CONTAINER_FORMS[f.kind], "builds" => (f.flags & CTR_BUILDS) != 0,
        "assigns" => (f.flags & CTR_ASSIGNS) != 0, "block" => (f.flags & CTR_BLOCK) != 0,
        "writes" => (f.flags & CTR_WRITES) != 0, "finds" => (f.flags & CTR_FINDS) != 0, "type" => named(1),
        "parts" => Any[Dict{String,Any}("class" => p.class, "size" => p.size, "align" => p.align, "kind" => p.kind,
                                        "type" => named(i + 1)) for (i, p) in enumerate(f.parts)])
end

"A `container` row's entry in the metadata's `ownership`: what the compiler said, and the names of its functions. `in_place`: a wrapper reads its elements where they are also where C++ cannot copy them (metadata without it wraps as it did)."
container_entry(r, id::Int, flags::Int) = merge!(_type_entry(r, id, flags), deepcopy(r["ctr_desc"]), Dict{String,Any}(
    "in_place" => true), row_kind(r) === :values ? values_symbols(id) : Dict{String,Any}(
    "where_symbol" => helper("ctrwhere", id), "make_symbol" => helper("ctrmake", id),
    "assign_symbol" => helper("ctrassign", id), "data_symbol" => helper("ctrdata", id),
    "find_symbol" => helper("ctrfind", id)))

"""
    file_containers!(out, containers, parts, plan) -> out

Put the metadata's `containers`, `parts` and `not_containers` into `out`, each
only where there is one. A part that some container row names by itself (it is
also a parameter's or a return's type) is that row's entry.
"""
function file_containers!(out::AbstractDict, containers::AbstractDict, parts::AbstractDict, plan)
    by_type = Dict{String,Any}()
    for key in sort!(collect(keys(containers)))
        t = get(containers[key], "type", nothing)
        t isa AbstractString && get!(by_type, String(t), containers[key])
    end
    of_members = get(get(out, "members", Dict{String,Any}()), "types", Dict{String,Any}())
    for key in sort!(collect(keys(of_members)))
        e = of_members[key]
        t = haskey(e, "form") ? get(e, "type", nothing) : nothing
        t isa AbstractString && get!(by_type, String(t), e)
    end
    for e in vcat(collect(values(containers)), collect(values(parts)), collect(values(of_members))), p in get(e, "parts", Any[])
        t = get(p, "type", nothing)
        (t isa AbstractString && !haskey(parts, t) && haskey(by_type, t)) && (parts[String(t)] = deepcopy(by_type[t]))
    end
    isempty(containers) || (out["containers"] = containers)
    isempty(parts) || (out["parts"] = parts)
    none = Dict{String,Any}[]
    for n in sort!(Any[n for n in get(plan, "not_containers", Any[]) if n isa AbstractDict]; by = n -> String(n["key"]))
        (haskey(containers, String(n["key"])) || any(m -> m["key"] == n["key"], none)) && continue
        push!(none, Dict{String,Any}("key" => String(n["key"]), "reason" => String(n["reason"])))
    end
    isempty(none) || (out["not_containers"] = none)
    return out
end
