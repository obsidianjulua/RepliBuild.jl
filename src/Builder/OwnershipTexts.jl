# OwnershipTexts.jl — the ownership unit's rows for text that is no
# `std::basic_string<char>`: wide and UTF strings and their views,
# `std::filesystem::path`, a class of the library's that owns its characters, and
# the views of characters an array or a list holds.
#
# Included by OwnershipUnit.jl; it is `module OwnershipUnit`. `FunctionGen.text_key` and
# `text_view_element` nominate the types; the compiler answers here, and the metadata
# files it as `ownership.texts`. The Julia side is `Runtime/CxxTexts.jl`, the
# generator's `Wrapper/Cpp/TextsCpp.jl`.

"""
The convention a `text` and a `texts` row's functions and facts follow (`TEXT_PREAMBLE`):
what `textmake`, `textread`, `textmany` and `textscan` take and answer, and what the
facts' numbers mean. The unit states it in each row's facts and `RepliBuild.CxxTexts`
serves the numbers it knows (`CxxTexts.SERVED`). Change any of those and this number
changes with it.
"""
const TEXT_VERSION = 1

# What a `text` row's flags say (`txt<T>::flags`).
const TEXT_IS     = 0x01   # the type is text: a const one gives its characters and their count
const TEXT_VIEW   = 0x02   # it owns none of them: a view
const TEXT_BUILDS = 0x04   # one can be built from characters

# What the key of a row that asks about an array's elements begins with, so that it is
# never a type's key.
const _TEXTS_KEY = "text "
_is_texts_key(key) = startswith(String(key), _TEXTS_KEY)

"Why a type the build asked about is no text a Julia string is taken for (`checked!`)."
const NOT_TEXT = "the build's compiler says it is no text (`data()` and `size()` of a const one, or of its `native()`, give " *
                 "no characters and their count)"
const NOT_VIEWS = "the build's compiler says the elements are no views of characters one can be built of"

"""
The C++ a unit with a `text` or a `texts` row adds after the other blocks, and only such a
unit: the question whether a type is text and of which characters, and the functions
that build and read one.

    int replibuild_own_textmake_<n>(d, p, len)     one of the len characters at p, built at d
    int replibuild_own_textread_<n>(o, p, len)     where the characters of the one at o are, and how many
    int replibuild_own_textmany_<n>(d, in, len)    len views one after another at d, one per `txt_in`
    int replibuild_own_textscan_<n>(o, out, len)   the `txt_in` of each of the len views at o

0: done; 1: it threw; 2: the type cannot be built so, or what was built does not hold
those characters (it is ended). Nothing is left at `d` unless 0.

A type is text by what it has, never by its name: a const one's `data()` gives a pointer
to `char`, `wchar_t`, `char8_t`, `char16_t` or `char32_t` and its `size()` a count, or else
those of what its `native()` refers to do (a path). It is built from a pointer and a count,
or from two pointers, and is then asked for the very characters: a constructor that meant
something else by its arguments is found out. A type with an allocator is built only where
the allocator can be made from nothing (`STRING_PREAMBLE` says why it is asked).

`text_facts<n, version, flags, unit>` states it in its name: 1 it is text, 2 a view
(trivially copyable and destructible), 4 it can be built; `unit` is the size of a
character, which is what says how it is encoded: 1 UTF-8, 2 UTF-16, 4 UTF-32. The unit
includes no header for any of it: a row that names a type has brought its own.
"""
const TEXT_PREAMBLE = raw"""
// ── Text that is no string of char: built from characters, and read back ────
// (see OwnershipUnit.TEXT_PREAMBLE and RepliBuild.CxxTexts; convention 1)
#include <cstddef>

namespace replibuild_force {

template <class...> struct txt_void { typedef void type; };
template <class T> T&& txt_val();
template <class T> struct txt_of { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };
struct txt_in { const void* p; std::size_t n; };

template <class C> struct txt_unit { enum : unsigned long long { value = 0 }; };
template <> struct txt_unit<char> { enum : unsigned long long { value = sizeof(char) }; };
template <> struct txt_unit<wchar_t> { enum : unsigned long long { value = sizeof(wchar_t) }; };
template <> struct txt_unit<char16_t> { enum : unsigned long long { value = sizeof(char16_t) }; };
template <> struct txt_unit<char32_t> { enum : unsigned long long { value = sizeof(char32_t) }; };
#if defined(__cpp_char8_t)
template <> struct txt_unit<char8_t> { enum : unsigned long long { value = sizeof(char8_t) }; };
#endif

// Where the characters are: `data()` and `size()`, or those of `native()`.
template <class T, class = void> struct txt_direct { enum : unsigned long long { unit = 0 }; typedef char C; };
template <class T> struct txt_direct<T, typename txt_void<decltype(txt_val<const T&>().data()),
        decltype(static_cast<std::size_t>(txt_val<const T&>().size()))>::type> {
    typedef typename std::remove_cv<decltype(txt_val<const T&>().data())>::type P;
    typedef typename std::remove_cv<typename std::remove_pointer<P>::type>::type C;
    enum : unsigned long long { unit = std::is_pointer<P>::value ? (unsigned long long)txt_unit<C>::value : 0ull };
    static const C* data(const T& t) { return t.data(); }
    static std::size_t size(const T& t) { return static_cast<std::size_t>(t.size()); }
};
template <class T, class = void> struct txt_native { enum : unsigned long long { unit = 0 }; typedef char C; };
template <class T> struct txt_native<T, typename txt_void<decltype(txt_val<const T&>().native())>::type> {
    typedef decltype(txt_val<const T&>().native()) R;
    typedef txt_direct<typename txt_of<R>::type> in;
    typedef typename in::C C;
    enum : unsigned long long { unit = std::is_lvalue_reference<R>::value ? (unsigned long long)in::unit : 0ull };
    static const C* data(const T& t) { return in::data(t.native()); }
    static std::size_t size(const T& t) { return in::size(t.native()); }
};
template <class T> struct txt_reads : std::conditional<txt_direct<T>::unit != 0, txt_direct<T>, txt_native<T> >::type {};

template <class T, class = void> struct txt_allocates { enum : bool { value = true }; };
template <class T> struct txt_allocates<T, typename txt_void<typename T::allocator_type>::type> {
    enum : bool { value = std::is_default_constructible<typename T::allocator_type>::value };
};
template <class T, bool = txt_reads<T>::unit != 0 && txt_allocates<T>::value> struct txt_how { enum : int { value = 0 }; };
template <class T> struct txt_how<T, true> {
    typedef const typename txt_reads<T>::C* P;
    enum : int { value = std::is_constructible<T, P, std::size_t>::value ? 1 : std::is_constructible<T, P, P>::value ? 2 : 0 };
};

template <class T, bool = txt_reads<T>::unit != 0> struct txt {              // no text: nothing is built or read
    enum : unsigned long long { flags = 0, unit = 0 };
    static int make(void*, const void*, std::size_t) { return 2; }
    static int read(const void*, const void**, std::size_t*) { return 2; }
    static int many(void*, const txt_in*, std::size_t) { return 2; }
    static int scan(const void*, txt_in*, std::size_t) { return 2; }
};
template <class T> struct txt<T, true> {
    typedef txt_reads<T> R;
    typedef typename R::C C;
    enum : bool { view = std::is_trivially_copyable<T>::value && std::is_trivially_destructible<T>::value };
    enum : unsigned long long { flags = 1ull | (view ? 2ull : 0ull) | (txt_how<T>::value ? 4ull : 0ull), unit = R::unit };
    static int at(std::integral_constant<int, 1>, void* d, const C* p, std::size_t n) { ::new (d) T(p, n); return 0; }
    static int at(std::integral_constant<int, 2>, void* d, const C* p, std::size_t n) { ::new (d) T(p, p + n); return 0; }
    static int at(std::integral_constant<int, 0>, void*, const C*, std::size_t) { return 2; }
    static bool holds(const T& t, const C* p, std::size_t n) {
        if (R::size(t) != n) return false;
        const C* q = R::data(t);
        if (view || !n) return !n || q == p;
        for (std::size_t i = 0; i < n; ++i) if (!(q[i] == p[i])) return false;
        return true;
    }
    static int make(void* d, const void* s, std::size_t n) {
        const C* p = static_cast<const C*>(s);
        if (at(std::integral_constant<int, txt_how<T>::value>(), d, p, n)) return 2;
        T* t = static_cast<T*>(d);
        if (!holds(*t, p, n)) { t->~T(); return 2; }
        return 0;
    }
    static int read(const void* o, const void** p, std::size_t* n) {
        const T& t = *static_cast<const T*>(o);
        *p = R::data(t);
        *n = R::size(t);
        return 0;
    }
    static int many(void* d, const txt_in* in, std::size_t n) {
        if (!view) return 2;
        for (std::size_t i = 0; i < n; ++i) if (int rc = make(static_cast<T*>(d) + i, in[i].p, in[i].n)) return rc;
        return 0;
    }
    static int scan(const void* o, txt_in* out, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) read(static_cast<const T*>(o) + i, &out[i].p, &out[i].n);
        return 0;
    }
};

template <unsigned long long N, unsigned long long Version, unsigned long long Flags, unsigned long long Unit> void text_facts() {}

}  // namespace replibuild_force

#define RB_OWN_TXT(...) replibuild_force::txt<replibuild_force::txt_of<__VA_ARGS__>::type>
#define RB_OWN_TEXT_FACTS(n, ...) \
    template void replibuild_force::text_facts<n, 1, RB_OWN_TXT(__VA_ARGS__)::flags, RB_OWN_TXT(__VA_ARGS__)::unit>();
#define RB_OWN_TEXT_ROW(n, ...) \
    RB_OWN_ROW(n, replibuild_force::txt_of<__VA_ARGS__>::type) \
    RB_OWN_TEXT_FACTS(n, __VA_ARGS__) \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_textmake_##n(void* d, const void* p, std::size_t len) { \
        RB_OWN_TRY { return RB_OWN_TXT(__VA_ARGS__)::make(d, p, len); } RB_OWN_CATCH } \
    RB_OWN_EXPORT int replibuild_own_textread_##n(const void* o, const void** p, std::size_t* len) { \
        RB_OWN_TRY { return RB_OWN_TXT(__VA_ARGS__)::read(o, p, len); } RB_OWN_CATCH } }
#define RB_OWN_TEXTS_ROW(n, ...) \
    template void replibuild_force::own_facts<n, sizeof(replibuild_force::txt_of<__VA_ARGS__>::type), \
        alignof(replibuild_force::txt_of<__VA_ARGS__>::type), replibuild_force::own<replibuild_force::txt_of<__VA_ARGS__>::type>::flags>(); \
    RB_OWN_TEXT_FACTS(n, __VA_ARGS__) \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_textmany_##n(void* d, const replibuild_force::txt_in* in, std::size_t len) { \
        RB_OWN_TRY { return RB_OWN_TXT(__VA_ARGS__)::many(d, in, len); } RB_OWN_CATCH } \
    RB_OWN_EXPORT int replibuild_own_textscan_##n(const void* o, replibuild_force::txt_in* out, std::size_t len) { \
        RB_OWN_TRY { return RB_OWN_TXT(__VA_ARGS__)::scan(o, out, len); } RB_OWN_CATCH } }
"""

# The view of characters a type is asked about as (`VIEW_PREAMBLE`), or `nothing`: not a
# class that owns its characters, which is a `text` row's.
_view_nominee(c_type, structs, record_abi) =
    _text_nominee(c_type, structs, record_abi) === nothing ? FG.text_view_key(c_type, structs, record_abi) : nothing

# The text a type is asked about as. One the debug information does not settle is asked
# about as a view first, and then as text where it is none (`ask_as_text!`).
function _text_nominee(c_type, structs, record_abi)
    key = FG.text_key(c_type, structs, record_abi)
    return key !== nothing && FG.owns_text(key, structs, record_abi) ? key : nothing
end

"""
    ask_as_text!(rows, ir_path) -> Bool

Whether a `view` row the compiled unit at `ir_path` says is no view of characters is to be
compiled again as a `text` row: a class with a view's declarations that owns its characters.
"""
function ask_as_text!(rows::AbstractVector, ir_path::AbstractString)::Bool
    any(r -> row_kind(r) === :view && get(r, "member_only", false) != true, rows) || return false
    stated = view_facts(ir_path)
    changed = false
    for r in rows
        (row_kind(r) === :view && get(r, "member_only", false) != true) || continue
        f = get(stated, Int(r["id"]), nothing)
        (f === nothing || (f.flags & VIEW_IS) != 0) && continue
        only = pop!(r, "view_only", false) == true
        delete!(r, "view")
        _mark_text!(r, String(r["key"]), only)
        changed = true
    end
    return changed
end

# Mark a candidate row as the question whether its type is text.
function _mark_text!(w::AbstractDict, key::AbstractString, only::Bool)
    w["text"] = true
    w["text_key"] = String(key)
    only && (w["text_only"] = true)
    return w
end

# One `texts` row beside each candidate of an array, a view of elements or a list of initial
# values whose elements may be views of characters. The type is written as the one the
# array's own row found its elements to be, so nothing has to spell it.
function _add_text_element_rows!(candidates, structs, record_abi)
    for r in copy(candidates)
        get(r, "member_only", false) == true && continue
        (key, expr) = row_kind(r) === :array ?
            (String(r["array_key"]), "replibuild_force::arr<replibuild_force::arr_of<$(r["expr"])>::type>::leaf") :
            row_kind(r) === :list ?
            (String(r["list_key"]), "replibuild_force::own_list<replibuild_force::list_of<$(r["expr"])>::type>::elem") : continue
        FG.text_view_element(key, structs, record_abi) || continue
        push!(candidates, Dict{String,Any}("id" => length(candidates), "key" => _TEXTS_KEY * key, "rank" => r["rank"],
            "expr" => expr, "headers" => copy(r["headers"]), "from" => "the elements of " * String(r["from"]),
            "c_type" => _TEXTS_KEY * key, "ret" => false, "bytes" => nothing, "texts" => true, "text_of" => key))
    end
    return
end

"""
    text_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `text` and `texts` row id: `(version, flags, unit)`, read
off the mangled name of its `replibuild_force::text_facts` instantiation.
"""
function text_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :flags, :unit),NTuple{3,Int}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force10text_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EEEvv\"?\(", line)
        m === nothing && continue
        (id, v...) = Int[parse(Int, c) for c in m.captures]
        out[id] = (version = v[1], flags = v[2], unit = v[3])
    end
    return out
end

# Why a `text` or `texts` row is refused by what the compiler said, or `nothing`; the row
# takes the answer as `text_desc`. The plan's `not_texts` names a type that is none.
function _text_refusal!(plan::AbstractDict, r::AbstractDict, stated)::Union{Nothing,String}
    kind = row_kind(r)
    kind in (:text, :texts) || return nothing
    f = get(stated, Int(r["id"]), nothing)
    is(bits) = f !== nothing && f.version == TEXT_VERSION && f.unit in (1, 2, 4) && (f.flags & bits) == bits
    if is(kind === :text ? TEXT_IS : TEXT_IS | TEXT_VIEW | TEXT_BUILDS)
        r["text_desc"] = Dict{String,Any}("flags" => f.flags, "unit" => f.unit)
        return nothing
    end
    kind === :texts && return NOT_VIEWS
    get(r, "member_only", false) == true ||
        push!(get!(() -> Dict{String,Any}[], plan, "not_texts"), Dict{String,Any}("key" => String(r["text_key"]), "reason" => NOT_TEXT))
    return _only(r, "text_only") ? NOT_TEXT : nothing
end

# What the metadata says of a type that is text: self-contained, as an array's entry is.
function text_entry(r, id::Int, flags::Int)
    d = r["text_desc"]
    return merge!(_type_entry(r, id, flags), Dict{String,Any}(
        "version" => TEXT_VERSION, "unit" => Int(d["unit"]), "view" => (Int(d["flags"]) & TEXT_VIEW) != 0,
        "builds" => (Int(d["flags"]) & TEXT_BUILDS) != 0,
        "make_symbol" => helper("textmake", id), "read_symbol" => helper("textread", id)))
end

# File a `text` or `texts` row's answer; whether there is nothing else to file for it.
function file_text!(texts::AbstractDict, r, id::Int, flags::Int)::Bool
    haskey(r, "text_desc") || return false
    if row_kind(r) === :texts
        texts[String(r["key"])] = Dict{String,Any}("version" => TEXT_VERSION, "unit" => Int(r["text_desc"]["unit"]), "size" => Int(r["size"]),
                                                   "many_symbol" => helper("textmany", id), "scan_symbol" => helper("textscan", id))
        return true
    end
    get(r, "member_only", false) == true || (texts[String(r["text_key"])] = text_entry(r, id, flags))
    return false
end

"""
The metadata's `texts` and `not_texts`, each only where there is one: per key
(`FunctionGen.text_key`) a type the compiler says is text: an entry as in `types`, with
the convention's `version`, `unit`, the size of a character, `view`, `builds`,
`make_symbol` and `read_symbol`. What a `texts` row says goes to the array, the view or
the list it was asked for: its element's (`leaf`, `elem`) `views`: `version`, `unit`,
`size`, `many_symbol` and `scan_symbol`.
"""
function text_metadata!(out::AbstractDict, texts::AbstractDict, plan::AbstractDict)
    for k in sort!(collect(String, keys(texts)))
        _is_texts_key(k) || continue
        entry = pop!(texts, k)
        of = String(chopprefix(k, _TEXTS_KEY))
        for (table, part) in (("arrays", "leaf"), ("element_views", "leaf"), ("lists", "elem"))
            e = get(get(out, table, Dict{String,Any}()), of, nothing)
            e isa AbstractDict && e[part]["size"] == entry["size"] && (e[part]["views"] = entry)
        end
    end
    isempty(texts) || (out["texts"] = texts)
    none = Dict{String,String}(String(n["key"]) => String(n["reason"]) for n in get(plan, "not_texts", Any[])
                               if !haskey(texts, String(n["key"])))
    isempty(none) || (out["not_texts"] =
        Dict{String,Any}[Dict{String,Any}("key" => k, "reason" => none[k]) for k in sort!(collect(keys(none)))])
    return out
end
