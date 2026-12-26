# OwnershipTuples.jl — the ownership unit's rows for a `std::pair` or a `std::tuple` of
# plain data: what the compiler says each element is and where it is.
#
# Included by OwnershipUnit.jl; it is `module OwnershipUnit`. Which types are asked
# about, the block of C++ that asks, and what the metadata files (`ownership.tuples`,
# `not_tuples`). The Julia side is `Runtime/CxxTuples.jl`, the generator's
# `Wrapper/Cpp/TuplesCpp.jl`.
#
# A row states facts and compiles no function. Its key is never a type's
# (`_TUPLE_KEY`): a type that crosses by value keeps the row it has, and nothing here
# changes what a call holds, copies or ends. (A pair or a tuple INSIDE a container is the
# container's part, `OwnershipContainers.jl`.)

"""
What a `tuple` row's facts mean (`TUPLE_PREAMBLE`): the codes' order and what a kind
number says. The unit states it in each row's facts and `RepliBuild.CxxTuples` serves the
numbers it knows (`CxxTuples.SERVED`). Change either and this number changes with it.
"""
const TUPLE_VERSION = 1

const _TUPLE_KEY = "tuple "
_is_tuple_key(key) = startswith(chopprefix(String(key), _MEMBER_KEY), _TUPLE_KEY)

"""
    tuple_key(c_type) -> Union{Nothing,String}

The name a type is filed under in the metadata's `ownership` (its `tuples`) where it MAY
be a pair or a tuple a Julia one stands for: `c_type` names it by value or by one
reference (`&`, `&&`), and the key is its spelling with that reference and the
cv-qualifiers cut. `nothing` for anything else, a pointer to one included.

This only NOMINATES, by the name: a `pair<…>` or a `tuple<…>` in any namespace. Whether
the type IS one, and where which element is, is the build's compiler's answer
(`TUPLE_PREAMBLE`), so a caller acts on the `tuples` entry filed under this key, never on
the key alone. The build asks it which types to put to the compiler and GeneratorCpp which
positions take a Julia pair or tuple, so the two agree.
"""
function tuple_key(c_type::AbstractString)
    occursin(r"\b(?:pair|tuple)<", c_type) || return nothing
    t = FG._strip_top_cv(String(c_type))
    t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : t
    t = FG._strip_top_cv(t)
    (isempty(t) || occursin(r"[*&(\[]", FG._outside_template_args(t))) && return nothing
    any(c -> occursin(r"^(?:pair|tuple)<", c), FG._scope_suffixes(t)) || return nothing
    return String(t)
end

# The scope a full name puts the type in (`std::pair<int, double>`: `std`).
function _tuple_scope(spelled::AbstractString)
    m = match(r"^(?:const\s+)?((?:\w+::)*)(?:pair|tuple)<", strip(spelled))
    return m === nothing ? nothing : String(chopsuffix(m.captures[1], "::"))
end

"""
    _add_tuple_rows!(candidates, skipped, functions, structs, record_abi, demangle, owner_headers,
                     headers_of, named_headers, elsewhere)

One `tuple` row per type a function takes by value or by a reference, returns by value or
by `const&`, or a data member of a library's record is (`tuple_key`), in key order. It is
named by its own name in the scope the demangled signatures spell it in (`std` where none
does and no definition says otherwise). A name used in more than one scope is several types
under one key, and is skipped. One only a member has is marked `member_only`: a call's row
is never lost to the headers it brings (`generate_beside_members`).
"""
function _add_tuple_rows!(candidates, skipped, functions, structs, record_abi, demangle, owner_headers, headers_of,
                          named_headers, elsewhere)
    asked = Dict{String,Dict{String,Any}}()
    note!(key, scope, headers, from; member = false, bytes = nothing) = begin
        a = get!(asked, key) do
            Dict{String,Any}("scopes" => Set{String}(), "headers" => String[], "from" => from, "member" => member, "bytes" => bytes)
        end
        scope === nothing || push!(a["scopes"], scope)
        (member && !a["member"]) || (a["headers"] = unique(vcat(a["headers"], headers)))
        # One inside it that is itself a pair or a tuple of the standard library's.
        inner = match(r"(?:pair|tuple)<(.*)>\s*$"s, key)
        for t in (inner === nothing ? String[] : Compiler._split_depth0_commas(String(inner.captures[1])))
            FG.is_std_pair(strip(t)) || continue
            k = tuple_key(strip(t))
            (k === nothing || endswith(strip(t), "&")) && continue
            note!(String(last(c for c in FG._scope_suffixes(k) if occursin(r"^(?:pair|tuple)<", c))), "std", headers, from; member)
        end
        return
    end
    for f in functions
        (f isa AbstractDict && !Compiler._is_vtable_only(f)) || continue
        mangled = String(get(f, "mangled", ""))
        isempty(mangled) && continue
        params = Any[p for p in get(f, "parameters", Any[]) if p isa AbstractDict &&
                     !(String(get(p, "name", "")) == "this" || get(p, "artificial", false) == true)]
        spelled = nothing
        for (i, p) in enumerate(params)
            key = tuple_key(String(get(p, "c_type", "")))
            key === nothing && continue
            spelled === nothing && (spelled = something(_demangled_parameters(f, demangle), String[]))
            scope = length(spelled) == length(params) ? _tuple_scope(spelled[i]) : nothing
            note!(key, scope, owner_headers(f), "parameter $i of $mangled")
        end
        ret = String(get(get(f, "return_type", Dict()), "c_type", "void"))
        key = tuple_key(ret)
        (key === nothing || !(FG.array_position(ret) in (:value, :const_ref))) && continue
        note!(key, nothing, owner_headers(f), "$mangled returns it")
    end
    for rec in sort!(collect(String, keys(structs)))
        def = structs[rec]
        (def isa AbstractDict && !startswith(rec, "__enum__") && get(def, "toolchain", false) != true &&
         get(def, "kind", "") != "union" && get(def, "conflict", false) != true && !haskey(elsewhere, rec)) || continue
        for m in get(def, "members", Any[])
            (m isa AbstractDict && get(m, "offset", nothing) !== nothing) || continue
            c = String(get(m, "c_type", ""))
            key = tuple_key(c)
            (key === nothing || FG.array_position(c) !== :value) && continue
            scope = get(m, "type_scope", nothing)
            note!(key, scope isa AbstractString ? String(scope) : nothing, headers_of(rec), "member `$(get(m, "name", ""))` of $rec"; member = true)
        end
    end
    for key in sort!(collect(keys(asked)))
        a = asked[key]
        only_member = a["member"] == true
        rkey = (only_member ? _MEMBER_KEY : "") * _TUPLE_KEY * key
        skip!(why) = push!(skipped, Dict{String,Any}("key" => rkey, "reason" => why))
        # Where a definition under the name was read in.
        for c in FG._scope_suffixes(key)
            def = get(structs, c, nothing)
            sc = def isa AbstractDict ? get(def, "scope", nothing) : nothing
            sc isa AbstractString && !isempty(sc) && push!(a["scopes"], String(sc))
        end
        scopes = sort!(collect(a["scopes"]))
        if length(scopes) > 1
            skip!("several C++ types of this library have that name (in $(join(("`$s`" for s in scopes), ", ")))")
            continue
        end
        scope = isempty(scopes) ? "std" : scopes[1]
        spelled = isempty(scope) || startswith(key, scope * "::") ? key : scope * "::" * key
        if !_spellable(spelled)
            skip!("its name cannot be written in a unit")
            continue
        end
        push!(candidates, Dict{String,Any}("id" => length(candidates), "key" => rkey, "rank" => OWN_NAME_RANK, "tuple" => true,
            "tuple_key" => key, "expr" => spelled, "headers" => unique(vcat(a["headers"], named_headers(spelled))),
            "from" => a["from"], "c_type" => key, "ret" => false, "bytes" => _dwarf_bytes(key, key, structs, record_abi)))
        only_member && (last(candidates)["member_only"] = true)
    end
    return
end

"Why a type the build asked about is no pair or tuple a Julia value is taken for (`checked!`)."
const NOT_A_TUPLE = "the build's compiler says it is no pair or tuple of plain data (C++ does not copy one as its bytes, or a value " *
                    "of it made at compile time does not say where each element is)"

"""
The C++ a unit with a `tuple` row (`tuple_key`) adds after the other blocks, and only such
a unit, so that every other unit's text is what it was: the question whether a type is a
pair or a tuple of plain data, and of what, where.

A type is one by what the compiler says of it, never by its name alone: a specialization of
`std::pair`, whose elements are its `first` and `second`; or one `std::tuple_size` counts the
elements of, each of which `get<I>` of a const one gives the address of, none being a
reference. C++ copies one as its bytes and ends none (trivially copy-constructible and
trivially destructible, which is all a call and a write need: `std::pair`'s assignment is
its own, so it is never trivially copyable). Where each element is, is asked of a value the
compiler makes itself: the place of the byte its address is (`tup_offset`). A type that
cannot be made at compile time says nothing, and is none.

`tup_facts<n, version, tup_codes<form, (offset, size, alignment, kind)…>>` states it in its
name: form 1 is a `std::pair`, 2 a tuple, 0 neither; the kinds are `CONTAINER_PREAMBLE`'s.
`tup_types<n, tup_list<T, E…>>` names the type and its elements.
"""
const TUPLE_PREAMBLE = raw"""
// ── A pair or a tuple of plain data: what each element is, and where ───────
// (see OwnershipUnit.TUPLE_PREAMBLE and RepliBuild.CxxTuples; convention 1)
//
// `tup_facts<n, version, codes>` and `tup_types<n, types>` are instantiated so that
// their NAMES state what the compiler found. Nothing here is called.
#include <cstddef>

namespace replibuild_force {

namespace tup_get {                                               // `get<I>`: std's, or the type's own namespace's
using std::get;
template <std::size_t I, class T> constexpr auto at(const T& t) -> decltype(get<I>(t)) { return get<I>(t); }
}  // namespace tup_get

template <class...> struct tup_void { typedef void type; };
template <class T> T&& tup_val();
template <class...> struct tup_list {};
template <unsigned long long...> struct tup_codes {};

template <class T, class = void> struct tup_count { enum : std::size_t { value = 0 }; };
template <class T> struct tup_count<T, typename tup_void<char[std::tuple_size<T>::value + 1]>::type> {
    enum : std::size_t { value = std::tuple_size<T>::value };
};
// Element I of a const one: by `get<I>`, of a `std::pair` by its members.
template <class T> struct tup_part {
    enum : unsigned long long { form = 2 };
    enum : std::size_t { count = tup_count<T>::value };
    template <std::size_t I> static constexpr auto at(const T& t) -> decltype(tup_get::at<I>(t)) { return tup_get::at<I>(t); }
};
template <class A, class B> struct tup_part<std::pair<A, B> > {
    enum : unsigned long long { form = 1 };
    enum : std::size_t { count = 2 };
    template <std::size_t I> static constexpr typename std::enable_if<I == 0, const A&>::type at(const std::pair<A, B>& t) { return t.first; }
    template <std::size_t I> static constexpr typename std::enable_if<I == 1, const B&>::type at(const std::pair<A, B>& t) { return t.second; }
};
// Where it is in the object, asked of a value made at compile time.
template <class T> union tup_box { unsigned char raw[sizeof(T)]; T t; constexpr tup_box() : t() {} };
template <std::size_t I, class T> constexpr std::size_t tup_offset() {
    tup_box<T> b;
    const void* p = static_cast<const void*>(__builtin_addressof(tup_part<T>::template at<I>(b.t)));
    for (std::size_t k = 0; k < sizeof(T); ++k)
        if (static_cast<const void*>(b.raw + k) == p) return k;
    return sizeof(T);
}
template <std::size_t I, class T, class = void> struct tup_refers { enum : bool { value = false }; };
template <std::size_t I, class T> struct tup_refers<I, T, typename tup_void<typename std::tuple_element<I, T>::type>::type> {
    enum : bool { value = std::is_reference<typename std::tuple_element<I, T>::type>::value };
};
template <std::size_t I, class T, class = void> struct tup_elem { enum : bool { value = false }; enum : std::size_t { offset = 0 }; typedef void E; };
template <std::size_t I, class T> struct tup_elem<I, T, typename tup_void<char[tup_offset<I, T>() + 1]>::type> {
    typedef decltype(tup_part<T>::template at<I>(tup_val<const T&>())) ref;
    typedef typename std::remove_cv<typename std::remove_reference<ref>::type>::type E;
    enum : std::size_t { offset = tup_offset<I, T>() };
    enum : bool { value = std::is_lvalue_reference<ref>::value && std::is_object<E>::value && !std::is_array<E>::value &&
                          !tup_refers<I, T>::value && offset + sizeof(E) <= sizeof(T) };
};
// An element's kind: 1 bool, 2 signed integer, 3 unsigned integer, 4 floating point,
// 5 pointer, 8 enum (signed), 9 enum (unsigned), 11 an empty class, 12 class or union,
// 13 plain char, 15 anything else.
template <class E, bool = std::is_enum<E>::value> struct tup_enum_signed { enum : bool { value = false }; };
template <class E> struct tup_enum_signed<E, true> { enum : bool { value = std::is_signed<typename std::underlying_type<E>::type>::value }; };
template <class E> struct tup_kind {
    enum : unsigned long long { value =
        std::is_same<E, bool>::value ? 1ull : std::is_same<E, char>::value ? 13ull :
        std::is_integral<E>::value ? (std::is_signed<E>::value ? 2ull : 3ull) :
        std::is_floating_point<E>::value ? 4ull : std::is_enum<E>::value ? (tup_enum_signed<E>::value ? 8ull : 9ull) :
        std::is_pointer<E>::value ? 5ull : std::is_empty<E>::value ? 11ull :
        (std::is_class<E>::value || std::is_union<E>::value) ? 12ull : 15ull };
};
template <class T> struct tup_none { typedef tup_codes<0> codes; typedef tup_list<T> types; };
template <class T, class X, bool> struct tup_step;
template <class T, std::size_t I, std::size_t N, class Codes, class Types> struct tup_walk;
template <class T, std::size_t N, unsigned long long... C, class... E> struct tup_walk<T, N, N, tup_codes<C...>, tup_list<E...> > {
    typedef tup_codes<C...> codes;
    typedef tup_list<E...> types;
};
template <class T, std::size_t I, std::size_t N, unsigned long long... C, class... E>
struct tup_walk<T, I, N, tup_codes<C...>, tup_list<E...> >
    : tup_step<T, tup_walk<T, I, N, tup_codes<C...>, tup_list<E...> >*, tup_elem<I, T>::value> {};
template <class T, class X> struct tup_step<T, X, false> : tup_none<T> {};
template <class T, std::size_t I, std::size_t N, unsigned long long... C, class... E>
struct tup_step<T, tup_walk<T, I, N, tup_codes<C...>, tup_list<E...> >*, true>
    : tup_walk<T, I + 1, N, tup_codes<C..., tup_elem<I, T>::offset, sizeof(typename tup_elem<I, T>::E), alignof(typename tup_elem<I, T>::E),
                                      tup_kind<typename tup_elem<I, T>::E>::value>, tup_list<E..., typename tup_elem<I, T>::E> > {};

template <class T, bool = std::is_class<T>::value && std::is_copy_constructible<T>::value && std::is_default_constructible<T>::value> struct tup_bytes { enum : bool { value = false }; };
template <class T> struct tup_bytes<T, true> {
    enum : bool { value = std::is_trivially_copy_constructible<T>::value && std::is_trivially_destructible<T>::value };
};
template <class T, bool = tup_bytes<T>::value && tup_part<T>::count != 0> struct tup : tup_none<T> {};
template <class T> struct tup<T, true> : tup_walk<T, 0, tup_part<T>::count, tup_codes<tup_part<T>::form>, tup_list<T> > {};
template <class T> struct tup_of { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };

template <unsigned long long N, unsigned long long Version, class Codes> void tup_facts() {}
template <unsigned long long N, class Types> void tup_types() {}

}  // namespace replibuild_force

#define RB_OWN_TUP(...) replibuild_force::tup_of<__VA_ARGS__>::type
#define RB_OWN_TUPLE_ROW(n, ...) \
    template void replibuild_force::own_facts<n, sizeof(RB_OWN_TUP(__VA_ARGS__)), alignof(RB_OWN_TUP(__VA_ARGS__)), \
                                              replibuild_force::own<RB_OWN_TUP(__VA_ARGS__)>::flags>(); \
    template void replibuild_force::tup_facts<n, 1, replibuild_force::tup<RB_OWN_TUP(__VA_ARGS__)>::codes>(); \
    template void replibuild_force::tup_types<n, replibuild_force::tup<RB_OWN_TUP(__VA_ARGS__)>::types>();
"""

"""
    tuple_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `tuple` row id: `(version, form, elems)`, read off the
mangled names of its `replibuild_force::tup_facts` instantiations; `elems` has `(offset,
size, align, kind)` per element, in the order C++ counts them.
"""
function tuple_facts(ir_path::AbstractString)
    Elem = NamedTuple{(:offset, :size, :align, :kind),NTuple{4,Int}}
    out = Dict{Int,NamedTuple{(:version, :form, :elems),Tuple{Int,Int,Vector{Elem}}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force9tup_factsIL[a-z](\d+)EL[a-z](\d+)ENS_9tup_codesIJ((?:L[a-z]\d+E)*)EEEEEvv\"?\(", line)
        m === nothing && continue
        c = Int[parse(Int, x.captures[1]) for x in eachmatch(r"L[a-z](\d+)E", m.captures[3])]
        (!isempty(c) && (length(c) - 1) % 4 == 0) || continue
        out[parse(Int, m.captures[1])] = (version = parse(Int, m.captures[2]), form = c[1],
                                         elems = Elem[Elem((c[i], c[i+1], c[i+2], c[i+3])) for i in 2:4:length(c)])
    end
    return out
end

"The C++ names each `tuple` row id states, its own and then its elements', read from the demangled name of its `tup_types` (`ctr_types`)."
function tuple_types(ir_path::AbstractString; demangle = Compiler._demangle)
    out = Dict{Int,Vector{String}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force9tup_typesIL[a-z](\d+)E[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        dm = demangle(String(s.captures[1]))
        m = dm === nothing ? nothing : match(r"tup_types<[^,]*, replibuild_force::tup_list<(.*)>\s*>\(\)\s*$"s, String(dm))
        m === nothing && continue
        out[parse(Int, s.captures[2])] = String[String(strip(t)) for t in Compiler._split_depth0_commas(String(m.captures[1]))]
    end
    return out
end

# Whether the elements are the whole object: in the order they lie, each is where its
# alignment puts it after the one before, and the object ends where its own does. A type
# with anything else in it, or whose elements share bytes, is not its elements.
function _elements_fill(elems, size::Int, align::Int)
    at = 0
    for e in sort(elems; by = e -> e.offset)
        cld(at, e.align) * e.align == e.offset || return false
        at = e.offset + e.size
    end
    return cld(at, align) * align == size
end

# Why a `tuple` row is refused, or `nothing` with its answer on the row (`tuple_desc`).
function _tuple_refusal!(r::AbstractDict, stated, named, size::Int, align::Int)::Union{Nothing,String}
    f = get(stated, Int(r["id"]), nothing)
    (f !== nothing && f.version == TUPLE_VERSION && f.form in (1, 2) && !isempty(f.elems)) || return NOT_A_TUPLE
    _elements_fill(f.elems, size, align) || return "it holds something beside its elements, or two of them share bytes"
    t = get(named, Int(r["id"]), nothing)
    name(i) = t !== nothing && length(t) == length(f.elems) + 1 ? t[i] : nothing
    r["tuple_desc"] = Dict{String,Any}("form" => f.form == 1 ? "pair" : "tuple", "type" => name(1),
        "elems" => Any[Dict{String,Any}("offset" => e.offset, "size" => e.size, "align" => e.align, "kind" => e.kind,
                                        "type" => name(i + 1)) for (i, e) in enumerate(f.elems)])
    return nothing
end

"""
    tuple_metadata!(out, plan) -> out

Put the metadata's `tuples` and `not_tuples` into `out`, each only where there is one:
per key (`tuple_key`) a type the compiler says is a pair or a tuple of plain data, with the
convention's `version`, its row's `id`, `size`, `align`, `form` (`pair`, `tuple`), `type`,
its C++ name, and `elems`: per element its `offset`, `size`, `align`, `kind` and `type`,
which GeneratorCpp's `_tuple_plan` reads; and the types asked about that are none, each
with the reason.
"""
function tuple_metadata!(out::AbstractDict, plan::AbstractDict)
    tuples = Dict{String,Any}()
    for r in get(plan, "rows", Any[])
        d = get(r, "tuple_desc", nothing)
        d isa AbstractDict || continue
        tuples[String(r["tuple_key"])] = merge!(Dict{String,Any}("version" => TUPLE_VERSION, "id" => Int(r["id"]), "size" => Int(r["size"]),
                                                                "align" => Int(r["align"]), "from" => String(r["from"])), deepcopy(d))
    end
    isempty(tuples) || (out["tuples"] = tuples)
    none = Dict{String,Any}[]
    for s in get(plan, "skipped", Any[])
        _is_tuple_key(s["key"]) || continue
        key = String(chopprefix(chopprefix(String(s["key"]), _MEMBER_KEY), _TUPLE_KEY))
        (haskey(tuples, key) || any(n -> n["key"] == key, none)) && continue
        push!(none, Dict{String,Any}("key" => key, "reason" => String(s["reason"])))
    end
    isempty(none) || (out["not_tuples"] = sort!(none; by = n -> n["key"]))
    return out
end
