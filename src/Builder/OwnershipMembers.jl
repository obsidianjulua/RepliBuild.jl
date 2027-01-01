# OwnershipMembers.jl — the ownership unit's rows for the members of a library's
# records: a container, a string, a smart pointer or an atomic a record holds by
# value, which a wrapper reads from the live object and writes from a Julia value.
#
# Included by OwnershipUnit.jl; it is `module OwnershipUnit`. Which member types are
# asked about, the one kind of row only a member has (a `cell`: an atomic), the
# functions a member adds to a row, and what the metadata files
# (`ownership.members`). The Julia side is `Runtime/CxxMembers.jl`, the generator's
# `Wrapper/Cpp/MembersCpp.jl`.
#
# A member's type gets the row a parameter of the type would (`array`, `container`,
# `pointer`), nominated by the same functions (`FunctionGen.array_key`,
# `container_key`, `may_point`). A type some function takes or returns has its row
# already, and the member shares it; its answers are filed for the member APART
# (`members.types`), like the rows only a member asks for, so that a member somewhere
# changes nothing about a call.

"""
The convention of what a member adds to the unit (`MEMBER_PREAMBLE`): what `settext`,
`setobj`, `cellload` and `cellstore` take and answer, and what a `cell` row's facts
mean. The unit states it in each `cell` row's facts and the metadata's
`ownership.members` for all of it; `RepliBuild.CxxMembers` serves the numbers it knows
(`CxxMembers.SERVED`). Change any of those and this number changes with it.
"""
const MEMBER_VERSION = 1

# What the key of a row only a member asks for begins with, so that it is never a
# type's key: no position is changed by it, and why one could not be described is
# the metadata's `members.skipped`, never its `skipped`.
const _MEMBER_KEY = "member "
_is_member_key(key) = startswith(String(key), _MEMBER_KEY)

"The functions a `cell` row compiles, in place of the ones every other row has: nothing holds, ends or copies an atomic."
const CELL_HELPERS = ("cellload", "cellstore")

"Why a type the build asked about is no cell (`checked!`)."
const NOT_A_CELL = "the build's compiler says it is none: `load()` of one gives no plain data that `store(v)` takes"
const NOT_A_POINTER = "the build's compiler says it points at no object of a class (`operator->` or `get()` of one)"

# A member function by its name in a linkage name, ABI tags allowed, whatever it takes.
const _CELL_LOAD = r"4load(?:B\d+[A-Za-z0-9_]+)*E"
const _CELL_STORE = r"5store(?:B\d+[A-Za-z0-9_]+)*E"

"""
    member_kind(c_type, record_abi; nontrivial, demangle) -> nothing | (kind, key)

What a data member of C type `c_type` MAY be, held by value, that a wrapper reads and
writes as a Julia value and not as bytes: `:text` (a `std::basic_string<char, …>` whose
layout the build recorded), `:chars` (text of another kind, `FunctionGen.std_text_key`: a wide
string, a path), `:view` (a view of characters, `FunctionGen.text_view_key`,
which is read and not written), `:array` (`FunctionGen.array_key`), `:cell` (an `atomic<…>`
by name, or a class that declares `load` and `store`), `:container`
(`FunctionGen.container_key`), `:pointer` (`may_point`) or, for one C++ copies as its bytes, `:fixed`
(`FunctionGen.fixed_array_key`: a `std::array`, whose field is the wrapper's struct of it; the
build says which tuple that struct is); and the key its answers are
filed under in `ownership.members`: its spelling with the cv-qualifiers cut. `nothing`
for anything else, a pointer, a reference and an array of one included. The build asks
it which types to put to the compiler and GeneratorCpp which members have an answer.

A smart pointer that is a member owns what it points at, so C++ does not copy it as its
bytes (`nontrivial`, the member's fact in the metadata), and it cannot be stepped
(`operator++`): an iterator has an `operator->` too, and asked for its object at the
end of a range it may end the process. Neither is asked of the standard ones.
"""
function member_kind(c_type::AbstractString, record_abi; nontrivial::Bool = true, demangle = Compiler._demangle)
    t = FG._strip_top_cv(String(c_type))
    (isempty(t) || occursin(r"[*&(\[]", FG._outside_template_args(t))) && return nothing
    cands = FG._scope_suffixes(t)
    for c in cands
        startswith(c, "basic_string<") || continue
        entry = get(record_abi, c, nothing)
        FG.std_text_key(t, _NO_STRUCTS, record_abi) === nothing || return (:chars, String(t))
        return startswith(c, "basic_string<char,") && entry isa AbstractDict &&
               get(entry, "string_layout", nothing) isa AbstractDict ? (:text, String(t)) : nothing
    end
    FG.std_text_key(t, _NO_STRUCTS, record_abi) === nothing || return (:chars, String(t))
    # (A view owns nothing, so C++ copies it as its bytes.)
    nontrivial || FG.text_view_key(t, _NO_STRUCTS, record_abi) === nothing || return (:view, String(t))
    FG.array_key(t) === nothing || return (:array, String(t))
    nontrivial || FG.fixed_array_key(t) === nothing || return (:fixed, String(t))
    any(c -> startswith(c, "atomic<") || _declares_cell(get(record_abi, c, nothing)), cands) && return (:cell, String(t))
    if may_point(t, record_abi; demangle)
        owns = any(c -> occursin(SMART_POINTER_NAME, c), cands) || (nontrivial && !any(c -> _declares_step(get(record_abi, c, nothing)), cands))
        return owns ? (:pointer, String(t)) : nothing
    end
    FG.container_key(t, record_abi) === nothing || return (:container, String(t))
    return nothing
end

const _NO_STRUCTS = Dict{String,Any}()
_declares_step(entry) = entry isa AbstractDict &&
    any(r -> r isa AbstractDict && occursin(r"ppE[vi]$", String(get(r, "symbol", ""))), get(entry, "methods", Any[]))
function _declares_cell(entry)
    entry isa AbstractDict || return false
    syms = String[String(get(r, "symbol", "")) for r in get(entry, "methods", Any[])
                  if r isa AbstractDict && String(get(r, "accessibility", "public")) == "public" && get(r, "deleted", false) != true]
    return any(s -> occursin(_CELL_LOAD, s), syms) && any(s -> occursin(_CELL_STORE, s), syms)
end

"What a member adds to its row, beside the functions of the row's kind: `:text`, a function that sets the string; `:object`, one that move-assigns an object; `nothing` (a container has its own, and the rest are not assigned)."
row_sets(r) = get(r, "member", false) != true ? nothing :
              get(r, "member_text", false) == true ? :text :
              row_kind(r) in (:array, :text) ? :object : nothing

"""
    _add_member_rows!(candidates, skipped, structs, record_abi, demangle, headers_of,
                      named_headers, elsewhere)

One row per type a data member of a library's record has that a wrapper reads and
writes as a value (`member_kind`), once per type however many members have it. A type
that has rows already keeps them, marked `member`: they compile one function more
(`row_sets`), and no candidate is added. Any other gets one row, `member_only`, named
by its own name under the scope the member's type was read in, with the headers of the
records that hold it.

Passed over: a record of a toolchain header, a union (which member is alive is not
known), a name several types share (`conflict`), and a record `elsewhere` has, a
library this one links that defines it (the wrapper imports it from there). No other
record is left out: one that is never returned is still reached through a path or a
pointer. Two C++ types under one name (a library's own `vector<int, …>` beside the
standard one) are told apart by scope: the standard one is asked about, the other is
skipped with why.
"""
function _add_member_rows!(candidates, skipped, structs, record_abi, demangle, headers_of, named_headers, elsewhere)
    memo = Dict{Tuple{String,Bool},Any}()
    found = Dict{Tuple{String,String},Dict{String,Any}}()          # (key, scope) => what is known of it
    unknown = Set{String}()                                        # keys whose scope no member states
    for rec in sort!(collect(String, keys(structs)))
        def = structs[rec]
        (def isa AbstractDict && !startswith(rec, "__enum__") && get(def, "toolchain", false) != true &&
         get(def, "kind", "") != "union" && get(def, "conflict", false) != true && !haskey(elsewhere, rec)) || continue
        for m in get(def, "members", Any[])
            (m isa AbstractDict && get(m, "offset", nothing) !== nothing && !haskey(m, "bit_size") &&
             get(m, "readonly", nothing) != "reference") || continue
            c = String(get(m, "c_type", ""))
            nontrivial = get(m, "nontrivial", false) == true
            k = get!(() -> member_kind(c, record_abi; nontrivial, demangle), memo, (c, nontrivial))
            k === nothing && continue
            (kind, key) = k
            scope = get(m, "type_scope", nothing)
            if scope === nothing
                named = own_name(key, key, structs, record_abi)
                named === nothing && (push!(unknown, key); continue)
                scope = named[1] == key ? "" : chop(named[1]; tail = length(key) + 2)
            end
            e = get!(found, (key, String(scope))) do
                Dict{String,Any}("kind" => kind, "holders" => String[], "from" => "member `$(get(m, "name", ""))` of $rec",
                                 "bytes" => (n = FG._parse_num(get(m, "size", nothing)); n === nothing || n <= 0 ? nothing : Int(n)))
            end
            rec in e["holders"] || push!(e["holders"], rec)
        end
    end
    skip!(key, why) = push!(skipped, Dict{String,Any}("key" => _MEMBER_KEY * key, "reason" => why))
    asked = Set{String}()
    # The standard type of a name first.
    for (key, scope) in sort!(collect(keys(found)); by = ks -> (ks[1], !startswith(ks[2], "std"), ks[2]))
        e = found[(key, scope)]
        if key in asked
            any(s -> s["key"] == _MEMBER_KEY * key, skipped) ||
                skip!(key, "several C++ types of this library have that name; the one in `$scope` is not asked about")
            continue
        end
        push!(asked, key)
        shared = _rows_of_type(candidates, e["kind"], key, scope, structs, record_abi)
        for r in shared
            r["member"] = true
            r["member_key"] = key
            r["member_scope"] = scope
            e["kind"] === :text && (r["member_text"] = true)
        end
        isempty(shared) || continue
        spelled = isempty(scope) ? key : scope * "::" * key
        if !_spellable(spelled)
            skip!(key, "its name cannot be written in a unit (a local or unnamed type)")
            continue
        end
        # The record's own header declares what its members name; the standard
        # headers are named only where there is none, since a header a unit
        # includes can reach the library's debug information.
        hs = String[]
        for h in e["holders"]
            hs = unique(vcat(hs, headers_of(h)))
            length(hs) >= 3 && break
        end
        isempty(hs) && (hs = named_headers(spelled))
        r = Dict{String,Any}("id" => length(candidates), "key" => _MEMBER_KEY * key, "rank" => OWN_NAME_RANK,
                             "expr" => spelled, "headers" => hs, "from" => e["from"], "c_type" => key, "ret" => false,
                             "bytes" => e["bytes"], "member" => true, "member_only" => true, "member_key" => key,
                             "member_scope" => scope)
        if e["kind"] === :array
            r["array"] = r["array_only"] = true
            r["array_key"] = r["key"]
            occursin(r"\barray<", key) && (r["leaf_fixed"] = true)
        elseif e["kind"] === :container
            r["container"] = r["container_only"] = true
            r["container_key"] = r["key"]
        elseif e["kind"] === :view
            r["view"] = r["view_only"] = true
        elseif e["kind"] === :chars
            _mark_text!(r, r["key"], true)
        elseif e["kind"] === :fixed
            r["fixed"] = r["fixed_only"] = true
            r["fixed_key"] = r["key"]
        elseif e["kind"] === :text
            r["seen"] = r["member_text"] = true
        else
            r[String(e["kind"])] = true                            # `cell`, `pointer`
        end
        push!(candidates, r)
    end
    for key in sort!(collect(setdiff(unknown, asked)))
        skip!(key, "the scope its definition was read in is not known")
    end
    return
end

# The rows a function's parameter or return gave the type `key` in `scope`.
function _rows_of_type(candidates, kind::Symbol, key::AbstractString, scope::AbstractString, structs, record_abi)
    for c in FG._scope_suffixes(key)
        facts = get(record_abi, c, nothing)
        facts isa AbstractDict || continue
        get(facts, "scope_ambiguous", false) == true && return Any[]
        sc = get(facts, "scope", nothing)
        (sc isa AbstractString && sc != scope) && return Any[]
        break
    end
    names = (String(key), something(FG.owned_key(String(key), structs, record_abi), String(key)),
             something(FG.text_view_key(String(key), structs, record_abi), String(key)))
    return Any[r for r in candidates if get(r, "member_only", false) != true &&
               (kind === :array ? row_kind(r) === :array && get(r, "array_key", nothing) == key :
                kind === :container ? row_kind(r) === :container && get(r, "container_key", nothing) == key :
                kind === :chars ? row_kind(r) === :text && String(r["key"]) in names :
                kind === :fixed ? row_kind(r) === :fixed && get(r, "fixed_key", nothing) == key :
                kind === :pointer ? row_kind(r) === :pointer && String(r["key"]) in names :
                kind === :view ? row_kind(r) === :view && String(r["key"]) in names :
                kind === :text ? row_kind(r) in (:string, :plain) && String(r["key"]) in names : false)]
end

"""
The C++ a unit with a member's row adds after the other blocks, and only such a unit:
the question whether a type is a cell and of what, the functions that read and write
one, set a string and assign an object, and the lines that compile them.

    int replibuild_own_cellload_<n>(o, out)     copy `o->load()` to out
    int replibuild_own_cellstore_<n>(o, in)     `o->store(*in)`
    int replibuild_own_settext_<n>(o, p, len)   `o->assign(p, len)`
    int replibuild_own_setobj_<n>(to, from)     move-assign from over to; `from` is still
                                                the caller's to end

0: done; 1: it threw, and the member is what C++ left (a string's `assign` leaves it
as it was); 2: the type has no such assignment.

A cell is known by what it has, never by its name: `load()` of a const one gives a
value of a trivially copyable type, and `store(v)` takes one (`std::atomic<T>`, a
library's own). `cell_facts<n, version, size, align, kind>` states it in its name
(size 0: none; the kind numbers are `ctr_scalar`'s) and `cell_type<n, E>` which type
the value is.

`RB_OWN_SEEN_ROW` is a row that compiles nothing but the facts every row states: a
type only a member has is not held, ended or copied by a wrapper. `RB_OWN_SETTEXT_ROW`
and `RB_OWN_SETOBJ_ROW` are written on a line of their own beside a type's row, whose
number they carry.
"""
const MEMBER_PREAMBLE = raw"""
// ── A member of an object, read and written where it is ─────────────────────
// (see OwnershipUnit.MEMBER_PREAMBLE and RepliBuild.CxxMembers; convention 1)
#include <cstddef>

namespace replibuild_force {

template <class...> struct mem_void { typedef void type; };
template <class T> T&& mem_val();
template <class T> struct mem_of { typedef typename std::remove_cv<typename std::remove_reference<T>::type>::type type; };

template <class E, bool = std::is_enum<E>::value> struct mem_signed { enum : bool { value = std::is_signed<E>::value }; };
template <class E> struct mem_signed<E, true> { enum : bool { value = std::is_signed<typename std::underlying_type<E>::type>::value }; };
template <class E, bool = std::is_object<E>::value> struct mem_plain { enum : unsigned long long { value = 0, size = 0, align = 0, kind = 0 }; };
template <class E> struct mem_plain<E, true> {
    enum : unsigned long long {
        value = std::is_trivially_copyable<E>::value && std::is_trivially_destructible<E>::value && !std::is_array<E>::value ? 1ull : 0ull,
        size = value ? sizeof(E) : 0, align = value ? alignof(E) : 0,
        kind = std::is_same<E, bool>::value ? 1ull : std::is_same<E, char>::value ? 13ull :
               std::is_integral<E>::value ? (mem_signed<E>::value ? 2ull : 3ull) :
               std::is_floating_point<E>::value ? 4ull : std::is_enum<E>::value ? (mem_signed<E>::value ? 8ull : 9ull) :
               std::is_pointer<E>::value ? 5ull : std::is_empty<E>::value ? 11ull :
               (std::is_class<E>::value || std::is_union<E>::value) ? 12ull : 15ull
    };
};
template <class T, class = void> struct cell_loads { typedef void E; };
template <class T> struct cell_loads<T, typename mem_void<decltype(mem_val<const T&>().load())>::type> {
    typedef typename std::decay<decltype(mem_val<const T&>().load())>::type E;
};
template <class T, class E, class = void> struct cell_stores { enum : bool { value = false }; };
template <class T, class E> struct cell_stores<T, E, typename mem_void<decltype(mem_val<T&>().store(mem_val<const E&>()))>::type> {
    enum : bool { value = true };
};
template <class T, class E = typename cell_loads<T>::E, bool = mem_plain<E>::value && cell_stores<T, E>::value> struct cell {
    typedef void type;
    enum : unsigned long long { size = 0, align = 0, kind = 0 };
    static int load(const void*, void*) { return 2; }
    static int store(void*, const void*) { return 2; }
};
template <class T, class E> struct cell<T, E, true> {
    typedef E type;
    enum : unsigned long long { size = mem_plain<E>::size, align = mem_plain<E>::align, kind = mem_plain<E>::kind };
    static int load(const void* o, void* out) { ::new (out) E(static_cast<const T*>(o)->load()); return 0; }
    static int store(void* o, const void* in) { static_cast<T*>(o)->store(*static_cast<const E*>(in)); return 0; }
};
template <unsigned long long N, unsigned long long Version, unsigned long long Size, unsigned long long Align, unsigned long long Kind>
void cell_facts() {}
template <unsigned long long N, class E> void cell_type() {}

template <class T, bool = std::is_move_assignable<T>::value> struct mem_assign { static int at(void*, void*) { return 2; } };
template <class T> struct mem_assign<T, true> {
    static int at(void* to, void* from) { *static_cast<T*>(to) = static_cast<T&&>(*static_cast<T*>(from)); return 0; }
};

}  // namespace replibuild_force

#define RB_OWN_MEM(...) replibuild_force::mem_of<__VA_ARGS__>::type
#define RB_OWN_SEEN_ROW(n, ...) \
    template void replibuild_force::own_facts<n, sizeof(RB_OWN_MEM(__VA_ARGS__)), alignof(RB_OWN_MEM(__VA_ARGS__)), \
                                              replibuild_force::own<__VA_ARGS__>::flags>();
#define RB_OWN_CELL_ROW(n, ...) \
    RB_OWN_SEEN_ROW(n, __VA_ARGS__) \
    template void replibuild_force::cell_facts<n, 1, replibuild_force::cell<RB_OWN_MEM(__VA_ARGS__)>::size, \
        replibuild_force::cell<RB_OWN_MEM(__VA_ARGS__)>::align, replibuild_force::cell<RB_OWN_MEM(__VA_ARGS__)>::kind>(); \
    template void replibuild_force::cell_type<n, replibuild_force::cell<RB_OWN_MEM(__VA_ARGS__)>::type>(); \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_cellload_##n(const void* o, void* out) { \
        RB_OWN_TRY { return replibuild_force::cell<RB_OWN_MEM(__VA_ARGS__)>::load(o, out); } RB_OWN_CATCH } \
    RB_OWN_EXPORT int replibuild_own_cellstore_##n(void* o, const void* in) { \
        RB_OWN_TRY { return replibuild_force::cell<RB_OWN_MEM(__VA_ARGS__)>::store(o, in); } RB_OWN_CATCH } }
#define RB_OWN_SETTEXT_ROW(n, ...) \
    extern "C" { RB_OWN_EXPORT int replibuild_own_settext_##n(void* o, const char* p, std::size_t len) { \
        RB_OWN_TRY { static_cast<RB_OWN_MEM(__VA_ARGS__)*>(o)->assign(p, len); return 0; } RB_OWN_CATCH } }
#define RB_OWN_SETOBJ_ROW(n, ...) \
    extern "C" { RB_OWN_EXPORT int replibuild_own_setobj_##n(void* to, void* from) { \
        RB_OWN_TRY { return replibuild_force::mem_assign<RB_OWN_MEM(__VA_ARGS__)>::at(to, from); } RB_OWN_CATCH } }
"""

"""
The line of a smart pointer only a member has: what it points at and the function
that reads the pointer (`PTR_PREAMBLE`), and nothing that ends or copies one. A
`std::unique_ptr` to a class the headers only declare (a pimpl) has no destructor to
compile there, and is read all the same.
"""
const MEMBER_PTR_ROW = raw"""
#define RB_OWN_PTR_SEEN_ROW(n, ...) \
    RB_OWN_SEEN_ROW(n, __VA_ARGS__) \
    template void replibuild_force::ptr_facts<n, replibuild_force::own_ptr<__VA_ARGS__>::flags>(); \
    template void replibuild_force::ptr_type<n, replibuild_force::own_ptr<__VA_ARGS__>::pointee>(); \
    extern "C" { \
    RB_OWN_EXPORT void* replibuild_own_ptr_##n(void* o) { return replibuild_force::own_ptr<__VA_ARGS__>::at(o); } }
"""

"""
    cell_facts(ir_path) -> Dict{Int,NamedTuple}

What the compiled unit states per `cell` row id: `(version, size, align, kind)` of the
value, read off the mangled name of its `replibuild_force::cell_facts` instantiation.
"""
function cell_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :size, :align, :kind),NTuple{4,Int}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force10cell_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EEEvv\"?\(", line)
        m === nothing && continue
        (id, v...) = Int[parse(Int, c) for c in m.captures]
        out[id] = (version = v[1], size = v[2], align = v[3], kind = v[4])
    end
    return out
end

"The C++ name of the value each `cell` row id has, read from the demangled name of its `cell_type<n, E>` (`ptr_types`)."
function cell_types(ir_path::AbstractString; demangle = Compiler._demangle)
    out = Dict{Int,String}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        s = match(r"@\"?(_ZN16replibuild_force9cell_typeIL[a-z](\d+)E[^\"\s(]+)\"?\(", line)
        s === nothing && continue
        dm = demangle(String(s.captures[1]))
        m = dm === nothing ? nothing : match(r"cell_type<[^,]*,\s*(.*)>\(\)\s*$"s, String(dm))
        (m === nothing || m.captures[1] == "void") && continue
        out[parse(Int, s.captures[2])] = String(strip(m.captures[1]))
    end
    return out
end

"""
Why a row only a member asks for is refused by what the compiler said (`checked!`), or
`nothing`; a `cell` row takes the answer as `cell_desc`.
"""
function _member_refusal!(r::AbstractDict, stated, named)::Union{Nothing,String}
    if row_kind(r) === :cell
        f = get(stated, Int(r["id"]), nothing)
        (f !== nothing && f.version == MEMBER_VERSION && f.size > 0) || return NOT_A_CELL
        r["cell_desc"] = Dict{String,Any}("size" => f.size, "align" => f.align, "kind" => f.kind,
                                          "type" => get(named, Int(r["id"]), nothing))
    elseif row_kind(r) === :pointer && get(r, "member_only", false) == true
        haskey(r, "ptr") || return NOT_A_POINTER
    end
    return nothing
end

"""
    file_member!(types, r, id, flags, arrays) -> Bool

Put what the unit answered for a member's row into the metadata's `members.types`,
under the type's own key: `how` (`text`, `chars`, `view`, `array`, `container`, `cell`, `pointer`, `fixed`), the
`scope` the type was read in, the entry a parameter of the type would have (`arrays`,
`containers`, `fixed_arrays`, the smart pointer's `pointee`), and the function that writes one
(`set_symbol`). Answers whether the row was only a member's, and is filed nowhere else.
"""
function file_member!(types::AbstractDict, r, id::Int, flags::Int, arrays::AbstractDict)::Bool
    get(r, "member", false) == true || return false
    only = get(r, "member_only", false) == true
    sets = row_sets(r)
    e = nothing
    how = ""
    if haskey(r, "ctr_desc")
        (how, e) = ("container", container_entry(r, id, flags))
    elseif haskey(r, "arr")
        (how, e) = ("array", deepcopy(arrays[String(r["array_key"])]))
        only && delete!(arrays, String(r["array_key"]))
        e["set_symbol"] = helper("setobj", id)
    elseif haskey(r, "text_desc")
        (how, e) = ("chars", text_entry(r, id, flags))
        e["set_symbol"] = helper("setobj", id)
    elseif haskey(r, "cell_desc")
        (how, e) = ("cell", Dict{String,Any}("value" => deepcopy(r["cell_desc"]), "load_symbol" => helper("cellload", id),
                                             "set_symbol" => helper("cellstore", id)))
    elseif only && row_kind(r) === :fixed && haskey(r, "fixed_desc")
        (how, e) = ("fixed", merge!(Dict{String,Any}("version" => FIXED_VERSION), deepcopy(r["fixed_desc"])))
    elseif haskey(r, "ptr")
        (how, e) = ("pointer", _pointee!(Dict{String,Any}(), r, id))
    elseif get(r, "view_is", false) == true
        (how, e) = ("view", Dict{String,Any}("version" => VIEW_VERSION, "read_symbol" => helper("viewread", id)))
    elseif sets === :text
        (how, e) = ("text", Dict{String,Any}("set_symbol" => helper("settext", id)))
    end
    if e !== nothing
        e["how"] = how
        e["scope"] = String(r["member_scope"])
        e["size"] = Int(r["size"])
        e["align"] = Int(r["align"])
        types[String(r["member_key"])] = e
    end
    return only
end

# What a type no function names is skipped with when its row cost the others theirs.
const _MEMBER_COST = "the ownership unit was compiled without the types only a member has: with them "

"Whether the plan `generate` was given has rows only a member asks for."
_has_member_rows(plan::AbstractDict) = any(r -> get(r, "member_only", false) == true, get(plan, "candidates", Any[]))

"""
    without_members(plan, why) -> Dict

`plan` with no row only a member asks for, and no function a member adds to another's:
what the calls alone ask. Every type only a member has is skipped, with `why`.
"""
function without_members(plan::AbstractDict, why::AbstractString)
    out = Dict{String,Any}(plan)
    rows = Dict{String,Any}[Dict{String,Any}(r) for r in get(plan, "candidates", Any[])]
    gone = sort!(unique(String[String(r["key"]) for r in rows if get(r, "member_only", false) == true]))
    filter!(r -> get(r, "member_only", false) != true, rows)
    foreach(r -> delete!(r, "member"), rows)
    out["candidates"] = rows
    out["skipped"] = vcat(Any[s for s in get(plan, "skipped", Any[])],
                          Any[Dict{String,Any}("key" => k, "reason" => _MEMBER_COST * why) for k in gone])
    return out
end

"""
    generate_beside_members(config, cpp_files, plan; kwargs...) -> (cpp_files, plan)

`generate`, where a member costs no call its row. A member's row brings the headers of the
records that hold it, and two headers of a library may each compile and not together (two
source files, each with a `struct` of one name): the unit then loses rows that were fine, or
all of them. Where a type a call named was lost to what the include block did or did not
declare (`_LOST_TO_HEADERS`), the unit is asked again with what the calls ask alone, and that
one is kept when it loses fewer.
"""
function generate_beside_members(config, cpp_files::Vector{String}, plan::AbstractDict; kwargs...)
    made = generate(config, cpp_files, plan; kwargs...)
    _has_member_rows(plan) || return made
    before = Set{String}(String(s["key"]) for s in get(plan, "skipped", Any[]))
    lost(p) = Any[s for s in p["skipped"] if !(String(s["key"]) in before) && !_is_member_key(s["key"])]
    blamed = Any[s for s in lost(made[2]) if occursin(_LOST_TO_HEADERS, String(s["reason"]))]
    isempty(blamed) && return made
    path = Compiler._own_unit_path(config)
    text = isfile(path) ? read(path, String) : nothing
    alone = generate(config, cpp_files, without_members(plan, String(first(blamed)["reason"])); kwargs...)
    length(lost(alone[2])) < length(lost(made[2])) && return alone
    text === nothing ? rm(path; force = true) : Compiler._write_if_changed(path, text)
    return made
end
const _LOST_TO_HEADERS = r"the unit did not compile|its header does not compile|the unit would define|undeclared|unknown type name|no (?:member|type|template) named|redefinition|incomplete type|ambiguous"

"The metadata's `ownership.members`: the convention, `types` and why the rest have no answer; `nothing` where no member was asked about."
function members_metadata(types::AbstractDict, plan::AbstractDict)
    skipped = Dict{String,Any}[]
    for s in get(plan, "skipped", Any[])
        (_is_member_key(s["key"]) && !_is_tuple_key(s["key"])) || continue
        key = String(chopprefix(String(s["key"]), _MEMBER_KEY))
        (haskey(types, key) || any(x -> x["key"] == key, skipped)) && continue
        push!(skipped, Dict{String,Any}("key" => key, "reason" => String(s["reason"])))
    end
    sort!(skipped; by = s -> s["key"])
    (isempty(types) && isempty(skipped)) && return nothing
    return Dict{String,Any}("version" => MEMBER_VERSION, "types" => types, "skipped" => skipped)
end
