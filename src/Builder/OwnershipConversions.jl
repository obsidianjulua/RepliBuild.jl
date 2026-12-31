# OwnershipConversions.jl — a smart pointer to a class made from one to a class derived
# from it.
#
# Included by OwnershipUnit.jl; it is `module OwnershipUnit`. C++ gives a function that
# takes a `std::shared_ptr<Base>` a `std::shared_ptr<Derived>` by making the one it takes:
# another object, whose stored pointer is moved to the base's part and whose owners are the
# first one's. So the conversion is a function the compiler compiles into the library, one
# per pair of types:
#
#     replibuild_own_conv_<n>(dst, src, take)    build at dst from the one at src, by its
#                                                move when `take` is not 0, else by a copy
#
# Which pairs: a type some parameter takes by value, by `const&` or by `&&` (`conversion_key`)
# against the smart pointers a wrapper can hold, those the library's functions return, alone
# or in a container, or a member's container has, where the metadata's base lists say the one
# class derives from the other, or is it. That is each target against its own family, never
# every type against every other. The name and the base list only nominate: the compiler says
# whether the conversion is an implicit one (`conv_facts`), and a row it says no to, or that
# does not compile, is left out.
#
# `RepliBuild.CxxObjects.converts_from!` is the Julia side.

"What `replibuild_own_conv_<n>` takes and answers, and what its facts mean; `CxxObjects.CONVERSION_VERSION` is the same number."
const CONV_VERSION = 1
const CONV_COPIES = 0x01     # a copy of the source converts: it stays its owner's
const CONV_MOVES  = 0x02     # the source itself does, and is left empty

const _CONV_KEY = "conversion:"          # a conversion's row
const _CONV_TO_KEY = "converted:"        # the row of a type functions take only by reference
_is_conv_key(key) = startswith(String(key), _CONV_KEY) || startswith(String(key), _CONV_TO_KEY)

const NOT_CONVERTED = "the build's compiler says C++ does not convert the one to the other by itself (for a pointer that " *
                      "deletes through the base, one whose destructor is not virtual)"

"The C++ a unit with a conversion's row adds, and only such a unit, like `STRING_PREAMBLE`."
const CONV_PREAMBLE = raw"""
// ── A smart pointer made from another (see OwnershipConversions.jl; convention 1) ──
// `conv<void (F), void (T)>`: whether C++ converts an F to a T implicitly, from a copy
// (1) or from the F itself (2), and the function that does. A T that brings a deleter of
// its own (`std::unique_ptr<Base>` from `std::unique_ptr<Derived>`) would delete the object
// through its own class, which is right only where that class's destructor is virtual.
// `conv_facts<n, version, flags>` is instantiated so that its NAME states the answer.
namespace replibuild_force {

template <class...> struct conv_void { typedef void type; };
template <class S, class = void> struct conv_deleter { typedef void type; };
template <class S> struct conv_deleter<S, typename conv_void<typename S::deleter_type>::type> { typedef typename S::deleter_type type; };
template <class F, class T, bool = std::is_void<typename conv_deleter<T>::type>::value ||
                                   std::is_same<typename conv_deleter<T>::type, typename conv_deleter<F>::type>::value>
struct conv_deletes { enum : bool { value = true }; };
template <class F, class T> struct conv_deletes<F, T, false> {
    enum : bool { value = std::is_same<typename std::remove_cv<typename T::element_type>::type,
                                       typename std::remove_cv<typename F::element_type>::type>::value ||
                          std::has_virtual_destructor<typename T::element_type>::value };
};

template <class F, class T> struct conv_of {
    enum : bool { copies = std::is_convertible<const F&, T>::value && conv_deletes<F, T>::value,
                  moves = std::is_convertible<F&&, T>::value && conv_deletes<F, T>::value };
    static int copy(std::true_type, void* d, void* s) { ::new (d) T(*static_cast<const F*>(s)); return 0; }
    static int copy(std::false_type, void*, void*) { return 2; }
    static int move(std::true_type, void* d, void* s) { ::new (d) T(static_cast<F&&>(*static_cast<F*>(s))); return 0; }
    static int move(std::false_type, void*, void*) { return 2; }
    static int at(void* d, void* s, int take) {
        RB_OWN_TRY {
            return take ? move(std::integral_constant<bool, moves>(), d, s) : copy(std::integral_constant<bool, copies>(), d, s);
        } RB_OWN_CATCH
    }
    enum : unsigned long long { flags = (copies ? 1ull : 0ull) | (moves ? 2ull : 0ull) };
};
template <class C> struct conv;                   // (a parameter's type has no reference and no const)
template <class F, class T> struct conv<void (F, T)>
    : conv_of<typename std::remove_cv<typename std::remove_reference<F>::type>::type,
              typename std::remove_cv<typename std::remove_reference<T>::type>::type> {};

template <unsigned long long N, unsigned long long Version, unsigned long long Flags> void conv_facts() {}

}  // namespace replibuild_force

#define RB_OWN_CONV_ROW(n, ...) \
    template void replibuild_force::conv_facts<n, 1, replibuild_force::conv<void (__VA_ARGS__)>::flags>(); \
    extern "C" { \
    RB_OWN_EXPORT int replibuild_own_conv_##n(void* d, void* s, int take) { \
        return replibuild_force::conv<void (__VA_ARGS__)>::at(d, s, take); } }
"""

# A smart pointer's name without the spaces that separate nothing and without the `std::` a demangled name has and the
# DWARF's leaves out: how two spellings of one are told to be one.
_conv_name(t::AbstractString) = replace(strip(String(t)), r"(?<!\w)\s+|\s+(?!\w)" => "", r"^(?:::)?std::(?:__\w+::)?" => "")

# The class a smart pointer names as its first argument, without `const` and spaces, or `nothing`.
function _smart_class(t::AbstractString)::Union{Nothing,String}
    s = String(strip(t))
    (occursin(SMART_POINTER_NAME, s) && endswith(s, ">")) || return nothing
    args = Compiler._split_depth0_commas(s[nextind(s, findfirst('<', s)):prevind(s, lastindex(s))])
    isempty(args) && return nothing
    c = replace(String(strip(args[1])), r"^(?:const|volatile)\s+" => "", r"\s*\b(?:const|volatile)$" => "")
    (isempty(c) || endswith(c, "*") || endswith(c, "]")) && return nothing
    return replace(c, r"\s+" => "")
end

"""
    conversion_key(c_type) -> Union{Nothing,Tuple{String,Symbol}}

The smart pointer (`SMART_POINTER_NAME`) a parameter of the C type `c_type` takes, and how:
`:value`, `:const_ref` or `:rvalue_ref`, the positions where C++ makes one from another.
`nothing` for any other type, a pointer to one, and a reference the function may write
through. The build nominates by it and GeneratorCpp asks it at every position.
"""
function conversion_key(c_type::AbstractString)::Union{Nothing,Tuple{String,Symbol}}
    how = FG.array_position(c_type)
    how in (:value, :const_ref, :rvalue_ref) || return nothing
    t = FG._strip_top_cv(String(strip(replace(strip(String(c_type)), r"&+$" => ""))))
    _smart_class(t) === nothing && return nothing
    return (String(t), how)
end

# Every smart pointer a C type names, at any depth.
function _smart_spellings(t::AbstractString)::Vector{String}
    out = String[]
    s = String(t)
    for m in eachmatch(r"\b(?:shared_ptr|unique_ptr)<", s)
        depth = 0
        i = m.offset + ncodeunits(m.match) - 1
        while i <= lastindex(s)
            depth += s[i] == '<' ? 1 : s[i] == '>' ? -1 : 0
            depth == 0 && (push!(out, s[m.offset:i]); break)
            i = nextind(s, i)
        end
    end
    return out
end

"""
    _add_conversions!(plan, functions, structs, record_abi, demangle, headers_of_function, named_headers, implemented)

`plan["conversions"]`, where a wrapper could be asked for one: per smart pointer a parameter
takes (`to`, `_conv_name`'s spelling), its `key`, the `row` that ends and copies one, and
`sources`, the smart pointers a wrapper may hold whose class is, or derives from, its own. A
target no function takes by value has no row, and gets one (`convert_only`). `implemented`
are the keys of the smart pointers an object Julia implements is given to.
"""
function _add_conversions!(plan::AbstractDict, functions, structs, record_abi, demangle, headers_of_function, named_headers, implemented)
    # What a wrapper may hold.
    held = Set{String}()
    hold!(t) = foreach(s -> push!(held, _conv_name(s)), _smart_spellings(t))
    for f in functions
        c = String(get(get(f, "return_type", Dict()), "c_type", "void"))
        k = conversion_key(c)
        # (One behind a pointer or a reference is the library's, and is not held.)
        (occursin(r"\b(?:shared_ptr|unique_ptr)<", c) && (k === nothing ? !occursin(SMART_POINTER_NAME, FG._strip_top_cv(c)) : k[2] === :value)) &&
            hold!(c)
    end
    foreach(hold!, implemented)
    for (name, def) in structs
        (def isa AbstractDict && get(def, "toolchain", false) != true) || continue
        for m in get(def, "members", Any[])
            c = m isa AbstractDict ? String(get(m, "c_type", "")) : ""
            (occursin(r"\b(?:shared_ptr|unique_ptr)<", c) && !occursin(SMART_POINTER_NAME, FG._strip_top_cv(c))) && hold!(c)
        end
    end
    isempty(held) && return plan
    # The records by the name a template argument gives them.
    records = Dict{String,String}()
    for k in sort!(collect(String, keys(structs)))
        def = structs[k]
        (def isa AbstractDict && !startswith(k, "__enum__") && get(def, "conflict", false) != true) || continue
        scope = get(def, "scope", nothing)
        full = (scope isa AbstractString && !isempty(scope)) ? string(scope, "::", k) : k
        get!(records, replace(full, r"\s+" => ""), k)
    end
    family = Dict{String,Set{String}}()          # a class => itself and every record it derives from
    families(c) = get!(() -> haskey(records, c) ? _with_bases!(Set{String}(), records[c], structs) : Set{String}(), family, c)
    by_class = Dict{String,Vector{String}}()     # a class => the held smart pointers to it
    foreach(h -> push!(get!(() -> String[], by_class, _smart_class(h)), h), sort!(collect(h for h in held if _smart_class(h) !== nothing)))
    function sources_of(name)
        c = _smart_class(name)
        rec = get(records, c, nothing)
        names = String[]
        for (d, hs) in by_class
            (d == c || (rec !== nothing && rec in families(d))) && append!(names, (h for h in hs if h != name))
        end
        # Nothing gives back what a `std::shared_ptr` shares.
        startswith(name, "unique_ptr<") && filter!(h -> !startswith(h, "shared_ptr<"), names)
        return sort!(names)
    end

    have = Set{String}(String(r["key"]) for r in plan["candidates"])
    out = Dict{String,Any}()
    for f in functions, by_value in (true, false)
        Compiler._is_vtable_only(f) && continue
        params = Any[p for p in get(f, "parameters", Any[]) if p isa AbstractDict]
        (!isempty(params) && String(get(params[1], "name", "")) == "this") && popfirst!(params)
        for (i, p) in enumerate(params)
            c = String(get(p, "c_type", ""))
            k = conversion_key(c)
            (k === nothing || (k[2] === :value) != by_value) && continue
            to = _conv_name(k[1])
            sources = haskey(out, to) ? out[to]["sources"] : sources_of(to)
            isempty(sources) && continue
            row = by_value ? FG.owned_key(c, structs, record_abi) : k[1]
            (row !== nothing && row in have) &&
                (out[to] = Dict{String,Any}("to" => to, "key" => k[1], "row" => String(row), "sources" => sources); continue)
            (by_value || haskey(out, to)) && continue
            # A `const&` binds to one made from a copy: a `std::unique_ptr` has none to give.
            any(s -> startswith(s, "shared_ptr<"), sources) || continue
            dm = get(f, "demangled", nothing)
            dm === nothing && (dm = demangle(String(get(f, "mangled", ""))))
            dm === nothing && continue
            named = replace(String(dm), r"\[abi:[^\]]*\]" => "")
            sp = something(Compiler._method_spelling(named), function_spelling(named), Some(nothing))
            (sp === nothing || length(sp.parameters) != length(params) || !_spellable(sp.parameters[i])) && continue
            spelled = String(strip(replace(_value_spelling(String(sp.parameters[i])), r"\s*&&$" => "")))
            key = _CONV_TO_KEY * k[1]
            push!(plan["candidates"], Dict{String,Any}(
                "id" => length(plan["candidates"]), "key" => key, "rank" => 1, "expr" => spelled,
                "headers" => unique(vcat(headers_of_function(f), named_headers(spelled))),
                "from" => "parameter $i of $(get(f, "mangled", ""))", "c_type" => k[1], "ret" => false,
                "bytes" => _dwarf_bytes(k[1], k[1], structs, record_abi), "convert_only" => true))
            push!(have, key)
            out[to] = Dict{String,Any}("to" => to, "key" => k[1], "row" => key, "sources" => sources)
        end
    end
    isempty(out) || (plan["conversions"] = Any[out[k] for k in sort!(collect(keys(out)))])
    return plan
end

"""
    add_conversion_rows!(rows, wanted) -> Bool

One row per pair of `wanted` (`plan["conversions"]`) both of whose types have a row that
compiled, written with the two rows' own expressions; whether there was any. Asked once,
when every other row is settled.
"""
function add_conversion_rows!(rows::Vector{Dict{String,Any}}, wanted)::Bool
    isempty(wanted) && return false
    best = winners(rows)
    row_of = Dict{String,Any}(String(r["key"]) => r for r in best)
    # The rows by the type they hold: its own before one that is inside a container.
    source = Dict{String,Any}()
    for inside in (false, true), r in best
        (haskey(r, "part_name") == inside && row_kind(r) === :pointer && get(r, "member_only", false) != true) || continue
        get!(source, _conv_name(inside ? String(r["part_name"]) : String(r["key"])), r)
    end
    next = maximum(r -> Int(r["id"]), rows; init = -1) + 1
    added = false
    for w in wanted
        target = get(row_of, String(w["row"]), nothing)
        target === nothing && continue
        for s in w["sources"]
            from = get(source, String(s), nothing)
            (from === nothing || from === target) && continue
            push!(rows, Dict{String,Any}(
                "id" => next, "key" => _CONV_KEY * "$s->$(w["to"])", "conversion" => true, "rank" => OWN_NAME_RANK,
                "expr" => "$(from["expr"]), $(target["expr"])", "headers" => unique(vcat(from["headers"], target["headers"])),
                "from" => "$s where a $(w["to"]) is taken", "c_type" => "", "ret" => false, "bytes" => nothing,
                "conv_from" => String(s), "conv_to" => String(w["to"])))
            next += 1
            added = true
        end
    end
    return added
end

"What the compiled unit states per conversion row id: `(version, flags)`."
function conv_facts(ir_path::AbstractString)
    out = Dict{Int,NamedTuple{(:version, :flags),Tuple{Int,Int}}}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force10conv_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EEEvv\"?\(", line)
        m === nothing || (out[parse(Int, m.captures[1])] = (version = parse(Int, m.captures[2]), flags = parse(Int, m.captures[3])))
    end
    return out
end

"Why the compiler's answer leaves a conversion's row out, or `nothing`; what converts is recorded on it."
function _conversion_refusal!(r::AbstractDict, stated, defined)::Union{Nothing,String}
    f = get(stated, Int(r["id"]), nothing)
    (f === nothing || f.version != CONV_VERSION || !(helper("conv", Int(r["id"])) in defined)) &&
        return "the compiled unit states nothing for it"
    (f.flags & (CONV_COPIES | CONV_MOVES)) == 0 && return NOT_CONVERTED
    r["conv_is"] = f.flags
    return nothing
end

"""
    conversion_metadata!(out, plan) -> out

`conversions`, only where there is one: per smart pointer some parameter takes, by the name
the DWARF gives it, the convention's `version`, an entry as in `types` for the type itself,
and `from`: per smart pointer one is made from, its `type`, the `symbol` that makes it, and
whether a `copy` of it or only the thing itself (`move`) converts. GeneratorCpp's
`_conversion_target` reads it. `not_conversions`: the pairs asked about that are none, with
why.
"""
function conversion_metadata!(out::AbstractDict, plan::AbstractDict)
    rows = get(plan, "rows", Any[])
    table = Dict{String,Any}()
    for w in get(plan, "conversions", Any[])
        at = findfirst(r -> String(r["key"]) == w["row"] && haskey(r, "flags"), rows)
        at === nothing && continue
        from = Any[Dict{String,Any}("type" => String(r["conv_from"]), "symbol" => helper("conv", Int(r["id"])),
                                    "copy" => (Int(r["conv_is"]) & CONV_COPIES) != 0, "move" => (Int(r["conv_is"]) & CONV_MOVES) != 0)
                   for r in rows if haskey(r, "conv_is") && r["conv_to"] == w["to"]]
        isempty(from) && continue
        t = rows[at]
        table[String(w["key"])] = merge!(_type_entry(t, Int(t["id"]), Int(t["flags"])),
                                         Dict{String,Any}("version" => CONV_VERSION, "from" => sort!(from; by = e -> e["type"])))
    end
    isempty(table) || (out["conversions"] = table)
    none = Any[Dict{String,Any}("key" => String(s["key"])[ncodeunits(_CONV_KEY)+1:end], "reason" => String(s["reason"]))
               for s in get(plan, "skipped", Any[]) if startswith(String(s["key"]), _CONV_KEY)]
    isempty(none) || (out["not_conversions"] = sort!(none; by = s -> s["key"]))
    return out
end
