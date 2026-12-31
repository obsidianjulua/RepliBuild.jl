# OverrideUnit.jl — a C++ class's virtual functions implemented in Julia: the
# build's part (docs/updates/JULIA_VIRTUAL_OVERRIDES.md).
#
# A library that calls back through an object (a listener, a sink, an
# allocator) takes a pointer to a class of its own and calls its virtual
# functions. In C++ the user derives from the class. A Julia user cannot, so
# the build does: for every class of the library's surface with a virtual
# member function a subclass may override, one generated unit
# (`replibuild_over.cpp`) defines
#
#   * a subclass `dir_<n>`, whose overrides each call the C function pointer the
#     object holds for them, or the base's own version where it holds none;
#   * `replibuild_over::m<id>(slots, context, args...)` per constructor of the
#     base, and per call its default arguments allow: `new dir_<n>(args...)`,
#     answered as a pointer to the base;
#   * `replibuild_over_end_<n>(p)`, C++ `delete` for such an object;
#   * `replibuild_over::b<id>(object, args...)` per function that is not pure:
#     the class's own version, whatever Julia gave;
#   * `replibuild_over_smart_<n>_<q>(dst, p)` per `std::shared_ptr` or
#     `std::unique_ptr` the library takes to the class or one of its bases: the
#     smart pointer, owning the object at `p` from then on.
#
# Which classes, which functions and what each call carries is the compiler's
# answer. The library's own compiler lays out the object and its vtable, so
# nothing here or at run time knows either. How the C function is called (the
# holder and the number of a thrown Julia error in front of the arguments, a
# reference to a const scalar as its value, text lent and taken) is the
# `std::function` unit's convention, word for word: the unit includes
# `OwnershipUnit.FN_PREAMBLE` and calls through its helpers.
#
# A class that is refused is refused by name, with the compiler's reason, and
# so is a function: one that is not pure and cannot be carried keeps the base's
# behaviour, and one that is pure costs the class.
#
# The unit is written beside the forced unit (step 4b) and linked in the same
# relink. `RepliBuild.CxxOverrides` is the run-time half and
# `Wrapper/Cpp/VirtualOverrides.jl` the generator's.

module OverrideUnit

import ..Compiler
import ..CxxFunctions
import ..OwnershipUnit

"""
What the unit's functions and `RepliBuild.CxxOverrides` agree on: the order and
layout of the slots, what `m<id>` takes, and the C call's own convention
(`OwnershipUnit.FN_VERSION`, which this number stands for too: a change there
is a change here). Written to the metadata; the generator refuses another.
"""
const VERSION = 1

const NAMESPACE = "replibuild_over"
const END_PREFIX = "replibuild_over_end_"

# What a method row's `flags` say, and a class row's.
const THROWS = 0x01        # a C++ exception may leave the function
const ENDS_ANY = 0x01      # `replibuild_over_end_<n>` ends any object of the class, not only one made here

"The unit's path under the build cache."
unit_path(config) = joinpath(Compiler.get_cache_path(config), "replibuild_over.cpp")

"The name a function that makes an object implemented in Julia is known by (RepliBuild's own, `_rb_`)."
function_name(class::AbstractString) = "_rb_over_" * replace(String(class), r"[^A-Za-z0-9_]" => "_")

"""
The C++ a unit with a smart pointer row adds after the preamble, and only such
a unit. A `std::shared_ptr` is given the object as the class it was made as and
a deleter that ends it as `replibuild_over_end_<n>` does, so it may point to a
base with no virtual destructor. A `std::unique_ptr` deletes through its own
pointer, which is right only where that class's destructor is virtual.
`make` answers 0 when `d` holds the smart pointer; on 1 building it threw, and
C++ has deleted the object.
"""
const SMART_PREAMBLE = raw"""
#include <memory>
namespace replibuild_force {
template <class X, class D, bool Any> struct over_delete {
    RB_OVER_ND void operator()(X* p) const { over_end<X, D, Any>::go(p); }
};
template <class S, class X, class D, bool Any> struct over_smart;
template <class B, class X, class D, bool Any> struct over_smart<std::shared_ptr<B>, X, D, Any> {
    RB_OVER_ND static int make(void* d, X* p) {
        RB_FN_TRY { ::new (d) std::shared_ptr<B>(p, over_delete<X, D, Any>()); return 0; } RB_FN_CATCH_ALL
    }
};
template <class B, class X, class D, bool Any> struct over_smart<std::unique_ptr<B>, X, D, Any> {
    static_assert(std::has_virtual_destructor<B>::value,
                  "a std::unique_ptr would delete the object through a class whose destructor is not virtual");
    RB_OVER_ND static int make(void* d, X* p) { ::new (d) std::unique_ptr<B>(p); return 0; }
};
}  // namespace replibuild_force
"""

const PREAMBLE = raw"""
// ── Virtual functions implemented in Julia (see Builder/OverrideUnit.jl; convention 1) ──
#pragma clang diagnostic ignored "-Weverything"
// The debug information files a typedef under its bare name, and one of these
// (`entry`, `type`) would be read as the library's own. Only the functions
// that make an object are described: the wrapper reads their parameters.
#define RB_OVER_ND __attribute__((nodebug))
namespace replibuild_force {

template <class T> T over_id() noexcept;          // decltype of it lets any type spelling stand in a declarator
template <class T> T&& over_val() noexcept;
struct over_slot { void* call; void* holder; };   // one per function: the C function, and what it is given

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
struct over_pure : std::exception {
    const char* text;
    RB_OVER_ND explicit over_pure(const char* t) : text(t) {}
    RB_OVER_ND const char* what() const noexcept override { return text; }
};
[[noreturn]] RB_OVER_ND inline void over_unset(const char* t) { throw over_pure(t); }
#else
[[noreturn]] RB_OVER_ND inline void over_unset(const char*) { std::terminate(); }
#endif

template <class T> RB_OVER_ND inline T&& over_forward(T& r) { return static_cast<T&&>(r); }

// One function's call: R(A...), `Nx` when the function is noexcept.
template <class R, bool Nx, class... A> struct over_sig {
    typedef R ret;
    typedef typename fn_back<R>::type CR;
    typedef typename fn_entry<fn_text_ret<R>::value, CR, typename fn_pass<A>::type...>::type entry;
    typedef fn_codes<fn_ret_code<R>::value, fn_ret_code<R>::target,
                     fn_arg_code<A>::value..., fn_arg_code<A>::target...> codes;
    enum : unsigned long long { flags = Nx ? 0ull : (unsigned long long)fn_flags };
    typedef std::integral_constant<int, fn_text_ret<R>::value ? 2 : std::is_void<R>::value ? 1 : 0> how;
    // Copied, not cast: a cast's type goes to the debug information.
    RB_OVER_ND static entry at(const over_slot& s) { entry f; __builtin_memcpy(&f, &s.call, sizeof f); return f; }
    RB_OVER_ND static void run(std::integral_constant<int, 1>, const over_slot& s, A... a) {
        unsigned long long thrown = 0;
        at(s)(s.holder, &thrown, fn_lend<A>::of(a)...);
        if (thrown) fn_raise(thrown);
    }
    RB_OVER_ND static CR run(std::integral_constant<int, 0>, const over_slot& s, A... a) {
        unsigned long long thrown = 0;
        CR r = at(s)(s.holder, &thrown, fn_lend<A>::of(a)...);
        if (thrown) fn_raise(thrown);
        return over_forward<CR>(r);
    }
    RB_OVER_ND static typename std::remove_cv<R>::type run(std::integral_constant<int, 2>, const over_slot& s, A... a) {
        typename std::remove_cv<R>::type r;
        fn_sink k = { &r, &fn_put<typename std::remove_cv<R>::type>::into };
        unsigned long long thrown = 0;
        at(s)(s.holder, &thrown, &k, fn_lend<A>::of(a)...);
        if (thrown) fn_raise(thrown);
        return r;
    }
    RB_OVER_ND static R call(const over_slot& s, A... a) { return run(how(), s, static_cast<A&&>(a)...); }
};
template <class P> struct over_of { typedef typename std::remove_pointer<P>::type type; };

// `delete` through the class where that ends any object of it; through the
// subclass where the class's destructor is not virtual, or not public.
template <class B, class D, bool Any> struct over_end { RB_OVER_ND static void go(B* p) { delete p; } };
template <class B, class D> struct over_end<B, D, false> { RB_OVER_ND static void go(B* p) { delete static_cast<D*>(p); } };
template <class B> struct over_any {
    enum : bool { value = std::has_virtual_destructor<B>::value && std::is_destructible<B>::value };
};

template <unsigned long long N, unsigned long long K, unsigned long long Version, unsigned long long Flags, class Codes>
void over_facts() {}
template <unsigned long long N, unsigned long long Flags> void over_class() {}

}  // namespace replibuild_force
"""

# ── The plan ─────────────────────────────────────────────────────────────────

# A member's spelling, with `&` accepted where `_method_spelling` stops at it.
function _spelling(dm::AbstractString)
    s = String(strip(dm))
    lvalue = endswith(s, " &") && !endswith(s, "&&")
    sp = Compiler._method_spelling(lvalue ? s[1:end-2] : s)
    return sp === nothing ? nothing : (sp = sp, lvalue = lvalue)
end

_base_keys(def) = String[replace(String(get(b, "type", "")), r"^(?:class|struct)\s+" => "")
                         for b in get(def, "base_classes", Any[]) if b isa AbstractDict]

"""
    pointer_types(functions, record_abi; demangle) -> Dict{String,NamedTuple}

The smart pointers the library's functions take, by the name the DWARF gives
each (its C++ spelling without `std::`): `type`, that spelling, and `pointee`,
the class's. Read off the demangled parameters of its functions and of every
member function and constructor its classes declare, by value or by reference;
a `std::unique_ptr` with a deleter of its own is none.
"""
function pointer_types(functions, record_abi::AbstractDict; demangle = Compiler._demangle)
    out = Dict{String,NamedTuple{(:type, :pointee),Tuple{String,String}}}()
    symbols = String[String(get(f, "mangled", "")) for f in functions if f isa AbstractDict]
    for e in values(record_abi), k in ("methods", "constructors")
        e isa AbstractDict && append!(symbols, String[String(get(m, "symbol", "")) for m in get(e, k, Any[]) if m isa AbstractDict])
    end
    for sym in unique(symbols)
        occursin(r"shared_ptr|unique_ptr|St10unique", sym) || continue
        dm = demangle(sym)
        dm === nothing && continue
        for p in _parameter_spellings(dm)
            t = replace(OwnershipUnit._value_spelling(p), r"\s*&&?$" => "")
            m = match(r"^std::(?:__\w+::)?(shared_ptr|unique_ptr)<(.*)>$", t)
            m === nothing && continue
            args = Compiler._split_depth0_commas(m.captures[2])
            (m.captures[1] == "shared_ptr" ? length(args) == 1 :
             length(args) == 2 && occursin(r"^std::(?:__\w+::)?default_delete<", args[2])) || continue
            out[replace(t, r"^std::(?:__\w+::)?" => "")] = (type = t, pointee = args[1])
        end
    end
    return out
end

function _parameter_spellings(dm::AbstractString)
    s = Compiler._without_abi_tags(dm)
    (open, _) = Compiler._param_list_paren(s)
    close = open == 0 ? 0 : Compiler._matching_paren(s, open)
    close == 0 && return String[]
    inner = strip(s[nextind(s, open):prevind(s, close)])
    return isempty(inner) ? String[] : Compiler._split_depth0_commas(inner)
end

"""
    virtuals(name, structs, record_abi; demangle) -> (methods, unnamed, bases)

The virtual member functions a class derived from `name` could override: those
`name` declares and those it inherits, one per signature (name, parameters,
qualifiers), destructors aside. Each is the declaration no other class between
it and `name` overrides, which decides whether it is pure and whose version a
qualified call runs. `bases` are the classes `name` derives from, `unnamed` are the ones no unit can spell, `(demangled,
pure)`. Sorted by signature.
"""
function virtuals(name::AbstractString, structs::AbstractDict, record_abi::AbstractDict; demangle = Compiler._demangle)
    order = String[]
    above = Dict{String,Set{String}}()          # class => every class it derives from
    function visit(k)
        haskey(above, k) && return above[k]
        above[k] = Set{String}()
        push!(order, k)
        for b in _base_keys(structs[k])
            (b == k || !haskey(structs, b)) && continue
            push!(above[k], b)
            union!(above[k], visit(b))
        end
        return above[k]
    end
    visit(String(name))
    found = Dict{String,Vector{Any}}()          # signature => declarations, `virtual` or not
    for k in order
        entry = get(record_abi, k, nothing)
        entry isa AbstractDict || continue
        for m in get(entry, "methods", Any[])
            m isa AbstractDict || continue
            sym = String(get(m, "symbol", ""))
            dm = isempty(sym) ? nothing : demangle(sym)
            dm === nothing && continue
            sig = Compiler._member_signature(Compiler._without_abi_tags(dm))
            (sig === nothing || startswith(sig, "~")) && continue
            push!(get!(() -> Any[], found, sig),
                  (class = k, symbol = sym, demangled = String(dm), isvirtual = get(m, "virtual", false) == true,
                   pure = get(m, "pure", false) == true))
        end
    end
    methods = Dict{String,Any}[]
    unnamed = Tuple{String,Bool}[]
    for sig in sort!(collect(keys(found)))
        ds = found[sig]
        any(d -> d.isvirtual, ds) || continue
        # The declaration nothing below it overrides; the first in the class's
        # own base order where two unrelated bases each have one.
        last = filter(d -> !any(o -> o.class != d.class && d.class in above[o.class], ds), ds)
        d = first(isempty(last) ? ds : last)
        s = _spelling(d.demangled)
        if s === nothing || occursin(r"^operator .*[A-Za-z]", s.sp.name)
            push!(unnamed, (d.demangled, d.pure))
            continue
        end
        push!(methods, Dict{String,Any}(
            "name" => s.sp.name, "symbol" => d.symbol, "demangled" => d.demangled, "decl" => s.sp.type,
            "parameters" => s.sp.parameters, "const" => s.sp.isconst, "lvalue" => s.lvalue, "pure" => d.pure))
    end
    return (methods, unnamed, above[String(name)])
end

# How C++ spells the class, off the demangled name of a member it declares.
function _class_spelling(name, def, entry; demangle)
    for m in vcat(collect(Any, get(entry, "methods", Any[])), collect(Any, get(entry, "constructors", Any[])))
        dm = m isa AbstractDict ? demangle(String(get(m, "symbol", ""))) : nothing
        dm === nothing && continue
        t = Compiler._class_part(dm)
        isempty(t) || return t
    end
    scope = something(get(def, "scope", ""), "")
    return isempty(scope) ? String(name) : string(scope, "::", name)
end

"""
    plan(structs, record_abi; functions, exclude, template_headers, linked, first_id) -> Dict

`candidates`: every class of the library a unit could derive from (it has a
virtual member function besides its destructor, a header declares it, and its
name means one class), with its `methods` (`virtuals`) and `ctors` (each
constructor and each prefix of its parameters, and always the call with none,
which an undeclared default constructor answers), and `smart`: the smart
pointers `functions` and its classes' members take (`pointer_types`) to the
class or a base of it. `skipped`: classes refused
already, with the reason. A class a linked library of the graph describes
(`linked`, its `struct_definitions`) is left to that library. Rows are numbered
from `first_id`, a graph library's own range.
"""
function plan(structs::AbstractDict, record_abi::AbstractDict; exclude::Vector{String} = String[],
              template_headers = String[], functions = Any[], linked::AbstractDict = Dict{String,Any}(), first_id::Integer = 0,
              demangle = Compiler._demangle)
    out = Dict{String,Any}[]
    skipped = Dict{String,Any}[]
    skip(cls, why) = push!(skipped, Dict{String,Any}("class" => cls, "reason" => why))
    dropped(sym, dm) = !isempty(exclude) && isempty(Compiler._without_excluded_symbols(
        Set{String}([sym]), [Dict{String,Any}("mangled" => sym, "demangled" => dm)], exclude))
    ctor_id = Int(first_id)
    base_id = Int(first_id)
    pointers = pointer_types(functions, record_abi; demangle)
    for name in sort!(collect(String, keys(structs)))
        startswith(name, "__enum__") && continue
        def = structs[name]
        def isa AbstractDict || continue
        (get(def, "toolchain", false) == true || haskey(linked, name)) && continue
        Compiler._is_stdlib_scope(get(def, "scope", "")) && continue
        entry = get(record_abi, name, nothing)
        entry isa AbstractDict || continue
        (methods, unnamed, bases) = virtuals(name, structs, record_abi; demangle)
        isempty(methods) && continue
        # A class of one source file is the library's own business, and so is
        # one no name reaches; neither is worth a line in the report.
        headers = Compiler._record_unit_headers(def, template_headers)
        type = _class_spelling(name, def, entry; demangle)
        (isempty(headers) || !Compiler._class_spellable(type) || occursin("{", type)) && continue
        if get(def, "conflict", false) == true
            skip(name, "several types of this library share its name")
            continue
        end
        left = Dict{String,Any}[]
        kept = Dict{String,Any}[]
        refusal = nothing
        for (dm, pure) in unnamed
            why = "no generated subclass can spell it"
            pure && (refusal = "its pure virtual `$dm` cannot be overridden: $why"; break)
            push!(left, Dict{String,Any}("function" => dm, "reason" => why))
        end
        for m in methods
            refusal === nothing || break
            if dropped(m["symbol"], m["demangled"])
                m["pure"] && (refusal = "its pure virtual `$(m["demangled"])` is dropped by [wrap] exclude_symbols")
                continue
            end
            push!(kept, m)
        end
        if refusal !== nothing
            skip(name, refusal)
            continue
        end
        isempty(kept) && continue
        ctors = Dict{String,Any}[]
        spelled = Tuple{String,Vector{String}}[]
        for c in get(entry, "constructors", Any[])
            c isa AbstractDict || continue
            sym = String(get(c, "symbol", ""))
            (isempty(sym) || get(c, "deleted", false) == true || occursin(r"C4I", sym)) && continue
            dm = demangle(sym)
            sp = dm === nothing ? nothing : Compiler._constructor_spelling(Compiler._without_abi_tags(dm))
            sp === nothing && continue
            # A copy or a move of the class makes no new object.
            (get(c, "artificial", false) == true && !isempty(sp[2])) && continue
            (length(sp[2]) == 1 && _is_self(sp[2][1], type)) && continue
            push!(spelled, (sym, String[String(p) for p in sp[2]]))
        end
        full = Set{Vector{String}}(last(s) for s in spelled)
        add!(sym, params, omitted) = (push!(ctors, Dict{String,Any}("id" => ctor_id, "symbol" => sym,
                                                                    "parameters" => params, "omitted" => omitted));
                                      ctor_id += 1)
        for (sym, params) in spelled, k in length(params):-1:0
            (k < length(params) && params[1:k] in full) && continue
            add!(sym, params[1:k], length(params) - k)
        end
        any(c -> isempty(c["parameters"]), ctors) || add!("", String[], 0)
        for m in kept
            (m["pure"] || !occursin(r"^\w+$", m["name"])) && continue
            m["base"] = Dict{String,Any}("id" => base_id)
            base_id += 1
        end
        types = isempty(pointers) ? Set{String}() :
            Set{String}(vcat([type], [_class_spelling(b, structs[b], something(get(record_abi, b, nothing), Dict{String,Any}()); demangle)
                                      for b in bases]))
        smart = Dict{String,Any}[Dict{String,Any}("id" => q - 1, "key" => k, "type" => pointers[k].type, "pointee" => pointers[k].pointee)
                                 for (q, k) in enumerate(sort!([k for (k, p) in pointers if p.pointee in types]))]
        push!(out, Dict{String,Any}("class" => name, "type" => type, "headers" => headers,
                                    "methods" => kept, "ctors" => ctors, "left" => left, "smart" => smart))
    end
    for (i, c) in enumerate(out)
        c["id"] = Int(first_id) + i - 1
    end
    return Dict{String,Any}("version" => VERSION, "candidates" => out, "skipped" => skipped)
end

_is_self(p, type) = strip(replace(String(p), r"\bconst\b|&" => "")) == type

# ── The unit ─────────────────────────────────────────────────────────────────

# A parameter's type, usable in a declarator whatever its spelling. Never through
# an alias template: that is a typedef to the debug information (`over_id<double>`).
_ids(params) = String["decltype(replibuild_force::over_id<$(_source_spelling(p))>())" for p in params]

# A `va_list` parameter is, on x86-64, a pointer to a type of the compiler's own,
# which the demangler names and no source can: here what an lvalue of the
# compiler's `va_list` decays to (no typedef is named, as above).
_source_spelling(p) = p == "__va_list_tag*" ? "decltype(+replibuild_force::over_val<__builtin_va_list&>())" : p

# The base's own version of method `m`, called with `args`.
_base_call(m, args) = "this->$(m["decl"])::$(m["name"])($(join(args, ", ")))"

"""
    method_line(n, k, m) -> String

Method `k` of class row `n`, on one line of the subclass's body: a declaration
that names the call's types (`rb_sig_<k>`, never defined; a template, so the
subclass's debug information does not bring its types), and the override.
The return type and whether the function is `noexcept` are the compiler's
reading of a qualified call to the base's version, made where a protected
member may be named; a mangled name carries neither. A function that is not
pure also has `rb_base_<k>`, that call alone.
"""
function method_line(n::Integer, k::Integer, m::AbstractDict)::String
    T = _ids(m["parameters"])
    quals = (m["const"] ? " const" : "") * (m["lvalue"] ? " &" : "")
    probe = _base_call(m, ["replibuild_force::over_val<$t>()" for t in T])
    R = "decltype($probe)"
    sig = "replibuild_force::over_sig<$(join(vcat([R, "noexcept($probe)"], T), ", "))>"
    decl = join(["$t a$(i - 1)" for (i, t) in enumerate(T)], ", ")
    args = ["static_cast<$t&&>(a$(i - 1))" for (i, t) in enumerate(T)]
    otherwise = m["pure"] ?
        "replibuild_force::over_unset(\"$(_shown(m)) is pure virtual, and no Julia function was given for it\");" :
        "return $(_base_call(m, args));"
    base = m["pure"] ? "" : " RB_OVER_ND auto rb_base_$k($decl)$quals -> $R { return $(_base_call(m, args)); }"
    return "    template <class = void> auto rb_sig_$k()$quals -> $sig*; " *
           "RB_OVER_ND auto $(m["name"])($decl)$quals noexcept(noexcept($probe)) -> $R override { " *
           "typedef replibuild_force::over_of<decltype(this->rb_sig_$k())>::type S; " *
           "if (rb_slots[$k].call) return S::call($(join(vcat(["rb_slots[$k]"], args), ", "))); $otherwise }" * base *
           "   // rb_method $n $k"
end

# The function that runs the class's own version of method `k` on an object of row `n`.
function _base_line(n::Integer, k::Integer, B::AbstractString, m::AbstractDict)::String
    T = _ids(m["parameters"])
    self = "static_cast<$(m["const"] ? "const " : "")dir_$n*>"
    of(p) = "$self($p)->rb_base_$k"
    decl = join(vcat([(m["const"] ? "const " : "") * "$B* self"], ["$t a$(i - 1)" for (i, t) in enumerate(T)]), ", ")
    vals = join(["replibuild_force::over_val<$t>()" for t in T], ", ")
    args = join(["static_cast<$t&&>(a$(i - 1))" for (i, t) in enumerate(T)], ", ")
    return "namespace $NAMESPACE { RB_OWN_EXPORT auto b$(m["base"]["id"])($decl) -> decltype($(of("nullptr"))($vals)) " *
           "{ return $(of("self"))($args); } }   // rb_base $n $k"
end

_shown(m) = string(m["decl"], "::", m["name"])

"""
    unit_text(headers, classes; probe = false) -> String

The unit. A line that belongs to a row ends with a comment naming it
(`rb_class n`, `rb_method n k`, `rb_ctor id`, `rb_base n k`, `rb_smart n q`), which is how a diagnostic is
traced back (`row_of_line`). With `probe`, the instantiations whose names
state what the compiler says are there too (`facts`).
"""
function unit_text(headers::AbstractVector, classes::AbstractVector; probe::Bool = false)::String
    io = IOBuffer()
    println(io, "// Auto-generated by RepliBuild: per class a subclass whose virtual functions call Julia.")
    for h in headers
        hs = String(h)
        println(io, startswith(hs, "<") ? "#include $hs" : "#include \"$hs\"")
    end
    println(io)
    for text in (OwnershipUnit.PREAMBLE, OwnershipUnit.FN_PREAMBLE, PREAMBLE,
                 (any(c -> !isempty(get(c, "smart", ())), classes) ? (SMART_PREAMBLE,) : ())...)
        print(io, text)
        println(io)
    end
    for c in classes
        n = Int(c["id"])
        B = String(c["type"])
        nslots = length(c["methods"])
        println(io, "namespace $NAMESPACE { namespace {")
        println(io, "struct dir_$n : $B {   // rb_class $n")
        println(io, "    replibuild_force::fn_ctx* rb_ctx; replibuild_force::over_slot rb_slots[$nslots];")
        println(io, "    template <class... A> RB_OVER_ND dir_$n(const void* s, void* c, A&&... a) : $B(static_cast<A&&>(a)...), " *
                    "rb_ctx(static_cast<replibuild_force::fn_ctx*>(c)) { " *
                    "for (int i = 0; i < $nslots; ++i) rb_slots[i] = static_cast<const replibuild_force::over_slot*>(s)[i]; " *
                    "__atomic_add_fetch(&rb_ctx->copies, 1, __ATOMIC_SEQ_CST); }")
        println(io, "    dir_$n(const dir_$n&) = delete;")
        println(io, "    RB_OVER_ND ~dir_$n() { __atomic_sub_fetch(&rb_ctx->copies, 1, __ATOMIC_SEQ_CST); " *
                    "__atomic_add_fetch(&rb_ctx->released, 1, __ATOMIC_SEQ_CST); }   // rb_class $n")
        for (k, m) in enumerate(c["methods"])
            println(io, method_line(n, k - 1, m))
        end
        println(io, "};")
        println(io, "} }")
        for f in c["ctors"]
            T = _ids(f["parameters"])
            decl = join(vcat(["void* slots", "void* context"], ["$t a$(i - 1)" for (i, t) in enumerate(T)]), ", ")
            args = join(vcat(["slots", "context"], ["static_cast<$t&&>(a$(i - 1))" for (i, t) in enumerate(T)]), ", ")
            println(io, "namespace $NAMESPACE { RB_OWN_EXPORT $B* m$(f["id"])($decl) { return new dir_$n($args); } }   // rb_ctor $(f["id"])")
        end
        any = "replibuild_force::over_any<$B>::value"
        println(io, "extern \"C\" { RB_OWN_EXPORT RB_OVER_ND void $END_PREFIX$n($B* p) { " *
                    "if (p) replibuild_force::over_end<$B, $NAMESPACE::dir_$n, $any>::go(p); } }   // rb_class $n")
        for (k, m) in enumerate(c["methods"])
            haskey(m, "base") && println(io, _base_line(n, k - 1, B, m))
        end
        for s in get(c, "smart", ())
            println(io, "extern \"C\" { RB_OWN_EXPORT RB_OVER_ND int $(smart_symbol(n, s["id"]))(void* d, $B* p) { " *
                        "return replibuild_force::over_smart<$(s["type"]), $B, $NAMESPACE::dir_$n, $any>::make(d, p); } }   // rb_smart $n $(s["id"])")
        end
        if probe
            println(io, "template void replibuild_force::over_class<$n, $any ? 1 : 0>();   // rb_class $n")
            for k in 0:nslots-1
                S = "replibuild_force::over_of<decltype(static_cast<$NAMESPACE::dir_$n*>(nullptr)->rb_sig_$k())>::type"
                println(io, "template void replibuild_force::over_facts<$n, $k, $VERSION, $S::flags, $S::codes>();   // rb_method $n $k")
            end
        end
    end
    return String(take!(io))
end

smart_symbol(n::Integer, q::Integer) = "replibuild_over_smart_$(n)_$q"

"The row each line of the unit states: `(:class, n, 0)`, `(:method, n, k)`, `(:ctor, id, 0)`, `(:base, n, k)` or `(:smart, n, q)`."
function row_of_line(text::AbstractString)
    rows = Dict{Int,Tuple{Symbol,Int,Int}}()
    for (i, line) in enumerate(split(text, '\n'))
        m = match(r"   // rb_(class|method|ctor|base|smart) (\d+)(?: (\d+))?$", line)
        m === nothing && continue
        rows[i] = (Symbol(m.captures[1]), parse(Int, m.captures[2]), m.captures[3] === nothing ? 0 : parse(Int, m.captures[3]))
    end
    return rows
end

"""
    facts(ir_path) -> (methods, classes)

What the compiled probe states: per `(class, method)` its `flags` and `codes`
(the return's code and what it leads to, the arguments' codes, what each leads
to: `OwnershipUnit.FN_PREAMBLE`), and per class its flags, read off the names
of the instantiations it defines.
"""
function facts(ir_path::AbstractString)
    methods = Dict{Tuple{Int,Int},NamedTuple{(:flags, :codes),Tuple{Int,Vector{Int}}}}()
    classes = Dict{Int,Int}()
    isfile(ir_path) || return (methods, classes)
    int(s) = parse(Int, s)
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force10over_factsIL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)EL[a-z](\d+)ENS_8fn_codesIJ((?:L[a-z]\d+E)*)EEEEEvv\"?\(", line)
        if m !== nothing
            codes = Int[int(c.captures[1]) for c in eachmatch(r"L[a-z](\d+)E", m.captures[5])]
            methods[(int(m.captures[1]), int(m.captures[2]))] = (flags = int(m.captures[4]), codes = codes)
            continue
        end
        m = match(r"@\"?_ZN16replibuild_force10over_classILy(\d+)ELy(\d+)EEEvv\"?\(", line)
        m === nothing || (classes[int(m.captures[1])] = int(m.captures[2]))
    end
    return (methods, classes)
end

# The unit's own strong definitions; anything else a header defined.
_foreign(ir_path) = filter!(s -> !startswith(s, END_PREFIX) && !startswith(s, "replibuild_over_smart_") && !startswith(s, "_ZN$(length(NAMESPACE))$NAMESPACE"),
                            Compiler._strong_definitions(ir_path))

"""
    carried!(class, stated) -> Union{Nothing,String}

Give each method of `class` what the compiler said of its call (`ret`, `args`,
`throws`), and set aside the ones no C call carries, with the reason. A pure
one set aside is the class's refusal, which is the answer.
"""
function carried!(c::AbstractDict, stated::AbstractDict)::Union{Nothing,String}
    kept = Dict{String,Any}[]
    for (k, m) in enumerate(c["methods"])
        f = get(stated, (Int(c["id"]), k - 1), nothing)
        why = if f === nothing || isodd(length(f.codes)) || length(f.codes) != 2 * (length(m["parameters"]) + 1)
            "the build's compiler did not state its call"
        else
            n = length(m["parameters"])
            ret = (f.codes[1], f.codes[2])
            args = [(f.codes[2+i], f.codes[2+n+i]) for i in 1:n]
            m["ret"] = collect(Int, ret)
            m["args"] = [collect(Int, a) for a in args]
            m["throws"] = f.flags & THROWS != 0
            bad = String[]
            CxxFunctions.c_type(ret...) === nothing && push!(bad, "it returns $(CxxFunctions.refusal(ret...))")
            for (i, a) in enumerate(args)
                CxxFunctions.c_type(a...) === nothing && push!(bad, "it takes $(CxxFunctions.refusal(a...)) as argument $i")
            end
            isempty(bad) ? nothing : join(bad, " and ")
        end
        if why === nothing
            push!(kept, m)
        elseif m["pure"]
            return "its pure virtual `$(m["demangled"])` cannot be a Julia function: $why"
        else
            push!(c["left"], Dict{String,Any}("function" => m["demangled"], "reason" => why))
        end
    end
    c["methods"] = kept
    return isempty(kept) ? _none_left(c) : nothing
end

_none_left(c) = "none of its virtual functions can be a Julia function" *
                (isempty(c["left"]) ? "" : " (`$(c["left"][1]["function"])`: $(c["left"][1]["reason"]))")

"""
    generate(config, cpp_files, plan; provides, late_headers) -> (cpp_files, plan)

Write the unit for the plan's candidates and append it to `cpp_files`. The
plan comes back with `classes` (what the unit defines: each class's methods
with what their calls carry, its constructors with their functions' symbols,
its `end_symbol`) and `skipped`. The unit is compiled whole; a row a diagnostic
names is dropped (a method keeps the base's behaviour, unless it is pure; a
call a header has no defaults for is dropped without a word) and the unit
compiled again. When no row is named and the include block does not compile the
headers are checked one by one, then the classes. A header that defines what
the library's own unit defines leaves the unit, judged in the include block
(`Compiler._defining_headers_in_block`): one that compiles only after another
is not at fault. With nothing left `cpp_files` is returned as given and a stale
unit removed.
"""
function generate(config, cpp_files::Vector{String}, plan::AbstractDict;
                  provides::Union{Nothing,AbstractSet{String}} = nothing,
                  late_headers::AbstractSet{String} = Set{String}())
    classes = Dict{String,Any}[deepcopy(Dict{String,Any}(c)) for c in get(plan, "candidates", Any[])]
    skipped = Dict{String,Any}[Dict{String,Any}(c) for c in get(plan, "skipped", Any[])]
    path = unit_path(config)
    refuse!(c, why) = push!(skipped, Dict{String,Any}("class" => c["class"], "reason" => why))
    function keep!(reason_of)
        classes = filter(classes) do c
            why = reason_of(c)
            why === nothing || refuse!(c, why)
            why === nothing
        end
    end
    done(files) = (files, Dict{String,Any}("version" => VERSION, "classes" => classes, "skipped" => skipped))
    if isempty(classes) || config.wrap.language != :cpp
        rm(path; force = true)
        empty!(classes)
        return done(cpp_files)
    end
    cache = Compiler.get_cache_path(config)
    mkpath(cache)
    # A header source is compiled once, by itself: no other unit includes it.
    units = Compiler._header_source_paths(config)
    if !isempty(units)
        foreach(c -> c["headers"] = String[h for h in c["headers"] if !Compiler._is_header_source(units, h)], classes)
        keep!(c -> isempty(c["headers"]) ? "its header is in [compile] header_sources, which no other unit includes" : nothing)
    end
    umbrella = String[String(h) for h in config.wrap.shim_headers]
    headers() = Compiler._include_block(umbrella, String[h for c in classes for h in c["headers"]], late_headers)
    function compiled(hs, cs, tag; ir = nothing)
        # `local`: these run in parallel, and `generate` has names of its own.
        local p = joinpath(cache, "replibuild_over_probe$tag.cpp")
        local text = unit_text(hs, cs; probe = true)
        local (compiles, out) = Compiler._unit_probe(config, p, text; ir = ir)
        local bad = compiles ? Dict{Int,String}() : Compiler._unit_bad_lines(out, p)
        rm(p; force = true)
        return (; ok = compiles, out, bad, text)
    end
    # What is wrong with a header included by itself, or `nothing`: it does not
    # compile, or it defines what the library's own unit defines.
    function judged(hs, tag)
        local hir = joinpath(cache, "replibuild_over_probe$tag.ll")
        local h = compiled(hs, Any[], tag; ir = hir)
        local defines = h.ok ? _foreign(hir) : String[]
        rm(hir; force = true)
        h.ok || return "its header does not compile on its own: $(Compiler._first_error_line(h.out))"
        isempty(defines) || return "its header defines `$(something(Compiler._demangle(defines[1]), defines[1]))`, which the " *
                                "library's own unit defines, and a second inclusion would define it twice"
        return nothing
    end
    checked = false
    function check_headers!()
        checked && return false
        checked = true
        local kept = String[]
        for (i, h) in enumerate(umbrella)
            judged(vcat(kept, [h]), "_u$i") === nothing && push!(kept, h)
        end
        umbrella = kept
        local hs = sort!(unique(String[h for c in classes for h in c["headers"]]))
        local why = Vector{Union{Nothing,String}}(nothing, length(hs))
        Threads.@threads for i in eachindex(hs)
            why[i] = judged(vcat(umbrella, Compiler._header_context(hs[i], classes, late_headers), [hs[i]]), "_h$i")
        end
        local bad = Dict{String,String}(hs[i] => why[i] for i in eachindex(hs) if why[i] !== nothing)
        keep!() do c
            local good = String[h for h in c["headers"] if !haskey(bad, h)]
            (isempty(good) && !isempty(c["headers"])) && return bad[first(c["headers"])]
            c["headers"] = good
            nothing
        end
        return true
    end
    block_compiles() = compiled(headers(), Any[], "_i").ok
    # What the headers define that is the library's own, or `nothing` where
    # they do not compile.
    function definitions_of(hs, tag)
        local dir = joinpath(cache, "replibuild_over_probe_d_$tag.ll")
        local found = compiled(hs, Any[], "_d_$tag"; ir = dir).ok && isfile(dir) ? _foreign(dir) : nothing
        rm(dir; force = true)
        return found
    end
    function drop_defining!()
        local bad = Compiler._defining_headers_in_block(definitions_of, headers())
        isempty(bad) && return false
        filter!(h -> !haskey(bad, h), umbrella)
        keep!() do c
            local good = String[h for h in c["headers"] if !haskey(bad, h)]
            if isempty(good) && !isempty(c["headers"])
                return "its header defines `$(Compiler._demangled_or_self(bad[first(c["headers"])]))`, which the " *
                       "library's own unit defines, and a second inclusion would define it twice"
            end
            c["headers"] = good
            nothing
        end
        return true
    end

    ir = joinpath(cache, "replibuild_over_probe.ll")
    block_compiles() || check_headers!()
    drop_defining!()
    ok = false
    alone = false
    while !isempty(classes)
        r = compiled(headers(), classes, ""; ir = ir)
        ok = r.ok
        ok && break
        rows = row_of_line(r.text)
        named = Dict{Tuple{Symbol,Int,Int},String}()
        for line in sort!(collect(keys(r.bad)))
            haskey(rows, line) && get!(named, rows[line], r.bad[line])
        end
        unmade = Dict{Int,String}(parse(Int, m.captures[2]) => String(m.captures[1])
                                  for m in eachmatch(r"unimplemented pure virtual method '([^']+)' in 'dir_(\d+)'", r.out))
        if isempty(named)
            !checked && !block_compiles() && check_headers!() && continue
            alone && (keep!(_ -> "the unit did not compile: $(Compiler._first_error_line(r.out))"); break)
            alone = true
            cs = classes
            hs = headers()
            v = Compiler._alone_verdicts(length(cs)) do g, round, k
                one = compiled(hs, cs[g], "_a$(round)_$k")
                one.ok ? nothing : Compiler._first_error_line(one.out)
            end
            at = Dict{Int,Int}(Int(c["id"]) => i for (i, c) in enumerate(cs))
            keep!(c -> v[at[Int(c["id"])]] === nothing ? nothing : "does not compile: $(v[at[Int(c["id"])]])")
            continue
        end
        keep!() do c
            n = Int(c["id"])
            # A smart pointer or a call of the class's own version that does
            # not compile costs itself alone.
            for s in c["smart"]
                w = get(named, (:smart, n, Int(s["id"])), nothing)
                w === nothing || push!(get!(c, "smart_left", Any[]), Dict{String,Any}("type" => s["type"], "reason" => w))
            end
            filter!(s -> !haskey(named, (:smart, n, Int(s["id"]))), c["smart"])
            foreach(k -> haskey(named, (:base, n, k - 1)) && delete!(c["methods"][k], "base"), eachindex(c["methods"]))
            haskey(named, (:class, n, 0)) && return "no class can be derived from it: $(named[(:class, n, 0)])"
            bad = [k for k in eachindex(c["methods"]) if haskey(named, (:method, n, k - 1))]
            if !isempty(bad)
                # What follows from a method's error (the subclass is then
                # abstract) is judged when the unit is compiled without it.
                for k in bad
                    m = c["methods"][k]
                    why = named[(:method, n, k - 1)]
                    m["pure"] && return "its pure virtual `$(m["demangled"])` cannot be overridden: $why"
                    push!(c["left"], Dict{String,Any}("function" => m["demangled"], "reason" => why))
                end
                deleteat!(c["methods"], bad)
                return isempty(c["methods"]) ? _none_left(c) : nothing
            end
            gone = [f for f in c["ctors"] if haskey(named, (:ctor, Int(f["id"]), 0))]
            isempty(gone) && return nothing
            c["ctors"] = [f for f in c["ctors"] if !haskey(named, (:ctor, Int(f["id"]), 0))]
            isempty(c["ctors"]) || return nothing
            haskey(unmade, n) && return "its pure virtual `$(unmade[n])` is not among the functions the debug information gave the build"
            return "no constructor of it can be called by a subclass: $(named[(:ctor, Int(first(gone)["id"]), 0)])"
        end
    end
    if ok && !isempty(classes)
        # A header that defines what the library defines leaves the unit, and
        # the classes are judged once more without it.
        left = _foreign(ir)
        if !isempty(left)
            again = drop_defining!() && !isempty(classes)
            ok = again && compiled(headers(), classes, ""; ir = ir).ok && isempty(_foreign(ir))
            ok || keep!(_ -> "the unit would define `$(something(Compiler._demangle(left[1]), left[1]))`, which the library's own unit defines")
        end
    end
    if ok && !isempty(classes)
        settle!(classes, keep!, ir, provides)
    end
    rm(ir; force = true)
    if isempty(classes)
        rm(path; force = true)
        return done(cpp_files)
    end
    Compiler._write_if_changed(path, unit_text(headers(), classes))
    return done(vcat(cpp_files, [path]))
end

# What the probe's IR settles, class by class: what each call carries, the
# symbol of each function that makes an object, and that nothing they reach is
# defined nowhere (a class whose vtable or base version no library defines).
function settle!(classes, keep!, ir_path, provides)
    (stated, ends) = facts(ir_path)
    graph = Compiler._ir_symbol_graph(ir_path)
    shims = Dict{Int,String}()
    bases = Dict{Int,String}()
    for d in keys(graph[1])
        r = Compiler._forced_row_function(d)
        (r !== nothing && r[1] == NAMESPACE) || continue
        r[2] == 'm' ? (shims[r[3]] = d) : r[2] == 'b' && (bases[r[3]] = d)
    end
    reach = provides === nothing ? nothing : Compiler._unit_reach(graph, provides)
    keep!() do c
        n = Int(c["id"])
        why = carried!(c, stated)
        why === nothing || return why
        ctors = Dict{String,Any}[]
        for f in c["ctors"]
            haskey(shims, Int(f["id"])) || continue
            f["shim"] = shims[Int(f["id"])]
            # A shorter call stands for this constructor only when it is the
            # one it runs: another overload may take it by a conversion.
            (f["omitted"] > 0 && !_runs(graph[1], f["shim"], Compiler._constructor_variants(f["symbol"]))) && continue
            push!(ctors, f)
        end
        isempty(ctors) && return "no constructor of it can be called by a subclass"
        c["ctors"] = ctors
        c["end_symbol"] = END_PREFIX * string(n)
        for m in c["methods"]
            haskey(m, "base") || continue
            sym = get(bases, Int(m["base"]["id"]), nothing)
            sym === nothing ? delete!(m, "base") : (m["base"]["shim"] = sym)
        end
        foreach(s -> s["symbol"] = smart_symbol(n, s["id"]), c["smart"])
        c["ends_any"] = get(ends, n, 0) & ENDS_ANY != 0
        if reach !== nothing
            x = reach(vcat(String[f["shim"] for f in ctors], [c["end_symbol"]], String[s["symbol"] for s in c["smart"]],
                             String[m["base"]["shim"] for m in c["methods"] if haskey(m, "base")]))
            x === nothing || return "a subclass of it needs `$(something(Compiler._demangle(x), x))`, which nothing the library loads with defines"
        end
        return nothing
    end
    return
end

# Whether `f`, or a function it calls directly, names one of `targets`.
_runs(defined, f, targets) = any(r -> r in targets || any(in(targets), get(defined, r, String[])), get(defined, f, String[]))

"Every class the unit was written for, refused with the linker's reason."
refused(plan::AbstractDict, why::AbstractString) = Dict{String,Any}(
    "version" => VERSION, "classes" => Any[],
    "skipped" => vcat(collect(Any, get(plan, "skipped", Any[])),
                      Any[Dict{String,Any}("class" => c["class"], "reason" => "the library did not build with it: $why")
                          for c in get(plan, "classes", Any[])]))

"""
    brought!(plan, sources, ir_files, config) -> plan

`plan["brought"]`: what only this unit's IR defines. Deriving from a class
makes clang emit its inline virtual functions, destructor and vtable here,
where the library had none; they serve the subclass and are not the library's
API, so the extraction leaves them out (`own!`).
"""
function brought!(plan::AbstractDict, sources, ir_files, config)
    k = findfirst(==(unit_path(config)), sources)
    k === nothing && return plan
    others = Compiler._ir_defined_symbols([f for (i, f) in enumerate(ir_files) if i != k])
    plan["brought"] = sort!(collect(setdiff(Compiler._ir_defined_symbols([ir_files[k]]), others)))
    return plan
end

"The smart pointers the plan's classes are given to, for the ownership unit's plan: `(key, C++ spelling, headers)`."
function smart_types(plan)
    out = Dict{String,Tuple{String,String,Vector{String}}}()
    for c in (plan === nothing ? () : get(plan, "classes", Any[])), s in get(c, "smart", Any[])
        get!(out, String(s["key"]), (String(s["key"]), String(s["type"]), String[String(h) for h in c["headers"]]))
    end
    return [out[k] for k in sort!(collect(keys(out)))]
end

# ── The metadata ─────────────────────────────────────────────────────────────

"The functions that make an object, by symbol: `(class row, constructor row)`."
makers(plan) = plan === nothing ? Dict{String,Any}() :
    Dict{String,Any}(String(f["shim"]) => (c, f) for c in get(plan, "classes", Any[]) for f in c["ctors"])

"""
    own!(symbols, globals, plan) -> symbols

The symbol table and the globals without what the unit brought with it
(`brought!`; a vtable is a variable to the debug information), and each
maker's symbol under the name it is known by.
"""
function own!(symbols::AbstractVector, globals::AbstractDict, plan)
    made = makers(plan)
    based = base_calls(plan)
    isempty(made) && return symbols
    brought = Set{String}(String(s) for s in get(plan, "brought", Any[]))
    # A library function that has the name already keeps it to itself.
    names = Set{String}(Compiler._name_prefix(String(s["demangled"])) for s in symbols)
    filter!(s -> !(haskey(based, String(s["mangled"])) &&
                   Compiler._name_prefix(base_demangled(based[String(s["mangled"])]...)) in names), symbols)
    filter!(s -> haskey(made, String(s["mangled"])) || haskey(based, String(s["mangled"])) || !(String(s["mangled"]) in brought), symbols)
    filter!(((k, _),) -> !(String(k) in brought), globals)
    for s in symbols
        row = get(made, String(s["mangled"]), nothing)
        row === nothing || (s["demangled"] = maker_demangled(row...))
        row = get(based, String(s["mangled"]), nothing)
        row === nothing || (s["demangled"] = base_demangled(row...))
    end
    return symbols
end

"The functions that run a class's own version, by symbol: `(class row, method row)`."
base_calls(plan) = plan === nothing ? Dict{String,Any}() :
    Dict{String,Any}(String(m["base"]["shim"]) => (c, m) for c in get(plan, "classes", Any[]) for m in c["methods"] if haskey(m, "base"))

# Named as a member of the class: `ns::Listener::onText_base(...)`.
base_demangled(c, m) = string(c["type"], "::", m["name"], "_base(", join(m["parameters"], ", "), ")", m["const"] ? " const" : "")

"The name a maker is known by, as a demangler would write it: a free function of RepliBuild's own."
maker_demangled(c, f) = string(function_name(c["class"]), "(", join(vcat(["void*", "void*"], f["parameters"]), ", "), ")")

"""
    identify!(functions, plan) -> functions

A function that runs a class's own version is a member of the class
(`virtual_base`: the class, and the virtual function it stands for).

Mark each maker's row `virtual_override` (its class, the constructor it calls),
name its two leading parameters, and give the others the constructor's own
names where its definition has them. One whose debug information did not give
that list is dropped.
"""
function identify!(functions::AbstractVector, plan)
    made = makers(plan)
    isempty(made) && return functions
    based = base_calls(plan)
    by_symbol = Dict{String,Any}(String(get(f, "mangled", "")) => f for f in functions)
    drop = Set{String}()
    for f in functions
        row = get(based, String(get(f, "mangled", "")), nothing)
        if row !== nothing
            (c, m) = row
            params = Any[Dict{String,Any}(p) for p in get(f, "parameters", Any[])]
            if length(params) != length(m["parameters"]) + 1 || get(f, "parameters_source", "") != "dwarf"
                push!(drop, String(f["mangled"]))
                continue
            end
            params[1]["name"] = "this"
            f["parameters"] = params
            f["has_object_pointer"] = true
            f["virtual_base"] = Dict{String,Any}("class" => c["class"], "of" => m["symbol"])
            continue
        end
        row = get(made, String(get(f, "mangled", "")), nothing)
        row === nothing && continue
        (c, r) = row
        params = Any[Dict{String,Any}(p) for p in get(f, "parameters", Any[])]
        if length(params) != length(r["parameters"]) + 2 || get(f, "parameters_source", "") != "dwarf"
            push!(drop, String(f["mangled"]))
            continue
        end
        params[1]["name"] = "slots"
        params[2]["name"] = "context"
        variants = isempty(r["symbol"]) ? String[] : reverse(Compiler._constructor_variants(r["symbol"]))
        k = findfirst(v -> haskey(by_symbol, v), variants)
        if k !== nothing
            own = Compiler._declared_parameters(by_symbol[variants[k]], length(r["parameters"]) + Int(r["omitted"]))
            for i in 1:min(length(own), length(params) - 2)
                nm = String(get(own[i], "name", ""))
                isempty(nm) || (params[i+2]["name"] = nm)
            end
        end
        f["parameters"] = params
        f["has_object_pointer"] = false
        f["virtual_override"] = Dict{String,Any}("class" => c["class"], "of" => r["symbol"], "omitted" => r["omitted"])
    end
    isempty(drop) || filter!(f -> !(String(get(f, "mangled", "")) in drop), functions)
    return functions
end

end # module OverrideUnit
