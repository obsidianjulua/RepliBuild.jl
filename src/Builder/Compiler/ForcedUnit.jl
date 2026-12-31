# Compiler/ForcedUnit.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# The forced unit itself (step 4b): its text, row by row,
# `generate_inline_definitions`, and a relink that is refused.

"""
The preamble of the unit's heap rows. `heap_object<T>` is the return type of
every row that makes a `T` with `new`: it does not compile for a class the
compiler calls plain data (trivially copyable and trivially destructible),
which a Julia value is and C++ does not own, and its message
(`replibuild_plain_data`) is how the build tells that refusal from any other.
`del<T>` deletes one, through the class's own `operator delete` and, for a
class with a virtual destructor, the object's dynamic type: the finalizer of
a class with no deleting destructor of its own (`D0`) calls it.
"""
const _HEAP_PREAMBLE = raw"""
// ── Objects made on the heap (see _heap_constructor_plan) ───────────────────
namespace replibuild_force {
template <class T> struct heap_object {
    static_assert(!(std::is_trivially_copyable<T>::value && std::is_trivially_destructible<T>::value),
                  "replibuild_plain_data");
    // Not `type`: the debug info files a typedef under its bare name, and a
    // library's own `type` would be read as this one.
    using replibuild_heap_type = T*;
};
template <class T> void del(T* p) { delete p; }
}
"""

"One heap row's line in the unit: a function that makes the object with `new`."
function _heap_line(f::AbstractDict)::String
    id = Int(f["id"])
    params = String[String(p) for p in f["parameters"]]
    decl = join(["replibuild_force::id<$p> a$(i - 1)" for (i, p) in enumerate(params)], ", ")
    args = join(["static_cast<replibuild_force::id<$p>&&>(a$(i - 1))" for (i, p) in enumerate(params)], ", ")
    t = String(f["type"])
    return "namespace replibuild_new { replibuild_force::heap_object<$t>::replibuild_heap_type n$(id)($decl) { return new $t($args); } }" *
           (get(f, "implicit", false) == true ? "   // the implicit constructor of $t" : "   // $(f["symbol"]) less $(f["omitted"])")
end

"One class's delete row in the unit: `replibuild_force::del<T>` instantiated."
_heap_del_line(t::AbstractString) = "template void replibuild_force::del<$t>($t*);   // delete $t"

"The preamble of the unit's default-argument rows."
const _DEFAULT_ARGUMENT_PREAMBLE = raw"""
// ── Default arguments (see _default_argument_plan) ──────────────────────────
// Each function calls one constructor or member function with a prefix of its
// parameters, so the compiler fills in the defaults the header declares. A
// row whose call the header has no defaults for does not compile and is
// removed before this unit is written. `id<T>` lets any type spelling (a
// function pointer, an array) stand in a declarator.
namespace replibuild_force { template <class T> using id = T; }
// A member function's row also names the member through `nonstatic`, which
// has no overload for a plain function pointer: a STATIC member's row does
// not compile, since its function would take an object the member does not.
// Unevaluated, so naming the member defines nothing.
namespace replibuild_force {
template <class... A> struct nonstatic {
    template <class R, class C> static int m(R (C::*)(A...));
    template <class R, class C> static int mc(R (C::*)(A...) const);
};
}
// A static member's row (`s<id>`, no object) names the member through
// `plainfn`, which has no overload for a member pointer: of a member's two
// rows exactly one compiles, without asking the debug info whether it is
// static (clang 22 does not say so for every one).
namespace replibuild_force {
template <class... A> struct plainfn {
    template <class R> static int f(R (*)(A...));
};
}
"""

"""
    _destructor_line(f) -> String

One row of `_virtual_destructor_plan` in the unit: `v<id>(X* self)`, which is
`delete self` or `self->~X()`, virtual calls the compiler makes. Where the
destructor is protected C++ lets only a class derived from `X` name it, so the
call is made through one the row declares, which adds nothing to `X`: its
destructor has `X`'s vtable slots, and what runs is the object's own. That
class is no record of the library's (`_drop_force_helper_records!`).
"""
function _destructor_line(f::AbstractDict)::String
    (id, t) = (Int(f["id"]), String(f["type"]))
    del = f["ends"] == "delete"
    tail = "   // $(f["symbol"]) through the vtable"
    get(f, "protected", false) == true ||
        return "namespace replibuild_virtual { void v$(id)($t* self) { $(del ? "delete self" : "self->$(f["name"])()"); } }" * tail
    sub = "replibuild_sub$(id)"
    return "namespace replibuild_virtual { struct $sub : $t {}; void v$(id)($t* self) " *
           "{ $(del ? "delete static_cast<$sub*>(self)" : "static_cast<$sub*>(self)->~$sub()"); } }" * tail
end

"""
    _default_argument_line(f; probe = false) -> String

One default-argument row's line in the unit: the function making the short
call. With `probe` (the compile whose IR decides which rows stay), a member
row also has, on the same line, a function the unit keeps only for that
compile: `replibuild_check::c<id>`, making the same call qualified
(`self->Class::f(…)`), so its IR names the member the call resolves to even
when the row's own call is virtual (`_row_selects_its_member`). The line the
library is built from is the one without it. A `virtual` row
(`_virtual_dispatch_plan`) is the member's whole call on the object, in
namespace `replibuild_virtual` (`v<id>`).
"""
function _default_argument_line(f::AbstractDict; probe::Bool = false)::String
    haskey(f, "ends") && return _destructor_line(f)
    id = Int(f["id"])
    params = String[String(p) for p in f["parameters"]]
    decl = join(["replibuild_force::id<$p> a$(i - 1)" for (i, p) in enumerate(params)], ", ")
    args = join(["static_cast<replibuild_force::id<$p>&&>(a$(i - 1))" for (i, p) in enumerate(params)], ", ")
    self = (get(f, "const", false) == true ? "const " : "") * String(f["type"]) * "* self"
    sig = isempty(decl) ? self : "$self, $decl"
    tail = "   // $(f["symbol"]) less $(f["omitted"])"
    if get(f, "ctor", false) == true
        return "namespace replibuild_default { void d$(id)($sig) { ::new (static_cast<void*>(self)) $(f["type"])($args); } }" * tail
    end
    full = join(String[String(p) for p in get(f, "full", params)], ", ")
    if get(f, "static", false) == true
        call = "$(f["type"])::$(f["name"])($args)"
        member = "replibuild_force::plainfn<$full>::f(&$(f["type"])::$(f["name"]))"
        return "namespace replibuild_default { auto s$(id)($decl) -> decltype((void)$member, $call) { return $call; } }" * tail
    end
    ref = _row_ref(f)
    # A member with a ref-qualifier is named by `refargs`, and a `&&` one is
    # called on the object as an rvalue, the only way it can be.
    obj = ref == "&&" ? "static_cast<$(get(f, "const", false) == true ? "const " : "")$(f["type"])&&>(*self)." : "self->"
    call = "$obj$(f["name"])($args)"
    member = "replibuild_force::$(isempty(ref) ? "nonstatic" : "refargs")<$full>::" *
             "$(_member_selector(get(f, "const", false) == true, ref))(&$(f["type"])::$(f["name"]))"
    check = probe ? " namespace replibuild_check { __attribute__((used)) static void c$(id)($sig) " *
                    "{ (void)$obj$(f["type"])::$(f["name"])($args); } }" : ""
    if get(f, "virtual", false) == true
        # The member's whole call on the object, through its vtable
        # (`_virtual_dispatch_plan`).
        return "namespace replibuild_virtual { auto v$(id)($sig) -> decltype((void)$member, $call) { return $call; } }" * check *
               "   // $(f["symbol"]) through the vtable"
    end
    return "namespace replibuild_default { auto d$(id)($sig) -> decltype((void)$member, $call) { return $call; } }" * check * tail
end

"""
    _row_bodies(defined) -> Dict{Tuple{Char,Int},Vector{String}}

The forced unit's row functions in its IR's symbol graph (`_ir_symbol_graph`'s
`defined`: each definition with the names its body mentions), keyed by kind
and row id: `'d'` and `'s'` the default-argument functions
(`replibuild_default::d<id>`, `s<id>`), `'n'` the heap rows
(`replibuild_new::n<id>`), `'c'` a member row's probe-only twin
(`replibuild_check::c<id>`, internal, so its name carries an `L`).
"""
function _row_bodies(defined::AbstractDict)::Dict{Tuple{Char,Int},Vector{String}}
    out = Dict{Tuple{Char,Int},Vector{String}}()
    for (n, refs) in defined
        # ABI tags read by `_forced_row_function`: `s3B5cxx11E`, a static
        # member's short call returning `std::string`.
        r = _forced_row_function(n)
        r === nothing && continue
        (ns, kind, id) = r
        ((ns == "replibuild_default" && kind in ('d', 's')) || (ns == "replibuild_new" && kind == 'n') ||
         (ns == "replibuild_check" && kind == 'c')) || continue
        out[(kind, id)] = String[String(x) for x in refs]
    end
    return out
end

"""
    _row_selects_its_member(bodies, f; heap = false) -> Bool

Whether the call a forced-unit row makes is the member the row is for, as the
compiler resolved it: the body `_row_bodies` read off the probe's IR names
the row's member, any of its constructor variants for a constructor
(`_constructor_variants` of its `C4` key). A constructor row (`d<id>`) and a
heap row (`n<id>`, `heap`) are read directly, as is a static member's
(`s<id>`); a member row on an object through its qualified twin (`c<id>`),
since its own call may be virtual. A row with no body there is not kept.
The overload a shorter call takes is the compiler's choice, never a reading
of the header: with fewer arguments than the member has parameters without
defaults, another overload reached by an implicit conversion compiles in its
place (an enum to `float`, a pointer to `bool`).
"""
function _row_selects_its_member(bodies::AbstractDict, f::AbstractDict; heap::Bool = false)::Bool
    id = Int(f["id"])
    target = String(f["symbol"])
    ctor = heap || get(f, "ctor", false) == true
    key = heap ? ('n', id) : ctor ? ('d', id) : get(f, "static", false) == true ? ('s', id) : ('c', id)
    body = get(bodies, key, nothing)
    body === nothing && return false
    names = ctor ? _constructor_variants(target) : [target]
    return any(in(names), body)
end

"The C++ preamble of the forced unit's member functions: the overload-selecting address helper."
const _INLINE_METHOD_PREAMBLE = raw"""
// ── Forced inline member functions (see generate_inline_definitions) ────────
// Never called. `args<A...>::m(&T::f)` picks, out of `f`'s overload set, the
// member taking exactly (A...) (a static member through the plain function
// pointer overload) and `mc` the `const` one, with the return type deduced:
// a function's mangled name does not carry it. Taking the address odr-uses
// the member, so clang emits its definition into this unit when the header
// has a body for it, and the `used` constant holding the address keeps that
// definition through every optimisation. C++11.
namespace replibuild_force {

template <class... A> struct args {
    template <class R, class C>
    static constexpr auto m(R (C::*f)(A...)) -> R (C::*)(A...) { return f; }
    template <class R>
    static constexpr auto m(R (*f)(A...)) -> R (*)(A...) { return f; }
    template <class R, class C>
    static constexpr auto mc(R (C::*f)(A...) const) -> R (C::*)(A...) const { return f; }
};

}  // namespace replibuild_force
#define RB_FORCE_MEMBER __attribute__((used)) static const auto
"""

"""
One forced member function's line in the unit: its address, held by a `used`
constant. A row marked `by_call` (its overload set holds a function
template, so the address deduces no return type) names the member through a
call (`_pick_definition`).
"""
function _inline_method_line(i::Integer, f::AbstractDict)::String
    params = join(String[String(p) for p in f["parameters"]], ", ")
    ref = _row_ref(f)
    sel = _member_selector(get(f, "const", false) == true, ref)
    helper = isempty(ref) ? "args" : "refargs"
    if get(f, "by_call", false) == true
        fn = "pick_member_$(i)"
        def = _pick_definition(fn, helper, sel, "$(f["type"])::$(f["name"])"; scope = String(f["type"]), kind = :member, ref = ref)
        return "$def RB_FORCE_MEMBER replibuild_member_$(i) = replibuild_force::$fn<$params>(0);   // $(f["symbol"])"
    end
    return "RB_FORCE_MEMBER replibuild_member_$(i) = replibuild_force::$helper<$params>::$sel(" *
           "&$(f["type"])::$(f["name"]));   // $(f["symbol"])"
end

"""
    _no_body_reason(headers, late; nowhere = false) -> String

Why a forced row is skipped when the unit only declares its member: the
headers it is declared in (`headers` less `late`, the headers that only define
members, `_late_headers`) have no body for it. The body may be in another
header of the library that no unit of it used: the DWARF then has no
definition to say where, and the recipe can name it (`_record_unit_headers`).
`nowhere`: a constructor nothing the library loads with defines either.
`left_out`: a header the member's class's members are defined in that the
unit had to leave out (header => why), which is then named instead.
"""
function _no_body_reason(headers, late::AbstractSet{String} = Set{String}(); nowhere::Bool = false,
                         left_out::Union{Nothing,AbstractDict} = nothing)::String
    decl = String[String(h) for h in headers if !(String(h) in late)]
    at = isempty(decl) ? "its header" : join(String["`" * h * "`" for h in decl], ", ")
    head = "declared in $at with no body there" * (nowhere ? ", and defined nowhere the library loads from" : "")
    if left_out !== nothing && !isempty(left_out)
        h = first(sort!(collect(String, keys(left_out))))
        return head * "; its body is in `$h`, which the unit leaves out: $(left_out[h])"
    end
    return head * "; if another header of the library defines it, name that header (the library's umbrella " *
           "header) in [wrap] shim_headers"
end

"""
    _method_skip_reason(f, why, note) -> String

Why a forced member's row did not compile, for `inline_methods.skipped`. A
row named through a call that still did not compile (`by_call`) is a member
no address of the stated type names: `note` is why the call did not compile
(`_pick_notes`).
"""
function _method_skip_reason(f::AbstractDict, why::AbstractString, note::Union{Nothing,AbstractString})::String
    (get(f, "by_call", false) == true && occursin(r"no matching function for call to 'pick_member_\d+'", why)) ||
        return "does not compile: $why"
    params = join(String[String(p) for p in f["parameters"]], ", ")
    return "no overload of `$(f["type"])::$(f["name"])` that takes exactly ($params)" *
           (get(f, "const", false) == true ? " const" : "") * _row_ref(f) * " can be named by its address" *
           (note === nothing ? "" : " (a call with arguments of exactly those types: $note)")
end

"The C++ preamble of the inline-constructor unit: the guarded placement-new helper."
const _INLINE_CTOR_PREAMBLE = raw"""
// ── Forced inline constructors (see generate_inline_constructors) ───────────
// Never called. An explicit instantiation of `ctor<T, A...>` odr-uses T's
// constructor from (A...) through placement new, so clang emits the real
// C1/C2 definitions into this unit. The guard emits nothing for an abstract
// class or a constructor not callable from here (private, protected, deleted,
// or no constructor taking exactly these arguments), so the unit compiles for
// those too. C++11; `-fno-inline` on this unit keeps the constructor a
// definition of its own instead of a body inlined into `go`.
#include <new>
#include <type_traits>

namespace replibuild_force {

template <bool ok, class T, class... A> struct ctor_impl {
    static void go(void* p, A... a) { ::new (p) T(static_cast<A&&>(a)...); }
};
template <class T, class... A> struct ctor_impl<false, T, A...> {
    static void go(void*, A...) {}
};

template <class T, class... A>
void ctor(void* p, A... a) {
    ctor_impl<!std::is_abstract<T>::value && std::is_constructible<T, A...>::value, T, A...>::go(
        p, static_cast<A&&>(a)...);
}

}  // namespace replibuild_force
"""

"""
    _inline_ctor_unit_text(headers, forced) -> String

The unit: one `#include` per header (a name in `<…>` as is, anything else
quoted; absolute paths come from the records' `decl_files`), the preamble, and
one explicit instantiation per forced row, `template void
replibuild_force::ctor<T, A...>(void*, A...);`, the row's symbol beside it.
With `methods` (the inline-method plan's forced rows), the member preamble
and one `RB_FORCE_MEMBER` line per row follow. Every row is exactly one line,
which is how a compiler diagnostic is traced back to its row
(`_unit_row_of_line`).
"""
function _inline_ctor_unit_text(headers::AbstractVector, forced::AbstractVector,
                                methods::AbstractVector = Any[], defaults::AbstractVector = Any[],
                                heap::AbstractVector = Any[], dels::AbstractVector = Any[];
                                probe::Bool = false)::String
    io = IOBuffer()
    println(io, "// Auto-generated by RepliBuild: the library's inline constructors and member functions that no translation unit of it defined")
    for h in headers
        hs = String(h)
        println(io, startswith(hs, "<") ? "#include $hs" : "#include \"$hs\"")
    end
    println(io)
    print(io, _INLINE_CTOR_PREAMBLE)
    println(io)
    if any(f -> !isempty(_row_ref(f)), methods) || any(f -> !isempty(_row_ref(f)), defaults)
        print(io, _REF_MEMBER_PREAMBLE)
        println(io)
    end
    for f in forced
        params = String[String(p) for p in f["parameters"]]
        args = join(vcat([String(f["type"])], params), ", ")
        sig = join(vcat(["void*"], params), ", ")
        println(io, "template void replibuild_force::ctor<$args>($sig);   // $(f["symbol"])")
    end
    if !isempty(methods)
        println(io)
        print(io, _INLINE_METHOD_PREAMBLE)
        println(io)
        if any(f -> get(f, "by_call", false) == true, methods)
            print(io, _OVERLOAD_PICK_PREAMBLE)
            println(io)
            if any(f -> get(f, "by_call", false) == true && !isempty(_row_ref(f)), methods)
                print(io, _REF_PICK_PREAMBLE)
                println(io)
            end
        end
        for (i, f) in enumerate(methods)
            println(io, _inline_method_line(i - 1, f))
        end
    end
    if !isempty(defaults) || !isempty(heap)
        println(io)
        print(io, _DEFAULT_ARGUMENT_PREAMBLE)
        println(io)
        for f in defaults
            println(io, _default_argument_line(f; probe = probe))
        end
    end
    if !isempty(heap) || !isempty(dels)
        println(io)
        print(io, _HEAP_PREAMBLE)
        println(io)
        for f in heap
            println(io, _heap_line(f))
        end
        for t in dels
            println(io, _heap_del_line(t))
        end
    end
    return String(take!(io))
end

"The headers the unit includes: `[wrap] shim_headers` first (the library's umbrella, where one is configured), then every forced record's headers."
_inline_ctor_headers(config::RepliBuildConfig, forced::AbstractVector) =
    unique(vcat(String[String(h) for h in config.wrap.shim_headers],
                sort!(unique(String[String(h) for f in forced for h in f["headers"]]))))

"How many rows `generate_inline_definitions` first tries together when it must find the ones that do not compile."
const _ALONE_GROUP_SIZE = 16

"""
    _alone_verdicts(probe, n; group = _ALONE_GROUP_SIZE) -> Vector{Union{Nothing,String}}

For each of `n` rows, what `probe` says of the row tried alone: `nothing` when
it compiles, else its error. `probe(rows, round, k)` compiles the rows whose
indices it is given together (`round` and `k` number the call, for a file
name) and returns `nothing` or an error.

Every compile of the forced unit parses the whole include block, and few rows
fail: 73 of Jolt's 2,139 constructors, which one compile per row turned into
2,139 compiles and most of a ten-minute build (2026-11-17). So the rows are
tried `group` at a time, each round in parallel: a group that compiles clears
every row in it, and one that does not is halved and tried again, down to
single rows. Only a row tried alone is ever given an error, so the verdicts
are those of one compile per row wherever rows that compile together also
compile apart, which holds for explicit instantiations and address-of
initialisers: adding one cannot make another's errors go away. Where it does
not hold, the row is kept, and the unit compiled whole is what decides.
"""
function _alone_verdicts(probe, n::Int; group::Int = _ALONE_GROUP_SIZE)
    bad = Vector{Union{Nothing,String}}(nothing, n)
    groups = Vector{Int}[collect(g) for g in Iterators.partition(1:n, max(group, 1))]
    round = 0
    while !isempty(groups)
        round += 1
        verdicts = Vector{Union{Nothing,String}}(nothing, length(groups))
        let groups = groups, round = round
            Threads.@threads for k in eachindex(groups)
                verdicts[k] = probe(groups[k], round, k)
            end
        end
        next = Vector{Int}[]
        for (k, g) in enumerate(groups)
            verdicts[k] === nothing && continue
            if length(g) == 1
                bad[g[1]] = verdicts[k]
            else
                h = length(g) ÷ 2
                push!(next, g[1:h], g[h+1:end])
            end
        end
        groups = next
    end
    return bad
end

"The sidecar naming the forced definitions' symbols, read at link time (`_forced_constructor_symbols`)."
_forced_symbols_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "replibuild_ctors.json")

"The row a line of the unit states: `(:ctor, k)`, `(:method, k)`, `(:default, k)`, `(:heap, k)` or `(:del, k)`, 1-based in its list, else `nothing`."
function _unit_row_of_line(text::AbstractString)
    rows = Dict{Int,Tuple{Symbol,Int}}()
    nc = 0
    nm = 0
    nd = 0
    nh = 0
    nx = 0
    for (i, line) in enumerate(split(text, '\n'))
        if startswith(line, "template void replibuild_force::ctor<")
            rows[i] = (:ctor, nc += 1)
        elseif startswith(line, "RB_FORCE_MEMBER replibuild_member_") ||
               (startswith(line, "namespace replibuild_force { ") && occursin(" RB_FORCE_MEMBER replibuild_member_", line))
            # The second form: a member named through a call, its helper first.
            rows[i] = (:method, nm += 1)
        elseif startswith(line, "namespace replibuild_default { ") || startswith(line, "namespace replibuild_virtual { ")
            # A virtual-call row is one of the default-argument list's
            # (`_virtual_dispatch_plan`), written in its place.
            rows[i] = (:default, nd += 1)
        elseif startswith(line, "namespace replibuild_new { ")
            rows[i] = (:heap, nh += 1)
        elseif startswith(line, "template void replibuild_force::del<")
            rows[i] = (:del, nx += 1)
        end
    end
    return rows
end

# The forced unit's own definitions with external linkage: the default-argument
# entry points (`namespace replibuild_default`), the virtual calls the vtable
# op does not carry (`namespace replibuild_virtual`) and the functions that
# make an object with `new` (`namespace replibuild_new`). Everything else it writes is
# a template instantiation or a `static`.
_is_forced_unit_own(symbol::AbstractString) =
    startswith(symbol, "_ZN18replibuild_default") || startswith(symbol, "_ZN14replibuild_new") ||
    startswith(symbol, "_ZN18replibuild_virtual")

"""
    _foreign_strong_definitions(ir_path) -> Vector{String}

The strong definitions (`_strong_definitions`) in the forced unit's IR that
are not the unit's own. The unit only INCLUDES the library's headers, so each
of these was defined by a header: an implementation file meant for one
translation unit (fmt's `format-inl.h` without `FMT_HEADER_ONLY`, clipper2's
`clipper.export.h`). The library's own unit already defines them, and linking
the forced unit beside it fails with "multiple definition of" (fmt and
clipper2 did not build, 2026-11-21).
"""
_foreign_strong_definitions(ir_path::AbstractString)::Vector{String} =
    filter!(!_is_forced_unit_own, _strong_definitions(ir_path))

"""
    _inlined_constructor_rows(probe_ir, forced, first_id, tried; demangle = _demangle) -> Vector{Dict}

The forced constructors whose definition did not come out of the unit
although its guard accepted them: a constructor declared
`__attribute__((always_inline))` (reactphysics3d's `RP3D_FORCE_INLINE`,
Eigen's `EIGEN_ALWAYS_INLINE`) is inlined into the placement-new helper
whatever `-fno-inline` says, so the unit has `ctor_impl<true, T, A...>::go`
with the constructor's body in it and no `C1`/`C2` for the wrapper to call.
So does a trivial one (concurrencpp's `vtable(const vtable&) = default`, a
copy of bytes), which the old report also called "declined".

For each such row of `forced` (none of its variants defined or declared in
the unit's IR at `probe_ir`: a constructor the library defines out of line is
declared there, and is the library's; `go` of the accepted branch defined for
exactly its type and
parameters), a default-argument row that makes the whole call
(`replibuild_default::d<id>(T* self, A...)`, `omitted` 0, `inlined`): a plain
function of the unit, so a symbol even with the constructor inlined into it,
which takes the constructor's identity on the second extraction
(`_apply_default_argument_identity!`). A row the guard declined (an abstract
class, a constructor not callable with exactly those arguments) has the other
branch's `go` and gets none. Rows already in `tried` are not asked again; the
ones returned are added to it. Ids from `first_id`.
"""
function _inlined_constructor_rows(probe_ir::AbstractString, forced::AbstractVector, first_id::Integer,
                                   tried::AbstractSet{String}; demangle = _demangle)
    rows = Dict{String,Any}[]
    (isempty(forced) || !isfile(probe_ir)) && return rows
    (defined, declared) = _ir_defined_declared(probe_ir)
    accepted = Set{String}()
    for d in defined
        startswith(d, "_ZN16replibuild_force9ctor_implILb1E") || continue
        dm = demangle(d)
        dm === nothing || push!(accepted, _without_abi_tags(String(dm)))
    end
    isempty(accepted) && return rows
    id = Int(first_id)
    for f in forced
        sym = String(f["symbol"])
        # Defined: emitted. Only declared: defined out of line by the library
        # (one it keeps hidden, which the unit's link makes exportable).
        # Neither: inlined into `go`.
        v = _constructor_variants(sym)
        (sym in tried || any(in(defined), v) || any(in(declared), v)) && continue
        t = String(f["type"])
        params = String[String(p) for p in f["parameters"]]
        go = "replibuild_force::ctor_impl<" * join(vcat(["true", t], params), ", ") * ">::go(" *
             join(vcat(["void*"], params), ", ") * ")"
        go in accepted || continue
        dm = demangle(sym)
        sp = dm === nothing ? nothing : _method_spelling(dm)
        (sp === nothing || !sp.structor) && continue
        push!(tried, sym)
        push!(rows, Dict{String,Any}(
            "class" => f["class"], "symbol" => sym, "type" => t, "name" => sp.name, "ctor" => true,
            "const" => false, "parameters" => params, "full" => params, "omitted" => 0,
            "headers" => f["headers"], "defined" => false, "inlined" => true,
            "demangled" => String(dm), "id" => id))
        id += 1
    end
    return rows
end

"""
    generate_inline_definitions(config, cpp_files, plan, mplan) -> (cpp_files, plan, mplan)

Write the forced unit for the constructor plan's and the member-function
plan's `forced` rows (`_inline_constructor_plan`, `_inline_method_plan`) and
the default-argument candidates (`_default_argument_plan`) under the build
cache and append it to `cpp_files`; each plan comes back with the rows the
unit could not keep moved to `skipped`, and the default-argument plan with
the rows that compiled as `bound`, each with its function's symbol (`shim`).

The unit is compiled whole to IR. When that fails, every row a diagnostic
names (`_unit_bad_lines`: each row is one line) is skipped with the
compiler's error and the unit is compiled again. Before any of that the
include block is compiled by itself: when it fails, each header is checked
alone, in parallel, and dropped from every row where it does not compile on
its own (a row left with no header is skipped for that reason, never as a
row that "does not compile"). When the rows' diagnostics name no row, the
same header check runs if it has not and the include block does not compile
(in one that does, no header is at fault), and each remaining constructor is
checked alone, in parallel (in groups first, halved where one fails, so a
row that compiles rarely costs a compile of its own); if that still leaves
errors naming no row, each member function is, and then each
default-argument, heap and delete row. A header the unit's IR shows to define
a function of the library's own leaves the unit: found by compiling each
header by itself, then in the include block itself
(`_defining_headers_in_block`). From the IR of the unit that compiles, a
member function the unit only DECLARES has no body in its header (an
out-of-line member the library keeps hidden, or one defined in a file this
build does not compile): taking its address would leave the library with an
undefined symbol, so the row is skipped. A C++ package only; nothing
forced returns `cpp_files` as given and removes a stale unit's sidecar. The
symbols of the kept rows are written beside the unit for the link
(`_forced_exportable_ir`). A whole-call row (`_inlined_constructor_rows`)
takes the next id after the default-argument rows', from `first_row` when
there are none (a graph library's range, `GeneratedUnits`' `row_base`).
"""
function generate_inline_definitions(config::RepliBuildConfig, cpp_files::Vector{String},
                                     plan::AbstractDict, mplan::AbstractDict,
                                     dplan::AbstractDict = Dict{String,Any}("candidates" => Any[]);
                                     provides::Union{Nothing,AbstractSet{String}} = nothing,
                                     heap::Union{Nothing,AbstractDict} = nothing,
                                     late_headers::AbstractSet{String} = Set{String}(),
                                     first_row::Integer = 0)
    copyrows(p, k) = Dict{String,Any}[Dict{String,Any}(f) for f in get(p, k, Any[])]
    forced = copyrows(plan, "forced")
    skipped = copyrows(plan, "skipped")
    mforced = copyrows(mplan, "forced")
    mskipped = copyrows(mplan, "skipped")
    # The default-argument rows (`_default_argument_plan`): most of them are
    # calls the header has no defaults for, dropped below without a word.
    dforced = copyrows(dplan, "candidates")
    # The heap rows (`_heap_constructor_plan`): one per constructor and
    # prefix, `new T(args…)`. A plain-data class refuses all of its rows
    # (`replibuild_plain_data`) and is a Julia value; a call the header has no
    # defaults for is dropped without a word, as a default-argument row is.
    # `heap` comes back with `bound`, `plain`, `skipped` and `deleters`.
    hforced = heap === nothing ? Dict{String,Any}[] : copyrows(heap, "candidates")
    hplain = Set{String}()
    hskipped = Dict{String,Any}[]
    hdels = Dict{String,String}()                 # class => its delete row's symbol
    dels_bad = Set{String}()                      # types whose delete row did not compile
    ends_why = Dict{String,String}()              # destructor row's symbol => why it did not (`_unbound_destructors`)
    del_types() = String[t for t in sort!(unique(String[String(f["type"]) for f in hforced])) if !(t in dels_bad)]
    function heap_done!()
        heap === nothing && return
        heap["candidates"] = Any[]
        heap["bound"] = Any[f for f in hforced]
        heap["plain"] = sort!(collect(hplain))
        heap["skipped"] = Any[x for x in hskipped]
        heap["deleters"] = hdels
        return
    end
    result() = (Dict{String,Any}("forced" => forced, "skipped" => skipped),
                Dict{String,Any}("forced" => mforced, "skipped" => mskipped),
                isempty(ends_why) ? Dict{String,Any}("candidates" => Any[], "bound" => dforced) :
                                    Dict{String,Any}("candidates" => Any[], "bound" => dforced, "ends_why" => ends_why))
    # A default-argument row that does not compile is left out without a word,
    # as most have no default to use; a destructor's is said (`ends_why`).
    function drop_default!(bad_default)
        for (k, why) in bad_default
            haskey(dforced[k], "ends") && (ends_why[String(dforced[k]["symbol"])] = "does not compile: $why")
        end
        dforced = Dict{String,Any}[f for (k, f) in enumerate(dforced) if !haskey(bad_default, k)]
        return
    end
    cache_dir = get_cache_path(config)
    mkpath(cache_dir)
    unit_path = joinpath(cache_dir, "replibuild_ctors.cpp")
    rm(_forced_symbols_path(config); force = true)
    if !(config.wrap.language == :cpp && !(isempty(forced) && isempty(mforced) && isempty(dforced) && isempty(hforced)))
        empty!(dforced)
        empty!(hforced)
        heap_done!()
        return (cpp_files, result()...)
    end

    probe = joinpath(cache_dir, "replibuild_ctors_probe.cpp")
    probe_ir = joinpath(cache_dir, "replibuild_ctors_probe.ll")
    # The umbrella: `[wrap] shim_headers`, included first in the unit and
    # beside every header probed. A local copy, because one of them can turn
    # out to be a header the unit must not include (`drop_defining_headers!`).
    shim_headers = String[String(h) for h in config.wrap.shim_headers]
    # A header that only defines a record's members comes last (`_include_block`).
    # The headers only an `implicit` heap row brings (`_implicit_constructor_rows`)
    # follow all the others, so every other row is judged as it is without them.
    is_implicit(f) = get(f, "implicit", false) == true
    function unit_headers(rows)
        block = _include_block(shim_headers, String[String(h) for f in rows if !is_implicit(f) for h in f["headers"]], late_headers)
        return unique(vcat(block, _include_block(String[], String[String(h) for f in rows if is_implicit(f) for h in f["headers"]], late_headers)))
    end
    # Those rows are a guess the compiler answers, so the unit never fails for
    # one: they all leave where the unit cannot be settled with them.
    function drop_implicit!()
        any(is_implicit, hforced) || return false
        hforced = Dict{String,Any}[h for h in hforced if !is_implicit(h)]
        return true
    end
    # Such a header the unit had to leave out, per class: the header and why,
    # for the reason a member it defines is then skipped with (`_no_body_reason`).
    left_out_of = Dict{String,Dict{String,String}}()
    function note_left_out!(bad, why)
        for f in vcat(forced, mforced, dforced, hforced), h in f["headers"]
            (haskey(bad, h) && h in late_headers) || continue
            get!(() -> Dict{String,String}(), left_out_of, String(get(f, "class", "")))[String(h)] = why(h)
        end
    end
    row(f) = Dict{String,Any}("class" => f["class"], "symbol" => f["symbol"])
    # Keep the rows `reason_of` answers `nothing` for; skip the rest, named.
    function drop!(rows, into, reason_of)
        keep = Dict{String,Any}[]
        for (k, f) in enumerate(rows)
            r = reason_of(k, f)
            r === nothing ? push!(keep, f) : push!(into, merge(row(f), Dict{String,Any}("reason" => r)))
        end
        return keep
    end
    # `probe`: the text the rows are judged by, whose member rows carry their
    # qualified twins (`_default_argument_line`); same lines, same rows.
    unit_text(; probe::Bool = false) = _inline_ctor_unit_text(unit_headers(vcat(forced, mforced, dforced, hforced)),
                                         forced, mforced, dforced, hforced, del_types(); probe = probe)
    # Each row of `rows` (all of one `kind`, `_unit_row_of_line`'s) compiled
    # alone (`-fsyntax-only`) under the unit's whole include block: the
    # compiler's first error line per row, or `nothing`. The rows are tried in
    # groups first (`_alone_verdicts`); a row's verdict and its text are still
    # its own compile's, from the same file name (the error line can name it).
    function alone(rows, kind::Symbol)
        all_headers = unit_headers(vcat(forced, mforced, dforced, hforced))
        at(k, g) = k === kind ? rows[g] : Any[]
        tag = (ctor = "c", method = "m", default = "a", heap = "n", del = "x")[kind]
        return _alone_verdicts(length(rows)) do g, round, k
            path = joinpath(cache_dir, length(g) == 1 ? "replibuild_ctors_probe_$(tag)_$(g[1]).cpp" :
                                                        "replibuild_ctors_probe_$(tag)_g$(round)_$(k).cpp")
            text = _inline_ctor_unit_text(all_headers, at(:ctor, g), at(:method, g), at(:default, g),
                                          at(:heap, g), at(:del, g); probe = true)
            (rok, rout) = _unit_probe(config, path, text)
            rm(path; force = true)
            return rok ? nothing : _first_error_line(rout)
        end
    end
    # Each header alone (the umbrella beside it, as in the unit), in parallel;
    # one that does not compile on its own leaves every row's list, and a row
    # left with none is skipped for that reason. Done once.
    headers_checked = false
    function check_headers!()
        headers_checked && return
        headers_checked = true
        all_rows = vcat(forced, mforced, dforced, hforced)
        hs = sort!(unique(String[h for f in all_rows for h in f["headers"]]))
        verdict = Vector{Union{Nothing,String}}(nothing, length(hs))
        Threads.@threads for i in eachindex(hs)
            path = joinpath(cache_dir, "replibuild_ctors_probe_h_$(i).cpp")
            ctx = _header_context(hs[i], all_rows, late_headers)
            (hok, hout) = _unit_probe(config, path, _inline_ctor_unit_text(vcat(shim_headers, ctx, [hs[i]]), Any[]))
            hok || (verdict[i] = _first_error_line(hout))
            rm(path; force = true)
        end
        bad_header = Dict{String,String}(hs[i] => verdict[i] for i in eachindex(hs) if verdict[i] !== nothing)
        isempty(bad_header) && return
        note_left_out!(bad_header, h -> "it does not compile after its class's header: $(bad_header[h])")
        for f in vcat(forced, mforced, dforced, hforced)
            f["was_headers"] = f["headers"]
            f["headers"] = String[h for h in f["headers"] if !haskey(bad_header, h)]
        end
        function no_header(_, f)
            isempty(f["headers"]) || return nothing
            h = first(sort!(String[x for x in f["was_headers"] if haskey(bad_header, x)]))
            return "its header does not compile on its own ($(basename(h)): $(bad_header[h]))"
        end
        forced = drop!(forced, skipped, no_header)
        mforced = drop!(mforced, mskipped, no_header)
        dforced = Dict{String,Any}[f for f in dforced if !isempty(f["headers"])]
        hforced = Dict{String,Any}[f for f in hforced if !isempty(f["headers"])]
        foreach(f -> delete!(f, "was_headers"), vcat(forced, mforced, dforced, hforced))
        return
    end
    # A header that DEFINES functions or variables with external linkage is an
    # implementation file: the library's own unit includes it once, and the
    # forced unit including it again defines each of them a second time
    # (`_foreign_strong_definitions`). Each header is compiled to IR: an
    # umbrella header after the umbrella headers kept before it, a row's
    # header beside the umbrella that is left, in parallel; one that defines
    # such a symbol leaves the umbrella or every row's list, and a row left
    # with no header is skipped for that reason.
    # Asked only when the unit's own IR shows such a definition. True when a
    # header was dropped, so the rows are judged again without it.
    dropped_defining = Dict{String,String}()     # header => one symbol it defines
    # The headers of `bad` (header => a symbol it defines) leave the umbrella
    # and every row; a row left with none is skipped for that reason.
    function leave_out_defining!(bad)
        isempty(bad) && return false
        merge!(dropped_defining, bad)
        filter!(h -> !haskey(bad, h), shim_headers)
        note_left_out!(bad, h -> "it defines what the library's own unit defines ($(_demangled_or_self(bad[h])))")
        for f in vcat(forced, mforced, dforced, hforced)
            f["was_headers"] = f["headers"]
            f["headers"] = String[h for h in f["headers"] if !haskey(bad, h)]
        end
        function no_header(_, f)
            isempty(f["headers"]) || return nothing
            h = first(sort!(String[x for x in f["was_headers"] if haskey(bad, x)]))
            return "its header defines functions the library's own unit defines ($(basename(h)): " *
                   "$(_demangled_or_self(bad[h]))), and a second inclusion would define them twice"
        end
        forced = drop!(forced, skipped, no_header)
        mforced = drop!(mforced, mskipped, no_header)
        dforced = Dict{String,Any}[f for f in dforced if !isempty(f["headers"])]
        hforced = Dict{String,Any}[f for f in hforced if !isempty(f["headers"])]
        foreach(f -> delete!(f, "was_headers"), vcat(forced, mforced, dforced, hforced))
        return true
    end
    # What `headers` define that is the library's own, or `nothing` where they
    # do not compile.
    function definitions_of(headers, tag)
        path = joinpath(cache_dir, "replibuild_ctors_probe_d_$(tag).cpp")
        ir = joinpath(cache_dir, "replibuild_ctors_probe_d_$(tag).ll")
        (dok, _) = _unit_probe(config, path, _inline_ctor_unit_text(headers, Any[]); ir = ir)
        found = dok && isfile(ir) ? _foreign_strong_definitions(ir) : nothing
        rm(path; force = true)
        rm(ir; force = true)
        return found
    end
    # The headers the check below could not judge, because they do not compile
    # in its smaller context, or cleared and that bring a definition back
    # through a header they include: judged where the unit includes them.
    drop_defining_in_block!() = leave_out_defining!(
        _defining_headers_in_block(definitions_of, unit_headers(vcat(forced, mforced, dforced, hforced))))
    function drop_defining_headers!()
        # `nothing`, too, for one that does not compile here: it is not
        # judged, and `drop_defining_in_block!` is what judges it.
        function defines(headers, tag)
            found = definitions_of(headers, tag)
            return found === nothing || isempty(found) ? nothing : first(found)
        end
        bad = Dict{String,String}()
        # The umbrella in its own order, each header after the ones kept
        # before it: an umbrella header may not compile by itself (clipper2's
        # `clipper.export.h` uses what `clipper.h` declares), and judged alone
        # it could not be judged at all, stayed in, and every row's header
        # was then blamed for what it defines. The ones kept define nothing,
        # so whatever this compile defines is the last header's.
        kept = String[]
        for (i, h) in enumerate(copy(shim_headers))
            d = defines(vcat(kept, [h]), "u$(i)")
            d === nothing ? push!(kept, h) : (bad[h] = d)
        end
        empty!(shim_headers)
        append!(shim_headers, kept)
        all_rows = vcat(forced, mforced, dforced, hforced)
        hs = sort!(unique(String[h for f in all_rows for h in f["headers"]]))
        verdict = Vector{Union{Nothing,String}}(nothing, length(hs))
        Threads.@threads for i in eachindex(hs)
            # A late header after its class's headers, and blamed only for
            # what they do not define by themselves (`_header_context`).
            ctx = _header_context(hs[i], all_rows, late_headers)
            verdict[i] = defines(vcat(shim_headers, ctx, [hs[i]]), "h$(i)")
            (verdict[i] !== nothing && !isempty(ctx) && defines(vcat(shim_headers, ctx), "x$(i)") !== nothing) &&
                (verdict[i] = nothing)
        end
        for i in eachindex(hs)
            verdict[i] === nothing || (bad[hs[i]] = verdict[i])
        end
        return leave_out_defining!(bad)
    end
    # A header source (`[compile] header_sources`) is compiled once, by itself: no
    # row includes it, and a row whose every header was one is skipped with
    # that reason. Known up front, where `drop_defining_headers!` below finds
    # such a header only after the unit has defined its functions again.
    units = _header_source_paths(config)
    if !isempty(units)
        for f in vcat(forced, mforced, dforced, hforced)
            hs = String[String(h) for h in f["headers"]]
            keep = String[h for h in hs if !_is_header_source(units, h)]
            (isempty(keep) && !isempty(hs)) && (f["header_source"] = first(hs))
            f["headers"] = keep
        end
        in_unit(_, f) = haskey(f, "header_source") ?
            "its header is in [compile] header_sources ($(basename(String(f["header_source"])))), which is " *
            "compiled once, by itself, and included by no other unit" : nothing
        forced = drop!(forced, skipped, in_unit)
        mforced = drop!(mforced, mskipped, in_unit)
        dforced = Dict{String,Any}[f for f in dforced if !haskey(f, "header_source")]
        hforced = Dict{String,Any}[f for f in hforced if !haskey(f, "header_source")]
    end
    # The include block by itself, before any row is judged: a header that
    # is half of a pair (Jolt's `WrapShaderBegin.h` opens namespaces its
    # partner closes) leaves every header after it inside its scope, and the
    # errors then land on the lines of rows that are fine. Judged first, each
    # of those rows was skipped as "does not compile" (1,944 of Jolt's
    # constructors, every one its HelloWorld needs) before the per-header
    # check, which ran only once no row was named, could see the culprit.
    block_compiles() = first(_unit_probe(config, probe, _inline_ctor_unit_text(
        unit_headers(vcat(forced, mforced, dforced, hforced)), Any[])))
    # A header only the implicit rows bring, and that does not compile after the
    # others, takes those rows with it and nothing else.
    if any(is_implicit, hforced) && !block_compiles()
        implicit = Dict{String,Any}[h for h in hforced if is_implicit(h)]
        drop_implicit!()
        base = unit_headers(vcat(forced, mforced, dforced, hforced))
        if first(_unit_probe(config, probe, _inline_ctor_unit_text(base, Any[])))
            extra = setdiff(sort!(unique(String[h for f in implicit for h in f["headers"]])), base)
            fits = Vector{Bool}(undef, length(extra))
            Threads.@threads for i in eachindex(extra)
                path = joinpath(cache_dir, "replibuild_ctors_probe_i_$(i).cpp")
                fits[i] = first(_unit_probe(config, path, _inline_ctor_unit_text(vcat(base, [extra[i]]), Any[])))
                rm(path; force = true)
            end
            bad = Set{String}(extra[i] for i in eachindex(extra) if !fits[i])
            append!(hforced, Dict{String,Any}[h for h in implicit if !any(in(bad), h["headers"])])
            block_compiles() || drop_implicit!()
        end
    end
    block_compiles() || check_headers!()
    text = unit_text()
    ok = false
    msg = ""
    # What was tried once no diagnostic named a row: 0 nothing yet, 1 the
    # headers and each constructor alone, 2 each member function alone, 3 each
    # default-argument, heap and delete row alone.
    stage = 0
    # The constructors already given a whole-call row (`_inlined_constructor_rows`).
    inlined_tried = Set{String}()
    # A heap row that does not compile (row => why). Plain data is the class's
    # answer, for every row of it: only its first row's line is named (the
    # assertion fires once per class).
    function drop_heap!(bad_heap)
        for (k, why) in bad_heap
            h = hforced[k]
            is_implicit(h) && continue           # plain data, abstract, no usable default constructor
            if occursin("replibuild_plain_data", why)
                push!(hplain, String(h["class"]))
            elseif Int(h["omitted"]) == 0
                push!(hskipped, merge(row(h), Dict{String,Any}("reason" => "does not compile: $why")))
            end
        end
        hforced = Dict{String,Any}[h for (k, h) in enumerate(hforced)
                                   if !haskey(bad_heap, k) && !(String(h["class"]) in hplain)]
        return
    end
    # Judged three times at most: as planned, then without the headers the
    # unit showed to be implementation files, found by themselves and, where
    # that leaves a definition, in the include block.
    for pass in 1:3
    for round in 1:16
        round == 13 && drop_implicit!() && (text = unit_text())
        (isempty(forced) && isempty(mforced) && isempty(dforced) && isempty(hforced)) && break
        ptext = unit_text(probe = true)
        (ok, out) = _unit_probe(config, probe, ptext; ir = probe_ir)
        if ok
            # A constructor the guard accepted and the unit still did not
            # define was inlined into the helper (`always_inline`): its whole
            # call becomes a function of the unit, judged next round like
            # any default-argument row (`_inlined_constructor_rows`).
            extra = _inlined_constructor_rows(probe_ir, forced,
                                              maximum((Int(f["id"]) for f in dforced); init = Int(first_row) - 1) + 1,
                                              inlined_tried)
            isempty(extra) && break
            append!(dforced, extra)
            text = unit_text()
            continue
        end
        bad = _unit_bad_lines(out, probe)
        rows = _unit_row_of_line(ptext)
        bad_ctor = Dict{Int,String}()
        bad_method = Dict{Int,String}()
        bad_default = Dict{Int,String}()
        bad_heap = Dict{Int,String}()
        bad_del = Set{Int}()
        for (line, why) in bad
            r = get(rows, line, nothing)
            r === nothing && continue
            r[1] === :default ? (bad_default[r[2]] = why) :
            r[1] === :heap ? (bad_heap[r[2]] = why) :
            r[1] === :del ? push!(bad_del, r[2]) :
                ((r[1] === :ctor ? bad_ctor : bad_method)[r[2]] = why)
        end
        if !isempty(bad_default)
            # No default for the omitted parameters (or an ambiguous call):
            # the expected outcome for most rows, so nothing is recorded.
            drop_default!(bad_default)
        end
        # The delete rows as the unit was written, before this round drops a
        # plain class's heap rows below: a delete row is named by its index.
        dl = isempty(bad_del) ? String[] : del_types()
        if !isempty(bad_heap)
            drop_heap!(bad_heap)
        end
        if !isempty(bad_del)
            foreach(k -> push!(dels_bad, dl[k]), bad_del)
        end
        if !(isempty(bad_ctor) && isempty(bad_method))
            # A member whose address deduces no return type, because its
            # overload set also holds a function template, is named through
            # a call next round (`_inline_method_line`), not skipped.
            for (k, why) in collect(bad_method)
                f = mforced[k]
                (get(f, "by_call", false) != true && _address_deduction_failed(why)) || continue
                f["by_call"] = true
                delete!(bad_method, k)
            end
            mnotes = Dict{Int,String}()
            for (line, note) in _pick_notes(out, probe)
                r = get(rows, line, nothing)
                (r !== nothing && r[1] === :method) && (mnotes[r[2]] = note)
            end
            forced = drop!(forced, skipped, (k, _) -> haskey(bad_ctor, k) ? "does not compile: $(bad_ctor[k])" : nothing)
            mforced = drop!(mforced, mskipped, (k, f) -> haskey(bad_method, k) ?
                                                         _method_skip_reason(f, bad_method[k], get(mnotes, k, nothing)) : nothing)
        elseif !(isempty(bad_default) && isempty(bad_heap) && isempty(bad_del))
            # Only default-argument, heap or delete rows were named this round.
        elseif stage == 0
            stage = 1
            # No row is named: a header (`check_headers!`), when the include
            # block does not compile. One that does is no row's trouble, and
            # its headers are not asked by themselves: a header that compiles
            # only after another one would leave, and its rows with it.
            headers_checked || block_compiles() || check_headers!()
            # ...then each remaining constructor alone, against every header
            # that compiles, in parallel: a class template's specialization
            # needs its arguments' headers too. A constructor's error sits
            # inside the placement-new helper and clang prints no note for the
            # explicit instantiation that asked for it, so no line names its
            # row; a member function's address is taken ON its row.
            bc = alone(forced, :ctor)
            forced = drop!(forced, skipped, (k, _) -> bc[k] === nothing ? nothing : "does not compile: $(bc[k])")
        elseif stage == 1
            stage = 2
            bm = alone(mforced, :method)
            for (k, v) in enumerate(bm)
                (v !== nothing && get(mforced[k], "by_call", false) != true && _address_deduction_failed(v)) || continue
                mforced[k]["by_call"] = true            # named through a call next round, as above
                bm[k] = nothing
            end
            mforced = drop!(mforced, mskipped, (k, f) -> bm[k] === nothing ? nothing : _method_skip_reason(f, bm[k], nothing))
        elseif stage == 2
            stage = 3
            # A row that calls a constructor or a destructor whose definition
            # does not compile (`ring(const ring&) = default` over a
            # `std::vector` of a type C++ only moves; `del<T>` of a class whose
            # destructor is protected): the error is in that definition or in
            # the helper, and no note names the row. All three asked under one
            # include block, before any of them is dropped.
            dl = del_types()
            (bd, bh, bx) = (alone(dforced, :default), alone(hforced, :heap), alone(dl, :del))
            drop_default!(Dict{Int,String}(k => v for (k, v) in enumerate(bd) if v !== nothing))
            drop_heap!(Dict{Int,String}(k => v for (k, v) in enumerate(bh) if v !== nothing))
            foreach(k -> bx[k] === nothing || push!(dels_bad, dl[k]), eachindex(dl))
        else
            msg = _first_error_line(out)
            drop_implicit!() || break
        end
        text = unit_text()
    end
        (ok && pass < 3 && isfile(probe_ir) && !isempty(_foreign_strong_definitions(probe_ir))) || break
        (pass == 1 && drop_defining_headers!()) || drop_defining_in_block!() || break
        ok = false
        stage = 0                    # another include block: its rows are judged afresh
        text = unit_text()
    end
    if !ok
        forced = drop!(forced, skipped, (_, _) -> "the unit did not compile: $msg")
        mforced = drop!(mforced, mskipped, (_, _) -> "the unit did not compile: $msg")
        dforced = Dict{String,Any}[]
        hforced = Dict{String,Any}[]
    end
    if ok && isfile(probe_ir)
        # Whatever the header check could not attribute: a unit that still
        # defines a function of the library's is not linked into it.
        left = _foreign_strong_definitions(probe_ir)
        if !isempty(left)
            why = "the unit would define a function the library's own unit defines ($(_demangled_or_self(first(left))))"
            forced = drop!(forced, skipped, (_, _) -> why)
            mforced = drop!(mforced, mskipped, (_, _) -> why)
            dforced = Dict{String,Any}[]
            hforced = Dict{String,Any}[]
        end
    end
    if !isempty(dropped_defining)
        println("  forced unit: left out $(length(dropped_defining)) header(s) that define functions with external linkage " *
                "(implementation files, for one translation unit): " *
                join(sort!(String[basename(h) for h in keys(dropped_defining)]), ", "))
    end
    # What each row's definition reaches, through the unit's own definitions,
    # that nothing the library loads with defines (`_unit_reach` over the
    # unit's IR, against `provides`: the library's own linked IR, hidden
    # definitions included, and the libraries it loads with). The relink of
    # a unit with one such reference fails its load check, and the whole unit
    # was refused for one row: ROOT's `TProtoClass(TProtoClass*)` (a
    # constructor declared and defined nowhere) and MathCore's inline
    # `MersenneTwisterEngine::IntRndm()`, which calls `IntRndm_impl()`,
    # defined nowhere. A definition the library has but keeps hidden is
    # provided (the unit's link makes it exportable: llama.cpp's
    # constructors). Without `provides` (PE, or a library whose load
    # closure could not be read) a member only declared in the unit is
    # skipped, as before, and the relink is the last check.
    graph = (ok && isfile(probe_ir)) ? _ir_symbol_graph(probe_ir) : nothing
    reach = (graph === nothing || provides === nothing) ? nothing : _unit_reach(graph, provides)
    function needs(roots, own, f)
        reach === nothing && return nothing
        x = reach(roots)
        x === nothing && return nothing
        x in own && return _no_body_reason(f["headers"], late_headers; nowhere = true,
                                           left_out = get(left_out_of, String(f["class"]), nothing))
        dm = _demangle(x)
        return "its definition needs $(dm === nothing ? x : dm), which nothing the library loads with defines"
    end
    if ok && !isempty(forced) && reach !== nothing
        n = length(forced)
        forced = drop!(forced, skipped, (_, f) -> begin
            v = _constructor_variants(String(f["symbol"]))
            needs(v, v, f)
        end)
        length(forced) < n && (text = unit_text())
    end
    if ok && !isempty(mforced)
        # A member the unit only declares has no body in its header, and is
        # skipped whether or not the library defines it: one it defines out
        # of line and keeps hidden is not its API, and exporting it was a
        # second Julia function under its C API's name (llama.cpp's 445 hidden
        # members: `llama_model::size()` took `llama_model_size(model)`'s
        # place). A member the unit defines is kept only when nothing its
        # body reaches is undefined.
        (defined, declared) = _ir_defined_declared(probe_ir)
        n = length(mforced)
        mforced = drop!(mforced, mskipped, (_, f) -> begin
            sym = String(f["symbol"])
            (sym in declared && !(sym in defined)) &&
                return _no_body_reason(f["headers"], late_headers; left_out = get(left_out_of, String(f["class"]), nothing))
            needs([sym], [sym], f)
        end)
        length(mforced) < n && (text = unit_text())
    end
    if ok && !isempty(dforced)
        # A row stays when the member it calls is the library's API (in its
        # symbol table) or this unit defines it (an inline member the call
        # itself made clang emit), and nothing the row's function reaches is
        # undefined. A member the library keeps hidden is not its API (the
        # rule on members above). Each kept row learns its function's symbol
        # from the unit's IR: `d<id>` for a call on an object, `s<id>` for a
        # static member's. And first of all, the call has to be the member's:
        # a shorter call the header has no defaults for can compile as
        # another overload (`_row_selects_its_member`).
        (defined, _) = _ir_defined_declared(probe_ir)
        shim_of = Dict{String,String}()
        for d in defined
            # A function returning a type with an ABI tag carries the tag
            # after its name (`v0B5cxx11E`: a virtual member returning
            # `std::string`), read by `_forced_row_function`.
            r = _forced_row_function(d)
            r === nothing && continue
            (ns, kind, id) = r
            ((ns == "replibuild_default" && kind in ('d', 's')) || (ns == "replibuild_virtual" && kind == 'v')) &&
                (shim_of[string(id)] = d)
        end
        bodies = graph === nothing ? Dict{Tuple{Char,Int},Vector{String}}() : _row_bodies(graph[1])
        # What the unit defines whatever the probe's twins call: a member
        # defined only because a twin calls it (an inline virtual member,
        # whose row's own call is through the vtable) is no definition of
        # the unit the library is built from.
        is_check(n) = startswith(n, "_ZN16replibuild_check")
        own_use = Set{String}()
        if graph !== nothing
            for (n, refs) in graph[1]
                is_check(n) || union!(own_use, refs)
            end
        end
        unit_defines(x) = x in defined && (graph === nothing || x in own_use)
        n = length(dforced)
        kept = Dict{String,Any}[]
        for f in dforced
            # A whole call of an `always_inline` constructor
            # (`_inlined_constructor_rows`) has the constructor's own parameter
            # types, and its body holds the constructor inlined, not a call.
            inlined = get(f, "inlined", false) == true
            # A destructor row says what it calls: there is no overload to pick.
            (inlined || haskey(f, "ends") || _row_selects_its_member(bodies, f)) || continue
            target = String(f["symbol"])
            names = get(f, "ctor", false) == true ? _constructor_variants(target) : [target]
            shim = get(shim_of, string(Int(f["id"])), nothing)
            shim === nothing && continue
            # A virtual-call row's member is reached through the object's
            # vtable: no symbol of it is needed, and a pure one has none.
            (inlined || get(f, "virtual", false) == true || get(f, "defined", false) == true ||
             any(unit_defines, names)) || continue
            (reach === nothing || reach([shim]) === nothing) || continue
            f["shim"] = shim
            push!(kept, f)
        end
        dforced = kept
        length(dforced) < n && (text = unit_text())
        # The constructor rows a whole call now stands for say so, for the
        # wrap report: theirs is no row the guard declined.
        let inl = Set{String}(String(f["symbol"]) for f in dforced if get(f, "inlined", false) == true)
            isempty(inl) || foreach(f -> String(f["symbol"]) in inl && (f["inlined"] = true), forced)
        end
    end
    if ok && !isempty(hforced)
        # Each kept heap row learns its function's symbol (`n<id>`) and is
        # kept only when nothing it reaches is undefined; each class its
        # delete row's (`del<T>`), matched by the type the row spells.
        (defined, _) = _ir_defined_declared(probe_ir)
        shim_of = Dict{String,String}()
        del_of = Dict{String,String}()
        for d in defined
            r = _forced_row_function(d)       # `n<id>`, tagged where the class is
            if r !== nothing && r[1] == "replibuild_new" && r[2] == 'n'
                shim_of[string(r[3])] = d
            elseif startswith(d, "_ZN16replibuild_force3delI")
                dm = _demangle(d)
                mm = dm === nothing ? nothing : match(r"^void replibuild_force::del<(.*)>\(", dm)
                # The row spells the type without its ABI tags (`at::Tagged`),
                # the demangler with them (`at::Tagged[abi:t1]`). A class
                # template's specialization closes `del<…>` as `> >` in GNU's
                # spelling (`del<eta::Gear<(eta::Mode)-3> >`): the space is
                # no part of the type.
                mm === nothing || (del_of[strip(_without_abi_tags(mm.captures[1]))] = d)
            end
        end
        # A shorter call is kept only when it is this constructor's
        # (`_row_selects_its_member`), as a default-argument row is. The full
        # call takes the constructor's own parameter types and is the
        # constructor's (a trivial one, which `new T()` makes with no call,
        # included).
        hbodies = graph === nothing ? Dict{Tuple{Char,Int},Vector{String}}() : _row_bodies(graph[1])
        n = length(hforced)
        kept = Dict{String,Any}[]
        for h in hforced
            (Int(h["omitted"]) == 0 || _row_selects_its_member(hbodies, h; heap = true)) || continue
            shim = get(shim_of, string(Int(h["id"])), nothing)
            shim === nothing && continue
            if reach !== nothing
                x = reach([shim])
                if x !== nothing
                    dm = _demangle(x)
                    (Int(h["omitted"]) == 0 && !is_implicit(h)) &&
                        push!(hskipped, merge(row(h), Dict{String,Any}("reason" =>
                            "its definition needs $(dm === nothing ? x : dm), which nothing the library loads with defines")))
                    continue
                end
            end
            h["shim"] = shim
            push!(kept, h)
        end
        hforced = kept
        nbad = length(dels_bad)
        for h in hforced
            sym = get(del_of, String(h["type"]), nothing)
            sym === nothing && continue
            # A delete row that reaches a symbol nothing defines (a destructor
            # declared in the class's header and defined in one the unit did
            # not include) leaves the unit: its reference alone failed the
            # relink, and every other row with it.
            if reach !== nothing && reach([sym]) !== nothing
                push!(dels_bad, String(h["type"]))
                continue
            end
            hdels[String(h["class"])] = sym
        end
        (length(hforced) < n || length(dels_bad) > nbad) && (text = unit_text())
    end
    rm(probe; force = true)
    rm(probe_ir; force = true)
    if isempty(forced) && isempty(mforced) && isempty(dforced) && isempty(hforced)
        heap_done!()
        return (cpp_files, result()...)
    end

    _write_if_changed(unit_path, text)
    symbols = sort!(unique(vcat(String[String(f["symbol"]) for f in mforced],
                                String[String(f["shim"]) for f in dforced],
                                String[String(h["shim"]) for h in hforced], collect(values(hdels)),
                                [_constructor_variants(String(f["symbol"])) for f in forced]...)))
    open(_forced_symbols_path(config), "w") do io
        JSON.print(io, symbols)
    end
    heap_done!()
    return (vcat(cpp_files, [unit_path]), result()...)
end

"""
    _forced_rows_reaching(ir_path, plan, mplan, dplan, why) -> Vector{String}

The forced unit's rows (constructors, members, default-argument calls) whose
definitions reach, through the unit's own definitions in its IR at
`ir_path`, the undefined symbol a failed relink's reason names (`undefined
symbol: X`), as their demangled names. Empty when the reason names none or
the IR is not there.
"""
function _forced_rows_reaching(ir_path::AbstractString, plan::AbstractDict, mplan::AbstractDict,
                               dplan::AbstractDict, why::AbstractString;
                               heap::AbstractDict = Dict{String,Any}())::Vector{String}
    m = match(r"undefined (?:symbol|reference to)[:\s]+[`']?([^\s`']+)", why)
    (m === nothing || !isfile(ir_path)) && return String[]
    target = String(m.captures[1])
    (defined, _, _) = _ir_symbol_graph(ir_path)
    function reaches(roots)
        seen = Set{String}()
        stack = String[String(r) for r in roots]
        while !isempty(stack)
            n = pop!(stack)
            n == target && return true
            (n in seen || !haskey(defined, n)) && continue
            push!(seen, n)
            append!(stack, defined[n])
        end
        return false
    end
    out = String[]
    label(sym) = (d = _demangle(sym); d === nothing ? String(sym) : String(d))
    for f in get(plan, "forced", Any[])
        reaches(_constructor_variants(String(f["symbol"]))) && push!(out, label(String(f["symbol"])))
    end
    for f in get(mplan, "forced", Any[])
        reaches([String(f["symbol"])]) && push!(out, label(String(f["symbol"])))
    end
    for f in get(dplan, "bound", Any[])
        haskey(f, "shim") && reaches([String(f["shim"])]) && push!(out, String(get(f, "demangled", f["shim"])))
    end
    for f in get(heap, "bound", Any[])
        haskey(f, "shim") && reaches([String(f["shim"])]) &&
            push!(out, "new " * (get(f, "implicit", false) == true ? "$(f["type"])()" : label(String(f["symbol"]))))
    end
    return out
end

"The line of a failed build's error that says why, for the wrap report."
function _forced_unit_link_reason(e)::String
    text = sprint(showerror, e)
    lines = split(text, '\n')
    k = something(findfirst(l -> occursin("multiple definition", l) || occursin("duplicate symbol", l), lines),
                  findfirst(l -> occursin("undefined", l), lines),
                  findfirst(l -> occursin("error", l), lines), 1)
    return String(strip(first(String(lines[k]), 300)))
end

"""
    _forced_unit_refused(plan, mplan, dplan, why) -> (plan, mplan, dplan)

The three plans of a forced unit the library did not build with: every row
the unit kept is moved to `skipped` with the reason, and no default-argument
entry point is bound.
"""
function _forced_unit_refused(plan::AbstractDict, mplan::AbstractDict, dplan::AbstractDict, why::AbstractString)
    reason = "the library did not link with the forced unit: $why"
    function refuse(p)
        skipped = Any[x for x in get(p, "skipped", Any[])]
        for f in get(p, "forced", Any[])
            push!(skipped, Dict{String,Any}("class" => f["class"], "symbol" => f["symbol"], "reason" => reason))
        end
        return Dict{String,Any}("forced" => Any[], "skipped" => skipped)
    end
    return (refuse(plan), refuse(mplan), Dict{String,Any}("candidates" => Any[], "bound" => Any[]))
end

"""
    generate_inline_constructors(config, cpp_files, plan) -> (cpp_files, plan)

`generate_inline_definitions` for a constructor plan alone.
"""
function generate_inline_constructors(config::RepliBuildConfig, cpp_files::Vector{String}, plan::AbstractDict)
    (files, p, _, _) = generate_inline_definitions(config, cpp_files, plan,
                                                   Dict{String,Any}("forced" => Any[], "skipped" => Any[]))
    return (files, p)
end

"The forced definitions' symbols the current build's unit names, or none."
function _forced_constructor_symbols(config::RepliBuildConfig)::Set{String}
    path = _forced_symbols_path(config)
    isfile(path) || return Set{String}()
    names = try
        _read_json(path)
    catch
        return Set{String}()
    end
    return names isa AbstractVector ? Set{String}(String(n) for n in names) : Set{String}()
end
