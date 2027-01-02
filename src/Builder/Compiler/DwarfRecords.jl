# Compiler/DwarfRecords.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# What `parse_dwarf_dump` does with types: scoped names, canonical definitions,
# provenance, library variables, member definition files, toolchain records.

"""
    _drop_force_helper_records!(struct_defs, record_abi)

Remove the records of namespaces `replibuild_force`, `replibuild_over` and `replibuild_virtual`: the helpers of the units
RepliBuild generates (`ctor_impl<true, T, A...>`, `args<A...>`). They exist
to be instantiated, like the helper functions `extract_symbols_from_binary`
filters, and are not the library's: as memberless records they had an entry,
and every wrapper of a package with a forced constructor carried a
`struct ctor_impl_true_…` per constructor.
"""
function _drop_force_helper_records!(struct_defs::AbstractDict, record_abi::AbstractDict)
    for name in collect(keys(struct_defs))
        def = struct_defs[name]
        def isa AbstractDict || continue
        scope = get(def, "scope", nothing)
        scope isa AbstractString || continue
        # `replibuild_over`: the subclasses whose virtual functions are Julia's.
        # `replibuild_virtual`: the ones a protected destructor is reached through.
        any(n -> scope == n || startswith(scope, n * "::"), ("replibuild_force", "replibuild_over", "replibuild_virtual")) || continue
        delete!(struct_defs, name)
        delete!(record_abi, name)
    end
    return struct_defs
end

"""
    _merge_declaration_facts(earlier, later) -> Dict

One member's declaration facts from two of its declaration DIEs (`earlier` is
`nothing` for the first): an attribute either DIE carries is the member's.
Every copy of a class declares the member alike, so two DIEs differ only
where one of them is a declaration the compiler made for a call site, which
carries neither access nor virtuality. The result does not depend on which
was read first.
"""
function _merge_declaration_facts(earlier::Union{Nothing,AbstractDict}, later::AbstractDict)
    earlier === nothing && return later
    either(k) = get(earlier, k, false) == true || get(later, k, false) == true
    stated(k) = (v = get(later, k, nothing); v === nothing ? get(earlier, k, nothing) : v)
    return Dict{String,Any}("artificial" => either("artificial"), "deleted" => either("deleted"),
                            "accessibility" => stated("accessibility"), "virtual" => either("virtual"),
                            "pure" => either("pure"), "vtable_slot" => stated("vtable_slot"))
end

"""
    _record_declared_constructors!(record_abi, struct_defs, constructors_by_name,
                                   kind_by_name, declaration_facts)

On each LIBRARY record's `record_abi` entry, `constructors`: one row per
constructor its definition declares (`symbol`, the unified `C4` DWARF key),
with the declaration DIE's facts: `artificial` (an implicit member clang
declared for it), `deleted`, and `accessibility` (`DW_AT_accessibility` as
written, else the record's default: private in a `class`, public in a
`struct`). With `key = "methods"` the same rows are written for every member
function the record declares (`methods`, with `virtual` added, `pure` for a
pure virtual and `vtable_slot` where the DIE gives one; constructors
and destructors among them, which `_inline_method_plan` passes over). The parameters are not recorded: a declaration's formal parameters
carry no names, so the parser keeps none, and the symbol spells them anyway
(`_constructor_spelling`). Toolchain records put back by promotion and enum
keys get no rows; a record with no `record_abi` entry (a declaration) gets
one only for this key. Rows are sorted by symbol, so the metadata is stable.
"""
function _record_declared_constructors!(record_abi::AbstractDict, struct_defs::AbstractDict,
                                        constructors_by_name::AbstractDict, kind_by_name::AbstractDict,
                                        declaration_facts::AbstractDict; key::String = "constructors")
    for (name, def) in struct_defs
        startswith(name, "__enum__") && continue
        get(def, "toolchain", false) == true && continue
        syms = get(constructors_by_name, name, nothing)
        syms === nothing && continue
        default_access = get(kind_by_name, name, "struct") == "class" ? "private" : "public"
        rows = Dict{String,Any}[]
        for sym in sort!(unique(String[String(s) for s in syms]))
            facts = get(declaration_facts, sym, nothing)
            facts === nothing && continue           # no declaration DIE seen for it
            push!(rows, Dict{String,Any}(
                "symbol" => sym,
                "artificial" => get(facts, "artificial", false) == true,
                "deleted" => get(facts, "deleted", false) == true,
                "accessibility" => something(get(facts, "accessibility", nothing), default_access)))
            # A member function's row also says whether it is virtual: a
            # virtual one is emitted with its class's vtable, never forced.
            key == "methods" && (rows[end]["virtual"] = get(facts, "virtual", false) == true)
            # ...whether it is pure, and its vtable slot where the DIE gives one.
            if key == "methods"
                rows[end]["pure"] = get(facts, "pure", false) == true
                slot = get(facts, "vtable_slot", nothing)
                slot isa Integer && (rows[end]["vtable_slot"] = Int(slot))
            end
        end
        isempty(rows) && continue
        entry = Dict{String,Any}(get(record_abi, name, Dict{String,Any}()))
        entry[key] = rows
        record_abi[name] = entry
    end
    return record_abi
end

"""
    _record_pass_convention(cc) -> Union{String,Nothing}

DWARF's `DW_AT_calling_convention` on a record, as `"value"` (5,
DW_CC_pass_by_value) or `"reference"` (4, DW_CC_pass_by_reference). `nothing`
when the attribute is absent, which is every C record.
"""
_record_pass_convention(cc) = cc == 5 ? "value" : cc == 4 ? "reference" : nothing

"""
    _function_pointer_typedef(type_ref, type_refs) -> Union{String,Nothing}

The typedef a function-pointer parameter is declared with:
`ggml_backend_eval_callback` for `ggml_backend_eval_callback callback`. Of a
chain (`typedef cb_t my_cb;`) the innermost, the typedef of the pointer itself,
which is the one a header spells `typedef R (*name)(…);`. `nothing` for a
parameter declared without one (`void (*cb)(int)`).

`resolve_type` resolves through the typedef, so the parameter's `c_type`
(`function_ptr(R; P1, P2)*`) has lost the name. A docstring's `@cfunction`
example comes from that `c_type`; the typedef's header text stands in only for
metadata whose signatures list no parameters (`_callback_signature`).
"""
function _function_pointer_typedef(type_ref, type_refs)
    ref = type_ref
    name = nothing
    for _ in 1:16                                  # typedef chains are short; no cycles
        t = get(type_refs, ref, nothing)
        t isa Dict || return nothing
        kind = get(t, "kind", nothing)
        if kind == "pointer"
            return name
        elseif kind == "typedef"
            n = get(t, "name", nothing)
            n isa AbstractString && !isempty(n) && (name = String(n))
        elseif !(kind in ("const", "volatile", "restrict"))
            return nothing
        end
        ref = get(t, "target", nothing)
        ref === nothing && return nothing
    end
    return nothing
end

"""
    _vector_size(type_ref, type_refs; base_sizes, arrays = false) -> Union{Int,Nothing}

The bytes of the SIMD vector (`__attribute__((vector_size))`, `__m128`) a DWARF
type reference names: an array DIE with `DW_AT_GNU_vector`, reached through
typedefs and cv-qualifiers, and with `arrays` also through ordinary arrays (a
member `v4f lanes[2]` holds two 16-byte vectors). `nothing` for anything else.

DWARF spells a vector as the array of its lanes, and `resolve_type` keeps that
spelling (`float[4]`), but a vector is aligned to its size, which no attribute
states, and x86-64 SysV classifies it by its size, never lane by lane: `<1 x
float>` is INTEGER, `<2 x int>` SSE, `<4 x float>` one SSE register. The
metadata records it as `vector_size` on the member, parameter or return.
"""
function _vector_size(type_ref, type_refs; base_sizes::AbstractDict = Dict{String,Int}(),
                      arrays::Bool = false)::Union{Int,Nothing}
    ref = type_ref
    for _ in 1:16                                  # typedef chains are short; no cycles
        t = get(type_refs, ref, nothing)
        t isa Dict || return nothing
        kind = get(t, "kind", nothing)
        if kind == "array"
            if get(t, "vector", false) == true
                n = _die_byte_size(ref, type_refs; base_sizes)
                return n > 0 ? n : nothing
            end
            arrays || return nothing
            ref = get(t, "element_type", nothing)
        elseif kind in ("typedef", "const", "volatile")
            ref = get(t, "target", nothing)
        else
            return nothing
        end
        ref === nothing && return nothing
    end
    return nothing
end

"""
What `_member_type_facts` adds to a member's row. They say what may be done with the
member through its object, never what the record is, so they take no part in which
of several definitions is kept (`_canonical_text`).
"""
const MEMBER_FACT_KEYS = ("readonly", "nontrivial", "type_scope")

"""
    _member_type_facts(type_ref, type_refs) -> Dict{String,Any}

What a data member's type says about writing the member from outside, read off its
DIE chain through typedefs, qualifiers and arrays (a spelling cannot say it: `T *const`
and `const T *` are both written `const T*`):

  * `readonly`: `"const"` for a `const` member, `"reference"` for a reference;
  * `nontrivial`: `true` where it is, or holds an array of, a class C++ does not copy
    as its bytes (`DW_CC_pass_by_reference`), or one this unit only declares;
  * `type_scope`: the scope of a class template's specialization (`std`,
    `std::__cxx11`), where the tree settled it: its name alone is not one type
    (`vector<int, …>` in a library's own namespace).

Each only where there is something to say, so a member of plain data has none.
"""
function _member_type_facts(type_ref, type_refs)
    out = Dict{String,Any}()
    ref = type_ref
    for _ in 1:32                                  # chains are short; no cycles
        t = get(type_refs, ref, nothing)
        t isa Dict || return out
        kind = get(t, "kind", nothing)
        if kind in ("reference", "rvalue_reference")
            out["readonly"] = "reference"
            return out
        elseif kind == "const"
            out["readonly"] = "const"
        elseif kind in ("struct", "class", "union")
            (_record_pass_convention(get(t, "calling_convention", nothing)) == "reference" ||
             !haskey(t, "byte_size")) && (out["nontrivial"] = true)
            if occursin('<', String(something(get(t, "name", nothing), "")))
                sc = _stated_scope(t, type_refs)
                sc === nothing || (out["type_scope"] = sc)
            end
            return out
        elseif !(kind in ("typedef", "volatile", "restrict", "atomic", "array"))
            return out
        end
        ref = get(t, kind == "array" ? "element_type" : "target", nothing)
        ref === nothing && return out
    end
    return out
end

"""
    _merge_record_facts!(facts, name, entry)

Records are keyed by name, like `struct_defs`, and one name can have several
definitions — the same type in many compile units, which agree, or two scopes
reusing a name, which may not. Agreement keeps the entry. Disagreement marks it
`"conflict"`, and a conflicted record is never treated as known.
"""
function _merge_record_facts!(facts::Dict{String,Dict{String,Any}}, name::String,
                              entry::Dict{String,Any})
    prev = get(facts, name, nothing)
    if prev === nothing
        facts[name] = entry
        return facts
    end
    if get(prev, "conflict", false) != true &&
       any(k -> get(prev, k, nothing) != get(entry, k, nothing), ("byte_size", "pass", "empty"))
        prev["conflict"] = true
    end
    # One name declared in two scopes has no scope to be written under.
    if get(prev, "scope", nothing) != get(entry, "scope", nothing)
        delete!(prev, "scope")
        prev["scope_ambiguous"] = true
    end
    return facts
end

"""
    _die_order(type_refs) -> Vector{String}

The DIE offsets among `type_refs`' keys, in dump order (numeric offset order).

`type_refs` is a `Dict` keyed by offset strings, so iterating it gives the hash
order of those strings. That order changes with the Julia release (1.12 and 1.13
hash strings differently) and with any shift of the offsets, which every upstream
edit causes. A pass in which one DIE can win over another iterates this instead.
Keys that are not offsets (`"last_tag_offset"`) are left out.
"""
function _die_order(type_refs::AbstractDict)::Vector{String}
    keyed = Tuple{UInt64,String}[]
    sizehint!(keyed, length(type_refs))
    for k in keys(type_refs)
        (k isa AbstractString && startswith(k, "0x")) || continue
        v = tryparse(UInt64, SubString(k, 3); base = 16)
        v === nothing || push!(keyed, (v, String(k)))
    end
    sort!(keyed; by = first)
    return String[k for (_, k) in keyed]
end

"""
    _canonical_text(x) -> String

`x` as text, with every `Dict`'s keys sorted: equal contents give equal text on
every Julia release, whatever order the keys were inserted in. The content that
`_canonical_definition` orders definitions by.
"""
_canonical_text(x::AbstractDict) =
    string("{", join((string(repr(string(k)), "=>", _canonical_text(x[k]))
                      for k in sort!(collect(keys(x)); by = string) if !(k in MEMBER_FACT_KEYS)), ","), "}")
_canonical_text(x::AbstractVector) = string("[", join((_canonical_text(v) for v in x), ","), "]")
_canonical_text(x) = repr(x)

"""
    _layout_signature(def) -> String

What two definitions under one name must share to be one type, as opposed to
spellings of it. For a record: kind, size, alignment, where each placed member
sits and how big it is, and where each base sits. Member names, member types and
the members with no place (a static, a vtable home's `__clang_vtable`) are left
out: those are what C and C++ compile units spell differently. For an enum: size
and enumerators. Anything else has no layout and gives `""`.
"""
function _layout_signature(def::AbstractDict)::String
    if haskey(def, "members")
        placed = [(get(m, "offset", nothing), get(m, "size", nothing),
                   get(m, "bit_size", nothing), get(m, "data_bit_offset", nothing))
                  for m in def["members"]
                  if get(m, "offset", nothing) !== nothing || haskey(m, "data_bit_offset")]
        bases = [(get(b, "offset", 0), get(b, "virtual", false)) for b in get(def, "base_classes", [])]
        return _canonical_text(Any[get(def, "kind", ""), get(def, "byte_size", nothing),
                                   get(def, "alignment", nothing), placed, bases])
    elseif haskey(def, "enumerators")
        return _canonical_text(Any[get(def, "byte_size", nothing),
                                   [(get(e, "name", nothing), get(e, "value", nothing))
                                    for e in def["enumerators"]]])
    end
    return ""
end

"""
    _scope_of(parent, type_refs) -> Union{String,Nothing}

The `::`-joined names of the namespaces and records enclosing a DIE whose
`scope_parent` is `parent`: `""` at global scope (`parent === nothing`),
`"boost::core"`, `"std::__1"`, `"Outer"` for a nested record. `nothing` when
any link of the chain is unknown (`missing`) or is not a namespace or record,
so a partial chain is never reported as the whole one: `"chrono"` for
`std::__1::chrono` would read as a library's own namespace.
"""
function _scope_of(parent, type_refs::AbstractDict)
    parts = String[]
    p = parent
    seen = Set{Any}()
    while p !== nothing
        (p === missing || p in seen) && return nothing
        push!(seen, p)
        die = get(type_refs, p, nothing)
        die isa AbstractDict || return nothing
        kind = get(die, "kind", nothing)
        kind in ("namespace", "struct", "class", "union") || return nothing
        # An enclosing record that was given its scoped name
        # (`_scope_shared_names!`) is one link of the chain by its own name.
        name = get(die, "bare_name", get(die, "name", nothing))
        pushfirst!(parts, kind == "namespace" && (name === nothing || isempty(string(name))) ?
                          "(anonymous namespace)" : string(name))
        p = get(die, "scope_parent", missing)
    end
    return join(parts, "::")
end

# A type the provenance gate drops (`parse_dwarf_dump`'s `drops_type`):
# declared in a toolchain header, an anonymous type named after a parent the
# gate drops, or a record the compiler made for itself and every type declared
# inside one (`_compiler_made_record`).
function _dropped_by_provenance(ti, type_refs::AbstractDict)::Bool
    ti isa AbstractDict || return false
    _is_system_decl_file(get(ti, "decl_file_path", "")) && return true
    _inside_compiler_made_record(ti, type_refs) && return true
    parent = get(ti, "anon_parent", nothing)
    return parent !== nothing && _dropped_by_provenance(get(type_refs, parent, nothing), type_refs)
end

"""
    _compiler_made_record(ti) -> Bool

Whether a record DIE is one the compiler made for itself, which no C++
declaration names and nothing can construct or pass: a C++20 coroutine's
frame. LLVM's coroutine splitting writes one record per coroutine the library
defines, at the top of the unit, declared at the coroutine in the project's own
source, named `<linkage name>.coro_frame_ty` (`_ZN4mini7doubledEi.coro_frame_ty`),
with every member `DW_AT_artificial` (`__resume_fn`, `__destroy_fn`,
`__coro_index`, and flattened copies of the promise and the awaiters, each a
record declared INSIDE the frame). Read as a library record, each frame and each
copy was an exported Julia struct (53 on concurrencpp, 2026-12-12), and the
copies took real types' names under the scope split
(`_scope_shared_names!`).

Both facts are asked: the name ends in `.coro_frame_ty`, which only the
compiler writes (a `.` is in no C or C++ identifier), and every member is
artificial. The record itself carries no `DW_AT_artificial`, and clang marks a
vtable pointer artificial too, so neither fact alone would do. The records
declared inside one are dropped through their scope
(`_inside_compiler_made_record`), never by their names, which a library could
write (`struct_mini__lazy_int__promise_type`).
"""
function _compiler_made_record(ti)::Bool
    ti isa AbstractDict || return false
    get(ti, "kind", nothing) in ("struct", "class", "union") || return false
    n = get(ti, "bare_name", get(ti, "name", nothing))
    (n isa AbstractString && endswith(n, ".coro_frame_ty")) || return false
    ms = get(ti, "members", ())
    return !isempty(ms) && all(m -> m isa AbstractDict && get(m, "artificial", false) == true, ms)
end

# Whether `ti` is a compiler-made record (`_compiler_made_record`) or is
# declared, at any depth, inside one.
function _inside_compiler_made_record(ti, type_refs::AbstractDict)::Bool
    seen = Set{Any}()
    d = ti
    while d isa AbstractDict
        _compiler_made_record(d) && return true
        p = get(d, "scope_parent", nothing)
        (p === nothing || p === missing || p in seen) && return false
        push!(seen, p)
        d = get(type_refs, p, nothing)
    end
    return false
end

# The scope a record's or enum's entry states: `_scope_of` its parent, and ""
# for one whose name already carries its scope (`_scope_shared_names!`), so
# that scope and name still spell the type when joined.
function _stated_scope(type_info::AbstractDict, type_refs::AbstractDict)
    haskey(type_info, "bare_name") && return ""
    sp = get(type_info, "scope_parent", missing)
    return sp === missing ? nothing : _scope_of(sp, type_refs)
end

"""
    _scope_shared_names!(type_refs; toolchain) -> Dict{Tuple{String,String},Vector{String}}

Give every record and enum whose bare name is DEFINED DIFFERENTLY in two
scopes its scoped name, in place. Returns, per `(family, bare name)` it split
(`family` is `"record"` or `"enum"`), the scoped names it gave, sorted.

DWARF names a type by its bare name, and everything downstream keys on that
name: `resolve_type`, the definitions, the facts, every `c_type`. Two types
that share one (`TDirectory::TContext` and `TVirtualPad::TContext`; an
`EStatusBits` nested in a dozen of ROOT's classes; a pimpl `impl` per class)
were one entry, the definition `_canonical_definition` kept, marked
`conflict`: a by-value crossing of either was a trap, a pointer to either was
typed with the kept one's layout, and one enum's enumerators were bound
nowhere.

This runs once the DIE table is complete and before anything reads a name. A
name is shared when definitions of it sit in two or more scopes and do not all
have one shape (`_die_shape`: what the one Julia type standing for them would
be: size, alignment, the call convention, every member's name, place and
type, every base; an enum's size, integer type and enumerators). Every DIE of
such a name whose scope is known and not the global one, a declaration
included, is renamed `<scope>::<name>` and keeps the DWARF name as
`bare_name`. One at global scope keeps its name: it is the type the bare name
spells in C++.

A member's type is spelled with the names as they stand, so the pass runs to
a fixed point: two `Outer`s that hold `a::Inner` and `b::Inner` are one shape
until `Inner` is split, and then two. Otherwise the holder would be one entry
whose kept member type is right for one of them only, and no trap would say so.

A type whose scope chain the dump does not settle (a class local to a
function) does not take part in deciding a split; where the name is split it
is named `(local)::<name>`, since it has no name at global scope to keep, and
the bare name stays the old pick's. Where the name is not split it keeps it.

Left as they were, and still one entry marked `conflict` where the layouts
disagree: two shapes in ONE scope (two `.c` files each with a `struct state`;
two units' anonymous namespaces, both `(anonymous namespace)`; local types of
one split name, all `(local)`), and a type
declared in a toolchain header (`toolchain`, the provenance gate's question):
the toolchain's own nested helpers (`_Vector_impl`, `_Alloc_hider`) are set
aside from the library's types, and the readers of a standard type's layout
find its parts by their DWARF names.
"""
function _scope_shared_names!(type_refs::AbstractDict; toolchain = _ -> false)::Dict{Tuple{String,String},Vector{String}}
    out = Dict{Tuple{String,String},Vector{String}}()
    order = _die_order(type_refs)
    kids = Dict{String,Vector{Any}}()
    for off in order
        d = type_refs[off]
        d isa AbstractDict || continue
        p = get(d, "parent", nothing)
        p isa AbstractString && push!(get!(() -> Any[], kids, p), d)
    end
    family(d) = get(d, "kind", nothing) in ("struct", "class", "union") ? "record" :
                get(d, "kind", nothing) == "enum" ? "enum" : nothing
    named(d) = (n = get(d, "name", nothing);
                n isa AbstractString && !isempty(n) && !startswith(n, "unknown"))
    defined(d) = family(d) == "record" ? haskey(d, "byte_size") :
                 get(d, "declaration", false) != true && get(d, "byte_size", nothing) !== nothing

    # Every named, non-toolchain record and enum, by (family, bare name), with
    # its scope (`nothing`: unknown).
    groups = Dict{Tuple{String,String},Vector{Tuple{String,Union{Nothing,String}}}}()
    for off in order
        d = type_refs[off]
        d isa AbstractDict || continue
        fam = family(d)
        (fam === nothing || !named(d) || toolchain(d)) && continue
        sc = _scope_of(get(d, "scope_parent", missing), type_refs)
        push!(get!(() -> Tuple{String,Union{Nothing,String}}[], groups, (fam, String(d["name"]))), (off, sc))
    end
    # Only names defined in two known scopes can be split.
    candidates = Tuple{String,String}[]
    for (k, dies) in groups
        scopes = Set{String}(sc for (off, sc) in dies if sc !== nothing && defined(type_refs[off]))
        length(scopes) >= 2 && push!(candidates, k)
    end
    isempty(candidates) && return out
    sort!(candidates)

    split = Set{Tuple{String,String}}()
    while true
        progressed = false
        for k in candidates
            k in split && continue
            shapes = Dict{String,Set{String}}()
            for (off, sc) in groups[k]
                (sc === nothing || !defined(type_refs[off])) && continue
                push!(get!(() -> Set{String}(), shapes, sc), _die_shape(off, type_refs, kids))
            end
            length(reduce(union, values(shapes))) >= 2 || continue
            push!(split, k)
            progressed = true
            names = Set{String}()
            for (off, sc) in groups[k]
                sc == "" && continue
                d = type_refs[off]
                d["bare_name"] = k[2]
                # A type of unknown scope is one local to a function: it has no
                # name at global scope to keep, and the bare name stays the old
                # pick's (Jolt's `Edge` in `MeshShape.cpp` beside
                # `JPH::ConvexHullBuilder::Edge`).
                d["name"] = (sc === nothing ? "(local)" : sc) * "::" * k[2]
                push!(names, d["name"])
            end
            out[k] = sort!(collect(names))
        end
        progressed || break
    end
    return out
end

# The Julia integer type of an unnamed enum's constants that do not all fit a
# `Cint`, by the C spelling of the enum's integer type; `nothing` for one this
# has no name for.
const _ANON_ENUM_WIDE_TYPES = Dict(
    "unsigned int" => "Cuint", "long" => "Clong", "unsigned long" => "Culong",
    "long long" => "Clonglong", "unsigned long long" => "Culonglong",
    "int64_t" => "Int64", "uint64_t" => "UInt64", "uint32_t" => "UInt32", "int32_t" => "Int32",
    "__int128" => "Int128", "unsigned __int128" => "UInt128")

"""
    _collect_class_anon_enum!(out, enum_die, type_refs, resolve, drops) -> out

An unnamed enum declared inside a record (`class TObject { enum { kIsOnHeap
= 0x01000000, … }; }`) declares constants and no type. The header walk binds
an unnamed enum's constants only at namespace scope; this collects one nested
in a library record from the debug information, as `[name, Julia type, value]`
rows under the record's key: a `Cint`, the type C gives an enumeration
constant, unless a value does not fit one, which keeps the enum's integer type
(`_ANON_ENUM_WIDE_TYPES`), as for a header's. The value is decimal text, so no
JSON reader narrows it. A declaration, one whose record is unknown or the
toolchain's, and one with no enumerators give nothing.
"""
function _collect_class_anon_enum!(out::AbstractDict, ti::AbstractDict, type_refs::AbstractDict, resolve, drops)
    get(ti, "declaration", false) == true && return out
    drops(ti) && return out
    sp = get(ti, "scope_parent", missing)
    sp isa AbstractString || return out
    rec = get(type_refs, sp, nothing)
    (rec isa AbstractDict && get(rec, "kind", nothing) in ("struct", "class", "union")) || return out
    drops(rec) && return out
    key = get(rec, "name", nothing)
    (key isa AbstractString && !isempty(key) && !startswith(key, "unknown")) || return out
    ens = [e for e in get(ti, "enumerators", ()) if e isa AbstractDict && get(e, "value", nothing) isa Integer]
    isempty(ens) && return out
    jt = if all(e -> typemin(Int32) <= e["value"] <= typemax(Int32), ens)
        "Cint"
    else
        u = get(ti, "underlying_type", nothing)
        get(_ANON_ENUM_WIDE_TYPES, u === nothing ? "int" : _strip_qualifiers(resolve(u, type_refs)), nothing)
    end
    jt === nothing && return out
    rows = get!(() -> Any[], out, String(key))
    for e in ens
        push!(rows, Any[String(e["name"]), jt, string(e["value"])])
    end
    return out
end

_strip_qualifiers(t::AbstractString) = String(strip(replace(t, r"\b(?:const|volatile)\b" => "")))

"""
    _class_anon_enum_constants!(struct_defs, collected) -> struct_defs

Each record's unnamed-enum constants (`_collect_class_anon_enum!`) on its
entry, as `anon_enum_constants`, beside the definition after the choice (like
`scopes`), each name once: every unit that includes the class has its own copy
of the enum. A record with no entry gets nothing. GeneratorCpp binds them
(`Wrapper._class_anon_enum_constants`).
"""
function _class_anon_enum_constants!(struct_defs::AbstractDict, collected::AbstractDict)
    for key in sort!(collect(keys(collected)))
        def = get(struct_defs, key, nothing)
        def isa AbstractDict || continue
        seen = Set{String}()
        rows = Any[]
        for r in collected[key]
            r[1] in seen && continue
            push!(seen, r[1])
            push!(rows, r)
        end
        isempty(rows) || (def["anon_enum_constants"] = rows)
    end
    return struct_defs
end

"""
    _legacy_picks(candidates, shared, family) -> Dict{String,String}

For each bare name `_scope_shared_names!` split in `family`, the key of the
entry the bare-name rule would have kept: `_canonical_definition`'s choice
over every definition the name had, each compared as that rule saw it, with
its scope back in its `scope` and every split name spelled bare again
(`_unscope_rewriter`). The wrapper binds the bare name to that entry
(`_shared_name_aliases`), so code that named the type keeps the type it named.

Definitions that read alike once unscoped were one Julia type to the old rule
(two `Row`s that differ only in which `Cell` they hold, whose only difference
then was the `scope` beside them). Of those, the one whose split names are the
old rule's own picks is taken, so the old `Row` is the one holding the old
`Cell`, as the old `Row`'s field was; the old rule's own text (`scope`
included) decides what is left. The picks are asked again until they settle.
"""
function _legacy_picks(candidates::AbstractDict, shared::AbstractDict, fam::AbstractString)::Dict{String,String}
    out = Dict{String,String}()
    isempty(shared) && return out
    (re, bare_of) = _unscope_rewriter(shared)
    unscope(t) = replace(t, re => m -> bare_of[m])
    stray(t) = count(m -> get(out, bare_of[m.match], m.match) != m.match, eachmatch(re, t))
    names = sort!([k for k in keys(shared) if k[1] == fam])
    for _ in 1:8
        before = copy(out)
        for k in names
            bare = k[2]
            best = nothing
            best_key = nothing
            for key in vcat(bare, shared[k])
                for def in get(candidates, key, ())
                    plain = def
                    old = def
                    if haskey(def, "scope")
                        plain = copy(def)
                        delete!(plain, "scope")
                        if key != bare
                            old = copy(def)
                            sc = String(chop(key; tail = length(bare) + 2))
                            # A local type had no scope to state.
                            sc == "(local)" ? delete!(old, "scope") : (old["scope"] = sc)
                        end
                    end
                    t = _canonical_text(plain)
                    rank = (unscope(t), stray(t), unscope(_canonical_text(old)))
                    if best === nothing || rank < best
                        best = rank
                        best_key = key
                    end
                end
            end
            best_key === nothing || (out[bare] = best_key)
        end
        out == before && break
    end
    return out
end

# The names `_scope_shared_names!` gave, as one regex matching any of them as a
# whole name (not inside `xa::T` or `a::T2`), longest first, and each one's
# bare name.
function _unscope_rewriter(shared::AbstractDict)
    pairs = Pair{String,String}[]
    for ((_, bare), scoped) in shared, s in scoped
        push!(pairs, s => bare)
    end
    sort!(pairs; by = p -> (-length(first(p)), first(p)))
    re = isempty(pairs) ? r"(?!)" :
         Regex("(?<![A-Za-z0-9_:])(?:" * join(("\\Q" * first(p) * "\\E" for p in pairs), "|") * ")(?![A-Za-z0-9_])")
    return (re, Dict{String,String}(pairs))
end

"""
    _mark_shared_names!(defs, legacy, shared, family)

On each entry a split name gave (`_scope_shared_names!`), the DWARF name as
`bare_name`; on the entry the bare-name rule kept (`_legacy_picks`),
`legacy_name`, which is what the wrapper binds the bare name to, and how it
tells the enums the old rule emitted from those it did not
(`Wrapper._split_new_enum_names`). Beside the definitions, after the choice,
like `scopes`. Says so when the bare name stays an entry of its own (a
definition at global scope, or of unknown scope) that the old rule did not
keep: that name now spells another type, and no alias can say otherwise.
"""
function _mark_shared_names!(defs::AbstractDict, legacy::AbstractDict, shared::AbstractDict, fam::AbstractString)
    for k in sort!(collect(keys(shared)))
        k[1] == fam || continue
        bare = k[2]
        for key in shared[k]
            haskey(defs, key) && (defs[key]["bare_name"] = bare)
        end
        l = get(legacy, bare, nothing)
        (l === nothing || l == bare || !haskey(defs, l)) && continue
        # Marked even where the bare name stays an entry of its own, which then
        # binds it and the alias is not made: the wrapper also asks which
        # entries the old rule emitted (`Wrapper._split_new_enum_names`).
        defs[l]["legacy_name"] = bare
        haskey(defs, bare) &&
            println("  metadata: `$bare` names the type at global scope (or of unknown scope) on its own now; ",
                    "the definition one name stood for before was `$l`'s")
    end
    return defs
end

"""
    _die_shape(off, type_refs, kids) -> String

What one Julia type standing for the record or enum DIE at `off` would have to
be, as text: two definitions of one shape can share a type, two of different
shapes cannot (`_scope_shared_names!`). For a record its kind, size,
alignment, call convention (`DW_AT_calling_convention`), each member's name,
offset, bits and type (`_die_type_spelling`), and each base. For an enum its
size, integer type and enumerators.
"""
function _die_shape(off::AbstractString, type_refs::AbstractDict, kids::AbstractDict)::String
    d = type_refs[off]
    parts = String[]
    if get(d, "kind", nothing) == "enum"
        push!(parts, string("enum|", get(d, "byte_size", ""), "|",
                            _die_type_spelling(get(d, "underlying_type", nothing), type_refs)))
        for e in get(d, "enumerators", ())
            push!(parts, string("=", get(e, "name", ""), "=", get(e, "value", "")))
        end
        return join(parts, ";")
    end
    push!(parts, string(get(d, "kind", ""), "|", get(d, "byte_size", ""), "|", get(d, "alignment", ""),
                        "|", get(d, "calling_convention", "")))
    for m in get(d, "members", ())
        push!(parts, string("m|", get(m, "name", ""), "|", get(m, "offset", ""), "|", get(m, "bit_size", ""),
                            "|", get(m, "data_bit_offset", ""), "|", get(m, "bit_offset_legacy", ""),
                            "|", _die_type_spelling(get(m, "type", nothing), type_refs)))
    end
    for k in get(kids, off, ())
        get(k, "kind", nothing) == "inheritance" || continue
        push!(parts, string("b|", _die_type_spelling(get(k, "base_type", nothing), type_refs), "|",
                            get(k, "offset", ""), "|", get(k, "virtual", false)))
    end
    return join(parts, ";")
end

# A type DIE as text, with the names the DIEs have now: a record or enum by its
# name (never its members, so a cycle through a pointer ends there), a typedef
# by what it names, a pointer, reference, qualifier or array around its target.
function _die_type_spelling(ref, type_refs::AbstractDict, depth::Int = 0)::String
    ref === nothing && return "void"
    depth > 32 && return "…"
    t = get(type_refs, ref, nothing)
    t isa AbstractString && return t                    # a base type is stored as its name
    t isa AbstractDict || return "?"
    kind = get(t, "kind", "")
    kind in ("struct", "class", "union", "enum") && return string(kind, " ", get(t, "name", ""))
    if kind == "typedef"
        tgt = get(t, "target", nothing)
        return tgt === nothing ? "void" : _die_type_spelling(tgt, type_refs, depth + 1)   # a typedef of nothing is of `void`
    elseif kind == "array"
        return string("[", join(string.(get(t, "dimensions", ())), ","), "]",
                      _die_type_spelling(get(t, "element_type", nothing), type_refs, depth + 1))
    elseif kind == "subroutine"
        return "fn"
    end
    return string(kind, "(", _die_type_spelling(get(t, "target", nothing), type_refs, depth + 1), ")")
end

"""
    _type_typedefs(type_refs, other = _ -> nothing; named = ()) -> Dict{String,Vector{Any}}

Per typedef name, what it is another name of, sorted. A record or enum is its
`struct_definitions` key (without `__enum__`): `typedef struct uv_loop_s
uv_loop_t;` gives `"uv_loop_t" => ["uv_loop_s"]`. Anything else is what a
parameter of the typedef's type is in the metadata: `typedef int uv_file;` gives
`"uv_file" => [Dict("c_type" => "int", "julia_type" => "Cint")]`. `other(offset)`
answers that `(c_type, julia_type)` for a typedef's DIE.

`typedef_table` resolves every typedef and keeps one target per name by
content; this one is for a wrapper that binds the name, so it states every
target: more than one is a name with different types in different units or
namespaces, and `""` stands for one nothing can spell, or that is known by the
typedef's own name wherever it is used (`uint32_t`, whoever declares it).

Only typedefs a file or a namespace declares. One inside a class or a function
is not the library's name for the type, and one a toolchain header declares is
not the library's (`pthread_t`; the library's own `typedef pthread_t
uv_thread_t;` is), unless the recipe asks for it by name (`named`). A name whose
one target is spelled the same is left out.
"""
function _type_typedefs(type_refs::AbstractDict, other = _ -> nothing; named = ())::Dict{String,Vector{Any}}
    records = Dict{String,Set{String}}()
    values_ = Dict{String,Dict{String,String}}()
    for (off, ti) in type_refs
        (ti isa AbstractDict && get(ti, "kind", nothing) == "typedef") || continue
        name = get(ti, "name", nothing)
        (name isa AbstractString && !isempty(name)) || continue
        _is_system_decl_file(get(ti, "decl_file_path", "")) && !(name in named) && continue
        _namespace_scope(get(ti, "scope_parent", missing), type_refs) || continue
        target = _typedef_target_name(ti, type_refs)
        spelled = isempty(target) ? other(off) : nothing
        if spelled === nothing || first(spelled) == name
            push!(get!(() -> Set{String}(), records, String(name)), target)
        else
            get!(() -> Dict{String,String}(), values_, String(name))[first(spelled)] = last(spelled)
        end
    end
    out = Dict{String,Vector{Any}}()
    for n in union(keys(records), keys(values_))
        r = sort!(collect(get(() -> Set{String}(), records, n)))
        v = sort!(collect(get(() -> Dict{String,String}(), values_, n)))
        (isempty(v) && !any(x -> !isempty(x) && x != n, r)) && continue
        out[n] = Any[r; [Dict{String,Any}("c_type" => c, "julia_type" => j) for (c, j) in v]]
    end
    return out
end

# Whether a DIE whose `scope_parent` is `parent` is declared at the unit's level
# or in namespaces alone; `false` where a link of the chain is unknown. The
# namespaces the generated units declare their helpers in are not the library's.
function _namespace_scope(parent, type_refs::AbstractDict)::Bool
    p = parent
    for _ in 1:64
        p === nothing && return true
        d = p === missing ? nothing : get(type_refs, p, nothing)
        (d isa AbstractDict && get(d, "kind", nothing) == "namespace") || return false
        startswith(string(get(d, "name", "")), "replibuild_") && return false
        p = get(d, "scope_parent", missing)
    end
    return false
end

# What the type names a C recipe asks for (`[types] records`) are records of: each
# name itself, and the record a typedef of that name is another name of. Sorted.
function _named_type_targets(named, die_order, type_refs::AbstractDict)::Vector{String}
    out = Set{String}(String(n) for n in named)
    for off in die_order
        ti = type_refs[off]
        (ti isa AbstractDict && get(ti, "kind", nothing) == "typedef" && get(ti, "name", nothing) in named) || continue
        t = _typedef_target_name(ti, type_refs)
        isempty(t) || push!(out, t)
    end
    return sort!(collect(out))
end

# The name of the record or enum a typedef is another name of, through further
# typedefs and `const`/`volatile`; `""` for anything else.
function _typedef_target_name(ti::AbstractDict, type_refs::AbstractDict)::String
    d = ti
    for _ in 1:32                                  # typedef chains are short; no cycles
        ref = get(d, "target", nothing)
        d = ref === nothing ? nothing : get(type_refs, ref, nothing)
        d isa AbstractDict || return ""
        kind = get(d, "kind", nothing)
        if kind in ("struct", "class", "union", "enum")
            n = get(d, "name", nothing)
            return n isa AbstractString && !startswith(n, "unknown") ? String(n) : ""
        end
        kind in ("typedef", "const", "volatile") || return ""
    end
    return ""
end

const _RECORD_TAGS = ("DW_TAG_structure_type", "DW_TAG_class_type", "DW_TAG_union_type")

# The scope a variable DIE was declared in, from its parent DIE: `""` at the
# unit's level, the `_scope_of` chain under a namespace or a record, and
# `nothing` anywhere else (a function's local) or where the chain is unknown.
function _variable_scope(die::AbstractDict, type_refs::AbstractDict)
    tag = get(die, "parent_tag", nothing)
    (tag === nothing || tag == "DW_TAG_compile_unit" || tag == "DW_TAG_partial_unit") && return ""
    (tag == "DW_TAG_namespace" || tag in _RECORD_TAGS) || return nothing
    return _scope_of(get(die, "parent", missing), type_refs)
end

"""
    _library_variables(die_order, type_refs, static_member_decls) -> Vector{Dict}

Every external variable the dump defines, as the loader binds it: `symbol`
(the DIE's `DW_AT_linkage_name`, else its declaration's, else its DWARF
name, which is a C variable's symbol), `name`, `type` (a DIE offset),
`scope` (`_variable_scope`: `""`, `"cfg"`, `"geo::Vec3"`), `accessibility`,
`decl_file_path`, and `record_member` for a static data member (its
declaration's parent is a record: `geo::Vec3` is a class, `cfg` a
namespace, and the scope string alone does not say which). A definition that names its declaration through
`DW_AT_specification` takes the name, type, scope and access from it: a
static data member is declared in its class (a `DW_TAG_variable` there in
DWARF 5, a `DW_TAG_member` with `DW_AT_external` in DWARF 4,
`static_member_decls`) and defined at namespace or unit level with no name
of its own. An undeclared access is the record's default: private in a
`class`, public in a `struct` or `union`.

Also every static member declared with a value and never defined
(`constexpr`, an in-class initialised `static const`), marked `constant`
with its `record`'s name and no `symbol`: there is nothing to bind, only
something to count. Left out: a variable in a function, one whose scope
chain is unknown, and the standard library's own (`_is_stdlib_internal` on
the symbol, the screen exported functions pass).
"""
function _library_variables(die_order, type_refs::AbstractDict,
                            static_member_decls::AbstractDict)::Vector{Dict{String,Any}}
    out = Dict{String,Any}[]
    defined = Set{String}()          # declarations some definition completes
    declared = String[]              # declaration DIEs, in dump order
    access_of(die) = something(get(die, "accessibility", nothing),
                               get(die, "parent_tag", nothing) == "DW_TAG_class_type" ? "private" : "public")
    for offset in die_order
        info = type_refs[offset]
        (isa(info, Dict) && get(info, "kind", nothing) == "variable") || continue
        if get(info, "declaration", false) == true
            push!(declared, offset)
            continue
        end
        spec = get(info, "specification", nothing)
        decl = spec === nothing ? nothing : get(static_member_decls, spec, get(type_refs, spec, nothing))
        (decl isa AbstractDict && get(decl, "kind", nothing) == "variable") || (decl = nothing)
        spec === nothing || push!(defined, spec)
        at = decl === nothing ? info : decl
        (get(info, "external", false) == true || get(at, "external", false) == true) || continue
        name = something(get(info, "name", nothing), get(at, "name", nothing), Some(nothing))
        type = something(get(info, "type", nothing), get(at, "type", nothing), Some(nothing))
        (name === nothing || type === nothing) && continue
        symbol = String(something(get(info, "linkage", nothing), get(at, "linkage", nothing), name))
        _is_stdlib_internal(symbol, "") && continue
        scope = _variable_scope(at, type_refs)
        scope === nothing && continue
        row = Dict{String,Any}("symbol" => symbol, "name" => String(name), "type" => type,
                               "scope" => scope, "accessibility" => access_of(at),
                               "decl_file_path" => String(get(info, "decl_file_path", "")))
        # A static data member: declared in its class and nowhere else.
        get(at, "parent_tag", nothing) in _RECORD_TAGS && (row["record_member"] = true)
        push!(out, row)
    end
    # A member another unit defines out of line is no constant here either.
    qualified = Set{String}(isempty(v["scope"]) ? v["name"] : v["scope"] * "::" * v["name"] for v in out)
    declarations = Any[(o, type_refs[o]) for o in declared]
    append!(declarations, sort!(collect(static_member_decls); by = first))
    for (offset, die) in declarations
        (offset in defined || get(die, "const_value", false) != true ||
         get(die, "external", false) != true || !(get(die, "parent_tag", nothing) in _RECORD_TAGS)) && continue
        name = get(die, "name", nothing)
        record = get(get(type_refs, get(die, "parent", ""), Dict()), "name", nothing)
        scope = _variable_scope(die, type_refs)
        (name === nothing || get(die, "type", nothing) === nothing || record === nothing || scope === nothing) && continue
        (isempty(scope) ? String(name) : scope * "::" * String(name)) in qualified && continue
        push!(out, Dict{String,Any}("symbol" => nothing, "name" => String(name), "type" => die["type"],
                                    "scope" => scope, "accessibility" => access_of(die),
                                    "decl_file_path" => "", "constant" => true, "record" => String(record)))
    end
    return out
end

"""
Where a record's member functions are DEFINED, read off the type pass's lines
(`_member_def_line!`). An out-of-line definition is a `DW_TAG_subprogram`
naming its in-class declaration through `DW_AT_specification`, and carries a
`DW_AT_decl_file` of its own where it is in another file than the
declaration: a concrete definition (`DW_AT_low_pc`) at `-O0`, the abstract
instance (`DW_AT_inline`) a body inlined everywhere leaves at `-O2`. yaml-cpp
declares `YAML::Node` in `node/node.h` and defines its members in
`node/impl.h`, which declares no type and so is in no record's `decl_files`.
`record_of`: an in-class declaration's offset => its record's; `defs`: each
definition's (specification, file).
"""
mutable struct _MemberDefScan
    tag_at_depth::Dict{Int,Tuple{String,String}}
    record_of::Dict{String,String}
    defs::Vector{Tuple{String,String}}
    cur::Union{Nothing,String}         # the subprogram DIE open, if one is
    cur_file::String
    cur_spec::String
end
_MemberDefScan() = _MemberDefScan(Dict{Int,Tuple{String,String}}(), Dict{String,String}(),
                                  Tuple{String,String}[], nothing, "", "")

"Close the subprogram DIE `s` has open: a definition with a file of its own is kept."
function _member_def_close!(s::_MemberDefScan)
    (s.cur !== nothing && !isempty(s.cur_spec) && !isempty(s.cur_file)) && push!(s.defs, (s.cur_spec, s.cur_file))
    s.cur = nothing
    s.cur_file = ""
    s.cur_spec = ""
    return s
end

"""
    _member_def_line!(s, line, cu_index, comp_dir, file_tables)

One (stripped) line of the dump. A DIE header closes the open subprogram and
opens the next one, noting a declaration's record when its parent is a class,
struct or union; a subprogram's `DW_AT_decl_file` (resolved as the type pass
resolves it) and `DW_AT_specification` are kept, in either order.
"""
function _member_def_line!(s::_MemberDefScan, line::AbstractString, cu_index::Int, comp_dir::AbstractString,
                           file_tables::Vector{Dict{Int,String}})
    if startswith(line, "<") && occursin("Abbrev Number", line)
        _member_def_close!(s)
        h = match(r"^<(\d+)><([0-9a-fA-F]+)>: Abbrev Number: \d+ \(DW_TAG_(\w+)\)", line)
        h === nothing && return s
        d = parse(Int, h.captures[1])
        off = "0x" * h.captures[2]
        tag = String(h.captures[3])
        s.tag_at_depth[d] = (off, tag)
        if tag == "subprogram"
            s.cur = off
            p = get(s.tag_at_depth, d - 1, nothing)
            (p !== nothing && p[2] in ("class_type", "structure_type", "union_type")) && (s.record_of[off] = p[1])
        end
        return s
    end
    s.cur === nothing && return s
    if occursin("DW_AT_specification", line)
        m = match(r"DW_AT_specification\s*:\s*<(0x[0-9a-fA-F]+)>", line)
        m === nothing || (s.cur_spec = String(m.captures[1]))
    elseif occursin("DW_AT_decl_file", line)
        m = match(r"DW_AT_decl_file\s*:?\s*(\d+)", line)
        if m !== nothing && 1 <= cu_index <= length(file_tables)
            path = get(file_tables[cu_index], parse(Int, m.captures[1]), "")
            (!isempty(path) && !isabspath(path) && !isempty(comp_dir)) && (path = joinpath(comp_dir, path))
            s.cur_file = replace(path, '\\' => '/')
        end
    end
    return s
end

"""
    _member_definition_files(s) -> Dict{String,Vector{String}}

Record offset => the files its members are defined in, from a finished scan
(`_MemberDefScan`). A definition whose declaration is not a member of a
record (a free function's) is passed over.
"""
function _member_definition_files(s::_MemberDefScan)::Dict{String,Vector{String}}
    _member_def_close!(s)
    out = Dict{String,Vector{String}}()
    for (spec, file) in s.defs
        rec = get(s.record_of, spec, nothing)
        rec === nothing || push!(get!(() -> String[], out, rec), file)
    end
    return out
end

"""
    _member_definition_headers(files, decl_files) -> Vector{String}

The headers among `files` (where a record's members are defined) a generated
unit may include for the record, sorted: a header by `_inline_ctor_headers_of`'s
rule (a source file the member is defined in is the library's own unit, which
has its symbol), not a toolchain header, and not one of the record's own
`decl_files`.
"""
function _member_definition_headers(files, decl_files)::Vector{String}
    own = Set{String}(String(f) for f in decl_files)
    return String[h for h in _inline_ctor_headers_of(files) if !(h in own) && !_is_system_decl_file(h)]
end

"""
    _record_provenance!(def, scopes_or_defs, decl_files) -> def

Where the definitions merged under one bare name were declared, on the kept
entry: `scopes`, the sorted distinct enclosing scopes (`""` at global scope;
each definition's `scope`, or the strings given), and `decl_files`, the sorted
distinct `/`-separated header paths. Neither key is written when nothing is
known, so a reader that needs them fails safe. Graph mode's cross-library
type identity reads `scopes` (two libraries' `Config` are one type only when
their scopes meet) and reports `decl_files`; nothing else does.
`member_definition_files`, where given: the headers the record's members are
defined in outside it (`_member_definition_headers`), which the generated
units include after `decl_files` (`_record_unit_headers`); not written when
there is none.
"""
function _record_provenance!(def::AbstractDict, scopes_or_defs::AbstractVector, decl_files::AbstractVector;
                             member_definition_files::AbstractVector = String[])
    scopes = String[]
    for x in scopes_or_defs
        if x isa AbstractDict
            haskey(x, "scope") && push!(scopes, String(x["scope"]))
        else
            push!(scopes, String(x))
        end
    end
    isempty(scopes) || (def["scopes"] = sort!(unique!(scopes)))
    isempty(decl_files) || (def["decl_files"] = sort!(unique!(String[String(f) for f in decl_files])))
    let defined_in = _member_definition_headers(member_definition_files, decl_files)
        isempty(defined_in) || (def["member_definition_files"] = defined_in)
    end
    return def
end

"""
    _canonical_definition(defs) -> Dict

The definition `parse_dwarf_dump` keeps when one bare name has several: the one
whose `_canonical_text` sorts first. It depends on the definitions alone, not on
the order they were found in, so neither the Julia release, nor the DIE offsets,
nor the order of the compile units can move it.

Definitions that agree on `_layout_signature` are one type, differently spelled,
and any of them is right. Definitions that disagree are distinct types sharing a
name (a pimpl `impl` per class), and a bare-name key can describe only one: the
kept one is marked `"conflict"`. It is still the layout every reference by that
name gets, as it was before, so no call may pass it by value
(`FunctionGen.conflicted_within`).

A conflicted entry also records `"conflict_sizes"`, the distinct byte sizes of
all its definitions in ascending order. An enum crosses a call as an integer of
its width, so one whose definitions differ only in their enumerators still
crosses correctly; the sizes say whether they do.
"""
function _canonical_definition(defs::AbstractVector)
    length(defs) == 1 && return defs[1]
    best = defs[argmin(map(_canonical_text, defs))]
    if length(unique(map(_layout_signature, defs))) > 1
        best["conflict"] = true
        best["conflict_sizes"] = sort!(unique!(Int[s for s in map(_definition_byte_size, defs)
                                                   if s !== nothing]))
    end
    return best
end

# A record's or enum's `byte_size` (`"0x18"`) as an Int; `nothing` without one.
"""
    _members_cover_record(def) -> Bool

Do `def`'s own byte-offset members tile `[0, byte_size)` without a gap? Then no
base subobject has room: every base is empty (the empty-base optimisation),
whatever the DWARF says or fails to say about it. Bitfields are not counted.
"""
function _members_cover_record(def::AbstractDict)::Bool
    total = _definition_byte_size(def)
    total === nothing && return false
    iv = Tuple{Int,Int}[]
    for m in get(def, "members", ())
        o = get(m, "offset", nothing)
        o === nothing && continue
        sz = get(m, "size", 0)
        sz isa Integer && sz > 0 || continue
        s = string(o)
        a = startswith(s, "0x") ? parse(Int, s[3:end]; base = 16) : parse(Int, s)
        push!(iv, (a, a + Int(sz)))
    end
    isempty(iv) && return false
    sort!(iv)
    cur = 0
    for (a, b) in iv
        a > cur && return false
        cur = max(cur, b)
    end
    return cur >= total
end

"""
    _memberless_record_entry(name, type_info) -> Bool

Whether a library record with no member of its own gets a `struct_definitions`
entry: a definition (it has a `byte_size`) of more than zero bytes (GNU C's
empty struct has nothing to size), not an anonymous record (it exists to be
embedded) and not a lambda's closure type (nothing can name it). Every such
record does (2026-11-14): see the parser's note at its call.
"""
function _memberless_record_entry(name::AbstractString, type_info::AbstractDict)::Bool
    return something(_definition_byte_size(type_info), 0) > 0 &&
           get(type_info, "anonymous", false) != true &&
           !startswith(name, "(lambda")
end

function _definition_byte_size(def::AbstractDict)
    bs = get(def, "byte_size", nothing)
    bs === nothing && return nothing
    s = string(bs)
    return startswith(s, "0x") ? tryparse(Int, s[3:end]; base = 16) : tryparse(Int, s)
end

"""
    _by_value_record_name(c_type) -> Union{String,Nothing}

The record name a by-value parameter or return names, or `nothing` for a
pointer, reference, function pointer, array or `void`. Only TOP-LEVEL cv is
removed: `fstring<const char *>` keeps the `const` inside its argument list,
which is part of the name the record is keyed under.

A `*`, `&`, `(` or `[` inside the template arguments is not the type's own
declarator (`_outside_template_args`): `unique_ptr<int[], default_delete<int[]>>`,
`vector<Node *>`, `function<int (int)>` and `less<Node *>` are records. Read
over the whole spelling, each of them had no `record_abi` entry, so nothing
said that C++ returns it through a hidden pointer or that it is empty:
`std::unique_ptr<int[]>` was returned as eight bytes in a register while the
callee wrote through the first argument register (2026-11-23, the type
matrix).
"""
function _by_value_record_name(c_type::AbstractString)
    t = strip(c_type)
    t = replace(t, r"^(?:(?:const|volatile)\s+)+" => "")
    t = replace(t, r"(?:\s+(?:const|volatile))+$" => "")
    (isempty(t) || t in ("void", "unknown")) && return nothing
    occursin(r"[*&(\[]", _outside_template_args(t)) && return nothing
    return String(t)
end

# The key `t` is filed under in `table`: `t`, or `t` with leading scopes cut at
# depth 0 of its template arguments (`_scope_suffixes`), since tables are keyed
# by the bare DWARF name; `nothing` when there is none.
function _key_in(t::AbstractString, table::AbstractDict)
    for c in _scope_suffixes(t)
        haskey(table, c) && return c
    end
    return nothing
end

_member_offset_int(v) = v isa Integer ? Int(v) :
    (s = string(v); startswith(s, "0x") ? parse(Int, s[3:end]; base = 16) : parse(Int, s))

"""
    _laid_out_from_bases(def, lookup, own_members) -> Dict

A copy of the toolchain record `def` whose members are `own_members(def)` plus
every member of every non-empty, non-virtual base `lookup(type)` finds, at
depth, each at the base's offset plus its own (a bitfield's `data_bit_offset`
moved by as many bytes), sorted by offset; its `base_classes` keeps the empty
bases and any base `lookup` does not know, as before. A name two members share
is the first's in offset order and `<name>_1`, `<name>_2` after it. When a base
deeper down cannot be looked up, the copy keeps `def`'s own members and bases:
a layout missing bytes is worse than the old refusal-free shape.
"""
function _laid_out_from_bases(def::AbstractDict, lookup, own_members)
    out = Dict{String,Any}(def)
    shifted(m, d) = begin
        m2 = Dict{String,Any}(m)
        o = get(m, "offset", nothing)
        o === nothing || (m2["offset"] = "0x" * string(_member_offset_int(o) + d; base = 16))
        haskey(m, "data_bit_offset") && (m2["data_bit_offset"] = Int(m["data_bit_offset"]) + 8d)
        m2
    end
    function flatten(d::AbstractDict, at::Int)
        ms = Any[shifted(m, at) for m in own_members(d)]
        for b in get(d, "base_classes", ())
            get(b, "empty", false) == true && continue
            get(b, "virtual", false) == true && return nothing
            bd = lookup(String(get(b, "type", "")))
            bd === nothing && return nothing
            sub = flatten(bd, at + _member_offset_int(get(b, "offset", 0)))
            sub === nothing && return nothing
            append!(ms, sub)
        end
        return ms
    end

    members = Any[shifted(m, 0) for m in own_members(def)]
    kept = Any[]
    for b in get(def, "base_classes", ())
        bd = (get(b, "empty", false) == true || get(b, "virtual", false) == true) ? nothing :
             lookup(String(get(b, "type", "")))
        if bd === nothing
            push!(kept, b)
            continue
        end
        sub = flatten(bd, _member_offset_int(get(b, "offset", 0)))
        if sub === nothing
            out["members"] = own_members(def)
            return out
        end
        append!(members, sub)
    end
    # Offset order; a bitfield by its bits, a static (no offset, no bits) last.
    pos(m) = get(m, "offset", nothing) !== nothing ? 8 * _member_offset_int(m["offset"]) :
             haskey(m, "data_bit_offset") ? Int(m["data_bit_offset"]) : typemax(Int)
    sort!(members; by = pos, alg = Base.Sort.DEFAULT_STABLE)
    seen = Dict{String,Int}()
    for m in members
        n = String(get(m, "name", ""))
        k = get(seen, n, 0)
        seen[n] = k + 1
        k == 0 || (m["name"] = "$(n)_$(k)")
    end
    out["members"] = members
    if isempty(kept)
        delete!(out, "base_classes")
    else
        out["base_classes"] = kept
    end
    return out
end

"""
    _promote_toolchain_records!(struct_defs, toolchain_defs, seed_types; empty_records, empty_unions,
                                by_reference, stopped) -> Vector{String}

Put back into `struct_defs` the toolchain records the library holds or passes by
value, and return their keys, sorted. Each one is marked `"toolchain" => true`.

`parse_dwarf_dump`'s provenance gate keeps a record declared in a toolchain header
out of `struct_defs`: it is not the library's API. But a function that returns
`std::pair<double, double>` needs that pair's layout to be called, and without it
both generators emit an ABI trap (`FunctionGen.by_value_crossing` says
`:opaque`). So does a library record holding one by value, whose member was a
byte blob and whose by-value crossings were traps. `record_abi` carried the
pair's size and pass convention all along; only its members were missing.

A record is reached from `seed_types` (the by-value returns, parameters and
globals of what the library exports; `parse_dwarf_dump` gates them on the
dynamic symbol table) and from what a reached record holds by value, through
members (arrays included) and bases, whether that record is the library's own
(`Span { std::pair<int, int> range; … }` returned by value) or one promoted
here. A library record nothing exported crosses by value promotes nothing. It is promoted only
when its whole by-value closure has a layout: every member a scalar (a
`complex float`/`double`/`long double` included: the parser reads the width off
the base type's `byte_size`, `_complex_base_name`), pointer, reference, enum,
STL container (held as bytes, as in a library record), library record or
promotable toolchain record, and every base one of those last two or marked
`"empty"` (`std::pair`'s `__pair_base`). Anything else stays out, and its
crossings stay traps: a virtual base, a conflicted entry, a member nothing can
lay out.

**A toolchain record is laid out from its bases** (`_laid_out_from_bases`): a
promoted one gets every member of every non-empty, non-virtual base, at depth,
at the base's offset plus the member's, in place of that base, and its
`base_classes` keeps only the empty ones. libstdc++'s `std::tuple` and
`std::optional` have no member of their own (the parser gives such a toolchain
record an entry for this), so they had no layout; and every reader of a
definition (StructGen, the SysV classifier, both generators) reads members at
offsets, so a flattened record needs nothing new downstream. A name two
members share (each `_Head_base`'s `_M_head_impl`) is kept by the first in
offset order; the later ones are `<name>_1`, `<name>_2`.

**A member that is an empty record holds nothing, and is dropped**
(`empty_records`, the 1-byte ones): `_Empty_byte` beside a `std::optional`'s
value and the memberless union that ends `std::variant`'s chain, in a union;
a fixed-extent `std::span`'s extent, laid over its pointer
(`[[no_unique_address]]`), and `std::monostate` in the part of a variant that
holds it, in a struct. No convention gives such a member a class, and where it
has a byte of its own that byte is padding, which every reader lays out from
the offsets around it. In a struct a library's own empty record is kept: it
has an entry, and it is the library's name for a part.

**A record C++ passes by its address (`by_reference`) gains no layout that
way**: where it, or any part it holds at any depth, is whole only because a
memberless union (`empty_unions`) or a struct's empty member was dropped, it
stays out. A `std::variant` holding a `std::string` crosses by its address and
is held as its bytes, so it needs no layout, and with one it would be taken for
a class the thunk makes a temporary of. The question is each record's own
convention, never that of the union inside: libstdc++ 16's union has the
destructor, and in the C++17 mode of 14 and older the union is plain and only
`_Variant_storage` around it is not.

**A toolchain enum with no enumerators** (`std::byte`, `std::align_val_t`;
`toolchain_defs["__enum__<name>"]`) comes back the same way, as
`struct_defs["__enum__<name>"]` marked `"toolchain"`: reached by value it is
the integer the call crosses, and a member of that type is complete. It is
also put back where a seed or a walked record names it behind a pointer or
reference, which a record is not: the enum is the type that pointer is typed
with (`std::byte*` is `Ptr{byte}`), and it holds nothing whose layout could be
missing. One no exported function, exported global or reached record names
stays out. (A toolchain enum WITH enumerators was never set aside.)

Never promoted: an STL container, which keeps its own path (pointer in, byte blob
out; `stl_container_size`), and a name on `INTERNAL_TYPE_BLOCKLIST`, which no
generator emits. A library record of the same name keeps its entry.

`stopped` is given, for each toolchain record reached by value that stays out
though it is defined here, what stopped its layout ("its member `x` is a `T`,
which …"), for the refusal of the functions that cross it.
"""
function _promote_toolchain_records!(struct_defs::AbstractDict, toolchain_defs::AbstractDict,
                                     seed_types; empty_records = Set{String}(),
                                     empty_unions = Set{String}(), by_reference = Set{String}(),
                                     stopped::AbstractDict = Dict{String,String}())::Vector{String}
    isempty(toolchain_defs) && return String[]
    promotable(k) = !(k in INTERNAL_TYPE_BLOCKLIST) && stl_container_size(k) == 0
    is_union(def) = get(def, "kind", "struct") == "union"
    # The members a definition contributes: all of them, less the empty records
    # (see above).
    empty_record(t) = any(c -> c in empty_records, _scope_suffixes(something(_by_value_record_name(t), "")))
    holds_nothing(def, t) = empty_record(t) && (is_union(def) || _key_in(String(t), struct_defs) === nothing)
    # A dropped member that a record passed by its address may not owe its
    # layout to: all but a struct among a union's (`_Empty_byte`).
    address_bars(def, t) = holds_nothing(def, t) &&
                           (!is_union(def) || any(c -> c in empty_unions, _scope_suffixes(String(t))))
    own_members(def) = [m for m in get(def, "members", ()) if !holds_nothing(def, get(m, "c_type", ""))]

    # The type `t` holds in place: `nothing` for a pointer, reference or function
    # pointer (it holds an address), else the spelling with top-level cv and
    # array extents removed.
    function held(t::AbstractString)
        s = strip(replace(String(t), r"^(?:(?:const|volatile)\s+)+" => ""))
        s = strip(replace(s, r"(?:\s+(?:const|volatile))+$" => ""))
        m = match(r"^(.*?)\s*((?:\[\d*\])+)$", s)
        m === nothing || (s = strip(String(m.captures[1])))
        # The declarators outside the template arguments: `pair<int*, bool>`
        # holds a record, `pair<int, bool>*` an address.
        (occursin(r"[*&(]", _outside_template_args(s)) || startswith(s, "function_ptr")) && return nothing
        return String(s)
    end

    # What stops each record looked at: `nothing` where its layout is whole.
    verdict = Dict{String,Union{Nothing,String}}()
    # The records whole only because of such a member, their own or a part's.
    owes = Set{String}()
    function complete(key::String, stack::Vector{String})
        haskey(verdict, key) && return verdict[key] === nothing
        key in stack && return false   # nothing holds itself by value; a cycle is a misparse
        push!(stack, key)
        def = toolchain_defs[key]
        why = stopping_part(def, stack)
        pop!(stack)
        if why === nothing &&
           (any(m -> address_bars(def, String(get(m, "c_type", ""))), get(def, "members", ())) ||
            any(t -> (k = _key_in(something(held(t), ""), toolchain_defs); k !== nothing && k in owes), parts(def)))
            push!(owes, key)
            key in by_reference &&
                (why = "C++ passes it by its address, and a part of it is an empty record")
        end
        verdict[key] = why
        return why === nothing
    end
    parts(def) = Iterators.flatten(((String(get(m, "c_type", "")) for m in get(def, "members", ())),
                                    (String(get(b, "type", "")) for b in get(def, "base_classes", ()))))
    function stopping_part(def, stack)
        get(def, "conflict", false) == true && return "different types here share its name"
        for m in own_members(def)
            t = String(get(m, "c_type", ""))
            holds_ok(t, stack) && continue
            member = "its member `$(get(m, "name", ""))`"
            return t in ("", "unknown") ? "$member has a type RepliBuild does not read (a pointer to a member is one)" :
                                          "$member is a `$t`$(inner_reason(t))"
        end
        for b in get(def, "base_classes", ())
            t = String(get(b, "type", ""))
            get(b, "virtual", false) == true && return "`$t` is a virtual base of it"
            (get(b, "empty", false) == true || base_ok(t, stack)) || return "its base is `$t`$(inner_reason(t))"
        end
        return nothing
    end
    # Why the part of type `t` has no layout, after "its member `x` is a `T`".
    function inner_reason(t::String)
        e = something(held(t), t)
        tk = _key_in(e, toolchain_defs)
        tk === nothing && _key_in(e, struct_defs) === nothing && return ", which this library's DWARF does not define"
        why = tk === nothing ? nothing : get(verdict, tk, nothing)
        return why === nothing ? ", which RepliBuild does not lay out" : ", and of that $why"
    end
    function holds_ok(t::String, stack)
        e = held(t)
        e === nothing && return true
        (isempty(e) || e in ("unknown", "Any", "void")) && return false
        get_type_size(e) > 0 && return true
        # `_complex_base_name`'s spellings, which only a sized base type gets.
        e in ("complex float", "complex double", "complex long double") && return true
        cuts = _scope_suffixes(e)
        any(c -> haskey(struct_defs, "__enum__" * c) || haskey(toolchain_defs, "__enum__" * c), cuts) && return true
        stl_container_size(e) > 0 && return true
        _key_in(e, struct_defs) !== nothing && return true
        tk = _key_in(e, toolchain_defs)
        return tk !== nothing && promotable(tk) && complete(tk, stack)
    end
    function base_ok(t::String, stack)
        isempty(t) && return false
        _key_in(t, struct_defs) !== nothing && return true
        tk = _key_in(t, toolchain_defs)
        return tk !== nothing && promotable(tk) && complete(tk, stack)
    end

    promoted = String[]
    walked = Set{String}()
    # A record in `struct_defs` reached by value: what it holds is reached too.
    function walk(key::String)
        key in walked && return
        push!(walked, key)
        def = struct_defs[key]
        for m in get(def, "members", ())
            reach(String(get(m, "c_type", "")))
        end
        for b in get(def, "base_classes", ())
            reach(String(get(b, "type", "")))
        end
    end
    # A toolchain enum with no enumerators that `e` names (`std::byte`): put
    # back whole, since an enum holds nothing. `true` when `e` is an enum.
    function reach_enum(e::AbstractString)
        for c in _scope_suffixes(e)
            ek = "__enum__" * c
            haskey(struct_defs, ek) && return true
            (haskey(toolchain_defs, ek) && !(c in INTERNAL_TYPE_BLOCKLIST)) || continue
            def = Dict{String,Any}(toolchain_defs[ek])
            def["toolchain"] = true
            struct_defs[ek] = def
            push!(promoted, ek)
            return true
        end
        return false
    end
    function reach(t::AbstractString)
        e = held(t)
        if e === nothing
            # An address. A record behind it is not held, and stays out; an
            # enum is the type the pointer is typed with (`std::byte*` is
            # `Ptr{byte}`), which the wrapper can only spell if it emits it.
            s = replace(String(t), r"\b(?:const|volatile)\b" => "")
            s = replace(s, r"(?:\[\d*\])+\s*$" => "")
            occursin('(', s) || reach_enum(strip(replace(s, r"[*&\s]+$" => "")))
            return
        end
        isempty(e) && return
        stl_container_size(e) > 0 && return
        lk = _key_in(e, struct_defs)
        lk === nothing || return walk(lk)                # the library's own, or done
        tk = _key_in(e, toolchain_defs)
        tk === nothing && reach_enum(e) && return
        (tk === nothing || !promotable(tk)) && return
        if !complete(tk, String[])
            stopped[tk] = something(get(verdict, tk, nothing), "it holds itself")
            return
        end
        def = _laid_out_from_bases(toolchain_defs[tk], k -> begin
                  bk = _key_in(k, toolchain_defs)
                  bk === nothing ? nothing : toolchain_defs[bk]
              end, own_members)
        def["toolchain"] = true
        struct_defs[tk] = def
        push!(promoted, tk)
        walk(tk)
    end

    for t in seed_types
        reach(String(t))
    end
    return sort!(promoted)
end

# Whether the scope of a definition is the C++ standard library's own.
_is_std_scope_name(scope::AbstractString) =
    (top = first(split(scope, "::")); top in ("std", "__gnu_cxx") || startswith(top, "__cxx"))

# The type behind every pointer, reference, array and qualifier of `t`, and how
# many pointers and references stood in front of it; `nothing` for a function
# pointer, `void` and a type the DWARF does not name.
function _pointed_name(t::AbstractString)
    s = strip(String(t))
    (occursin('(', _outside_template_args(s)) || startswith(s, "function_ptr")) && return nothing
    marks = 0
    while true
        n = replace(s, r"^(?:(?:const|volatile)\s+)+" => "")
        n = replace(n, r"(?:\s*\b(?:const|volatile))+$" => "")
        n = replace(n, r"\s*(?:\[\d*\])+$" => "")
        if endswith(n, '*') || endswith(n, '&')
            marks += 1
            n = n[1:prevind(n, lastindex(n))]
        end
        n = strip(n)
        n == s && break
        s = n
    end
    (isempty(s) || s in ("void", "unknown", "Any")) && return nothing
    return (String(s), marks)
end

"""
    _pointee_records(struct_defs, toolchain_defs, record_facts, parameters, named; kw...)
        -> Dict{String,Dict{String,Any}}

What the wrapper needs to know of the records it can name but has no definition
of, by record name: the metadata's `pointee_records`.

`struct sockaddr_in` is declared in a system header, so the provenance gate keeps
it out of `struct_defs`, and nothing crosses it by value. `int
uv_ip4_addr(const char *, int, struct sockaddr_in *addr)` still asks the caller
to allocate one. The wrapper had only the name (`struct sockaddr_in end`, no
bytes), so the documented `Ref(T())` gave C the address of an object of no size
to write sixteen bytes to (libuv, 2026-12-31).

Each entry has `byte_size` and `empty` (no member and no base: a C++ tag, whose
object no one reads or writes), or `conflict` where different types share the
name. A record that is only declared has none: nobody can allocate one in C
either. `named` are the C spellings the wrapper can name a type by: what exported
functions take and return and what the library's records and globals hold.

An entry has a `definition` too, the shape of `struct_defs`', where the record is

  * what an exported function takes by exactly one pointer (`parameters`: their
    spellings). A pointer a function returns and one inside a record promote
    nothing, nor does a reference;
  * no template and declared outside C++'s standard library, whose types cross as
    Julia values of their own (`std::pair`, `std::optional`, a container);
  * not a class C++ passes by its address: one with a constructor, a destructor
    or a virtual function is not made by filling bytes;
  * laid out whole, by `_promote_toolchain_records!`'s own rule, which is asked on
    a copy with the record as the seed. What it holds by value comes with it.

It is a table of its own, not entries of `struct_defs`: such a record never
crosses by value, so the thunks, the generated units and the by-value rules have
nothing to do with it. The wrap reads it (`Wrapper._adopt_pointee_records!`).
"""
function _pointee_records(struct_defs::AbstractDict, toolchain_defs::AbstractDict,
                          record_facts::AbstractDict, parameters, named; kw...)
    out = Dict{String,Dict{String,Any}}()
    known(e) = any(c -> haskey(struct_defs, c) || haskey(struct_defs, "__enum__" * c), _scope_suffixes(e))

    seeds = Set{String}()
    for t in parameters
        p = _pointed_name(String(t))
        # One pointer, and nothing around it: no reference, no array of them.
        (p === nothing || p[2] != 1 ||
         !endswith(rstrip(replace(String(t), r"(?:\s*\b(?:const|volatile))+$" => "")), '*')) && continue
        e = p[1]
        (known(e) || occursin('<', e)) && continue
        key = _key_in(e, toolchain_defs)
        key === nothing && continue
        def, facts = toolchain_defs[key], get(record_facts, key, Dict{String,Any}())
        scope = get(facts, "scope", nothing)
        (scope isa AbstractString && !_is_std_scope_name(scope)) || continue
        (get(facts, "pass", nothing) == "reference" || get(facts, "conflict", false) == true ||
         !isempty(get(def, "base_classes", ()))) && continue
        push!(seeds, key)
    end
    if !isempty(seeds)
        scratch = Dict{String,Any}(struct_defs)
        for key in _promote_toolchain_records!(scratch, toolchain_defs, sort!(collect(seeds)); kw...)
            def = scratch[key]
            out[key] = Dict{String,Any}("byte_size" => something(_definition_byte_size(def), 0),
                                        "empty" => false, "definition" => def)
        end
    end

    held = (String(get(m, "c_type", "")) for r in collect(values(out)) for m in get(r["definition"], "members", ()))
    for t in Iterators.flatten((named, held))
        p = _pointed_name(String(t))
        (p === nothing || known(p[1])) && continue
        key = _key_in(p[1], record_facts)
        (key === nothing || haskey(out, key)) && continue
        facts = record_facts[key]
        size = _definition_byte_size(facts)
        out[key] = get(facts, "conflict", false) == true ? Dict{String,Any}("conflict" => true) :
                   size === nothing ? continue :
                   Dict{String,Any}("byte_size" => size, "empty" => get(facts, "empty", false) == true)
    end
    return out
end
