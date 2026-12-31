# Compiler/ForcedUnitPlans.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# The forced unit's plans (step 4b), made at metadata extraction: which
# inline constructors, member functions, pure virtuals, default-argument
# calls, virtual calls and `new` rows there are, how each is spelled, and
# the identity a row's function takes in the metadata.

# =============================================================================
# FORCED INLINE CONSTRUCTORS
# -----------------------------------------------------------------------------
# A constructor defined inline in a header and used by no translation unit of
# the library has no definition in the library: the class DIE declares it
# (`DW_AT_declaration`, with its linkage name), `nm` has no `C1`/`C2` for it,
# and the class cannot be built from Julia. Bullet's `btSphereShape(btScalar)`,
# `btDefaultMotionState(const btTransform&, …)` and
# `btRigidBody::btRigidBodyConstructionInfo(…)` were that shape (2026-11-15),
# and the Hub carried a hand-written placement-new shim per class. Consumer
# compensation is a feature request, so the build now emits those definitions
# itself, the way the templates TU above makes libc++ emit container members:
# a generated unit that includes each record's header and odr-uses the
# constructor through placement new (`replibuild_force::ctor<T, A...>`), so
# clang emits the real `C1`/`C2` definitions into the library. The constructors
# are then definitions in the DWARF and in the symbol table, and nothing
# downstream changes: GeneratorCpp wraps them as any constructor.
#
# The set is declared minus defined, both of which the build has after its
# first link (`_inline_constructor_plan`): every library record's declared
# constructors (`record_abi[name]["constructors"]`) less the ones the symbol
# table defines. So the unit is written after the first metadata extraction,
# and `compile_project` compiles it, relinks, and extracts again. Only a
# declared constructor (a declaration DIE), never an implicit one; a template
# constructor, a deleted one, a private or protected one, and one the unit
# cannot spell are skipped and named. The unit's guard (`is_abstract`,
# `is_constructible`) emits nothing for an abstract class or a constructor it
# cannot call, so the unit always compiles for those; a header that does not
# compile on its own drops its classes with the compiler's first line.
#
# The spelling of the class and of each parameter is the compiler's own: the
# demangled `C4` key (`_demangle`, libstdc++'s `__cxa_demangle` from Julia's
# own runtime, else `c++filt`). DWARF keys records by bare name and a
# declaration's formal parameters carry no names, so the DWARF `c_type`s could
# neither qualify `btRigidBody::btRigidBodyConstructionInfo` nor be relied on
# for the parameter list; the mangled name is the compiler's full answer.
#
# The same unit defines the library's other inline member functions
# (`_inline_method_plan`, 2026-11-15): Bullet's `btRigidBody::applyCentralImpulse`,
# `setLinearVelocity` and `getLinearVelocity` are defined in the class body and
# called by nothing in `src/`, so they had no symbol either. A member function
# has an address, so the unit takes it instead of calling anything.
#
# What the pass cannot see: under constructor homing (clang's default `-g`), a
# class whose constructors are ALL inline and unused is declaration-only in
# every CU's DWARF, so its constructors are not declared anywhere the parser
# can read. `-fstandalone-debug` (Bullet, box2d) makes the definition appear
# and the pass then forces its constructors; see the F4 entry in CLAUDE.md.
# =============================================================================

"Generated unit defining the library's declared-but-undefined inline constructors."
_is_inline_ctor_tu(cpp_file::AbstractString)::Bool =
    basename(cpp_file) == "replibuild_ctors.cpp"

"A unit RepliBuild generated to force definitions (the templates TU, the inline-constructor unit)."
_is_generated_force_tu(cpp_file::AbstractString)::Bool =
    _is_template_instantiation_tu(cpp_file) || _is_inline_ctor_tu(cpp_file) || _is_visible_records_tu(cpp_file)

"Split `s` at depth-0 commas (`<>`, `()`, `[]`, `{}` nest), each part stripped."
function _split_depth0_commas(s::AbstractString)::Vector{String}
    out = String[]
    depth = 0
    start = firstindex(s)
    i = start
    n = lastindex(s)
    while i <= n
        c = s[i]
        if c in ('<', '(', '[', '{')
            depth += 1
        elseif c in ('>', ')', ']', '}')
            depth = max(0, depth - 1)
        elseif c == ',' && depth == 0
            push!(out, String(strip(s[start:prevind(s, i)])))
            start = nextind(s, i)
        end
        i = nextind(s, i)
    end
    push!(out, String(strip(s[start:end])))
    return out
end

"""
A non-type template argument the demangler writes as a cast of an integer
literal: `(ns::E)1` for an enumerator, `(short)-16382`, `(char)65`,
`(unsigned char)200`, `(__int128)5` (an `int`, `unsigned`, `long`, `bool`
argument is a bare literal, `-4`, `7u`, `256ul`, `true`). It opens a template
argument (after `<` or `, `) and ends one (before `,` or `>`). The type holds
no bracket of any kind: a type local to a function (`(f()::E)1`), in an
anonymous namespace or an unnamed one has one, and so do the casts no unit can
write back (`(decltype(nullptr))0`, `(double)[3ff0000000000000]`).
"""
const _NTTP_CAST = r"(?<=<|, )\([^()\[\]{}]+\)-?\d+(?=\s*[,>])"

"""
    _class_spellable(t) -> Bool

Whether the unit can write the class part `t` of a demangled name as it
stands: no paren but a cast-spelled template argument (`_NTTP_CAST`).
`Box<(e::Kind)1>` names the specialization `Box<e::Kind::fancy>` (a C-style
cast of an integer literal to an enum, or an integer type, is a constant
expression of that value and type, which is what the mangled name encoded),
so the cast is written as the demangler printed it. A `(` anywhere else is a
local class, a lambda, an anonymous namespace or a function type, which the
spellers refuse as before.
"""
_class_spellable(t::AbstractString) = !occursin('(', replace(String(t), _NTTP_CAST => "0"))

"""
    _local_template_argument(t) -> Bool

Whether the class part `t` has a template argument naming a type no unit can
name: one local to a function (`G<f()::E, (f()::E)1>`) or in an anonymous
namespace. The plans give such a row that reason; a private type passes
here and its row does not compile, which is the compiler's message.
"""
_local_template_argument(t::AbstractString) =
    (k = findfirst('<', t); k !== nothing &&
     (occursin("(anonymous namespace)", SubString(t, k)) || occursin(r"\)\s*::", SubString(t, k))))

const _LOCAL_TEMPLATE_ARGUMENT_SKIP = "a template argument names a type local to a function or in an anonymous namespace, which no unit can name"

"The class part of a demangled member's name (`_qualified_name_parts` less the last), ABI tags cut."
_class_part(dm::AbstractString) = (p = _qualified_name_parts(_without_abi_tags(dm)); join(p[1:end-1], "::"))

"""
    _constructor_spelling(demangled) -> Union{Nothing,Tuple{String,Vector{String}}}

The qualified class and the parameter spellings of a demangled constructor,
`("ic::Plain", ["int", "int"])` for `ic::Plain::Plain(int, int)`, or `nothing`
when the unit could not name it in C++: an anonymous namespace, a lambda or a
local class (an enclosing `(`), an ABI tag (`[abi:cxx11]`), a variadic list,
or a name with no class part at all. The forced unit's plans ask it of the
name without its tags (`_without_abi_tags`): a tag is no part of the C++
spelling.
"""
function _constructor_spelling(demangled::AbstractString)
    s = String(demangled)
    (open, local_open) = _param_list_paren(s)
    (open == 0 || local_open != 0) && return nothing
    close = _matching_paren(s, open)
    close == 0 && return nothing
    parts = _qualified_name_parts(s)
    length(parts) >= 2 || return nothing
    qualified = join(parts[1:end-1], "::")
    inner = strip(s[nextind(s, open):prevind(s, close)])
    params = isempty(inner) ? String[] : _split_depth0_commas(inner)
    unspellable(t) = occursin("(anonymous namespace)", t) || occursin("lambda", t) ||
                     occursin("[abi:", t) || occursin("...", t) || occursin("{", t) ||
                     occursin("unnamed", t) || isempty(t)
    (unspellable(qualified) || !_class_spellable(qualified)) && return nothing
    any(unspellable, params) && return nothing
    return (qualified, params)
end

"A standard-library scope (`std`, `std::__cxx11`, `__gnu_cxx`, `std::__1`)."
_is_stdlib_scope(scope) = (s = String(something(scope, "")); isempty(s) ? false :
    (first(split(s, "::")) in ("std", "__gnu_cxx") || startswith(s, "__cxx")))

const _HEADER_EXTENSIONS = (".h", ".hh", ".hpp", ".hxx", ".H", ".inl", ".ipp", ".tcc", ".ixx")

"""
The headers among a record's `decl_files` the unit includes, sorted. All of
them, not one: two records of one bare name (`btHeightfieldTerrainShape::Range`,
`btBatchedConstraints::Range`) merge under it, and a class template's
specialization is declared where the template is while its arguments live
elsewhere, so every header the name was seen in is needed to spell it.
"""
function _inline_ctor_headers_of(decl_files)::Vector{String}
    return sort!(unique!(String[String(f) for f in decl_files
                                if any(e -> endswith(String(f), e), _HEADER_EXTENSIONS) ||
                                   !occursin('.', basename(String(f)))]))
end

"""
    _record_unit_headers(def, template_headers = String[]) -> Vector{String}

The headers a generated unit's line naming a record includes, for every unit
that writes one (the forced unit's plans, `OwnershipUnit._record_headers`),
in this order:

1. `[types] template_headers` (`template_headers`), where the templates unit
   (`replibuild_templates.cpp`) is among the record's `decl_files`. An
   instance only that unit's explicit instantiation makes is declared there
   by the DWARF, and in no header (Imath's `Quat<double>`, nlohmann's
   `basic_json`): the recipe names the template's headers for exactly these
   types, and the templates unit is written under them.
2. The headers the record is declared in (`_inline_ctor_headers_of` of
   `decl_files`).
3. The headers its member functions are defined in, outside the class
   (`member_definition_files`): yaml-cpp declares `YAML::Node` in
   `node/node.h` and defines its members, `inline`, in `node/impl.h`. With the
   declaring header alone a member had no body in the unit, and the ownership
   unit's row named a destructor defined nowhere. The include block puts such
   a header last (`_include_block`); `template_headers` are not late.

A record with none of these, declared in the library's own source files, has
the headers the build found it in otherwise (`umbrella_headers`,
`_adopt_umbrella_headers!`), if any.

`def` is the record's `struct_definitions` entry, or its `decl_files` alone.
"""
function _record_unit_headers(def, template_headers = String[])::Vector{String}
    def isa AbstractDict || return String[]
    decl_files = get(def, "decl_files", String[])
    hs = _inline_ctor_headers_of(decl_files)
    for h in get(def, "member_definition_files", String[])
        String(h) in hs || push!(hs, String(h))
    end
    isempty(hs) && append!(hs, String[String(h) for h in get(def, "umbrella_headers", String[])])
    (isempty(template_headers) ||
     !any(f -> _is_template_instantiation_tu(String(f)), decl_files)) && return hs
    return unique(vcat(String[String(h) for h in template_headers], hs))
end
_record_unit_headers(decl_files::AbstractVector, template_headers = String[]) =
    _record_unit_headers(Dict{String,Any}("decl_files" => decl_files), template_headers)

# What a user can do about a class declared in a source file alone. Including
# the source would define the library a second time.
const _NO_HEADER_ADVICE = "; if a header the library ships declares it too, name that header in [wrap] shim_headers"

"""
    _umbrella_candidates(struct_defs, record_abi, template_headers) -> Vector{NamedTuple}

The library records no header declares, as the debug info says, that have a
constructor or member function a unit could force: `(key, type, size)`, `type`
as C++ names it from the global namespace, sorted by key. An amalgamated
library (one `.cpp` with every header pasted in, as simdjson ships) declares
all its classes so. A class no unit can name (in an anonymous namespace, local
to a function) is not one.
"""
function _umbrella_candidates(struct_defs::AbstractDict, record_abi::AbstractDict, template_headers = String[])
    out = NamedTuple{(:key, :type, :size),Tuple{String,String,Int}}[]
    for key in sort!(collect(String, keys(struct_defs)))
        startswith(key, "__enum__") && continue
        def = struct_defs[key]
        def isa AbstractDict || continue
        (get(def, "toolchain", false) == true || get(def, "conflict", false) == true) && continue
        isempty(get(def, "decl_files", String[])) && continue
        isempty(_record_unit_headers(def, template_headers)) || continue
        entry = get(record_abi, key, nothing)
        entry isa AbstractDict || continue
        (isempty(get(entry, "constructors", Any[])) && isempty(get(entry, "methods", Any[]))) && continue
        scope = get(def, "scope", nothing)
        (scope isa AbstractString && !_is_stdlib_scope(scope)) || continue
        type = isempty(scope) ? key : "$scope::$key"
        (_class_spellable(type) && !occursin(r"lambda|unnamed|\{", type)) || continue
        size = tryparse(Int, string(get(def, "byte_size", "")))
        size === nothing && continue
        push!(out, (key = key, type = type, size = size))
    end
    return out
end

"""
    _adopt_umbrella_headers!(config, struct_defs, record_abi) -> Int

Give each record declared in a source file alone (`_umbrella_candidates`) the
recipe's own headers (`[wrap] shim_headers`, `[types] template_headers`) as
`umbrella_headers`, where they declare it too: an amalgamated library ships a
header with the declarations its source repeats. The compiler answers, one
line per class: the name is a type there and has the size the library's has,
so a class of another layout under that name is not taken for it. Those left
keep their refusal, which says what to add. How many were found.
"""
function _adopt_umbrella_headers!(config::RepliBuildConfig, struct_defs::AbstractDict, record_abi::AbstractDict)::Int
    headers = unique(vcat(String[String(h) for h in config.wrap.shim_headers],
                          String[String(h) for h in config.types.template_headers]))
    isempty(headers) && return 0
    left = _umbrella_candidates(struct_defs, record_abi, config.types.template_headers)
    isempty(left) && return 0
    cache_dir = get_cache_path(config)
    mkpath(cache_dir)
    path = joinpath(cache_dir, "replibuild_umbrella_probe.cpp")
    ok = false
    for _ in 1:2
        isempty(left) && break
        text = join([(startswith(h, "<") || startswith(h, "\"")) ? "#include $h" : "#include \"$h\"" for h in headers], "\n") *
               "\n" * join(["static_assert(sizeof(::$(c.type)) == $(c.size), \"another layout\");" for c in left], "\n") * "\n"
        (ok, out) = _unit_probe(config, path, text)
        ok && break
        bad = _unit_bad_lines(out, path)
        left = [c for (i, c) in enumerate(left) if !haskey(bad, length(headers) + i)]
    end
    rm(path; force = true)
    ok || return 0
    for c in left
        struct_defs[c.key]["umbrella_headers"] = headers
    end
    return length(left)
end

"""
    _late_headers(structs) -> Set{String}

The headers a record's members are defined in (`member_definition_files`)
that declare no record of `structs`: a unit's include block puts them after
every other header (`_include_block`). Such a header is often written to be
included after the class's own (folly's and abseil's `-inl.h`), and the
block is otherwise sorted, where `node/impl.h` comes before `node/node.h`.
"""
function _late_headers(structs::AbstractDict)::Set{String}
    late = Set{String}()
    declaring = Set{String}()
    for (_, def) in structs
        def isa AbstractDict || continue
        union!(declaring, String[String(f) for f in get(def, "decl_files", String[])])
        union!(late, String[String(f) for f in get(def, "member_definition_files", String[])])
    end
    return setdiff!(late, declaring)
end

"""
    _header_context(h, rows, late) -> Vector{String}

What a header the rows list is checked beside, the umbrella aside, when it is
judged by itself (does it compile, does it define what the library's own unit
defines): nothing, unless it is late (`_late_headers`), then the other headers
of every row that lists it, which are its class's own: a header that defines
a class's members is often written to follow the class's header, and judged
alone it failed and left every row, though the unit includes it after them.
"""
function _header_context(h::AbstractString, rows, late::AbstractSet{String})::Vector{String}
    String(h) in late || return String[]
    return sort!(unique(String[String(x) for f in rows if String(h) in f["headers"]
                               for x in f["headers"] if !(String(x) in late)]))
end

"""
    _include_block(first, hs, late) -> Vector{String}

A unit's include block: `first` (`[wrap] shim_headers`) in its order, then
the headers `hs` the rows name, sorted, those in `late` last. With no late
header it is the block as it always was.
"""
function _include_block(first::AbstractVector, hs, late::AbstractSet{String})::Vector{String}
    all = sort!(unique(String[String(h) for h in hs]))
    isempty(late) && return unique(vcat(String[String(h) for h in first], all))
    return unique(vcat(String[String(h) for h in first], String[h for h in all if !(h in late)],
                       String[h for h in all if h in late]))
end

"""
    _inline_constructor_plan(struct_defs, record_abi, symbols, exclude_patterns;
                             demangle = _demangle) -> Dict

Declared minus defined: the constructors the library's own records declare
(`record_abi[name]["constructors"]`) that no symbol in `symbols` defines, as
`forced` rows (`class`, `symbol`, `type`, `parameters`, `headers`) the unit
instantiates, and `skipped` rows (`class`, `symbol`, `reason`) the wrap report
names. A toolchain record and a standard-library scope are nobody's to force
and are passed over silently; a library record is skipped with a reason when
its name has distinct definitions, when no header declares it, and per
constructor when it is implicit (`artificial`), deleted, not public, a
constructor template (`C4I…`), dropped by `[wrap] exclude_symbols`, or not
spellable (`_constructor_spelling`). Sorted by class, then symbol.
"""
function _inline_constructor_plan(struct_defs::AbstractDict, record_abi::AbstractDict, symbols,
                                  exclude_patterns::Vector{String}; demangle = _demangle,
                                  template_headers = String[])
    defined = Set{String}(String(get(s, "mangled", "")) for s in symbols if s isa AbstractDict)
    forced = Dict{String,Any}[]
    skipped = Dict{String,Any}[]
    skip(cls, sym, why) = push!(skipped, Dict{String,Any}("class" => cls, "symbol" => sym, "reason" => why))
    for name in sort!(collect(String, keys(struct_defs)))
        startswith(name, "__enum__") && continue
        def = struct_defs[name]
        def isa AbstractDict || continue
        entry = get(record_abi, name, nothing)
        entry isa AbstractDict || continue
        ctors = get(entry, "constructors", nothing)
        (ctors isa AbstractVector && !isempty(ctors)) || continue
        get(def, "toolchain", false) == true && continue
        _is_stdlib_scope(get(def, "scope", "")) && continue
        decl_files = get(def, "decl_files", String[])
        headers = _record_unit_headers(def, template_headers)
        record_reason = get(def, "conflict", false) == true ?
                        "the name has distinct definitions in this library" :
                        isempty(headers) ?
                        "declared in no header the unit can include" *
                        (isempty(decl_files) ? "" : " (" * join(decl_files, ", ") * ")") * _NO_HEADER_ADVICE : nothing
        for c in ctors
            c isa AbstractDict || continue
            sym = String(get(c, "symbol", ""))
            isempty(sym) && continue
            variants = _constructor_variants(sym)
            any(in(defined), variants) && continue         # the library defines it
            if record_reason !== nothing
                skip(name, sym, record_reason)
            elseif get(c, "artificial", false) == true
                skip(name, sym, "an implicit constructor, never declared")
            elseif get(c, "deleted", false) == true
                skip(name, sym, "deleted")
            elseif get(c, "accessibility", "public") != "public"
                skip(name, sym, String(c["accessibility"]))
            elseif occursin(r"C4I", sym)
                skip(name, sym, "a constructor template")
            else
                dm = demangle(sym)
                if dm === nothing
                    skip(name, sym, "the symbol does not demangle on this host")
                    continue
                end
                if !isempty(exclude_patterns) && !isempty(variants)
                    kept = _without_excluded_symbols(Set{String}(variants),
                                                     [Dict{String,Any}("mangled" => v, "demangled" => dm) for v in variants],
                                                     exclude_patterns)
                    if length(kept) < length(variants)
                        skip(name, sym, "dropped by [wrap] exclude_symbols")
                        skipped[end]["excluded"] = _excluded_spellings(variants, dm)
                        continue
                    end
                end
                spelled = _constructor_spelling(_without_abi_tags(dm))
                if spelled === nothing
                    skip(name, sym, _local_template_argument(_class_part(dm)) ?
                                    "$(_LOCAL_TEMPLATE_ARGUMENT_SKIP): $dm" : "cannot be spelled in C++: $dm")
                    continue
                end
                push!(forced, Dict{String,Any}("class" => name, "symbol" => sym, "type" => spelled[1],
                                               "parameters" => spelled[2], "headers" => headers))
            end
        end
    end
    return Dict{String,Any}("forced" => forced, "skipped" => skipped)
end

"""
    _source_types(params) -> Vector{String}

Parameter types as the demangler prints them, spelled as a generated unit can
write them. A `va_list` parameter is, on x86-64, a pointer to a type of the
compiler's own (`__va_list_tag*`), which no source can name: it is what an lvalue
of the compiler's `va_list` decays to, and no typedef is named, since one would
reach the debug information. The rows keep the demangler's spelling, which
names functions and is matched against symbols; only a unit's text takes this.
"""
_source_types(params) = String[p == "__va_list_tag*" ? "decltype(+*static_cast<__builtin_va_list*>(nullptr))" : String(p)
                               for p in params]

"""
    _method_spelling(demangled) -> Union{Nothing,NamedTuple}

How the forced unit names a demangled member function: `(type, name,
parameters, isconst, ref, structor)`, `("btRigidBody", "applyCentralImpulse",
["btVector3 const&"], false, "", false)` for `btRigidBody::applyCentralImpulse(
btVector3 const&)`. `ref` is the member's ref-qualifier (`"&"`, `"&&"`, or `""`). The parameter list is the LAST paren group, so
`operator()(int) const` reads as `operator()`; the name is cut at the last
depth-0 `::`, or at `::operator` for an operator (a conversion operator's
name holds a type, `operator float*`). `structor` says the name is the
class's own or starts with `~`.

`nothing` when the unit cannot take its address by that spelling: a member
function template or anything else whose demangling opens with a return type
(a depth-0 space before the name), a `volatile` member, a
variadic list, an anonymous namespace, a lambda or local class, or a name with
no class part.

An ABI tag is no part of the spelling (`_without_abi_tags`): on libstdc++ a
member returning `std::string` demangles as `C::text[abi:cxx11]() const`, and
`&C::text` names it; clang puts the tag back into the symbol it emits.
"""
function _method_spelling(demangled::AbstractString)
    (s, ref) = _cut_ref_qualifier(String(strip(_without_abi_tags(demangled))))
    isconst = false
    if endswith(s, " const")
        isconst = true
        s = String(strip(s[1:end-6]))
    end
    endswith(s, ")") || return nothing              # volatile
    # The opening paren of the last group.
    depth = 0
    open = 0
    i = lastindex(s)
    while i >= firstindex(s)
        c = s[i]
        if c == ')'
            depth += 1
        elseif c == '('
            depth -= 1
            if depth == 0
                open = i
                break
            end
        end
        i = prevind(s, i)
    end
    open <= firstindex(s) && return nothing
    prefix = s[1:prevind(s, open)]
    inner = strip(s[nextind(s, open):prevind(s, lastindex(s))])
    params = isempty(inner) ? String[] : _split_depth0_commas(inner)
    unspellable(t) = occursin("(anonymous namespace)", t) || occursin("lambda", t) ||
                     occursin("...", t) || occursin("{", t) ||
                     occursin("unnamed", t) || isempty(t)
    any(unspellable, params) && return nothing
    # Depth-0 positions of `::` and of spaces in the prefix (`<>` and `()` nest).
    function depth0(str, pred)
        out = Int[]
        d = 0
        for j in eachindex(str)
            c = str[j]
            if c in ('<', '(', '[', '{')
                d += 1
            elseif c in ('>', ')', ']', '}')
                d = max(0, d - 1)
            elseif d == 0 && pred(str, j)
                push!(out, j)
            end
        end
        return out
    end
    op = findlast("::operator", prefix)
    # An operator's own `<`, `>`, `()` would confuse the depth count, so the
    # class is cut before it and only the class is measured.
    if op !== nothing && !occursin(r"^::operator[\w]", SubString(prefix, first(op))) 
        type = prefix[1:prevind(prefix, first(op))]
        name = prefix[first(op)+2:end]
    else
        cuts = depth0(prefix, (str, j) -> str[j] == ':' && j < lastindex(str) && str[nextind(str, j)] == ':')
        isempty(cuts) && return nothing
        type = prefix[1:prevind(prefix, last(cuts))]
        name = prefix[last(cuts)+2:end]
        occursin('<', name) && return nothing       # a member function template
    end
    (isempty(type) || isempty(name)) && return nothing
    (unspellable(type) || !_class_spellable(type)) && return nothing
    isempty(depth0(type, (str, j) -> str[j] == ' ')) || return nothing   # a return type
    last_part = let c = depth0(type, (str, j) -> str[j] == ':' && j < lastindex(str) && str[nextind(str, j)] == ':')
        isempty(c) ? type : type[last(c)+2:end]
    end
    bare(t) = (k = findfirst('<', t); k === nothing ? t : t[1:prevind(t, k)])
    structor = startswith(name, "~") || name == bare(last_part)
    return (type = String(type), name = String(name), parameters = params,
            isconst = isconst, ref = ref, structor = structor)
end

"""
    _cut_ref_qualifier(s) -> (rest, ref)

`s`, a member function's spelling, without the ref-qualifier after its
parameter list (and `const`), and that qualifier: `"&"`, `"&&"` or `""`. A
conversion operator to a reference (`C::operator int&`) ends in `&` and has
none: a qualifier follows a `)` or `const`.
"""
function _cut_ref_qualifier(s::AbstractString)
    m = match(r"(?<=\))\s*(const)?\s*(&&?)\s*$", s)
    m === nothing && return (String(s), "")
    head = String(rstrip(s[1:prevind(s, m.offset)]))
    return (m.captures[1] === nothing ? head : head * " const", String(m.captures[2]))
end

"A plan row's ref-qualifier (its `ref`, stated only where the member has one)."
_row_ref(f::AbstractDict)::String = String(get(f, "ref", ""))

"""
    _inline_method_plan(struct_defs, record_abi, symbols, exclude_patterns;
                        demangle = _demangle) -> Dict

Declared minus defined, for member functions: every public, non-virtual
member function a library record declares (`record_abi[name]["methods"]`)
that no symbol in `symbols` defines, as `forced` rows (`class`, `symbol`,
`type`, `name`, `parameters`, `const`, `headers`) whose address the forced
unit takes, and `skipped` rows (`class`, `symbol`, `reason`).

Passed over silently, because they are not the gap: a constructor or
destructor (the constructor plan's, by the demangled name), an implicit or
deleted member, a private or protected one, and a virtual one, which clang
emits with the class's vtable wherever that is emitted. Skipped with a
reason: a record whose name has distinct definitions or that no header
declares, a symbol `[wrap] exclude_symbols` drops, a member the unit
cannot name (`_method_spelling`), and a member of a class template's
specialization (`_TEMPLATE_MEMBER_SKIP`) that is not one `[types] templates`
lists and the templates unit left to this one (`by_member`,
`_member_by_member_records!`). Whether a forced member has a body in its
header is not known here; `generate_inline_definitions` reads that off the
unit's IR. Sorted by class, then symbol.
"""
# A class template's members are `[types] templates`' to instantiate, all of
# them, per specialization the recipe names. Forced here they are a
# container's whole interface once per element type the library happens to
# use: 2,990 of Bullet's 4,999 undefined inline members were
# `btAlignedObjectArray<T>` and `btAlignedAllocator<T, 16>` over 216
# specializations, against 2,009 members of its classes.
const _TEMPLATE_MEMBER_SKIP = "a member of a class template's specialization (list the specialization in [types] templates to instantiate its members)"

"""
    _short_call_demangled(dm, sp, k) -> String

The demangled name a function calling the member `dm` (spelled `sp` by
`_method_spelling`) with its first `k` arguments takes as its identity:
`Class::f(prefix)`, `const` kept. A member whose name carries ABI tags keeps
them (`tg::Label::pad[abi:cxx11](int) const`), so the short call is named as
the member is (`tg_Label_pad_abi_cxx11`); every other is built from the
spelling, as it always was.
"""
function _short_call_demangled(dm::AbstractString, sp, k::Integer)::String
    if !occursin("[abi:", dm)
        return "$(sp.type)::$(sp.name)($(join(sp.parameters[1:k], ", ")))" * (sp.isconst ? " const" : "") * sp.ref
    end
    (s, _) = _cut_ref_qualifier(String(strip(dm)))
    endswith(s, " const") && (s = String(strip(s[1:end-6])))
    # The opening paren of the last group: tags hold no parentheses.
    depth = 0
    open = 0
    for i in reverse(collect(eachindex(s)))
        c = s[i]
        c == ')' && (depth += 1)
        if c == '('
            depth -= 1
            depth == 0 && (open = i; break)
        end
    end
    inner = strip(s[nextind(s, open):prevind(s, lastindex(s))])
    params = isempty(inner) ? String[] : _split_depth0_commas(inner)
    return s[1:prevind(s, open)] * "(" * join(params[1:k], ", ") * ")" * (sp.isconst ? " const" : "") * sp.ref
end

function _inline_method_plan(struct_defs::AbstractDict, record_abi::AbstractDict, symbols,
                             exclude_patterns::Vector{String}; demangle = _demangle,
                             template_headers = String[], by_member = Set{String}())
    defined = Set{String}(String(get(s, "mangled", "")) for s in symbols if s isa AbstractDict)
    forced = Dict{String,Any}[]
    skipped = Dict{String,Any}[]
    skip(cls, sym, why) = push!(skipped, Dict{String,Any}("class" => cls, "symbol" => sym, "reason" => why))
    for name in sort!(collect(String, keys(struct_defs)))
        startswith(name, "__enum__") && continue
        def = struct_defs[name]
        def isa AbstractDict || continue
        entry = get(record_abi, name, nothing)
        entry isa AbstractDict || continue
        methods = get(entry, "methods", nothing)
        (methods isa AbstractVector && !isempty(methods)) || continue
        get(def, "toolchain", false) == true && continue
        _is_stdlib_scope(get(def, "scope", "")) && continue
        decl_files = get(def, "decl_files", String[])
        headers = _record_unit_headers(def, template_headers)
        record_reason = get(def, "conflict", false) == true ?
                        "the name has distinct definitions in this library" :
                        isempty(headers) ? "declared in no header the unit can include" * _NO_HEADER_ADVICE : nothing
        for m in methods
            m isa AbstractDict || continue
            sym = String(get(m, "symbol", ""))
            (isempty(sym) || sym in defined) && continue
            # A constructor template's instance the library has, by its variants.
            occursin(r"C4I", sym) && any(in(defined), _constructor_variants(sym)) && continue
            (get(m, "artificial", false) == true || get(m, "deleted", false) == true ||
             get(m, "virtual", false) == true || get(m, "accessibility", "public") != "public") && continue
            dm = demangle(sym)
            if dm === nothing
                skip(name, sym, "the symbol does not demangle on this host")
                continue
            end
            spelled = _method_spelling(dm)
            spelled !== nothing && spelled.structor && continue
            if record_reason !== nothing
                skip(name, sym, record_reason)
                continue
            end
            if !isempty(exclude_patterns)
                kept = _without_excluded_symbols(Set{String}([sym]),
                                                 [Dict{String,Any}("mangled" => sym, "demangled" => dm)],
                                                 exclude_patterns)
                if isempty(kept)
                    skip(name, sym, "dropped by [wrap] exclude_symbols")
                    skipped[end]["excluded"] = _excluded_spellings([sym], dm)
                    continue
                end
            end
            if spelled === nothing
                skip(name, sym, _local_template_argument(_class_part(dm)) ? _LOCAL_TEMPLATE_ARGUMENT_SKIP :
                                "cannot be named in C++ (a member template, or a qualifier the unit does not spell)")
                continue
            end
            if occursin('<', spelled.type) && !(name in by_member)
                skip(name, sym, _TEMPLATE_MEMBER_SKIP)
                continue
            end
            push!(forced, Dict{String,Any}("class" => name, "symbol" => sym, "type" => spelled.type,
                                           "name" => spelled.name, "parameters" => spelled.parameters,
                                           "const" => spelled.isconst, "headers" => headers))
            isempty(spelled.ref) || (forced[end]["ref"] = spelled.ref)
        end
    end
    return Dict{String,Any}("forced" => forced, "skipped" => skipped)
end

# =============================================================================
# PURE VIRTUAL MEMBER FUNCTIONS
# -----------------------------------------------------------------------------
# `virtual const char *name() const = 0;` has no definition, so no symbol, and
# the wrap surface is built from the symbol table: an interface's own methods
# had no wrapper, and `Animal_name(p)` did not exist for the `Animal*` a
# factory returned (2026-11-17). What reaches such a member is the object's
# vtable, and the declaration DIE says where: its linkage name, its signature
# and its slot (`DW_AT_vtable_elem_location`). So the build gives each one a
# function row marked `vtable_only` (`_vtable_only_plan`,
# `_vtable_only_function_rows`), the thunk generator a thunk that is only a
# `jlcs.vcall` at that slot, with no callee to declare, and GeneratorCpp a
# Tier 2 wrapper. Such a row's `mangled` names no symbol: every reader that
# takes a row's name for one asks `_is_vtable_only` first.
# =============================================================================

"""
    _is_vtable_only(func) -> Bool

Whether a `functions` row of the metadata is a pure virtual member function:
declared, never defined, reached only through its object's vtable at
`vtable_slot`. Its `mangled` is the declaration's linkage name, which is no
symbol of the library: nothing may `dlsym` it, declare it as a callee, or
name it in a `ccall`.
"""
_is_vtable_only(func) = func isa AbstractDict && get(func, "vtable_only", false) == true

# A demangled member function without its class: what an overrider has to
# match (name, parameter list, cv- and ref-qualifiers). A virtual function is
# never a template, so its demangling opens with the class and carries no
# return type. `nothing` when the class cannot be cut off.
function _member_signature(demangled::AbstractString)
    dm = String(demangled)
    cls = extract_class_name(dm)
    (isempty(cls) || !startswith(dm, cls * "::")) && return nothing
    return String(dm[ncodeunits(cls)+3:end])
end

"""
    _mark_abstract_records!(record_abi, struct_defs; demangle = _demangle) -> record_abi

On each library record an object of which would still have a pure virtual
member function, `pure_virtuals`: those functions, demangled and sorted. They
are the record's own pure declarations (a pure virtual destructor among
them) and the ones it inherits and does not declare again.

C++ refuses to construct such a class. A wrapper could: its base-object
constructor is a symbol like any other, and run on storage of its own it
leaves an object whose vtable holds `__cxa_pure_virtual` in those slots, which
ends the process when anything calls one. GeneratorCpp reads this key and
refuses the constructor.

Only what the DWARF settles is claimed, so a class that is not abstract is
never called one. An inherited pure virtual counts when the path to its
declarer has no virtual base on it (through one, another branch of the
hierarchy can supply the overrider) and when every virtual member the class
declares has a readable signature; a base with no entry here, a toolchain
record, or a name with several definitions or scopes says nothing. A destructor is
never inherited as pure: every class has its own. A member overrides an
inherited pure virtual when its signature (name, parameter types, cv- and
ref-qualifiers) is the same, marked `virtual` in the DWARF or not; one of
another signature only hides it.
"""
function _mark_abstract_records!(record_abi::AbstractDict, struct_defs::AbstractDict; demangle = _demangle)
    spelled = Dict{String,Any}()             # symbol => (demangled, signature), or nothing
    spell(sym) = get!(spelled, sym) do
        dm = demangle(sym)
        dm === nothing && return nothing
        sig = _member_signature(dm)
        sig === nothing ? nothing : (String(dm), sig)
    end
    memo = Dict{String,Any}()                # record => [(signature, demangled)], or nothing: cannot say
    function unimplemented(name::String, stack::Vector{String})
        haskey(memo, name) && return memo[name]
        name in stack && return nothing
        def = get(struct_defs, name, nothing)
        if !(def isa AbstractDict) || get(def, "conflict", false) == true || get(def, "toolchain", false) == true
            return memo[name] = nothing
        end
        # Records are keyed by bare name: one defined in several scopes
        # (`a::Node`, `b::Node`) has the member rows of all of them under
        # this key, and which class a pure virtual is left in cannot be said.
        scopes = get(def, "scopes", nothing)
        (scopes isa AbstractVector && length(unique(scopes)) > 1) && return memo[name] = nothing
        entry = get(record_abi, name, nothing)
        rows = entry isa AbstractDict ? get(entry, "methods", Any[]) : Any[]
        declared = Set{String}()             # the signatures this record declares itself
        unreadable = false
        left = Dict{String,String}()         # signature => demangled declaration
        for m in rows
            m isa AbstractDict || continue
            # A member overrides a base's virtual function when it has its
            # name, parameter types and qualifiers (C++'s rule), whether or not
            # its DIE says `virtual`: clang can leave `DW_AT_virtuality` off an
            # override's declaration (concurrencpp's `manual_executor`, members
            # defined through a using-declaration at -O2). So every member's
            # signature answers an inherited pure virtual; only a virtual one
            # is pure. A member whose name cannot be read might be the
            # overrider when it is virtual; one that is not is a member
            # template (its name opens with a return type), never an overrider.
            isvirtual = get(m, "virtual", false) == true
            s = spell(String(get(m, "symbol", "")))
            if s === nothing
                isvirtual && (unreadable = true)
                continue
            end
            push!(declared, s[2])
            isvirtual && get(m, "pure", false) == true && (left[s[2]] = s[1])
        end
        push!(stack, name)
        for base in get(def, "base_classes", Any[])
            base isa AbstractDict || continue
            get(base, "virtual", false) == true && continue
            key = replace(String(get(base, "type", "")), r"^(?:class|struct)\s+" => "")
            inherited = unimplemented(key, stack)
            inherited === nothing && continue
            for (sig, dm) in inherited
                (startswith(sig, "~") || sig in declared || unreadable) && continue
                get!(left, sig, dm)
            end
        end
        pop!(stack)
        return memo[name] = sort!([(sig, dm) for (sig, dm) in left])
    end
    for name in sort!(collect(String, keys(struct_defs)))
        startswith(name, "__enum__") && continue
        left = unimplemented(name, String[])
        (left === nothing || isempty(left)) && continue
        entry = Dict{String,Any}(get(record_abi, name, Dict{String,Any}()))
        entry["pure_virtuals"] = sort!(String[dm for (_, dm) in left])
        record_abi[name] = entry
    end
    return record_abi
end

"""
    _vtable_only_plan(struct_defs, record_abi, symbols, dwarf_functions;
                      demangle = _demangle) -> Dict

Declared minus defined, for pure virtual member functions: every pure
virtual a library record declares (`record_abi[name]["methods"]` rows with
`pure`) that no symbol in `symbols` defines, as `bound` rows (`class`,
`symbol`, `demangled`, `slot`) that `_vtable_only_function_rows` turns into
function rows, and `skipped` rows (`class`, `symbol`, `reason`) the wrap
report names. A pure virtual the library also defines (`void A::f() {}` after
`= 0`) has a symbol and a row already, and is neither.

Skipped, each with its reason: a destructor (a wrapper calls a class's
destructors by symbol, the exact class's, and never through the vtable); a
private or protected member, which C++ would not let a caller name; a member
of a class with internal linkage (an unnamed namespace, a local class); a
variadic one, whose `...` a vtable call cannot forward; one whose declaration
records no slot or no object parameter, or that `dwarf_functions` (the
parser's function table) has no signature for; a symbol that does not
demangle. Toolchain records and standard-library scopes are passed over
silently. Sorted by class, then symbol.
"""
function _vtable_only_plan(struct_defs::AbstractDict, record_abi::AbstractDict, symbols,
                           dwarf_functions::AbstractDict; demangle = _demangle)
    defined = Set{String}(String(get(s, "mangled", "")) for s in symbols if s isa AbstractDict)
    bound = Dict{String,Any}[]
    skipped = Dict{String,Any}[]
    seen = Set{String}()
    skip(cls, sym, why) = push!(skipped, Dict{String,Any}("class" => cls, "symbol" => sym, "reason" => why))
    for name in sort!(collect(String, keys(struct_defs)))
        startswith(name, "__enum__") && continue
        def = struct_defs[name]
        def isa AbstractDict || continue
        get(def, "toolchain", false) == true && continue
        _is_stdlib_scope(get(def, "scope", "")) && continue
        entry = get(record_abi, name, nothing)
        entry isa AbstractDict || continue
        for m in get(entry, "methods", Any[])
            m isa AbstractDict || continue
            get(m, "pure", false) == true || continue
            sym = String(get(m, "symbol", ""))
            (isempty(sym) || sym in defined || sym in seen) && continue
            push!(seen, sym)
            dm = demangle(sym)
            if dm === nothing
                skip(name, sym, "the symbol does not demangle on this host")
                continue
            end
            sig = _member_signature(dm)
            info = get(dwarf_functions, sym, nothing)
            params = info isa AbstractDict ? get(info, "parameters", Any[]) : Any[]
            slot = get(m, "vtable_slot", nothing)
            if sig !== nothing && startswith(sig, "~")
                skip(name, sym, "a destructor: an object is ended by the wrapper of a destructor the library defines")
            elseif get(m, "accessibility", "public") != "public"
                skip(name, sym, "$(m["accessibility"]): not a member a caller of the class can name")
            elseif sig === nothing
                skip(name, sym, "its class cannot be read from its name: $dm")
            elseif occursin('(', _outside_template_args(extract_class_name(String(dm))))
                # `(anonymous namespace)::Step`, `run()::Local`: a class of one
                # translation unit, like its member functions, which are
                # local symbols and have no row either. (A `(` inside template
                # arguments is a function type: `Slot<void (int)>`.)
                skip(name, sym, "its class has internal linkage (an unnamed namespace or a local class)")
            elseif !(info isa AbstractDict)
                skip(name, sym, "the debug information has no signature for it")
            elseif get(info, "is_vararg", false) == true
                skip(name, sym, "variadic: a call through the vtable cannot forward `...`")
            elseif !(slot isa Integer)
                skip(name, sym, "its declaration records no vtable slot")
            elseif isempty(params) || String(get(params[1], "name", "")) != "this"
                skip(name, sym, "its declaration records no object parameter")
            else
                push!(bound, Dict{String,Any}("class" => name, "symbol" => sym, "demangled" => String(dm),
                                              "slot" => Int(slot)))
            end
        end
    end
    return Dict{String,Any}("bound" => bound, "skipped" => skipped)
end

"""
    _vtable_only_function_rows(plan, dwarf_functions) -> Vector{Dict{String,Any}}

One `functions` row per `bound` row of `_vtable_only_plan`: name, class and
`demangled` from the declaration's linkage name (`mangled`, which is no
symbol), the return type and the parameters the declaration DIE gives (`this`
first, the others named `arg<n>`: a declaration's parameters carry no names),
`has_object_pointer` (a virtual member is never static), and `vtable_only`
with its `vtable_slot`.
"""
function _vtable_only_function_rows(plan::AbstractDict, dwarf_functions::AbstractDict)
    rows = Dict{String,Any}[]
    for r in get(plan, "bound", Any[])
        sym = String(r["symbol"])
        dm = String(r["demangled"])
        info = dwarf_functions[sym]
        ret = Dict{String,Any}("c_type" => get(info, "c_type", "void"),
                               "julia_type" => get(info, "julia_type", "Cvoid"),
                               "size" => get(info, "size", 0))
        haskey(info, "vector_size") && (ret["vector_size"] = info["vector_size"])
        push!(rows, Dict{String,Any}(
            "name" => extract_function_name(dm),
            "mangled" => sym,
            "demangled" => dm,
            "return_type" => ret,
            "return_type_source" => "dwarf",
            "parameters" => Any[Dict{String,Any}(p) for p in get(info, "parameters", Any[])],
            "parameters_source" => "dwarf",
            "is_method" => true,
            "class" => extract_class_name(dm),
            "is_vararg" => false,
            "has_object_pointer" => true,
            "vtable_only" => true,
            "vtable_slot" => Int(r["slot"])))
    end
    return rows
end

# =============================================================================
# DEFAULT ARGUMENTS
# -----------------------------------------------------------------------------
# A C++ default argument exists only in the header: the mangled name spells
# every parameter, and clang writes no `DW_AT_default_value`. So
# `btDefaultMotionState(start)` had to be called with its second transform
# spelled out, and `btHingeConstraint::setLimit(lo, hi)` with all five
# arguments (2026-11-15, ObjectSim). The compiler knows the defaults, so the
# forced unit asks it: for a constructor or member function F of N parameters
# and each shorter prefix of them, one function in namespace
# `replibuild_default` makes that call, `self->f(a0, …, ak)`. Where the header
# gives no default the call is a compile error ON THAT ROW, which the unit's
# row tracing drops; where it compiles, clang has filled the defaults in and
# the function is the short call's entry point.
#
# That a row compiles does not say the call is F's. The arguments have exactly
# F's parameter types, but F with fewer arguments than it has parameters
# without defaults is not viable, and another overload the shorter call
# reaches through an implicit conversion then takes it: Imath's
# `half(FromBitsTag, unsigned short)` less one compiled as `half(float)` (an
# enum converts to float), tinygltf's `Value(const unsigned char*, size_t)`
# less one as `Value(bool)` (2026-12-11). So a row is kept only when the
# compiler's own IR of the unit shows the call naming F
# (`_row_selects_its_member`): a constructor row's body calls one of F's
# constructor variants, a static row's calls F. A member row's call may be
# virtual, which names no function, so the probe compile gives each member row
# a twin on the same line that makes the same call qualified
# (`self->Class::f(…)`: the same lookup and overload resolution, never
# virtual), and the twin's body is read (`replibuild_check::c<id>`, in the
# probe only). Several members of one name may share a prefix; each has its
# row, and the IR keeps the one the call is. A prefix another member of the
# class declares in full is not generated at all; that call is that member's.
#
# The second extraction gives each surviving function F's identity
# (`_apply_default_argument_identity!`): its symbol's demangled name becomes
# `Class::f(prefix)`, its first parameter `this`, so both receiver gates and
# every name derivation treat it as the method it stands for, with fewer
# parameters. On the Itanium ABI a function taking `Class*` first is called
# exactly as a member of `Class` is, by-value returns included (mingw too).
# =============================================================================

"The mangled-name prefix of default-argument function `id`: `_ZN18replibuild_default2d7E`."
_default_shim_prefix(id::Integer; static::Bool = false) =
    (n = (static ? "s" : "d") * string(id); "_ZN18replibuild_default$(length(n))$(n)E")

"""
    _default_argument_plan(struct_defs, record_abi, symbols, exclude_patterns;
                           demangle = _demangle) -> Dict

`candidates`: for every public constructor and member function a library
record declares (`record_abi[name]["methods"]`) and every proper prefix of
its parameters, one row (`id`, `class`, `symbol`, `type`, `name`, `ctor`,
`const`, `parameters`: the prefix, `omitted`, `headers`, `defined`,
`demangled`: `Class::f(prefix)`). Whether the header has defaults for the
omitted parameters, and whether the short call is this member's and not
another overload's, is not known here; the unit's compile and its IR answer
per row (`generate_inline_definitions`, `_row_selects_its_member`).
A member function that is not `const` has a second row for the same call
on no object (`static`): the call of a static member. Whether a member is
static is not asked of the debug info (clang 22 does not say so for every
one): of the two rows, exactly one compiles (`_default_argument_line`).

Left out: an implicit or deleted member, a private or protected one, a
destructor, an operator, a member the unit cannot name, a class template's
specialization, a toolchain or standard-library record, one with distinct
definitions or no header, a symbol `[wrap] exclude_symbols` drops, a prefix
another member of the record declares in full, and a prefix already listed
for the same member. Two members of one name that share a prefix each have
their row. `defined` says the symbol table defines the member (a constructor: any of its
variants); the unit keeps an undefined member's rows only when it defines the
member itself. Sorted by class, then symbol, then longest prefix first.
"""
function _default_argument_plan(struct_defs::AbstractDict, record_abi::AbstractDict, symbols,
                                exclude_patterns::Vector{String}; demangle = _demangle,
                                template_headers = String[])
    defined = Set{String}(String(get(s, "mangled", "")) for s in symbols if s isa AbstractDict)
    rows = Dict{String,Any}[]
    for name in sort!(collect(String, keys(struct_defs)))
        startswith(name, "__enum__") && continue
        def = struct_defs[name]
        def isa AbstractDict || continue
        entry = get(record_abi, name, nothing)
        entry isa AbstractDict || continue
        methods = get(entry, "methods", nothing)
        (methods isa AbstractVector && !isempty(methods)) || continue
        (get(def, "toolchain", false) == true || get(def, "conflict", false) == true) && continue
        _is_stdlib_scope(get(def, "scope", "")) && continue
        headers = _record_unit_headers(def, template_headers)
        isempty(headers) && continue
        # Every member's spelling first: a prefix that IS a sibling's whole
        # parameter list is that sibling's call.
        spelled = Tuple{String,Any,Any}[]
        demangled_of = Dict{String,String}()
        for m in methods
            m isa AbstractDict || continue
            sym = String(get(m, "symbol", ""))
            isempty(sym) && continue
            dm = demangle(sym)
            dm === nothing && continue
            sp = _method_spelling(dm)
            sp === nothing && continue
            push!(spelled, (sym, m, sp))
            demangled_of[sym] = String(dm)
        end
        full = Set{Any}((sp.type, sp.name, sp.isconst, sp.ref, sp.parameters) for (_, _, sp) in spelled)
        seen = Set{Any}()
        for (sym, m, sp) in spelled
            # Where nothing says whether the member is public
            # (`_restore_member_access!`), the compiler does: the row of a
            # private one does not compile, and is dropped like any other.
            ask = get(m, "access_unstated", false) == true && !sp.structor
            (get(m, "artificial", false) == true || get(m, "deleted", false) == true ||
             (!ask && get(m, "accessibility", "public") != "public")) && continue
            (startswith(sp.name, "~") || startswith(sp.name, "operator") || occursin('<', sp.type)) && continue
            isempty(sp.parameters) && continue
            ctor = sp.structor
            is_defined = ctor ? any(in(defined), _constructor_variants(sym)) : sym in defined
            if !isempty(exclude_patterns)
                dm = String(demangle(sym))
                names = ctor ? _constructor_variants(sym) : [sym]
                kept = _without_excluded_symbols(Set{String}(names),
                                                 [Dict{String,Any}("mangled" => v, "demangled" => dm) for v in names],
                                                 exclude_patterns)
                length(kept) < length(names) && continue
            end
            for k in (length(sp.parameters)-1):-1:0
                prefix = sp.parameters[1:k]
                key = (sp.type, sp.name, sp.isconst, sp.ref, prefix)
                key in full && continue
                # Per member: a sibling sharing the prefix has its own row,
                # and the unit's IR says which of them the call is.
                (sym, key) in seen && continue
                push!(seen, (sym, key))
                row = Dict{String,Any}(
                    "class" => name, "symbol" => sym, "type" => sp.type, "name" => sp.name, "ctor" => ctor,
                    "const" => sp.isconst, "parameters" => prefix, "full" => sp.parameters,
                    "omitted" => length(sp.parameters) - k,
                    "headers" => headers, "defined" => is_defined,
                    "demangled" => _short_call_demangled(demangled_of[sym], sp, k))
                isempty(sp.ref) || (row["ref"] = sp.ref)
                push!(rows, row)
                # ...and the same call of a static member, with no object: of
                # the two rows exactly one compiles (`plainfn`, `nonstatic`).
                (ctor || sp.isconst || !isempty(sp.ref)) || push!(rows, merge(row, Dict{String,Any}("static" => true)))
            end
        end
    end
    for (i, r) in enumerate(rows)
        r["id"] = i - 1
    end
    return Dict{String,Any}("candidates" => rows)
end

# =============================================================================
# VIRTUAL CALLS THE VTABLE OP DOES NOT CARRY
# -----------------------------------------------------------------------------
# A virtual member function is called through the object's vtable
# (`jlcs.vcall`) only where its signature is scalars and pointers: the op's
# lowering does no hidden return pointer and no record coercion. Any other
# virtual member's thunk called its symbol, `p->Class::f()`, which runs
# `Class::f` whatever the object is: simdjson's
# `get_active_implementation()->name()` (a `std::string` by value) gave the
# base class's answer, with no error (2026-12-12). And a PURE virtual of such
# a signature had nothing to call at all.
#
# The compiler makes that call: for each such member, one function of the
# forced unit in namespace `replibuild_virtual` takes the object and the
# member's whole parameter list and returns `self->f(args…)`, a virtual call.
# It is a plain function, so its thunk is an ordinary one (a class returned by
# value is built in the caller's buffer). The rows ride with the
# default-argument rows (`_default_argument_line`, the same checks: one line,
# compile or drop, the qualified twin that shows the call is the member's, the
# reach rule) and take the member's identity on the second extraction
# (`_apply_default_argument_identity!`, `virtual_dispatch`); the wrapper binds
# the member's name to the function and leaves the member's own row out.
# =============================================================================

"The mangled-name prefix of virtual-call function `id`: `_ZN18replibuild_virtual2v7E`."
_virtual_shim_prefix(id::Integer) = (n = "v" * string(id); "_ZN18replibuild_virtual$(length(n))$(n)E")

"""
    _virtual_dispatch_plan(struct_defs, record_abi, functions, exclude_patterns;
                           static_call, first_id = 0, demangle = _demangle) -> Dict

`candidates`: one row of the forced unit per public virtual member function a
library record declares (`record_abi[name]["methods"]` rows with `virtual`)
that has a function row in `functions` (its symbol's, or a pure virtual's
`vtable_only` row) and whose call through the vtable the thunk generator
does not make (`static_call(row)`: `JLCSIRGenerator.static_virtual_call`).
A row is a default-argument row that leaves nothing out (`omitted = 0`) with
`virtual`: `_default_argument_line` writes it as a function of namespace
`replibuild_virtual` making the call on the object, so it goes through the
vtable. Ids start at `first_id`, after the default-argument rows'.

Left out, and then still called by symbol (the wrap names them): a
destructor, an implicit, deleted, private or protected member, a variadic
one, a member the unit cannot name, a member of a class template's
specialization, a toolchain or standard-library record, one with distinct
definitions or no header, and a symbol `[wrap] exclude_symbols` drops. Sorted
by class, then symbol.
"""
function _virtual_dispatch_plan(struct_defs::AbstractDict, record_abi::AbstractDict, functions::AbstractVector,
                                exclude_patterns::Vector{String}; static_call, first_id::Integer = 0,
                                demangle = _demangle, template_headers = String[])
    by_symbol = Dict{String,Any}()
    for f in functions
        f isa AbstractDict || continue
        get!(by_symbol, String(get(f, "mangled", "")), f)
    end
    rows = Dict{String,Any}[]
    seen = Set{String}()
    for name in sort!(collect(String, keys(struct_defs)))
        startswith(name, "__enum__") && continue
        def = struct_defs[name]
        def isa AbstractDict || continue
        entry = get(record_abi, name, nothing)
        entry isa AbstractDict || continue
        methods = get(entry, "methods", nothing)
        (methods isa AbstractVector && !isempty(methods)) || continue
        (get(def, "toolchain", false) == true || get(def, "conflict", false) == true) && continue
        _is_stdlib_scope(get(def, "scope", "")) && continue
        headers = _record_unit_headers(def, template_headers)
        isempty(headers) && continue
        for m in methods
            m isa AbstractDict || continue
            get(m, "virtual", false) == true || continue
            (get(m, "artificial", false) == true || get(m, "deleted", false) == true ||
             get(m, "accessibility", "public") != "public") && continue
            sym = String(get(m, "symbol", ""))
            (isempty(sym) || sym in seen) && continue
            f = get(by_symbol, sym, nothing)
            f isa AbstractDict || continue
            get(f, "is_vararg", false) == true && continue
            dm = demangle(sym)
            dm === nothing && continue
            sp = _method_spelling(dm)
            (sp === nothing || sp.structor || occursin('<', sp.type)) && continue
            if !isempty(exclude_patterns)
                kept = _without_excluded_symbols(Set{String}([sym]),
                                                 [Dict{String,Any}("mangled" => sym, "demangled" => String(dm))],
                                                 exclude_patterns)
                isempty(kept) && continue
            end
            static_call(f) == true || continue
            push!(seen, sym)
            push!(rows, Dict{String,Any}(
                "class" => name, "symbol" => sym, "type" => sp.type, "name" => sp.name, "ctor" => false,
                "const" => sp.isconst, "parameters" => sp.parameters, "full" => sp.parameters,
                "omitted" => 0, "headers" => headers, "virtual" => true,
                "demangled" => String(dm)))
            isempty(sp.ref) || (rows[end]["ref"] = sp.ref)
        end
    end
    for (i, r) in enumerate(rows)
        r["id"] = Int(first_id) + i - 1
    end
    return Dict{String,Any}("candidates" => rows)
end

# =============================================================================
# ENDING AN OBJECT THROUGH ITS OWN DESTRUCTOR
# -----------------------------------------------------------------------------
# `delete p` and `p->~X()` are virtual calls where `X`'s destructor is
# virtual. A wrapper that calls `X`'s destructor by its symbol runs `X`'s
# whatever the object is: a subclass's destructor is skipped with no error,
# and for an abstract `X` the deleting destructor (`D0`) is a trap clang
# writes, since no object is exactly an `X` (leveldb's `DB`, 2026-12-31).
# DWARF gives a virtual destructor no vtable slot (it has two), so the
# compiler makes the call: a function of the forced unit per class and form.
# =============================================================================

"""
    _virtual_destructor_plan(struct_defs, record_abi, functions, exclude_patterns;
                             first_id = 0, demangle = _demangle) -> Dict

`candidates`: for each class with a virtual destructor in the library's symbol
table (`functions`), one row of the forced unit per way to end an object
that the wrapper binds: `ends = "delete"` where the deleting destructor
(`D0`) is there, `ends = "destroy"` where `D1` or `D2` is. A row rides with
the virtual-call rows (`virtual`, `_default_argument_line`), names the symbol
it stands for (`symbol`: `D0`, or `D1` before `D2`) and takes its identity on
the second extraction. A destructor is virtual when it has a `D0`, which
clang emits for no other, or when its declaration says so. `protected` marks
a destructor C++ lets no caller name: its row goes through a class derived
from the class (`_destructor_line`).

`destructors`: those no row can be made for (`class`, `symbol`, `reason`),
which the wrapper then calls by symbol, or refuses for an abstract class. A
standard-library or toolchain class and one `[wrap] exclude_symbols` drops
are in neither. Sorted by demangled name.
"""
function _virtual_destructor_plan(struct_defs::AbstractDict, record_abi::AbstractDict, functions::AbstractVector,
                                  exclude_patterns::Vector{String}; first_id::Integer = 0,
                                  demangle = _demangle, template_headers = String[])
    groups = Dict{String,Dict{Char,String}}()        # demangled => variant => symbol
    for f in functions
        f isa AbstractDict || continue
        sym = String(get(f, "mangled", ""))
        m = match(r"D([012])(?:B[A-Za-z0-9_]+?)?Ev$", sym)
        m === nothing && continue
        dm = demangle(sym)
        (dm === nothing || !occursin("~", dm)) && continue
        get!(get!(() -> Dict{Char,String}(), groups, String(dm)), only(m.captures[1]), sym)
    end
    rows = Dict{String,Any}[]
    skipped = Dict{String,Any}[]
    for dm in sort!(collect(keys(groups)))
        g = groups[dm]
        bare = _without_abi_tags(dm)
        k = findlast("::~", bare)
        k === nothing && continue
        cls = String(bare[1:prevind(bare, first(k))])
        suffixes = _scope_suffixes(cls)
        i = findfirst(c -> haskey(struct_defs, c), suffixes)
        i === nothing && continue
        name = suffixes[i]
        def = struct_defs[name]
        (def isa AbstractDict && get(def, "toolchain", false) != true) || continue
        (_is_stdlib_scope(get(def, "scope", "")) || startswith(cls, "std::")) && continue
        entry = get(record_abi, name, nothing)
        decls = entry isa AbstractDict ? get(entry, "methods", Any[]) : Any[]
        j = findfirst(m -> m isa AbstractDict && occursin(r"D4(?:B[A-Za-z0-9_]+?)?Ev$", String(get(m, "symbol", ""))), decls)
        decl = j === nothing ? Dict{String,Any}() : decls[j]
        (haskey(g, '0') || get(decl, "virtual", false) == true) || continue
        forms = Tuple{String,String}[]
        haskey(g, '0') && push!(forms, ("delete", g['0']))
        (haskey(g, '1') || haskey(g, '2')) && push!(forms, ("destroy", get(g, '1', get(g, '2', ""))))
        isempty(exclude_patterns) || filter!(forms) do (_, sym)
            !isempty(_without_excluded_symbols(Set{String}([sym]),
                                               [Dict{String,Any}("mangled" => sym, "demangled" => dm)], exclude_patterns))
        end
        sp = _method_spelling(dm)
        headers = _record_unit_headers(def, template_headers)
        access = String(get(decl, "accessibility", "public"))
        why = get(def, "conflict", false) == true ? "the library has several classes of this name" :
              sp === nothing ? "the class cannot be named outside its source file" :
              isempty(headers) ? "no header of the library declares the class" :
              access == "private" ? "its destructor is private" : nothing
        for (form, sym) in forms
            if why !== nothing
                push!(skipped, Dict{String,Any}("class" => name, "symbol" => sym, "reason" => why))
                continue
            end
            push!(rows, Dict{String,Any}(
                "class" => name, "symbol" => sym, "type" => sp.type, "name" => sp.name, "ctor" => false,
                "const" => false, "parameters" => String[], "full" => String[], "omitted" => 0,
                "headers" => headers, "virtual" => true, "ends" => form, "protected" => access == "protected",
                "demangled" => dm))
        end
    end
    for (i, r) in enumerate(rows)
        r["id"] = Int(first_id) + i - 1
    end
    return Dict{String,Any}("candidates" => rows, "destructors" => skipped)
end

"""
    _unbound_destructors(planned, dplan) -> Vector

The `destructors` rows of the default-argument plan after the forced unit:
those `planned` already had, and each destructor row that is not among
`dplan`'s `bound` ones, with the compiler's reason (`dplan`'s `ends_why`)
where the unit gave one. A row left to a linked library is that library's.
"""
function _unbound_destructors(planned::AbstractDict, dplan::AbstractDict)::Vector{Any}
    out = Any[r for r in get(planned, "destructors", Any[])]
    kept = Set{String}(String(r["symbol"]) for k in ("bound", "linked") for r in get(dplan, k, Any[]))
    why = get(dplan, "ends_why", Dict{String,String}())
    for r in get(planned, "candidates", Any[])
        (haskey(r, "ends") && !(String(r["symbol"]) in kept)) || continue
        push!(out, Dict{String,Any}("class" => r["class"], "symbol" => r["symbol"],
                                    "reason" => get(why, String(r["symbol"]), "the build compiled no function that makes the call")))
    end
    return out
end

"""
    _classes_worth_making(struct_defs, record_abi, functions) -> Function

A predicate on a `struct_definitions` key: whether an object of the class is
of any use to a caller, so that `_implicit_constructor_rows` asks the compiler
about it. It is where the class, or a base of it, declares a public member
function, or a function of the library names it in a parameter, unless it has
nothing to construct (no member, no base, no destructor of its own). A library
of templates has thousands of classes that are neither: Eigen's 4,364 with no
constructor in the source come down to about a thousand.
"""
function _classes_worth_making(struct_defs::AbstractDict, record_abi::AbstractDict, functions)
    named = Set{String}()
    for f in functions, p in get(f, "parameters", Any[])
        String(get(p, "name", "")) == "this" && continue
        for w in eachmatch(r"\w+", String(get(p, "c_type", "")))
            push!(named, String(w.match))
        end
    end
    methods(key) = (e = get(record_abi, key, nothing); e isa AbstractDict ? get(e, "methods", Any[]) : Any[])
    is_dtor(m) = occursin(r"D4(?:B[A-Za-z0-9_]+?)?Ev$", String(get(m, "symbol", "")))
    bases(key) = String[replace(String(get(b, "type", "")), r"^(class|struct)\s+" => "")
                        for b in get(struct_defs[key], "base_classes", Any[]) if b isa AbstractDict]
    function offers(key, seen = Set{String}())
        (key in seen || !(get(struct_defs, key, nothing) isa AbstractDict)) && return false
        push!(seen, key)
        return any(m -> m isa AbstractDict && !is_dtor(m) && get(m, "artificial", false) != true &&
                        get(m, "deleted", false) != true && get(m, "accessibility", "public") == "public", methods(key)) ||
               any(b -> offers(b, seen), bases(key))
    end
    return function (key)
        (isempty(get(struct_defs[key], "members", Any[])) && isempty(bases(key)) &&
         !any(m -> m isa AbstractDict && is_dtor(m), methods(key))) && return false
        bare = last(_qualified_name_parts("$key::x()")[1:end-1])
        return replace(bare, r"<.*"s => "") in named || offers(key)
    end
end

"""
    _implicit_constructor_rows(struct_defs, record_abi, exclude_patterns;
                               template_headers, functions = nothing) -> Vector{Dict}

The heap rows of the classes whose source declares no constructor, one each:
`new T()`, which C++ answers with the class's implicit default constructor.
The debug information has nothing for that constructor until some code of the
library makes such an object, so the class is named by its definition's scope
and name, and the row has no constructor symbol (`symbol` is `""`). It is
marked `implicit`: most of these classes are plain data, abstract, or have a
member with no default constructor, and the unit drops those rows without a
word (`generate_inline_definitions`).

No row for a class with a constructor the source declares (it has no implicit
default one), or whose implicit one the debug information has already (that is
the constructor's own row); with `functions`, the library's, none for a class
no caller could use an object of (`_classes_worth_making`).
"""
function _implicit_constructor_rows(struct_defs::AbstractDict, record_abi::AbstractDict,
                                    exclude_patterns::Vector{String}; template_headers = String[], functions = nothing)
    rows = Dict{String,Any}[]
    worth = functions === nothing ? _ -> true : _classes_worth_making(struct_defs, record_abi, functions)
    for name in sort!(collect(String, keys(struct_defs)))
        startswith(name, "__enum__") && continue
        def = struct_defs[name]
        def isa AbstractDict || continue
        (get(def, "toolchain", false) == true || get(def, "conflict", false) == true) && continue
        scope = get(def, "scope", nothing)
        (scope isa AbstractString && !_is_stdlib_scope(scope)) || continue
        entry = get(record_abi, name, nothing)
        ctors = entry isa AbstractDict ? get(entry, "constructors", nothing) : nothing
        any(c -> c isa AbstractDict && (get(c, "artificial", false) != true || endswith(String(get(c, "symbol", "")), "Ev")),
            something(ctors, Any[])) && continue
        type = isempty(scope) ? name : "$scope::$name"
        (_class_spellable(type) && !occursin(r"lambda|unnamed|\{", type)) || continue
        headers = _record_unit_headers(def, template_headers)
        (isempty(headers) || !worth(name)) && continue
        if !isempty(exclude_patterns)
            last_part = replace(last(_qualified_name_parts("$type::x()")[1:end-1]), r"<.*" => "")
            isempty(_without_excluded_symbols(Set{String}([""]),
                [Dict{String,Any}("mangled" => "", "demangled" => "$type::$last_part()")], exclude_patterns)) && continue
        end
        push!(rows, Dict{String,Any}("class" => name, "symbol" => "", "type" => type, "parameters" => String[],
                                     "full" => String[], "omitted" => 0, "headers" => headers, "implicit" => true))
    end
    return rows
end

"""
    _heap_constructor_plan(struct_defs, record_abi, symbols, exclude_patterns;
                           demangle = _demangle) -> Dict

`candidates`: for every public constructor a library record declares
(`record_abi[name]["constructors"]`, an implicit one only with no
parameters) and every prefix of its parameters, one row of the forced unit
that makes the object on the heap (`_heap_line`: `new T(args…)`, so the
class's own `operator new` runs): `id`, `class`, `symbol` (the constructor's
`C4` key), `type`, `parameters` (the prefix), `full`, `omitted`, `headers`.
Whether the header has defaults for a shorter call, and whether that call
is this constructor's and not another's, is the unit's compile and its IR to
answer, as for `_default_argument_plan`; so is whether the class is plain
data (`replibuild_force::heap_object`), which a Julia value is, never a heap
object. Left out: what `_default_argument_plan` leaves out of a record, a
deleted, private or protected constructor, a constructor template's instance
`[types] instantiate` does not name (`instantiated`), one
`[wrap] exclude_symbols` drops, and a prefix another constructor declares in
full. Sorted by class, then symbol, longest prefix first. Then one row per
class whose source declares no constructor (`_implicit_constructor_rows`).
"""
function _heap_constructor_plan(struct_defs::AbstractDict, record_abi::AbstractDict, symbols,
                                exclude_patterns::Vector{String}; demangle = _demangle,
                                template_headers = String[], instantiated = Set{String}(), functions = nothing)
    rows = Dict{String,Any}[]
    # A constructor template's instance is a row only where the recipe names
    # it (`instantiated`: the `[types] instantiate` symbols). The debug info
    # declares it among the class's `methods`.
    named(sym) = any(in(instantiated), _constructor_variants(sym))
    for name in sort!(collect(String, keys(struct_defs)))
        startswith(name, "__enum__") && continue
        def = struct_defs[name]
        def isa AbstractDict || continue
        entry = get(record_abi, name, nothing)
        entry isa AbstractDict || continue
        ctors = get(entry, "constructors", nothing)
        ctors isa AbstractVector || (ctors = Any[])
        isempty(instantiated) || (ctors = vcat(ctors, Any[m for m in get(entry, "methods", Any[])
            if m isa AbstractDict && occursin(r"C4I", String(get(m, "symbol", ""))) && named(String(m["symbol"]))]))
        isempty(ctors) && continue
        (get(def, "toolchain", false) == true || get(def, "conflict", false) == true) && continue
        _is_stdlib_scope(get(def, "scope", "")) && continue
        headers = _record_unit_headers(def, template_headers)
        isempty(headers) && continue
        spelled = Tuple{String,Any,Tuple{String,Vector{String}}}[]
        for c in ctors
            c isa AbstractDict || continue
            sym = String(get(c, "symbol", ""))
            (isempty(sym) || (occursin(r"C4I", sym) && !named(sym))) && continue
            dm = demangle(sym)
            dm === nothing && continue
            sp = _constructor_spelling(_without_abi_tags(dm))
            sp === nothing && continue
            push!(spelled, (sym, c, (String(sp[1]), String[String(p) for p in sp[2]])))
        end
        full = Set{Vector{String}}(sp[2] for (_, _, sp) in spelled)
        seen = Set{Tuple{String,Vector{String}}}()
        for (sym, c, (type, params)) in spelled
            (get(c, "deleted", false) == true || get(c, "accessibility", "public") != "public") && continue
            get(c, "artificial", false) == true && !isempty(params) && continue
            if !isempty(exclude_patterns)
                dm = String(demangle(sym))
                variants = _constructor_variants(sym)
                kept = _without_excluded_symbols(Set{String}(variants),
                                                 [Dict{String,Any}("mangled" => v, "demangled" => dm) for v in variants],
                                                 exclude_patterns)
                length(kept) < length(variants) && continue
            end
            for k in length(params):-1:0
                prefix = params[1:k]
                (k < length(params) && prefix in full) && continue   # that call is a sibling's own
                # Per constructor: two sharing a shorter prefix each have a
                # row, and the unit's IR keeps the one the call is.
                (sym, prefix) in seen && continue
                push!(seen, (sym, prefix))
                push!(rows, Dict{String,Any}("class" => name, "symbol" => sym, "type" => type,
                                             "parameters" => prefix, "full" => params,
                                             "omitted" => length(params) - k, "headers" => headers))
            end
        end
    end
    append!(rows, _implicit_constructor_rows(struct_defs, record_abi, exclude_patterns; template_headers, functions))
    for (i, r) in enumerate(rows)
        r["id"] = i - 1
    end
    return Dict{String,Any}("candidates" => rows)
end

"""
    _declared_parameters(target, full) -> Vector

The parameters a member's entry (`target`) names as its declaration does:
without `this`, and without the VTT a base-object variant of a class with a
virtual base takes after it (`Leaf(int width, int height)` is `C2(this, vtt,
width, height)`). The VTT is the entry the parser marks `artificial` on that
variant's own list, and only where the list is one longer than the call's
`full` parameter count, so a list that is the declaration's keeps its first
name. Both the default-argument and the heap identities read their names
from here: the default-argument one took the VTT's name for the first
argument and gave every later one its left neighbour's.
"""
function _declared_parameters(target::AbstractDict, full::Integer)::Vector{Any}
    tp = Any[p for p in get(target, "parameters", Any[]) if get(p, "name", "") != "this"]
    if length(tp) == full + 1 && get(tp[1], "artificial", false) == true
        tp = tp[2:end]
    end
    return tp
end

"""
    _apply_default_argument_identity!(functions, bound) -> functions

Finish what the demangled-name rewrite began for each default-argument
function (`bound`: its symbol → its plan row): the first parameter, the
object the call is made on, is named `this` and `has_object_pointer` is
`true`, so both receiver gates see a method with the receiver DWARF supplied;
the other parameters take the names the member's own definition gives them,
where it has one; and the entry says what it is (`default_arguments`: the
member's symbol and how many arguments it leaves out). A static member's
row does not compile in the unit (`nonstatic`), on any toolchain; a function
whose member's definition says it is static is removed here as well. The
DWARF fact alone was not enough: clang 22 does not record it for every
static member, and the short call of one reached the wrapper (CI, 2026-11-15).
A virtual-call row (`virtual`, `_virtual_dispatch_plan`) is the member's
whole call made through the vtable: its function is marked
`virtual_dispatch` (`of`: the member) instead of `default_arguments`.
"""
function _apply_default_argument_identity!(functions::AbstractVector, bound::AbstractDict)
    isempty(bound) && return functions
    by_symbol = Dict{String,Any}(String(get(f, "mangled", "")) => f for f in functions)
    drop = Set{String}()
    for f in functions
        row = get(bound, String(get(f, "mangled", "")), nothing)
        row === nothing && continue
        target_sym = String(row["symbol"])
        names = get(row, "ctor", false) == true ? reverse(_constructor_variants(target_sym)) : [target_sym]
        k = findfirst(n -> haskey(by_symbol, n), names)
        target = k === nothing ? nothing : by_symbol[names[k]]
        params = get(f, "parameters", Any[])
        if get(row, "static", false) == true
            # A static member's call: the prefix alone, no object. Its own
            # DWARF must have supplied exactly that, and a member described
            # as taking an object is no static one.
            # A function of no parameters is `inferred` however it was read;
            # its return type says whether the debug info described it.
            described = get(f, "parameters_source", "") == "dwarf" ||
                        (isempty(params) && get(f, "return_type_source", "") == "dwarf")
            if length(params) != length(row["parameters"]) || !described ||
               (target !== nothing && get(target, "has_object_pointer", nothing) === true)
                push!(drop, String(f["mangled"]))
                continue
            end
            params = Any[Dict{String,Any}(p) for p in params]
            if target !== nothing
                tp = [p for p in get(target, "parameters", Any[]) if get(p, "name", "") != "this"]
                for i in eachindex(params)
                    i <= length(tp) || break
                    n = String(get(tp[i], "name", ""))
                    isempty(n) || (params[i]["name"] = n)
                end
            end
            f["parameters"] = params
            f["has_object_pointer"] = false
            f["default_arguments"] = Dict{String,Any}("of" => target_sym, "omitted" => Int(row["omitted"]),
                                                      "static" => true)
            continue
        end
        # The function's own DWARF must have supplied the object and the
        # prefix; an inferred list would make `this` out of a real argument.
        if length(params) != length(row["parameters"]) + 1 || get(f, "parameters_source", "") != "dwarf" ||
           (target !== nothing && get(target, "has_object_pointer", nothing) === false)
            push!(drop, String(f["mangled"]))
            continue
        end
        params = Any[Dict{String,Any}(p) for p in params]
        params[1]["name"] = "this"
        if target !== nothing
            tp = _declared_parameters(target, length(params) - 1 + Int(row["omitted"]))
            for i in 2:length(params)
                (i - 1) <= length(tp) || break
                n = String(get(tp[i-1], "name", ""))
                isempty(n) || (params[i]["name"] = n)
            end
        end
        f["parameters"] = params
        f["has_object_pointer"] = true
        if get(row, "virtual", false) == true
            # The member's whole call, made through the object's vtable
            # (`_virtual_dispatch_plan`): the wrapper binds the member's name
            # to this function and leaves the member's own row out.
            f["virtual_dispatch"] = Dict{String,Any}("of" => target_sym)
            # ...and a destructor's says which way it ends the object.
            haskey(row, "ends") && (f["virtual_dispatch"]["ends"] = String(row["ends"]))
        else
            f["default_arguments"] = Dict{String,Any}("of" => target_sym, "omitted" => Int(row["omitted"]))
            # A whole call of a constructor the forced unit had nothing to
            # emit for (`_inlined_constructor_rows`): the by-value temporary
            # rule reads the mark (`FunctionGen.value_temporary`).
            get(row, "inlined", false) == true && (f["default_arguments"]["inlined"] = true)
        end
    end
    isempty(drop) || filter!(f -> !(String(get(f, "mangled", "")) in drop), functions)
    return functions
end

"""
    _heap_function_name(class) -> String

The name a function that makes an object of `class` with `new` is known by:
`_rb_new_<class>`, the class's spelling with everything that is not an
identifier character made `_`. RepliBuild's own (`_rb_`), so no library name
takes it.
"""
_heap_function_name(class::AbstractString) = "_rb_new_" * replace(String(class), r"[^A-Za-z0-9_]" => "_")

"""
    _apply_heap_identity!(functions, bound) -> functions

Each function that makes an object with `new` (`bound`: its symbol → its
plan row) is a free function of the parameters it was compiled with, no
receiver, and says so: `heap_constructor` (`of`: the constructor, `omitted`,
`class`). Its parameters keep the constructor's names where the constructor
has an entry. One whose own DWARF did not give exactly that list is dropped.
"""
function _apply_heap_identity!(functions::AbstractVector, bound::AbstractDict)
    isempty(bound) && return functions
    by_symbol = Dict{String,Any}(String(get(f, "mangled", "")) => f for f in functions)
    drop = Set{String}()
    for f in functions
        row = get(bound, String(get(f, "mangled", "")), nothing)
        row === nothing && continue
        target_sym = String(row["symbol"])
        k = findfirst(n -> haskey(by_symbol, n), reverse(_constructor_variants(target_sym)))
        target = k === nothing ? nothing : by_symbol[reverse(_constructor_variants(target_sym))[k]]
        params = get(f, "parameters", Any[])
        described = get(f, "parameters_source", "") == "dwarf" ||
                    (isempty(params) && get(f, "return_type_source", "") == "dwarf")
        if length(params) != length(row["parameters"]) || !described
            push!(drop, String(f["mangled"]))
            continue
        end
        params = Any[Dict{String,Any}(p) for p in params]
        if target !== nothing
            tp = _declared_parameters(target, length(params) + Int(row["omitted"]))
            for i in eachindex(params)
                i <= length(tp) || break
                n = String(get(tp[i], "name", ""))
                isempty(n) || (params[i]["name"] = n)
            end
        end
        f["parameters"] = params
        f["has_object_pointer"] = false
        f["heap_constructor"] = Dict{String,Any}("of" => target_sym, "omitted" => Int(row["omitted"]),
                                                 "class" => String(row["class"]))
    end
    isempty(drop) || filter!(f -> !(String(get(f, "mangled", "")) in drop), functions)
    return functions
end
