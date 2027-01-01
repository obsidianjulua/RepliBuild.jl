# Wrapper/Utils/Surface.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# What a wrap leaves out or treats apart before either generator runs:
# `[wrap] exclude_symbols`, `surface_types_only`, globals the loader cannot
# bind, thread-local globals.

"""
    _apply_symbol_filter!(metadata, patterns) -> NamedTuple

Drop every function and global whose name matches an `exclude_symbols` glob,
MUTATING `metadata` in place so that both module generators see the same
reduced surface and no thunk site is emitted for a symbol the wrapper will not
contain.

A function matches on any of its three spellings (`name`, `demangled`,
`mangled`), because which one a user can actually see depends on the symbol:
a C function is all three at once, while a C++ method is legible only demangled
and addressable only mangled.

**The demangled spelling is the function's own signature, without a return
type** (`Compiler._own_signature`, 2026-12-19). A function template's symbol
carries its return type and the demangler prints it first, so matched raw a
pattern for a namespace also took every function returning a type of that
namespace, and the namespace's own templates needed a second pattern. A
pattern that matches nothing now and would have matched a raw spelling is
returned in `return_type_only`, so the caller's error can say why.

A pattern also matches what the build left out for it: a constructor or
member function defined in a class body is compiled only by the build's
forced unit, which skips one a pattern names, so it is in neither the library
nor `functions` (tomlplusplus's `path::begin*`). Those rows of
`inline_constructors` and `inline_methods` carry the spellings the build
matched (`excluded`, `Compiler._excluded_spellings`), and each is matched here
against every pattern, for the count alone.

Returns `(functions_dropped, globals_dropped, unmatched, return_type_only)`.
`unmatched` is the
caller's problem to report — a pattern matching nothing is the stale-filter
failure and is treated as an error there, not silently tolerated here.
"""
function _apply_symbol_filter!(metadata::Dict{String,Any}, patterns::Vector{String})
    isempty(patterns) && return (functions_dropped=0, globals_dropped=0, unmatched=String[],
                                 return_type_only=String[])

    (_matches, hit) = _glob_matcher(patterns)
    # A spelling a demangler printed loses its return type; a name or a symbol
    # has no parameter list and comes back as it is.
    own(x) = x isa AbstractString ? _own_signature(x) : x

    functions = get(metadata, "functions", nothing)
    fdropped = 0
    if functions isa Vector
        kept = similar(functions, 0)
        for f in functions
            drop = f isa Dict && (_matches(get(f, "name", nothing)) ||
                                  _matches(own(get(f, "demangled", nothing))) ||
                                  _matches(get(f, "mangled", nothing)))
            drop ? (fdropped += 1) : push!(kept, f)
        end
        metadata["functions"] = kept
        metadata["function_count"] = length(kept)
    end

    globals = get(metadata, "globals", nothing)
    gdropped = 0
    if globals isa Dict
        for k in collect(keys(globals))
            # The key is the symbol; a C++ global also answers to its
            # qualified name (`cfg::depth`).
            g = globals[k]
            q = g isa AbstractDict && !isempty(String(something(get(g, "scope", ""), ""))) &&
                get(g, "name", nothing) isa AbstractString ? string(g["scope"], "::", g["name"]) : nothing
            if _matches(k) || _matches(q)
                delete!(globals, k)
                gdropped += 1
            end
        end
    end

    # What the build's forced unit left out for a pattern: every spelling, so
    # no pattern's hit hides behind another's.
    for key in ("inline_constructors", "inline_methods")
        plan = get(metadata, key, nothing)
        plan isa AbstractDict || continue
        for s in get(plan, "skipped", Any[])
            s isa AbstractDict || continue
            # `own`: metadata built before 2026-12-19 lists the raw spelling.
            foreach(x -> _matches(own(x)), get(s, "excluded", Any[]))
        end
    end

    unmatched = [p for p in patterns if hit[p] == 0]
    # Of those, the ones a raw demangled spelling would have matched: a
    # pattern written for a return type, which matched up to 4.6.x.
    return_type_only = String[]
    if functions isa Vector
        for p in unmatched
            (raw, _) = _glob_matcher([p])
            any(f -> f isa Dict && raw(get(f, "demangled", nothing)), functions) && push!(return_type_only, p)
        end
    end
    return (functions_dropped=fdropped, globals_dropped=gdropped, unmatched=unmatched,
            return_type_only=return_type_only)
end

"""
    _return_type_pattern_note(patterns) -> String

The paragraph of the "matched nothing" error for the patterns that matched
only a function template's return type up to 4.6.x (`_apply_symbol_filter!`'s
`return_type_only`): what changed, and that the pattern goes. Empty when there
is none, so the error reads as it always did.
"""
function _return_type_pattern_note(patterns::Vector{String})
    isempty(patterns) && return ""
    return string("\n", length(patterns), " of them matched only the return type that a function template's\n",
                  "name is printed with:\n  ", join(patterns, "\n  "), "\n",
                  "A pattern is matched against a function's own name and parameters\n",
                  "(`ns::f<int>(double)`), never the return type in front of it, so `ns::*` is\n",
                  "everything in the namespace, its function templates included. Such a\n",
                  "pattern is no longer needed: remove it.\n")
end

"""
    _surface_type_keys(metadata) -> Set{String}

Every `struct_definitions` key REACHABLE from the wrap surface: each function's
return type, parameter types and receiver `class`, plus the type of every
global, then their members and base classes transitively. A base, virtual or
not, is found as the generator finds it (`_base_struct_key`): the derived
struct's inherited fields, its by-value class and its upcasts all read the
base's entry, and no signature need name it (2026-12-31).

Resolution is deliberately over-inclusive. A spelling is matched whole (`Ptr{X}`
is itself a key for some template spellings), in each of its undressed forms
(`_surface_core_spellings`: `const T&` and `T*` from a C++ signature,
`Ref{T}`/`Ptr{T}`/`NTuple{N, T}` from its Julia type, and `ns::T` as a method's
`class`, peeled down to the bare key `T`), AND every identifier token inside it
is tried, all of them bare and under the `__enum__` prefix the enum records use.
Over-inclusion costs a few unused structs in the module; under-inclusion drops
API silently, and only one of those is recoverable by the person reading the
generated source.

The undressing is what reaches a template-spelled record. A key keeps its
template arguments (`normal_distribution<double, policies::policy<…> >`), so no
identifier token equals it, and the one spelling that would, the signature's
`const normal_distribution<…>&` / `Ref{normal_distribution<…>}`, is never the
key whole. boostmath's five distributions, every `pdf`/`cdf` of which takes one
by `const&`, were dropped and emitted as empty structs (2026-10-25).

A type with no key of its own has no members to follow, so the types inside its
spelling are resolved in its place (`_surface_inner_spellings`): the arguments
of a `std::vector<ns::Point<long>>` or a smart pointer, the return and
parameter types of a function pointer or a `std::function`. The identifier
tokens reach only a type spelled like its key, never `ns::Point`'s `Point`.

Seeding from `class` is not decorative: a C++ method records its receiver there
rather than as a parameter, so without it `std::vector<int>` is unreachable from
its own methods. Measured on the Hub — box2d3 41.8% -> 80.4% reachable, glfw
49.3% -> 90.4% — purely from adding that one seed.
"""
function _surface_type_keys(metadata::Dict{String,Any};
                            runtime_defined::Union{Set{String},Nothing}=nothing, named = ())::Set{String}
    return _surface_type_keys_impl(metadata, runtime_defined, named)
end


"""
    _struct_type_names(structs) -> Set{String}

The keys of `struct_definitions` that are records (not `__enum__` entries)
with a member list.
"""
_struct_type_names(structs)::Set{String} =
    Set{String}(String(k) for (k, info) in structs if !startswith(k, "__enum__") && haskey(info, "members"))

"""
    _RecordNames(types)

The record keys a wrap knows, and for each Julia name the C++ sanitizer gives
one, the smallest key of that name (never the Dict order). `_struct_key(names,
t)` is the key a type spelling names, or `nothing`.
"""
struct _RecordNames
    types::Set{String}
    sanitized::Dict{String,String}
end
function _RecordNames(types::AbstractSet)
    sanitized = Dict{String,String}()
    for k in sort!(collect(types))
        get!(sanitized, _sanitize_cpp_type_name(k), k)
    end
    return _RecordNames(types, sanitized)
end
_struct_key(names::_RecordNames, t::AbstractString) =
    t in names.types ? String(t) : get(names.sanitized, _sanitize_cpp_type_name(String(t)), nothing)

"""
    _base_struct_key(names, base, key, structs) -> (key, other)

The record key a base entry of class `key` names, or `nothing`. DWARF names a
base by its bare name, which a type of this library can share with a base
declared elsewhere (`mini::exception : std::exception`: the toolchain's
`exception` has no entry, the library's has the key `exception`). A key that is
the class itself, or whose scope is not the one the build read for the base
(`scope`, metadata since 2026-12-11), is another C++ type: never taken for the
base, and `other` is then the base as C++ spells it.

The one answer for the C++ generator (conversions, inherited fields, struct
order, `has_subclass`) and for the `surface_types_only` walk: a base the walk
did not follow was a base the generator could not find.
"""
function _base_struct_key(names::_RecordNames, base, key, structs)
    spelled = replace(String(get(base, "type", "")), r"^(class|struct)\s+" => "")
    b = _struct_key(names, spelled)
    b === nothing && return (key = nothing, other = nothing)
    bs = get(base, "scope", nothing)
    other = b == key
    if !other
        def = get(structs, b, nothing)
        if bs isa AbstractString && def isa AbstractDict
            kscopes = get(def, "scopes", nothing)
            ks = get(def, "scope", nothing)
            other = kscopes isa AbstractVector && !isempty(kscopes) ? !(bs in kscopes) :
                    ks isa AbstractString && ks != bs
        end
    end
    other || return (key = b, other = nothing)
    return (key = nothing, other = bs isa AbstractString && !isempty(bs) ? "$(bs)::$(spelled)" :
                                   "$(spelled), another type of that name")
end

"""
    _surface_core_spellings(spelling) -> Vector{String}

The spelling and every form of it with one dress removed, repeated to a fixed
point: a Julia `Ptr{…}`/`Ref{…}`/`NTuple{N, …}` unwrapped, a C `const`/
`volatile`/`struct`/`class`/`union`/`enum` prefix cut, a trailing `*`, `&`,
`&&`, `const`, `volatile` or `[N]` cut, and a leading scope cut at depth 0 of
the template arguments (`_cpp_innermost_scope`, which keeps the `<…>`). The
input comes first. `const ns::T<ns::A>&` gives `ns::T<ns::A>&`, `ns::T<ns::A>`
and `T<ns::A>`, among others; the template argument's `ns::` is untouched,
because the key carries it.
"""
function _surface_core_spellings(spelling::AbstractString)::Vector{String}
    out = String[]
    seen = Set{String}()
    work = [String(strip(spelling))]
    while !isempty(work)
        t = pop!(work)
        (isempty(t) || t in seen) && continue
        push!(seen, t)
        push!(out, t)
        m = match(r"^(?:Ptr|Ref)\{(.*)\}$"s, t)
        m === nothing || push!(work, String(strip(m.captures[1])))
        m = match(r"^NTuple\{\s*\d+\s*,(.*)\}$"s, t)
        m === nothing || push!(work, String(strip(m.captures[1])))
        u = replace(t, r"^(?:const|volatile|struct|class|union|enum)\s+" => "")
        u = replace(u, r"(?:\s*(?:\*|&|\bconst|\bvolatile|\[\d*\]))+$" => "")
        u = String(strip(u))
        u == t || push!(work, u)
        inner = _cpp_innermost_scope(t)
        inner == t || push!(work, inner)
    end
    return out
end

"""
    _surface_inner_spellings(t) -> Vector{String}

The types one level inside the spelling `t`: a template's arguments, the return
and parameter types of `function_ptr(R; A, B)` and of a signature `R (A, B)`.
Empty for any other spelling.
"""
function _surface_inner_spellings(t::AbstractString)::Vector{String}
    list(s) = filter!(!isempty, JLCSIRGenerator.FunctionGen._template_arguments(String(s)))
    m = match(r"^function_ptr\(([^;]*);?(.*)\)$"s, t)
    m === nothing || return append!(list(m.captures[1]), list(m.captures[2]))
    m = match(r"^[\w:]+\s*<(.*)>$"s, t)
    m === nothing || return list(m.captures[1])
    # The parameter list is the last group; a `(` inside `<…>` is an argument's.
    endswith(t, ')') || return String[]
    depth = 0
    for i in Iterators.reverse(eachindex(t))
        depth += t[i] == ')' ? 1 : t[i] == '(' ? -1 : 0
        depth == 0 && return append!(list(t[1:prevind(t, i)]), list(t[nextind(t, i):prevind(t, lastindex(t))]))
    end
    return String[]
end

function _surface_type_keys_impl(metadata::Dict{String,Any},
                                 runtime_defined::Union{Set{String},Nothing}, named = ())::Set{String}
    structs = get(metadata, "struct_definitions", nothing)
    structs isa Dict || return Set{String}()
    keyset = Set{String}(string(k) for k in keys(structs))

    resolved = Dict{String,Vector{String}}()
    resolve(spelling) = spelling === nothing ? String[] :
        get!(() -> resolve_new(string(spelling)), resolved, string(spelling))
    function resolve_new(s::String)
        out = String[]
        isempty(s) && return out
        cores = _surface_core_spellings(s)
        for c in cores
            c in keyset && push!(out, c)
            ("__enum__" * c) in keyset && push!(out, "__enum__" * c)
        end
        # No key names it: the types inside are the only route to a record it
        # holds or passes.
        isempty(out) && for c in cores
            inner = _surface_inner_spellings(c)
            foreach(t -> append!(out, resolve(t)), inner)
            isempty(inner) || break
        end
        for m in eachmatch(r"[A-Za-z_][A-Za-z0-9_:]*", s)
            t = m.match
            t in keyset && push!(out, t)
            ("__enum__" * t) in keyset && push!(out, "__enum__" * t)
        end
        return out
    end

    seed = Set{String}(named)
    functions = get(metadata, "functions", nothing)
    if functions isa Vector
        for f in functions
            f isa Dict || continue
            rt = get(f, "return_type", nothing)
            if rt isa Dict
                for k in ("julia_type", "c_type"), r in resolve(get(rt, k, nothing))
                    push!(seed, r)
                end
            end
            params = get(f, "parameters", nothing)
            if params isa Vector
                for p in params
                    p isa Dict || continue
                    for k in ("julia_type", "c_type"), r in resolve(get(p, k, nothing))
                        push!(seed, r)
                    end
                end
            end
            for r in resolve(get(f, "class", nothing))
                push!(seed, r)
            end
        end
    end

    # Globals are a real part of the surface — box2d binds all 16 of its
    # `b2_defaultFilter`-style globals, and dropping `b2Filter` would break
    # them — but only when the loader can actually resolve the symbol.
    #
    # onednn records 332 globals and ZERO of them are in the .so's dynamic
    # symbol table: they are nGEN/gemmstone internals hidden by
    # -fvisibility=hidden. Seeding from those pulled 58 extra types into the
    # module, including the `Pipe` enum whose `const Integer = Pipe(3)` alias
    # is the `Base.Integer` shadowing failure. So this gate is not a tidiness
    # measure; it is what makes the filter fix that bug.
    #
    # `runtime_defined === nothing` means we could not look (no library on
    # disk, nm unavailable, PE without an export directory). Fail SAFE there by
    # seeding from every global — over-inclusion costs unused types, while
    # guessing "not bindable" would drop a type the wrapper still emits.
    globals = get(metadata, "globals", nothing)
    if globals isa Dict
        for (gname, g) in globals
            g isa Dict || continue
            if runtime_defined !== nothing && !(_global_runtime_symbol(gname, g) in runtime_defined)
                continue
            end
            for k in ("julia_type", "c_type", "type"), r in resolve(get(g, k, nothing))
                push!(seed, r)
            end
        end
    end

    reach = copy(seed)
    work = collect(seed)
    function found(r)
        r in reach && return
        push!(reach, r)
        push!(work, r)
    end
    names = _RecordNames(_struct_type_names(structs))
    while !isempty(work)
        k = pop!(work)
        info = get(structs, k, nothing)
        info isa Dict || continue
        for base in something(get(info, "base_classes", nothing), ())
            base isa AbstractDict || continue
            b = _base_struct_key(names, base, k, structs).key
            b === nothing || found(b)
        end
        members = get(info, "members", nothing)
        members isa Vector || continue
        for mem in members
            mem isa Dict || continue
            for mk in ("julia_type", "c_type")
                foreach(found, resolve(get(mem, mk, nothing)))
            end
        end
    end
    return reach
end

"""
    _drop_unresolvable_globals!(metadata, runtime_defined) -> Int

Remove every global the loader cannot resolve, MUTATING `metadata` so neither
generator emits an accessor for it. Returns how many were dropped.

Unconditional, and not behind `surface_types_only`, because this is not a policy
choice about how much surface to expose: an accessor for a symbol absent from
the library's dynamic symbol table is a guaranteed failure at the call site.
onednn emitted 656 such functions — two thirds of its wrapper — failing two
different ways depending on whether the type survived alongside the name:

    PHILOX_M4x32_0()  ->  could not load symbol "PHILOX_M4x32_0"
    CatalogLMR()      ->  UndefVarError: array_gemmstone_kcatalog_Entry_2UL

Measured across the Hub, the packages this touches are the ones where it is
obviously right — llamacpp's 4099 ggml-vulkan shader byte arrays and onednn's
332 nGEN internals, none of which are in their `.so` at all — while box2d
(16/16), curl (95/95) and pcre2 (31/31) lose nothing.

Filtering happens in the METADATA rather than at the two emission sites
(GeneratorC.jl:1930, GeneratorCpp.jl:1790) on purpose: one guard both
generators sit behind cannot develop the disagreement that a duplicated gate
can, which is the phantom-`this` failure shape.

`runtime_defined === nothing` means the symbol table could not be read (PE
without an export directory, no library on disk, nm unavailable). That FAILS
SAFE by dropping nothing — a global wrongly kept is one broken accessor, a
global wrongly dropped is missing API.
"""
function _drop_unresolvable_globals!(metadata::Dict{String,Any},
                                     runtime_defined::Union{Set{String},Nothing})::Int
    runtime_defined === nothing && return 0
    globals = get(metadata, "globals", nothing)
    globals isa Dict || return 0
    dropped = 0
    for k in collect(keys(globals))
        if !(_global_runtime_symbol(k, globals[k]) in runtime_defined)
            delete!(globals, k)
            dropped += 1
        end
    end
    return dropped
end

"""
    _global_symbol(key, entry) -> String

The symbol the loader binds for a `globals` entry: its `symbol`
(`cfg::depth` is `_ZN3cfg5depthE`), else the key, which is the symbol in
metadata older than the field and the DWARF name of a C global.
"""
_global_symbol(key, entry) =
    (s = entry isa AbstractDict ? get(entry, "symbol", nothing) : nothing; s isa AbstractString ? String(s) : string(key))

"""
    _global_runtime_symbol(key, entry) -> String

The symbol a wrapper's accessors for a `globals` entry bind: a thread-local
global's accessor function (`tls_accessor`), else the variable's own symbol
(`_global_symbol`).
"""
_global_runtime_symbol(key, entry) =
    (a = entry isa AbstractDict ? get(entry, "tls_accessor", nothing) : nothing;
     a isa AbstractString ? String(a) : _global_symbol(key, entry))

"""
    _is_thread_local_global(entry) -> Bool

The build marked the global thread-local (`Compiler._thread_local_definitions`).
Metadata without the mark predates the question, and its globals keep the
`cglobal` accessors they always had.
"""
_is_thread_local_global(entry) = entry isa AbstractDict && get(entry, "thread_local", false) == true

"""
    _thread_local_global_chunk(value_name, ptr_name, label, julia_type, entry) -> String

The accessors of a thread-local global, for both generators. A thread-local
variable has one instance per thread, and `cglobal` resolves once, in the
thread that calls first, so every other thread read and wrote that thread's
instance. These call the function the build compiled into the library
(`tls_accessor`), which returns the calling thread's instance, on every use.
`value_name === nothing` emits the pointer accessor alone (a type the module
cannot hold by value), typed `Ptr{Cvoid}`.

A global with no accessor (`tls_refused` says why: a static data member, a
build that compiled none) gets both names as refusals that say so, never a
`cglobal` that answers for another thread.
"""
function _thread_local_global_chunk(value_name::Union{Nothing,AbstractString}, ptr_name::AbstractString,
                                    label::AbstractString, julia_type::AbstractString,
                                    entry::AbstractDict)::String
    acc = get(entry, "tls_accessor", nothing)
    if !(acc isa AbstractString)
        reason = String(something(get(entry, "tls_refused", nothing), "no accessor was compiled for it"))
        msg = "RepliBuild: `$label` is a thread-local global, one instance per thread, and the wrapper " *
              "has no way to reach the calling thread's: $reason."
        out = ""
        for n in (value_name === nothing ? (ptr_name,) : (value_name, ptr_name))
            out *= """
            \"""
                $(n)()

            Not callable: `$label` is thread-local and has no accessor ($reason).
            \"""
            function $(n)()
                Base.error($(repr(msg)))
            end

            """
        end
        return out
    end
    acc_expr = Base.isidentifier(acc) ? ":$acc" : "Symbol($(repr(acc)))"
    ptr_t = value_name === nothing ? "Ptr{Cvoid}" : "Ptr{$julia_type}"
    out = ""
    if value_name !== nothing
        out *= """
        \"""
            $(value_name)()

        Value of thread-local global `$label` in the calling thread: each thread
        has its own instance.
        \"""
        function $(value_name)()::$julia_type
            return unsafe_load(ccall(($acc_expr, LIBRARY_PATH), $ptr_t, ()))
        end

        """
    end
    out *= """
    \"""
        $(ptr_name)()

    Pointer to the calling thread's instance of thread-local global `$label`.
    Valid only on the thread that called: every other thread has an instance
    of its own, and a task can move to another thread wherever it yields, so
    use the pointer before the task yields.
    \"""
    function $(ptr_name)()::$ptr_t
        return ccall(($acc_expr, LIBRARY_PATH), $ptr_t, ())
    end

    """
    return out
end

"""
    _drop_coroutine_frames!(metadata) -> Vector{String}

Remove from `struct_definitions` every C++20 coroutine frame and every record
declared inside one, and return their keys, sorted. The build leaves them out
since 2026-12-12 (`Compiler._compiler_made_record`, from the DWARF: the name
LLVM writes and every member artificial); metadata built before has them, and
each was an exported Julia struct nothing can construct or pass. Here only the
name is left to read, and only the compiler's own spelling is taken: a key
ending in `.coro_frame_ty` (a `.` is in no C or C++ identifier), a key scoped
under one (`<frame>::struct_…`, the scope split), or one whose every recorded
scope is a frame (`struct_mini__lazy_int__promise_type`, a copy of the promise:
the same name at namespace scope stays).
"""
function _drop_coroutine_frames!(metadata::Dict{String,Any})::Vector{String}
    sd = get(metadata, "struct_definitions", nothing)
    sd isa AbstractDict || return String[]
    frame(s) = occursin(r"\.coro_frame_ty(::|$)", String(s))
    dropped = String[]
    for k in collect(keys(sd))
        d = sd[k]
        scopes = d isa AbstractDict ? get(d, "scopes", nothing) : nothing
        if frame(k) || (scopes isa AbstractVector && !isempty(scopes) && all(frame, scopes))
            delete!(sd, k)
            push!(dropped, String(k))
        end
    end
    return sort!(dropped)
end

"""
    _drop_nonpublic_globals!(metadata) -> Int

Remove every private or protected static data member from `globals` and
return how many: the class keeps it to itself, and an accessor would hand it
out. The parser records the access as written or, undeclared, as the
record's default (`Compiler._library_variables`); an entry without
`accessibility` is public, as every global of older metadata is.
"""
function _drop_nonpublic_globals!(metadata::Dict{String,Any})::Int
    globals = get(metadata, "globals", nothing)
    globals isa Dict || return 0
    dropped = 0
    for k in collect(keys(globals))
        g = globals[k]
        if g isa AbstractDict && get(g, "accessibility", "public") in ("private", "protected")
            delete!(globals, k)
            dropped += 1
        end
    end
    return dropped
end

"""
    _apply_surface_type_filter!(metadata, extra_patterns) -> NamedTuple

Reduce `struct_definitions` to the wrap surface, MUTATING `metadata` in place so
every downstream consumer sees the same type set.

`extra_patterns` are globs for types to keep regardless. They exist for the class
reachability structurally cannot see: a struct a callback receives only as
`void *` is named by no signature (a callback's own parameter types are reached
through its `function_ptr(R; P1, P2)*`), and a function returning plain `int`
never names its error enum. md4c is both at once: every SAX callback gets its
`MD_*_DETAIL` struct as `void *`.

A kept class that a dropped one derives from is named in the metadata's
`graph_subclassed`, as one a dependent library derives from is: whether a class
has a subclass decides what may delete its objects (`has_subclass`), and with
the subclass gone a factory's objects would be deleted as the base alone.

`among` narrows what may be dropped to the keys it answers `true` for. `named`
are keys the recipe asks for itself (a C library's `[types] records`): they and
what they hold are part of the surface.

Returns `(kept, dropped, unmatched)`. `unmatched` is the caller's problem to
report, same contract as `_apply_symbol_filter!`.
"""
function _apply_surface_type_filter!(metadata::Dict{String,Any}, extra_patterns::Vector{String};
                                     runtime_defined::Union{Set{String},Nothing}=nothing,
                                     among = Returns(true), named = ())
    structs = get(metadata, "struct_definitions", nothing)
    structs isa Dict || return (kept=0, dropped=0, unmatched=String[])

    reach = _surface_type_keys(metadata; runtime_defined=runtime_defined, named=named)
    (matches, hit) = _glob_matcher(extra_patterns)

    names = _RecordNames(_struct_type_names(structs))
    subclassed = Set{String}()       # the bases of what is dropped
    dropped = 0
    for k in collect(keys(structs))
        ks = string(k)
        # An extra pattern is matched against the key as written AND against the
        # bare name, so `MD_*_DETAIL` catches an enum recorded as
        # `__enum__MD_..._DETAIL` without the author needing to know the prefix.
        bare = startswith(ks, "__enum__") ? ks[9:end] : ks
        # Every key is matched, reachable or not: `matches` is also the hit
        # counter, and a pattern naming a type the walk already reaches used to
        # be skipped by the `&&` below, read as "matched nothing", and fail the
        # wrap (Boost.Filesystem's `copy_options`, reached once the keep file
        # compiled `copy(path, path, copy_options)`, 2026-10-31).
        m_key = matches(ks)
        m_bare = matches(bare)
        if !(ks in reach) && !m_key && !m_bare && among(ks)
            info = structs[k]
            for base in (info isa AbstractDict ? something(get(info, "base_classes", nothing), ()) : ())
                base isa AbstractDict || continue
                b = _base_struct_key(names, base, ks, structs).key
                b === nothing || push!(subclassed, b)
            end
            delete!(structs, k)
            dropped += 1
        end
    end
    filter!(b -> haskey(structs, b), subclassed)
    isempty(subclassed) || (metadata["graph_subclassed"] =
        sort!(collect(union(subclassed, String.(get(metadata, "graph_subclassed", String[]))))))

    unmatched = [p for p in extra_patterns if hit[p] == 0]
    return (kept=length(structs), dropped=dropped, unmatched=unmatched)
end

"""
    _drop_unnamed_type_records!(metadata; runtime_defined) -> Int

Remove from `struct_definitions` every record whose name holds a type with no
name (`_names_unnamed_type`) and that the wrap surface does not reach, and
return how many.

DWARF gives a closure's class no name, and the build calls a nameless record by
the first typedef that names it. For a lambda handed to `std::all_of` that is a
member of a libstdc++ template, `type<(lambda at <file>:<line>:<col>), …>`, and
the closure is declared in the project, so the provenance gate keeps it: five
exported structs on llama.cpp that nothing took, named after the directory of
the build. A class template of the library's over a closure (`Guard<(lambda at
…)>`) is another. No caller can write such a type. One that an exported function
takes, returns or holds keeps its struct (a lambda in an inline function has
linkage, and so do its templates' instances), under a name without the directory
(`_planned_name`). An enum keeps its entry: its enumerators have names.

The closure such a template holds is named by the build after the template
(`Guard_lambda_at_…_f`, marked `anonymous`) and goes with it.
"""
function _drop_unnamed_type_records!(metadata::Dict{String,Any};
                                     runtime_defined::Union{Set{String},Nothing}=nothing)::Int
    structs = get(metadata, "struct_definitions", nothing)
    unnamed(k) = !startswith(k, "__enum__") &&
        (_names_unnamed_type(k) ||
         (occursin(r"_(lambda|(unnamed|anonymous)(_[a-z]+)?)_at_", k) && structs[k] isa AbstractDict &&
          get(structs[k], "anonymous", false) == true))
    (structs isa Dict && any(k -> unnamed(string(k)), keys(structs))) || return 0
    return _apply_surface_type_filter!(metadata, String[]; runtime_defined = runtime_defined, among = unnamed).dropped
end

"""
    _names_local_type(dem) -> Bool

Whether the demangled name `dem` holds a type with no name that is declared
inside a function (`f(int)::{lambda(int)#1}`, `f() const::{unnamed type#1}`), or
one with internal linkage (`\$_0`). C++ outside that function cannot name such
a type by where it is; a closure that initialises a variable
(`ns::twice::{lambda(int)#1}`) is `decltype(ns::twice)`.
"""
function _names_local_type(dem::AbstractString)::Bool
    occursin(r"\$_\d", dem) && return true
    return any(m -> !occursin(r"[\w>\]](?<!\bconst)(?<!\bvolatile)(?<!\bnoexcept)::$",
                              SubString(dem, 1, prevind(dem, m.offset))),
               eachmatch(r"\{(?:lambda|unnamed type)", dem))
end

"""
    _drop_unnamed_type_globals!(metadata; runtime_defined) -> Vector{String}

Remove from `globals` every variable whose own name holds a type with no name
(`callable_vtable<(lambda at <file>:<line>:<col>)>::s_vtable`) and that no user
of the library can name, and return their names, without directories, sorted.

The accessor was named by that spelling, the directory of the build included
(concurrencpp, 2026-12-31). A static data member of a class template over a
closure is nameable when the closure is: it initialises a variable
(`_names_local_type` on the symbol), or a function a user can call takes,
returns or holds it (`Tally<decltype(adder(1))>`). Such a variable keeps its
accessor, under a name without the directory. A function that is itself an
instance over a local closure cannot be called by name, so what it takes proves
nothing: every member function takes its own class.

A generic function's closure is one place in the source and a type per
instance, so two kept variables can have one spelling. Neither is bound then:
no accessor could say which it reads.
"""
function _drop_unnamed_type_globals!(metadata::Dict{String,Any};
                                     runtime_defined::Union{Set{String},Nothing}=nothing)::Vector{String}
    globals = get(metadata, "globals", nothing)
    globals isa AbstractDict || return String[]
    text(d, k) = (v = get(d, k, nothing); v isa AbstractString ? String(v) : "")
    spelled(k) = (g = globals[k]; join(filter(!isempty, (text(g, "scope"), something(get(g, "name", nothing), k))), "::"))
    unnamed = sort!([String(k) for (k, g) in globals if g isa AbstractDict && _names_unnamed_type(spelled(k))])
    isempty(unnamed) && return String[]

    # The types with no name that a user has in hand: spelled by a function he
    # can name, or by a record one of those reaches.
    can_name(f) = f isa AbstractDict &&
        !_names_local_type(join(_qualified_name_parts(text(f, "demangled")), "::"))
    functions = Any[f for f in something(get(metadata, "functions", nothing), ()) if can_name(f)]
    others = Dict{String,Any}(String(k) => g for (k, g) in globals if !(k in unnamed))
    held = Set{String}()
    hold!(s) = s isa AbstractString && _names_unnamed_type(s) &&
        foreach(m -> push!(held, m.match), eachmatch(_UNNAMED_TYPE_PLACE, s))
    for f in functions, t in (get(f, "return_type", nothing), something(get(f, "parameters", nothing), ())...)
        t isa AbstractDict && (hold!(get(t, "c_type", nothing)); hold!(get(t, "julia_type", nothing)))
    end
    foreach(g -> g isa AbstractDict && hold!(get(g, "c_type", nothing)), values(others))
    structs = something(get(metadata, "struct_definitions", nothing), Dict{String,Any}())
    for k in _surface_type_keys(merge(metadata, Dict{String,Any}("functions" => functions, "globals" => others));
                                runtime_defined = runtime_defined)
        hold!(k)
        foreach(m -> m isa AbstractDict && hold!(get(m, "c_type", nothing)),
                something(get(structs[k], "members", nothing), ()))
    end

    kept = Dict{String,Vector{String}}()
    dropped = String[]
    for k in unnamed
        s = spelled(k)
        dem = something(_demangle(_global_symbol(k, globals[k])), "")
        if all(m -> m.match in held, eachmatch(_UNNAMED_TYPE_PLACE, s)) ||
           (occursin(r"\{(lambda|unnamed type)", dem) && !_names_local_type(dem))
            push!(get!(() -> String[], kept, s), k)
        else
            push!(dropped, k)
        end
    end
    foreach(ks -> length(ks) > 1 && append!(dropped, ks), values(kept))
    names = sort!([_without_directories(spelled(k)) for k in dropped])
    foreach(k -> delete!(globals, k), dropped)
    return names
end
