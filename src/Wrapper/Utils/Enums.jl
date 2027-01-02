# Wrapper/Utils/Enums.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Enums: enumerator values, the bitmask test, the open-enum and bitmask chunks,
# enumerator names and collisions, anonymous enum constants.

"""
    _enumerator_value(value, underlying) -> value

An enumerator's value as its enum's underlying type holds it, from the value
the metadata read gave. `underlying` is the enum's `julia_type` (`"UInt64"`,
`"Culong"`, `"Cint"`), the type the wrapper gives the enum. Both generators
read every DWARF enumerator through this.

The build writes `0xffff000000000000` as `18446462598732840960`, and the read
is lossy on one of the two JSON majors `Project.toml` allows: JSON 1.x returns
a `BigInt`, JSON 0.21 an `Int64` that wrapped to `-281474976710656`. The
wrapper then bound `Status(-281474976710656)` on an `OpenEnum{UInt64}`, an
`InexactError` at load, and a flag set whose top bit is 63 stopped being a
flag set, since a negative member refuses the bitflag test (2026-11-17, Jolt's
`EIterationStatus : uint64`).

The wrap is exact to undo here, where the underlying type is known: an
unsigned 64-bit enum has no negative value, and an `Int64` that wrapped is the
original value modulo 2^64. So a negative value of an 8-byte unsigned enum is
that value plus 2^64. Nothing else is touched: a signed enum's negative
enumerator is a real value, and only a 64-bit unsigned enum has values the
read can lose (a narrower enum's negative value under an unsigned type is some
other producer's error and still fails at load, loudly).

A value beyond `Int64` comes back as `Int128` under both majors, so the
generators see one type whichever JSON read the file.
"""
function _enumerator_value(value, underlying::AbstractString)
    value isa Integer || return value
    value isa Bool && return value
    T = try getfield(Base, Symbol(underlying)) catch; nothing end
    v = value
    if v < 0 && T isa DataType && T <: Unsigned && isprimitivetype(T) && sizeof(T) == 8 &&
       v >= typemin(Int64)
        v = Int128(v) + (Int128(1) << 64)
    end
    typemin(Int64) <= v <= typemax(Int64) && return Int64(v)
    typemin(Int128) <= v <= typemax(Int128) && return Int128(v)
    return v
end

"""
    _is_bitflag_enum(values) -> Bool

Whether a C enum's enumerators are a BITMASK rather than an enumeration.

C spells two different things with one keyword. `enum { RED, GREEN, BLUE }` is
a closed set of alternatives and is exactly a Julia `@enum`. `enum { NULLTERM =
1<<0, STABLE = 1<<1, COMPOSE = 1<<3 }` is an ALGEBRA: callers OR members
together and pass a value that is not itself a member. A Julia `@enum` rejects
such a value — `utf8proc_option_t(NULLTERM|STABLE|COMPOSE) == 11` throws — so
the library's own documented calling convention cannot be expressed at all.
See `packages/utf8proc/GENERATOR-enum-bitflags.md` in the Hub.

Deliberately conservative. A false positive costs a real enumeration its named
printing and its distinct type, silently; a false negative just leaves today's
behaviour. So all of these must hold:

  * **at least three distinct single-bit members.** Two is not enough: `{0,1,2}`
    is the most common ordinary enum shape there is, and it satisfies every
    other rule here.
  * **no contiguous runs.** `{0,1,2,3}` passes the bit tests (`3 == 1|2`) and is
    plainly a sequence. `{1,2,4,8}` is not contiguous, and no real mask is.
  * **no more values that are several bits than values that are one.** A run
    with one reserved value past a gap is not contiguous (abseil's
    `StatusCode`: `0..16` and `20`) and passes every other test; twelve of its
    values are neither zero nor a single bit, against five single bits. No
    mask of the Hub names more combinations than flags (measured 2026-12-12
    over every DWARF enum of its metadata and every bitmask its wrappers emit:
    this flips none of them).
  * **every value must be spelled in declared bits.** A member using a bit that
    no single-bit member declares means the enum is carrying a number, not a
    mask, so leave it alone.
  * **no negatives.** A negative enumerator means the underlying type is signed
    and being used arithmetically.
  * **the declared bits must be dense.** A mask allocates consecutive bit
    positions; an enumeration that merely happens to land on powers of two does
    not. Measured over the Hub, this is the rule that matters: it is the only
    one that rejects libstdc++'s `_Ios_Seekdir` (`{0,1,2,65536}` — `beg`, `cur`,
    `end` and a sentinel), which passes every other test with bits 0, 1 and 16.

`{1,2,4,7}` is accepted — 7 is an all-bits-set member, which real flag enums
carry. `{1,2,4,100}` is refused, because bit 6 belongs to nothing. Flags that
start high are fine (`ImGuiTabBarFlagsPrivate` occupies bits 20–22); it is the
GAPS that disqualify, not the offset.
"""
function _is_bitflag_enum(values)::Bool
    # Int128: an enumerator of a 64-bit unsigned enum can exceed typemax(Int64)
    # (Jolt's `EIterationStatus : uint64` has `0xffff000000000000`), and the
    # test must answer for it, never throw: `Int64(v)` ended the whole wrap.
    vals = Int128[]
    for v in values
        v isa Integer || return false
        (typemin(Int128) <= v <= typemax(Int128)) || return false
        push!(vals, Int128(v))
    end
    uniq = sort!(unique(vals))
    length(uniq) >= 3 || return false
    any(<(0), uniq) && return false

    # A contiguous run is an enumeration whatever its values look like.
    uniq[end] - uniq[1] + 1 == length(uniq) && return false

    singles = filter(v -> v > 0 && count_ones(v) == 1, uniq)
    length(singles) >= 3 || return false

    # A mask names its bits and some of their unions; an enumeration that
    # counts past a gap names mostly values that are neither (abseil's
    # `StatusCode`, 0..16 and a reserved 20: five single bits, twelve others).
    composites = count(v -> v > 0 && count_ones(v) > 1, uniq)
    composites > length(singles) && return false

    mask = reduce(|, singles; init=Int128(0))
    all(v -> v & ~mask == 0, uniq) || return false

    # Declared bits must be dense: at least half the positions between the
    # lowest and highest single-bit member are themselves members.
    bitpos = sort!([trailing_zeros(v) for v in singles])
    2 * length(bitpos) >= (bitpos[end] - bitpos[1] + 1) || return false

    return true
end

"""
    _bitflag_enum_chunk(enum_name, underlying, members) -> String

Emit a bitflag enum as an integer alias plus named constants.

`members` are `name => value` pairs ALREADY sanitized and keyword-escaped by
the caller, because the two generators sanitize differently and the emitted
spelling has to be theirs.

The alias is the whole point: the members are ordinary integers, so `|`, `&`
and `~` are Julia's own and any value the C API accepts can be constructed.
Nothing else in the pipeline needs to know — `Ptr{<name>}` in a blob-struct
accessor resolves through the alias, a `ccall` argument typed `<name>` resolves
to the integer, `_defined_type_names` already matches `const X =`, and
`_collect_defined!` descends `:const`. That is why this shape was chosen over
keeping `@enum` and widening the call sites.

Duplicate VALUES need no special handling here (unlike `@enum`, which rejects
them) — only duplicate names, which would be a repeated `const` binding.

The cost, accepted: members print as integers rather than by name, and two
bitflag enums over the same underlying type are the same Julia type.
"""
function _bitflag_enum_chunk(enum_name::AbstractString, underlying::AbstractString,
                             members)::String
    io = IOBuffer()
    println(io, "# Bitflag enum: $enum_name — members OR together, so this is an")
    println(io, "# integer alias rather than an `@enum` (which would reject the result).")
    println(io, "const $enum_name = $underlying")
    seen = Set{String}()
    for (name, value) in members
        n = String(name)
        n in seen && continue
        push!(seen, n)
        println(io, "const $n = $enum_name($value)")
    end
    println(io)
    return String(take!(io))
end

"""
    _open_enum_chunk(enum_name, underlying, bound, members) -> String

Emit a C enum that is not a bitmask as a `RepliBuild.OpenEnums.OpenEnum`: a
`primitive type` the width of `underlying`, its `enumerators` table, and one
`const` per enumerator.

It replaced `@enum`, which accepts declared values only. A C enum is an integer
type with named constants, and APIs pass values between or beyond the declared
ones: libvterm's `VTERM_KEY_FUNCTION(n)` is `VTERM_KEY_FUNCTION_0 + n`, so
`VTermKey(257)` (F1) was an `ArgumentError` and a terminal on the wrapper could
not send function keys (2026-11-08). The type subtypes `Base.Enum`, so integer
conversion, `ccall` passing and printing a declared value are what `@enum`
gave; the constructor takes any value of `underlying`.

`bound` are the members' names as bound (unescaped), for the table;
`members` are `escaped name => value`, for the `const`s. Duplicate values are
two constants of one value, and the table's first name is the one printed.
"""
function _open_enum_chunk(enum_name::AbstractString, underlying::AbstractString,
                          bound::AbstractVector, members)::String
    T = try getfield(Base, Symbol(underlying)) catch; nothing end
    bits = T isa DataType && isprimitivetype(T) ? string(8 * sizeof(T)) : "8 * sizeof($underlying)"
    io = IOBuffer()
    println(io, "primitive type $enum_name <: RepliBuild.OpenEnums.OpenEnum{$underlying} $bits end")
    println(io, "RepliBuild.OpenEnums.enumerators(::Type{$enum_name}) = (")
    for (b, (_, value)) in zip(bound, members)
        println(io, "    ", repr(Symbol(b)), " => ", value, ",")
    end
    println(io, ")")
    for (name, value) in members
        println(io, "const $name = $enum_name($value)")
    end
    println(io)
    return String(take!(io))
end

# =============================================================================
# Enumerators: one name derivation, one collision rule, one renderer
# =============================================================================

"""
    _enumerator_julia_name(raw, enum_name, sanitize; collides=false) -> String

The Julia name an enumerator spelled `raw` (its DWARF or header name) is bound
under, in the `@enum`, in a bitflag enum's `const`, and on the `export` line.
This is the ONE derivation; `sanitize` is the generator's type-name sanitizer
(`_sanitize_c_type_name` or `_sanitize_cpp_type_name`), because the two
generators spell identifiers differently and the enumerator must match the
field and parameter spellings of its own wrapper.

Before this existed the `@enum` emitters sanitized and the export list did
not. Boost.JSON spells `kind::bool_` and `kind::double_` with a trailing
underscore (C++ keywords), the sanitizer strips it, and the wrap reported
"4 name(s) dropped from `export` — the module never binds them: bool_, double_,
false_, true_" (2026-11-01).

`collides` is the collision rule's verdict (`_render_enum_chunks`): the
enumerator's sanitized name is also a top-level name the same wrapper emits
(a record, a function, a global, an enum type, or an enumerator of ANOTHER
enum), so it is bound as `<enum>_<name>`, the way C++ spells `kind::object`.
Nothing moves when nothing collides: consumers call these names. The keyword
escape (`var"…"`) comes last, so a prefixed name is never escaped.
"""
function _enumerator_julia_name(raw::AbstractString, enum_name::AbstractString, sanitize;
                                collides::Bool = false)::String
    base = String(sanitize(String(raw)))
    return _escape_keyword(collides ? "$(enum_name)_$(base)" : base)
end

"""
    _PendingEnum

One enum a generator has decided to emit, held back until every other
top-level name of the wrapper is known, so the collision rule can run over the
whole module (`_render_enum_chunks`). `members` are `base => value` pairs where
`base` is the sanitized enumerator name BEFORE keyword escaping and before any
collision prefix, deduplicated, in declaration order. `comment` is the line
above the `@enum` (`C++ enum: kind (underlying type: unsigned char)`).
"""
struct _PendingEnum
    name::String                        # the Julia type name as emitted
    comment::String
    julia_underlying::String
    members::Vector{Pair{String,Any}}
end

"""
    _PendingEnumAlias

An enum whose member set another enum already emitted, bound as `const name =
canonical` (see the across-enum dedup in either generator). `text` is the
chunk, verbatim; it binds only the type name, so it needs no collision pass,
and its members are the canonical's.
"""
struct _PendingEnumAlias
    name::String
    canonical::String
    text::String
end

# Shared by the enum-section chunk list: a `String` is emitted as written (the
# section banners, an alias), the two records above go through the renderer.
const _EnumChunk = Union{String,_PendingEnum,_PendingEnumAlias}

_pending_enum_type_names(chunks)::Set{String} =
    Set{String}(c.name for c in chunks if !(c isa String))

"""
    _render_enum_chunks(chunks, taken) -> (Vector{String}, Dict{String,Vector{String}})

Render the enum section from its pending list, applying the collision rule.

A C++ scoped enum's enumerators are emitted at module scope by `@enum`, where
Julia 1.12+ lets a later `struct` of the same bare name replace them silently.
Boost.JSON's `enum class kind { null, bool_, …, string, array, object }` is
followed by the records `string`, `array` and `object`, so `BoostJson.object`
was the struct and `kind::object` was reachable only as `kind(7)`; a consumer
comparing `value_kind(v) == BoostJson.object` compared an enum against a type
(2026-11-01). Two enums sharing an enumerator (`kind::null`, `literals::null`)
are the same defect from the other side: the later `@enum` rebinds the name.

The rule, deterministic and total: an enumerator whose sanitized name is also
in `taken` (every other top-level name of the wrapper), is an enum type's
name, or is an enumerator of another emitted enum is bound as
`<enum>_<name>` (`kind_object`), as C++ spells it; both enums move when two
share a member, since the bare name belongs to neither. Should the prefixed
name itself be taken, underscores are appended until it is free. A comment
above the `@enum` names each collision. An enumerator that collides with
nothing keeps its name, byte for byte: consumers call those.

`taken` is `_toplevel_names` of the wrapper without its enum section. Returns
the rendered chunks and, per emitted enum (aliases included, as their
canonical's), the final member names as BOUND, unescaped, which is what the
export list carries. `_assert_no_duplicate_toplevel_names` checks the result
on the written text, so a collision this rule misses is refused, never
redefined.

`fresh` names the enums this wrapper emits only because the build split a bare
name by scope (`_split_new_enum_names`: ROOT's `TObject::EStatusBits`, which
the old rule never emitted). An enumerator such an enum shares with exactly
one enum that is not fresh stays that enum's, bare, as it was before the split
(`ROOT::EObjBits`' `kCanDelete`); only the fresh ones are prefixed. Owners all
fresh, or several not fresh, follow the rule above.
"""
function _render_enum_chunks(chunks::AbstractVector, taken::Dict{String,Symbol};
                             fresh::AbstractSet = Set{String}())
    enum_types = _pending_enum_type_names(chunks)
    owners = Dict{String,Vector{String}}()
    for c in chunks
        c isa _PendingEnum || continue
        for (base, _) in c.members
            push!(get!(owners, base, String[]), c.name)
        end
    end
    # The name screen's answer for an enumerator no binding of this wrapper
    # collides with (NameScreen.jl): a name Julia or the wrapper's own text
    # already uses is prefixed like a collision. Asked once per name.
    screened = Dict{String,Union{Nothing,Symbol}}()
    # Owners of one enumerator: it is bare for none of them, except where one
    # owner is not `fresh` and every other is: that one keeps it.
    function shared_with_others(base, ename)
        own = owners[base]
        length(own) > 1 || return false
        old = filter(o -> !(o in fresh), own)
        return !(length(old) == 1 && old[1] == ename)
    end
    bound_elsewhere(base, ename) = haskey(taken, base) || base in enum_types || shared_with_others(base, ename)
    collides(base, ename) = bound_elsewhere(base, ename) ||
                            get!(() -> _screen_enumerator(base), screened, base) !== nothing

    # Names the module ends up holding besides the renamed enumerators, so a
    # prefixed name can be checked against them before it is assigned.
    used = Set{String}(keys(taken))
    union!(used, enum_types)
    for c in chunks
        c isa _PendingEnum || continue
        for (base, _) in c.members
            collides(base, c.name) || push!(used, base)
        end
    end

    function note(base, enum_name)
        why = get(screened, base, nothing)
        why === nothing || return "# $(_screen_why(why, base)); "
        parts = String[]
        haskey(taken, base) && push!(parts, _describe_binding(taken[base]) * " this module defines")
        base in enum_types && push!(parts, "the enum type `$base`")
        others = filter(!=(enum_name), owners[base])
        isempty(others) || push!(parts, "an enumerator of " * join(("`$o`" for o in others), ", "))
        return "# `$base` also names " * join(parts, " and ") * "; "
    end

    out = String[]
    finals = Dict{String,Vector{String}}()
    for c in chunks
        if c isa String
            push!(out, c)
            continue
        elseif c isa _PendingEnumAlias
            push!(out, c.text)
            finals[c.name] = get(finals, c.canonical, String[])
            continue
        end

        bound = String[]
        members = Pair{String,Any}[]
        notes = String[]
        for (base, value) in c.members
            if collides(base, c.name)
                final = "$(c.name)_$(base)"
                while final in used
                    final *= "_"
                end
                push!(used, final)
                push!(notes, note(base, c.name) * "the enumerator is `$final`.")
                why = get(screened, base, nothing)
                why === nothing || _screen_note_enumerator!(base, final, why, c.name)
            else
                final = base
            end
            push!(bound, final)
            push!(members, _escape_keyword(final) => value)
        end
        finals[c.name] = bound

        io = IOBuffer()
        if _is_bitflag_enum(last.(members))
            foreach(n -> println(io, n), notes)
            print(io, _bitflag_enum_chunk(c.name, c.julia_underlying, members))
        else
            println(io, "# ", c.comment)
            foreach(n -> println(io, n), notes)
            print(io, _open_enum_chunk(c.name, c.julia_underlying, bound, members))
        end
        push!(out, String(take!(io)))
    end
    return (out, finals)
end

"""
    _anon_enum_constants_chunk(constants, taken, chunks, finals, sanitize; also, enumerator) -> String

Bind the constants of a library's anonymous enums (`enum { A, B = 4 };`,
`ClangJLBridge`'s `anon_enum_constants`, in declaration order) as
`const A = Cint(0)`: a `Cint`, the type C gives an enumeration constant,
unless a value of the enum does not fit one, which keeps the integer type the
compiler gives the enum (2026-12-06; the type is the walk's answer). Clang spells such an enum `(unnamed enum at …)`, the walk
skipped it, and libvterm's 17 `VTERM_PROP_*`, `VTERM_UNDERLINE_*` and
`VTERM_BASELINE_*` constants, which give its fields and properties their
meaning, were bound nowhere.

Rendered after the enum section, against everything the module binds by
then: `taken` (the rest of its text), the enum types, every enumerator as
bound (`finals`, from `_render_enum_chunks`), and `also`. A constant whose
name is taken is left out, never moved and never rebinding anything, so a
named enum's member keeps its name; one an emitted enum already binds with
the same value is that constant, and is said so. A name the screen refuses
(`_screen_enumerator`) is left out too, since an anonymous constant has no
enum name to be prefixed with. Each one left out is named in the wrap
report. Returns `""` when there is nothing to bind.

A constant of an unnamed enum declared inside a class (a 4-tuple whose last
element is the class's key, `_class_anon_enum_constants`) is bound as
`<Class>_<name>`, as C++ spells it `Class::name`, always, under the same rule
for a taken name; and as `<name>` too only where every class constant of that
name in the library has one value. Two classes that give one name different
values give it to neither (no silent pick between two C++ constants): each is
reached through its class (`TObject_kIsOnHeap`). `enumerator` names a constant
(`_sanitize_enumerator`), `sanitize` a class.
"""
function _anon_enum_constants_chunk(constants, taken::AbstractDict, chunks, finals::AbstractDict,
                                    sanitize; also = (), enumerator = sanitize)::String
    isempty(constants) && return ""
    # Each enumerator as bound, with its enum and value.
    enumerator_of = Dict{String,Tuple{String,Any}}()
    for c in chunks
        c isa _PendingEnum || continue
        names = get(finals, c.name, String[])
        for (i, (_, v)) in enumerate(c.members)
            i <= length(names) && (enumerator_of[names[i]] = (c.name, v))
        end
    end
    bound = Set{String}(String.(keys(taken)))
    union!(bound, _pending_enum_type_names(chunks))
    union!(bound, String.(also))
    lines = String[]
    notes = String[]
    mine = Dict{String,Any}()          # the constants bound here, by name
    # The values each class constant's name has across the library's classes.
    class_values = Dict{String,Set{Any}}()
    for c in constants
        length(c) >= 4 && push!(get!(() -> Set{Any}(), class_values, String(enumerator(String(c[1])))), c[3])
    end
    # `<Class>_<name>` as it was before the class or the constant kept its own
    # underscores (`_type_name_plan`) => the names bound for it now.
    earlier = Dict{String,Vector{String}}()
    for c in constants
        (name, jt, value) = (c[1], c[2], c[3])
        raw = String(name)
        n = String(enumerator(raw))
        if length(c) >= 4
            # `Class::name`: under the class's name, always.
            q = String(sanitize(String(c[4]))) * "_" * n
            if q in bound
                what = haskey(taken, q) ? _describe_binding(taken[q]) * " this module defines" : "an enum type"
                push!(notes, "`$(c[4])::$raw` is left out as `$q`: $what has the name")
            else
                push!(bound, q)
                push!(lines, "const $q = $jt($value)")
                old = with_type_names(() -> String(sanitize(String(c[4]))) * "_" * String(enumerator(raw)), _NO_TYPE_NAMES)
                _is_chosen_type(String(sanitize(String(c[4])))) ||
                    push!(get!(() -> String[], earlier, old), q)
            end
            if length(class_values[n]) > 1
                push!(notes, "`$raw` names constants of several classes with different values; " *
                             "each is bound only under its class (`$q`)")
                continue
            end
        end
        if haskey(enumerator_of, n)
            (enum, v) = enumerator_of[n]
            push!(notes, v == value ? "`$raw` is bound already, as an enumerator of `$enum`" :
                                      "`$raw` (= $value) is left out: an enumerator of `$enum` (= $v) has the name")
            continue
        end
        # Two anonymous enums with a constant of one name (two classes'): the
        # first binds it; the same value again is that constant, another is
        # left out like any taken name.
        if haskey(mine, n)
            mine[n] == value || push!(notes, "`$raw` (= $value) is left out: another anonymous enum's " *
                                             "constant (= $(mine[n])) has the name")
            continue
        end
        if n in bound
            what = haskey(taken, n) ? _describe_binding(taken[n]) * " this module defines" : "an enum type"
            push!(notes, "`$raw` is left out: $what has the name")
            continue
        end
        why = _screen_enumerator(n)
        if why !== nothing
            push!(notes, "`$raw` is left out: $(_screen_why(why, n))")
            continue
        end
        push!(bound, n)
        mine[n] = value
        push!(lines, "const $n = $jt($value)")
    end
    # The earlier name of one constant stays bound to it; one of two is neither's.
    for old in sort!(collect(keys(earlier)))
        (length(earlier[old]) == 1 && _free_alias_name(old, bound)) || continue
        push!(bound, old)
        push!(lines, "const $old = $(only(earlier[old]))")
    end
    isempty(notes) ||
        @info "wrap: $(length(lines)) constant(s) of anonymous enums bound, $(length(notes)) not: " *
              join(notes, "; ")
    isempty(lines) && return ""
    return """
    # =============================================================================
    # Constants of anonymous enums$(any(c -> length(c) >= 4, constants) ? "" : " (from headers)")
    # =============================================================================
    # `enum { A, B = 4 };` declares constants and no type. Each is a `Cint`,
    # as C gives them, unless a value of its enum does not fit one.

    $(join(lines, "\n"))

    """
end

"""
    _class_anon_enum_constants(dwarf_structs) -> Vector{Tuple{String,String,Int128,String}}

The constants of unnamed enums declared inside the library's records
(`Compiler._collect_class_anon_enum!`: `TObject`'s `kIsOnHeap`, `kZombie`, …),
as `(name, Julia type, value, record)`, records in sorted order and each
record's in declaration order. The header walk binds an unnamed enum's
constants only at namespace scope, so these were bound nowhere. GeneratorCpp
binds them after the header's (`_anon_enum_constants_chunk`): each as
`<Class>_<name>`, and as `<name>` where every class constant of that name has
one value; a taken name is left out and reported. An imported record's are its
owner's to bind.
"""
function _class_anon_enum_constants(dwarf_structs)::Vector{Tuple{String,String,Int128,String}}
    out = Tuple{String,String,Int128,String}[]
    for key in sort!(collect(String, keys(dwarf_structs)))
        info = dwarf_structs[key]
        (info isa AbstractDict && _emits_type(key, info)) || continue
        for r in get(info, "anon_enum_constants", ())
            (r isa AbstractVector && length(r) >= 3) || continue
            v = tryparse(Int128, string(r[3]))
            v === nothing && continue
            push!(out, (String(r[1]), String(r[2]), v, key))
        end
    end
    return out
end
